"""
[OFFICIAL-CANDIDATES COPY] Stage-2 candidate lists = official 139 (raw order kept).

ODOR ORACLE pipeline: GT object boxes + GT supercategory -> LLaVA scene-LoRA leaf.
Isolates Stage-2 classification with perfect localization + perfect routing.
Scores leaf-level COCO mAP. Compare to full pipeline (leaf-only 13.2) and baseline 22.6.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
from peft import PeftModel
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT_JSON   = "/home/woody/iwi5/iwi5380h/instances_test.json"
TAXONOMY  = "/home/woody/iwi5/iwi5380h/instances_train.json"   # OFFICIAL 139
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
BASE_DIR  = "/home/woody/iwi5/iwi5380h/thesis"
MODEL_ID  = "llava-hf/llava-v1.6-mistral-7b-hf"
ADAPTER   = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops/llava_lora_scene_adapter"
PRED_OUT  = os.path.join(BASE_DIR, "odor_oracle_preds_official.json")
EXCLUDE   = {"gesture"}

# supercategory -> leaf names (candidate lists), from full taxonomy
with open(TAXONOMY) as f:
    tax = json.load(f)
SUPER_TO_LEAVES = defaultdict(list)
for c in tax["categories"]:
    if c["supercategory"] not in EXCLUDE:
        SUPER_TO_LEAVES[c["supercategory"]].append(c["name"])
# Keep the RAW file's order (alphabetical within each supercategory) and only
# drop the non-official names. instances_train.json lists leaves in a different
# order, and the VLMs are sensitive to list position (the first, reordered run
# dropped LLaVA flower from 47% to 5%), so without this the comparison would mix
# two effects: fewer candidates AND a different order.
_RAW_ORDER = {c["name"]: i for i, c in enumerate(
    json.load(open("/home/woody/iwi5/iwi5380h/instances_all.json"))["categories"])}
for _sc in SUPER_TO_LEAVES:
    SUPER_TO_LEAVES[_sc].sort(key=lambda n: _RAW_ORDER.get(n, 10**6))

# leaf-level GT (test file's own category IDs; gesture excluded)
with open(GT_JSON) as f:
    gt = json.load(f)
img_file = {im["id"]: im["file_name"] for im in gt["images"]}
cat_super = {c["id"]: c["supercategory"] for c in gt["categories"]}
cat_leaf  = {c["id"]: c["name"] for c in gt["categories"]}

gt_cats = [{"id": c["id"], "name": c["name"], "supercategory": c["supercategory"]}
           for c in gt["categories"] if c["supercategory"] not in EXCLUDE]
leaf_name_to_id = {c["name"]: c["id"] for c in gt_cats}

gt_anns, aid = [], 1
gt_boxes_by_img = defaultdict(list)   # for iterating oracle boxes
for a in gt["annotations"]:
    sc = cat_super.get(a["category_id"])
    if sc in EXCLUDE:
        continue
    gt_anns.append({"id": aid, "image_id": a["image_id"], "category_id": a["category_id"],
                    "bbox": a["bbox"], "area": a.get("area", a["bbox"][2]*a["bbox"][3]),
                    "iscrowd": a.get("iscrowd", 0)})
    aid += 1
    gt_boxes_by_img[a["image_id"]].append((a["bbox"], sc))   # (xywh, GT supercategory)

gt_path = os.path.join(BASE_DIR, "leaf_gt_oracle.json")
json.dump({"images": gt["images"], "categories": gt_cats, "annotations": gt_anns}, open(gt_path, "w"))
coco_gt = COCO(gt_path)
print(f"Leaf categories: {len(gt_cats)} | GT anns: {len(gt_anns)}")

# --- Stage 2 model ---
print("Loading LLaVA scene-LoRA ...")
base = LlavaNextForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
processor = LlavaNextProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.pad_token = processor.tokenizer.eos_token
model.eval()

def draw_box(img, box_xyxy):
    im = img.copy()
    line = max(3, int(0.005 * max(im.size)))
    ImageDraw.Draw(im).rectangle([int(v) for v in box_xyxy], outline=(255, 0, 0), width=line)
    return im

def classify(image, supercat, cands):
    cand_str = ", ".join(cands)
    prompt_text = (f"The image is a full scene. One object is marked with a red box. "
                   f"That object is a single {supercat}. Choose its most accurate category "
                   f"from this list: {cand_str}. Reply with only the exact category name, nothing else.")
    prompt = f"[INST] <image>\n{prompt_text} [/INST]"
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip().lower()

def match(ans, cands):
    for c in cands:
        if ans == c.lower(): return c
    for c in cands:
        if c.lower() in ans or ans in c.lower(): return c
    return ans

# --- classify every GT box, constrained by its GT supercategory ---
predictions, done = [], 0
for img_id, boxes in gt_boxes_by_img.items():
    scene = Image.open(os.path.join(IMAGE_DIR, img_file[img_id])).convert("RGB")
    for (x, y, w, h), sc in boxes:
        cands = SUPER_TO_LEAVES.get(sc, [])
        if not cands:
            continue
        leaf = cands[0] if len(cands) == 1 else match(
            classify(draw_box(scene, [x, y, x+w, y+h]), sc, cands), cands)
        cid = leaf_name_to_id.get(leaf)
        if cid is None:
            continue
        predictions.append({"image_id": img_id, "category_id": cid,
                            "bbox": [x, y, w, h], "score": 1.0})
        done += 1
    if done % 500 == 0:
        print(f"  {done} boxes classified")

json.dump(predictions, open(PRED_OUT, "w"))
print(f"\nSaved {len(predictions)} predictions -> {PRED_OUT}")

coco_dt = coco_gt.loadRes(predictions)
E = COCOeval(coco_gt, coco_dt, "bbox")
E.evaluate(); E.accumulate(); E.summarize()
print(f"\n=== ODOR ORACLE, OFFICIAL candidates (GT boxes + GT supercat + LLaVA scene-LoRA) ===")
print(f"  leaf mAP (0.50:0.95) = {E.stats[0]*100:.2f}   (full pipeline leaf-only: 13.36 | baseline: 22.6)")
print(f"  AP50                 = {E.stats[1]*100:.2f}")
print(f"  AP75                 = {E.stats[2]*100:.2f}")