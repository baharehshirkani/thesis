"""
Full two-stage pipeline evaluation (fine-grained / leaf level).
Stage 1: SAM3 detections (box + prompt) from --folder.
Stage 2: LLaVA scene-LoRA classifies each box's leaf within its supercategory.
Output: COCO fine-grained mAP over leaf categories (gesture excluded).
"""
import json, os, argparse
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
from peft import PeftModel
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT_JSON   = "/home/woody/iwi5/iwi5380h/instances_test.json"
TAXONOMY  = "/home/woody/iwi5/iwi5380h/instances_all.json"
BASE_DIR  = "/home/woody/iwi5/iwi5380h/thesis"
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
MODEL_ID  = "llava-hf/llava-v1.6-mistral-7b-hf"
ADAPTER   = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops/llava_lora_scene_adapter"
MAPPING   = "/home/woody/iwi5/iwi5380h/thesis/code/prompt_to_supercat.json"
EXCLUDE   = {"gesture"}

parser = argparse.ArgumentParser()
parser.add_argument("--folder", default="hybrid_threshold_0.3_correction",
                    help="Stage-1 detection folder inside BASE_DIR")
args, _ = parser.parse_known_args()
PRED_OUT = os.path.join(BASE_DIR, f"pipeline_preds_{args.folder}.json")

# ── taxonomy: supercategory -> leaf NAMES (candidate lists only) ──
with open(TAXONOMY) as f:
    tax = json.load(f)
SUPER_TO_LEAVES = defaultdict(list)
for c in tax["categories"]:
    if c["supercategory"] not in EXCLUDE:
        SUPER_TO_LEAVES[c["supercategory"]].append(c["name"])

# ── feeder-specific prompt -> supercategory mapping ──
if "leaf" in args.folder:
    prompt_to_super = {c["name"]: c["supercategory"]
                       for c in tax["categories"] if c["supercategory"] not in EXCLUDE}
    prompt_to_super["reptile"]   = "reptile/amphibia"   # grounding aliases
    prompt_to_super["amphibian"] = "reptile/amphibia"
else:
    with open(MAPPING) as f:
        prompt_to_super = json.load(f)

# ── build leaf-level COCO GT from the TEST file (exclude gesture) ──
with open(GT_JSON) as f:
    gt = json.load(f)
img_name_to_id = {im["file_name"]: im["id"] for im in gt["images"]}

# categories AND name->id both come from the TEST file, so IDs align with GT
gt_cats = [{"id": c["id"], "name": c["name"], "supercategory": c["supercategory"]}
           for c in gt["categories"] if c["supercategory"] not in EXCLUDE]
leaf_name_to_id = {c["name"]: c["id"] for c in gt_cats}

cat_super = {c["id"]: c["supercategory"] for c in gt["categories"]}
gt_anns, aid = [], 1
for a in gt["annotations"]:
    if cat_super.get(a["category_id"]) in EXCLUDE:
        continue
    gt_anns.append({"id": aid, "image_id": a["image_id"], "category_id": a["category_id"],
                    "bbox": a["bbox"], "area": a.get("area", a["bbox"][2]*a["bbox"][3]),
                    "iscrowd": a.get("iscrowd", 0)})
    aid += 1
gt_path = os.path.join(BASE_DIR, "leaf_gt.json")
json.dump({"images": gt["images"], "categories": gt_cats, "annotations": gt_anns}, open(gt_path, "w"))
coco_gt = COCO(gt_path)
print(f"Leaf categories: {len(gt_cats)} | GT anns: {len(gt_anns)}")

# ── NMS helpers (per image per supercategory, xyxy) ──
def iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xb-xa) * max(0, yb-ya)
    if inter == 0: return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0

def nms(dets, thr=0.5):
    groups = defaultdict(list)
    for d in dets:
        groups[d["super"]].append(d)
    kept = []
    for g in groups.values():
        g = sorted(g, key=lambda x: x["score"], reverse=True)
        sup = set()
        for i in range(len(g)):
            if i in sup: continue
            kept.append(g[i])
            for j in range(i+1, len(g)):
                if j not in sup and iou(g[i]["box"], g[j]["box"]) >= thr:
                    sup.add(j)
    return kept

# ── Stage-2 classifier: LLaVA scene-LoRA ──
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

def classify(image, supercat, candidates):
    cand_str = ", ".join(candidates)
    prompt_text = (f"The image is a full scene. One object is marked with a red box. "
                   f"That object is a single {supercat}. Choose its most accurate category "
                   f"from this list: {cand_str}. Reply with only the exact category name, nothing else.")
    prompt = f"[INST] <image>\n{prompt_text} [/INST]"
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip().lower()

def match(ans, candidates):
    for c in candidates:
        if ans == c.lower(): return c
    for c in candidates:
        if c.lower() in ans or ans in c.lower(): return c
    return ans

# ── run pipeline over Stage-1 detections ──
sam_dir = os.path.join(BASE_DIR, args.folder)
files = [f for f in os.listdir(sam_dir) if f.endswith(".json") and f != "all_detections.json"]
predictions = []
done = 0
for fi, fname in enumerate(files):
    data = json.load(open(os.path.join(sam_dir, fname)))
    if not isinstance(data, dict): continue
    img_name = data.get("image", fname.replace(".json", ".jpg"))
    img_id = img_name_to_id.get(img_name)
    if img_id is None: continue
    dets = []
    for ann in data.get("annotations", []):
        sc = prompt_to_super.get(ann["class_name"])
        if sc is None or sc in EXCLUDE: continue
        dets.append({"box": ann["bbox"], "score": ann["confidence"], "super": sc})
    if not dets: continue
    dets = nms(dets)
    scene = Image.open(os.path.join(IMAGE_DIR, img_name)).convert("RGB")
    for d in dets:
        cands = SUPER_TO_LEAVES[d["super"]]
        leaf = cands[0] if len(cands) == 1 else match(classify(draw_box(scene, d["box"]), d["super"], cands), cands)
        cid = leaf_name_to_id.get(leaf)
        if cid is None: continue
        x1, y1, x2, y2 = d["box"]
        predictions.append({"image_id": img_id, "category_id": cid,
                            "bbox": [x1, y1, x2-x1, y2-y1], "score": d["score"]})
        done += 1
    if (fi+1) % 50 == 0:
        print(f"  {fi+1}/{len(files)} images | {done} classified detections")

json.dump(predictions, open(PRED_OUT, "w"))
print(f"\nSaved {len(predictions)} predictions -> {PRED_OUT}")

# ── fine-grained COCO mAP ──
coco_dt = coco_gt.loadRes(predictions)
E = COCOeval(coco_gt, coco_dt, "bbox")
E.evaluate(); E.accumulate(); E.summarize()
print(f"\n=== FULL PIPELINE — fine-grained (leaf) mAP  [Stage-1: {args.folder}] ===")
print(f"  mAP  (0.50:0.95) = {E.stats[0]*100:.2f}")
print(f"  AP50             = {E.stats[1]*100:.2f}")
print(f"  AP75             = {E.stats[2]*100:.2f}")