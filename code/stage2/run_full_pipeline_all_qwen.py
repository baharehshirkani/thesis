"""
[QWEN STAGE-2 COPY] Same as run_full_pipeline_all_official.py, but Stage 2 is the
fine-tuned Qwen3-VL classifier instead of LLaVA-1.6. This tests whether the model
ordering established on ground-truth crops still holds on the noisier regions that
Stage 1 actually produces, which the ground-truth-crop evaluation cannot answer:
a large share of those regions contain no annotated object at all.

[OFFICIAL-CANDIDATES COPY] Stage-2 candidate lists = official 139 categories
(raw order kept). SAM 3 prompt->supercategory mapping still uses the raw
vocabulary, because the Stage-1 runs were prompted with it.

Full two-stage pipeline — ALL 21 supercategories (gesture included).
Objects: LLaVA scene-LoRA -> leaf.  Gesture: person boxes -> zero-shot action.
Output: COCO fine-grained mAP over all leaf categories (comparable to baseline 22.6).
"""
import json, os, argparse
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT_JSON   = "/home/woody/iwi5/iwi5380h/instances_test.json"
TAXONOMY  = "/home/woody/iwi5/iwi5380h/instances_all.json"    # raw: prompt mapping only
OFF_TAX   = "/home/woody/iwi5/iwi5380h/instances_train.json"   # OFFICIAL 139 -> Stage-2 candidates
BASE_DIR  = "/home/woody/iwi5/iwi5380h/thesis"
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
MODEL_ID  = "Qwen/Qwen3-VL-4B-Instruct"
OBJ_ADAPT = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops/qwen_lora_scene_adapter"
MAPPING   = "/home/woody/iwi5/iwi5380h/thesis/code/prompt_to_supercat.json"

GESTURE_ACTIONS = ["sniffing", "holding the nose"]   # only 2 populated

parser = argparse.ArgumentParser()
parser.add_argument("--folder", default="hybrid_threshold_0.3_correction")
args, _ = parser.parse_known_args()
PRED_OUT = os.path.join(BASE_DIR, f"pipeline_all_preds_{args.folder}_official_qwen.json")

# ── taxonomy: supercategory -> leaf names (candidates) ──
with open(TAXONOMY) as f:
    tax = json.load(f)
SUPER_TO_LEAVES = defaultdict(list)
for c in json.load(open(OFF_TAX))["categories"]:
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

# ── prompt -> supercategory (feeder-specific) ──
if "leaf" in args.folder:
    prompt_to_super = {c["name"]: c["supercategory"] for c in tax["categories"]}
    prompt_to_super["reptile"]   = "reptile/amphibia"
    prompt_to_super["amphibian"] = "reptile/amphibia"
else:
    with open(MAPPING) as f:
        prompt_to_super = json.load(f)   # already has "person" -> "gesture"

# ── leaf-level COCO GT from TEST file, ALL categories (gesture kept) ──
with open(GT_JSON) as f:
    gt = json.load(f)
img_name_to_id = {im["file_name"]: im["id"] for im in gt["images"]}
gt_cats = [{"id": c["id"], "name": c["name"], "supercategory": c["supercategory"]}
           for c in gt["categories"]]                       # no exclusion
leaf_name_to_id = {c["name"]: c["id"] for c in gt_cats}
gt_anns, aid = [], 1
for a in gt["annotations"]:
    gt_anns.append({"id": aid, "image_id": a["image_id"], "category_id": a["category_id"],
                    "bbox": a["bbox"], "area": a.get("area", a["bbox"][2]*a["bbox"][3]),
                    "iscrowd": a.get("iscrowd", 0)})
    aid += 1
gt_path = os.path.join(BASE_DIR, "leaf_gt_all.json")
json.dump({"images": gt["images"], "categories": gt_cats, "annotations": gt_anns}, open(gt_path, "w"))
coco_gt = COCO(gt_path)
print(f"Leaf categories (all): {len(gt_cats)} | GT anns: {len(gt_anns)}")

# ── NMS (per image per supercategory) ──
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

# ── Stage-2 model (object LoRA adapter) ──
print("Loading Qwen3-VL object scene-LoRA ...")
base = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID, dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, OBJ_ADAPT)
processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=512*512)
model.eval()

def draw_box(img, box_xyxy):
    im = img.copy()
    line = max(3, int(0.005 * max(im.size)))
    ImageDraw.Draw(im).rectangle([int(v) for v in box_xyxy], outline=(255, 0, 0), width=line)
    return im

def generate(image, prompt_text):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": prompt_text}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip().lower()

def classify_object(image, supercat, cands):
    cand_str = ", ".join(cands)
    return generate(image, f"The image is a full scene. One object is marked with a red box. "
                    f"That object is a single {supercat}. Choose its most accurate category "
                    f"from this list: {cand_str}. Reply with only the exact category name, nothing else.")

def classify_gesture(image, cands):
    cand_str = ", ".join(cands)
    return generate(image, f"The image is a scene with one person marked by a red box. "
                    f"What action is that person performing? Choose exactly one from: {cand_str}. "
                    f"Reply with only the action, nothing else.")

def match(ans, cands):
    for c in cands:
        if ans == c.lower(): return c
    for c in cands:
        if c.lower() in ans or ans in c.lower(): return c
    return ans

# ── run pipeline ──
sam_dir = os.path.join(BASE_DIR, args.folder)
files = [f for f in os.listdir(sam_dir) if f.endswith(".json") and f != "all_detections.json"]
predictions, done = [], 0
for fi, fname in enumerate(files):
    data = json.load(open(os.path.join(sam_dir, fname)))
    if not isinstance(data, dict): continue
    img_name = data.get("image", fname.replace(".json", ".jpg"))
    img_id = img_name_to_id.get(img_name)
    if img_id is None: continue
    dets = []
    for ann in data.get("annotations", []):
        sc = prompt_to_super.get(ann["class_name"])
        if sc is None: continue
        dets.append({"box": ann["bbox"], "score": ann["confidence"], "super": sc})
    if not dets: continue
    dets = nms(dets)
    scene = Image.open(os.path.join(IMAGE_DIR, img_name)).convert("RGB")
    for d in dets:
        if d["super"] == "gesture":
            leaf = match(classify_gesture(draw_box(scene, d["box"]), GESTURE_ACTIONS), GESTURE_ACTIONS)
        else:
            cands = SUPER_TO_LEAVES[d["super"]]
            leaf = cands[0] if len(cands) == 1 else match(
                classify_object(draw_box(scene, d["box"]), d["super"], cands), cands)
        cid = leaf_name_to_id.get(leaf)
        if cid is None: continue
        x1, y1, x2, y2 = d["box"]
        predictions.append({"image_id": img_id, "category_id": cid,
                            "bbox": [x1, y1, x2-x1, y2-y1], "score": d["score"]})
        done += 1
    if (fi+1) % 50 == 0:
        print(f"  {fi+1}/{len(files)} images | {done} classified")

json.dump(predictions, open(PRED_OUT, "w"))
print(f"\nSaved {len(predictions)} predictions -> {PRED_OUT}")

coco_dt = coco_gt.loadRes(predictions)
E = COCOeval(coco_gt, coco_dt, "bbox")
E.evaluate(); E.accumulate(); E.summarize()
print(f"\n=== FULL PIPELINE, QWEN Stage 2, OFFICIAL candidates (ALL classes, gesture incl.) — [Stage-1: {args.folder}] ===")
print(f"  mAP  (0.50:0.95) = {E.stats[0]*100:.2f}   (LLaVA Stage 2: 13.40 leaf-only / 11.07 hybrid | baseline 22.6)")
print(f"  AP50             = {E.stats[1]*100:.2f}")
print(f"  AP75             = {E.stats[2]*100:.2f}")