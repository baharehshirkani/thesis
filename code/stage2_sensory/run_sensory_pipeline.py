"""
SensoryArt full gesture-detection pipeline.
Stage 1: SAM3 person detections (sensoryart_person_0.3).
Stage 2: Qwen3-VL LoRA classifies each person into one of 16 gesture classes.
Scores COCO mAP against the generated gesture_detection/test.json. Baseline: 45.32.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# --- paths (adjust GT_JSON to where generate_multigesture.py wrote test.json) ---
GT_JSON = "/home/woody/iwi5/iwi5380h/data/annotations/gesture_detection/test.json"
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/data/images"
DET_DIR   = "/home/woody/iwi5/iwi5380h/thesis/sensoryart_person_0.3"
BASE_DIR  = "/home/woody/iwi5/iwi5380h/thesis"
MODEL_ID  = "Qwen/Qwen3-VL-4B-Instruct"
ADAPTER   = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops/sensory_qwen_lora_adapter"
PRED_OUT  = os.path.join(BASE_DIR, "sensory_pipeline_preds.json")

CLASSES = ['cooking','dancing','drinking','eating','holding the nose','peeing',
           'playing music','praying','reading','sleeping','smoking','sniffing',
           'textile work','writing','painting','none']

# --- load GT (already 16-class detection format from Mathias's script) ---
coco_gt = COCO(GT_JSON)
gt = json.load(open(GT_JSON))
img_name_to_id = {im["file_name"]: im["id"] for im in gt["images"]}
# class name -> category_id, straight from the GT categories (guarantees ID match)
name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
print(f"GT: {len(gt['images'])} images, {len(gt['annotations'])} anns, {len(gt['categories'])} classes")

# --- NMS on person boxes (class-agnostic; persons only) ---
def iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xb-xa) * max(0, yb-ya)
    if inter == 0: return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0

def nms(dets, thr=0.5):
    dets = sorted(dets, key=lambda d: d["score"], reverse=True)
    kept, sup = [], set()
    for i in range(len(dets)):
        if i in sup: continue
        kept.append(dets[i])
        for j in range(i+1, len(dets)):
            if j not in sup and iou(dets[i]["box"], dets[j]["box"]) >= thr:
                sup.add(j)
    return kept

# --- Stage 2 model ---
print("Loading Qwen3-VL gesture LoRA ...")
base = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=512*512)
model.eval()

def draw_box(img, box_xyxy):
    im = img.copy()
    line = max(3, int(0.005 * max(im.size)))
    ImageDraw.Draw(im).rectangle([int(v) for v in box_xyxy], outline=(255, 0, 0), width=line)
    return im

def classify(image):
    cand_str = ", ".join(CLASSES)
    prompt_text = (f"The image is a scene with one person marked by a red box. "
                   f"What sensory action is that person performing? "
                   f"Choose exactly one from: {cand_str}. "
                   f"If the person is not performing any of these actions, answer 'none'. "
                   f"Reply with only the action, nothing else.")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": prompt_text}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
    ans = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip().lower()
    for c in CLASSES:
        if ans == c.lower(): return c
    for c in CLASSES:
        if c.lower() in ans or ans in c.lower(): return c
    return "none"

# --- run over person detections ---
files = [f for f in os.listdir(DET_DIR) if f.endswith(".json") and f != "all_detections.json"]
predictions, done = [], 0
for fi, fname in enumerate(files):
    data = json.load(open(os.path.join(DET_DIR, fname)))
    if not isinstance(data, dict): continue
    img_name = data.get("image", fname.replace(".json", ".jpg"))
    img_id = img_name_to_id.get(img_name)
    if img_id is None: continue
    dets = [{"box": a["bbox"], "score": a["confidence"]} for a in data.get("annotations", [])]
    if not dets: continue
    dets = nms(dets)
    scene = Image.open(os.path.join(IMAGE_DIR, img_name)).convert("RGB")
    for d in dets:
        g = classify(draw_box(scene, d["box"]))
        cid = name_to_id.get(g)
        if cid is None: continue
        x1, y1, x2, y2 = d["box"]
        predictions.append({"image_id": img_id, "category_id": cid,
                            "bbox": [x1, y1, x2-x1, y2-y1], "score": d["score"]})
        done += 1
    if (fi+1) % 50 == 0:
        print(f"  {fi+1}/{len(files)} images | {done} classified")

json.dump(predictions, open(PRED_OUT, "w"))
print(f"\nSaved {len(predictions)} predictions -> {PRED_OUT}")

# --- COCO mAP ---
coco_dt = coco_gt.loadRes(predictions)
E = COCOeval(coco_gt, coco_dt, "bbox")
E.evaluate(); E.accumulate(); E.summarize()
print(f"\n=== SensoryArt FULL PIPELINE — gesture-detection mAP ===")
print(f"  mAP  (0.50:0.95) = {E.stats[0]*100:.2f}   (baseline 45.32)")
print(f"  AP50             = {E.stats[1]*100:.2f}")
print(f"  AP75             = {E.stats[2]*100:.2f}")