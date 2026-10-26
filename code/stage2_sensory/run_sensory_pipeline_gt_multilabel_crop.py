"""
[CROP-ONLY COPY] Stage 2 sees the tight person crop rather than the full scene
with the box drawn on it, matching the crop-only pipeline, so that the oracle
stays comparable to the deployed system.

SensoryArt ORACLE pipeline, MULTI-LABEL: GT person boxes -> Qwen LoRA predicts
ALL gestures per person -> one prediction box per predicted gesture.
Matches the multi-gesture GT and the baseline's evaluation.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT_JSON     = "/home/woody/iwi5/iwi5380h/data/annotations/gesture_detection/test.json"
PERSON_JSON = "/home/woody/iwi5/iwi5380h/data/annotations/test.json"
IMAGE_DIR   = "/home/woody/iwi5/iwi5380h/data/images"
BASE_DIR    = "/home/woody/iwi5/iwi5380h/thesis"
MODEL_ID    = "Qwen/Qwen3-VL-4B-Instruct"
ADAPTER     = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops/sensory_qwen_lora_adapter"
PRED_OUT    = os.path.join(BASE_DIR, "sensory_pipeline_gt_multilabel_preds_crop.json")

CLASSES = ['cooking','dancing','drinking','eating','holding the nose','peeing',
           'playing music','praying','reading','sleeping','smoking','sniffing',
           'textile work','writing','painting','none']
GESTURES = [c for c in CLASSES if c != "none"]

coco_gt = COCO(GT_JSON)
gt = json.load(open(GT_JSON))
name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
score_img_id = {im["file_name"]: im["id"] for im in gt["images"]}

person = json.load(open(PERSON_JSON))
pimg_file = {im["id"]: im["file_name"] for im in person["images"]}
persons_by_img = defaultdict(list)
for a in person["annotations"]:
    persons_by_img[a["image_id"]].append(a["bbox"])

print("Loading Qwen3-VL gesture LoRA ...")
base = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=512*512)
model.eval()

def draw_box(img, box_xyxy):
    """Crop-only variant: return the region itself rather than the marked scene."""
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.width, x2), min(img.height, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return img
    return img.crop((x1, y1, x2, y2))

def classify_multi(image):
    cand_str = ", ".join(CLASSES)
    prompt_text = (f"The image shows a single person. "
                   f"Which sensory actions is that person performing? "
                   f"Choose all that apply from: {cand_str}. "
                   f"If the person performs several actions, list them separated by commas. "
                   f"If the person is not performing any of these actions, answer 'none'. "
                   f"Reply with only the action names, nothing else.")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": prompt_text}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
    ans = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip().lower()
    # parse possibly-multiple gestures
    found = []
    for c in GESTURES:
        if c.lower() in ans:
            found.append(c)
    if not found:
        found = ["none"] if "none" in ans else []
    return found

predictions, done = [], 0
for img_id, boxes in persons_by_img.items():
    fn = pimg_file[img_id]
    sid = score_img_id.get(fn)
    if sid is None: continue
    scene = Image.open(os.path.join(IMAGE_DIR, fn)).convert("RGB")
    for x, y, w, h in boxes:
        preds = classify_multi(draw_box(scene, [x, y, x+w, y+h]))
        for g in preds:                          # one prediction box per predicted gesture
            cid = name_to_id.get(g)
            if cid is None: continue
            predictions.append({"image_id": sid, "category_id": cid,
                                "bbox": [x, y, w, h], "score": 1.0})
        done += 1
    if done % 100 == 0:
        print(f"  {done} persons classified")

json.dump(predictions, open(PRED_OUT, "w"))
print(f"\nSaved {len(predictions)} predictions -> {PRED_OUT}")

coco_dt = coco_gt.loadRes(predictions)
E = COCOeval(coco_gt, coco_dt, "bbox")
E.evaluate(); E.accumulate(); E.summarize()
print(f"\n=== SensoryArt ORACLE, MULTI-LABEL, CROP-ONLY (GT boxes + Qwen LoRA) ===")
print(f"  mAP  (0.50:0.95) = {E.stats[0]*100:.2f}   (crop+scene oracle: 34.12 | crop-only pipeline: 30.24)")
print(f"  AP50             = {E.stats[1]*100:.2f}")
print(f"  AP75             = {E.stats[2]*100:.2f}")