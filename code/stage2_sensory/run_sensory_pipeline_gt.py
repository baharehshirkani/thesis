"""
SensoryArt ORACLE pipeline: GT person boxes -> Qwen3-VL LoRA gesture classification.
Isolates Stage-2 classification quality with perfect localization.
Scores COCO mAP against gesture_detection/test.json. Compare to full pipeline 21.92.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT_JSON      = "/home/woody/iwi5/iwi5380h/data/annotations/gesture_detection/test.json"  # 16-class GT for scoring
PERSON_JSON  = "/home/woody/iwi5/iwi5380h/data/annotations/test.json"                     # original person boxes
IMAGE_DIR    = "/home/woody/iwi5/iwi5380h/data/images"
BASE_DIR     = "/home/woody/iwi5/iwi5380h/thesis"
MODEL_ID     = "Qwen/Qwen3-VL-4B-Instruct"
ADAPTER      = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops/sensory_qwen_lora_adapter"
PRED_OUT     = os.path.join(BASE_DIR, "sensory_pipeline_gt_preds.json")

CLASSES = ['cooking','dancing','drinking','eating','holding the nose','peeing',
           'playing music','praying','reading','sleeping','smoking','sniffing',
           'textile work','writing','painting','none']

# --- scoring GT (16-class detection format) ---
coco_gt = COCO(GT_JSON)
gt = json.load(open(GT_JSON))
name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
print(f"Scoring GT: {len(gt['images'])} images, {len(gt['annotations'])} anns, {len(gt['categories'])} classes")

# --- person boxes from the ORIGINAL annotations (one per person) ---
person = json.load(open(PERSON_JSON))
pimg_file = {im["id"]: im["file_name"] for im in person["images"]}
persons_by_img = defaultdict(list)
for a in person["annotations"]:
    persons_by_img[a["image_id"]].append(a["bbox"])   # COCO [x,y,w,h]
print(f"Person GT: {sum(len(v) for v in persons_by_img.values())} person boxes")

# map file_name -> scoring image_id (align to the GT used by COCOeval)
score_img_id = {im["file_name"]: im["id"] for im in gt["images"]}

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

# --- classify every GT person box ---
predictions, done = [], 0
for img_id, boxes in persons_by_img.items():
    fn = pimg_file[img_id]
    sid = score_img_id.get(fn)
    if sid is None: continue
    scene = Image.open(os.path.join(IMAGE_DIR, fn)).convert("RGB")
    for x, y, w, h in boxes:
        box_xyxy = [x, y, x + w, y + h]
        g = classify(draw_box(scene, box_xyxy))
        cid = name_to_id.get(g)
        if cid is None: continue
        predictions.append({"image_id": sid, "category_id": cid,
                            "bbox": [x, y, w, h], "score": 1.0})  # GT boxes -> score 1.0
        done += 1
    if done % 100 == 0:
        print(f"  {done} persons classified")

json.dump(predictions, open(PRED_OUT, "w"))
print(f"\nSaved {len(predictions)} predictions -> {PRED_OUT}")

coco_dt = coco_gt.loadRes(predictions)
E = COCOeval(coco_gt, coco_dt, "bbox")
E.evaluate(); E.accumulate(); E.summarize()
print(f"\n=== SensoryArt ORACLE pipeline (GT boxes + Qwen LoRA) ===")
print(f"  mAP  (0.50:0.95) = {E.stats[0]*100:.2f}   (full pipeline: 21.92 | baseline: 45.32)")
print(f"  AP50             = {E.stats[1]*100:.2f}")
print(f"  AP75             = {E.stats[2]*100:.2f}")