"""
[LLAVA STAGE-2 COPY] Same as run_sensory_pipeline_multilabel.py with LLaVA-1.6 in
place of Qwen3-VL as Stage 2, to test whether the model ordering measured on
ground-truth person regions still holds end to end. On ground-truth regions the
fine-tuned LLaVA collapses towards the majority class (macro-F1 4.3 against
Qwen's 38.3), so a drop is expected; the point is to confirm that the selection
made on ground-truth regions transfers.

SensoryArt FULL pipeline, MULTI-LABEL: SAM3 person detections -> LLaVA LoRA predicts
ALL gestures per person -> one prediction box per predicted gesture.
Scores COCO mAP against gesture_detection/test.json. Baseline: 45.32.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
from peft import PeftModel
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

GT_JSON   = "/home/woody/iwi5/iwi5380h/data/annotations/gesture_detection/test.json"
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/data/images"
DET_DIR   = "/home/woody/iwi5/iwi5380h/thesis/sensoryart_person_0.3"
BASE_DIR  = "/home/woody/iwi5/iwi5380h/thesis"
MODEL_ID  = "llava-hf/llava-v1.6-mistral-7b-hf"
ADAPTER   = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops/sensory_llava_lora_adapter"
PRED_OUT  = os.path.join(BASE_DIR, "sensory_pipeline_multilabel_preds_llava.json")

CLASSES = ['cooking','dancing','drinking','eating','holding the nose','peeing',
           'playing music','praying','reading','sleeping','smoking','sniffing',
           'textile work','writing','painting','none']
GESTURES = [c for c in CLASSES if c != "none"]

coco_gt = COCO(GT_JSON)
gt = json.load(open(GT_JSON))
img_name_to_id = {im["file_name"]: im["id"] for im in gt["images"]}
name_to_id = {c["name"]: c["id"] for c in gt["categories"]}
print(f"GT: {len(gt['images'])} images, {len(gt['annotations'])} anns, {len(gt['categories'])} classes")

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

print("Loading LLaVA-1.6 gesture LoRA ...")
base = LlavaNextForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
processor = LlavaNextProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.pad_token = processor.tokenizer.eos_token
model.eval()

def draw_box(img, box_xyxy):
    im = img.copy()
    line = max(3, int(0.005 * max(im.size)))
    ImageDraw.Draw(im).rectangle([int(v) for v in box_xyxy], outline=(255,0,0), width=line)
    return im

def classify_multi(image):
    cand_str = ", ".join(CLASSES)
    prompt_text = (f"The image is a scene with one person marked by a red box. "
                   f"Which sensory actions is that person performing? "
                   f"Choose all that apply from: {cand_str}. "
                   f"If the person performs several actions, list them separated by commas. "
                   f"If the person is not performing any of these actions, answer 'none'. "
                   f"Reply with only the action names, nothing else.")
    prompt = f"[INST] <image>\n{prompt_text} [/INST]"
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
    ans = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip().lower()
    found = [c for c in GESTURES if c.lower() in ans]
    if not found:
        found = ["none"] if "none" in ans else []
    return found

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
        preds = classify_multi(draw_box(scene, d["box"]))
        x1, y1, x2, y2 = d["box"]
        for g in preds:
            cid = name_to_id.get(g)
            if cid is None: continue
            predictions.append({"image_id": img_id, "category_id": cid,
                                "bbox": [x1, y1, x2-x1, y2-y1], "score": d["score"]})
        done += 1
    if (fi+1) % 50 == 0:
        print(f"  {fi+1}/{len(files)} images | {done} persons classified")

json.dump(predictions, open(PRED_OUT, "w"))
print(f"\nSaved {len(predictions)} predictions -> {PRED_OUT}")

coco_dt = coco_gt.loadRes(predictions)
E = COCOeval(coco_gt, coco_dt, "bbox")
E.evaluate(); E.accumulate(); E.summarize()
print(f"\n=== SensoryArt FULL pipeline, MULTI-LABEL (SAM3 + LLaVA LoRA) ===")
print(f"  mAP  (0.50:0.95) = {E.stats[0]*100:.2f}   (Qwen Stage 2: 27.00 | supervised gesture detector: 20.52)")
print(f"  AP50             = {E.stats[1]*100:.2f}")
print(f"  AP75             = {E.stats[2]*100:.2f}")