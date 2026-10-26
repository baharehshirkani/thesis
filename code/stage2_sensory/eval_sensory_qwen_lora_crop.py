"""
[CROP-ONLY COPY] The fine-tuned model sees the tight person crop instead of the
full scene, so that the contribution of surrounding context can be measured.

Evaluate the SensoryArt gesture LoRA-fine-tuned Qwen3-VL on test crops (crop+scene).
16 classes. Reports overall + per-class accuracy.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

GCROPS   = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops"
SPLIT    = "test"
IMAGE_DIR= "/home/woody/iwi5/iwi5380h/data/images"
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
ADAPTER  = os.path.join(GCROPS, "sensory_qwen_lora_adapter")
OUT_JSONL= os.path.join(GCROPS, "lora_sensory_qwen_crop.jsonl")

CLASSES = ['cooking','dancing','drinking','eating','holding the nose','peeing',
           'playing music','praying','reading','sleeping','smoking','sniffing',
           'textile work','writing','painting','none']

def scene_with_box(image_file, bbox_xywh):
    img = Image.open(os.path.join(IMAGE_DIR, image_file)).convert("RGB")
    x, y, w, h = bbox_xywh
    line = max(3, int(0.005 * max(img.size)))
    ImageDraw.Draw(img).rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=line)
    return img

print("Loading base + LoRA adapter ...")
base = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID, dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
processor = AutoProcessor.from_pretrained(MODEL_ID, max_pixels=512*512)
model.eval()

def classify(image, candidates):
    cand_str = ", ".join(candidates)
    prompt_text = (f"The image shows a single person. "
                   f"What sensory action is that person performing? "
                   f"Choose exactly one from: {cand_str}. "
                   f"If the person is not performing any of these actions, answer 'none'. "
                   f"Reply with only the action, nothing else.")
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

def match(ans, candidates):
    for c in candidates:
        if ans == c.lower(): return c
    for c in candidates:
        if c.lower() in ans or ans in c.lower(): return c
    return "none"

records = [json.loads(l) for l in open(os.path.join(GCROPS, SPLIT, "metadata.jsonl"))]
n = correct = 0
per = defaultdict(lambda: [0, 0])
out = []
for k, r in enumerate(records):
    img = Image.open(os.path.join(GCROPS, SPLIT, r["crop_path"])).convert("RGB")
    pred = match(classify(img, CLASSES), CLASSES)
    ok = (pred == r["leaf"])
    n += 1; correct += int(ok)
    per[r["leaf"]][0] += 1; per[r["leaf"]][1] += int(ok)
    out.append({**r, "pred_leaf": pred, "correct": ok})
    if (k+1) % 100 == 0:
        print(f"  {k+1}/{len(records)}  running acc={correct/n:.3f}")

with open(OUT_JSONL, "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")

print(f"\nSensoryArt gesture LoRA (Qwen crop-only) — {n} crops")
print(f"  overall accuracy : {100*correct/n:.1f}%")
print("\nPer-class:")
for c in CLASSES:
    cnt, ok = per[c]
    if cnt:
        print(f"  {c:<18} {100*ok/cnt:>6.1f}%  ({ok}/{cnt})")