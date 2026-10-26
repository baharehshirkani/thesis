"""
Zero-shot gesture (action) classification with LLaVA-1.6, crop + scene.
Only two actions are present in ODOR data: sniffing, holding the nose.
Reports overall + per-class accuracy vs the majority baseline.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor

GCROPS   = "/home/woody/iwi5/iwi5380h/thesis/stage2_gesture_crops"
SPLIT    = "test"
IMAGE_DIR= "/home/woody/iwi5/iwi5380h/ODOR/images-2"
MODEL_ID = "llava-hf/llava-v1.6-mistral-7b-hf"
OUT_JSONL= os.path.join(GCROPS, "zeroshot_gesture_llava_scene.jsonl")

ACTIONS = ["sniffing", "holding the nose"]   # the only two present

def scene_with_box(image_file, bbox_xywh):
    img = Image.open(os.path.join(IMAGE_DIR, image_file)).convert("RGB")
    x, y, w, h = bbox_xywh
    line = max(3, int(0.005 * max(img.size)))
    ImageDraw.Draw(img).rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=line)
    return img

print("Loading model ...")
model = LlavaNextForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
processor = LlavaNextProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.pad_token = processor.tokenizer.eos_token
model.eval()

def classify(image, candidates):
    cand_str = ", ".join(candidates)
    prompt_text = (f"The image is a scene with one person marked by a red box. "
                   f"What action is that person performing? "
                   f"Choose exactly one from: {cand_str}. "
                   f"Reply with only the action, nothing else.")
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

records = [json.loads(l) for l in open(os.path.join(GCROPS, SPLIT, "metadata.jsonl"))]
n = correct = 0
per = defaultdict(lambda: [0, 0])   # action -> [count, correct]
out = []
for r in records:
    img = scene_with_box(r["image_file"], r["bbox_xywh"])
    pred = match(classify(img, ACTIONS), ACTIONS)
    ok = (pred == r["leaf"])
    n += 1; correct += int(ok)
    per[r["leaf"]][0] += 1; per[r["leaf"]][1] += int(ok)
    out.append({**r, "pred_leaf": pred, "correct": ok})

with open(OUT_JSONL, "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")

# majority baseline
maj = max(per, key=lambda a: per[a][0])
maj_acc = per[maj][0] / n

print(f"\nZero-shot gesture (LLaVA scene)  —  {n} crops")
print(f"  overall accuracy   : {100*correct/n:.1f}%")
print(f"  majority baseline  : {100*maj_acc:.1f}%  (always '{maj}')")
print("\nPer-action:")
for a in sorted(per):
    c, ok = per[a]
    print(f"  {a:<18} {100*ok/c:>6.1f}%  ({ok}/{c})")