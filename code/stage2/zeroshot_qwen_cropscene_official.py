"""
[OFFICIAL-TAXONOMY COPY] Same as zeroshot_qwen_cropscene.py, but Stage-2 candidates come
from instances_train.json (official 139) instead of instances_all.json (raw 227).

Zero-shot Stage-2 classification with Qwen3-VL (crop-only).
Each test crop is classified among the leaves of its GT supercategory,
then compared to the GT leaf. Reports leaf accuracy overall + per supercategory.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

from PIL import Image, ImageDraw

IMAGE_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
CROPS_ROOT = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops"
SPLIT      = "test"
TAXONOMY   = "/home/woody/iwi5/iwi5380h/instances_train.json"   # OFFICIAL 139 (was instances_all.json, raw 227)
MODEL_ID   = "Qwen/Qwen3-VL-4B-Instruct"
OUT_JSONL = os.path.join(CROPS_ROOT, "zeroshot_qwen_cropscene_official.jsonl")
EXCLUDE    = {"gesture"}

def scene_with_box(image_file, bbox_xywh):
    img = Image.open(os.path.join(IMAGE_DIR, image_file)).convert("RGB")
    x, y, w, h = bbox_xywh
    line = max(3, int(0.005 * max(img.size)))
    ImageDraw.Draw(img).rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=line)
    return img


# candidate leaves per supercategory, straight from the GT taxonomy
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

print("Loading model ...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID, dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(MODEL_ID)
model.eval()

def classify(image, supercat, candidates):
    cand_str = ", ".join(candidates)
    prompt = (f"The image is a full scene. One object is marked with a red box. "
              f"That object is a single {supercat}. Choose its most accurate category "
              f"from this list: {cand_str}. Reply with only the exact category name, nothing else.")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text",  "text": prompt}]}]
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
    return ans   # unmatched -> wrong

records = [json.loads(l) for l in open(os.path.join(CROPS_ROOT, SPLIT, "metadata.jsonl"))]
n = correct = 0
per = defaultdict(lambda: [0, 0])
out = []
for k, r in enumerate(records):
    sc = r["supercategory"]
    cands = SUPER_TO_LEAVES.get(sc, [])
    if not cands:
        continue
    if len(cands) == 1:
        pred = cands[0]
    else:
        img = scene_with_box(r["image_file"], r["bbox_xywh"])
        pred = match(classify(img, sc, cands), cands)
    ok = (pred == r["leaf"])
    n += 1; correct += int(ok)
    per[sc][0] += 1; per[sc][1] += int(ok)
    out.append({**r, "pred_leaf": pred, "correct": ok})
    if (k + 1) % 200 == 0:
        print(f"  {k+1}/{len(records)}  running acc={correct/n:.3f}")

with open(OUT_JSONL, "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")

print(f"\nQwen3-VL zero-shot (crop only)")
print(f"  crops evaluated : {n}")
print(f"  leaf accuracy   : {100*correct/n:.1f}%")
print("\nPer-supercategory:")
for sc in sorted(per):
    m, ok = per[sc]
    print(f"  {sc:<20} {100*ok/m:>6.1f}%  ({ok}/{m})")

print("\n[candidates: OFFICIAL 139-category taxonomy]")
from compare_official import compare
compare("zeroshot_qwen_cropscene")
