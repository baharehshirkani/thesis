"""
Evaluate the LoRA-fine-tuned LLaVA-1.6 on test crops (crop-only).
Each test crop is classified among the leaves of its GT supercategory,
then compared to the GT leaf. Reports leaf accuracy overall + per supercategory.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
from peft import PeftModel

CROPS_ROOT = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops"
SPLIT      = "test"
TAXONOMY   = "/home/woody/iwi5/iwi5380h/instances_train.json"   # OFFICIAL 139 (was instances_all.json, raw 227)
MODEL_ID   = "llava-hf/llava-v1.6-mistral-7b-hf"
ADAPTER    = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops/llava_lora_adapter"
OUT_JSONL  = os.path.join(CROPS_ROOT, "lora_llava_croponly_official.jsonl")
EXCLUDE    = {"gesture"}

# candidate leaves per supercategory, straight from the GT taxonomy
with open(TAXONOMY) as f:
    tax = json.load(f)
SUPER_TO_LEAVES = defaultdict(list)
for c in tax["categories"]:
    if c["supercategory"] not in EXCLUDE:
        SUPER_TO_LEAVES[c["supercategory"]].append(c["name"])

# Keep the RAW file's order (alphabetical within each supercategory) and only
# drop the non-official names, so the candidate list differs from the original
# run in content but not in ordering (the models are sensitive to list position).
_RAW_ORDER = {c["name"]: i for i, c in enumerate(
    json.load(open("/home/woody/iwi5/iwi5380h/instances_all.json"))["categories"])}
for _sc in SUPER_TO_LEAVES:
    SUPER_TO_LEAVES[_sc].sort(key=lambda n: _RAW_ORDER.get(n, 10**6))

print("Loading base + LoRA adapter ...")
base = LlavaNextForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
processor = LlavaNextProcessor.from_pretrained(MODEL_ID)
processor.tokenizer.pad_token = processor.tokenizer.eos_token
model.eval()

def classify(image, supercat, candidates):
    cand_str = ", ".join(candidates)
    prompt_text = (f"The image shows a single {supercat}. "
                   f"Choose the most accurate category from this list: {cand_str}. "
                   f"Reply with only the exact category name, nothing else.")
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
        img = Image.open(os.path.join(CROPS_ROOT, SPLIT, r["crop_path"])).convert("RGB")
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

print(f"\nLLaVA-1.6 LoRA fine-tuned (crop only)")
print(f"  crops evaluated : {n}")
print(f"  leaf accuracy   : {100*correct/n:.1f}%   (zero-shot crop-only: 34.9%)")
print("\nPer-supercategory:")
for sc in sorted(per):
    m, ok = per[sc]
    print(f"  {sc:<20} {100*ok/m:>6.1f}%  ({ok}/{m})")

print("\n[candidates: OFFICIAL 139-category taxonomy]")
from compare_official import compare
compare("lora_llava_croponly")
