"""
Zero-shot Stage-2 classification with Qwen3-VL (crop-only), using the OFFICIAL
ODOR taxonomy (139 categories) for the candidate lists.

Identical to zeroshot_qwen_croponly.py except for one thing: the original
builds candidates from instances_all.json - the raw 227-category vocabulary
from before ODOR's filtering - so the model also chooses among 83 names that
do not exist in the evaluated dataset (e.g. mammal: 28 candidates instead of
14). Here the candidates are the 139 official categories, which is also the
label space the supervised baseline predicts over.

At the end it prints a per-supercategory comparison against the original run
(stage2_crops/zeroshot_qwen_croponly.jsonl).

Note: supercategories with a single official leaf (e.g. misc, clothing) are
decided without calling the model and are therefore trivially correct. This is
legitimate under the official task, but it inflates the difference for those
rows, so the comparison is also reported excluding them.
"""
import json, os
from collections import defaultdict
import torch
from PIL import Image
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

CROPS_ROOT = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops"
SPLIT      = "test"
TAXONOMY   = "/home/woody/iwi5/iwi5380h/instances_train.json"   # official 139
RAW_TAX    = "/home/woody/iwi5/iwi5380h/instances_all.json"     # raw 227 (for the report)
MODEL_ID   = "Qwen/Qwen3-VL-4B-Instruct"
OUT_JSONL  = os.path.join(CROPS_ROOT, "zeroshot_qwen_croponly_official.jsonl")
ORIG_JSONL = os.path.join(CROPS_ROOT, "zeroshot_qwen_croponly.jsonl")
EXCLUDE    = {"gesture"}


def leaves_by_super(path):
    with open(path) as f:
        tax = json.load(f)
    out = defaultdict(list)
    for c in tax["categories"]:
        if c["supercategory"] not in EXCLUDE:
            out[c["supercategory"]].append(c["name"])
    return out


SUPER_TO_LEAVES = leaves_by_super(TAXONOMY)
RAW_LEAVES = leaves_by_super(RAW_TAX)
print(f"candidate taxonomy: {TAXONOMY}")
print(f"  {sum(len(v) for v in SUPER_TO_LEAVES.values())} official leaves "
      f"(raw vocabulary had {sum(len(v) for v in RAW_LEAVES.values())})\n")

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
    prompt = (f"The image shows a single {supercat}. "
              f"Choose the most accurate category from this list: {cand_str}. "
              f"Reply with only the exact category name, nothing else.")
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

print(f"\nQwen3-VL zero-shot (crop only) - OFFICIAL 139-category candidates")
print(f"  crops evaluated : {n}")
print(f"  leaf accuracy   : {100*correct/n:.1f}%")

# ---- side-by-side with the original (raw 227-category) run ----------------
if os.path.exists(ORIG_JSONL):
    orig = defaultdict(lambda: [0, 0])
    for l in open(ORIG_JSONL):
        r = json.loads(l)
        orig[r["supercategory"]][0] += 1
        orig[r["supercategory"]][1] += int(r["correct"])

    tot_o = sum(v[1] for v in orig.values()); n_o = sum(v[0] for v in orig.values())
    print(f"\n=== comparison: raw candidates (original) vs official candidates ===")
    print(f"{'supercategory':20} {'cands raw->off':>15} {'raw':>7} {'official':>9} {'diff':>7}")
    print("-" * 62)
    multi_o = multi_n = multi_ok_o = multi_ok_n = 0
    for sc in sorted(per):
        m, ok = per[sc]
        mo, oko = orig.get(sc, [0, 0])
        a_o = 100 * oko / mo if mo else float("nan")
        a_n = 100 * ok / m
        c_raw, c_off = len(RAW_LEAVES.get(sc, [])), len(SUPER_TO_LEAVES.get(sc, []))
        flag = "  (1 cand: trivial)" if c_off == 1 else ""
        print(f"{sc:20} {c_raw:>6} -> {c_off:<5} {a_o:>6.1f}% {a_n:>8.1f}% "
              f"{a_n - a_o:>+6.1f}{flag}")
        if c_off > 1:
            multi_o += mo; multi_ok_o += oko; multi_n += m; multi_ok_n += ok
    print("-" * 62)
    print(f"{'OVERALL':20} {'':>15} {100*tot_o/n_o:>6.1f}% {100*correct/n:>8.1f}% "
          f"{100*correct/n - 100*tot_o/n_o:>+6.1f}")
    if multi_n:
        print(f"{'excl. 1-cand rows':20} {'':>15} {100*multi_ok_o/multi_o:>6.1f}% "
              f"{100*multi_ok_n/multi_n:>8.1f}% "
              f"{100*multi_ok_n/multi_n - 100*multi_ok_o/multi_o:>+6.1f}")
else:
    print(f"\n(original result {ORIG_JSONL} not found - no comparison)")
