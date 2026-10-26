"""
Build the LoRA training file from train crops.
Each line: image path + instruction (supercategory + candidate leaves) + target leaf.
Same format works for both Qwen and LLaVA trainers.
"""
import json, os
from collections import defaultdict

CROPS_ROOT = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops"
SPLIT      = "train"
TAXONOMY   = "/home/woody/iwi5/iwi5380h/instances_all.json"
OUT        = os.path.join(CROPS_ROOT, "train_lora.jsonl")
EXCLUDE    = {"gesture"}

with open(TAXONOMY) as f:
    tax = json.load(f)
SUPER_TO_LEAVES = defaultdict(list)
for c in tax["categories"]:
    if c["supercategory"] not in EXCLUDE:
        SUPER_TO_LEAVES[c["supercategory"]].append(c["name"])

records = [json.loads(l) for l in open(os.path.join(CROPS_ROOT, SPLIT, "metadata.jsonl"))]
n = 0
with open(OUT, "w") as out:
    for r in records:
        sc = r["supercategory"]
        cands = SUPER_TO_LEAVES.get(sc, [])
        if len(cands) <= 1:          # skip single-leaf supercats (nothing to learn)
            continue
        cand_str = ", ".join(cands)
        instruction = (f"The image shows a single {sc}. "
                       f"Choose the most accurate category from this list: {cand_str}. "
                       f"Reply with only the exact category name, nothing else.")
        out.write(json.dumps({
            "image":       os.path.join(CROPS_ROOT, SPLIT, r["crop_path"]),
            "instruction": instruction,
            "answer":      r["leaf"],          # target = GT leaf
            "supercategory": sc,
        }) + "\n")
        n += 1
print(f"wrote {n} training examples -> {OUT}")