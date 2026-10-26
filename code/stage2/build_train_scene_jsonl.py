"""
Build LoRA training file using FULL SCENES with the target box drawn in red.
Renders scene images once to disk (so training doesn't redraw every epoch).
"""
import json, os
from collections import defaultdict
from PIL import Image, ImageDraw

CROPS_ROOT = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops"
SPLIT      = "train"
TAXONOMY   = "/home/woody/iwi5/iwi5380h/instances_all.json"
IMAGE_DIR  = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
SCENE_DIR  = os.path.join(CROPS_ROOT, SPLIT, "scenes")
OUT        = os.path.join(CROPS_ROOT, "train_lora_scene.jsonl")
EXCLUDE    = {"gesture"}

os.makedirs(SCENE_DIR, exist_ok=True)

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
        if len(cands) <= 1:
            continue
        scene_path = os.path.join(SCENE_DIR, f"scene_{r['ann_id']}.jpg")
        if not os.path.exists(scene_path):
            img = Image.open(os.path.join(IMAGE_DIR, r["image_file"])).convert("RGB")
            x, y, w, h = r["bbox_xywh"]
            line = max(3, int(0.005 * max(img.size)))
            ImageDraw.Draw(img).rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=line)
            img.save(scene_path, quality=95)
        cand_str = ", ".join(cands)
        instruction = (f"The image is a full scene. One object is marked with a red box. "
                       f"That object is a single {sc}. Choose its most accurate category "
                       f"from this list: {cand_str}. Reply with only the exact category name, nothing else.")
        out.write(json.dumps({
            "image":       scene_path,
            "instruction": instruction,
            "answer":      r["leaf"],
            "supercategory": sc,
        }) + "\n")
        n += 1
print(f"wrote {n} scene training examples -> {OUT}")