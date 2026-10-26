"""
Build SensoryArt gesture crop dataset for Stage 2.
Each person box becomes one crop per gesture (or 'none' if no gesture),
matching the 16-class detection setup of generate_multigesture.py.
"""
import json, os
from collections import defaultdict, Counter
from PIL import Image

IMAGE_DIR = "/home/woody/iwi5/iwi5380h/data/images"
ANN_DIR   = "/home/woody/iwi5/iwi5380h/data/annotations"   # where train/valid/test.json live
OUT_ROOT  = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops"
SPLITS = {"train": "train.json", "valid": "valid.json", "test": "test.json"}

CLASSES = ['cooking','dancing','drinking','eating','holding the nose','peeing',
           'playing music','praying','reading','sleeping','smoking','sniffing',
           'textile work','writing','painting','none']

def norm(g):
    return g.strip().lower()

def build(split, fname):
    d = json.load(open(os.path.join(ANN_DIR, fname)))
    img_file = {im["id"]: im["file_name"] for im in d["images"]}
    anns_by_img = defaultdict(list)
    for a in d["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    crop_dir = os.path.join(OUT_ROOT, split, "crops")
    os.makedirs(crop_dir, exist_ok=True)

    records, skipped = [], 0
    counts = Counter()
    for img_id, anns in anns_by_img.items():
        fn = img_file[img_id]
        try:
            img = Image.open(os.path.join(IMAGE_DIR, fn)).convert("RGB")
        except Exception:
            skipped += len(anns); continue
        W, H = img.size
        for a in anns:
            x, y, w, h = a["bbox"]
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(W, int(x + w)), min(H, int(y + h))
            if x2 <= x1 or y2 <= y1:
                skipped += 1; continue

            # gestures list -> one record per gesture, or 'none'
            gestures = [norm(g) for g in a.get("gestures", []) if norm(g) in CLASSES]
            if not gestures:
                gestures = ["none"]

            crop_name = f"{split}_{a['id']}.jpg"
            crop_saved = False
            for g in gestures:
                if not crop_saved:
                    img.crop((x1, y1, x2, y2)).save(
                        os.path.join(crop_dir, crop_name), quality=95)
                    crop_saved = True
                records.append({
                    "crop_path":   os.path.join("crops", crop_name),
                    "image_file":  fn,
                    "bbox_xywh":   [x, y, w, h],
                    "leaf":        g,               # the gesture (target)
                    "supercategory": "gesture",
                    "ann_id":      a["id"],
                    "image_id":    img_id,
                })
                counts[g] += 1

    meta = os.path.join(OUT_ROOT, split, "metadata.jsonl")
    with open(meta, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"[{split}] records: {len(records)}  skipped: {skipped}")
    for c in CLASSES:
        if counts[c]:
            print(f"    {c:<18} {counts[c]}")
    print()

for split, fname in SPLITS.items():
    build(split, fname)