"""
Build LoRA training file for SensoryArt gesture classification, crop+scene.
Downsamples the majority 'none' class to prevent majority collapse.
"""
import json, os, random
from collections import Counter
from PIL import Image, ImageDraw

GCROPS    = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops"
SPLIT     = "train"
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/data/images"
SCENE_DIR = os.path.join(GCROPS, SPLIT, "scenes")
OUT       = os.path.join(GCROPS, "train_sensory_scene.jsonl")
NONE_CAP  = 200          # keep at most this many 'none' examples

CLASSES = ['cooking','dancing','drinking','eating','holding the nose','peeing',
           'playing music','praying','reading','sleeping','smoking','sniffing',
           'textile work','writing','painting','none']
os.makedirs(SCENE_DIR, exist_ok=True)
cand_str = ", ".join(CLASSES)
random.seed(0)

records = [json.loads(l) for l in open(os.path.join(GCROPS, SPLIT, "metadata.jsonl"))]

# --- downsample 'none' ---
none_recs = [r for r in records if r["leaf"] == "none"]
gest_recs = [r for r in records if r["leaf"] != "none"]
random.shuffle(none_recs)
none_keep = none_recs[:NONE_CAP]
records = gest_recs + none_keep
random.shuffle(records)
print(f"gesture records: {len(gest_recs)}  |  none kept: {len(none_keep)}  |  total: {len(records)}")

n = 0
with open(OUT, "w") as out:
    for r in records:
        scene_path = os.path.join(SCENE_DIR, f"scene_{r['ann_id']}.jpg")
        if not os.path.exists(scene_path):
            img = Image.open(os.path.join(IMAGE_DIR, r["image_file"])).convert("RGB")
            x, y, w, h = r["bbox_xywh"]
            line = max(3, int(0.005 * max(img.size)))
            ImageDraw.Draw(img).rectangle([x, y, x+w, y+h], outline=(255,0,0), width=line)
            img.save(scene_path, quality=95)
        instruction = (f"The image is a scene with one person marked by a red box. "
                       f"What sensory action is that person performing? "
                       f"Choose exactly one from: {cand_str}. "
                       f"If the person is not performing any of these actions, answer 'none'. "
                       f"Reply with only the action, nothing else.")
        out.write(json.dumps({
            "image":       scene_path,
            "instruction": instruction,
            "answer":      r["leaf"],
            "supercategory": "gesture",
        }) + "\n")
        n += 1

# print the resulting class balance
bal = Counter(r["leaf"] for r in records)
print(f"\nwrote {n} training examples -> {OUT}")
print("class balance:")
for c in CLASSES:
    if bal[c]:
        print(f"  {c:<18} {bal[c]}")