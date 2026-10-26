"""
Build LoRA training file for gesture (action) classification, crop + scene.
Renders each train gesture scene with the person box in red.
"""
import json, os
from PIL import Image, ImageDraw

GCROPS    = "/home/woody/iwi5/iwi5380h/thesis/stage2_gesture_crops"
SPLIT     = "train"
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
SCENE_DIR = os.path.join(GCROPS, SPLIT, "scenes")
OUT       = os.path.join(GCROPS, "train_gesture_scene.jsonl")

ACTIONS = ["sniffing", "holding the nose"]
os.makedirs(SCENE_DIR, exist_ok=True)

records = [json.loads(l) for l in open(os.path.join(GCROPS, SPLIT, "metadata.jsonl"))]
cand_str = ", ".join(ACTIONS)
n = 0
with open(OUT, "w") as out:
    for r in records:
        scene_path = os.path.join(SCENE_DIR, f"scene_{r['ann_id']}.jpg")
        if not os.path.exists(scene_path):
            img = Image.open(os.path.join(IMAGE_DIR, r["image_file"])).convert("RGB")
            x, y, w, h = r["bbox_xywh"]
            line = max(3, int(0.005 * max(img.size)))
            ImageDraw.Draw(img).rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=line)
            img.save(scene_path, quality=95)
        instruction = (f"The image is a scene with one person marked by a red box. "
                       f"What action is that person performing? "
                       f"Choose exactly one from: {cand_str}. "
                       f"Reply with only the action, nothing else.")
        out.write(json.dumps({
            "image":       scene_path,
            "instruction": instruction,
            "answer":      r["leaf"],
            "supercategory": "gesture",
        }) + "\n")
        n += 1
print(f"wrote {n} gesture scene training examples -> {OUT}")
