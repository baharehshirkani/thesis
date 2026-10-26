"""
Draw SAM3 person detections on SensoryArt images for visual inspection.
Reads the JSONs already produced by sam3_person_sensoryart.py — no re-detection.
"""
import json, os
from PIL import Image, ImageDraw

IMAGE_DIR = "/home/woody/iwi5/iwi5380h/data/images"
DET_DIR   = "/home/woody/iwi5/iwi5380h/thesis/sensoryart_person_0.3"
OUT_DIR   = "/home/woody/iwi5/iwi5380h/thesis/sensoryart_person_0.3_viz"
LIMIT     = None   # set to e.g. 50 to only render the first 50, or None for all

os.makedirs(OUT_DIR, exist_ok=True)
files = sorted(f for f in os.listdir(DET_DIR) if f.endswith(".json"))
if LIMIT:
    files = files[:LIMIT]

for k, fname in enumerate(files):
    data = json.load(open(os.path.join(DET_DIR, fname)))
    img_name = data.get("image", fname.replace(".json", ".jpg"))
    path = os.path.join(IMAGE_DIR, img_name)
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        print(f"  skip {img_name}: {e}"); continue

    draw = ImageDraw.Draw(img)
    line = max(3, int(0.004 * max(img.size)))
    for det in data.get("annotations", []):
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        conf = det.get("confidence", 0.0)
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=line)
        draw.text((x1, max(0, y1 - 15)), f"person {conf:.2f}", fill=(255, 0, 0))

    img.save(os.path.join(OUT_DIR, img_name), quality=95)
    if (k + 1) % 100 == 0:
        print(f"  {k+1}/{len(files)} rendered")

print(f"Done. Annotated images in {OUT_DIR}")