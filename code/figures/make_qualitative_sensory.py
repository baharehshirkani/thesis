"""
Qualitative figures for SensoryArt: ground truth vs Stage 1 vs full pipeline.

  (a) ground truth  - annotated persons with their gesture label(s)
  (b) Stage 1       - persons localized zero-shot from the prompt "person"
  (c) full pipeline - the same persons with the gesture(s) Stage 2 assigned

Mirrors make_qualitative.py for the object task. No GPU.
"""
import argparse, json, os
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

BASE      = "/home/woody/iwi5/iwi5380h"
IMAGE_DIR = f"{BASE}/data/images"
GEST_GT   = f"{BASE}/data/annotations/gesture_detection/test.json"
PERSON_GT = f"{BASE}/data/annotations/test.json"
STAGE1    = f"{BASE}/thesis/sensoryart_person_0.3"
PIPELINE  = f"{BASE}/thesis/sensory_pipeline_multilabel_preds_crop.json"
OUT_DIR   = f"{BASE}/thesis/thesis-templates-master/figures"
FONTS     = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"]

GT_COLOUR, PRED_COLOUR = (232, 119, 34), (60, 110, 200)
CONF_MIN = 0.5

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--images", nargs="*", default=None)
ap.add_argument("--min-persons", type=int, default=2)
ap.add_argument("--max-persons", type=int, default=6)
ap.add_argument("--gestures-only", action="store_true",
                help="only images in which at least two persons carry a gesture")
args = ap.parse_args()
os.makedirs(OUT_DIR, exist_ok=True)


def load_font(size):
    for p in FONTS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw(img, items, colour):
    im = img.copy(); d = ImageDraw.Draw(im)
    scale = max(im.size) / 700
    width = max(2, int(2 * scale)); font = load_font(max(11, int(13 * scale)))
    for (x1, y1, x2, y2), label in items:
        d.rectangle([x1, y1, x2, y2], outline=colour, width=width)
        if not label:
            continue
        tw, th = d.textbbox((0, 0), label, font=font)[2:]
        ty = y1 - th - 4 if y1 - th - 4 > 0 else y1
        d.rectangle([x1, ty, x1 + tw + 8, ty + th + 4], fill=colour)
        d.text((x1 + 4, ty + 2), label, fill=(255, 255, 255), font=font)
    return im


gt = json.load(open(GEST_GT))
cat = {c["id"]: c["name"] for c in gt["categories"]}
img_name = {im["id"]: im["file_name"] for im in gt["images"]}
name_id  = {v: k for k, v in img_name.items()}

# several gestures can share one box: collect them per box
gt_by_img = defaultdict(lambda: defaultdict(list))
for a in gt["annotations"]:
    x, y, w, h = a["bbox"]
    gt_by_img[a["image_id"]][(x, y, x + w, y + h)].append(cat[a["category_id"]])

stage1 = defaultdict(list)
for fn in os.listdir(STAGE1):
    if not fn.endswith(".json") or fn == "all_detections.json":
        continue
    d = json.load(open(os.path.join(STAGE1, fn)))
    if not isinstance(d, dict):
        continue
    iid = name_id.get(d.get("image", ""))
    if iid is None:
        continue
    for a in d.get("annotations", []):
        if a["confidence"] >= CONF_MIN:
            stage1[iid].append((tuple(a["bbox"]), "person"))

pipe = defaultdict(lambda: defaultdict(list))
for p in json.load(open(PIPELINE)):
    if p["score"] >= CONF_MIN:
        x, y, w, h = p["bbox"]
        pipe[p["image_id"]][(x, y, x + w, y + h)].append(cat.get(p["category_id"], "?"))

if args.images:
    chosen = [name_id[n] for n in args.images if n in name_id]
else:
    scored = []
    for iid, boxes in gt_by_img.items():
        n_gesture = sum(1 for gs in boxes.values() if gs != ["none"])
        if not (args.min_persons <= len(boxes) <= args.max_persons):
            continue
        if args.gestures_only and n_gesture < 2:
            continue
        if not pipe.get(iid) or not stage1.get(iid):
            continue
        hits = sum(1 for b, gs in pipe[iid].items()
                   if b in boxes and set(gs) & set(boxes[b]))
        scored.append((hits, n_gesture, iid))
    scored.sort(reverse=True)
    chosen = [i for _, _, i in scored[:args.n]]

print(f"rendering {len(chosen)} SensoryArt images into {OUT_DIR}")
for rank, iid in enumerate(chosen, 1):
    fn = img_name[iid]
    img = Image.open(os.path.join(IMAGE_DIR, fn)).convert("RGB")
    stem = f"sensory{rank}"
    draw(img, [(b, ", ".join(g)) for b, g in gt_by_img[iid].items()],
         GT_COLOUR).save(f"{OUT_DIR}/{stem}_a_gt.png")
    draw(img, stage1[iid], PRED_COLOUR).save(f"{OUT_DIR}/{stem}_b_stage1.png")
    draw(img, [(b, ", ".join(g)) for b, g in pipe[iid].items()],
         PRED_COLOUR).save(f"{OUT_DIR}/{stem}_c_pipeline.png")
    print(f"  {stem}: {fn}  gt_persons={len(gt_by_img[iid])} "
          f"stage1={len(stage1[iid])} pipeline={len(pipe[iid])}")
    print(f"      GT: {[(', '.join(g)) for g in gt_by_img[iid].values()]}")
    print(f"      PR: {[(', '.join(g)) for g in pipe[iid].values()]}")
