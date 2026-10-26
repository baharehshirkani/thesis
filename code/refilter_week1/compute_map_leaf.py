"""
Compute COCO mAP for SAM3 Stage 1 output at supercategory level.
Reports: mAP (IoU 0.50:0.95), AP50, AP75 for each confidence threshold.

Supervisor baseline to beat: 32.5 supercategory mAP.
"""

import json
import os
import csv
import tempfile

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ── paths ───────────────────────────────────────────────────────────────────
GT_JSON    = "/home/woody/iwi5/iwi5380h/instances_test.json"
BASE_DIR   = "/home/woody/iwi5/iwi5380h/thesis"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
OUT_CSV    = os.path.join(BASE_DIR, "map_evaluation.csv")

# ── SAM3 prompt → GT supercategory ─────────────────────────────────────────
_LEAF_GROUPS = {
    "bird": ["bird"],
    "clothing": ["belt", "gloves"],
    "drinking vessel": ["barrel", "beer stein", "bottle", "carafe", "chalice",
        "cocoa pot", "coconut drink", "coffeepot", "cup", "drinking vessel",
        "ewer", "flacon", "glass with stem", "glass without stem",
        "jan steen jug", "jug", "milk can", "milk jug", "pot", "samovar",
        "teapot", "wine bottle"],
    "fish": ["fish", "whale"],
    "flower": ["agapanthus", "anemone", "bellflower", "calla lily", "carnation",
        "chess flower", "chrysanthemum", "columbine", "cornflower", "daffodil",
        "dahlia", "daisy", "dandelion", "delphinium", "epidendrum", "flower",
        "forget-me-not", "galanthus", "geranium", "gerbera", "heliotrope",
        "hibiscus", "hyacinth", "iris", "jasmine", "lavender", "lilac", "lily",
        "lily of the valley", "matthiola", "neroli", "peony", "petunia",
        "poppy", "ranunculus", "rose", "snowflake", "sunflower", "tulip",
        "violet"],
    "food": ["bread", "cheese", "chestnut", "cocoa", "cookie", "herbs", "meat"],
    "fruit": ["apple", "apricot", "banana", "blackberry", "cherry", "currant",
        "fig", "fruit", "gooseberry", "grapes", "lemon", "melon", "orange",
        "peach", "pear", "physalis", "pineapple", "plum", "pomegranate",
        "quince", "raspberry", "rosehip", "strawberry", "tangerine"],
    "insect": ["ant", "bee", "bug", "butterfly", "caterpillar", "cocoon",
        "dragonfly", "fly", "grasshopper", "insect", "maggot", "moth", "spider"],
    "invertebrate": ["snail", "worm"],
    "jewellery": ["amulet", "bracelet", "cone", "crown", "earring",
        "hair jewelry", "jewellery", "necklace", "pomander", "ring"],
    "lamp": ["lamp"],
    "lighting": ["candle", "gas lamp", "oil lamp", "torch"],
    "mammal": ["antilopinae", "armadillo", "bat", "bear", "big cat", "boar",
        "camel", "cat", "cow", "deer", "dog", "donkey", "elephant", "ferret",
        "fox", "goat", "guinea pig", "hedgehog", "horse", "mammal", "monkey",
        "mouse", "pig", "rabbit", "rat", "sheep", "squirrel", "wolf"],
    "misc": ["animal corpse", "faeces", "hand fan", "handkerchief", "watch", "wig"],
    "nut": ["hazelnut", "nut", "walnut"],
    "reptile/amphibia": ["frog", "lizard", "reptile", "snake"],
    "seafood": ["bivalve", "crab", "lobster", "prawn", "seafood", "squid", "starfish"],
    "smoke-related": ["censer", "chimney", "fire", "smoke", "waterpipe"],
    "smoking equipment": ["ashtray", "cigar", "cigar-box", "cigar-holder",
        "cigarette", "match", "matchbox", "pipe", "pipe tamper", "rope tobacco",
        "smoking equipment", "tobacco", "tobacco-box", "tobacco-packaging"],
    "vegetable": ["artichoke", "asparagus", "avocado", "cabbage", "carrot",
        "cauliflower", "celery", "corn", "cucumber", "eggplant", "fennel",
        "garlic", "mushroom", "olive", "onion", "parsley", "peas", "pepper",
        "pumpkin", "radish", "runner bean", "salad", "spring onion", "tomato",
        "vegetable"],
}
PROMPT_TO_SUPERCAT = {leaf: sc for sc, leaves in _LEAF_GROUPS.items() for leaf in leaves}
# ── Step 1: build supercategory-level GT COCO JSON ─────────────────────────
print("Loading GT annotations...")
with open(GT_JSON) as f:
    gt_data = json.load(f)

# collect unique supercategories (exclude gesture — not detectable by SAM3)
EXCLUDE = {"gesture"}
supercat_names = sorted({
    c["supercategory"] for c in gt_data["categories"]
    if c["supercategory"] not in EXCLUDE
})
supercat_to_id = {name: idx + 1 for idx, name in enumerate(supercat_names)}

# map original category_id → supercategory_id
orig_cat_to_supercat_id = {}
for c in gt_data["categories"]:
    sc = c["supercategory"]
    if sc in supercat_to_id:
        orig_cat_to_supercat_id[c["id"]] = supercat_to_id[sc]

# build new GT with supercategory-level categories
supercat_gt = {
    "info":       gt_data.get("info", {}),
    "licenses":   gt_data.get("licenses", []),
    "images":     gt_data["images"],
    "categories": [
        {"id": sid, "name": sname, "supercategory": sname}
        for sname, sid in supercat_to_id.items()
    ],
    "annotations": [],
}

ann_id = 1
for ann in gt_data["annotations"]:
    sc_id = orig_cat_to_supercat_id.get(ann["category_id"])
    if sc_id is None:
        continue  # skip gesture annotations
    supercat_gt["annotations"].append({
        "id":          ann_id,
        "image_id":    ann["image_id"],
        "category_id": sc_id,
        "bbox":        ann["bbox"],   # already [x, y, w, h]
        "area":        ann.get("area", ann["bbox"][2] * ann["bbox"][3]),
        "iscrowd":     ann.get("iscrowd", 0),
    })
    ann_id += 1

# save to temp file (COCO() needs a file path)
supercat_gt_path = os.path.join(BASE_DIR, "supercat_gt.json")
with open(supercat_gt_path, "w") as f:
    json.dump(supercat_gt, f)

print(f"  Supercategories: {len(supercat_names)}")
print(f"  GT annotations (excl. gesture): {len(supercat_gt['annotations'])}\n")

# load COCO GT object once
coco_gt = COCO(supercat_gt_path)

img_name_to_id = {img["file_name"]: img["id"] for img in gt_data["images"]}

# ── Step 2: load ALL predictions from threshold_0.3 (no pre-filtering) ──────
# COCOeval sweeps confidence thresholds internally using the scores.
# Pre-filtering by confidence gives wrong/lower mAP — pass everything.

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--folder", default="hybrid_threshold_0.3",
                    help="Folder name inside BASE_DIR to evaluate")
args, _ = parser.parse_known_args()

sam_dir    = os.path.join(BASE_DIR, args.folder)
json_files = [f for f in os.listdir(sam_dir) if f.endswith(".json")]

print(f"Loading all predictions from {args.folder} ...")
predictions = []

for fname in json_files:
    with open(os.path.join(sam_dir, fname)) as f:
        sam = json.load(f)

    if not isinstance(sam, dict):
        continue

    img_name = sam.get("image", fname.replace(".json", ".jpg"))
    img_id   = img_name_to_id.get(img_name)
    if img_id is None:
        continue

    for ann in sam.get("annotations", []):
        sc_name = PROMPT_TO_SUPERCAT.get(ann["class_name"])
        if sc_name is None:
            continue
        cat_id = supercat_to_id.get(sc_name)
        if cat_id is None:
            continue

        x1, y1, x2, y2 = ann["bbox"]
        predictions.append({
            "image_id":    img_id,
            "category_id": cat_id,
            "bbox":        [x1, y1, x2 - x1, y2 - y1],  # → COCO [x,y,w,h]
            "score":       ann["confidence"],
        })

print(f"  Total predictions before dedup: {len(predictions)}")

# ── Step 3: deduplicate predictions per image per supercategory ─────────────
# Multiple prompts (e.g. jug/bottle/pot) map to the same supercategory and can
# detect the same physical object. Keep only the highest-confidence prediction
# when two boxes of the same supercategory overlap IoU >= 0.5.

def iou_xyxy(a, b):
    # a, b in COCO [x,y,w,h] format
    ax1, ay1 = a[0], a[1]
    ax2, ay2 = a[0]+a[2], a[1]+a[3]
    bx1, by1 = b[0], b[1]
    bx2, by2 = b[0]+b[2], b[1]+b[3]
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0: return 0.0
    area_a = (ax2-ax1)*(ay2-ay1)
    area_b = (bx2-bx1)*(by2-by1)
    return inter / (area_a + area_b - inter)

def nms_predictions(preds, iou_thresh=0.5):
    from collections import defaultdict
    # group by (image_id, category_id)
    groups = defaultdict(list)
    for p in preds:
        groups[(p["image_id"], p["category_id"])].append(p)

    kept = []
    for group in groups.values():
        group = sorted(group, key=lambda x: x["score"], reverse=True)
        suppressed = set()
        for i in range(len(group)):
            if i in suppressed:
                continue
            kept.append(group[i])
            for j in range(i+1, len(group)):
                if j not in suppressed:
                    if iou_xyxy(group[i]["bbox"], group[j]["bbox"]) >= iou_thresh:
                        suppressed.add(j)
    return kept

predictions = nms_predictions(predictions, iou_thresh=0.5)
print(f"  Total predictions after  dedup: {len(predictions)}\n")

# ── Step 4: run COCOeval once with all predictions ──────────────────────────
coco_dt   = coco_gt.loadRes(predictions)
coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

stats = coco_eval.stats
# stats[0] = mAP (IoU 0.50:0.95)
# stats[1] = AP50
# stats[2] = AP75
# stats[6] = AR@1
# stats[7] = AR@10
# stats[8] = AR@100

rows = [{
    "n_predictions": len(predictions),
    "mAP":           round(stats[0] * 100, 2),
    "AP50":          round(stats[1] * 100, 2),
    "AP75":          round(stats[2] * 100, 2),
    "AR@1":          round(stats[6] * 100, 2),
    "AR@10":         round(stats[7] * 100, 2),
    "AR@100":        round(stats[8] * 100, 2),
}]

print(f"\n=== SAM3 Stage 1 — Supercategory mAP ===")
print(f"  mAP  (0.50:0.95) = {rows[0]['mAP']:.2f}")
print(f"  AP50             = {rows[0]['AP50']:.2f}   ← supervisor baseline: 32.5")
print(f"  AP75             = {rows[0]['AP75']:.2f}")
print(f"  AR@100           = {rows[0]['AR@100']:.2f}")

# ── save CSV ────────────────────────────────────────────────────────────────
if rows:
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults saved to: {OUT_CSV}")
