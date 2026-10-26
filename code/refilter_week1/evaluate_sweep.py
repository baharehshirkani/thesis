"""
Evaluate SAM3 threshold sweep against GT annotations.

Two modes:
  1. box-only      — IoU match regardless of label
  2. box+supercat  — IoU match AND SAM3 class maps to correct GT supercategory

Outputs a summary table printed to console and saved as CSV.
"""

import json
import os
import csv

# ── paths ──────────────────────────────────────────────────────────────────
GT_JSON    = "/home/woody/iwi5/iwi5380h/instances_test.json"
BASE_DIR   = "/home/woody/iwi5/iwi5380h/thesis"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
IOU_MATCH  = 0.5          # IoU threshold used for box matching
OUT_CSV    = os.path.join(BASE_DIR, "sweep_evaluation.csv")

# ── mapping: SAM3 prompt → GT supercategory ────────────────────────────────
PROMPT_TO_SUPERCAT = {
    "bird":              "bird",
    "belt":              "clothing",
    "gloves":            "clothing",
    "jug":               "drinking vessel",
    "bottle":            "drinking vessel",
    "glass":             "drinking vessel",
    "cup":               "drinking vessel",
    "barrel":            "drinking vessel",
    "pot":               "drinking vessel",
    "fish":              "fish",
    "whale":             "fish",
    "flower":            "flower",
    "food":              "food",
    "fruit":             "fruit",
    "insect":            "insect",
    "invertebrate":      "invertebrate",
    "jewellery":         "jewellery",
    "lamp":              "lamp",
    "candle":            "lighting",
    "oil lamp":          "lighting",
    "gas lamp":          "lighting",
    "torch":             "lighting",
    "person":            "gesture",
    "mammal":            "mammal",
    "animal corpse":     "misc",
    "dead animal":       "misc",
    "hand fan":          "misc",
    "handkerchief":      "misc",
    "watch":             "misc",
    "wig":               "misc",
    "nut":               "nut",
    "reptile":           "reptile/amphibia",
    "amphibian":         "reptile/amphibia",
    "snake":             "reptile/amphibia",
    "lizard":            "reptile/amphibia",
    "frog":              "reptile/amphibia",
    "seafood":           "seafood",
    "incense burner":    "smoke-related",
    "chimney":           "smoke-related",
    "fire":              "smoke-related",
    "clay pipe":         "smoking equipment",
    "meerschaum pipe":   "smoking equipment",
    "churchwarden pipe": "smoking equipment",
    "tobacco pipe":      "smoking equipment",
    "ashtray":           "smoking equipment",
    "tobacco":           "smoking equipment",
    "matchbox":          "smoking equipment",
    "cigar":             "smoking equipment",
    "vegetable":         "vegetable",
}

EXCLUDE = {"gesture"}

# ── helpers ────────────────────────────────────────────────────────────────
def compute_iou(a, b):
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0:
        return 0.0
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area_a + area_b - inter)


def greedy_match(sam_boxes, gt_boxes, iou_thresh):
    pairs = []
    for i, sb in enumerate(sam_boxes):
        for j, gb in enumerate(gt_boxes):
            iou = compute_iou(sb, gb)
            if iou >= iou_thresh:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    matched_sam, matched_gt, matches = set(), set(), []
    for iou, i, j in pairs:
        if i not in matched_sam and j not in matched_gt:
            matches.append((i, j, iou))
            matched_sam.add(i)
            matched_gt.add(j)
    return matches, matched_sam, matched_gt


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return precision, recall, f1


# ── load GT ────────────────────────────────────────────────────────────────
print("Loading GT annotations...")
with open(GT_JSON) as f:
    gt_data = json.load(f)

cat_id_to_supercat = {c["id"]: c["supercategory"] for c in gt_data["categories"]}
img_name_to_id     = {img["file_name"]: img["id"] for img in gt_data["images"]}

img_id_to_anns = {}
for ann in gt_data["annotations"]:
    img_id_to_anns.setdefault(ann["image_id"], []).append(ann)

print(f"  GT images: {len(img_name_to_id)}  |  GT annotations: {len(gt_data['annotations'])}\n")

# ── evaluate each threshold ────────────────────────────────────────────────
rows = []

for conf_thresh in THRESHOLDS:
    sam_dir = os.path.join(BASE_DIR, f"hybrid_threshold_{conf_thresh:.1f}_correction")
    json_files = [f for f in os.listdir(sam_dir) if f.endswith(".json")]

    # accumulators — box-only
    bo_tp = bo_fp = bo_fn = 0
    # accumulators — box + supercategory
    bs_tp = bs_fp = bs_fn = 0

    matched_images = 0

    for fname in json_files:
        with open(os.path.join(sam_dir, fname)) as f:
            sam = json.load(f)

        if not isinstance(sam, dict):
            continue

        img_name = sam.get("image", fname.replace(".json", ".jpg"))
        img_id   = img_name_to_id.get(img_name)
        if img_id is None or img_id not in img_id_to_anns:
            continue

        gt_anns   = img_id_to_anns[img_id]
        gt_anns = [a for a in gt_anns
               if cat_id_to_supercat.get(a["category_id"]) not in EXCLUDE]
        sam_anns = [a for a in sam.get("annotations", [])
                    if PROMPT_TO_SUPERCAT.get(a["class_name"]) not in EXCLUDE]
        # GT boxes: COCO [x,y,w,h] → [x1,y1,x2,y2]
        gt_boxes  = [[a["bbox"][0], a["bbox"][1],
                      a["bbox"][0]+a["bbox"][2], a["bbox"][1]+a["bbox"][3]]
                     for a in gt_anns]
        gt_supercats = [cat_id_to_supercat.get(a["category_id"], "") for a in gt_anns]

        #sam_anns   = sam.get("annotations", [])
        sam_boxes  = [a["bbox"] for a in sam_anns]
        sam_labels = [PROMPT_TO_SUPERCAT.get(a["class_name"], a["class_name"])
                      for a in sam_anns]

        n_gt  = len(gt_boxes)
        n_sam = len(sam_boxes)

        if n_gt == 0 and n_sam == 0:
            continue
        matched_images += 1

        matches, matched_sam_idx, matched_gt_idx = greedy_match(
            sam_boxes, gt_boxes, IOU_MATCH)

        # ── box-only ──
        bo_tp += len(matches)
        bo_fp += n_sam - len(matched_sam_idx)
        bo_fn += n_gt  - len(matched_gt_idx)

        # ── box + supercategory ──
        for si, gi, _ in matches:
            if sam_labels[si] == gt_supercats[gi]:
                bs_tp += 1
            else:
                bs_fp += 1   # box matched but wrong label → counts as FP
                bs_fn += 1   # GT box not correctly labeled → counts as FN
        bs_fp += n_sam - len(matched_sam_idx)   # unmatched SAM boxes
        bs_fn += n_gt  - len(matched_gt_idx)    # unmatched GT boxes

    bo_p, bo_r, bo_f1 = prf(bo_tp, bo_fp, bo_fn)
    bs_p, bs_r, bs_f1 = prf(bs_tp, bs_fp, bs_fn)

    rows.append({
        "conf_thresh": conf_thresh,
        "images":      matched_images,
        "bo_tp": bo_tp, "bo_fp": bo_fp, "bo_fn": bo_fn,
        "bo_precision": bo_p, "bo_recall": bo_r, "bo_f1": bo_f1,
        "bs_tp": bs_tp, "bs_fp": bs_fp, "bs_fn": bs_fn,
        "bs_precision": bs_p, "bs_recall": bs_r, "bs_f1": bs_f1,
    })

    print(f"Threshold {conf_thresh:.1f}  (images={matched_images})")
    print(f"  Box-only      P={bo_p:.3f}  R={bo_r:.3f}  F1={bo_f1:.3f}"
          f"  TP={bo_tp} FP={bo_fp} FN={bo_fn}")
    print(f"  Box+Supercat  P={bs_p:.3f}  R={bs_r:.3f}  F1={bs_f1:.3f}"
          f"  TP={bs_tp} FP={bs_fp} FN={bs_fn}")
    print()

# ── save CSV ───────────────────────────────────────────────────────────────
fieldnames = list(rows[0].keys())
with open(OUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Results saved to: {OUT_CSV}")
