"""
Single-stage leaf-level mAP: score SAM 3's Stage-1 detections using SAM 3's OWN
prompt as the predicted fine-grained label.

Purpose. Everywhere else, Stage-1 detections are mapped UP to their
supercategory before scoring (compute_map.py, compute_map_leaf.py,
compute_map_super.py), which measures localization. This script instead keeps
the prompt as the leaf prediction, so the result is directly comparable, in the
same metric and on the same split, to the full two-stage pipeline.

That gives the row the Results chapter is missing:

    single-stage: SAM 3 leaf-only, own prompt labels   <- this script
    two-stage:    SAM 3 + VLM                          11.26 / 13.36
    supervised:   DINO + FocalNet-L                    22.60

It answers the obvious objection - "leaf-only already emits leaf labels, so why
add a VLM?" - in mAP rather than by proxy through the 91.1% / 45.2% label
diagnostic.

Protocol matches the object-level evaluation used elsewhere:
  * GT = instances_test.json at LEAF level, gesture supercategory excluded
    (137 categories, 5869 annotations)
  * predictions converted to COCO [x, y, w, h]
  * per-(image, leaf category) NMS at IoU 0.5
  * one COCOeval over all predictions, no confidence pre-filtering
    (COCOeval sweeps confidence internally)

Only prompts that are literally ODOR leaf category names can be scored here.
Prompts that are not (e.g. the hybrid rewordings "clay pipe", "incense burner",
"dead animal") have no leaf category to be correct against and are reported and
skipped - which is why this script is meant for the LEAF-ONLY run.

Run:
  python compute_map_leaf_level.py --folder only_leaf_threshold_0.3
"""
import argparse, json, os, sys
from collections import defaultdict
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

BASE_DIR = "/home/woody/iwi5/iwi5380h/thesis"
GT_JSON  = "/home/woody/iwi5/iwi5380h/instances_test.json"
HERE     = os.path.dirname(os.path.abspath(__file__))

EXCLUDE_SUPERCATS = {"gesture"}
NMS_IOU = 0.5

# For context in the printout (leaf-level, same split, same metric).
REFERENCE = {
    "two-stage hybrid feeder":    11.26,
    "two-stage leaf-only feeder": 13.36,
    "supervised DINO+FocalNet-L": 22.60,
}


def iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    return inter / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)


def nms_predictions(preds, iou_thresh=NMS_IOU):
    """Per-(image, leaf category) NMS - same regime as compute_map.py."""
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
            for j in range(i + 1, len(group)):
                if j not in suppressed and \
                        iou_xywh(group[i]["bbox"], group[j]["bbox"]) >= iou_thresh:
                    suppressed.add(j)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="only_leaf_threshold_0.3",
                    help="folder inside BASE_DIR with the per-image JSONs")
    ap.add_argument("--keep-gesture", action="store_true",
                    help="keep the gesture supercategory (default: exclude, "
                         "matching the object-level protocol)")
    args = ap.parse_args()

    exclude = set() if args.keep_gesture else EXCLUDE_SUPERCATS

    # ── GT at LEAF level ────────────────────────────────────────────────────
    print("Loading GT annotations...")
    with open(GT_JSON) as f:
        gt_data = json.load(f)

    keep_cats = [c for c in gt_data["categories"]
                 if c["supercategory"] not in exclude]
    leaf_ids = {c["id"] for c in keep_cats}
    # prompt text -> leaf category id (exact, case-insensitive match on name)
    name_to_cat = {c["name"].strip().lower(): c["id"] for c in keep_cats}

    gt = {"info": {}, "images": gt_data["images"],
          "categories": keep_cats,
          "annotations": [a for a in gt_data["annotations"]
                          if a["category_id"] in leaf_ids]}

    gt_path = os.path.join(HERE, "_leaflevel_gt.json")
    with open(gt_path, "w") as f:
        json.dump(gt, f)

    print(f"  Leaf categories: {len(keep_cats)}"
          f"{'' if args.keep_gesture else ' (excl. gesture)'}")
    print(f"  GT annotations : {len(gt['annotations'])}\n")

    coco_gt = COCO(gt_path)
    img_name_to_id = {im["file_name"]: im["id"] for im in gt_data["images"]}

    # ── predictions, keeping the prompt AS the leaf label ───────────────────
    pred_dir = os.path.join(BASE_DIR, args.folder)
    if not os.path.isdir(pred_dir):
        sys.exit(f"ERROR: {pred_dir} not found")

    print(f"Loading predictions from {args.folder} ...")
    predictions = []
    seen = set()
    unmapped = defaultdict(int)

    # Some run folders contain BOTH one dict per image AND an aggregate
    # "all_detections.json" holding a list of those same records. Collect
    # per-image records keyed by file name so the aggregate cannot
    # double-count, while still working if only the aggregate is present.
    records = {}          # image file name -> record dict
    aggregates = []

    for fn in sorted(os.listdir(pred_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(pred_dir, fn)) as f:
            d = json.load(f)
        if isinstance(d, dict):
            records.setdefault(d.get("image", fn.replace(".json", ".jpg")), d)
        elif isinstance(d, list):
            aggregates.append((fn, d))

    added_from_agg = 0
    for fn, lst in aggregates:
        for rec in lst:
            if not isinstance(rec, dict):
                continue
            key = rec.get("image")
            if key and key not in records:
                records[key] = rec
                added_from_agg += 1
    if aggregates:
        names = ", ".join(fn for fn, _ in aggregates)
        print(f"  aggregate file(s) found: {names} "
              f"-> {added_from_agg} image(s) not already covered")

    print(f"  per-image records: {len(records)}")

    for img_name, d in records.items():
        img_id = img_name_to_id.get(img_name)
        if img_id is None:
            continue
        for a in d.get("annotations", []):
            name = a["class_name"].strip().lower()
            seen.add(a["class_name"])
            cat_id = name_to_cat.get(name)
            if cat_id is None:
                unmapped[a["class_name"]] += 1
                continue
            x1, y1, x2, y2 = a["bbox"]
            predictions.append({"image_id": img_id, "category_id": cat_id,
                                "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "score": a["confidence"]})

    print(f"  Distinct prompts in folder : {len(seen)}")
    print(f"  Mapped to a leaf category  : {len(seen) - len(unmapped)}")
    if unmapped:
        total_dropped = sum(unmapped.values())
        print(f"  NOT ODOR leaf names -> skipped: {len(unmapped)} prompts, "
              f"{total_dropped} detections")
        for k in sorted(unmapped, key=lambda k: -unmapped[k])[:15]:
            print(f"      {k:24} {unmapped[k]}")
        if len(unmapped) > 15:
            print(f"      ... and {len(unmapped) - 15} more")
        print("  (expected for hybrid/selected runs; should be ~0 for leaf-only)")

    print(f"\n  Total predictions before dedup: {len(predictions)}")
    predictions = nms_predictions(predictions)
    print(f"  Total predictions after  dedup: {len(predictions)}\n")

    if not predictions:
        sys.exit("ERROR: no predictions could be mapped to leaf categories.")

    # ── evaluate ────────────────────────────────────────────────────────────
    coco_dt = coco_gt.loadRes(predictions)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()

    m, a50, a75, ar100 = ev.stats[0], ev.stats[1], ev.stats[2], ev.stats[8]

    print("\n=== SAM3 Stage 1, SINGLE-STAGE leaf-level mAP ===")
    print(f"  (SAM 3's own prompt used as the fine-grained label)\n")
    print(f"  mAP (0.50:0.95) = {m*100:.2f}")
    print(f"  AP50            = {a50*100:.2f}")
    print(f"  AP75            = {a75*100:.2f}")
    print(f"  AR@100          = {ar100*100:.2f}")
    print("\n  Same metric, same split, leaf level:")
    for k, v in REFERENCE.items():
        delta = m * 100 - v
        print(f"    {k:30} {v:5.2f}   (this run {delta:+.2f})")

    out = os.path.join(HERE, "leaf_level_singlestage_result.json")
    with open(out, "w") as f:
        json.dump({"folder": args.folder,
                   "gesture_excluded": not args.keep_gesture,
                   "n_leaf_categories": len(keep_cats),
                   "n_gt_annotations": len(gt["annotations"]),
                   "n_predictions": len(predictions),
                   "n_unmapped_prompts": len(unmapped),
                   "mAP": m*100, "AP50": a50*100, "AP75": a75*100,
                   "AR100": ar100*100,
                   "reference": REFERENCE}, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
