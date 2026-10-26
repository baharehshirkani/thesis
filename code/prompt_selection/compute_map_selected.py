"""
Step 4b - supercategory mAP on the ODOR TEST split for the SELECTED prompt set.

Why this exists instead of reusing compute_map.py: that script carries a
hardcoded PROMPT_TO_SUPERCAT covering only the 49 hybrid prompts. The selected
set contains 132 prompts, so 90 of them would hit `.get(...) is None` and be
silently discarded - producing a badly understated mAP with no error message.
Here the mapping is built from candidates.py, which provably covers every
prompt in the selected set.

Everything else mirrors compute_map.py: supercategory-level GT with gesture
excluded, predictions converted to COCO xywh, per-(image, supercategory) NMS at
IoU 0.5, then a single COCOeval over all predictions with no confidence
pre-filtering (COCOeval sweeps confidence internally).

Run:
  python compute_map_selected.py --folder selected_threshold_0.3
"""
import argparse, json, os, sys
from collections import defaultdict
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates import prompt_to_supercat

BASE_DIR  = "/home/woody/iwi5/iwi5380h/thesis"
GT_JSON   = "/home/woody/iwi5/iwi5380h/instances_test.json"
HERE      = os.path.dirname(os.path.abspath(__file__))

EXCLUDE   = {"gesture"}
NMS_IOU   = 0.5

# Baselines for reference (ODOR paper, DINO + FocalNet-L, supercategory level)
BASELINE = {"mAP": 32.5, "AP50": 57.8, "AP75": 32.3}


def iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0]+a[2], a[1]+a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0]+b[2], b[1]+b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter)


def nms_predictions(preds, iou_thresh=NMS_IOU):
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
    ap.add_argument("--folder", default="selected_threshold_0.3",
                    help="folder inside BASE_DIR holding the per-image JSONs")
    args = ap.parse_args()

    p2s, clashes = prompt_to_supercat()
    if clashes:
        sys.exit(f"ERROR: ambiguous prompts: {clashes}")
    # gesture is prompted with "person" in the selected set
    p2s.setdefault("person", "gesture")

    print("Loading GT annotations...")
    with open(GT_JSON) as f:
        gt_data = json.load(f)

    sc_names = sorted({c["supercategory"] for c in gt_data["categories"]}
                      - EXCLUDE)
    sc_to_id = {n: i + 1 for i, n in enumerate(sc_names)}
    cat_to_sc = {c["id"]: c["supercategory"] for c in gt_data["categories"]}

    gt = {"info": {}, "images": gt_data["images"],
          "categories": [{"id": i, "name": n, "supercategory": n}
                         for n, i in sc_to_id.items()],
          "annotations": []}
    aid = 1
    for a in gt_data["annotations"]:
        cid = sc_to_id.get(cat_to_sc.get(a["category_id"]))
        if cid is None:
            continue
        gt["annotations"].append({
            "id": aid, "image_id": a["image_id"], "category_id": cid,
            "bbox": a["bbox"],
            "area": a.get("area", a["bbox"][2]*a["bbox"][3]),
            "iscrowd": a.get("iscrowd", 0)})
        aid += 1

    gt_path = os.path.join(HERE, "_selected_supercat_gt.json")
    with open(gt_path, "w") as f:
        json.dump(gt, f)
    print(f"  Supercategories: {len(sc_names)}")
    print(f"  GT annotations (excl. gesture): {len(gt['annotations'])}\n")

    coco_gt = COCO(gt_path)
    name_to_id = {im["file_name"]: im["id"] for im in gt_data["images"]}

    pred_dir = os.path.join(BASE_DIR, args.folder)
    if not os.path.isdir(pred_dir):
        sys.exit(f"ERROR: {pred_dir} not found")

    print(f"Loading all predictions from {args.folder} ...")
    predictions, seen_prompts, dropped = [], set(), defaultdict(int)

    # Tolerate folders that also hold an aggregate "all_detections.json" list
    # alongside the per-image dicts, without double-counting.
    records, aggregates = {}, []
    for fn in sorted(os.listdir(pred_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(pred_dir, fn)) as f:
            d = json.load(f)
        if isinstance(d, dict):
            records.setdefault(d.get("image", fn.replace(".json", ".jpg")), d)
        elif isinstance(d, list):
            aggregates.append((fn, d))
    for fn, lst in aggregates:
        for rec in lst:
            if isinstance(rec, dict) and rec.get("image") not in records:
                records[rec["image"]] = rec
    if aggregates:
        print(f"  aggregate file(s): {', '.join(fn for fn, _ in aggregates)}")
    print(f"  per-image records: {len(records)}")

    for img_name, d in records.items():
        img_id = name_to_id.get(img_name)
        if img_id is None:
            continue
        for a in d.get("annotations", []):
            name = a["class_name"]
            seen_prompts.add(name)
            sc = p2s.get(name)
            if sc is None:
                dropped[name] += 1
                continue
            cid = sc_to_id.get(sc)
            if cid is None:          # e.g. gesture / lamp / lighting: no GT
                dropped[name] += 1
                continue
            x1, y1, x2, y2 = a["bbox"]
            predictions.append({"image_id": img_id, "category_id": cid,
                                "bbox": [x1, y1, x2-x1, y2-y1],
                                "score": a["confidence"]})

    print(f"  Distinct prompts seen: {len(seen_prompts)}")
    unmapped = sorted(p for p in seen_prompts if p not in p2s)
    if unmapped:
        print(f"  !! UNMAPPED PROMPTS ({len(unmapped)}) - these were discarded:")
        print(f"     {unmapped}")
    no_gt = sorted(p for p in dropped if p in p2s)
    if no_gt:
        print(f"  dropped (supercategory has no object GT): {no_gt}")

    print(f"  Total predictions before dedup: {len(predictions)}")
    predictions = nms_predictions(predictions)
    print(f"  Total predictions after  dedup: {len(predictions)}\n")

    coco_dt = coco_gt.loadRes(predictions)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate(); ev.accumulate(); ev.summarize()

    m, a50, a75, ar100 = ev.stats[0], ev.stats[1], ev.stats[2], ev.stats[8]
    print("\n=== SAM3 Stage 1 (SELECTED prompts) — Supercategory mAP ===")
    print(f"  mAP (0.50:0.95) = {m*100:.2f}   (supervised baseline: {BASELINE['mAP']})")
    print(f"  AP50            = {a50*100:.2f}   (baseline: {BASELINE['AP50']})")
    print(f"  AP75            = {a75*100:.2f}   (baseline: {BASELINE['AP75']})")
    print(f"  AR@100          = {ar100*100:.2f}")
    print(f"\n  % of supervised baseline mAP: {m*100/BASELINE['mAP']*100:.1f}%")

    out = os.path.join(HERE, "selected_test_result.json")
    with open(out, "w") as f:
        json.dump({"folder": args.folder,
                   "n_predictions": len(predictions),
                   "mAP": m*100, "AP50": a50*100, "AP75": a75*100,
                   "AR100": ar100*100, "baseline": BASELINE}, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
