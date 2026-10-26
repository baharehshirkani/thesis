"""
Step 3 - pick the prompt level per supercategory on the SELECTION split.

No GPU. Reads the saved union-run detections and scores candidate
configurations by filtering them.

Procedure, per supercategory S:
  - build config = {S: option} + {every other supercategory: --default}
  - keep only detections whose prompt belongs to that config
  - map prompt -> supercategory, convert bbox to COCO xywh, dedup at IoU 0.9
  - run COCOeval against the selection GT and read S's own AP
  - keep whichever option scores higher

Holding the other supercategories fixed keeps each comparison well defined;
the dedup step is class-agnostic, so options are not perfectly independent.
Use --greedy to instead lock in each decision as it is made.

Run:
  python select_hybrid_prompts.py
  python select_hybrid_prompts.py --greedy --default concrete
"""
import argparse, json, os, sys
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates import build_candidates, prompt_to_supercat

HERE       = os.path.dirname(os.path.abspath(__file__))
SEL_GT     = os.path.join(HERE, "selection_gt.json")
PRED_DIR   = "/home/woody/iwi5/iwi5380h/thesis/selection_union_0.3"
OUT_JSON   = os.path.join(HERE, "selected_hybrid_prompts.json")

EXCLUDE_SUPERCATS = {"gesture"}   # handled separately, as in compute_map.py

# Post-processing must match compute_map.py exactly, or the configuration that
# wins here is not the one that wins at test time. compute_map.py applies
# per-(image, supercategory) NMS at IoU 0.5 AFTER mapping prompts to
# supercategories. The class-agnostic IoU-0.9 dedup happens earlier, inside the
# SAM 3 runner, and is already baked into the saved detections.
NMS_IOU = 0.5


def iou_xywh(a, b):
    """IoU for COCO [x, y, w, h] boxes - identical to compute_map.py."""
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0]+a[2], a[1]+a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0]+b[2], b[1]+b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2-ax1)*(ay2-ay1)
    area_b = (bx2-bx1)*(by2-by1)
    return inter / (area_a + area_b - inter)


def nms_predictions(preds, iou_thresh=NMS_IOU):
    """
    Per-(image, supercategory) NMS - the SAME post-processing compute_map.py
    applies. Several prompts map to one supercategory and can fire on the same
    object, so this must be done after the prompt->supercategory mapping, not
    before it.
    """
    from collections import defaultdict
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


def build_supercat_gt(sel_gt_path):
    """Collapse leaf GT to supercategory level, dropping excluded supercats."""
    with open(sel_gt_path) as f:
        gt = json.load(f)

    names = sorted({c["supercategory"] for c in gt["categories"]}
                   - EXCLUDE_SUPERCATS)
    sc_to_id = {n: i + 1 for i, n in enumerate(names)}
    cat_to_sc = {c["id"]: c["supercategory"] for c in gt["categories"]}

    out = {"info": gt.get("info", {}), "images": gt["images"],
           "categories": [{"id": i, "name": n, "supercategory": "object"}
                          for n, i in sc_to_id.items()],
           "annotations": []}
    aid = 1
    for a in gt["annotations"]:
        sc = cat_to_sc.get(a["category_id"])
        cid = sc_to_id.get(sc)
        if cid is None:
            continue
        out["annotations"].append({
            "id": aid, "image_id": a["image_id"], "category_id": cid,
            "bbox": a["bbox"],
            "area": a.get("area", a["bbox"][2] * a["bbox"][3]),
            "iscrowd": a.get("iscrowd", 0)})
        aid += 1

    path = os.path.join(HERE, "_selection_supercat_gt.json")
    with open(path, "w") as f:
        json.dump(out, f)
    return path, sc_to_id, {im["file_name"]: im["id"] for im in gt["images"]}


def load_predictions(pred_dir, name_to_id):
    """All union-run detections, grouped per image, loaded once."""
    if not os.path.isdir(pred_dir):
        sys.exit(f"ERROR: {pred_dir} not found - run sam3_union_selection.py first")
    # Tolerate an aggregate "all_detections.json" list alongside the per-image
    # dicts, without double-counting.
    records, aggregates = {}, []
    for fn in sorted(os.listdir(pred_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(pred_dir, fn)) as f:
            d = json.load(f)
        if isinstance(d, dict):
            records.setdefault(d.get("image", fn.replace(".json", ".jpg")), d)
        elif isinstance(d, list):
            aggregates.append(d)
    for lst in aggregates:
        for rec in lst:
            if isinstance(rec, dict) and rec.get("image") not in records:
                records[rec["image"]] = rec

    per_image = {}
    for img_name, d in records.items():
        img_id = name_to_id.get(img_name)
        if img_id is None:
            continue
        per_image[img_id] = [
            {"class_name": a["class_name"], "xyxy": a["bbox"],
             "confidence": a["confidence"]}
            for a in d.get("annotations", [])]
    return per_image


def score(config, per_image, coco_gt, sc_to_id, p2s):
    """mAP + per-supercategory AP for one prompt configuration."""
    allowed = set()
    for sc, opt_words in config.items():
        allowed.update(opt_words)

    results = []
    for img_id, dets in per_image.items():
        for d in dets:
            if d["class_name"] not in allowed:
                continue
            sc = p2s.get(d["class_name"])
            cid = sc_to_id.get(sc)
            if cid is None:
                continue
            x1, y1, x2, y2 = d["xyxy"]
            results.append({"image_id": img_id, "category_id": cid,
                            "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "score": d["confidence"]})
    results = nms_predictions(results)
    if not results:
        return 0.0, {n: 0.0 for n in sc_to_id}

    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate(); ev.accumulate()
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        ev.summarize()

    prec = ev.eval["precision"]          # [T, R, K, A, M]
    per_sc = {}
    for name, cid in sc_to_id.items():
        k = coco_gt.getCatIds().index(cid) if cid in coco_gt.getCatIds() else None
        if k is None:
            per_sc[name] = 0.0
            continue
        p = prec[:, :, k, 0, 2]
        p = p[p > -1]
        per_sc[name] = float(np.mean(p)) if p.size else 0.0
    return float(ev.stats[0]), per_sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--default", choices=["super", "concrete"], default="super",
                    help="option held fixed for the other supercategories")
    ap.add_argument("--greedy", action="store_true",
                    help="lock in each decision before moving to the next")
    args = ap.parse_args()

    cands = build_candidates()
    p2s, clashes = prompt_to_supercat(cands)
    if clashes:
        sys.exit(f"ERROR: ambiguous prompts: {clashes}")

    gt_path, sc_to_id, name_to_id = build_supercat_gt(SEL_GT)
    coco_gt = COCO(gt_path)
    per_image = load_predictions(PRED_DIR, name_to_id)
    print(f"selection images with predictions: {len(per_image)}")
    print(f"supercategories evaluated        : {len(sc_to_id)}")
    print(f"default for others               : {args.default}"
          f"{'  (greedy)' if args.greedy else ''}\n")

    # start from the all-default configuration
    current = {sc: cands[sc][args.default] for sc in cands}
    base_map, _ = score(current, per_image, coco_gt, sc_to_id, p2s)
    print(f"baseline (all '{args.default}') mAP = {base_map*100:.2f}\n")

    decisions = {}
    print(f"{'supercategory':22}{'super AP':>10}{'concrete AP':>13}  choice")
    print("-" * 60)
    for sc in sorted(sc_to_id):                    # excluded supercats skipped
        if sc not in cands:
            continue
        opts = cands[sc]
        if sorted(opts["super"]) == sorted(opts["concrete"]):
            decisions[sc] = {"choice": "super", "reason": "options identical",
                             "ap_super": None, "ap_concrete": None}
            print(f"{sc:22}{'-':>10}{'-':>13}  super (identical)")
            continue

        aps = {}
        for opt in ("super", "concrete"):
            cfg = dict(current)
            cfg[sc] = opts[opt]
            _, per_sc = score(cfg, per_image, coco_gt, sc_to_id, p2s)
            aps[opt] = per_sc.get(sc, 0.0)

        choice = "concrete" if aps["concrete"] > aps["super"] else "super"
        decisions[sc] = {"choice": choice,
                         "ap_super": aps["super"],
                         "ap_concrete": aps["concrete"]}
        if args.greedy:
            current[sc] = opts[choice]
        mark = "*" if choice == "concrete" else " "
        print(f"{sc:22}{aps['super']*100:>10.2f}{aps['concrete']*100:>13.2f}  {choice}{mark}")

    final = {sc: cands[sc][d["choice"]] for sc, d in decisions.items()}
    for sc in cands:                               # carry excluded supercats
        if sc not in final:
            final[sc] = cands[sc][args.default]

    final_map, final_per_sc = score(final, per_image, coco_gt, sc_to_id, p2s)
    prompts = sorted({w for ws in final.values() for w in ws})

    print("\n" + "=" * 60)
    print(f"selection-split mAP : all-'{args.default}' {base_map*100:.2f}"
          f"  ->  selected {final_map*100:.2f}")
    print(f"selected prompts    : {len(prompts)}")
    print("=" * 60)

    with open(OUT_JSON, "w") as f:
        json.dump({"default_for_others": args.default,
                   "greedy": args.greedy,
                   "selection_map": final_map,
                   "baseline_map": base_map,
                   "decisions": decisions,
                   "per_supercategory": final,
                   "prompts": prompts}, f, indent=2)
    print(f"\nwrote {OUT_JSON}")
    print("\nPaste this list into a copy of your Stage-1 runner and evaluate ONCE on test:")
    print(json.dumps(prompts, indent=2))


if __name__ == "__main__":
    main()
