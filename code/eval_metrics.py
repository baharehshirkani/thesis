"""
Evaluation script: SAM3 predictions vs ODOR ground truth.

For each image:
  1. Apply NMS to SAM3 predictions (IoU >= NMS_IOU)
  2. Map each SAM3 class_name -> ODOR supercategory via mapping table
  3. Greedy category-aware matching against GT boxes (IoU >= MATCH_IOU)
  4. Map GT category_id -> supercategory

Computes and saves:
  - Overall precision, recall, F1
  - Recall per GT supercategory
  - Precision per SAM3 prompt (class_name)
  - Per-prompt contribution to each supercategory's recall

Output: eval_results.json  +  eval_report.txt
"""

import json
import os
from collections import defaultdict

GT_JSON  = '/home/woody/iwi5/iwi5380h/instances_test.json'
SAM3_DIR = '/home/woody/iwi5/iwi5380h/thesis/hybrid_threshold_0.3_correction'
MAPPING_JSON = '/home/woody/iwi5/iwi5380h/thesis/code/prompt_to_supercat.json'
OUT_JSON     = '/home/woody/iwi5/iwi5380h/thesis/code/eval_results.json'
OUT_REPORT   = '/home/woody/iwi5/iwi5380h/thesis/code/eval_report.txt'

NMS_IOU   = 0.5   # suppress duplicate SAM3 boxes above this IoU
MATCH_IOU = 0.5   # IoU threshold to count a prediction as a hit


EXCLUDE = {"gesture"}
# ---------------------------------------------------------------------------
# Core geometry
# ---------------------------------------------------------------------------

def compute_iou(a, b):
    """Boxes as [x1, y1, x2, y2]."""
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (areaA + areaB - inter)


def nms(boxes, scores, iou_thresh):
    """
    Standard greedy NMS. boxes: list of [x1,y1,x2,y2], scores: list of floats.
    Returns indices of kept boxes.
    """
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept = []
    suppressed = set()
    for i in order:
        if i in suppressed:
            continue
        kept.append(i)
        for j in order:
            if j != i and j not in suppressed:
                if compute_iou(boxes[i], boxes[j]) >= iou_thresh:
                    suppressed.add(j)
    return kept


def greedy_match(sam_boxes, sam_supercats, gt_boxes, gt_supercats, iou_thresh):
    """
    Category-aware greedy matching.
    A SAM3 box can only match a GT box if their supercategories are equal.
    Returns: matches [(sam_idx, gt_idx, iou)], matched_sam set, matched_gt set
    """
    pairs = []
    for i, (sb, ss) in enumerate(zip(sam_boxes, sam_supercats)):
        for j, (gb, gs) in enumerate(zip(gt_boxes, gt_supercats)):
            if ss != gs:
                continue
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


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def main():
    # Load mapping table
    with open(MAPPING_JSON) as f:
        prompt_to_supercat = json.load(f)

    # Load GT
    with open(GT_JSON) as f:
        gt_data = json.load(f)

    cat_id_to_supercat = {c['id']: c['supercategory'] for c in gt_data['categories']}
    img_name_to_id     = {img['file_name']: img['id'] for img in gt_data['images']}
    img_id_to_anns     = defaultdict(list)
    for ann in gt_data['annotations']:
        img_id_to_anns[ann['image_id']].append(ann)

    odor_supercats = sorted({c['supercategory'] for c in gt_data['categories']})

    # Counters
    total_gt      = 0
    total_sam     = 0   # after NMS
    total_tp      = 0

    # Per GT supercategory: gt_count, tp_count
    supercat_gt = defaultdict(int)
    supercat_tp = defaultdict(int)

    # Per SAM3 prompt: prediction_count (after NMS), tp_count
    prompt_pred = defaultdict(int)
    prompt_tp   = defaultdict(int)

    # Unknown prompts seen
    unknown_prompts = set()

    # Per-image results for JSON output
    image_results = []

    sam_files = sorted(
        f for f in os.listdir(SAM3_DIR)
        if f.endswith('.json') and f != 'all_detections.json'
    )

    processed = 0
    skipped   = 0

    for fname in sam_files:
        img_name = fname.replace('.json', '.jpg')
        img_id   = img_name_to_id.get(img_name)
        if img_id is None or img_id not in img_id_to_anns:
            skipped += 1
            continue

        with open(os.path.join(SAM3_DIR, fname)) as f:
            sam = json.load(f)

        # --- GT boxes ---
        gt_anns = img_id_to_anns[img_id]
        gt_boxes     = []
        gt_supercats = []
        for a in gt_anns:
            sc = cat_id_to_supercat[a['category_id']]
            if sc in EXCLUDE:
                continue
            x, y, w, h = a['bbox']
            gt_boxes.append([x, y, x + w, y + h])
            gt_supercats.append(sc)

        # --- SAM3 boxes: apply NMS first ---
        anns = [a for a in sam['annotations']
                if prompt_to_supercat.get(a['class_name']) not in EXCLUDE]
        raw_boxes  = [a['bbox'] for a in anns]
        raw_scores = [a.get('confidence', a.get('mask_score', 1.0)) for a in anns]
        raw_names  = [a['class_name'] for a in anns]

        if raw_boxes:
            keep = nms(raw_boxes, raw_scores, NMS_IOU)
        else:
            keep = []

        sam_boxes     = [raw_boxes[i] for i in keep]
        sam_names     = [raw_names[i] for i in keep]
        sam_supercats = []
        for name in sam_names:
            supercat = prompt_to_supercat.get(name)
            if supercat is None:
                unknown_prompts.add(name)
                supercat = '__unknown__'
            sam_supercats.append(supercat)

        # --- Matching ---
        matches, matched_sam, matched_gt = greedy_match(
            sam_boxes, sam_supercats, gt_boxes, gt_supercats, MATCH_IOU
        )

        n_gt      = len(gt_boxes)
        n_sam     = len(sam_boxes)
        n_matched = len(matches)

        total_gt  += n_gt
        total_sam += n_sam
        total_tp  += n_matched

        # Per-supercat GT counts
        for gs in gt_supercats:
            supercat_gt[gs] += 1

        # Per-supercat TP (from matched GT side)
        for _, gt_idx, _ in matches:
            supercat_tp[gt_supercats[gt_idx]] += 1

        # Per-prompt counts
        for i, name in enumerate(sam_names):
            prompt_pred[name] += 1
            if i in matched_sam:
                prompt_tp[name] += 1

        image_results.append({
            'image':     img_name,
            'n_gt':      n_gt,
            'n_sam_raw': len(raw_boxes),
            'n_sam_nms': n_sam,
            'n_tp':      n_matched,
            'recall':    round(n_matched / n_gt, 4) if n_gt else None,
            'precision': round(n_matched / n_sam, 4) if n_sam else None,
        })
        processed += 1

    # --- Aggregate metrics ---
    precision = total_tp / total_sam if total_sam else 0.0
    recall    = total_tp / total_gt  if total_gt  else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) else 0.0)

    recall_by_supercat = {}
    for sc in odor_supercats:
        gt_n  = supercat_gt[sc]
        tp_n  = supercat_tp[sc]
        recall_by_supercat[sc] = {
            'gt_count': gt_n,
            'tp_count': tp_n,
            'recall':   round(tp_n / gt_n, 4) if gt_n else None,
        }

    all_prompts = sorted(set(list(prompt_pred.keys())))
    precision_by_prompt = {}
    for p in all_prompts:
        pred_n = prompt_pred[p]
        tp_n   = prompt_tp[p]
        precision_by_prompt[p] = {
            'predictions': pred_n,
            'tp':          tp_n,
            'precision':   round(tp_n / pred_n, 4) if pred_n else None,
            'mapped_to':   prompt_to_supercat.get(p, '__unknown__'),
        }

    summary = {
        'images_processed': processed,
        'images_skipped':   skipped,
        'iou_nms':          NMS_IOU,
        'iou_match':        MATCH_IOU,
        'total_gt':         total_gt,
        'total_sam_after_nms': total_sam,
        'total_tp':         total_tp,
        'overall_precision': round(precision, 4),
        'overall_recall':    round(recall, 4),
        'overall_f1':        round(f1, 4),
        'unknown_prompts':   sorted(unknown_prompts),
    }

    results = {
        'summary':             summary,
        'recall_by_supercat':  recall_by_supercat,
        'precision_by_prompt': precision_by_prompt,
        'per_image':           image_results,
    }

    with open(OUT_JSON, 'w') as f:
        json.dump(results, f, indent=2)

    # --- Report ---
    report = build_report(summary, recall_by_supercat, precision_by_prompt, odor_supercats)
    with open(OUT_REPORT, 'w') as f:
        f.write(report)

    print(report)
    print(f"\nFull results saved to : {OUT_JSON}")
    print(f"Report saved to       : {OUT_REPORT}")


def build_report(summary, recall_by_supercat, precision_by_prompt, odor_supercats):
    lines = []
    s = summary
    lines.append("=" * 65)
    lines.append("SAM3 vs ODOR EVALUATION REPORT")
    lines.append("=" * 65)
    lines.append(f"Images processed      : {s['images_processed']}")
    lines.append(f"Images skipped (no GT): {s['images_skipped']}")
    lines.append(f"NMS IoU threshold     : {s['iou_nms']}")
    lines.append(f"Match IoU threshold   : {s['iou_match']}")
    lines.append(f"Total GT boxes        : {s['total_gt']}")
    lines.append(f"Total SAM3 (post-NMS) : {s['total_sam_after_nms']}")
    lines.append(f"Total TP matches      : {s['total_tp']}")
    lines.append("")
    lines.append(f"Overall Precision     : {s['overall_precision']:.3f}")
    lines.append(f"Overall Recall        : {s['overall_recall']:.3f}")
    lines.append(f"Overall F1            : {s['overall_f1']:.3f}")

    if s['unknown_prompts']:
        lines.append(f"\nWARNING — unmapped prompts: {s['unknown_prompts']}")

    lines.append("")
    lines.append("-" * 65)
    lines.append("RECALL PER SUPERCATEGORY  (sorted worst → best)")
    lines.append("-" * 65)
    lines.append(f"  {'Supercategory':<22}  {'Recall':>6}  {'TP':>5}  {'GT':>5}")
    lines.append(f"  {'-'*22}  {'-'*6}  {'-'*5}  {'-'*5}")

    entries = []
    for sc in odor_supercats:
        d = recall_by_supercat[sc]
        r = d['recall'] if d['recall'] is not None else -1
        entries.append((r, sc, d))
    for r, sc, d in sorted(entries):
        recall_str = f"{d['recall']:.3f}" if d['recall'] is not None else "  N/A"
        lines.append(f"  {sc:<22}  {recall_str:>6}  {d['tp_count']:>5}  {d['gt_count']:>5}")

    lines.append("")
    lines.append("-" * 65)
    lines.append("PRECISION PER PROMPT  (sorted worst → best)")
    lines.append("-" * 65)
    lines.append(f"  {'Prompt':<25}  {'→ Supercat':<22}  {'Prec':>5}  {'TP':>5}  {'Pred':>5}")
    lines.append(f"  {'-'*25}  {'-'*22}  {'-'*5}  {'-'*5}  {'-'*5}")

    prompt_entries = []
    for p, d in precision_by_prompt.items():
        r = d['precision'] if d['precision'] is not None else -1
        prompt_entries.append((r, p, d))
    for r, p, d in sorted(prompt_entries):
        prec_str = f"{d['precision']:.3f}" if d['precision'] is not None else "  N/A"
        lines.append(
            f"  {p:<25}  {d['mapped_to']:<22}  {prec_str:>5}  "
            f"{d['tp']:>5}  {d['predictions']:>5}"
        )

    return "\n".join(lines)


if __name__ == '__main__':
    main()
