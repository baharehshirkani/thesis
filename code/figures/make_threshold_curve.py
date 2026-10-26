"""
Stage-1 behaviour as a function of the confidence threshold.

The pipeline keeps every detection above \num{0.3}. This script sweeps that
threshold upwards and reports, for each value, how precision, recall and
supercategory mAP respond. Detections are filtered from the saved 0.3 output,
so no inference is rerun.

Left panel  : precision and recall against the threshold.
Right panel : supercategory mAP against the threshold.

No GPU. Writes a PDF into thesis-templates-master/figures/.
"""
import json, os, glob, io, contextlib
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

BASE   = "/home/woody/iwi5/iwi5380h"
GT     = f"{BASE}/instances_test.json"
RAW    = f"{BASE}/instances_all.json"
OUT    = f"{BASE}/thesis/thesis-templates-master/figures/threshold_curve.pdf"
MAPPING = f"{BASE}/thesis/code/prompt_to_supercat.json"   # hybrid prompt -> supercategory
CONFIGS = [("leaf-only", f"{BASE}/thesis/only_leaf_threshold_0.3", "taxonomy"),
           ("hybrid",    f"{BASE}/thesis/hybrid_threshold_0.3_correction", "hybrid")]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
EXCLUDE = {"gesture"}

gt = json.load(open(GT))
name_id = {im["file_name"]: im["id"] for im in gt["images"]}
cat_sup = {c["id"]: c["supercategory"] for c in gt["categories"]}
sups = sorted({s for s in cat_sup.values()} - EXCLUDE)
sup_id = {s: i + 1 for i, s in enumerate(sups)}

anns, aid = [], 1
n_gt = defaultdict(int)
for a in gt["annotations"]:
    s = cat_sup[a["category_id"]]
    if s in EXCLUDE:
        continue
    anns.append({"id": aid, "image_id": a["image_id"], "category_id": sup_id[s],
                 "bbox": a["bbox"], "area": a.get("area", a["bbox"][2]*a["bbox"][3]),
                 "iscrowd": 0})
    n_gt[a["image_id"]] += 1
    aid += 1
gt_path = "/tmp_supercat_gt.json".replace("/tmp_", f"{BASE}/thesis/_tmp_")
json.dump({"images": gt["images"],
           "categories": [{"id": i, "name": s, "supercategory": "object"} for s, i in sup_id.items()],
           "annotations": anns}, open(gt_path, "w"))
with contextlib.redirect_stdout(io.StringIO()):
    coco_gt = COCO(gt_path)
TOTAL_GT = len(anns)

p2s = {c["name"]: c["supercategory"] for c in json.load(open(RAW))["categories"]}
p2s.update({"reptile": "reptile/amphibia", "amphibian": "reptile/amphibia"})


def iou(a, b):
    ax2, ay2 = a[0]+a[2], a[1]+a[3]
    bx2, by2 = b[0]+b[2], b[1]+b[3]
    ix = max(0, min(ax2, bx2) - max(a[0], b[0]))
    iy = max(0, min(ay2, by2) - max(a[1], b[1]))
    i = ix * iy
    return i / (a[2]*a[3] + b[2]*b[3] - i) if i else 0.0


def nms(preds, thr=0.5):
    groups = defaultdict(list)
    for p in preds:
        groups[(p["image_id"], p["category_id"])].append(p)
    kept = []
    for g in groups.values():
        g = sorted(g, key=lambda x: -x["score"])
        dead = set()
        for i in range(len(g)):
            if i in dead:
                continue
            kept.append(g[i])
            for j in range(i+1, len(g)):
                if j not in dead and iou(g[i]["bbox"], g[j]["bbox"]) >= thr:
                    dead.add(j)
    return kept


HYBRID_MAP = json.load(open(MAPPING))


def load(folder, mapping):
    p2s_local = p2s if mapping == "taxonomy" else HYBRID_MAP
    out = []
    for f in glob.glob(os.path.join(folder, "*.json")):
        if f.endswith("all_detections.json"):
            continue
        d = json.load(open(f))
        if not isinstance(d, dict):
            continue
        iid = name_id.get(d.get("image", ""))
        if iid is None:
            continue
        for a in d.get("annotations", []):
            s = p2s_local.get(a["class_name"])
            if s is None or s in EXCLUDE or s not in sup_id:
                continue
            x1, y1, x2, y2 = a["bbox"]
            out.append({"image_id": iid, "category_id": sup_id[s],
                        "bbox": [x1, y1, x2-x1, y2-y1], "score": a["confidence"]})
    return out


def evaluate(preds):
    """COCO mAP plus corpus precision and recall at IoU 0.5."""
    if not preds:
        return 0.0, 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco_gt.loadRes(preds)
        E = COCOeval(coco_gt, dt, "bbox")
        E.evaluate(); E.accumulate(); E.summarize()
    gt_by = defaultdict(list)
    for a in anns:
        gt_by[(a["image_id"], a["category_id"])].append(a["bbox"])
    used, tp = set(), 0
    for p in sorted(preds, key=lambda x: -x["score"]):
        best, bk = 0.0, None
        for k, g in enumerate(gt_by[(p["image_id"], p["category_id"])]):
            if (p["image_id"], p["category_id"], k) in used:
                continue
            v = iou(p["bbox"], g)
            if v > best:
                best, bk = v, k
        if best >= 0.5 and bk is not None:
            used.add((p["image_id"], p["category_id"], bk)); tp += 1
    return E.stats[0]*100, 100*tp/len(preds), 100*tp/TOTAL_GT


fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
styles = {"leaf-only": ("#3C6EC8", "o"), "hybrid": ("#E87722", "s")}
for label, folder, mapping in CONFIGS:
    raw = load(folder, mapping)
    P, R, M = [], [], []
    for t in THRESHOLDS:
        kept = nms([p for p in raw if p["score"] >= t])
        m, p_, r_ = evaluate(kept)
        P.append(p_); R.append(r_); M.append(m)
        print(f"{label:10} thr={t:.1f}  kept={len(kept):6d}  P={p_:5.1f}  R={r_:5.1f}  mAP={m:5.2f}")
    c, mk = styles[label]
    axes[0].plot(THRESHOLDS, P, marker=mk, color=c, label=f"{label}, precision")
    axes[0].plot(THRESHOLDS, R, marker=mk, color=c, ls="--", label=f"{label}, recall")
    axes[1].plot(THRESHOLDS, M, marker=mk, color=c, label=label)

for ax in axes:
    ax.set_xlabel("confidence threshold")
    ax.grid(color="0.9")
    ax.axvline(0.3, color="0.4", lw=1, ls=":")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel(r"\%" if False else "%")
axes[0].set_title("Precision and recall (IoU 0.5)")
axes[1].set_title("Supercategory mAP")
axes[0].legend(fontsize=7.5, frameon=False)
axes[1].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print("\nwrote", OUT)
