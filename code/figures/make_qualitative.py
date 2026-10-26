"""
Qualitative figures for the thesis: ground truth vs Stage 1 vs full pipeline.

Renders, for each selected test image, three panels:
  (a) ground truth          - annotated boxes with their leaf labels
  (b) Stage 1 (SAM 3)       - predicted boxes with the SUPERCATEGORY implied by
                              the prompt, i.e. what Stage 2 receives
  (c) full pipeline         - the same boxes with the leaf label Stage 2 assigned

Panel (b) deliberately shows supercategories: that is the information the
pipeline actually carries between the stages, and the contrast with (c) is the
contribution of Stage 2. Use --single-stage for a fourth panel showing SAM 3's
own prompt word as a leaf label, which is the no-Stage-2 control.

Images are chosen automatically: moderate object count, and (by default) ranked
by how many predictions Stage 2 relabels, so the figure shows the mechanism
rather than an arbitrary scene. Pass --images to override.

No GPU. Writes PNGs into thesis-templates-master/figures/.
"""
import argparse, json, os
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont

BASE      = "/home/woody/iwi5/iwi5380h"
IMAGE_DIR = f"{BASE}/ODOR/images-2"
GT_JSON   = f"{BASE}/instances_test.json"
RAW_TAX   = f"{BASE}/instances_all.json"
STAGE1    = f"{BASE}/thesis/only_leaf_threshold_0.3"
PIPELINE  = f"{BASE}/thesis/pipeline_all_preds_only_leaf_threshold_0.3_official.json"
OUT_DIR   = f"{BASE}/thesis/thesis-templates-master/figures"
FONT      = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_ALT  = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

GT_COLOUR   = (232, 119, 34)    # orange, as in the dataset publication
PRED_COLOUR = (60, 110, 200)    # blue for our predictions
CONF_MIN    = 0.5               # only draw confident detections, for legibility

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6, help="how many images to render")
ap.add_argument("--images", nargs="*", default=None, help="file names to force")
ap.add_argument("--min-objects", type=int, default=3)
ap.add_argument("--max-objects", type=int, default=12)
ap.add_argument("--single-stage", action="store_true",
                help="also render SAM 3's own prompt label (the no-Stage-2 control)")
ap.add_argument("--mode", default="changed",
                choices=["changed", "success", "failure"],
                help="rank by relabelling activity, by Stage-2 correctness, "
                     "or by Stage-2 error (for a failure-case figure)")
args = ap.parse_args()
os.makedirs(OUT_DIR, exist_ok=True)


def load_font(size):
    for path in (FONT, FONT_ALT):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(img, items, colour):
    """items: list of (xyxy, label). Labels are drawn in a filled chip."""
    im = img.copy()
    d = ImageDraw.Draw(im)
    scale = max(im.size) / 700
    width = max(2, int(2 * scale))
    font = load_font(max(11, int(13 * scale)))
    for (x1, y1, x2, y2), label in items:
        d.rectangle([x1, y1, x2, y2], outline=colour, width=width)
        if not label:
            continue
        tw, th = d.textbbox((0, 0), label, font=font)[2:]
        ty = y1 - th - 4 if y1 - th - 4 > 0 else y1
        d.rectangle([x1, ty, x1 + tw + 8, ty + th + 4], fill=colour)
        d.text((x1 + 4, ty + 2), label, fill=(255, 255, 255), font=font)
    return im


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    if not i:
        return 0.0
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)


# ---- data ----------------------------------------------------------------
gt = json.load(open(GT_JSON))
img_name = {im["id"]: im["file_name"] for im in gt["images"]}
name_id   = {v: k for k, v in img_name.items()}
cat_name  = {c["id"]: c["name"] for c in gt["categories"]}
cat_super = {c["id"]: c["supercategory"] for c in gt["categories"]}

gt_by_img = defaultdict(list)
for a in gt["annotations"]:
    x, y, w, h = a["bbox"]
    gt_by_img[a["image_id"]].append(((x, y, x + w, y + h), cat_name[a["category_id"]]))

# prompt -> supercategory, from the raw vocabulary (leaf-only prompts)
raw = json.load(open(RAW_TAX))
p2s = {c["name"]: c["supercategory"] for c in raw["categories"]}
p2s.update({"reptile": "reptile/amphibia", "amphibian": "reptile/amphibia"})

stage1_by_img = defaultdict(list)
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
        if a["confidence"] >= CONF_MIN and a["class_name"] in p2s:
            stage1_by_img[iid].append((tuple(a["bbox"]), a["class_name"],
                                       p2s[a["class_name"]], a["confidence"]))

pipe_by_img = defaultdict(list)
for p in json.load(open(PIPELINE)):
    if p["score"] >= CONF_MIN:
        x, y, w, h = p["bbox"]
        pipe_by_img[p["image_id"]].append(((x, y, x + w, y + h),
                                           cat_name.get(p["category_id"], "?")))

# ---- choose images -------------------------------------------------------
if args.images:
    chosen = [name_id[n] for n in args.images if n in name_id]
else:
    scored = []
    for iid, anns in gt_by_img.items():
        if not (args.min_objects <= len(anns) <= args.max_objects):
            continue
        s1, pp = stage1_by_img.get(iid, []), pipe_by_img.get(iid, [])
        if not (3 <= len(pp) <= args.max_objects) or not s1:
            continue
        # how often does Stage 2 change SAM 3's own prompt word?
        changed = sum(1 for (b, leaf) in pp
                      for (b1, prompt, _, _) in s1
                      if b1 == b and prompt != leaf)
        # does a prediction's leaf agree with the GT leaf of the box it overlaps?
        def best_gt(box):
            bx = max(anns, key=lambda g: _iou(box, g[0]), default=None)
            return bx[1] if bx and _iou(box, bx[0]) >= 0.5 else None
        hits = sum(1 for b, leaf in pp if best_gt(b) == leaf)
        miss = sum(1 for b, leaf in pp
                   if best_gt(b) is not None and best_gt(b) != leaf)
        key = {"changed": changed, "success": hits, "failure": miss}[args.mode]
        scored.append((key, -abs(len(pp) - len(anns)), iid))
    scored.sort(reverse=True)
    chosen = [iid for _, _, iid in scored[:args.n]]

print(f"rendering {len(chosen)} images into {OUT_DIR}")
for rank, iid in enumerate(chosen, 1):
    fn = img_name[iid]
    img = Image.open(os.path.join(IMAGE_DIR, fn)).convert("RGB")
    stem = f"qual_{args.mode}{rank}"
    draw(img, gt_by_img[iid], GT_COLOUR).save(f"{OUT_DIR}/{stem}_a_gt.png")
    draw(img, [(b, sc) for b, _, sc, _ in stage1_by_img[iid]],
         PRED_COLOUR).save(f"{OUT_DIR}/{stem}_b_stage1.png")
    draw(img, pipe_by_img[iid], PRED_COLOUR).save(f"{OUT_DIR}/{stem}_c_pipeline.png")
    if args.single_stage:
        draw(img, [(b, pr) for b, pr, _, _ in stage1_by_img[iid]],
             PRED_COLOUR).save(f"{OUT_DIR}/{stem}_d_singlestage.png")
    changed = [(pr, leaf) for (b, leaf) in pipe_by_img[iid]
               for (b1, pr, _, _) in stage1_by_img[iid] if b1 == b and pr != leaf]
    print(f"  {stem}: {fn}  gt={len(gt_by_img[iid])} stage1={len(stage1_by_img[iid])} "
          f"pipeline={len(pipe_by_img[iid])} relabelled={len(changed)}")
    for a, b in changed[:4]:
        print(f"      {a} -> {b}")
