"""
Does Stage 2 have something to say about WHICH boxes are real?

The pipeline currently ranks its predictions by SAM 3's confidence alone, so the
VLM's opinion never reaches the metric. This script asks the VLM, for every
prediction the pipeline already made, two yes/no questions:

  super : "Does the red box contain a <supercategory>?"
  leaf  : "Is the object in the red box a <predicted leaf>?"

Each answer is scored as P(Yes) from the logits of a single forward pass - no
generation - and cached to a JSONL file, so the re-ranking below can be redone
on CPU without touching the GPU again. The boxes and the labels are NOT changed:
only the score that orders the predictions, which is what COCO mAP reads.

A confidence threshold cannot improve mAP (the metric sweeps that score itself),
but a *different* score can, by moving false positives down the ranking.

NOTE ON METHOD: the variants below are all evaluated on the test split. That is
legitimate as a diagnostic - it measures whether the signal exists at all - but
picking the winner here and reporting it as the pipeline's result would be
test-set selection. If a variant is adopted, re-select it on the selection
split, as in the Stage-1 prompt procedure.

Resumable: rerun the same command to continue an interrupted job.
"""
import argparse, json, os
from collections import defaultdict
import torch
from PIL import Image, ImageDraw
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

BASE      = "/home/woody/iwi5/iwi5380h/thesis"
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
GT_JSON   = "/home/woody/iwi5/iwi5380h/instances_test.json"
LEAF_GT   = os.path.join(BASE, "leaf_gt_all.json")
MODEL_ID  = "Qwen/Qwen3-VL-4B-Instruct"
MAX_SIDE  = 1024          # scenes are downscaled for speed; boxes scale with them

ap = argparse.ArgumentParser()
ap.add_argument("--preds", default=os.path.join(
    BASE, "pipeline_all_preds_only_leaf_threshold_0.3_official.json"))
ap.add_argument("--tag", default="leaf_only")
ap.add_argument("--questions", default="both", choices=["super", "leaf", "both"])
ap.add_argument("--limit", type=int, default=0, help="debug: only N predictions")
args = ap.parse_args()

CACHE = os.path.join(BASE, f"verify_scores_{args.tag}.jsonl")

# ---- predictions + label lookup ------------------------------------------
preds = json.load(open(args.preds))
if args.limit:
    preds = preds[:args.limit]
gt = json.load(open(GT_JSON))
img_file = {im["id"]: im["file_name"] for im in gt["images"]}
cat_name = {c["id"]: c["name"] for c in gt["categories"]}
cat_sup  = {c["id"]: c["supercategory"] for c in gt["categories"]}
print(f"predictions: {len(preds)} from {os.path.basename(args.preds)}")

done = {}
if os.path.exists(CACHE):
    for l in open(CACHE):
        r = json.loads(l)
        done[r["i"]] = r
    print(f"resuming: {len(done)} already scored")

todo = [i for i in range(len(preds)) if i not in done]
if todo:
    print("Loading model ...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype="auto", device_map="auto")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model.eval()
    tok = processor.tokenizer
    YES = tok.encode("Yes", add_special_tokens=False)[0]
    NO  = tok.encode("No",  add_special_tokens=False)[0]

    def p_yes(image, question):
        """P(Yes) vs P(No) at the first generated token - one forward pass."""
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text",  "text": question + " Answer Yes or No."}]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
        y, n = logits[YES].float(), logits[NO].float()
        return float(torch.softmax(torch.stack([y, n]), 0)[0])

    def scene(image_id):
        img = Image.open(os.path.join(IMAGE_DIR, img_file[image_id])).convert("RGB")
        s = min(1.0, MAX_SIDE / max(img.size))
        if s < 1.0:
            img = img.resize((int(img.width * s), int(img.height * s)))
        return img, s

    by_img = defaultdict(list)
    for i in todo:
        by_img[preds[i]["image_id"]].append(i)

    out = open(CACHE, "a")
    n = 0
    for img_id, idxs in by_img.items():
        base_img, s = scene(img_id)
        for i in idxs:
            p = preds[i]
            x, y, w, h = [v * s for v in p["bbox"]]
            im = base_img.copy()
            line = max(3, int(0.005 * max(im.size)))
            ImageDraw.Draw(im).rectangle([x, y, x + w, y + h],
                                         outline=(255, 0, 0), width=line)
            sup, leaf = cat_sup[p["category_id"]], cat_name[p["category_id"]]
            rec = {"i": i}
            if args.questions in ("super", "both"):
                rec["p_super"] = p_yes(im, f"Does the red box contain a {sup}?")
            if args.questions in ("leaf", "both"):
                rec["p_leaf"] = p_yes(im, f"Is the object in the red box a {leaf}?")
            out.write(json.dumps(rec) + "\n")
            done[i] = rec
            n += 1
            if n % 200 == 0:
                out.flush()
                print(f"  {n}/{len(todo)} scored", flush=True)
    out.close()

# ---- re-rank and evaluate -------------------------------------------------
coco_gt = COCO(LEAF_GT)

def evaluate(score_fn, label):
    res = []
    for i, p in enumerate(preds):
        r = done.get(i)
        if r is None:
            continue
        s = score_fn(p["score"], r.get("p_super", 1.0), r.get("p_leaf", 1.0))
        res.append({**p, "score": float(s)})
    dt = coco_gt.loadRes(res)
    E = COCOeval(coco_gt, dt, "bbox")
    E.evaluate(); E.accumulate()
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        E.summarize()
    print(f"  {label:34} mAP={E.stats[0]*100:6.2f}  AP50={E.stats[1]*100:6.2f}  "
          f"AP75={E.stats[2]*100:6.2f}")

print(f"\n=== re-ranking, {len(done)} scored predictions ({args.tag}) ===")
evaluate(lambda c, s, l: c,         "SAM 3 confidence (baseline)")
evaluate(lambda c, s, l: s,         "P(yes | supercategory) only")
evaluate(lambda c, s, l: l,         "P(yes | leaf) only")
evaluate(lambda c, s, l: c * s,     "confidence x P(super)")
evaluate(lambda c, s, l: c * l,     "confidence x P(leaf)")
evaluate(lambda c, s, l: c * s * l, "confidence x P(super) x P(leaf)")

# how well does each signal separate, on its own?
import statistics as stat
for key in ("p_super", "p_leaf"):
    v = [r[key] for r in done.values() if key in r]
    if v:
        print(f"\n{key}: mean={stat.mean(v):.3f} median={sorted(v)[len(v)//2]:.3f} "
              f"share>0.5={sum(x > 0.5 for x in v)/len(v):.3f}")
print(f"\ncached scores -> {CACHE} (re-ranking can be redone on CPU)")
