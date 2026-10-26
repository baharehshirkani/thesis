"""
Step 2 - run SAM 3 once on the selection split with the UNION of all candidate
prompts. This is the only GPU job in the procedure.

Because every detection is tagged with the prompt that produced it
(class_name), any candidate configuration can afterwards be scored by
filtering these saved detections - no further SAM 3 runs are needed.

Output: one JSON per image in OUTPUT_DIR, in the same format the other
Stage-1 scripts produce:
  {"image": ..., "image_size": {...},
   "annotations": [{"class_name":..., "bbox":[x1,y1,x2,y2], "confidence":...}]}

Resumable: images whose JSON already exists are skipped, so the job can be
requeued after a timeout.

Run (on a GPU node):
  python sam3_union_selection.py
"""
import json, os, sys
import numpy as np
import torch
from PIL import Image

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from candidates import build_candidates, union_prompts

HERE       = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR  = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
IMAGE_LIST = os.path.join(HERE, "selection_images.json")
OUTPUT_DIR = "/home/woody/iwi5/iwi5380h/thesis/selection_union_0.3"

CONFIDENCE_THRESHOLD = 0.3
DEDUP_IOU            = 0.9
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The image is encoded once per image and reused across all prompts. If that
# ever looks wrong, set this True to re-encode per prompt (much slower, but it
# matches what only_leaf.py does).
REENCODE_PER_PROMPT = False


def get_bbox_from_mask(mask):
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    if mask.ndim > 2:
        mask = mask[0]
    ys, xs = np.where(mask > 0.5)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def dedup(dets, thr=DEDUP_IOU):
    """Class-agnostic: identical to the other Stage-1 scripts."""
    keep = set(range(len(dets)))
    for i in range(len(dets)):
        if i not in keep:
            continue
        for j in range(i + 1, len(dets)):
            if j in keep and iou(dets[i]["bbox"], dets[j]["bbox"]) >= thr:
                keep.discard(j if dets[i]["confidence"] >= dets[j]["confidence"] else i)
    return [dets[i] for i in sorted(keep)]


def detect(processor, image, state, prompt):
    out = []
    try:
        st = processor.set_image(image) if REENCODE_PER_PROMPT else state
        output = processor.set_text_prompt(state=st, prompt=prompt)
        if not output or "masks" not in output:
            return out
        for mask, score in zip(output.get("masks", []), output.get("scores", [])):
            bbox = get_bbox_from_mask(mask)
            if bbox is not None and float(score) > CONFIDENCE_THRESHOLD:
                out.append({"class_name": prompt, "bbox": bbox,
                            "confidence": float(score)})
    except Exception as e:
        print(f"      '{prompt}': {e}")
    return out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    with open(IMAGE_LIST) as f:
        meta = json.load(f)
    images = meta["images"]

    prompts = union_prompts(build_candidates())
    print(f"selection images : {len(images)} (n={meta['n']}, seed={meta['seed']})")
    print(f"union prompts    : {len(prompts)}")
    print(f"output           : {OUTPUT_DIR}")
    print(f"re-encode/prompt : {REENCODE_PER_PROMPT}\n")

    print("Loading SAM3 ...")
    model = build_sam3_image_model().to(DEVICE)
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)
    print("SAM3 loaded\n")

    done = skipped = 0
    for idx, name in enumerate(images, 1):
        out_json = os.path.join(OUTPUT_DIR, os.path.splitext(name)[0] + ".json")
        if os.path.exists(out_json):
            skipped += 1
            continue

        path = os.path.join(IMAGE_DIR, name)
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"  skip {name}: {e}")
            continue

        state = None if REENCODE_PER_PROMPT else processor.set_image(image)

        dets = []
        for p in prompts:
            dets.extend(detect(processor, image, state, p))
        dets = dedup(dets)

        w, h = image.size
        with open(out_json, "w") as f:
            json.dump({"image": name,
                       "image_size": {"height": h, "width": w},
                       "annotations": dets}, f, indent=2)
        done += 1
        if done % 10 == 0:
            print(f"  {idx}/{len(images)} | last: {name} -> {len(dets)} dets")

    print(f"\nDone. written={done} skipped(existing)={skipped}")


if __name__ == "__main__":
    main()
