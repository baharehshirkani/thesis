"""
Build crop dataset for Stage 2 (VLM classification).
For every GT box (gesture excluded), save a tight crop and record metadata:
full-scene path + bbox + leaf + supercategory. Serves crop-only, crop+scene,
and LoRA fine-tuning.
"""
import json, os
from collections import defaultdict
from PIL import Image

IMAGE_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
OUT_ROOT  = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops"
SPLITS = {
    "train": "/home/woody/iwi5/iwi5380h/instances_train.json",
    "test":  "/home/woody/iwi5/iwi5380h/instances_test.json",
}
EXCLUDE = {"gesture"}
PAD = 0.0    # fractional padding around the box (0 = tight; try 0.1 for 10% context)


def build_split(split, gt_json):
    with open(gt_json) as f:
        gt = json.load(f)
    cat_leaf  = {c["id"]: c["name"] for c in gt["categories"]}
    cat_super = {c["id"]: c["supercategory"] for c in gt["categories"]}
    img_file  = {im["id"]: im["file_name"] for im in gt["images"]}

    anns_by_img = defaultdict(list)
    for ann in gt["annotations"]:
        if cat_super[ann["category_id"]] in EXCLUDE:
            continue
        anns_by_img[ann["image_id"]].append(ann)

    crop_dir = os.path.join(OUT_ROOT, split, "crops")
    os.makedirs(crop_dir, exist_ok=True)

    records, skipped = [], 0
    for img_id, anns in anns_by_img.items():
        fname = img_file[img_id]
        try:
            img = Image.open(os.path.join(IMAGE_DIR, fname)).convert("RGB")
        except Exception:
            skipped += len(anns); continue
        W, H = img.size
        for ann in anns:
            x, y, w, h = ann["bbox"]
            px, py = w * PAD, h * PAD
            x1, y1 = max(0, int(x - px)), max(0, int(y - py))
            x2, y2 = min(W, int(x + w + px)), min(H, int(y + h + py))
            if x2 <= x1 or y2 <= y1:
                skipped += 1; continue
            crop_name = f"{split}_{ann['id']}.jpg"
            img.crop((x1, y1, x2, y2)).save(
                os.path.join(crop_dir, crop_name), quality=95)
            records.append({
                "crop_path":     os.path.join("crops", crop_name),
                "image_file":    fname,            # full scene, in IMAGE_DIR
                "bbox_xywh":     [x, y, w, h],     # original COCO box
                "leaf":          cat_leaf[ann["category_id"]],
                "supercategory": cat_super[ann["category_id"]],
                "ann_id":        ann["id"],
                "image_id":      img_id,
            })

    meta_path = os.path.join(OUT_ROOT, split, "metadata.jsonl")
    with open(meta_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"[{split}] crops: {len(records)}  skipped: {skipped}  -> {meta_path}")


for split, path in SPLITS.items():
    build_split(split, path)