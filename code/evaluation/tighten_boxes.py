"""
Recompute tight bounding boxes from segmentation masks (RLE).
SAM3's predicted bboxes are loose — the masks are more precise.
Saves updated JSONs to hybrid_threshold_0.3_tight/.
Then re-run compute_map.py pointing at the new folder.
"""

import json
import os
import numpy as np
from pycocotools import mask as mask_utils

SOURCE_DIR = "/home/woody/iwi5/iwi5380h/thesis/hybrid_threshold_0.3"
OUT_DIR    = "/home/woody/iwi5/iwi5380h/thesis/hybrid_threshold_0.3_tight"


def tight_bbox_from_rle(seg):
    """Decode RLE mask and return tight [x1, y1, x2, y2] bbox."""
    rle = {
        "size":   seg["size"],
        "counts": seg["counts"].encode("utf-8")   # pycocotools needs bytes
    }
    mask = mask_utils.decode(rle)   # H×W binary array
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return None
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return [float(x1), float(y1), float(x2), float(y2)]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    json_files = sorted(f for f in os.listdir(SOURCE_DIR) if f.endswith(".json"))
    print(f"Found {len(json_files)} JSON files.\n")

    total_updated = 0
    total_skipped = 0

    for i, fname in enumerate(json_files):
        with open(os.path.join(SOURCE_DIR, fname)) as f:
            data = json.load(f)

        if not isinstance(data, dict):
            continue

        for ann in data.get("annotations", []):
            seg = ann.get("segmentation")
            if not seg:
                total_skipped += 1
                continue
            bbox = tight_bbox_from_rle(seg)
            if bbox is not None:
                ann["bbox"] = bbox
                total_updated += 1
            else:
                total_skipped += 1

        with open(os.path.join(OUT_DIR, fname), "w") as f:
            json.dump(data, f)

        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{len(json_files)} files ...")

    print(f"\nDone.")
    print(f"  Boxes updated : {total_updated:,}")
    print(f"  Boxes skipped : {total_skipped:,}")
    print(f"  Saved to      : {OUT_DIR}")


if __name__ == "__main__":
    main()
