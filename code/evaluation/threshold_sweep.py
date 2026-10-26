"""
Threshold sweep: re-filter SAM3 outputs saved at 0.3 into separate folders
for thresholds 0.4, 0.5, 0.6, 0.7 — no inference rerun needed.
Saves both filtered JSON and annotated JPG for each threshold.
"""

import json
import os
import colorsys

import cv2
import numpy as np

SOURCE_DIR = "/home/woody/iwi5/iwi5380h/thesis/hybrid_threshold_0.3_correction"
IMAGES_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
BASE_OUT   = "/home/woody/iwi5/iwi5380h/thesis"
THRESHOLDS = [0.4, 0.5, 0.6, 0.7]


def get_color(idx, total):
    h = (idx / max(total, 1)) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.8, 0.9)
    return (int(r * 255), int(g * 255), int(b * 255))


def draw_annotations(img_path, annotations):
    img = cv2.imread(img_path)
    if img is None:
        return None
    total = len(annotations)
    for idx, ann in enumerate(annotations):
        x1, y1, x2, y2 = [int(x) for x in ann["bbox"]]
        color = get_color(idx, total)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{ann['class_name']}: {ann['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def main():
    json_files = sorted(f for f in os.listdir(SOURCE_DIR) if f.endswith(".json"))
    print(f"Found {len(json_files)} JSON files in source folder.\n")

    for threshold in THRESHOLDS:
        out_dir = os.path.join(BASE_OUT, f"hybrid_threshold_{threshold:.1f}_correction")
        os.makedirs(out_dir, exist_ok=True)

        kept_total    = 0
        dropped_total = 0

        for fname in json_files:
            src_path = os.path.join(SOURCE_DIR, fname)
            with open(src_path) as f:
                data = json.load(f)

            if not isinstance(data, dict):
                continue

            original   = data.get("annotations", [])
            filtered   = [a for a in original if a["confidence"] >= threshold]
            kept_total    += len(filtered)
            dropped_total += len(original) - len(filtered)

            data["annotations"] = filtered

            # save filtered JSON
            out_json = os.path.join(out_dir, fname)
            with open(out_json, "w") as f:
                json.dump(data, f)

            # save annotated image
            img_name  = data.get("image", fname.replace(".json", ".jpg"))
            img_path  = os.path.join(IMAGES_DIR, img_name)
            annotated = draw_annotations(img_path, filtered)
            if annotated is not None:
                out_img = os.path.join(out_dir, img_name)
                cv2.imwrite(out_img, annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])

        print(
            f"threshold={threshold:.1f}  kept={kept_total:,}  "
            f"dropped={dropped_total:,}  → {out_dir}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
