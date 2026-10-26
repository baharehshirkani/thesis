"""
SAM3 person detection for SensoryArt (Stage 1 of the gesture pipeline).
Single prompt: "person". Saves one JSON per image with all person boxes >= 0.3.
"""
from PIL import Image
import torch, json, os, numpy as np
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

IMAGE_DIR  = "/home/woody/iwi5/iwi5380h/data/images"
OUTPUT_DIR = "/home/woody/iwi5/iwi5380h/thesis/sensoryart_person_0.3"
PROMPT     = "person"
CONFIDENCE_THRESHOLD = 0.3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_bbox_from_mask(mask):
    if isinstance(mask, torch.Tensor): mask = mask.cpu().numpy()
    if mask.ndim > 2: mask = mask[0]
    ys, xs = np.where((mask > 0.5))
    if len(xs) == 0: return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

def iou(a, b):
    x1,y1 = max(a[0],b[0]), max(a[1],b[1])
    x2,y2 = min(a[2],b[2]), min(a[3],b[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    if inter == 0: return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua>0 else 0.0

def dedup(dets, thr=0.9):
    keep = set(range(len(dets)))
    for i in range(len(dets)):
        if i not in keep: continue
        for j in range(i+1, len(dets)):
            if j in keep and iou(dets[i]['bbox'], dets[j]['bbox']) >= thr:
                keep.discard(j if dets[i]['confidence'] >= dets[j]['confidence'] else i)
    return [dets[i] for i in sorted(keep)]

def get_images(d):
    ext = {'.jpg','.jpeg','.png','.bmp','.tiff','.webp'}
    return sorted(f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in ext)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Loading SAM3 ...")
    model = build_sam3_image_model().to(DEVICE)
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)
    print("SAM3 loaded")

    for idx, name in enumerate(get_images(IMAGE_DIR)):
        out_json = os.path.join(OUTPUT_DIR, os.path.splitext(name)[0] + ".json")
        if os.path.exists(out_json):
            continue
        try:
            image = Image.open(os.path.join(IMAGE_DIR, name)).convert("RGB")
        except Exception as e:
            print(f"  skip {name}: {e}"); continue

        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt=PROMPT)
        dets = []
        if output and "masks" in output:
            for mask, score in zip(output.get("masks", []), output.get("scores", [])):
                bbox = get_bbox_from_mask(mask)
                if bbox is not None and float(score) > CONFIDENCE_THRESHOLD:
                    dets.append({"class_name": "person", "bbox": bbox,
                                 "confidence": float(score)})
        dets = dedup(dets, 0.9)

        w, h = image.size
        json.dump({"image": name, "image_size": {"height": h, "width": w},
                   "annotations": dets}, open(out_json, "w"), indent=2)
        if (idx+1) % 50 == 0:
            print(f"  {idx+1} images | last: {name} -> {len(dets)} persons")

    print("Done.")

if __name__ == "__main__":
    main()