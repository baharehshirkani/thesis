"""
Step 4 - Stage 1 on the ODOR TEST split using the prompt set SELECTED on the
held-out selection split.

The prompt list below is the output of
  thesis/code/prompt_selection/select_hybrid_prompts.py
which chose, for each supercategory, between the supercategory word and a set
of concrete words by comparing their AP on a 600-image selection split drawn
from ODOR-train (seed 1, disjoint from test). Selection-split mAP: 20.06,
against 10.47 for the all-supercategory configuration on the same split.

RUN THIS ONCE AND REPORT THE RESULT ONCE. Re-tuning against the number this
produces would reintroduce exactly the test-set bias the procedure removes.

After it finishes, evaluate with the SELECTED-set evaluator - NOT compute_map.py,
whose hardcoded prompt table covers only the 49 hybrid prompts and would
silently discard ~90 of the prompts below:
  python ~/thesis/code/prompt_selection/compute_map_selected.py \
      --folder selected_threshold_0.3

Settings are identical to the other Stage-1 runs: confidence 0.3,
class-agnostic dedup at IoU 0.9, one JSON per image.
"""
from PIL import Image
import torch, json, os, numpy as np
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

IMAGE_DIR  = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
OUTPUT_DIR = "/home/woody/iwi5/iwi5380h/thesis/selected_threshold_0.3"
TEST_JSON  = "/home/woody/iwi5/iwi5380h/instances_test.json"

CONFIDENCE_THRESHOLD = 0.3
DEDUP_IOU            = 0.9
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Encode each image once and reuse across prompts. Set True to re-encode per
# prompt (slower; matches only_leaf.py).
REENCODE_PER_PROMPT = False

# ---------------------------------------------------------------------------
# SELECTED PROMPT SET (129 prompts)
#
# NOTE on `gesture`: the selection procedure does not decide this supercategory,
# because gesture is excluded from the object-level mAP (as in compute_map.py).
# It is prompted with "person" here, matching the gesture pipeline described in
# the methodology - the literal word "gesture" is not a groundable phrase. This
# is a documented choice made independently of test performance, not a tuned one.
# ---------------------------------------------------------------------------
SELECTED_PROMPTS = [
    # --- bird ---
    "bird",
    # --- clothing ---
    "belt", "gloves",
    # --- drinking vessel ---
    "jug", "bottle", "cup", "glass", "barrel", "pot",
    # --- fish ---
    "fish",
    # --- flower ---
    "anemone", "bellflower", "carnation", "chess flower", "columbine",
    "cornflower", "daffodil", "dahlia", "daisy", "dandelion", "flower",
    "forget-me-not", "geranium", "heliotrope", "hyacinth", "iris",
    "jasmine", "lilac", "lily", "lily of the valley", "matthiola",
    "neroli", "peony", "petunia", "poppy", "ranunculus", "rose",
    "snowflake", "tulip", "violet",
    # --- food ---
    "food",
    # --- fruit ---
    "apple", "apricot", "blackberry", "cherry", "currant", "fig", "fruit",
    "grapes", "lemon", "melon", "orange", "peach", "pear", "physalis",
    "plum", "pomegranate", "strawberry",
    # --- gesture ---
    "person",
    # --- insect ---
    "ant", "bug", "butterfly", "caterpillar", "dragonfly", "fly", "insect",
    "moth",
    # --- invertebrate ---
    "snail",
    # --- jewellery ---
    "bracelet", "earring", "jewellery", "necklace", "pomander", "ring",
    # --- lamp ---
    "lamp",
    # --- lighting ---
    "lighting",
    # --- mammal ---
    "big cat", "camel", "cat", "cow", "deer", "dog", "donkey", "goat",
    "horse", "mammal", "monkey", "pig", "rabbit", "sheep",
    # --- misc ---
    "animal corpse", "dead animal", "hand fan", "handkerchief", "watch",
    "wig",
    # --- nut ---
    "nut",
    # --- reptile/amphibia ---
    "reptile", "amphibian", "snake", "lizard", "frog",
    # --- seafood ---
    "seafood",
    # --- smoke-related ---
    "incense burner", "chimney", "fire",
    # --- smoking equipment ---
    "clay pipe", "meerschaum pipe", "churchwarden pipe", "tobacco pipe",
    "ashtray", "tobacco", "matchbox", "cigar",
    # --- vegetable ---
    "artichoke", "asparagus", "cabbage", "carrot", "cauliflower", "celery",
    "garlic", "mushroom", "olive", "onion", "pepper", "pumpkin", "radish",
    "spring onion", "vegetable",
]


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

    with open(TEST_JSON) as f:
        test_images = sorted({im["file_name"] for im in json.load(f)["images"]})

    print(f"test images    : {len(test_images)}")
    print(f"prompts        : {len(SELECTED_PROMPTS)}")
    print(f"output         : {OUTPUT_DIR}\n")

    print("Loading SAM3 ...")
    model = build_sam3_image_model().to(DEVICE)
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)
    print("SAM3 loaded\n")

    done = skipped = 0
    for idx, name in enumerate(test_images, 1):
        out_json = os.path.join(OUTPUT_DIR, os.path.splitext(name)[0] + ".json")
        if os.path.exists(out_json):
            skipped += 1
            continue
        try:
            image = Image.open(os.path.join(IMAGE_DIR, name)).convert("RGB")
        except Exception as e:
            print(f"  skip {name}: {e}")
            continue

        state = None if REENCODE_PER_PROMPT else processor.set_image(image)

        dets = []
        for p in SELECTED_PROMPTS:
            dets.extend(detect(processor, image, state, p))
        dets = dedup(dets)

        w, h = image.size
        with open(out_json, "w") as f:
            json.dump({"image": name,
                       "image_size": {"height": h, "width": w},
                       "annotations": dets}, f, indent=2)
        done += 1
        if done % 10 == 0:
            print(f"  {idx}/{len(test_images)} | last: {name} -> {len(dets)} dets")

    print(f"\nDone. written={done} skipped(existing)={skipped}")
    print(f"\nNow run (NOT compute_map.py - it silently drops ~90 of these prompts):\n"
          f"  python ~/thesis/code/prompt_selection/compute_map_selected.py "
          f"--folder selected_threshold_0.3")


if __name__ == "__main__":
    main()
