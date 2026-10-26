"""
SAM3 Super-Category Detection Script
Uses SAM3 for text-prompted image segmentation.
Processes images with 21 super-categories in batches of 5.

OUTPUT FORMAT:
- output_dir/
    - {image_name}.jpg          (annotated image with segmentation overlay)
    - {image_name}.json         (all detections for that image)
    - all_detections.json       (combined results)
"""

from PIL import Image
import torch
import json
import os
import numpy as np
import cv2
import colorsys
from pycocotools import mask as mask_utils  # For RLE encoding

# SAM3 imports - Using correct API from README
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# ============================================================================
# CONFIGURATION
# ============================================================================

SUPER_CATEGORIES = [
    # bird
    "bird",
    # clothing
    "belt", "gloves",
    # drinking vessel
    "barrel", "beer stein", "bottle", "carafe", "chalice", "cocoa pot",
    "coconut drink", "coffeepot", "cup", "drinking vessel", "ewer", "flacon",
    "glass with stem", "glass without stem", "jan steen jug", "jug",
    "milk can", "milk jug", "pot", "samovar", "teapot", "wine bottle",
    # fish
    "fish", "whale",
    # flower
    "agapanthus", "anemone", "bellflower", "calla lily", "carnation",
    "chess flower", "chrysanthemum", "columbine", "cornflower", "daffodil",
    "dahlia", "daisy", "dandelion", "delphinium", "epidendrum", "flower",
    "forget-me-not", "galanthus", "geranium", "gerbera", "heliotrope",
    "hibiscus", "hyacinth", "iris", "jasmine", "lavender", "lilac", "lily",
    "lily of the valley", "matthiola", "neroli", "peony", "petunia", "poppy",
    "ranunculus", "rose", "snowflake", "sunflower", "tulip", "violet",
    # food
    "bread", "cheese", "chestnut", "cocoa", "cookie", "herbs", "meat",
    # fruit
    "apple", "apricot", "banana", "blackberry", "cherry", "currant", "fig",
    "fruit", "gooseberry", "grapes", "lemon", "melon", "orange", "peach",
    "pear", "physalis", "pineapple", "plum", "pomegranate", "quince",
    "raspberry", "rosehip", "strawberry", "tangerine",
    # insect
    "ant", "bee", "bug", "butterfly", "caterpillar", "cocoon", "dragonfly",
    "fly", "grasshopper", "insect", "maggot", "moth", "spider",
    # invertebrate
    "snail", "worm",
    # jewellery
    "amulet", "bracelet", "cone", "crown", "earring", "hair jewelry",
    "jewellery", "necklace", "pomander", "ring",
    # lamp
    "lamp",
    # lighting
    "candle", "gas lamp", "oil lamp", "torch",
    # mammal
    "antilopinae", "armadillo", "bat", "bear", "big cat", "boar", "camel",
    "cat", "cow", "deer", "dog", "donkey", "elephant", "ferret", "fox",
    "goat", "guinea pig", "hedgehog", "horse", "mammal", "monkey", "mouse",
    "pig", "rabbit", "rat", "sheep", "squirrel", "wolf",
    # misc
    "animal corpse", "faeces", "hand fan", "handkerchief", "watch", "wig",
    # nut
    "hazelnut", "nut", "walnut",
    # reptile/amphibia
    "frog", "lizard", "reptile", "snake",
    # seafood
    "bivalve", "crab", "lobster", "prawn", "seafood", "squid", "starfish",
    # smoke-related
    "censer", "chimney", "fire", "smoke", "waterpipe",
    # smoking equipment
    "ashtray", "cigar", "cigar-box", "cigar-holder", "cigarette", "match",
    "matchbox", "pipe", "pipe tamper", "rope tobacco", "smoking equipment",
    "tobacco", "tobacco-box", "tobacco-packaging",
    # vegetable
    "artichoke", "asparagus", "avocado", "cabbage", "carrot", "cauliflower",
    "celery", "corn", "cucumber", "eggplant", "fennel", "garlic", "mushroom",
    "olive", "onion", "parsley", "peas", "pepper", "pumpkin", "radish",
    "runner bean", "salad", "spring onion", "tomato", "vegetable",
]



# Paths - UPDATE THESE
IMAGE_DIR = "/home/woody/iwi5/iwi5380h/ODOR/images-2"
OUTPUT_DIR = "/home/woody/iwi5/iwi5380h/thesis/only_leaf_threshold_0.3"

# Settings
CONFIDENCE_THRESHOLD = 0.3  # save all detections >= 0.3 for threshold sweep
BATCH_SIZE = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEST_JSON = "/home/woody/iwi5/iwi5380h/instances_test.json"

with open(TEST_JSON) as f:
    _test = json.load(f)
TEST_IMAGES = {img["file_name"] for img in _test["images"]}
# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def mask_to_rle(binary_mask):
    """Convert binary mask to COCO RLE format."""
    mask_fortran = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = mask_utils.encode(mask_fortran)
    rle['counts'] = rle['counts'].decode('utf-8')
    return rle


def get_bbox_from_mask(mask):
    """Extract bounding box [x_min, y_min, x_max, y_max] from binary mask."""
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()

    if mask.ndim > 2:
        mask = mask[0]

    binary_mask = (mask > 0.5).astype(np.uint8)
    coords = np.argwhere(binary_mask > 0)

    if len(coords) == 0:
        return None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    return [float(x_min), float(y_min), float(x_max), float(y_max)]


def get_random_color(idx, total):
    """Generate a distinct color based on index."""
    h = (idx / max(total, 1)) % 1.0
    s = 0.7 + np.random.rand() * 0.3
    v = 0.8 + np.random.rand() * 0.2
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


# ============================================================================
# SEGMENTATION FUNCTIONS
# ============================================================================

def segment_with_text_prompt(processor, image, text_prompt):
    """
    Segment image using text prompt with SAM3.

    Returns:
        List of detections with mask, bbox, and confidence
    """
    detections = []

    try:
        # Set image in processor
        inference_state = processor.set_image(image)

        # Set text prompt
        output = processor.set_text_prompt(state=inference_state, prompt=text_prompt)

        if output is None or "masks" not in output:
            return detections

        masks = output.get("masks", [])
        scores = output.get("scores", [])

        for i, (mask, score) in enumerate(zip(masks, scores)):
            bbox = get_bbox_from_mask(mask)
            if bbox is not None and float(score) > CONFIDENCE_THRESHOLD:
                detections.append({
                    'mask': mask,
                    'bbox': bbox,
                    'confidence': float(score) if torch.is_tensor(score) else float(score),
                    'mask_score': float(score) if torch.is_tensor(score) else float(score)
                })
    except Exception as e:
        print(f"        Segmentation error: {e}")

    return detections


def multi_pass_detection(processor, image, categories, batch_size=5):
    """
    Process super-categories in multiple passes (batches of 5).
    Each category is processed individually within each batch.

    Args:
        processor: SAM3 processor
        image: PIL Image
        categories: List of super-category names
        batch_size: Number of categories per batch (for logging/organization)

    Returns:
        List of detection dictionaries with class_name, bbox, mask, etc.
    """
    all_detections = []
    num_batches = (len(categories) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(categories))
        batch = categories[start:end]

        for prompt in batch:
            try:
                detections = segment_with_text_prompt(processor, image, prompt)
                if detections:
                    for det in detections:
                        det['class_name'] = prompt
                        all_detections.append(det)
            except Exception as e:
                print(f"      ✗ '{prompt}': Error - {e}")

    return all_detections


# ============================================================================
# FORMAT DETECTION FOR JSON OUTPUT
# ============================================================================

def format_detection_for_json(detection, image_size):
    """
    Format a single detection for JSON output.
    """
    mask = detection['mask']

    # Ensure mask is 2D numpy array
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    if mask.ndim > 2:
        mask = mask[0]

    # Convert to binary
    binary_mask = (mask > 0.5).astype(np.uint8)

    # Get RLE encoding
    rle = mask_to_rle(binary_mask)

    return {
        "class_name": detection['class_name'],
        "bbox": detection['bbox'],
        "segmentation": {
            "size": [int(image_size[0]), int(image_size[1])],  # [height, width]
            "counts": rle['counts']
        },
        "confidence": detection['confidence'],
        "mask_score": detection['mask_score']
    }


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_annotated_image_with_overlay(image_np, detections, alpha=0.4):
    """
    Create a single image with both bounding boxes/labels AND segmentation overlay.
    """
    # Start with the original image as float for blending
    overlay = image_np.copy().astype(float)
    
    # First, apply segmentation masks
    for idx, det in enumerate(detections):
        mask = det['mask']
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        if mask.ndim > 2:
            mask = mask[0]

        binary_mask = (mask > 0.5).astype(float)
        color = get_random_color(idx, len(detections))

        for c in range(3):
            overlay[:, :, c] = np.where(
                binary_mask > 0,
                overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                overlay[:, :, c]
            )
    
    # Convert to uint8 for OpenCV operations
    vis_image = overlay.astype(np.uint8)
    vis_image = cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR)

    # Draw bounding boxes and labels
    for idx, det in enumerate(detections):
        bbox = det['bbox']
        label = det['class_name']
        conf = det['confidence']

        color = get_random_color(idx, len(detections))

        # Draw bounding box
        x1, y1, x2, y2 = [int(x) for x in bbox]
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

        # Draw label with confidence
        label_text = f"{label}: {conf:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis_image, (x1, y1 - text_h - 8), (x1 + text_w, y1), color, -1)
        cv2.putText(vis_image, label_text, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return vis_image


# ============================================================================
# SAVE RESULTS
# ============================================================================

def save_image_results(image, all_detections, image_name, output_dir):
    """
    Save results for a single image:
    - {image_base_name}.jpg  (annotated image with segmentation)
    - {image_base_name}.json (all detections)
    """
    image_base_name = os.path.splitext(image_name)[0]
    image_np = np.array(image)
    h, w = image_np.shape[:2]

    # Format all detections for JSON
    annotations = []
    for det in all_detections:
        ann = format_detection_for_json(det, (h, w))
        annotations.append(ann)

    # Save individual JSON file for this image
    json_data = {
        "image": image_name,
        "image_size": {"height": h, "width": w},
        "annotations": annotations
    }
    
    json_path = os.path.join(output_dir, f"{image_base_name}.json")
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"  → JSON saved: {json_path}")

    # Create and save annotated image with segmentation overlay
    if all_detections:
        annotated_image = create_annotated_image_with_overlay(image_np, all_detections)
        image_path = os.path.join(output_dir, f"{image_base_name}.jpg")
        cv2.imwrite(image_path, annotated_image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  → Image saved: {image_path}")
    else:
        # Save original image if no detections
        image_path = os.path.join(output_dir, f"{image_base_name}.jpg")
        cv2.imwrite(image_path, cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  → Image saved (no detections): {image_path}")

    return json_data


def get_image_list(image_dir):
    """Get list of all images in directory."""
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    images = []
    
    for filename in os.listdir(image_dir):
        ext = os.path.splitext(filename)[1].lower()
        if ext in valid_extensions:
            images.append(filename)
    
    return sorted(images)

def deduplicate_detections_by_bbox(detections, iou_threshold=0.9):
    """
    Remove duplicate detections by keeping only the highest confidence 
    detection for each unique bounding box region.
    
    Detections with overlapping bboxes (IoU >= threshold) are considered
    duplicates. For each group, only the one with highest confidence is kept.
    
    Args:
        detections: List of detection dicts with 'bbox', 'confidence', etc.
        iou_threshold: IoU threshold to consider bboxes as the same (default 0.9)
                      0.9 = very similar, 0.5 = moderately overlapping
    
    Returns:
        List of deduplicated detections, keeping highest confidence for each region
    """
    if not detections:
        return detections
    
    # Helper function: Calculate IoU between two bounding boxes
    def calculate_iou(box1, box2):
        """box format: [x_min, y_min, x_max, y_max]"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection area
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        
        if inter_xmax < inter_xmin or inter_ymax < inter_ymin:
            return 0.0  # No overlap
        
        inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
        
        # Calculate union area
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    # Track which detections to keep
    kept_indices = set(range(len(detections)))
    
    # Compare all pairs
    for i in range(len(detections)):
        if i not in kept_indices:
            continue
        
        for j in range(i + 1, len(detections)):
            if j not in kept_indices:
                continue
            
            # Check if bboxes overlap significantly
            iou = calculate_iou(detections[i]['bbox'], detections[j]['bbox'])
            
            if iou >= iou_threshold:
                # They're duplicates - keep the higher confidence one
                if detections[i]['confidence'] >= detections[j]['confidence']:
                    kept_indices.discard(j)
                else:
                    kept_indices.discard(i)
    
    # Return only the kept detections
    return [detections[i] for i in sorted(kept_indices)]



# ============================================================================
# MAIN FUNCTION
# ============================================================================

def main():
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    #print(f"Output will be saved to: {OUTPUT_DIR}")
    #print(f"Device: {DEVICE}")
    #print(f"\n21 Super-categories to detect:")
    #for i, cat in enumerate(SUPER_CATEGORIES, 1):
        #print(f"  {i}. {cat}")
    #print(f"\nBatch size: {BATCH_SIZE} categories per pass")
    #print(f"Total passes per image: {(len(SUPER_CATEGORIES) + BATCH_SIZE - 1) // BATCH_SIZE}")

    # Load SAM3 model
    print("\nLoading SAM3 model...")
    model = build_sam3_image_model()
    model = model.to(DEVICE)
    processor = Sam3Processor(model, confidence_threshold=CONFIDENCE_THRESHOLD)
    print("✓ SAM3 model loaded")

    # Get list of images
    #print(f"\nScanning images from {IMAGE_DIR}...")
    image_list = [im for im in get_image_list(IMAGE_DIR) if im in TEST_IMAGES]
    #print(f"✓ Found {len(image_list)} images")

    # Collect all results for combined JSON
    all_results = []

    # Process images (set limit here for testing, remove [:5] for all images)
    num_images = len(image_list)
    for idx, image_name in enumerate(image_list):  # Remove [:5] to process all
        #print(f"\n{'='*60}")
        #print(f"[{idx + 1}/{min(5, num_images)}] Image: {image_name}")
        #print(f"{'='*60}")

        # skip already processed
        if os.path.exists(os.path.join(OUTPUT_DIR, os.path.splitext(image_name)[0] + '.json')):
            continue

        # Load image
        image_path = os.path.join(IMAGE_DIR, image_name)
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"  ✗ Error loading image: {e}")
            continue

        # Run multi-pass detection with all 21 super-categories
        all_detections = multi_pass_detection(
            processor, 
            image, 
            SUPER_CATEGORIES, 
            batch_size=BATCH_SIZE
        )
        # add this one for select one super category for each bbox and keep the highest confidence
        all_detections = deduplicate_detections_by_bbox(all_detections,iou_threshold=0.9)
        # Save results for this image
        image_result = save_image_results(image, all_detections, image_name, OUTPUT_DIR)
        all_results.append(image_result)

        # Print summary for this image
        #print(f"\n  Summary: {len(all_detections)} total detections")
        detected_classes = list(set(d['class_name'] for d in all_detections))
        #print(f"  Detected classes: {detected_classes}")

    # Save combined JSON with all results
    combined_json_path = os.path.join(OUTPUT_DIR, "all_detections.json")
    with open(combined_json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    #print(f"\n{'='*60}")
    #print(f"✓ All results saved to: {OUTPUT_DIR}")
    #print(f"✓ Combined JSON saved to: {combined_json_path}")
    #print(f"✓ Processed {len(all_results)} images")


if __name__ == "__main__":
    main()