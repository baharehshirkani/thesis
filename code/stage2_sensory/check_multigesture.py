import json
from collections import Counter

# original person annotations (before expansion)
person = json.load(open("/home/woody/iwi5/iwi5380h/data/annotations/test.json"))

def norm_gestures(a):
    # handle both 'gestures' list and possible 'gesture' string field
    g = a.get("gestures", None)
    if g is None:
        gs = a.get("gesture", "")
        g = [] if gs in (None, "", "none") else [x.strip() for x in gs.split(",")]
    return [x.strip().lower() for x in g if x and x.strip().lower() != "none"]

n_person = 0
counts = Counter()
multi = 0
multi_examples = []
for a in person["annotations"]:
    n_person += 1
    gs = norm_gestures(a)
    counts[len(gs)] += 1
    if len(gs) >= 2:
        multi += 1
        if len(multi_examples) < 10:
            multi_examples.append(gs)

print(f"total person annotations: {n_person}")
print(f"gestures-per-person distribution: {dict(sorted(counts.items()))}")
print(f"multi-gesture persons (>=2): {multi}  ({100*multi/n_person:.1f}%)")
print("examples of multi-gesture persons:")
for e in multi_examples:
    print("  ", e)

# how many total GT detection boxes result (this is what you must recall)
gt_det = json.load(open("/home/woody/iwi5/iwi5380h/data/annotations/gesture_detection/test.json"))
print(f"\nexpanded GT detection boxes: {len(gt_det['annotations'])}")
print(f"if single-label, max recoverable boxes = {n_person} (one per person)")
print(f"=> permanently unrecoverable boxes = {len(gt_det['annotations']) - n_person}")