"""
Fine-grained label diagnostic for the leaf-only SAM3 run.
For every detection that matches a GT box (IoU >= 0.5, location only),
check: is the predicted LEAF correct? is the SUPERCATEGORY correct?
The gap shows how unreliable SAM3's leaf labels are.
"""
import json, os
from collections import defaultdict

GT_JSON   = "/home/woody/iwi5/iwi5380h/instances_test.json"
SAM3_DIR  = "/home/woody/iwi5/iwi5380h/thesis/only_leaf_threshold_0.3"
IOU_MATCH = 0.5
EXCLUDE   = {"gesture"}

# pred-leaf string -> GT leaf string, where the prompt differs from the GT name
ALIAS = {
    "reptile": "reptile/amphibia",
    "chrysanthemum": "chrysanthenum",   # GT uses the misspelled form
}

# leaf -> supercategory (same groups as compute_map_leaf.py)
_LEAF_GROUPS = {
    "bird": ["bird"], "clothing": ["belt", "gloves"],
    "drinking vessel": ["barrel","beer stein","bottle","carafe","chalice","cocoa pot","coconut drink","coffeepot","cup","drinking vessel","ewer","flacon","glass with stem","glass without stem","jan steen jug","jug","milk can","milk jug","pot","samovar","teapot","wine bottle"],
    "fish": ["fish","whale"],
    "flower": ["agapanthus","anemone","bellflower","calla lily","carnation","chess flower","chrysanthemum","columbine","cornflower","daffodil","dahlia","daisy","dandelion","delphinium","epidendrum","flower","forget-me-not","galanthus","geranium","gerbera","heliotrope","hibiscus","hyacinth","iris","jasmine","lavender","lilac","lily","lily of the valley","matthiola","neroli","peony","petunia","poppy","ranunculus","rose","snowflake","sunflower","tulip","violet"],
    "food": ["bread","cheese","chestnut","cocoa","cookie","herbs","meat"],
    "fruit": ["apple","apricot","banana","blackberry","cherry","currant","fig","fruit","gooseberry","grapes","lemon","melon","orange","peach","pear","physalis","pineapple","plum","pomegranate","quince","raspberry","rosehip","strawberry","tangerine"],
    "insect": ["ant","bee","bug","butterfly","caterpillar","cocoon","dragonfly","fly","grasshopper","insect","maggot","moth","spider"],
    "invertebrate": ["snail","worm"],
    "jewellery": ["amulet","bracelet","cone","crown","earring","hair jewelry","jewellery","necklace","pomander","ring"],
    "lamp": ["lamp"], "lighting": ["candle","gas lamp","oil lamp","torch"],
    "mammal": ["antilopinae","armadillo","bat","bear","big cat","boar","camel","cat","cow","deer","dog","donkey","elephant","ferret","fox","goat","guinea pig","hedgehog","horse","mammal","monkey","mouse","pig","rabbit","rat","sheep","squirrel","wolf"],
    "misc": ["animal corpse","faeces","hand fan","handkerchief","watch","wig"],
    "nut": ["hazelnut","nut","walnut"],
    "reptile/amphibia": ["frog","lizard","reptile","snake"],
    "seafood": ["bivalve","crab","lobster","prawn","seafood","squid","starfish"],
    "smoke-related": ["censer","chimney","fire","smoke","waterpipe"],
    "smoking equipment": ["ashtray","cigar","cigar-box","cigar-holder","cigarette","match","matchbox","pipe","pipe tamper","rope tobacco","smoking equipment","tobacco","tobacco-box","tobacco-packaging"],
    "vegetable": ["artichoke","asparagus","avocado","cabbage","carrot","cauliflower","celery","corn","cucumber","eggplant","fennel","garlic","mushroom","olive","onion","parsley","peas","pepper","pumpkin","radish","runner bean","salad","spring onion","tomato","vegetable"],
}
LEAF_TO_SUPER = {leaf: sc for sc, leaves in _LEAF_GROUPS.items() for leaf in leaves}


def iou(a, b):  # both [x1,y1,x2,y2]
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter == 0: return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


with open(GT_JSON) as f:
    gt = json.load(f)
cat_leaf  = {c["id"]: c["name"] for c in gt["categories"]}
cat_super = {c["id"]: c["supercategory"] for c in gt["categories"]}
img_id    = {im["file_name"]: im["id"] for im in gt["images"]}
gt_by_img = defaultdict(list)
for a in gt["annotations"]:
    gt_by_img[a["image_id"]].append(a)

n_matched = n_leaf_ok = n_super_ok = 0
per_super = defaultdict(lambda: [0, 0])  # supercat -> [matched, leaf_correct]

for fname in os.listdir(SAM3_DIR):
    if not fname.endswith(".json") or fname == "all_detections.json":
        continue
    iid = img_id.get(fname.replace(".json", ".jpg"))
    if iid is None:
        continue
    with open(os.path.join(SAM3_DIR, fname)) as f:
        sam = json.load(f)

    # GT boxes (exclude gesture)
    gboxes, gleaf, gsuper = [], [], []
    for a in gt_by_img[iid]:
        if cat_super[a["id"] if False else a["category_id"]] in EXCLUDE:
            continue
        x, y, w, h = a["bbox"]
        gboxes.append([x, y, x+w, y+h])
        gleaf.append(cat_leaf[a["category_id"]])
        gsuper.append(cat_super[a["category_id"]])

    # predictions (exclude person->gesture; keep leaf label)
    preds = [(a["bbox"], a["class_name"], a.get("confidence", 1.0))
             for a in sam.get("annotations", [])
             if LEAF_TO_SUPER.get(a["class_name"]) not in EXCLUDE]

    # class-agnostic greedy match by IoU
    pairs = []
    for pi, (pb, _, _) in enumerate(preds):
        for gi, gb in enumerate(gboxes):
            v = iou(pb, gb)
            if v >= IOU_MATCH:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g = set(), set()
    for v, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi); used_g.add(gi)
        pred_leaf = preds[pi][1]
        pred_leaf_norm = ALIAS.get(pred_leaf, pred_leaf)
        pred_super = LEAF_TO_SUPER.get(pred_leaf, "")
        n_matched += 1
        leaf_ok = (pred_leaf_norm == gleaf[gi])
        if leaf_ok: n_leaf_ok += 1
        if pred_super == gsuper[gi]: n_super_ok += 1
        per_super[gsuper[gi]][0] += 1
        per_super[gsuper[gi]][1] += int(leaf_ok)

print(f"Matched detections (IoU>=0.5)      : {n_matched}")
print(f"Supercategory label correct        : {n_super_ok}  ({100*n_super_ok/n_matched:.1f}%)")
print(f"Fine-grained LEAF label correct    : {n_leaf_ok}  ({100*n_leaf_ok/n_matched:.1f}%)")
print()
print("Per-supercategory leaf accuracy (matched boxes):")
print(f"  {'supercategory':<20} {'leaf-acc':>8}  {'matched':>7}")
for sc in sorted(per_super):
    m, ok = per_super[sc]
    print(f"  {sc:<20} {100*ok/m:>7.1f}%  {m:>7}")