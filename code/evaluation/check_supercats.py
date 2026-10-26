import json, os
from collections import Counter

GT_JSON = "/home/woody/iwi5/iwi5380h/instances_test.json"
SAM_DIR = "/home/woody/iwi5/iwi5380h/thesis/hybrid_threshold_0.3"

PROMPT_TO_SUPERCAT = {
    "bird":              "bird",
    "belt":              "clothing",
    "gloves":            "clothing",
    "jug":               "drinking vessel",
    "bottle":            "drinking vessel",
    "glass":             "drinking vessel",
    "cup":               "drinking vessel",
    "barrel":            "drinking vessel",
    "pot":               "drinking vessel",
    "fish":              "fish",
    "whale":             "fish",
    "flower":            "flower",
    "food":              "food",
    "fruit":             "fruit",
    "insect":            "insect",
    "snail":             "invertebrate",
    "worm":              "invertebrate",
    "spider":            "invertebrate",
    "jewellery":         "jewellery",
    "lamp":              "lamp",
    "candle":            "lighting",
    "oil lamp":          "lighting",
    "gas lamp":          "lighting",
    "torch":             "lighting",
    "mammal":            "mammal",
    "animal corpse":     "misc",
    "hand fan":          "misc",
    "handkerchief":      "misc",
    "watch":             "misc",
    "wig":               "misc",
    "nut":               "nut",
    "reptile":           "reptile/amphibia",
    "amphibia":          "reptile/amphibia",
    "seafood":           "seafood",
    "incense burner":    "smoke-related",
    "chimney":           "smoke-related",
    "fire":              "smoke-related",
    "clay pipe":         "smoking equipment",
    "meerschaum pipe":   "smoking equipment",
    "churchwarden pipe": "smoking equipment",
    "tobacco pipe":      "smoking equipment",
    "ashtray":           "smoking equipment",
    "tobacco":           "smoking equipment",
    "matchbox":          "smoking equipment",
    "cigar":             "smoking equipment",
    "vegetable":         "vegetable",
}

gt = json.load(open(GT_JSON))
gt_sc = {c["supercategory"] for c in gt["categories"]}
my_sc = set(PROMPT_TO_SUPERCAT.values())

print("GT supercategories :", sorted(gt_sc))
print()
print("Mine NOT in GT :", sorted(my_sc - gt_sc))
print("GT NOT covered :", sorted(gt_sc - my_sc))
print()

seen = mapped = bad_class = bad_super = 0
dropped = Counter()
for f in os.listdir(SAM_DIR):
    if not f.endswith(".json"):
        continue
    d = json.load(open(os.path.join(SAM_DIR, f)))
    if not isinstance(d, dict):
        continue
    for a in d.get("annotations", []):
        seen += 1
        sc = PROMPT_TO_SUPERCAT.get(a["class_name"])
        if sc is None:
            bad_class += 1
            dropped[a["class_name"]] += 1
        elif sc not in gt_sc:
            bad_super += 1
            dropped[sc] += 1
        else:
            mapped += 1

print(f"seen={seen}  mapped={mapped}  "
      f"dropped_unknown_class={bad_class}  dropped_super_not_in_GT={bad_super}")
print("dropped:", dropped.most_common())