"""
Candidate prompt space for the hybrid prompt-level selection.

Shared by sam3_union_selection.py (which runs the UNION of all candidates)
and select_hybrid_prompts.py (which picks one option per supercategory).

For every ODOR supercategory there are exactly two options:

  "super"    -> the supercategory word(s) taken from the annotation taxonomy
  "concrete" -> a set of concrete, plainly-worded object terms

The "concrete" set is the curated wording in CONCRETE_OVERRIDES where one is
defined; otherwise it falls back to the ODOR leaf category names of that
supercategory, read straight from the annotation file.

Defining the space up front is what makes the selection a stated procedure
rather than an ad-hoc search.
"""
import json

TRAIN_JSON = "/home/woody/iwi5/iwi5380h/instances_train.json"

# Supercategory word(s). Only reptile/amphibia is split, because a
# slash-joined pair is not a phrase SAM 3 can ground on.
SUPER_WORDS = {
    "bird":              ["bird"],
    "clothing":          ["clothing"],
    "drinking vessel":   ["drinking vessel"],
    "fish":              ["fish"],
    "flower":            ["flower"],
    "food":              ["food"],
    "fruit":             ["fruit"],
    "gesture":           ["gesture"],
    "insect":            ["insect"],
    "invertebrate":      ["invertebrate"],
    "jewellery":         ["jewellery"],
    "lamp":              ["lamp"],
    "lighting":          ["lighting"],
    "mammal":            ["mammal"],
    "misc":              ["misc"],
    "nut":               ["nut"],
    "reptile/amphibia":  ["reptile", "amphibian"],
    "seafood":           ["seafood"],
    "smoke-related":     ["smoke-related"],
    "smoking equipment": ["smoking equipment"],
    "vegetable":         ["vegetable"],
}

# Curated plain-English wording. Where the annotation vocabulary and ordinary
# English diverge, these use the latter (e.g. "incense burner" for *censer*).
CONCRETE_OVERRIDES = {
    "clothing":          ["belt", "gloves"],
    "drinking vessel":   ["jug", "bottle", "cup", "glass", "barrel", "pot"],
    "fish":              ["fish", "whale"],
    "gesture":           ["person"],
    "lighting":          ["candle", "oil lamp", "gas lamp", "torch"],
    "misc":              ["animal corpse", "dead animal", "hand fan",
                          "handkerchief", "watch", "wig"],
    "reptile/amphibia":  ["reptile", "amphibian", "snake", "lizard", "frog"],
    "smoke-related":     ["incense burner", "chimney", "fire"],
    "smoking equipment": ["clay pipe", "meerschaum pipe", "churchwarden pipe",
                          "tobacco pipe", "ashtray", "tobacco", "matchbox",
                          "cigar"],
}


def leaf_names_by_supercategory(train_json=TRAIN_JSON):
    """ODOR leaf category names grouped by their supercategory."""
    with open(train_json) as f:
        data = json.load(f)
    out = {}
    for c in data["categories"]:
        out.setdefault(c["supercategory"], []).append(c["name"])
    return {k: sorted(v) for k, v in out.items()}


def build_candidates(train_json=TRAIN_JSON):
    """
    -> {supercategory: {"super": [words], "concrete": [words]}}
    """
    leaves = leaf_names_by_supercategory(train_json)
    cands = {}
    for sc, super_words in SUPER_WORDS.items():
        concrete = CONCRETE_OVERRIDES.get(sc, leaves.get(sc, super_words))
        cands[sc] = {"super": list(super_words), "concrete": list(concrete)}
    return cands


def union_prompts(cands=None):
    """Every distinct prompt across all supercategories and both options."""
    cands = cands or build_candidates()
    words = set()
    for opts in cands.values():
        words.update(opts["super"])
        words.update(opts["concrete"])
    return sorted(words)


def prompt_to_supercat(cands=None):
    """
    -> {prompt: supercategory}

    A prompt claimed by two supercategories keeps the first assignment and is
    reported by validate(); the candidate table is designed to avoid this.
    """
    cands = cands or build_candidates()
    mapping, clashes = {}, []
    for sc, opts in cands.items():
        for w in opts["super"] + opts["concrete"]:
            if w in mapping and mapping[w] != sc:
                clashes.append((w, mapping[w], sc))
                continue
            mapping[w] = sc
    return mapping, clashes


if __name__ == "__main__":
    cands = build_candidates()
    union = union_prompts(cands)
    mapping, clashes = prompt_to_supercat(cands)

    print(f"supercategories : {len(cands)}")
    print(f"union prompts   : {len(union)}")
    print(f"mapped prompts  : {len(mapping)}")
    if clashes:
        print(f"\nAMBIGUOUS PROMPTS ({len(clashes)}) - resolve before running:")
        for w, a, b in clashes:
            print(f"  '{w}': {a} vs {b}")
    else:
        print("no ambiguous prompts")

    print("\nper supercategory (super | concrete):")
    for sc in sorted(cands):
        o = cands[sc]
        print(f"  {sc:20} {len(o['super']):>3} | {len(o['concrete']):>3}")
