"""
Build the prompt -> ODOR supercategory mapping table.
Reads SAM3 outputs from hybrid_threshold_0.3_correction, validates the mapping,
and writes prompt_to_supercat.json + mapping_report.txt.
"""

import json
import os

GT_JSON    = '/home/woody/iwi5/iwi5380h/instances_all.json'   # full taxonomy (21 supercats)
SAM3_DIR   = '/home/woody/iwi5/iwi5380h/thesis/hybrid_threshold_0.3_correction'
OUT_JSON   = '/home/woody/iwi5/iwi5380h/thesis/code/prompt_to_supercat.json'
OUT_REPORT = '/home/woody/iwi5/iwi5380h/thesis/code/mapping_report.txt'

# SAM3 prompt -> ODOR supercategory  (final 49 prompts)
MAPPING = {
    "bird":              "bird",
    "belt":              "clothing",
    "gloves":            "clothing",
    "jug":               "drinking vessel",
    "bottle":            "drinking vessel",
    "cup":               "drinking vessel",
    "glass":             "drinking vessel",
    "barrel":            "drinking vessel",
    "pot":               "drinking vessel",
    "fish":              "fish",
    "whale":             "fish",
    "flower":            "flower",
    "food":              "food",
    "fruit":             "fruit",
    "insect":            "insect",
    "invertebrate":      "invertebrate",
    "jewellery":         "jewellery",
    "lamp":              "lamp",
    "candle":            "lighting",
    "oil lamp":          "lighting",
    "gas lamp":          "lighting",
    "torch":             "lighting",
    "person":            "gesture",
    "mammal":            "mammal",
    "animal corpse":     "misc",
    "dead animal":       "misc",
    "hand fan":          "misc",
    "handkerchief":      "misc",
    "watch":             "misc",
    "wig":               "misc",
    "nut":               "nut",
    "reptile":           "reptile/amphibia",
    "amphibian":         "reptile/amphibia",
    "snake":             "reptile/amphibia",
    "lizard":            "reptile/amphibia",
    "frog":              "reptile/amphibia",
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


def load_odor_supercats(path):
    with open(path) as f:
        d = json.load(f)
    return sorted({c['supercategory'] for c in d['categories']})


def collect_sam3_classnames(sam3_dir):
    names = set()
    for fname in os.listdir(sam3_dir):
        if not fname.endswith('.json') or fname == 'all_detections.json':
            continue
        with open(os.path.join(sam3_dir, fname)) as f:
            d = json.load(f)
        if not isinstance(d, dict):
            continue
        for a in d.get('annotations', []):
            names.add(a['class_name'])
    return sorted(names)


def validate(mapping, odor_supercats, sam3_names):
    issues = []
    odor_set = set(odor_supercats)
    for name in sam3_names:
        if name not in mapping:
            issues.append(f"MISSING mapping for SAM3 class_name: '{name}'")
    for src, tgt in mapping.items():
        if tgt not in odor_set:
            issues.append(f"INVALID target for '{src}': '{tgt}' not in ODOR supercats")
    return issues


def build_report(mapping, odor_supercats, sam3_names, issues):
    L = []
    L.append("=" * 70)
    L.append("PROMPT -> ODOR SUPERCATEGORY MAPPING REPORT")
    L.append("=" * 70 + "\n")
    L.append(f"SAM3 unique prompts in data : {len(sam3_names)}")
    L.append(f"ODOR supercategories        : {len(odor_supercats)}")
    L.append(f"Mapped entries              : {len(mapping)}\n")

    L.append("-" * 70)
    L.append("FULL MAPPING (SAM3 prompt -> ODOR supercategory)")
    L.append("-" * 70)
    for src in sorted(mapping):
        L.append(f"  {src:<25s} -> {mapping[src]}")
    L.append("")

    if issues:
        L.append("-" * 70)
        L.append("VALIDATION ERRORS")
        L.append("-" * 70)
        for i in issues:
            L.append(f"  !! {i}")
        L.append("")
    else:
        L.append("Validation: OK - all SAM3 prompts mapped to valid ODOR supercategories.\n")

    L.append("-" * 70)
    L.append("ODOR supercategories covered by your prompts:")
    L.append("-" * 70)
    covered = set(mapping.values())
    for sc in odor_supercats:
        L.append(f"  [{'covered' if sc in covered else 'NOT COVERED'}]  {sc}")
    L.append("")
    return "\n".join(L)


def main():
    print("Loading ODOR supercategories...")
    odor_supercats = load_odor_supercats(GT_JSON)
    print(f"  {len(odor_supercats)}: {odor_supercats}")

    print("\nCollecting SAM3 class_names from the correction run...")
    sam3_names = collect_sam3_classnames(SAM3_DIR)
    print(f"  {len(sam3_names)} unique names: {sam3_names}")

    print("\nValidating mapping...")
    issues = validate(MAPPING, odor_supercats, sam3_names)
    for i in issues:
        print(f"    {i}")
    if not issues:
        print("    All OK.")

    report = build_report(MAPPING, odor_supercats, sam3_names, issues)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, 'w') as f:
        json.dump(MAPPING, f, indent=2, sort_keys=True)
    with open(OUT_REPORT, 'w') as f:
        f.write(report)
    print(f"\nMapping saved to : {OUT_JSON}")
    print(f"Report saved to  : {OUT_REPORT}")
    print("\n" + report)


if __name__ == '__main__':
    main()