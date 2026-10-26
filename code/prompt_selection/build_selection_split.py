"""
Step 1 - carve a prompt-selection split out of ODOR-train.

Writes:
  selection_images.json  list of image file names (the selection split)
  selection_gt.json      COCO GT restricted to those images

The split is drawn from instances_train.json, so it is disjoint from the test
split on which the final numbers are reported. SAM 3 is never trained on
anything, so using train images for prompt selection is clean; the only thing
that must not happen is selecting on test.

Run:
  python build_selection_split.py                # 450 images, seed 0
  python build_selection_split.py --n 600 --seed 1
"""
import argparse, json, os, random

TRAIN_JSON = "/home/woody/iwi5/iwi5380h/instances_train.json"
TEST_JSON  = "/home/woody/iwi5/iwi5380h/instances_test.json"
OUT_DIR    = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=450,
                    help="number of selection images (default 450, ~test size)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(TRAIN_JSON) as f:
        train = json.load(f)
    with open(TEST_JSON) as f:
        test = json.load(f)

    test_names = {im["file_name"] for im in test["images"]}

    pool = [im for im in train["images"] if im["file_name"] not in test_names]
    if len(pool) != len(train["images"]):
        print(f"  removed {len(train['images']) - len(pool)} train images also in test")

    n = min(args.n, len(pool))
    rng = random.Random(args.seed)
    chosen = rng.sample(pool, n)
    chosen_ids = {im["id"] for im in chosen}
    chosen_names = sorted(im["file_name"] for im in chosen)

    anns = [a for a in train["annotations"] if a["image_id"] in chosen_ids]

    gt = {
        "info": {"description": f"ODOR prompt-selection split "
                                f"(n={n}, seed={args.seed}, from train)"},
        "images": chosen,
        "annotations": anns,
        "categories": train["categories"],
    }

    names_path = os.path.join(OUT_DIR, "selection_images.json")
    gt_path    = os.path.join(OUT_DIR, "selection_gt.json")
    with open(names_path, "w") as f:
        json.dump({"n": n, "seed": args.seed, "images": chosen_names}, f, indent=2)
    with open(gt_path, "w") as f:
        json.dump(gt, f)

    # sanity checks
    overlap = set(chosen_names) & test_names
    supers = {c["supercategory"] for c in train["categories"]}
    covered = {c["supercategory"] for c in train["categories"]
               if c["id"] in {a["category_id"] for a in anns}}

    print(f"selection split : {n} images, {len(anns)} annotations")
    print(f"overlap w/ test : {len(overlap)}  (must be 0)")
    print(f"supercategories : {len(covered)} of {len(supers)} present")
    missing = sorted(supers - covered)
    if missing:
        print(f"  not represented: {missing}")
        print("  -> raise --n if a supercategory you care about is missing")
    print(f"\nwrote {names_path}")
    print(f"wrote {gt_path}")


if __name__ == "__main__":
    main()
