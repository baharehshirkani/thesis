"""Per-supercategory comparison: raw 227-category candidates vs official 139.
Used by the *_official.py zero-shot scripts. Can also be run standalone:
  python compare_official.py zeroshot_llava_croponly
"""
import json, os, sys
from collections import defaultdict

CROPS_ROOT = "/home/woody/iwi5/iwi5380h/thesis/stage2_crops"
OFF_TAX    = "/home/woody/iwi5/iwi5380h/instances_train.json"   # official 139
RAW_TAX    = "/home/woody/iwi5/iwi5380h/instances_all.json"     # raw 227
EXCLUDE    = {"gesture"}


def _leaves(path):
    out = defaultdict(list)
    for c in json.load(open(path))["categories"]:
        if c["supercategory"] not in EXCLUDE:
            out[c["supercategory"]].append(c["name"])
    return out


def _acc(path):
    per = defaultdict(lambda: [0, 0])
    for l in open(path):
        r = json.loads(l)
        per[r["supercategory"]][0] += 1
        per[r["supercategory"]][1] += int(r["correct"])
    return per


def compare(name):
    raw_p = os.path.join(CROPS_ROOT, f"{name}.jsonl")
    off_p = os.path.join(CROPS_ROOT, f"{name}_official.jsonl")
    if not (os.path.exists(raw_p) and os.path.exists(off_p)):
        print(f"(missing {raw_p} or {off_p} - no comparison)")
        return
    raw_l, off_l = _leaves(RAW_TAX), _leaves(OFF_TAX)
    orig, new = _acc(raw_p), _acc(off_p)

    print(f"\n=== {name}: raw candidates vs official candidates ===")
    print(f"{'supercategory':20} {'cands raw->off':>15} {'raw':>7} {'official':>9} {'diff':>7}")
    print("-" * 62)
    t = {"o": [0, 0], "n": [0, 0], "mo": [0, 0], "mn": [0, 0]}
    for sc in sorted(new):
        m, ok = new[sc]
        mo, oko = orig.get(sc, [0, 0])
        a_o = 100 * oko / mo if mo else float("nan")
        a_n = 100 * ok / m
        c_raw, c_off = len(raw_l.get(sc, [])), len(off_l.get(sc, []))
        flag = "  (1 cand: trivial)" if c_off == 1 else ""
        print(f"{sc:20} {c_raw:>6} -> {c_off:<5} {a_o:>6.1f}% {a_n:>8.1f}% "
              f"{a_n - a_o:>+6.1f}{flag}")
        for k, (a, b) in (("o", (mo, oko)), ("n", (m, ok))):
            t[k][0] += a; t[k][1] += b
        if c_off > 1:
            t["mo"][0] += mo; t["mo"][1] += oko
            t["mn"][0] += m;  t["mn"][1] += ok
    print("-" * 62)
    pct = lambda v: 100 * v[1] / v[0]
    print(f"{'OVERALL':20} {'':>15} {pct(t['o']):>6.1f}% {pct(t['n']):>8.1f}% "
          f"{pct(t['n']) - pct(t['o']):>+6.1f}")
    print(f"{'excl. 1-cand rows':20} {'':>15} {pct(t['mo']):>6.1f}% {pct(t['mn']):>8.1f}% "
          f"{pct(t['mn']) - pct(t['mo']):>+6.1f}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        compare(n)
