"""
Macro-F1 / balanced accuracy for the SensoryArt Stage-2 results.
Reads the saved per-crop .jsonl files (each row has 'leaf' = GT, 'pred_leaf' = prediction).
"""
import json, os
from collections import defaultdict

GCROPS = "/home/woody/iwi5/iwi5380h/thesis/sensory_gesture_crops"
CLASSES = ['cooking','dancing','drinking','eating','holding the nose','peeing',
           'playing music','praying','reading','sleeping','smoking','sniffing',
           'textile work','writing','painting','none']

RUNS = {
    "Qwen zero-shot":  "zeroshot_sensory_qwen_scene.jsonl",
    "LLaVA zero-shot": "zeroshot_sensory_llava_scene.jsonl",
    "LLaVA LoRA":      "lora_sensory_llava_scene.jsonl",
    "Qwen LoRA":       "lora_sensory_qwen_scene.jsonl",
}

def evaluate(path):
    rows = [json.loads(l) for l in open(path)]
    tp = defaultdict(int); fp = defaultdict(int); fn = defaultdict(int); support = defaultdict(int)
    correct = 0
    for r in rows:
        gt, pred = r["leaf"], r["pred_leaf"]
        support[gt] += 1
        if pred == gt:
            tp[gt] += 1; correct += 1
        else:
            fp[pred] += 1; fn[gt] += 1
    # per-class P/R/F1
    per = {}
    for c in CLASSES:
        p = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1 = 2*p*rec/(p+rec) if (p+rec) else 0.0
        per[c] = (p, rec, f1, support[c])
    present = [c for c in CLASSES if support[c] > 0]
    macro_f1 = sum(per[c][2] for c in present) / len(present)
    bal_acc  = sum(per[c][1] for c in present) / len(present)   # macro recall
    overall  = correct / len(rows)
    return per, macro_f1, bal_acc, overall, len(rows)

print(f"{'Run':<16} {'overall':>8} {'macroF1':>8} {'balAcc':>8}")
print("-"*44)
allper = {}
for name, fname in RUNS.items():
    path = os.path.join(GCROPS, fname)
    if not os.path.exists(path):
        print(f"{name:<16}   (file not found: {fname})"); continue
    per, mf1, ba, ov, n = evaluate(path)
    allper[name] = per
    print(f"{name:<16} {100*ov:>7.1f}% {100*mf1:>7.1f}% {100*ba:>7.1f}%")

# detailed per-class F1 for the best run (Qwen LoRA)
best = "Qwen LoRA"
if best in allper:
    print(f"\nPer-class F1 — {best}:")
    print(f"  {'class':<18} {'P':>6} {'R':>6} {'F1':>6} {'n':>5}")
    for c in CLASSES:
        p, r, f1, s = allper[best][c]
        if s > 0:
            print(f"  {c:<18} {100*p:>5.1f} {100*r:>5.1f} {100*f1:>5.1f} {s:>5}")