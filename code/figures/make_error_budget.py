"""
Error-budget figure: where the pipeline stands against the supervised baseline,
and what each component contributes, on both datasets.

Left panel  (ODOR, leaf-level mAP): single-stage -> two-stage -> verification,
            against the supervised detector and against the oracle.
Right panel (SensoryArt, gesture mAP): the same ladder, where the pipeline
            already passes the supervised baseline.

The supervised baseline is drawn as a line across both panels, so the reader
sees at a glance that ODOR falls short of it while SensoryArt clears it, and
that both oracles stand well above it.

All numbers are those reported in the results chapter. No GPU; writes a PDF.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/woody/iwi5/iwi5380h/thesis/thesis-templates-master/figures/error_budget.pdf"

OURS   = "#3C6EC8"   # same blue as the prediction boxes in the qualitative figures
ORACLE = "#9BB4E4"
BASE   = "#E87722"

panels = [
    dict(title="ODOR, leaf level",
         bars=[("single-stage\n(no Stage 2)", 11.01, OURS),
               ("two-stage\n(hybrid)",        11.07, OURS),
               ("two-stage\n(leaf-only)",     13.40, OURS),
               ("+ verification",             14.32, OURS),
               ("oracle boxes\n+ routing",    39.56, ORACLE)],
         baseline=22.6, baseline_label="supervised DINO/FocalNet-L (22.6)"),
    dict(title="SensoryArt, gesture detection",
         bars=[("two-stage\nsingle-label", 21.92, OURS),
               ("two-stage\nmulti-label",  27.00, OURS),
               ("oracle persons\nsingle-label", 28.57, ORACLE),
               ("oracle persons\nmulti-label",  34.12, ORACLE)],
         baseline=20.52, baseline_label="supervised gesture detector (20.52)"),
]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2),
                         gridspec_kw=dict(width_ratios=[5, 4]))
for ax, p in zip(axes, panels):
    names = [b[0] for b in p["bars"]]
    vals  = [b[1] for b in p["bars"]]
    cols  = [b[2] for b in p["bars"]]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.68, zorder=3)
    for x, v in zip(range(len(vals)), vals):
        ax.text(x, v + 0.6, f"{v:.2f}", ha="center", va="bottom",
                fontsize=9, zorder=4)
    ax.axhline(p["baseline"], color=BASE, lw=1.8, ls="--", zorder=2)
    ax.text(len(vals) - 0.45, p["baseline"] + 0.6, p["baseline_label"],
            ha="right", va="bottom", fontsize=8.5, color=BASE)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 44)
    ax.set_title(p["title"], fontsize=11)
    ax.grid(axis="y", color="0.9", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("mAP (IoU 0.50:0.95)")
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
print("wrote", OUT)
