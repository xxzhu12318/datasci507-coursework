"""One-column pipeline figure for the report (Results, Sec. III-A) -> figures/fig0_pipeline.png.

Usage: python src/make_pipeline.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FIG = Path(__file__).resolve().parents[1] / "figures"
STAGES = [
    ("Data", "BEANS Watkins\n1,695 clips, 31 spp."),
    ("Cleaning", "drop 25 conflicts,\n1-tape species\n1,579 clips, 29 spp."),
    ("Splits", "5 tape-grouped\nfolds + inner\nval. tapes"),
    ("Models", "MFCC, AST, CLAP\n+ SVM;  CNN;\nAST fine-tuned"),
    ("Evaluation", "acc., macro-F1,\npaired diff.,\nbootstrap CI"),
]
fig, ax = plt.subplots(figsize=(3.5, 0.95))
ax.set_xlim(0, len(STAGES)); ax.set_ylim(0, 1); ax.axis("off")
for i, (head, body) in enumerate(STAGES):
    ax.add_patch(FancyBboxPatch((i + .06, .05), .88, .9, boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc="#eef3f8", ec="#1d3f63", lw=.8))
    ax.text(i + .5, .8, head, ha="center", va="center", fontsize=5.6, weight="bold", color="#1d3f63")
    ax.text(i + .5, .4, body, ha="center", va="center", fontsize=4.4, linespacing=1.25)
    if i < len(STAGES) - 1:
        ax.annotate("", xy=(i + 1.07, .5), xytext=(i + .93, .5),
                    arrowprops=dict(arrowstyle="-|>", color="#1d3f63", lw=.8, mutation_scale=6))
fig.tight_layout(pad=0.1)
fig.savefig(FIG / "fig0_pipeline.png", dpi=300)
