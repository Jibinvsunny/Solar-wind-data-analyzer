"""README figure: the cleaning steps and how much plasma-speed data survives each year.

    python examples/plot_pipeline_overview.py data/processed/quality_summary.csv docs/figures/pipeline_overview.png
"""

import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

BLUE, LIGHT_BLUE, INK, MUTED = "#257de0", "#9dc8f7", "#191919", "#666666"
STEPS = ["Read\nOMNI 1-min", "Fill values\n→ NaN", "Flag limits\n& spikes",
         "Fill short\ngaps only", "Resample\n5 min, 1 h", "Derived\nparameters", "Clean file\n+ report"]


def main(summary_csv, out_png):
    q = pd.read_csv(summary_csv)
    fig = plt.figure(figsize=(10, 5.6), dpi=150)
    top = fig.add_axes([0.02, 0.70, 0.96, 0.26])
    top.set_axis_off()
    top.set_xlim(0, len(STEPS))
    top.set_ylim(0, 1)
    for i, s in enumerate(STEPS):
        top.add_patch(FancyBboxPatch((i + 0.08, 0.2), 0.84, 0.6, boxstyle="round,pad=0.02,rounding_size=0.08",
                                     fc="#f3f7fd", ec=BLUE, lw=1.2))
        top.text(i + 0.5, 0.5, s, ha="center", va="center", fontsize=9, color=INK)
        if i < len(STEPS) - 1:
            top.annotate("", xy=(i + 1.08, 0.5), xytext=(i + 0.92, 0.5),
                         arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    top.text(0, 0.98, "Every value keeps a flag: 0 measured · 1 filled · 2 missing · 3 unphysical · 4 spike",
             fontsize=9, color=MUTED, va="top")

    ax = fig.add_axes([0.07, 0.11, 0.90, 0.50])
    yrs = q["year"]
    ax.bar(yrs, q["V_kms_measured_pct"], width=0.8, color=BLUE, label="measured")
    ax.bar(yrs, q["V_kms_interp_pct"], width=0.8, bottom=q["V_kms_measured_pct"] + 0.4,
           color=LIGHT_BLUE, label="short gaps filled")
    ax.set_ylim(0, 100)
    ax.set_xlim(yrs.min() - 0.7, yrs.max() + 0.7)
    ax.set_ylabel("Minutes with plasma speed (%)", color=INK)
    ax.set_title("OMNI 1-min, 1995–2026: plasma-speed coverage after cleaning", loc="left",
                 fontsize=11, color=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, ncol=2, fontsize=9)
    fig.text(0.07, 0.015, "Hourly averages agree with NASA OMNI2 (2008–2019): r = 0.998 for V, 0.993 for |B|, "
             "0.980 for Np, 0.953 for Bz. 2026: data to NASA's latest update.", fontsize=8.5, color=MUTED)
    fig.savefig(out_png, facecolor="white")


if __name__ == "__main__":
    main(*sys.argv[1:3])
