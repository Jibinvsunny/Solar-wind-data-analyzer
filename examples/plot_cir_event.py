"""Plot one CIR found by swda.events.detect_cirs, with an optional hand-picked interval.

    python examples/plot_cir_event.py data/processed 2008-03-06 2008-03-12 out.png --hand "2008-03-08 07:12" "2008-03-09 19:12"
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from swda.events import detect_cirs, hourly
from swda.events.io import load_clean

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
PANELS = [("V_kms", "V (km/s)"), ("Np_cm3", "Np (cm$^{-3}$)"), ("T_K", "T (K)"),
          ("B_nT", "|B| (nT)"), ("Ptot_nPa", "P$_{tot}$ (nPa)")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("start"); ap.add_argument("end"); ap.add_argument("out")
    ap.add_argument("--hand", nargs=2, help="hand-picked start and end (UTC)")
    a = ap.parse_args(argv)
    t0 = (pd.Timestamp(a.start) - pd.Timedelta("7D")).strftime("%Y-%m-%d")
    t1 = (pd.Timestamp(a.end) + pd.Timedelta("7D")).strftime("%Y-%m-%d")
    df = load_clean(a.folder, t0, t1)                   # padded so the background is defined
    ev = detect_cirs(df)
    h = hourly(df).loc[a.start:a.end]
    ev = ev[(ev.end_utc > h.index[0]) & (ev.start_utc < h.index[-1]) & ev.accepted]
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(8, 8), dpi=150, sharex=True)
    for ax, (c, lab) in zip(axes, PANELS):
        ax.plot(h.index, h[c], color=INK, lw=1.2)
        ax.set_ylabel(lab, color=INK, fontsize=9)
        if c == "T_K":
            ax.set_yscale("log")
        for _, e in ev.iterrows():
            ax.axvspan(e.start_utc, e.end_utc, color=BLUE, alpha=0.18, lw=0)
            ax.axvline(e.si_utc, color=BLUE, lw=1.2, ls="--")
        if a.hand:
            ax.axvspan(pd.Timestamp(a.hand[0], tz="UTC"), pd.Timestamp(a.hand[1], tz="UTC"),
                       ymin=0.0, ymax=0.06, color=ORANGE, lw=0)
        ax.grid(color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0].set_title("Shaded: CIR found by detector v0 · dashed: stream interface"
                      + (" · orange bar: hand-picked (thesis)" if a.hand else ""), fontsize=9, color=INK, loc="left")
    axes[-1].set_xlabel("UTC", color=MUTED, fontsize=9)
    fig.align_ylabels(axes)
    fig.tight_layout()
    fig.savefig(a.out, facecolor="white")
    print(ev[["start_utc", "end_utc", "si_utc", "n_criteria"]].to_string(index=False))


if __name__ == "__main__":
    main()
