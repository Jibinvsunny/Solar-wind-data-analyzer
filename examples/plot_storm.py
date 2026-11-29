"""Plot cleaned OMNI 1-min data around a storm, marking interpolated minutes.

Usage:
    python plot_storm.py <folder with omni_1min_clean_YYYY.csv.gz> 2015-03-16T12:00 2015-03-19T00:00 out.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, QUIET, DATA, ACCENT, GRID = "#1f1f1f", "#6b6b6b", "#4a4a4a", "#2563eb", "#e5e5e5"

PANELS = [
    ("B_nT", "|B| (nT)"),
    ("Bz_gsm_nT", "Bz GSM (nT)"),
    ("V_kms", "V (km/s)"),
    ("Np_cm3", "Np (cm⁻³)"),
    ("T_ratio", "T / Texp"),
    ("SYMH_nT", "SYM-H (nT)"),
]


def load(folder: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    parts = []
    for year in range(start.year, end.year + 1):
        for ext in ("parquet", "csv.gz"):
            f = folder / f"omni_1min_clean_{year}.{ext}"
            if f.exists():
                df = pd.read_parquet(f) if ext == "parquet" else pd.read_csv(f, index_col=0, parse_dates=True)
                parts.append(df)
                break
    df = pd.concat(parts)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df.loc[start:end]


def plot(df: pd.DataFrame, title: str, out: Path) -> None:
    fig, axes = plt.subplots(len(PANELS), 1, figsize=(10, 11), sharex=True)
    for ax, (col, label) in zip(axes, PANELS):
        ax.plot(df.index, df[col], color=DATA, lw=0.8)
        flag = f"{col}_flag" if f"{col}_flag" in df else ("V_kms_flag" if col == "T_ratio" else None)
        if flag:
            interp = df[flag] == 1
            ax.plot(df.index[interp], df.loc[interp, col], "o", ms=2.2, color=ACCENT, lw=0)
        if col in ("Bz_gsm_nT", "SYMH_nT"):
            ax.axhline(0, color=QUIET, lw=0.6)
        if col == "T_ratio":
            ax.axhline(0.5, color=QUIET, lw=0.6, ls="--")
            ax.set_yscale("log")
        ax.set_ylabel(label, color=INK, fontsize=9)
        ax.grid(color=GRID, lw=0.5)
        ax.tick_params(colors=QUIET, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_title(title, loc="left", color=INK, fontsize=11)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    fig.text(0.01, 0.005, "Grey: cleaned 1-min OMNI data. Blue dots: minutes filled by interpolation "
             "(gaps ≤ 5 min with no jump). Empty stretches: gaps left unfilled. Dashed: T/Texp = 0.5.",
             fontsize=7.5, color=QUIET)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    folder, start, end, out = Path(argv[0]), pd.Timestamp(argv[1]), pd.Timestamp(argv[2]), Path(argv[3])
    title = argv[4] if len(argv) > 4 else f"OMNI 1-min, {start:%d %b %Y} to {end:%d %b %Y}"
    plot(load(folder, start, end), title, out)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
