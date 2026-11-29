"""Compare the pipeline's hourly averages with NASA's independent OMNI2 hourly data.

OMNI2 hourly values are built by NASA from hourly spacecraft averages, not from
the 1-min OMNI product, so agreement is an independent check of the cleaning
and averaging.

Usage:
    python compare_with_omni2.py --omni2 <folder with omni2_YYYY.dat[.txt]>
                                 --clean <folder with omni_1h_YYYY.csv>
                                 --start 2008 --end 2019 [--out comparison.csv]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# 0-based word positions and fill values in omni2_YYYY.dat (see omni2.text)
OMNI2 = {
    "B_nT": (8, 999.9),
    "Bz_gsm_nT": (16, 999.9),
    "T_K": (22, 9999999.0),
    "Np_cm3": (23, 999.9),
    "V_kms": (24, 9999.0),
    "Pdyn_nPa": (28, 99.99),
    "AE_nT": (41, 9999),
}
DST = (40, 99999)


def read_omni2(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, sep=r"\s+", header=None)
    t = (pd.to_datetime(raw[0].astype(str), format="%Y")
         + pd.to_timedelta(raw[1] - 1, unit="D") + pd.to_timedelta(raw[2], unit="h"))
    out = pd.DataFrame(index=pd.DatetimeIndex(t, name="time_utc"))
    for name, (col, fill) in {**OMNI2, "Dst_nT": DST}.items():
        x = raw[col].astype(float).to_numpy()
        out[name] = np.where(x >= fill * 0.9999, np.nan, x)
    return out


def find(folder: Path, year: int, patterns) -> Path | None:
    for p in patterns:
        f = folder / p.format(year=year)
        if f.exists():
            return f
    return None


def compare(omni2_dir: Path, clean_dir: Path, start: int, end: int) -> pd.DataFrame:
    ours, ref = [], []
    for y in range(start, end + 1):
        f2 = find(omni2_dir, y, ["omni2_{year}.dat", "omni2_{year}.dat.txt"])
        f1 = find(clean_dir, y, ["omni_1h_{year}.csv"])
        if f2 is None or f1 is None:
            continue
        ref.append(read_omni2(f2))
        h = pd.read_csv(f1, index_col=0, parse_dates=True)
        h.index = h.index.tz_localize(None) if h.index.tz is not None else h.index
        ours.append(h)
    ref, ours = pd.concat(ref), pd.concat(ours)
    rows = []
    for name in list(OMNI2) + ["SYMH_nT"]:
        other = "Dst_nT" if name == "SYMH_nT" else name
        a, b = ours[name], ref[other].reindex(ours.index)
        m = a.notna() & b.notna()
        if m.sum() < 10:
            continue
        rows.append({
            "variable": name if name != "SYMH_nT" else "SYM-H vs Dst",
            "hours_compared": int(m.sum()),
            "correlation": round(float(np.corrcoef(a[m], b[m])[0, 1]), 4),
            "median_difference": round(float((a[m] - b[m]).median()), 3),
            "median_abs_difference": round(float((a[m] - b[m]).abs().median()), 3),
        })
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--omni2", required=True)
    p.add_argument("--clean", required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    table = compare(Path(a.omni2), Path(a.clean), a.start, a.end)
    print(table.to_string(index=False))
    if a.out:
        table.to_csv(a.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
