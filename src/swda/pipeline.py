"""Run the full cleaning pipeline on OMNI 1-minute files, one year at a time.

For each year it reads the full 46-column NASA file (or the 24-column .lst
file when the full one is absent), pads it with one day of the neighbouring
years so rolling windows have no edge effects, cleans it, adds derived
parameters, and writes:

    omni_1min_clean_YYYY.parquet  (or .csv.gz when pyarrow is not installed)
    omni_5min_YYYY.csv.gz
    omni_1h_YYYY.csv
    gaps_YYYY.csv                 every gap of 6 min or longer in key variables
    quality_YYYY.json / .md       what happened to each variable
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from swda import clean as C
from swda import derived, resample
from swda.readers import read_omni_asc, read_omni_lst

KEY_VARS = ["B_nT", "Bz_gsm_nT", "V_kms", "Np_cm3", "T_K", "SYMH_nT", "AE_nT"]
PAD = pd.Timedelta("1D")


def find_input(folder: Path, year: int) -> Path | None:
    for p in (folder / "full" / f"omni_min{year}.asc", folder / f"omni_min{year}.asc",
              folder / f"OMNI_{year}_RAW.lst"):
        if p.exists():
            return p
    return None


def read_any(path: Path) -> pd.DataFrame:
    return read_omni_asc(path) if path.suffix == ".asc" else read_omni_lst(path, keep_counts=True)


def load_padded(folder: Path, year: int) -> tuple[pd.DataFrame, Path]:
    path = find_input(folder, year)
    if path is None:
        raise FileNotFoundError(f"No OMNI 1-min file for {year} in {folder}")
    parts = [read_any(path)]
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    prev, nxt = find_input(folder, year - 1), find_input(folder, year + 1)
    if prev is not None:
        parts.insert(0, read_any(prev).loc[start - PAD:start - pd.Timedelta("1min")])
    if nxt is not None:
        parts.append(read_any(nxt).loc[end:end + PAD - pd.Timedelta("1min")])
    df = pd.concat(parts)
    return df, path


def gap_table(clean_df: pd.DataFrame, min_len: int = 6) -> pd.DataFrame:
    """Gaps of at least `min_len` minutes in level-1 (measured-only) key variables."""
    l1 = C.to_level1(clean_df)
    rows = []
    for var in KEY_VARS:
        if var not in l1:
            continue
        starts, ends = C._nan_runs(l1[var].isna().to_numpy())
        for s, e in zip(starts, ends):
            n = int(e - s)
            if n >= min_len:
                rows.append((var, l1.index[s], l1.index[e - 1], n, "medium" if n <= 60 else "long"))
    return pd.DataFrame(rows, columns=["variable", "start_utc", "end_utc", "minutes", "category"])


def quality(raw_year: pd.DataFrame, clean_df: pd.DataFrame, year: int, source: str) -> dict:
    n = len(clean_df)
    l1 = C.to_level1(clean_df)
    q = {"year": year, "source_file": source, "minutes": n,
         "rows_in_source": int(len(raw_year)), "variables": {}}
    for var in C.FLAGGED:
        if f"{var}_flag" not in clean_df:
            continue
        counts = clean_df[f"{var}_flag"].value_counts().reindex(range(5), fill_value=0)
        starts, ends = C._nan_runs(l1[var].isna().to_numpy())
        lens = ends - starts
        q["variables"][var] = {
            "measured_pct": round(100 * counts[0] / n, 3),
            "interpolated_pct": round(100 * counts[1] / n, 3),
            "missing_in_source_pct": round(100 * counts[2] / n, 3),
            "removed_unphysical_pct": round(100 * counts[3] / n, 4),
            "removed_spike_pct": round(100 * counts[4] / n, 4),
            "final_available_pct": round(100 * (counts[0] + counts[1]) / n, 3),
            "removed_unphysical_n": int(counts[3]),
            "removed_spike_n": int(counts[4]),
            "gaps_short_le5": int((lens <= 5).sum()),
            "gaps_medium_6_60": int(((lens > 5) & (lens <= 60)).sum()),
            "gaps_long_gt60": int((lens > 60).sum()),
            "longest_gap_min": int(lens.max()) if len(lens) else 0,
        }
    # consistency of OMNI's own columns with our recomputed ones (reported, not removed)
    if "Pdyn_nPa" in clean_df and "Pdyn_calc_nPa" in clean_df:
        m = clean_df["Pdyn_nPa"].notna() & clean_df["Pdyn_calc_nPa"].notna()
        r = (clean_df.loc[m, "Pdyn_calc_nPa"] / clean_df.loc[m, "Pdyn_nPa"] - 1).abs()
        q["check_Pdyn_mismatch_gt5pct"] = int((r > 0.05).sum())
    for sc_col in ("sc_imf", "sc_plasma"):
        if sc_col in clean_df:
            vc = clean_df[sc_col].dropna().astype(int).value_counts()
            q[f"{sc_col}_minutes"] = {str(k): int(v) for k, v in vc.items()}
    return q


def quality_markdown(q: dict) -> str:
    lines = [f"# Quality report {q['year']}", "",
             f"Source: `{q['source_file']}` — {q['minutes']:,} minutes", "",
             "| Variable | Measured % | Interpolated % | Missing in source % | Removed unphysical | "
             "Removed spikes | Available after cleaning % | Gaps ≤5 / 6–60 / >60 min | Longest gap (min) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for var, v in q["variables"].items():
        lines.append(
            f"| {var} | {v['measured_pct']} | {v['interpolated_pct']} | {v['missing_in_source_pct']} | "
            f"{v['removed_unphysical_n']} | {v['removed_spike_n']} | {v['final_available_pct']} | "
            f"{v['gaps_short_le5']} / {v['gaps_medium_6_60']} / {v['gaps_long_gt60']} | {v['longest_gap_min']} |")
    if "check_Pdyn_mismatch_gt5pct" in q:
        lines += ["", f"OMNI flow pressure differing >5 % from 2e-6·Np·V²: {q['check_Pdyn_mismatch_gt5pct']} minutes."]
    sc = {"71": "ACE", "51": "Wind", "52": "Wind", "50": "IMP 8", "60": "Geotail", "81": "DSCOVR"}
    for sc_col, label in (("sc_imf", "IMF"), ("sc_plasma", "plasma")):
        if f"{sc_col}_minutes" in q:
            parts = ", ".join(f"{sc.get(k, k)} ({k}): {v:,}" for k, v in q[f"{sc_col}_minutes"].items())
            lines += ["", f"Spacecraft for {label} (minutes): {parts}"]
    return "\n".join(lines) + "\n"


def _writer():
    try:
        import pyarrow  # noqa: F401
        return "parquet"
    except ImportError:
        return "csv.gz"


def write_table(df: pd.DataFrame, path_stem: Path, fmt: str) -> Path:
    if fmt == "parquet":
        p = path_stem.with_name(path_stem.name + ".parquet")
        df.to_parquet(p)
    else:
        p = path_stem.with_name(path_stem.name + "." + fmt)
        df.to_csv(p, float_format="%.6g", date_format="%Y-%m-%dT%H:%M")
    return p


def process_year(folder: str | Path, year: int, out: str | Path,
                 settings: C.Settings | None = None, fmt: str | None = None) -> dict:
    """Clean one year and write all outputs. Returns the quality dict."""
    folder, out = Path(folder), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fmt = fmt or _writer()
    t0 = time.time()

    padded, path = load_padded(folder, year)
    start = pd.Timestamp(f"{year}-01-01", tz="UTC")
    end = pd.Timestamp(f"{year}-12-31 23:59", tz="UTC")
    cleaned = C.clean(padded, settings,
                      start=min(padded.index[0], start), end=max(padded.index[-1], end))
    full = derived.add_all(cleaned)
    year_df = full.loc[start:end].copy()
    raw_year = padded.loc[start:end]

    # flag columns as small integers, the rest as float
    for c in year_df.columns:
        if c.endswith("_flag"):
            year_df[c] = year_df[c].astype("int8")

    write_table(year_df, out / f"omni_1min_clean_{year}", fmt)
    r5 = resample.resample(year_df, "5min")
    write_table(r5, out / f"omni_5min_{year}", "csv.gz")
    r60 = resample.resample(year_df, "1h")
    write_table(r60, out / f"omni_1h_{year}", "csv")
    gap_table(year_df).to_csv(out / f"gaps_{year}.csv", index=False, date_format="%Y-%m-%dT%H:%M")

    q = quality(raw_year, year_df, year, path.name)
    q["seconds"] = round(time.time() - t0, 1)
    (out / f"quality_{year}.json").write_text(json.dumps(q, indent=1))
    (out / f"quality_{year}.md").write_text(quality_markdown(q))
    return q


def summary_table(qs: list[dict]) -> pd.DataFrame:
    rows = []
    for q in qs:
        row = {"year": q["year"]}
        for var in KEY_VARS:
            v = q["variables"].get(var)
            if v:
                row[f"{var}_measured_pct"] = v["measured_pct"]
                row[f"{var}_interp_pct"] = v["interpolated_pct"]
                row[f"{var}_available_pct"] = v["final_available_pct"]
                row[f"{var}_removed_n"] = v["removed_unphysical_n"] + v["removed_spike_n"]
        rows.append(row)
    return pd.DataFrame(rows)


def run(folder: str | Path, start: int, end: int, out: str | Path, **kwargs) -> pd.DataFrame:
    qs = []
    for year in range(start, end + 1):
        print(f"{year}: cleaning ...", flush=True)
        q = process_year(folder, year, out, **kwargs)
        qs.append(q)
        v = q["variables"]
        print(f"  done in {q['seconds']} s | V available {v['V_kms']['final_available_pct']} % "
              f"(interp {v['V_kms']['interpolated_pct']} %) | B available {v['B_nT']['final_available_pct']} %",
              flush=True)
    table = summary_table(qs)
    table.to_csv(Path(out) / "quality_summary.csv", index=False)
    return table
