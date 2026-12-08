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

How this file is organised
--------------------------
Section 1  Settings: key variables and the one-day padding
Section 2  Find and read the input file of a year (with padding)
Section 3  Gap catalogue
Section 4  Quality report (JSON dictionary and Markdown table)
Section 5  Writing tables (Parquet or csv.gz)
Section 6  process_year(): everything for one year
Section 7  run(): many years, plus quality_summary.csv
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

# ============================================================================
# SECTION 1: Key variables and padding
# ----------------------------------------------------------------------------
# What this section is for:
#   KEY_VARS are the variables used in the gap catalogue and the summary
#   table (B, Bz, V, Np, T, SYM-H, AE). PAD is one day.
#
# How it works:
#   Why padding: the spike filter and the 60-min statistics look at
#   neighbouring minutes. On 1 January 00:00 there are no earlier minutes in
#   the same file, so the result at the edge would differ from the middle of
#   the year. Reading one extra day from the previous and next year removes
#   this edge effect. The extra days are cut off again before saving.
# ============================================================================

KEY_VARS = ["B_nT", "Bz_gsm_nT", "V_kms", "Np_cm3", "T_K", "SYMH_nT", "AE_nT"]
PAD = pd.Timedelta("1D")


# ============================================================================
# SECTION 2: Find and read the input file of a year
# ----------------------------------------------------------------------------
# What this section is for:
#   Finds the raw file for a year and reads it with the right reader, with
#   one day of padding from the neighbouring years.
#
# How it works:
#   find_input() tries, in order: full/omni_minYYYY.asc, omni_minYYYY.asc,
#   OMNI_YYYY_RAW.lst, and returns the first that exists.
#   read_any() picks read_omni_asc() for .asc and read_omni_lst() for .lst.
#   load_padded() reads the year and adds the last day of the previous year
#   and the first day of the next year when those files exist.
# ============================================================================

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


# ============================================================================
# SECTION 3: Gap catalogue
# ----------------------------------------------------------------------------
# What this section is for:
#   Lists every gap of 6 minutes or longer in the key variables, so a user
#   can check whether an event of interest falls in a data gap.
#
# How it works:
#   Uses measured-only data (to_level1), finds runs of NaN with _nan_runs()
#   and keeps runs of at least min_len minutes. Each row: variable, start,
#   end, length in minutes, and category ("medium" up to 60 min, "long"
#   above). Written to gaps_YYYY.csv.
# ============================================================================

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


# ============================================================================
# SECTION 4: Quality report
# ----------------------------------------------------------------------------
# What this section is for:
#   Records what happened to every variable during cleaning, so the cleaning
#   can be checked and reported in a paper.
#
# How it works:
#   quality() counts the flags 0-4 for every variable and turns them into
#   percentages: measured, interpolated, missing in the source, and available
#   after cleaning. Removals (unphysical, spikes) are counted from the
#   <name>_removed column, so a removed value whose hole was filled later
#   still counts as removed; "removed, then gap-filled" counts those. It also
#   counts gaps by length (<=5, 6-60, >60 min), the longest gap, how often
#   NASA's flow pressure differs by more than 5 % from 2e-6 Np V^2, and how
#   many minutes came from each spacecraft. quality_markdown() writes the
#   same numbers as a readable Markdown table (quality_YYYY.md).
# ============================================================================

def quality(raw_year: pd.DataFrame, clean_df: pd.DataFrame, year: int, source: str) -> dict:
    n = len(clean_df)
    l1 = C.to_level1(clean_df)
    q = {"year": year, "source_file": source, "minutes": n,
         "rows_in_source": int(len(raw_year)), "variables": {}}
    for var in C.FLAGGED:
        if f"{var}_flag" not in clean_df:
            continue
        counts = clean_df[f"{var}_flag"].value_counts().reindex(range(5), fill_value=0)
        # Removals are counted from the <var>_removed column, which keeps the
        # reason even when the hole was filled later (final flag 1).
        if f"{var}_removed" in clean_df:
            removed = clean_df[f"{var}_removed"].to_numpy()
            n_unphys, n_spike = int((removed == C.UNPHYSICAL).sum()), int((removed == C.SPIKE).sum())
            n_refilled = int(((removed > 0) & (clean_df[f"{var}_flag"].to_numpy() == C.INTERPOLATED)).sum())
        else:
            n_unphys, n_spike, n_refilled = int(counts[3]), int(counts[4]), 0
        starts, ends = C._nan_runs(l1[var].isna().to_numpy())
        lens = ends - starts
        q["variables"][var] = {
            "measured_pct": round(100 * counts[0] / n, 3),
            "interpolated_pct": round(100 * counts[1] / n, 3),
            "missing_in_source_pct": round(100 * counts[2] / n, 3),
            "removed_unphysical_pct": round(100 * n_unphys / n, 4),
            "removed_spike_pct": round(100 * n_spike / n, 4),
            "final_available_pct": round(100 * (counts[0] + counts[1]) / n, 3),
            "removed_unphysical_n": n_unphys,
            "removed_spike_n": n_spike,
            "removed_then_filled_n": n_refilled,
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
             "Removed spikes | Removed, then gap-filled | Available after cleaning % | Gaps ≤5 / 6–60 / >60 min | "
             "Longest gap (min) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for var, v in q["variables"].items():
        lines.append(
            f"| {var} | {v['measured_pct']} | {v['interpolated_pct']} | {v['missing_in_source_pct']} | "
            f"{v['removed_unphysical_n']} | {v['removed_spike_n']} | {v.get('removed_then_filled_n', 0)} | "
            f"{v['final_available_pct']} | "
            f"{v['gaps_short_le5']} / {v['gaps_medium_6_60']} / {v['gaps_long_gt60']} | {v['longest_gap_min']} |")
    if "check_Pdyn_mismatch_gt5pct" in q:
        lines += ["", f"OMNI flow pressure differing >5 % from 2e-6·Np·V²: {q['check_Pdyn_mismatch_gt5pct']} minutes."]
    sc = {"71": "ACE", "51": "Wind", "52": "Wind", "50": "IMP 8", "60": "Geotail", "81": "DSCOVR"}
    for sc_col, label in (("sc_imf", "IMF"), ("sc_plasma", "plasma")):
        if f"{sc_col}_minutes" in q:
            parts = ", ".join(f"{sc.get(k, k)} ({k}): {v:,}" for k, v in q[f"{sc_col}_minutes"].items())
            lines += ["", f"Spacecraft for {label} (minutes): {parts}"]
    return "\n".join(lines) + "\n"


# ============================================================================
# SECTION 5: Writing tables
# ----------------------------------------------------------------------------
# What this section is for:
#   Saves a table as Parquet (small and fast; needs the pyarrow package) or
#   as compressed CSV.
#
# How it works:
#   _writer() returns "parquet" if pyarrow can be imported, else "csv.gz".
#   write_table() adds the right file ending and writes the file. CSV values
#   are written with 6 significant digits and times as YYYY-MM-DDTHH:MM.
# ============================================================================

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


# ============================================================================
# SECTION 6: process_year() - everything for one year
# ----------------------------------------------------------------------------
# What this section is for:
#   The main worker: cleans one year and writes all its output files.
#
# How it works:
#   1. load_padded(): read the year plus one day on each side.
#   2. clean.clean(): Steps 1-5 (grid, flags, limits, spikes, short gaps).
#   3. derived.add_all(): add the derived columns (25 + 4 time labels).
#   4. Cut back to 1 Jan 00:00 - 31 Dec 23:59; flag columns stored as int8.
#   5. Write the 1-min table, 5-min and 1-hour averages (swda.resample),
#      the gap catalogue and the quality report (JSON + Markdown).
#   Returns the quality dictionary, including the run time in seconds.
# ============================================================================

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
        if c.endswith(("_flag", "_removed")):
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


# ============================================================================
# SECTION 7: run() - many years and the summary table
# ----------------------------------------------------------------------------
# What this section is for:
#   Runs process_year() for every year from start to end and writes
#   quality_summary.csv: one row per year with measured, interpolated and
#   available percentages and the number of removed values for each key
#   variable. This is what `swda clean` on the command line calls.
#
# How it works:
#   summary_table() picks those numbers out of each year's quality
#   dictionary. run() loops over the years, prints a one-line progress
#   message per year, and saves the summary.
# ============================================================================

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
