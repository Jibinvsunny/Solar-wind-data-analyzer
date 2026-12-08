"""Read cleaned 1-min OMNI tables (output of ``swda clean``) for a time range.

Two layouts are understood:

    <folder>/omni_1min_clean_YYYY.(parquet|csv.gz)                 one file per year
    <folder>/<YYYY>/omni_1min_clean_YYYY_MM.(parquet|csv.gz)       one file per month

How this file is organised
--------------------------
Section 1  Columns the event detectors need
Section 2  Read one cleaned file
Section 3  Find the files that cover a time range, and load them
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# ============================================================================
# SECTION 1: Columns the event detectors need
# ----------------------------------------------------------------------------
# What this section is for:
#   Reading all ~100 columns of many years would use a lot of memory, so
#   only these 12 columns are read by default (speed, density, temperature,
#   field, pressures, beta and SYM-H).
# ============================================================================

# Columns the event detectors use (others are skipped to save memory).
EVENT_COLUMNS = ["time_utc", "V_kms", "Np_cm3", "T_K", "B_nT", "Bx_nT", "By_gsm_nT",
                 "Bz_gsm_nT", "Pdyn_nPa", "Ptot_nPa", "beta_p", "SYMH_nT"]


# ============================================================================
# SECTION 2: Read one cleaned file
# ----------------------------------------------------------------------------
# What this section is for:
#   Reads one Parquet or csv.gz file written by `swda clean`.
#
# How it works:
#   For CSV it first reads only the header, then reads just the wanted
#   columns (usecols). The time column is converted to UTC datetimes and
#   becomes the index.
# ============================================================================

def _read(path: Path, columns: list[str] | None) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        df = df.reset_index() if "time_utc" not in df.columns else df
    else:
        head = pd.read_csv(path, nrows=0).columns
        use = [c for c in columns if c in head] if columns else None
        df = pd.read_csv(path, usecols=use)
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    keep = [c for c in (columns or df.columns) if c in df.columns]
    return df[keep].set_index("time_utc")


# ============================================================================
# SECTION 3: Find the files for a time range, and load them
# ----------------------------------------------------------------------------
# What this section is for:
#   find_files() lists the files that cover start..end; load_clean() reads
#   them and returns one continuous table.
#
# How it works:
#   For each year it first looks for a yearly file
#   (omni_1min_clean_YYYY.*); if there is none it looks for monthly files in
#   a YYYY sub-folder and keeps only the months that overlap the range.
#   load_clean() joins the files, sorts by time, drops duplicate minutes and
#   cuts the table to start 00:00 - end 23:59 UTC.
# ============================================================================

def find_files(folder: str | Path, start: str, end: str) -> list[Path]:
    folder = Path(folder)
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    files = []
    for year in range(t0.year, t1.year + 1):
        for ext in ("parquet", "csv.gz"):
            f = folder / f"omni_1min_clean_{year}.{ext}"
            if f.exists():
                files.append(f)
                break
        else:
            for month in range(1, 13):
                m0 = pd.Timestamp(year=year, month=month, day=1)
                if m0 > t1 or m0 + pd.offsets.MonthEnd(1) < t0.normalize():
                    continue
                for ext in ("parquet", "csv.gz"):
                    f = folder / f"{year}" / f"omni_1min_clean_{year}_{month:02d}.{ext}"
                    if f.exists():
                        files.append(f)
                        break
    return files


def load_clean(folder: str | Path, start: str, end: str,
               columns: list[str] | None = EVENT_COLUMNS) -> pd.DataFrame:
    """Cleaned 1-min data from ``start`` to ``end`` (inclusive), one table."""
    files = find_files(folder, start, end)
    if not files:
        raise FileNotFoundError(f"no omni_1min_clean files in {folder} for {start} to {end}")
    df = pd.concat([_read(f, columns) for f in files]).sort_index()
    df = df[~df.index.duplicated()]
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = pd.Timestamp(end, tz="UTC") + pd.Timedelta("1D") - pd.Timedelta("1min")
    return df.loc[t0:t1]
