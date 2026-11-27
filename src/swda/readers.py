"""Readers for raw solar wind files.

read_omni_lst() reads the 24-column OMNI 1-minute .lst files written by
scripts/get_omni_1min.py (same layout as an OMNIWeb "Create file" request)
and returns a pandas DataFrame with:
  - a UTC DatetimeIndex built from year, day of year, hour and minute,
  - clear column names with units,
  - NASA fill values (9999.99, 99999.9, ...) replaced by NaN.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# (column name, fill value) in file order; time columns have no fill value.
OMNI_1MIN_COLUMNS = [
    ("year", None),
    ("doy", None),
    ("hour", None),
    ("minute", None),
    ("n_imf", 999),
    ("n_plasma", 999),
    ("pct_interp", 999),
    ("dt_obs_s", 999999),
    ("B_nT", 9999.99),
    ("Bx_nT", 9999.99),
    ("By_gsm_nT", 9999.99),
    ("Bz_gsm_nT", 9999.99),
    ("V_kms", 99999.9),
    ("Np_cm3", 999.99),
    ("T_K", 9999999.0),
    ("Pdyn_nPa", 99.99),
    ("Ey_mVm", 999.99),
    ("beta", 999.99),
    ("Ma", 999.9),
    ("Mms", 99.9),
    ("AE_nT", 99999),
    ("AL_nT", 99999),
    ("SYMH_nT", 99999),
    ("ASYH_nT", 99999),
]
COLUMN_NAMES = [name for name, _ in OMNI_1MIN_COLUMNS]
FILL_VALUES = {name: fill for name, fill in OMNI_1MIN_COLUMNS if fill is not None}


def replace_fill_values(df: pd.DataFrame, fills: dict | None = None) -> pd.DataFrame:
    """Return a copy with every fill value (and anything at or above it) set to NaN.

    OMNI fill values are always the largest number a field can hold, so
    values >= fill are treated as missing. This also catches rounding (e.g. 9999.990001).
    """
    fills = FILL_VALUES if fills is None else fills
    out = df.copy()
    for col, fill in fills.items():
        if col in out:
            out[col] = out[col].astype(float).where(out[col] < fill * 0.9999, np.nan)
    return out


def read_omni_lst(path: str | Path, keep_counts: bool = False) -> pd.DataFrame:
    """Read one OMNI 1-min .lst file into a time-indexed DataFrame.

    Parameters
    ----------
    path : the OMNI_YYYY_RAW.lst file
    keep_counts : keep the bookkeeping columns (n_imf, n_plasma, pct_interp, dt_obs_s)
    """
    raw = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMN_NAMES, engine="c")
    if raw.shape[1] != len(COLUMN_NAMES):
        raise ValueError(f"{path}: expected {len(COLUMN_NAMES)} columns, got {raw.shape[1]}")

    time = (
        pd.to_datetime(raw["year"].astype(str), format="%Y", utc=True)
        + pd.to_timedelta(raw["doy"] - 1, unit="D")
        + pd.to_timedelta(raw["hour"], unit="h")
        + pd.to_timedelta(raw["minute"], unit="min")
    )
    df = replace_fill_values(raw.drop(columns=["year", "doy", "hour", "minute"]))
    df.index = pd.DatetimeIndex(time, name="time_utc")
    if not keep_counts:
        df = df.drop(columns=["n_imf", "n_plasma", "pct_interp", "dt_obs_s"])
    return df


def read_omni_years(folder: str | Path, start: int, end: int, **kwargs) -> pd.DataFrame:
    """Read and join OMNI_YYYY_RAW.lst files for the years start..end (inclusive)."""
    folder = Path(folder)
    parts = []
    for year in range(start, end + 1):
        f = folder / f"OMNI_{year}_RAW.lst"
        if not f.exists():
            raise FileNotFoundError(f)
        parts.append(read_omni_lst(f, **kwargs))
    return pd.concat(parts).sort_index()
