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


# NASA's full 46-column OMNI 1-min file (omni_minYYYY.asc), described in
# https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/hroformat.txt
OMNI_1MIN_FULL_COLUMNS = [
    ("year", None),
    ("doy", None),
    ("hour", None),
    ("minute", None),
    ("sc_imf", 99),            # spacecraft ID for IMF (e.g. 71 = ACE, 51/52 = Wind, 81 = DSCOVR)
    ("sc_plasma", 99),         # spacecraft ID for plasma
    ("n_imf", 999),
    ("n_plasma", 999),
    ("pct_interp", 999),
    ("timeshift_s", 999999),   # shift from spacecraft to bow-shock nose
    ("rms_timeshift_s", 999999),
    ("rms_pfn", 99.99),        # RMS of the phase-front normal
    ("dt_obs_s", 999999),
    ("B_nT", 9999.99),
    ("Bx_nT", 9999.99),
    ("By_gse_nT", 9999.99),
    ("Bz_gse_nT", 9999.99),
    ("By_gsm_nT", 9999.99),
    ("Bz_gsm_nT", 9999.99),
    ("rms_B_scalar_nT", 9999.99),
    ("rms_B_vector_nT", 9999.99),
    ("V_kms", 99999.9),
    ("Vx_gse_kms", 99999.9),
    ("Vy_gse_kms", 99999.9),
    ("Vz_gse_kms", 99999.9),
    ("Np_cm3", 999.99),
    ("T_K", 9999999.0),
    ("Pdyn_nPa", 99.99),
    ("Ey_mVm", 999.99),
    ("beta", 999.99),
    ("Ma", 999.9),
    ("sc_x_re", 9999.99),      # spacecraft position, GSE, Earth radii
    ("sc_y_re", 9999.99),
    ("sc_z_re", 9999.99),
    ("bsn_x_re", 9999.99),     # bow-shock nose position, GSE, Earth radii
    ("bsn_y_re", 9999.99),
    ("bsn_z_re", 9999.99),
    ("AE_nT", 99999),
    ("AL_nT", 99999),
    ("AU_nT", 99999),
    ("SYMD_nT", 99999),
    ("SYMH_nT", 99999),
    ("ASYD_nT", 99999),
    ("ASYH_nT", 99999),
    ("PCN", 999.99),
    ("Mms", 99.9),
]
FULL_COLUMN_NAMES = [name for name, _ in OMNI_1MIN_FULL_COLUMNS]
FULL_FILL_VALUES = {name: fill for name, fill in OMNI_1MIN_FULL_COLUMNS if fill is not None}


def _time_index(raw: pd.DataFrame) -> pd.DatetimeIndex:
    time = (
        pd.to_datetime(raw["year"].astype(str), format="%Y", utc=True)
        + pd.to_timedelta(raw["doy"] - 1, unit="D")
        + pd.to_timedelta(raw["hour"], unit="h")
        + pd.to_timedelta(raw["minute"], unit="min")
    )
    return pd.DatetimeIndex(time, name="time_utc")


def read_omni_asc(path: str | Path) -> pd.DataFrame:
    """Read one full 46-column NASA OMNI 1-min file (omni_minYYYY.asc).

    Same output style as read_omni_lst(): UTC index, named columns, fill
    values replaced by NaN. Keeps every column, including spacecraft IDs,
    the time shift to the bow-shock nose, velocity components and B RMS.
    """
    raw = pd.read_csv(path, sep=r"\s+", header=None, names=FULL_COLUMN_NAMES, engine="c")
    index = _time_index(raw)
    df = replace_fill_values(raw.drop(columns=["year", "doy", "hour", "minute"]), FULL_FILL_VALUES)
    df.index = index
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
