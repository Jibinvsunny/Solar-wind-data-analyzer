"""Readers for raw solar wind files.

read_omni_lst() reads the 24-column OMNI 1-minute .lst files written by
scripts/get_omni_1min.py (same layout as an OMNIWeb "Create file" request)
and returns a pandas DataFrame with:
  - a UTC DatetimeIndex built from year, day of year, hour and minute,
  - clear column names with units,
  - NASA fill values (9999.99, 99999.9, ...) replaced by NaN.

How this file is organised
--------------------------
Section 1  Column list of the 24-column .lst file (names, units, fill values)
Section 2  replace_fill_values(): NASA fill values -> NaN
Section 3  read_omni_lst(): read one 24-column .lst file
Section 4  Column list of NASA's full 46-column .asc file
Section 5  read_omni_asc(): read one 46-column .asc file
Section 6  read_omni_years(): read and join several years
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================================
# SECTION 1: Column list of the 24-column OMNI 1-min .lst file
# ----------------------------------------------------------------------------
# What this section is for:
#   The raw file is plain text with no header line: just numbers separated by
#   spaces. This list tells pandas what each column is. Every entry is a pair
#   (column name with its unit, NASA fill value). The fill value is the number
#   NASA writes when there is no measurement for that minute, for example
#   9999.99 for B or 99999.9 for the speed.
#
# How it works:
#   COLUMN_NAMES is the list of names in file order, used when the file is
#   read. FILL_VALUES is a dictionary {name: fill value}, used by
#   replace_fill_values(). The four time columns (year, day of year, hour,
#   minute) have no fill value.
# ============================================================================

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


# ============================================================================
# SECTION 2: Replace NASA fill values by NaN
# ----------------------------------------------------------------------------
# What this section is for:
#   A fill value such as 9999.99 is not a real magnetic field. If it stayed in
#   the table it would ruin every average and every plot. This function turns
#   every fill value into NaN ("not a number"), which pandas understands as
#   "missing" and skips in averages.
#
# How it works:
#   For each column with a known fill value, every number at or above
#   0.9999 x fill is set to NaN. Using "at or above" instead of "equal to"
#   also catches rounding (9999.990001) and is safe because the fill value is
#   always the largest number the field can hold. The original table is not
#   changed; a copy is returned.
# ============================================================================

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


# ============================================================================
# SECTION 3: Read one 24-column .lst file
# ----------------------------------------------------------------------------
# What this section is for:
#   Turns one OMNI_YYYY_RAW.lst file into a pandas DataFrame with one row per
#   minute, a proper UTC time index and named columns.
#
# How it works:
#   1. pandas reads the whitespace-separated numbers and gives them the names
#      from Section 1. If the number of columns is wrong, it stops with an error.
#   2. The time of each row is built from year + (day of year - 1) days +
#      hours + minutes, in UTC.
#   3. Fill values are replaced by NaN (Section 2) and the time columns are
#      dropped, because the time is now the index.
#   4. Bookkeeping columns (number of points averaged, % interpolated by NASA,
#      observation time difference) are dropped unless keep_counts=True.
# ============================================================================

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


# ============================================================================
# SECTION 4: Column list of NASA's full 46-column .asc file
# ----------------------------------------------------------------------------
# What this section is for:
#   Same idea as Section 1, for NASA's complete file omni_minYYYY.asc. It has
#   all 46 columns: the spacecraft that measured the IMF and the plasma, the
#   time shift from the spacecraft to the bow-shock nose, velocity components,
#   B in GSE and GSM, RMS values, all AE/SYM/ASY indices and PC(N).
#
# How it works:
#   FULL_COLUMN_NAMES and FULL_FILL_VALUES are built from the list exactly as
#   in Section 1. The layout follows NASA's format description (hroformat.txt,
#   linked below).
# ============================================================================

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


# ============================================================================
# SECTION 5: Read one full 46-column .asc file
# ----------------------------------------------------------------------------
# What this section is for:
#   Reads omni_minYYYY.asc into the same style of table as read_omni_lst(),
#   but keeps every column. This is the reader the pipeline uses by default.
#
# How it works:
#   _time_index() builds the UTC time of each row from year, day of year, hour
#   and minute (the same formula as in Section 3). read_omni_asc() reads the
#   file, builds the index, replaces fill values with the 46-column fill list
#   and drops the time columns.
# ============================================================================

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


# ============================================================================
# SECTION 6: Read several years at once
# ----------------------------------------------------------------------------
# What this section is for:
#   Convenience function: reads OMNI_YYYY_RAW.lst for every year from start to
#   end and joins them into one table sorted by time.
#
# How it works:
#   It loops over the years, stops with FileNotFoundError if a year is
#   missing, and joins the yearly tables with pd.concat. Extra keyword
#   arguments (for example keep_counts=True) are passed on to read_omni_lst().
# ============================================================================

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
