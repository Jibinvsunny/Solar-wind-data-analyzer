"""Cleaning steps for OMNI 1-minute data.

Every measured variable gets a quality flag column ``<name>_flag`` (int8):

    0  measured, passed all checks
    1  filled by interpolation (short gap only)
    2  missing in the source file (NASA fill value, or a minute with no row)
    3  removed: outside physical limits or internally inconsistent
    4  removed: spike (Hampel filter)

Values with flags 2, 3 and 4 are NaN. Values with flag 1 are interpolated.
``to_level1`` turns a cleaned table back into measured-only data (flag 1 -> NaN).

The functions work on any table produced by ``swda.readers`` (24 or 46 columns);
rules for columns that are not present are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GOOD, INTERPOLATED, MISSING, UNPHYSICAL, SPIKE = 0, 1, 2, 3, 4
FLAG_MEANING = {
    GOOD: "measured, passed all checks",
    INTERPOLATED: "filled by interpolation",
    MISSING: "missing in source",
    UNPHYSICAL: "removed: outside physical limits or inconsistent",
    SPIKE: "removed: spike",
}

# Groups of columns measured by the same instrument. When one check fails for a
# minute, the whole group is removed for that minute.
IMF = ["B_nT", "Bx_nT", "By_gse_nT", "Bz_gse_nT", "By_gsm_nT", "Bz_gsm_nT"]
PLASMA_V = ["V_kms", "Vx_gse_kms", "Vy_gse_kms", "Vz_gse_kms"]
PLASMA = PLASMA_V + ["Np_cm3", "T_K"]
INDICES = ["AE_nT", "AL_nT", "AU_nT", "SYMD_nT", "SYMH_nT", "ASYD_nT", "ASYH_nT", "PCN"]
FLAGGED = IMF + PLASMA + INDICES

# OMNI's own derived columns. They are not flagged separately: they are set to
# NaN wherever an input was removed, and our own versions are recomputed in
# swda.derived from the cleaned inputs.
OMNI_DERIVED_INPUTS = {
    "Pdyn_nPa": ["V_kms", "Np_cm3"],
    "Ey_mVm": ["V_kms", "Bz_gsm_nT"],
    "beta": ["Np_cm3", "T_K", "B_nT"],
    "Ma": ["V_kms", "Np_cm3", "B_nT"],
    "Mms": ["V_kms", "Np_cm3", "T_K", "B_nT"],
    "rms_B_scalar_nT": ["B_nT"],
    "rms_B_vector_nT": ["B_nT"],
}


@dataclass
class Settings:
    """All thresholds in one place. Change them here, not in the code."""

    # Physical limits (inclusive). Wide on purpose: extreme but real events survive.
    limits: dict = field(default_factory=lambda: {
        "V_kms": (150.0, 2500.0),
        "Vx_gse_kms": (-2500.0, 0.0),
        "Vy_gse_kms": (-500.0, 500.0),
        "Vz_gse_kms": (-500.0, 500.0),
        "Np_cm3": (0.05, 200.0),
        "T_K": (1.0e3, 1.0e7),
        "B_nT": (0.0, 200.0),
        "Bx_nT": (-200.0, 200.0),
        "By_gse_nT": (-200.0, 200.0),
        "Bz_gse_nT": (-200.0, 200.0),
        "By_gsm_nT": (-200.0, 200.0),
        "Bz_gsm_nT": (-200.0, 200.0),
        "AE_nT": (0.0, 5000.0),
        "AL_nT": (-5000.0, 300.0),
        "AU_nT": (-300.0, 3000.0),
        "SYMD_nT": (-500.0, 500.0),
        "SYMH_nT": (-2000.0, 500.0),
        "ASYD_nT": (0.0, 1000.0),
        "ASYH_nT": (0.0, 1000.0),
        "PCN": (-20.0, 40.0),
    })
    # |B vector| may exceed the average magnitude |B| only by this much
    # (|<B>| <= <|B|> is always true; the tolerance covers rounding).
    bvec_tolerance_frac: float = 0.05
    bvec_tolerance_nT: float = 0.5
    # sqrt(Vx^2+Vy^2+Vz^2) must agree with V within this
    vvec_tolerance_frac: float = 0.05
    vvec_tolerance_kms: float = 10.0

    # Hampel spike filter: window (minutes), threshold (in robust sigmas) and a
    # minimum deviation so quiet, nearly constant data are not over-flagged.
    # Positive quantities are tested in log10 space.
    spike_window: int = 15
    spike_nsigma: float = 6.0
    spike_vars: dict = field(default_factory=lambda: {
        # name: (use_log, minimum deviation in the same space)
        "V_kms": (False, 15.0),
        "Np_cm3": (True, np.log10(1.25)),
        "T_K": (True, np.log10(1.5)),
        "B_nT": (True, np.log10(1.25)),
    })

    # Gap filling
    max_gap_min: int = 5
    # Largest allowed change across a gap: ("abs", value) or ("ratio", value)
    jump_limits: dict = field(default_factory=lambda: {
        "V_kms": ("abs", 50.0),
        "Vx_gse_kms": ("abs", 50.0),
        "Vy_gse_kms": ("abs", 30.0),
        "Vz_gse_kms": ("abs", 30.0),
        "Np_cm3": ("ratio", 1.3),
        "T_K": ("ratio", 1.5),
        "B_nT": ("ratio", 1.3),
        "Bx_nT": ("abs", 5.0),
        "By_gse_nT": ("abs", 5.0),
        "Bz_gse_nT": ("abs", 5.0),
        "By_gsm_nT": ("abs", 5.0),
        "Bz_gsm_nT": ("abs", 5.0),
        "AE_nT": ("abs", 100.0),
        "AL_nT": ("abs", 100.0),
        "AU_nT": ("abs", 100.0),
        "SYMD_nT": ("abs", 10.0),
        "SYMH_nT": ("abs", 10.0),
        "ASYD_nT": ("abs", 10.0),
        "ASYH_nT": ("abs", 10.0),
        "PCN": ("abs", 1.0),
    })
    log_interp: tuple = ("Np_cm3", "T_K", "B_nT")


# ----------------------------------------------------------------------------
# Step 1: complete time grid
# ----------------------------------------------------------------------------

def complete_grid(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """One row per minute between start and end (default: first and last row).

    Duplicate timestamps keep their first occurrence. Minutes without a row
    become all-NaN rows, so every gap is explicit.
    """
    df = df[~df.index.duplicated(keep="first")].sort_index()
    start = df.index[0] if start is None else pd.Timestamp(start)
    end = df.index[-1] if end is None else pd.Timestamp(end)
    grid = pd.date_range(start, end, freq="1min", name=df.index.name or "time_utc")
    return df.reindex(grid)


def init_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add <name>_flag columns: 0 where a value exists, 2 where it is missing."""
    out = df.copy()
    for col in FLAGGED:
        if col in out:
            out[f"{col}_flag"] = np.where(out[col].isna(), MISSING, GOOD).astype("int8")
    return out


def _remove(df: pd.DataFrame, cols, mask: np.ndarray, flag: int) -> None:
    """Set cols to NaN where mask, and record flag (only on values that existed)."""
    for col in cols:
        if col not in df:
            continue
        hit = mask & df[col].notna().to_numpy()
        if hit.any():
            df.loc[hit, col] = np.nan
            df.loc[hit, f"{col}_flag"] = flag


# ----------------------------------------------------------------------------
# Step 3: physical limits and consistency
# ----------------------------------------------------------------------------

def flag_limits(df: pd.DataFrame, s: Settings | None = None) -> pd.DataFrame:
    """Remove values outside physical limits and inconsistent IMF / velocity minutes."""
    s = s or Settings()
    out = df.copy()

    for col, (lo, hi) in s.limits.items():
        if col in out:
            x = out[col].to_numpy()
            bad = (x < lo) | (x > hi)
            # A bad speed or density makes the whole plasma minute unreliable.
            group = PLASMA if col in ("V_kms", "Np_cm3") else [col]
            if col == "B_nT":
                group = IMF
            _remove(out, group, bad, UNPHYSICAL)

    # IMF: magnitude of the average vector cannot exceed the average magnitude.
    if all(c in out for c in ("B_nT", "Bx_nT", "By_gsm_nT", "Bz_gsm_nT")):
        bvec = np.sqrt(out["Bx_nT"] ** 2 + out["By_gsm_nT"] ** 2 + out["Bz_gsm_nT"] ** 2)
        lim = out["B_nT"] * (1 + s.bvec_tolerance_frac) + s.bvec_tolerance_nT
        _remove(out, IMF, (bvec > lim).to_numpy(), UNPHYSICAL)

    # Plasma: speed and velocity components must agree.
    if all(c in out for c in PLASMA_V):
        vvec = np.sqrt(out["Vx_gse_kms"] ** 2 + out["Vy_gse_kms"] ** 2 + out["Vz_gse_kms"] ** 2)
        diff = (vvec - out["V_kms"]).abs()
        lim = out["V_kms"] * s.vvec_tolerance_frac + s.vvec_tolerance_kms
        _remove(out, PLASMA_V, (diff > lim).to_numpy(), UNPHYSICAL)
    return out


# ----------------------------------------------------------------------------
# Step 4: spikes (Hampel filter)
# ----------------------------------------------------------------------------

def hampel_mask(x: pd.Series, window: int, nsigma: float, min_dev: float) -> np.ndarray:
    """True where a point deviates from its rolling median by more than
    max(nsigma * 1.4826 * MAD, min_dev). The window is centred; a step change
    (e.g. a shock) is not flagged because the median follows the step."""
    minp = max(3, window // 3)
    med = x.rolling(window, center=True, min_periods=minp).median()
    dev = (x - med).abs()
    mad = dev.rolling(window, center=True, min_periods=minp).median()
    thresh = np.maximum(nsigma * 1.4826 * mad, min_dev)
    return (dev > thresh).to_numpy()


def flag_spikes(df: pd.DataFrame, s: Settings | None = None) -> pd.DataFrame:
    s = s or Settings()
    out = df.copy()
    for col, (use_log, min_dev) in s.spike_vars.items():
        if col not in out:
            continue
        x = out[col]
        if use_log:
            x = np.log10(x.where(x > 0))
        bad = hampel_mask(x, s.spike_window, s.spike_nsigma, min_dev)
        # A speed spike invalidates the velocity components too.
        group = PLASMA_V if col == "V_kms" else ([col] if col != "B_nT" else IMF)
        _remove(out, group, bad, SPIKE)
    return out


# ----------------------------------------------------------------------------
# Step 5: fill short gaps
# ----------------------------------------------------------------------------

def _nan_runs(isnan: np.ndarray):
    """Start (inclusive) and end (exclusive) indices of each run of True."""
    d = np.diff(np.concatenate(([0], isnan.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def fill_short_gaps(df: pd.DataFrame, s: Settings | None = None) -> pd.DataFrame:
    """Linearly interpolate gaps of at most s.max_gap_min minutes.

    A gap is filled only if it has valid values on both sides and the change
    across it is within s.jump_limits, so shocks and other discontinuities are
    never smeared. Np, T and |B| are interpolated in log space.
    """
    s = s or Settings()
    out = df.copy()
    for col, (kind, limit) in s.jump_limits.items():
        if col not in out:
            continue
        x = out[col].to_numpy(dtype=float, copy=True)
        starts, ends = _nan_runs(np.isnan(x))
        if len(starts) == 0:
            continue
        length = ends - starts
        inside = (starts > 0) & (ends < len(x))
        ok = inside & (length <= s.max_gap_min)
        if not ok.any():
            continue
        st, en = starts[ok], ends[ok]
        before, after = x[st - 1], x[en]
        if kind == "abs":
            small = np.abs(after - before) <= limit
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.maximum(after / before, before / after)
            small = (before > 0) & (after > 0) & (r <= limit)
        st, en = st[small], en[small]
        if len(st) == 0:
            continue
        # indices to fill
        lens = en - st
        idx = np.repeat(st, lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        valid = np.flatnonzero(~np.isnan(x))
        use_log = col in s.log_interp
        y = np.log10(x[valid]) if use_log else x[valid]
        filled = np.interp(idx, valid, y)
        x[idx] = 10 ** filled if use_log else filled
        out[col] = x
        flags = out[f"{col}_flag"].to_numpy().copy()
        flags[idx] = INTERPOLATED
        out[f"{col}_flag"] = flags
    return out


def sync_omni_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Set OMNI's own derived columns to NaN where any input is not a measured value."""
    out = df.copy()
    for col, inputs in OMNI_DERIVED_INPUTS.items():
        if col not in out:
            continue
        bad = np.zeros(len(out), dtype=bool)
        for inp in inputs:
            if f"{inp}_flag" in out:
                bad |= out[f"{inp}_flag"].to_numpy() != GOOD
        out.loc[bad, col] = np.nan
    return out


def to_level1(df: pd.DataFrame) -> pd.DataFrame:
    """Measured-only copy: interpolated values (flag 1) set back to NaN."""
    out = df.copy()
    for col in FLAGGED:
        if f"{col}_flag" in out:
            out.loc[out[f"{col}_flag"] == INTERPOLATED, col] = np.nan
    return out


def clean(df: pd.DataFrame, s: Settings | None = None, start=None, end=None) -> pd.DataFrame:
    """Run steps 1-5 on a table from swda.readers. Returns values + flag columns."""
    s = s or Settings()
    out = complete_grid(df, start, end)
    out = init_flags(out)
    out = flag_limits(out, s)
    out = flag_spikes(out, s)
    out = sync_omni_derived(out)
    out = fill_short_gaps(out, s)
    return out
