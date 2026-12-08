"""Averages to 5-min and 1-hour cadence, using measured data only.

Interpolated values (flag 1) are not used: averages come from level-1 data.
An average is kept only if enough of its minutes were measured
(default: at least 4 of 5 minutes, or 30 of 60 minutes); otherwise NaN.
Each output row carries coverage fractions so users can choose stricter limits.

How this file is organised
--------------------------
Section 1  Coverage thresholds and which columns are averaged
Section 2  resample(): 1-min -> 5-min or 1-hour averages
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from swda import derived
from swda.clean import FLAGGED, GOOD, to_level1

# ============================================================================
# SECTION 1: Coverage thresholds and column lists
# ----------------------------------------------------------------------------
# What this section is for:
#   Settings for averaging.
#
# How it works:
#   MIN_FRACTION : share of measured minutes an average needs
#                  (5-min: 0.8 = 4 of 5 minutes; 1-hour: 0.5 = 30 of 60).
#   COVERAGE_KEY : for a derived column, which measured columns decide
#                  whether it has enough data (from derived.INPUTS, plus
#                  NASA's own derived columns).
#   RECOMPUTED   : angles and signs. Averaging angles is wrong (the mean of
#                  350 and 10 degrees is not 180), so they are recomputed
#                  from the averaged components instead.
#   SKIP         : bookkeeping and label columns that are not averaged.
# ============================================================================

MIN_FRACTION = {"5min": 0.8, "1h": 0.5}

# Which measured variable decides whether a derived column has enough data
COVERAGE_KEY = {name: inputs for name, inputs in derived.INPUTS.items()}
COVERAGE_KEY.update({
    "Pdyn_nPa": ["V_kms", "Np_cm3"], "Ey_mVm": ["V_kms", "Bz_gsm_nT"],
    "beta": ["Np_cm3", "T_K", "B_nT"], "Ma": ["V_kms", "Np_cm3", "B_nT"],
    "Mms": ["V_kms", "Np_cm3", "T_K", "B_nT"], "rms_B_scalar_nT": ["B_nT"],
    "rms_B_vector_nT": ["B_nT"], "timeshift_s": ["B_nT"],
})
# Angles and signs are recomputed from averaged components instead of averaged.
RECOMPUTED = ["clock_angle_deg", "cone_angle_deg", "sector", "Bt_nT", "Bs_nT"]
SKIP = {"sc_imf", "sc_plasma", "n_imf", "n_plasma", "pct_interp", "dt_obs_s",
        "rms_timeshift_s", "rms_pfn", "bartels_rot", "carrington_rot", "doy", "year_frac"}


# ============================================================================
# SECTION 2: resample() - averages from measured data only
# ----------------------------------------------------------------------------
# What this section is for:
#   Turns the cleaned 1-min table into 5-min or 1-hour averages for
#   statistics and machine learning.
#
# How it works:
#   1. to_level1(): interpolated minutes are removed, so averages use only
#      measured data. Derived columns are recomputed from these values.
#   2. For each measured variable, the fraction of measured minutes in every
#      5-min or 1-hour bin is counted (flag == 0).
#   3. Every numeric column is averaged per bin.
#   4. An average is set to NaN when its variable (or, for a derived column,
#      any of its inputs) has less coverage than MIN_FRACTION.
#   5. Clock and cone angle, Bt, Bs and sector are recomputed from the
#      averaged components (see RECOMPUTED).
#   6. Coverage columns (cov_imf, cov_plasma, cov_density, cov_symh, cov_ae)
#      and time labels are added, so a user can apply a stricter limit later.
# ============================================================================

def resample(clean_1min: pd.DataFrame, rule: str = "1h", min_fraction: float | None = None) -> pd.DataFrame:
    """Average a cleaned 1-min table (values + flags) to `rule` ('5min' or '1h')."""
    min_fraction = MIN_FRACTION.get(rule, 0.5) if min_fraction is None else min_fraction
    l1 = to_level1(clean_1min)
    l1 = derived.add_all(l1[[c for c in l1.columns if c not in derived.INPUTS
                             and not c.startswith(("sd_", "Texp", "bartels", "carrington", "doy", "year_frac"))]])
    n_per_bin = pd.Timedelta(rule) / pd.Timedelta("1min")

    measured = pd.DataFrame(
        {c: (clean_1min[f"{c}_flag"] == GOOD) for c in FLAGGED if f"{c}_flag" in clean_1min},
        index=clean_1min.index,
    )
    frac = measured.resample(rule).sum() / n_per_bin

    numeric = [c for c in l1.columns if not c.endswith(("_flag", "_removed")) and c not in SKIP
               and pd.api.types.is_numeric_dtype(l1[c])]
    means = l1[numeric].resample(rule).mean()

    for col in means.columns:
        keys = [col] if col in frac else COVERAGE_KEY.get(col, [])
        keys = [k for k in keys if k in frac]
        if keys:
            enough = (frac[keys] >= min_fraction).all(axis=1)
            means.loc[~enough, col] = np.nan

    # recompute angle-type quantities from the averaged components
    geom = derived.imf_geometry(means)
    for col in ("Bt_nT", "clock_angle_deg", "cone_angle_deg"):
        means[col] = geom[col]
    means["Bs_nT"] = (-means["Bz_gsm_nT"]).clip(lower=0).where(means["Bz_gsm_nT"].notna()) \
        if "Bz_gsm_nT" in means else np.nan
    if "Bx_nT" in means and "By_gse_nT" in means:
        means["sector"] = derived.sector(means)["sector"]

    labels = derived.time_labels(means.index)
    cov = pd.DataFrame(index=means.index)
    for name, key in (("cov_imf", "B_nT"), ("cov_plasma", "V_kms"), ("cov_density", "Np_cm3"),
                      ("cov_symh", "SYMH_nT"), ("cov_ae", "AE_nT")):
        if key in frac:
            cov[name] = frac[key].round(3)
    return pd.concat([means, cov, labels], axis=1)
