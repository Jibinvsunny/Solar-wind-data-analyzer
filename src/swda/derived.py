"""Derived parameters computed from cleaned OMNI values.

Each function needs only the columns it uses; missing inputs give NaN.
A derived value is NaN wherever an input is NaN, and it is based on
interpolated data wherever an input has flag 1 (see ``derived_flag``).

Units: V in km/s, B in nT, Np in cm^-3, T in K, pressures in nPa.

How this file is organised
--------------------------
Section 1  Physical constants and the inputs of every derived column
Section 2  IMF geometry: Bt, clock angle, cone angle, Bs
Section 3  Solar-wind electric field: Ey and V*Bs
Section 4  Pressures, plasma beta, Alfven speed and Mach number, entropy
Section 5  Expected temperature and T/Texp (ICME signature)
Section 6  Coupling functions: Newell and Akasofu epsilon
Section 7  Fluctuations: relative RMS and 60-min standard deviations
Section 8  IMF sector (toward / away from the Sun)
Section 9  Russell-McPherron geometry (GSE -> GSM rotation)
Section 10 Time labels: Bartels and Carrington rotations, day of year
Section 11 add_all() and derived_flag()
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ============================================================================
# SECTION 1: Constants and the inputs of every derived column
# ----------------------------------------------------------------------------
# What this section is for:
#   SI constants used in the formulas (vacuum permeability MU0, Boltzmann
#   constant KB, proton mass MP, Earth radius RE), and the INPUTS dictionary.
#
# How it works:
#   INPUTS says, for every derived column, which measured columns it is
#   computed from. It has two uses:
#     - derived_flag() (Section 11) gives a derived value the worst flag of
#       its inputs, so you know if it is based on interpolated data;
#     - swda.resample uses it to decide whether an hourly derived value had
#       enough measured minutes.
#   _col(df, name) returns a column, or a column of NaN if it is not in the
#   table, so every function below also works on the 24-column files.
# ============================================================================

MU0 = 4e-7 * np.pi          # H/m
KB = 1.380649e-23           # J/K
MP = 1.67262192e-27         # kg
RE = 6.3712e6               # m

# Inputs of each derived column (used to build its quality flag)
INPUTS = {
    "Bt_nT": ["By_gsm_nT", "Bz_gsm_nT"],
    "clock_angle_deg": ["By_gsm_nT", "Bz_gsm_nT"],
    "cone_angle_deg": ["Bx_nT", "By_gsm_nT", "Bz_gsm_nT"],
    "Bs_nT": ["Bz_gsm_nT"],
    "Ey_calc_mVm": ["V_kms", "Bz_gsm_nT"],
    "VBs_mVm": ["V_kms", "Bz_gsm_nT"],
    "Pdyn_calc_nPa": ["V_kms", "Np_cm3"],
    "Pth_nPa": ["Np_cm3", "T_K"],
    "PB_nPa": ["B_nT"],
    "Ptot_nPa": ["B_nT", "Np_cm3", "T_K"],
    "beta_p": ["B_nT", "Np_cm3", "T_K"],
    "VA_kms": ["B_nT", "Np_cm3"],
    "MA_calc": ["V_kms", "B_nT", "Np_cm3"],
    "entropy_Kcm2": ["Np_cm3", "T_K"],
    "Texp_K": ["V_kms"],
    "T_ratio": ["V_kms", "T_K"],
    "newell": ["V_kms", "By_gsm_nT", "Bz_gsm_nT"],
    "akasofu_eps_GW": ["V_kms", "B_nT", "By_gsm_nT", "Bz_gsm_nT"],
    "dB_rel": ["B_nT"],
    "sd_B_60min_nT": ["B_nT"],
    "sd_Bz_60min_nT": ["Bz_gsm_nT"],
    "sd_V_60min_kms": ["V_kms"],
    "sector": ["Bx_nT", "By_gse_nT"],
    "gse_gsm_angle_deg": ["By_gse_nT", "Bz_gse_nT", "By_gsm_nT", "Bz_gsm_nT"],
    "RM_Bz_from_By_nT": ["By_gse_nT", "Bz_gse_nT", "By_gsm_nT", "Bz_gsm_nT"],
}


def _col(df, name):
    return df[name] if name in df else pd.Series(np.nan, index=df.index)


# ============================================================================
# SECTION 2: IMF geometry
# ----------------------------------------------------------------------------
# What this section is for:
#   Describes the direction of the interplanetary magnetic field (IMF), which
#   controls how much energy enters the magnetosphere.
#
# How it works:
#   Bt          = sqrt(By^2 + Bz^2), the field perpendicular to the Sun-Earth line
#   clock angle = atan2(By, Bz) in GSM, 0 deg = due north, 180 deg = due south
#   cone angle  = angle between B and the Sun-Earth line, from |Bx| / |B|
#   Bs          = southward part of Bz: -Bz when Bz < 0, else 0
# ============================================================================

def imf_geometry(df: pd.DataFrame) -> pd.DataFrame:
    by, bz, bx, b = _col(df, "By_gsm_nT"), _col(df, "Bz_gsm_nT"), _col(df, "Bx_nT"), _col(df, "B_nT")
    out = pd.DataFrame(index=df.index)
    out["Bt_nT"] = np.hypot(by, bz)                                   # transverse field
    out["clock_angle_deg"] = np.degrees(np.arctan2(by, bz)) % 360.0   # 0 = northward, 180 = southward
    bvec = np.sqrt(bx**2 + by**2 + bz**2)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["cone_angle_deg"] = np.degrees(np.arccos(np.clip(bx.abs() / bvec, 0, 1)))
    out["Bs_nT"] = (-bz).clip(lower=0).where(bz.notna())              # southward component, >= 0
    return out


# ============================================================================
# SECTION 3: Solar-wind electric field
# ----------------------------------------------------------------------------
# What this section is for:
#   The motional electric field of the solar wind, the main driver of
#   geomagnetic storms.
#
# How it works:
#   Ey  = -V x Bz x 1e-3  (mV/m; OMNI's sign convention)
#   VBs = V x Bs x 1e-3   (mV/m; only the southward field counts, as in
#                          Burton et al. 1975)
# ============================================================================

def electric_field(df: pd.DataFrame) -> pd.DataFrame:
    v, bz = _col(df, "V_kms"), _col(df, "Bz_gsm_nT")
    out = pd.DataFrame(index=df.index)
    out["Ey_calc_mVm"] = -v * bz * 1e-3                   # OMNI convention: Ey = -V Bz
    out["VBs_mVm"] = v * (-bz).clip(lower=0).where(bz.notna()) * 1e-3   # rectified, Burton et al. (1975)
    return out


# ============================================================================
# SECTION 4: Pressures, plasma beta, Alfven speed, Mach number, entropy
# ----------------------------------------------------------------------------
# What this section is for:
#   Pressures and dimensionless numbers that describe the state of the
#   plasma; Ptot and entropy are used to find stream interfaces (CIRs).
#
# How it works:
#   Pdyn  = 2e-6 Np V^2            ram (dynamic) pressure, nPa (OMNI's formula,
#                                  includes ~4 % helium)
#   Pth   = Np k T                 proton thermal pressure, nPa
#   PB    = B^2 / (2 mu0)          magnetic pressure, nPa
#   Ptot  = PB + Pth               total perpendicular pressure
#   beta  = Pth / PB               plasma beta
#   VA    = B / sqrt(mu0 Np mp)    Alfven speed, km/s
#   MA    = V / VA                 Alfven Mach number
#   S     = T / Np^(2/3)           specific entropy proxy, K cm^2
#   Units are converted to SI inside the formulas and back at the end.
# ============================================================================

def pressures(df: pd.DataFrame) -> pd.DataFrame:
    v, n, t, b = _col(df, "V_kms"), _col(df, "Np_cm3"), _col(df, "T_K"), _col(df, "B_nT")
    out = pd.DataFrame(index=df.index)
    # OMNI convention 2e-6 Np V^2 (includes ~4 % alphas), so it matches OMNI's column
    out["Pdyn_calc_nPa"] = 2e-6 * n * v**2
    out["Pth_nPa"] = n * 1e6 * KB * t * 1e9                           # proton thermal pressure
    out["PB_nPa"] = (b * 1e-9) ** 2 / (2 * MU0) * 1e9                 # magnetic pressure
    out["Ptot_nPa"] = out["PB_nPa"] + out["Pth_nPa"]                  # used to find stream interfaces
    with np.errstate(invalid="ignore", divide="ignore"):
        out["beta_p"] = out["Pth_nPa"] / out["PB_nPa"]
        out["VA_kms"] = (b * 1e-9) / np.sqrt(MU0 * n * 1e6 * MP) / 1e3
        out["MA_calc"] = v / out["VA_kms"]
        out["entropy_Kcm2"] = t / n ** (2.0 / 3.0)                    # specific entropy proxy
    return out


# ============================================================================
# SECTION 5: Expected temperature and T/Texp
# ----------------------------------------------------------------------------
# What this section is for:
#   Normal solar wind is hotter when it is faster. ICME (CME ejecta) plasma
#   is unusually cold for its speed. T/Texp < 0.5 is a standard ICME marker
#   (Richardson & Cane 1995).
#
# How it works:
#   Texp from Lopez & Freeman (1986):
#     V < 500 km/s : Texp = (0.031 V - 5.1)^2 x 1000 K
#     V >= 500     : Texp = (0.51 V - 142) x 1000 K
#   T_ratio = measured T / Texp.
# ============================================================================

def expected_temperature(v: pd.Series) -> pd.Series:
    """Lopez & Freeman (1986) expected proton temperature, as used by
    Richardson & Cane (1995): T/Texp < 0.5 marks ICME (ejecta) plasma."""
    slow = (0.031 * v - 5.1) ** 2 * 1e3
    fast = (0.51 * v - 142.0) * 1e3
    return pd.Series(np.where(v < 500, slow, fast), index=v.index).where(v.notna())


def temperature_ratio(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["Texp_K"] = expected_temperature(_col(df, "V_kms"))
    out["T_ratio"] = _col(df, "T_K") / out["Texp_K"]
    return out


# ============================================================================
# SECTION 6: Solar wind - magnetosphere coupling functions
# ----------------------------------------------------------------------------
# What this section is for:
#   Single numbers that estimate how strongly the solar wind drives the
#   magnetosphere, for correlation with SYM-H, AE and so on.
#
# How it works:
#   theta = IMF clock angle (Section 2)
#   Newell et al. (2007): dPhi/dt = V^(4/3) Bt^(2/3) sin^(8/3)(theta/2)
#   Akasofu (1981):       epsilon = (4 pi / mu0) V B^2 sin^4(theta/2) l0^2,
#                         with l0 = 7 Earth radii, result in GW
# ============================================================================

def coupling(df: pd.DataFrame) -> pd.DataFrame:
    """Solar wind - magnetosphere coupling functions."""
    v, b = _col(df, "V_kms"), _col(df, "B_nT")
    by, bz = _col(df, "By_gsm_nT"), _col(df, "Bz_gsm_nT")
    bt = np.hypot(by, bz)
    theta = np.arctan2(by, bz)
    s = np.abs(np.sin(theta / 2))
    out = pd.DataFrame(index=df.index)
    # Newell et al. (2007): dPhi/dt = V^(4/3) Bt^(2/3) sin^(8/3)(theta/2),
    # in units of (km/s)^(4/3) nT^(2/3) (the usual way it is quoted)
    out["newell"] = v ** (4 / 3) * bt ** (2 / 3) * s ** (8 / 3)
    # Akasofu (1981) epsilon = (4 pi / mu0) V B^2 sin^4(theta/2) l0^2, l0 = 7 RE, in GW
    l0 = 7 * RE
    out["akasofu_eps_GW"] = (4 * np.pi / MU0) * (v * 1e3) * (b * 1e-9) ** 2 * s**4 * l0**2 / 1e9
    return out


# ============================================================================
# SECTION 7: Fluctuations of the field and the speed
# ----------------------------------------------------------------------------
# What this section is for:
#   Measures of how turbulent the solar wind is (Alfvenic fluctuations in
#   high-speed streams, quiet field in magnetic clouds).
#
# How it works:
#   dB_rel   = OMNI's RMS of the field vector / |B|
#   sd_*_60min = standard deviation over a centred 60-minute window of |B|,
#   Bz and V. A value is given only if at least 30 of the 60 minutes exist.
# ============================================================================

def fluctuations(df: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """IMF variability: OMNI's RMS of the field vector relative to |B|, and
    centred rolling standard deviations (at least half the window valid)."""
    out = pd.DataFrame(index=df.index)
    b = _col(df, "B_nT")
    out["dB_rel"] = _col(df, "rms_B_vector_nT") / b
    minp = window // 2
    out["sd_B_60min_nT"] = b.rolling(window, center=True, min_periods=minp).std()
    out["sd_Bz_60min_nT"] = _col(df, "Bz_gsm_nT").rolling(window, center=True, min_periods=minp).std()
    out["sd_V_60min_kms"] = _col(df, "V_kms").rolling(window, center=True, min_periods=minp).std()
    return out


# ============================================================================
# SECTION 8: IMF sector
# ----------------------------------------------------------------------------
# What this section is for:
#   Says whether the field points away from the Sun (+1) or toward it (-1),
#   which changes at sector boundaries (heliospheric current sheet crossings).
#
# How it works:
#   The field is projected on the ideal Parker spiral at 45 degrees:
#   (-Bx + By) / sqrt(2) in GSE. The sign of the projection is the sector.
# ============================================================================

def sector(df: pd.DataFrame) -> pd.DataFrame:
    """IMF sector from the Parker spiral: +1 away from the Sun (Bx < 0, By > 0
    in GSE), -1 toward. Uses the projection on the ideal 45-degree spiral."""
    proj = (-_col(df, "Bx_nT") + _col(df, "By_gse_nT")) / np.sqrt(2)
    out = pd.DataFrame(index=df.index)
    out["sector"] = np.sign(proj).where(proj.notna())
    return out


# ============================================================================
# SECTION 9: Russell-McPherron geometry
# ----------------------------------------------------------------------------
# What this section is for:
#   Explains the seasonal variation of geomagnetic activity (Russell &
#   McPherron 1973): part of the IMF By in GSE becomes Bz in GSM because
#   Earth's dipole is tilted.
#
# How it works:
#   The rotation angle about the X axis between GSE and GSM is recovered
#   from the two sets of components that are both in the file. Then
#   RM_Bz_from_By = By(GSE) x sin(angle) is the part of Bz(GSM) that comes
#   from By(GSE). Minutes with a very weak By-Bz field (< 1 nT) are left NaN
#   because the angle is not well defined there.
# ============================================================================

def russell_mcpherron(df: pd.DataFrame, min_byz: float = 1.0) -> pd.DataFrame:
    """GSE -> GSM rotation angle (about the X axis), recovered from the two sets
    of components, and the part of Bz(GSM) that comes from By(GSE).
    This is the geometry behind the Russell & McPherron (1973) seasonal effect.
    Minutes with |B_yz| < min_byz nT are left NaN (angle poorly defined)."""
    by_e, bz_e = _col(df, "By_gse_nT"), _col(df, "Bz_gse_nT")
    by_m, bz_m = _col(df, "By_gsm_nT"), _col(df, "Bz_gsm_nT")
    ang = np.arctan2(by_e * bz_m - bz_e * by_m, by_e * by_m + bz_e * bz_m)
    weak = np.hypot(by_e, bz_e) < min_byz
    out = pd.DataFrame(index=df.index)
    out["gse_gsm_angle_deg"] = pd.Series(np.degrees(ang), index=df.index).where(~weak)
    out["RM_Bz_from_By_nT"] = (by_e * np.sin(ang)).where(~weak)
    return out


# ============================================================================
# SECTION 10: Time labels
# ----------------------------------------------------------------------------
# What this section is for:
#   Labels that make it easy to group data by solar rotation or season.
#
# How it works:
#   Bartels rotation: 27-day periods counted from 8 Feb 1832.
#   Carrington rotation: 27.2753-day periods counted from 9 Nov 1853.
#   Both are computed from the Julian date. doy = day of year, year_frac =
#   year as a decimal number (e.g. 2015.21).
# ============================================================================

def time_labels(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Bartels and Carrington rotation numbers, day of year, fractional year."""
    jd = index.to_julian_date()
    out = pd.DataFrame(index=index)
    # Bartels rotation 1 began on 8 Feb 1832 (JD 2390190.5); 27-day rotations
    out["bartels_rot"] = (np.floor((jd - 2390190.5) / 27.0) + 1).astype("int32")
    # Carrington rotation 1 began on 9 Nov 1853 (JD 2398167.4); 27.2753-day rotations
    out["carrington_rot"] = (np.floor((jd - 2398167.4) / 27.2753) + 1).astype("int32")
    out["doy"] = index.dayofyear.astype("int16")
    year_start = pd.to_datetime(index.year.astype(str), format="%Y", utc=True)
    year_len = np.where(index.is_leap_year, 366.0, 365.0)
    out["year_frac"] = index.year + (index - year_start).total_seconds() / 86400.0 / year_len
    return out


# ============================================================================
# SECTION 11: add_all() and derived_flag()
# ----------------------------------------------------------------------------
# What this section is for:
#   add_all() runs Sections 2 to 10 and returns the table with every derived
#   column added (25 physical columns + 4 time labels). derived_flag()
#   tells you how good a derived value is.
#
# How it works:
#   add_all() calls each function and joins the results side by side
#   (pd.concat along columns). derived_flag(df, name) takes the flags of the
#   inputs listed in INPUTS and returns the worst one per minute:
#   0 = all inputs measured, 1 = at least one input interpolated,
#   2 or more = not available.
# ============================================================================

def add_all(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with every derived column appended."""
    parts = [
        df,
        imf_geometry(df),
        electric_field(df),
        pressures(df),
        temperature_ratio(df),
        coupling(df),
        fluctuations(df),
        sector(df),
        russell_mcpherron(df),
        time_labels(df.index),
    ]
    return pd.concat(parts, axis=1)


def derived_flag(df: pd.DataFrame, name: str) -> pd.Series:
    """Quality of a derived column: the worst flag among its inputs
    (0 = all measured, 1 = uses interpolated values, >= 2 = not available)."""
    flags = [df[f"{c}_flag"] for c in INPUTS.get(name, []) if f"{c}_flag" in df]
    if not flags:
        return pd.Series(0, index=df.index, dtype="int8")
    return pd.concat(flags, axis=1).max(axis=1).astype("int8")
