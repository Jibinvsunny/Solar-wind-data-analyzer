"""CIR detector v0 for cleaned OMNI 1-min data.

The criteria follow the hand method of Sunny (MSc thesis, IIT Indore, 2022;
Hajra & Sunny 2022, Sol. Phys. 297:30), which picked 290 CIRs in 2008-2019:

1. a high-speed stream (HSS): solar-wind speed above 500 km/s;
2. the CIR is the interaction region between the slow wind and that HSS,
   marked by enhanced density, ram pressure and IMF magnitude;
3. CIR durations in the thesis range from 2.75 to 82.1 hours.

The thesis also confirmed each HSS with a coronal hole in SDO/AIA 193 A images.
That step is not automated in v0 (column ``solar_source_checked`` is False).

To place the boundaries and the stream interface (SI) objectively, v0 adds the
usual stream-interface signatures (e.g. Jian et al. 2006, Sol. Phys. 239:337):
a total-pressure peak, a density peak followed by a drop, a temperature rise
and a speed rise across the SI. Each criterion is a separate True/False column
so the detected list can be compared criterion by criterion with the thesis list.

The detector works on 1-hour averages (CIRs last a day on average, and the
thesis times are given to 0.1 day), built from the cleaned 1-min data.

Algorithm
---------
a. Hourly means of V, Np, T, B, Pdyn and Ptot (= B^2/2mu0 + Np k T), kept only
   where at least ``min_coverage`` of the minutes exist.
b. HSS onsets: the 3-h running-mean speed crosses ``v_hss`` upward and stays
   above it for ``min_hss_hours``; the stream ends when it drops below
   ``v_hss_end``.
c. For each HSS: the slow-wind speed minimum in the ``search_before_h`` hours
   before onset, then the total-pressure peak between that minimum and
   ``search_after_h`` hours after onset.
d. CIR boundaries: the contiguous hours around the Ptot peak where Ptot stays
   above ``edge_factor`` x the background (5-day running median).
e. SI: the hour of the steepest 3-h temperature increase inside the CIR.
f. Criteria are evaluated; an event is ``accepted`` when every criterion in
   ``required`` passes. All candidates are returned, accepted or not.

How this file is organised
--------------------------
    Section 1  Variables and the list of criteria
    Section 2  CIRSettings: every threshold in one place
    Section 3  hourly(): hourly means with a coverage limit   (step a)
    Section 4  _hss_onsets(): find high-speed streams          (step b)
    Section 5  _edges(): CIR start and end around the Ptot peak (step d)
    Section 6  detect_cirs(): the full detector               (steps c-f)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from swda.derived import KB, MU0

# ============================================================================
# SECTION 1: Variables and the list of criteria
# ----------------------------------------------------------------------------
# What this section is for:
#   HOURLY_VARS are the six quantities the detector works with. CRITERIA is
#   the list of tests each candidate gets; every test becomes a True/False
#   column in the output, so the result can be compared test by test with
#   the thesis catalogue.
# ============================================================================

HOURLY_VARS = ["V_kms", "Np_cm3", "T_K", "B_nT", "Pdyn_nPa", "Ptot_nPa"]

CRITERIA = [
    "hss",                     # thesis: max speed after the SI > 500 km/s
    "speed_rise",              # speed increases across the CIR
    "ptot_peak",               # total-pressure peak above background
    "b_compression",           # thesis: enhanced IMF magnitude
    "density_enhanced",        # thesis: enhanced density
    "pdyn_enhanced",           # thesis: enhanced ram pressure
    "density_peak_then_drop",  # density peaks before the SI and drops after it
    "temperature_rise",        # temperature higher after the SI than before
    "duration_ok",             # thesis range 2.75-82.1 h
    "coverage_ok",             # enough data inside the event
]


# ============================================================================
# SECTION 2: CIRSettings - every threshold in one place
# ----------------------------------------------------------------------------
# What this section is for:
#   All numbers the detector uses, with the reason for each value in the
#   comment next to it. Change a value here (or on a CIRSettings object)
#   to test how sensitive the result is.
#
# How it works:
#   `required` lists the criteria an event must pass to be "accepted". The
#   other criteria are still computed and reported, but do not decide.
# ============================================================================

@dataclass
class CIRSettings:
    """All thresholds in one place. Change them here, not in the code."""

    min_coverage: float = 0.5        # fraction of 1-min values needed for an hourly mean
    v_hss: float = 500.0             # km/s, thesis HSS threshold
    v_hss_end: float = 450.0         # km/s, stream ends below this (hysteresis)
    min_hss_hours: int = 6           # HSS must stay above v_hss this long
    search_before_h: int = 72        # look this far back for the slow-wind minimum
    search_after_h: int = 24         # Ptot peak may be up to this long after onset
    background_days: float = 5.0     # running-median window for background levels
    edge_factor: float = 1.5         # CIR edges: Ptot falls below edge_factor x background
    min_speed_rise: float = 100.0    # km/s, V_max(after SI) - V_min(before)
    ptot_factor: float = 2.0         # Ptot peak / background
    b_factor: float = 1.5            # B peak / background
    np_factor: float = 2.0           # Np peak / background
    pdyn_factor: float = 2.0         # Pdyn peak / background
    np_drop: float = 0.7             # mean Np in 6 h after SI < np_drop x Np peak
    t_rise: float = 1.3              # median T 6 h after SI / median T 6 h before
    min_duration_h: float = 2.75     # thesis shortest CIR
    max_duration_h: float = 82.1     # thesis longest CIR
    min_event_coverage: float = 0.6  # fraction of hours with V and B inside the event
    required: tuple = field(default_factory=lambda: (
        "hss", "speed_rise", "ptot_peak", "b_compression", "duration_ok", "coverage_ok"))


# ============================================================================
# SECTION 3: hourly() - hourly means (algorithm step a)
# ----------------------------------------------------------------------------
# What this section is for:
#   CIRs last about a day, so the detector works on hourly averages; this
#   also smooths out minute-scale fluctuations.
#
# How it works:
#   Takes V, Np, T, B and the pressures (computing Pdyn and Ptot if they
#   are missing), averages each hour, and sets an hour to NaN when fewer
#   than min_coverage x 60 minutes had data.
# ============================================================================

def hourly(df: pd.DataFrame, min_coverage: float = 0.5) -> pd.DataFrame:
    """Hourly means of the variables the detector needs (NaN if coverage is low)."""
    d = pd.DataFrame(index=df.index)
    for c in ["V_kms", "Np_cm3", "T_K", "B_nT"]:
        d[c] = df[c] if c in df else np.nan
    d["Pdyn_nPa"] = df["Pdyn_nPa"] if "Pdyn_nPa" in df else 1.6726e-6 * d["Np_cm3"] * d["V_kms"] ** 2
    if "Ptot_nPa" in df:
        d["Ptot_nPa"] = df["Ptot_nPa"]
    else:
        d["Ptot_nPa"] = (d["B_nT"] * 1e-9) ** 2 / (2 * MU0) * 1e9 + d["Np_cm3"] * 1e6 * KB * d["T_K"] * 1e9
    g = d.resample("1h")
    return g.mean().where(g.count() / 60.0 >= min_coverage)


# ============================================================================
# SECTION 4: _hss_onsets() - find high-speed streams (step b)
# ----------------------------------------------------------------------------
# What this section is for:
#   A CIR forms where a high-speed stream (HSS) runs into slower wind ahead
#   of it, so the detector first finds every HSS.
#
# How it works:
#   The hourly speed is smoothed with a 3-hour running mean. Walking through
#   time: a stream starts when the speed goes above v_hss (500 km/s) and ends
#   when it falls below v_hss_end (450 km/s). Two thresholds (hysteresis)
#   stop small wiggles around 500 km/s from starting and ending many streams.
#   A stream is kept only if it was above 500 km/s for at least
#   min_hss_hours (6) hours. Returns a list of (onset, end) times.
# ============================================================================

def _hss_onsets(v: pd.Series, s: CIRSettings) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(onset, end) of every high-speed stream, from the 3-h running-mean speed."""
    vs = v.rolling(3, center=True, min_periods=2).mean()
    streams, inside, t_on, n_above = [], False, None, 0
    for t, val in vs.items():
        if np.isnan(val):
            continue
        if not inside and val > s.v_hss:
            inside, t_on, n_above = True, t, 0
        if inside:
            n_above += val > s.v_hss
            if val < s.v_hss_end:
                if n_above >= s.min_hss_hours:
                    streams.append((t_on, t))
                inside = False
    if inside and n_above >= s.min_hss_hours:
        streams.append((t_on, vs.index[-1]))
    return streams


# ============================================================================
# SECTION 5: _edges() - CIR start and end (step d)
# ----------------------------------------------------------------------------
# What this section is for:
#   Finds the start and end of the compressed region around the
#   total-pressure peak.
#
# How it works:
#   Starting at the peak hour, it walks backwards and forwards while Ptot
#   stays above edge_factor (1.5) x the background (5-day running median).
#   Hours with no data do not stop the walk, so a short gap does not cut a
#   CIR in two, but gap hours at the very edges are trimmed off. Returns
#   (start, end), with end one hour after the last hour inside.
# ============================================================================

def _edges(ptot: pd.Series, bg: pd.Series, t_peak, lo, hi, factor):
    """Contiguous hours around t_peak with Ptot >= factor x background, inside [lo, hi]."""
    above = (ptot >= factor * bg) | ptot.isna()          # a short gap does not end the CIR
    seg = above.loc[lo:hi]
    i = seg.index.get_loc(t_peak)
    a = i
    while a > 0 and seg.iloc[a - 1]:
        a -= 1
    b = i
    while b < len(seg) - 1 and seg.iloc[b + 1]:
        b += 1
    # trim gap hours at the edges
    while a < i and np.isnan(ptot.loc[seg.index[a]]):
        a += 1
    while b > i and np.isnan(ptot.loc[seg.index[b]]):
        b -= 1
    return seg.index[a], seg.index[b] + pd.Timedelta("1h")


# ============================================================================
# SECTION 6: detect_cirs() - the full detector (steps c to f)
# ----------------------------------------------------------------------------
# What this section is for:
#   Puts everything together and returns one row per CIR candidate.
#
# How it works:
#   For each high-speed stream:
#     c. slow-wind minimum: the lowest speed in the 72 h before onset;
#        pressure peak: the highest Ptot between that minimum and 24 h after
#        onset.
#     d. edges around the peak (Section 5).
#     e. stream interface (SI): the hour with the steepest 3-hour rise of
#        log10(T) inside the CIR.
#     f. criteria: each test in CRITERIA is computed (speed rise, peaks
#        compared with background, density drop after the SI, temperature
#        rise, duration, data coverage) and stored as True/False.
#   Then n_criteria counts the passed tests, `accepted` is True when all
#   `required` tests pass, and overlapping candidates are reduced to the one
#   that passes more criteria.
# ============================================================================

def detect_cirs(df: pd.DataFrame, settings: CIRSettings | None = None,
                is_hourly: bool = False) -> pd.DataFrame:
    """Detect CIR candidates in cleaned OMNI data.

    ``df`` is a cleaned 1-min table (or hourly, with ``is_hourly=True``) with a
    UTC time index and at least V_kms, Np_cm3, T_K and B_nT. Returns one row per
    candidate with its times, peak values, a column per criterion, the number
    of criteria passed and ``accepted``.
    """
    s = settings or CIRSettings()
    h = df[HOURLY_VARS].copy() if is_hourly else hourly(df, s.min_coverage)
    win = f"{int(s.background_days * 24)}h"
    bg = h.rolling(win, center=True, min_periods=24).median()
    one = pd.Timedelta("1h")
    rows = []
    prev_end = h.index[0] - one
    for onset, hss_end in _hss_onsets(h["V_kms"], s):
        lo = max(onset - pd.Timedelta(hours=s.search_before_h), prev_end)
        before = h["V_kms"].loc[lo:onset]
        if before.notna().sum() == 0:
            prev_end = hss_end
            continue
        t_vmin = before.idxmin()
        hi = min(onset + pd.Timedelta(hours=s.search_after_h), hss_end)
        p = h["Ptot_nPa"].loc[t_vmin:hi]
        if p.notna().sum() == 0:
            prev_end = hss_end
            continue
        t_p = p.idxmax()
        start, end = _edges(h["Ptot_nPa"], bg["Ptot_nPa"], t_p,
                            max(t_vmin - pd.Timedelta("12h"), prev_end), hss_end, s.edge_factor)
        ev = h.loc[start:end - one]
        dlogT = np.log10(ev["T_K"]).diff(3)
        t_si = dlogT.idxmax() if dlogT.notna().any() else t_p
        t_np = ev["Np_cm3"].idxmax() if ev["Np_cm3"].notna().any() else t_si
        w6 = pd.Timedelta("6h")
        after6, before6 = h.loc[t_si:t_si + w6], h.loc[t_si - w6:t_si - one]
        v_min = h["V_kms"].loc[t_vmin]
        v_max = h["V_kms"].loc[t_si:hss_end].max()
        b_ref, n_ref, pd_ref, pt_ref = (bg[c].loc[t_p] for c in ["B_nT", "Np_cm3", "Pdyn_nPa", "Ptot_nPa"])
        np_peak = ev["Np_cm3"].max()
        dur = (end - start) / one
        cov = (ev["V_kms"].notna() & ev["B_nT"].notna()).mean() if len(ev) else 0.0
        t_ratio = after6["T_K"].median() / before6["T_K"].median()
        r = {
            "start_utc": start, "end_utc": end, "si_utc": t_si,
            "ptot_peak_utc": t_p, "hss_onset_utc": onset,
            "duration_h": dur,
            "v_min_kms": v_min, "v_max_kms": v_max,
            "np_peak_cm3": np_peak, "b_peak_nT": ev["B_nT"].max(),
            "pdyn_peak_nPa": ev["Pdyn_nPa"].max(), "ptot_peak_nPa": p.max(),
            "ptot_bg_nPa": pt_ref, "t_ratio": t_ratio, "coverage": cov,
            "hss": bool(v_max > s.v_hss),
            "speed_rise": bool(v_max - v_min >= s.min_speed_rise),
            "ptot_peak": bool(p.max() >= s.ptot_factor * pt_ref),
            "b_compression": bool(ev["B_nT"].max() >= s.b_factor * b_ref),
            "density_enhanced": bool(np_peak >= s.np_factor * n_ref),
            "pdyn_enhanced": bool(ev["Pdyn_nPa"].max() >= s.pdyn_factor * pd_ref),
            "density_peak_then_drop": bool(t_np <= t_si and
                                           after6["Np_cm3"].mean() < s.np_drop * np_peak),
            "temperature_rise": bool(t_ratio >= s.t_rise),
            "duration_ok": bool(s.min_duration_h <= dur <= s.max_duration_h),
            "coverage_ok": bool(cov >= s.min_event_coverage),
            "solar_source_checked": False,
        }
        rows.append(r)
        prev_end = max(end, onset)
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["start_utc", "end_utc", "si_utc", *CRITERIA, "n_criteria", "accepted"])
    out["n_criteria"] = out[CRITERIA].sum(axis=1)
    out["accepted"] = out[list(s.required)].all(axis=1)
    # one CIR per interval: drop candidates that overlap a better one
    out = out.sort_values("start_utc").reset_index(drop=True)
    keep = np.ones(len(out), bool)
    for i in range(1, len(out)):
        j = i - 1
        while j >= 0 and not keep[j]:
            j -= 1
        if j >= 0 and out.loc[i, "start_utc"] < out.loc[j, "end_utc"]:
            worse = i if out.loc[i, "n_criteria"] <= out.loc[j, "n_criteria"] else j
            keep[worse] = False
    return out[keep].reset_index(drop=True)
