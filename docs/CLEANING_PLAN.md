# Cleaning plan: OMNI 1-minute data, 1995–2026

This note describes how the pipeline turns raw OMNI 1-minute files into a
clean, documented dataset. It is the design that the code in `src/swda/`
follows. Thresholds below are defaults and can be changed in one place.

## Principle: never overwrite, always flag

The raw files are never edited. Each step writes a new level, and every value
carries a flag that says whether it was measured, filled or removed.

| Level | Content | Typical use |
|---|---|---|
| **L0 raw** | `OMNI_YYYY_RAW.lst` (24 columns) and `full/omni_minYYYY.asc` (46 columns), as downloaded | Reference only |
| **L1 clean** | Fill values → NaN, bad points flagged and removed, **no interpolation** | Event statistics, superposed epoch analysis |
| **L2 gap-filled** | L1 with short gaps filled; per-variable flags | Machine learning, spectra, complexity measures (with the mask) |

L1 and L2 are stored in one file: the 1-min output holds the L2 values plus
the flags, and `swda.clean.to_level1()` sets every flag-1 value back to NaN.
| **L3 resampled** | 5-min and 1-hour averages with a coverage fraction | Long-term and solar-cycle studies, comparison with OMNI2 hourly |

Flag values (one `<variable>_flag` column per variable, `int8`):

| Flag | Meaning |
|---|---|
| 0 | Measured, passed all checks |
| 1 | Filled by interpolation |
| 2 | Missing in the source (fill value) |
| 3 | Removed: outside physical limits or inconsistent |
| 4 | Removed: spike |

A second column per variable, `<variable>_removed` (`int8`), keeps the reason a value was removed: 0 never removed, 3 unphysical or inconsistent, 4 spike. When Step 5 fills the 1-minute hole a removed value left, the flag becomes 1 but `_removed` keeps 3 or 4, so the reason is never lost.

## Steps (run one year at a time)

### 1. Read and build a complete time grid
- UTC timestamp from year, day of year, hour, minute.
- One row for every minute of the year, so missing rows become explicit gaps.
- Duplicate timestamps removed; the current year stops at the last valid row.

### 2. Fill values → NaN
OMNI uses a different fill value per column (e.g. `9999.99` for B,
`99999.9` for V, `999.99` for Np, `9999999.` for T, `99.99` for flow
pressure, `99999` for AE/SYM-H). They are replaced column by column
(`swda.readers`), flag 2.

### 3. Physical limits and consistency (flag 3)
Limits are wide on purpose so that extreme but real events survive:

| Variable | Kept range |
|---|---|
| V | 150–2500 km/s |
| Np | 0.05–200 cm⁻³ |
| T | 10³–10⁷ K |
| \|B\| | 0–200 nT |

Consistency checks (the whole instrument group is removed for that minute):
the magnitude of the average field vector cannot exceed the average magnitude
\|B\| (+5 % + 0.5 nT for rounding); the speed must agree with
√(Vx² + Vy² + Vz²) (5 % + 10 km/s). A bad V or Np removes the whole plasma
minute; a bad \|B\| removes the whole IMF minute. Geomagnetic indices have wide
limits only (e.g. SYM-H −2000 to 500 nT). OMNI's flow pressure is compared with
2×10⁻⁶·Np·V² and mismatches are reported, not removed.

### 4. Spikes (flag 4)
Hampel filter on V, Np, T and \|B\| (Np, T, \|B\| in log space): rolling
15-min median and median absolute deviation (MAD); points more than 6 robust
sigmas (6 × 1.4826 × MAD) from the median, and more than a minimum deviation
(15 km/s for V, 25 % for Np and \|B\|, 50 % for T), are removed. A step change
such as a shock is not removed, because the median follows the step.
Geomagnetic indices are not spike-filtered: substorm spikes are real. Each year is padded with a
few hours of the neighbouring years so the window has no edge effects.

### 5. Gaps: fill only short ones (L2, flag 1)

| Gap length | Treatment |
|---|---|
| ≤ 5 min | Linear interpolation in time |
| 6–60 min | Left as NaN, listed as a medium gap |
| > 60 min | Left as NaN, listed as a long gap |

Rules:
- **No filling across a discontinuity.** The gap stays empty if, across it,
  V changes by more than 50 km/s, Np or \|B\| by more than 30 %, T by more
  than 50 %, a B component by more than 5 nT, SYM-H/ASY by more than 10 nT, or
  AE/AL/AU by more than 100 nT. Shocks and sheath onsets must not be smeared.
- Np and T are interpolated in log space (positive, log-normally distributed).
- Angles are never interpolated; By and Bz are filled and the angle recomputed.
- No forward-fill, no splines (overshoot).
- Geomagnetic indices (AE, AL, AU, SYM-H, ASY-H, PC(N)) follow the same 5-min rule.

### 6. Derived parameters
Recomputed from the cleaned values; each takes the worst flag of its inputs.

- Coupling: IMF clock angle, B_T = √(By² + Bz²), Ey = −V·Bz, Newell
  dΦ/dt = V^(4/3) B_T^(2/3) sin^(8/3)(θ/2), Akasofu ε.
- Plasma: thermal pressure, total pressure B²/2μ₀ + n k T, Alfvén speed,
  plasma beta, specific entropy T/n^(2/3).
- Magnetic cloud markers: expected temperature (Lopez & Freeman 1986) and
  T/T_exp.
- Turbulence and structure: 1-hour rolling standard deviation of Bz and
  \|B\|, B RMS from the full files, IMF sector (Parker spiral, from Bx and By).
- Time labels: Bartels and Carrington rotation numbers.

### 7. Resampling (L3)
5-min and 1-hour means, each with a coverage column. A mean is kept only if
at least 4 of 5 minutes, or 30 of 60 minutes, are real (flag 0) data.

### 8. Validation
- Before/after plots for the Halloween 2003, 17 March 2015 and May 2024 storms.
- Our 1-hour product compared with NASA's OMNI2 hourly data (expected r ≈ 0.99).
- Automated tests in `tests/`, run on every push.

## Outputs (per year, Parquet)

- `omni_1min_clean_YYYY.parquet`: time, all variables, `*_flag` columns, derived parameters.
- `gaps_YYYY.csv`: every gap with start, end, duration and variables affected.
- `quality_report_YYYY.md`: percentage of data kept after each step, per variable.
- `docs/data_dictionary.md`: every column with units and how it was computed.

## Why the full 46-column files are kept

The thesis `.lst` files keep 24 columns. The full NASA files add columns that
several analyses need:

| Extra columns | Needed for |
|---|---|
| Spacecraft IDs (IMF, plasma) | Knowing whether ACE, Wind or DSCOVR measured each value; checking jumps at spacecraft changes |
| Time shift and its RMS, phase-front normal RMS | Undoing the shift to the bow-shock nose when comparing with Parker Solar Probe, Solar Orbiter or L1 spacecraft data; judging shift quality |
| Vx, Vy, Vz (GSE) | Flow deflections at stream interfaces and in sheaths |
| By, Bz in GSE | Sector structure and comparisons with other spacecraft |
| RMS of \|B\| and of the B vector | Separating turbulent sheaths from smooth magnetic clouds |
| AU, SYM-D, ASY-D, PC(N) | Complete auroral and polar-cap activity description |
| Spacecraft and bow-shock nose positions | Propagation checks |

## Analyses this dataset is designed to support

- Geoeffectiveness of turbulent sheaths compared with coherent magnetic clouds.
- Coronal-hole high-speed streams and corotating interaction regions, 1995–2026.
- Radial evolution of solar-wind structures (Parker Solar Probe, Solar Orbiter, L1).
- Complexity and information-theory measures of magnetospheric indices.
- Machine-learning models of geomagnetic activity.
