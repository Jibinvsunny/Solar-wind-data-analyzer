# Changelog

## Unreleased

- Code documentation: every module lists its sections, and every section starts with a banner explaining what it is for and how it works (comments only, no change in behaviour). Jupyter walkthrough notebooks in `notebooks/` that show each section's code and run it on small examples.
- CIR detector v0 (`swda.events.cir`, `swda cir` command, `docs/CIR_DETECTOR.md`): thesis criteria plus stream-interface signatures, one pass/fail column per criterion; reader for cleaned files over any time range (`swda.events.io`); 7 new tests.

## v0.1.0 — 8 December 2026

First release: the OMNI 1-minute cleaning pipeline, 1995–2026.

### What it does

- **Download** NASA OMNI 1-min data (1995 onward) in OMNIWeb `.lst` format (24 columns) or NASA's full 46-column files (`scripts/get_omni_1min.py`).
- **Read** both formats into a time-indexed table with clear names and units; NASA fill values become missing values (`swda.readers`).
- **Clean** every measured variable with a quality flag (0 measured, 1 filled, 2 missing, 3 unphysical or inconsistent, 4 spike): physical limits, IMF and plasma consistency checks, Hampel spike filter that keeps shocks sharp, and interpolation of short gaps only, never across a jump (`swda.clean`).
- **Derive** 25 parameters from the cleaned values: dynamic, thermal, magnetic and total pressure, Ey and VBs, clock and cone angle, plasma beta, Alfvén speed and Mach number, Newell and Akasofu coupling, proton entropy, expected temperature, IMF variability, sector (`swda.derived`).
- **Resample** to 5-min and 1-hour averages with coverage fractions (`swda.resample`).
- **Run** whole years from the command line: `swda clean data/raw --start 1995 --end 2026 --out data/processed`. Each year gives the cleaned 1-min table, 5-min and hourly files, a gap catalogue and a quality report (`swda.pipeline`).

### Results

- All 32 years (16.8 million minutes) processed, about 55 s per year.
- Plasma speed measured in 61–87 % of minutes per year, 83–96 % after filling short gaps; spikes removed in 0.02–0.04 % of minutes per variable.
- Validation against NASA OMNI2 hourly data, 2008–2019 (~100,000 hours): r = 0.998 (V), 0.993 (|B|), 0.980 (Np), 0.963 (T), 0.953 (Bz) (`scripts/compare_with_omni2.py`).
- Storm figures: 17 March 2015, Halloween 2003, 10 May 2024 (`examples/plot_storm.py`).

### Tests

16 automated tests (readers, cleaning rules, derived parameters, command line), run on Python 3.10 and 3.12 by GitHub Actions on every push.
