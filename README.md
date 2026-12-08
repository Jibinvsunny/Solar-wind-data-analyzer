# Solar Wind Data Analyzer

A Python pipeline that turns raw solar wind data into a clean, quality-checked dataset ready for statistical and machine-learning analysis.

> **Status:** v0.1.0 (8 Dec 2026) — the OMNI 1-min cleaning pipeline works end to end (1995–2026). See [CHANGELOG.md](CHANGELOG.md).

## What it does

Give it a raw solar wind file (starting with NASA OMNI; ACE, WIND and DSCOVR later) and it will:

1. **Read** the file into a time-indexed table with clear column names and units.
2. **Replace fill values** (e.g. `9999.99`, `999.9`) with proper missing values.
3. **Flag bad data**: values outside physical limits and isolated spikes.
4. **Find gaps**, fill only short ones, and keep long ones marked as missing.
5. **Resample** to a common cadence (1 min, 5 min or 1 hour).
6. **Add derived parameters**: dynamic pressure, solar-wind electric field (Ey = -V·Bz), IMF clock angle, plasma beta, Alfvén Mach number and the Newell coupling function.
7. **Save** a cleaned file (CSV or Parquet) and a short quality report (how much data survived each step).

![Cleaning steps and plasma-speed coverage per year](docs/figures/pipeline_overview.png)

*Top: the cleaning steps. Bottom: share of minutes with plasma speed each year, measured (dark) and after filling short gaps (light). Made with `examples/plot_pipeline_overview.py` from `quality_summary.csv`.*

## Getting the data

`scripts/get_omni_1min.py` downloads NASA's OMNI 1-minute files (1995 onward) and keeps 24 columns: IMF, plasma, derived parameters, AE/AL and SYM-H/ASY-H. It writes them in the same fixed-width format as an OMNIWeb "Create file" request (`OMNI_YYYY_RAW.lst`). Years you already have are skipped.

```bash
cd scripts
python get_omni_1min.py --check 2008 --out ../data/raw      # compare with a year you already have
python get_omni_1min.py --start 1995 --end 2026 --out ../data/raw
python get_omni_1min.py --start 1995 --end 2026 --out ../data/raw --full   # also keep all 46 NASA columns
```

With `--full`, NASA's complete files are kept in `data/raw/full/` (spacecraft IDs, time shift to the bow-shock nose, Vx/Vy/Vz, B in GSE, B RMS, AU, PC(N)); read them with `swda.readers.read_omni_asc()`.

How the data are cleaned, flagged and gap-filled is described in [docs/CLEANING_PLAN.md](docs/CLEANING_PLAN.md).

## Usage

```bash
pip install -e .            # add [parquet] for Parquet output
swda clean data/raw --start 1995 --end 2026 --out data/processed
```

```python
from swda import pipeline
from swda.clean import to_level1

q = pipeline.process_year("data/raw", 2015, "data/processed")   # one year
```

For each year this writes the cleaned 1-min table (values + a `*_flag` column per variable + derived parameters), 5-min and 1-hour averages with coverage fractions, a gap catalogue and a quality report. `to_level1()` turns the 1-min table back into measured-only data. Method details: [docs/CLEANING_PLAN.md](docs/CLEANING_PLAN.md).

## Reading the code

Every module starts with a short description and a list of its sections, and
every section starts with a banner that says **what it is for** and **how it
works**. The notebooks in [`notebooks/`](notebooks/) walk through the code
section by section with small runnable examples (start with
`notebooks/00_START_HERE.ipynb`).

## Results on OMNI 1-min, 1995–2026

All 32 years (16.8 million minutes) run in about 55 s per year. Plasma speed is measured in 61–87 % of minutes per year (lower in recent years, when Wind plasma alternates with missing minutes); after filling only short gaps it is available in 83–96 % of minutes (2026: data up to NASA's latest update). Spikes removed: 0.02–0.04 % of minutes per variable.

Hourly averages from the pipeline agree with NASA's independently built OMNI2 hourly data (2008–2019, ~100,000 hours): correlation 0.998 for V, 0.993 for |B|, 0.980 for Np, 0.953 for Bz (`scripts/compare_with_omni2.py`).

![17 March 2015 storm](docs/figures/storm_2015_03_17.png)

The 17 March 2015 storm after cleaning: blue dots are interpolated minutes; the shock at 04:45 UT stays sharp because gaps across it are never filled. More: [Halloween 2003](docs/figures/storm_2003_10_halloween.png), [May 2024](docs/figures/storm_2024_05_10.png) (`examples/plot_storm.py`).

## Event detection (in development)

`swda cir` finds corotating interaction regions (CIRs) in the cleaned data, using the criteria of a hand-made catalogue of 290 CIRs (2008–2019) plus standard stream-interface signatures. Each event lists which criteria it passes. Details: [docs/CIR_DETECTOR.md](docs/CIR_DETECTOR.md). Sheath and magnetic-cloud detectors will follow.

```bash
swda cir data/processed --start 2008-01-01 --end 2019-12-31 --out cirs_2008_2019.csv
```

## Project layout

```
src/swda/        the package (reading, cleaning, quality checks, derived parameters)
tests/           automated tests
examples/        notebooks showing the pipeline on real storms
scripts/         data download helpers
data/raw/        your downloaded data (not uploaded to GitHub)
data/processed/  cleaned output (not uploaded to GitHub)
docs/            notes on data formats and methods
```

## Data sources

- OMNI hourly and 1-min data: NASA Space Physics Data Facility, <https://omniweb.gsfc.nasa.gov/>

Please acknowledge the OMNI data providers when you use their data in publications.

## Author

**Jibin V. Sunny** ([ORCID](https://orcid.org/0000-0002-1766-0801) · [Google Scholar](https://scholar.google.com/citations?user=L2yxX8AAAAAJ&hl=en) · [LinkedIn](https://www.linkedin.com/in/jibin-v-sunny-b0a897314)), space weather and heliophysics researcher (MSc, IIT Indore). Research on corotating interaction regions, interplanetary sheaths and their geomagnetic effects.

## License

MIT, see [LICENSE](LICENSE).
