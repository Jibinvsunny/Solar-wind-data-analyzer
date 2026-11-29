# Solar Wind Data Analyzer

A Python pipeline that turns raw solar wind data into a clean, quality-checked dataset ready for statistical and machine-learning analysis.

> **Status:** early development (v0.1 in progress). The pipeline steps below are being built in this order.

## What it does

Give it a raw solar wind file (starting with NASA OMNI; ACE, WIND and DSCOVR later) and it will:

1. **Read** the file into a time-indexed table with clear column names and units.
2. **Replace fill values** (e.g. `9999.99`, `999.9`) with proper missing values.
3. **Flag bad data**: values outside physical limits and isolated spikes.
4. **Find gaps**, fill only short ones, and keep long ones marked as missing.
5. **Resample** to a common cadence (1 min, 5 min or 1 hour).
6. **Add derived parameters**: dynamic pressure, solar-wind electric field (Ey = -V·Bz), IMF clock angle, plasma beta, Alfvén Mach number and the Newell coupling function.
7. **Save** a cleaned file (CSV or Parquet) and a short quality report (how much data survived each step).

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

## Planned usage

```bash
swda clean data/raw/omni2_2015.dat --cadence 1h --out data/processed/omni2_2015_clean.csv
```

```python
from swda import pipeline

clean, report = pipeline.run("data/raw/omni2_2015.dat", cadence="1h")
print(report)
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
