# Code walkthrough notebooks

Jupyter notebooks that explain the `swda` code section by section. Each one
explains a part of the code in words, shows its real source (read from
`src/swda/`, so it is always up to date) and runs it on a small example with
a plot.

| Notebook | Code it explains |
|---|---|
| `00_START_HERE.ipynb` | map of the package, quality flags, how to read any section |
| `01_reading_and_cleaning.ipynb` | `readers.py`, `clean.py` (Steps 1-5) |
| `02_derived_and_resampling.ipynb` | `derived.py`, `resample.py` |
| `03_pipeline_and_real_data.ipynb` | `pipeline.py`, `cli.py`, plus a look at the real cleaned data |
| `04_cir_detector.ipynb` | `events/cir.py`, `events/io.py` |

Open them from the repository folder:

```bash
cd Solar-wind-data-analyzer
jupyter notebook notebooks/00_START_HERE.ipynb
```

The notebooks import the package from `../src`, so nothing has to be
installed. They need numpy, pandas and matplotlib (all in Anaconda). The
cells about real data look for the cleaned 1995-2026 files; change the
`DATA` path at the top of those cells if your files are elsewhere.
