# Complete code in one notebook

[`swda_full_code.ipynb`](swda_full_code.ipynb) contains the complete code of the
pipeline in one notebook, in the order the data flow through it:

| Part | What it does | File in `src/swda/` |
|---|---|---|
| 1 | Reading raw OMNI files | `readers.py` |
| 2 | Cleaning: flags, limits, spikes, short gaps | `clean.py` |
| 3 | Derived parameters | `derived.py` |
| 4 | 5-minute and 1-hour averages | `resample.py` |
| 5 | Processing whole years and saving the results | `pipeline.py` |
| 6 | Loading cleaned files for any time range | `load.py` |
| 7 | The `swda` command-line tool | `cli.py` |
| 8 | Try it: a fake day with a spike, gaps and a shock; the 17 March 2015 storm | — |

Every section has a text cell explaining what it is for and how it works,
followed by its code. The notebook runs on its own (numpy, pandas,
matplotlib): run all cells from the top.

It is made from the package code by `python scripts/make_code_notebooks.py`
(rerun after any code change). The only difference from the `.py` files:
imports between the package's files are replaced by the names already defined
earlier in the notebook. The cells in Part 9 that use real data look for the
cleaned 1995-2026 files; change `DATA` there if yours are elsewhere.
