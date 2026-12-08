"""Make notebooks/swda_full_code.ipynb: the complete swda code in one notebook.

The notebook holds the code of every module in src/swda, in pipeline order
(reading -> cleaning -> derived parameters -> averages -> yearly pipeline ->
loading cleaned files -> command line), split into the documented sections. Above
every code cell, a text (Markdown) cell gives that section's explanation
("What this section is for / How it works"), taken from the banner comment in
the .py file.

The notebook is self-contained: imports between swda modules are replaced by
the names defined earlier in the notebook (e.g. ``derived.add_all`` becomes
``add_all``), so it runs on its own with numpy and pandas. Apart from these
import lines, the code is the same as in the .py files.

The .py files stay the real code that the pipeline, the tests and the `swda`
command use. Rerun this script after any code change:

    python scripts/make_code_notebooks.py
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "swda"
OUT = ROOT / "notebooks" / "swda_full_code.ipynb"
DATA = r"H:\Data\MSC_THESIS\Research_Projects\Data\Cleaned_Data\OMNI_1min_1995_2026"

PARTS = [
    ("readers.py", "Reading raw OMNI files"),
    ("clean.py", "Cleaning: flags, limits, spikes, short gaps"),
    ("derived.py", "Derived parameters"),
    ("resample.py", "5-minute and 1-hour averages"),
    ("pipeline.py", "Processing whole years and saving the results"),
    ("load.py", "Loading cleaned files for any time range"),
    ("cli.py", "The `swda` command-line tool"),
]

# References to other swda modules -> plain names defined earlier in the notebook
QUALIFIED = [
    (r"\bderived\.", ""), (r"\bC\.", ""), (r"\bresample\.resample\(", "resample("),
    (r"\bpipeline\.run\(", "run("),
]


def is_rule(line: str, ch: str) -> bool:
    return line.startswith("# " + ch * 10)


def split_module(text: str):
    """(docstring, [(title, banner_lines, code_lines)]); the first title is None (imports)."""
    tree = ast.parse(text)
    doc = ast.get_docstring(tree, clean=False) or ""
    lines = text.splitlines()[tree.body[0].end_lineno if doc else 0:]
    parts, title, banner, code, i = [], None, [], [], 0
    while i < len(lines):
        l = lines[i]
        if is_rule(l, "=") and i + 2 < len(lines) and is_rule(lines[i + 2], "-"):
            parts.append((title, banner, code))
            title, banner, j = lines[i + 1][2:].strip(), [], i + 3
            while j < len(lines) and not is_rule(lines[j], "="):
                banner.append(lines[j][2:] if lines[j].startswith("# ") else lines[j][1:])
                j += 1
            code, i = [], j + 1
            continue
        code.append(l)
        i += 1
    parts.append((title, banner, code))
    return doc, parts


def banner_to_markdown(heading: str, banner: list[str]) -> str:
    out, para, block = [heading, ""], [], []

    def flush():
        if para:
            out.extend([" ".join(para), ""]); para.clear()
        if block:
            out.extend(["```text", *block, "```", ""]); block.clear()

    for raw in banner:
        line = raw[2:] if raw.startswith("  ") else raw
        if raw.strip() in ("", "#"):
            flush()
        elif raw.endswith(":") and not raw.startswith(" "):
            flush(); out.extend([f"**{raw[:-1]}**", ""])
        elif line.startswith(" ") or re.match(r"^(\d+\.|[a-f]\.|-)\s", line) or "  " in line.strip():
            if para:
                out.extend([" ".join(para), ""]); para.clear()
            block.append(line)
        elif block:
            block.append(line)
        else:
            para.append(line.strip())
    flush()
    return "\n".join(out).rstrip()


def localize(code: str) -> str:
    """Drop imports of other swda modules and the script entry point; unqualify names."""
    keep, skip_main = [], False
    for l in code.split("\n"):
        s = l.strip()
        if s.startswith(("from swda", "import swda")):
            if s.startswith("from swda import __version__"):
                keep.append(l.replace("from swda import __version__", '__version__ = "0.1.0"'))
            continue
        if s.startswith('if __name__ == "__main__":'):
            skip_main = True
            continue
        if skip_main and l.startswith("    "):
            continue
        skip_main = False
        keep.append(l)
    code = "\n".join(keep)
    for pat, rep in QUALIFIED:
        code = re.sub(pat, rep, code)
    return code


def trim(code: list[str]) -> str:
    while code and not code[0].strip():
        code = code[1:]
    while code and not code[-1].strip():
        code = code[:-1]
    return "\n".join(code)


def imports_of(code: str) -> list[str]:
    return [l for l in code.split("\n") if l.startswith(("import ", "from ")) and "swda" not in l
            and "__future__" not in l]


INTRO = f"""# Solar Wind Data Analyzer (`swda`): complete code in one notebook

**Author:** Jibin V. Sunny · repository: https://github.com/Jibinvsunny/Solar-wind-data-analyzer

This notebook contains the **complete code** of the OMNI 1-minute solar-wind cleaning pipeline (1995–2026), in the order the data flow through it:

| Part | What it does | File in `src/swda/` |
|---|---|---|
""" + "\n".join(f"| {i} | {t} | `{f}` |" for i, (f, t) in enumerate(PARTS, 1)) + f"""
| {len(PARTS) + 1} | **Try it**: a fake day with a spike, gaps and a shock; the real 17 March 2015 storm | — |

Every part starts with a description of its file. Every section has a text cell explaining **what it is for** and **how it works**, followed by the section's code.

**How to use it**
* Run the cells from top to bottom with **Shift + Enter** (or *Run → Run All Cells*). Running Parts 1–{len(PARTS)} only defines the functions and settings; Part {len(PARTS) + 1} uses them.
* Event detection (CIRs, sheaths, magnetic clouds) is a separate project with its own repository; it reads the cleaned files made here.
* The notebook runs on its own: it needs only numpy, pandas and matplotlib (all included in Anaconda).
* The same code is also in the Python package `src/swda/` (used by the `swda clean` command, the tests and the other research projects). This notebook is made from it by `scripts/make_code_notebooks.py`, with one difference: imports between the package's files are replaced by the names already defined above in the notebook.
"""


def build() -> dict:
    cells: list[tuple[str, str]] = [("markdown", INTRO)]
    all_imports: list[str] = []
    body: list[tuple[str, str]] = []
    for n, (rel, title) in enumerate(PARTS, 1):
        doc, parts = split_module((SRC / rel).read_text(encoding="utf-8"))
        body.append(("markdown", f"# Part {n}: {title}\n\n*File: `src/swda/{rel}`*\n\n```text\n{doc.strip()}\n```"))
        k = 0
        for t, banner, code in parts:
            text = trim(code)
            if t is None:                                   # the file's imports: collected at the top
                all_imports += imports_of(text)
                rest = "\n".join(l for l in text.split("\n")
                                 if not l.startswith(("import ", "from ")))
                rest = localize(rest).strip()
                if rest:
                    body.append(("code", rest))
                continue
            k += 1
            body.append(("markdown", banner_to_markdown(f"## {n}.{k} {t}", banner)))
            text = localize(text).strip()
            if text:
                body.append(("code", text))
    seen = []
    for l in all_imports:
        if l not in seen:
            seen.append(l)
    cells.append(("markdown", "# Libraries used\n\nPython's standard library plus numpy and pandas."))
    cells.append(("code", "from __future__ import annotations\n\n" + "\n".join(sorted(seen))))
    cells += body
    cells += try_it()
    return {"cells": [_cell(k, t, i) for i, (k, t) in enumerate(cells)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def try_it() -> list[tuple[str, str]]:
    n = len(PARTS) + 1
    return [
        ("markdown", f"""# Part {n}: Try it

## {n}.1 A fake day with every problem the real data have

Two hours of 1-minute data with an impossible speed (3000 km/s), a density spike, a 3-minute gap (will be filled), a 12-minute gap (too long to fill), a 2-minute gap right before a shock (must **not** be filled, because the speed jumps from 400 to 600 km/s) and 4 minutes with no row at all."""),
        ("code", """import matplotlib.pyplot as plt

n = 120
idx = pd.date_range("2015-03-17 04:00", periods=n, freq="1min", tz="UTC", name="time_utc")
rng = np.random.default_rng(0)
i = np.arange(n)
shock = 80                                                # a shock at 05:20
raw = pd.DataFrame({
    "B_nT": np.where(i < shock, 8.0, 20.0) + rng.normal(0, .2, n),
    "Bx_nT": -3.0, "By_gse_nT": 4.0, "Bz_gse_nT": -2.0, "By_gsm_nT": 4.2,
    "Bz_gsm_nT": np.where(i < shock, -1.5, -12.0),
    "V_kms": np.where(i < shock, 400.0, 600.0) + rng.normal(0, 3, n),
    "Np_cm3": np.where(i < shock, 5.0, 18.0) * (1 + rng.normal(0, .02, n)),
    "T_K": np.where(i < shock, 8e4, 4e5), "SYMH_nT": -10.0,
}, index=idx)
raw.loc[raw.index[20], "V_kms"] = 3000.0                  # impossible speed
raw.loc[raw.index[40], "Np_cm3"] = 40.0                   # spike
raw.iloc[50:53, raw.columns.get_loc("V_kms")] = np.nan    # 3-min gap
raw.iloc[60:72, raw.columns.get_loc("V_kms")] = np.nan    # 12-min gap
raw.iloc[78:80, raw.columns.get_loc("V_kms")] = np.nan    # 2-min gap before the shock
raw = raw.drop(index=raw.index[100:104])                  # 4 minutes with no row

cleaned = clean(raw)                                      # Part 2: the whole cleaning
full = add_all(cleaned)                                   # Part 3: derived parameters

f, why = cleaned["V_kms_flag"], cleaned["V_kms_removed"]
print("Rows: raw", len(raw), "-> cleaned", len(cleaned), "(one per minute)\\n")
print("                              final flag   removed (reason kept)")
print("Impossible speed 04:20      ", int(f.iloc[20]), "(filled)    ", int(why.iloc[20]), "(3 = unphysical)")
print("Density spike 04:40         ", int(cleaned["Np_cm3_flag"].iloc[40]), "(filled)    ",
      int(cleaned["Np_cm3_removed"].iloc[40]), "(4 = spike)")
print("3-min gap 04:50-04:52       ", f.iloc[50:53].astype(int).tolist(), "  (filled, nothing removed)")
print("12-min gap 05:00-05:11      ", sorted(map(int, f.iloc[60:72].unique())), "        (too long: stays missing)")
print("Gap before shock 05:18-19   ", f.iloc[78:80].astype(int).tolist(), "     (not filled across the 400->600 km/s jump)")
print("\\nSpeed values removed as spikes:", int((why == SPIKE).sum()), "(the shock itself is kept)")"""),
        ("code", """colors = {GOOD: "tab:blue", INTERPOLATED: "tab:green", UNPHYSICAL: "tab:red", SPIKE: "tab:orange"}
names = {GOOD: "measured", INTERPOLATED: "filled (flag 1)", UNPHYSICAL: "removed: unphysical (3)", SPIKE: "removed: spike (4)"}
before = init_flags(complete_grid(raw))
fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
for a, col in zip(ax, ["V_kms", "Np_cm3"]):
    a.plot(raw.index, raw[col], color="lightgray", lw=4, label="raw")
    for flag, c in colors.items():
        m = (cleaned[f"{col}_removed"] == flag) if flag in (UNPHYSICAL, SPIKE) else (cleaned[f"{col}_flag"] == flag)
        y = cleaned[col][m] if flag in (GOOD, INTERPOLATED) else before[col][m]
        a.scatter(cleaned.index[m], y, s=12, color=c, label=names[flag])
    a.set_ylabel(col)
ax[0].set_ylim(300, 700); ax[1].set_yscale("log")
ax[2].plot(full.index, full["Ey_calc_mVm"]); ax[2].set_ylabel("Ey (mV/m)")
ax[0].legend(fontsize=8, loc="upper left"); ax[2].set_xlabel("UTC")
plt.tight_layout(); plt.show()"""),
        ("markdown", f"""## {n}.2 Hourly averages from measured data only"""),
        ("code", """hourly_means = resample(full, "1h")
hourly_means[["V_kms", "B_nT", "Bz_gsm_nT", "Ey_calc_mVm", "clock_angle_deg", "cov_plasma", "cov_imf"]].round(2)"""),
        ("markdown", f"""## {n}.3 Your real cleaned data: the 17 March 2015 storm

The full 1995–2026 run wrote the cleaned files to the folder below (sub-folders `1min\\YYYY\\`, `5min\\`, `1h\\`, `reports\\`). If your files are somewhere else, change `DATA`."""),
        ("code", f"""DATA = Path(r"{DATA}")
if (DATA / "1min").exists():
    storm = load_clean(DATA / "1min", "2015-03-16", "2015-03-18",
                       columns=["time_utc", "B_nT", "Bz_gsm_nT", "V_kms", "Np_cm3", "SYMH_nT"])
    fig, ax = plt.subplots(5, 1, figsize=(10, 9), sharex=True)
    for a, (c, lab) in zip(ax, [("B_nT", "|B| (nT)"), ("Bz_gsm_nT", "Bz GSM (nT)"), ("V_kms", "V (km/s)"),
                                ("Np_cm3", "Np (cm$^{{-3}}$)"), ("SYMH_nT", "SYM-H (nT)")]):
        a.plot(storm.index, storm[c], lw=0.7); a.set_ylabel(lab)
    ax[0].set_title("Cleaned OMNI 1-min data, 16-18 March 2015")
    plt.tight_layout(); plt.show()
    print("SYM-H minimum:", storm["SYMH_nT"].min(), "nT at", storm["SYMH_nT"].idxmin())
else:
    print("Cleaned data not found at", DATA, "- change DATA above.")"""),
    ]


def _cell(kind: str, text: str, n: int) -> dict:
    lines = [l + "\n" for l in text.split("\n")]
    lines[-1] = lines[-1].rstrip("\n")
    c = {"cell_type": "markdown" if kind == "markdown" else "code", "id": f"c{n:03d}",
         "metadata": {}, "source": lines}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("written", OUT.relative_to(ROOT))
