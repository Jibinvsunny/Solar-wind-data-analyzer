# CIR detector v0

`swda.events.detect_cirs` finds corotating interaction regions (CIRs) in the
cleaned OMNI 1-min data. It is the first part of an automatic CIR / sheath /
magnetic-cloud catalogue for 1995–2026, checked against a hand-made catalogue
of 290 CIRs (2008–2019; Sunny, MSc thesis, IIT Indore 2022; Hajra & Sunny 2022,
*Sol. Phys.* 297:30).

## Criteria

| Column | Criterion (default threshold) | Source |
|---|---|---|
| `hss` | speed after the stream interface exceeds 500 km/s | thesis |
| `b_compression` | IMF magnitude peak ≥ 1.5 × background | thesis (enhanced B0) |
| `density_enhanced` | density peak ≥ 2 × background | thesis (enhanced Nsw) |
| `pdyn_enhanced` | ram-pressure peak ≥ 2 × background | thesis (enhanced Psw) |
| `duration_ok` | 2.75–82.1 h | thesis (range of the 290 CIRs) |
| `speed_rise` | V_max after the SI − V_min before ≥ 100 km/s | stream-interface signature |
| `ptot_peak` | total pressure (B²/2μ0 + NkT) peak ≥ 2 × background | stream-interface signature |
| `density_peak_then_drop` | density peaks before the SI, 6-h mean after it < 0.7 × peak | stream-interface signature |
| `temperature_rise` | median T in 6 h after the SI ≥ 1.3 × median T in 6 h before | stream-interface signature |
| `coverage_ok` | V and B present in ≥ 60 % of the event hours | data quality |

Background = 5-day running median. An event is `accepted` when `hss`,
`speed_rise`, `ptot_peak`, `b_compression`, `duration_ok` and `coverage_ok`
pass; the other four are reported for each event (`n_criteria` counts all ten).
All thresholds are in `CIRSettings`.

The thesis also confirmed each high-speed stream with a coronal hole in SDO/AIA
193 Å images 2–3 days earlier. That step is not automated yet
(`solar_source_checked` is always False).

## How it works

1. Hourly means from the 1-min data (an hour needs ≥ 50 % of its minutes).
2. High-speed streams: 3-h running-mean speed above 500 km/s for ≥ 6 h (ends below 450 km/s).
3. For each stream: slow-wind speed minimum in the 72 h before onset, then the
   total-pressure peak between that minimum and 24 h after onset.
4. CIR edges: the contiguous hours around the peak with total pressure ≥ 1.5 × background.
5. Stream interface: steepest 3-h temperature rise inside the CIR.
6. Overlapping candidates: the one passing more criteria is kept.

## Use

```bash
swda cir data/processed --start 2008-01-01 --end 2019-12-31 --out cirs_2008_2019.csv
```

```python
from swda.events import detect_cirs, CIRSettings
from swda.events.io import load_clean

df = load_clean("data/processed", "2008-01-01", "2008-12-31")
cirs = detect_cirs(df)                                  # all candidates, with criteria columns
strict = detect_cirs(df, CIRSettings(b_factor=2.0))     # change a threshold
```

![CIR of 8-9 March 2008](figures/cir_2008_03_08.png)

8–9 March 2008: the detector gives 08:00 UT on 8 March to 13:00 UT on 9 March;
the hand-picked interval in the thesis text is 06:56 UT to 12:54 UT
(`examples/plot_cir_event.py`).

## Status

v0, 8 December 2026. Next: compare with the 290 thesis CIRs (hits, misses,
extra events) and tune the thresholds; then sheath and magnetic-cloud
detectors, and removal of CIR candidates that overlap ICMEs.
