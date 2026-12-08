import numpy as np
import pandas as pd

from swda.events import CIRSettings, detect_cirs, hourly
from swda.events.cir import CRITERIA
from swda.events.io import load_clean

T0 = pd.Timestamp("2008-03-06", tz="UTC")       # CIR leading edge in the synthetic data


def synthetic(days=12, cir=True, compress=True):
    """Slow wind, then a CIR (24 h) and a 3-day high-speed stream.

    Density peaks 8 h into the CIR and drops at the stream interface (12 h),
    where temperature jumps and the field peaks; speed rises 350 -> 650 km/s.
    """
    idx = pd.date_range("2008-03-01", periods=days * 1440, freq="1min", tz="UTC", name="time_utc")
    h = ((idx - T0) / pd.Timedelta("1h")).to_numpy()
    v = np.full(len(idx), 350.0)
    n = np.full(len(idx), 5.0)
    t = np.full(len(idx), 5e4)
    b = np.full(len(idx), 5.0)
    if cir:
        v = np.where(h >= 0, np.clip(350 + 300 * h / 24, 350, 650), v)
        v = np.where(h > 96, 380.0, v)                               # stream over after 4 days
        if compress:
            in_cir = (h >= 0) & (h < 24)
            n = np.where(in_cir, 5 + 20 * np.exp(-((h - 8) / 3) ** 2), n)
            n = np.where((h >= 12) & (h <= 96), np.minimum(n, 3.0), n)
            b = np.where(in_cir, 5 + 10 * np.exp(-((h - 12) / 5) ** 2), b)
        t = np.where((h >= 12) & (h <= 96), 3e5, t)
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "V_kms": v + rng.normal(0, 3, len(idx)), "Np_cm3": n * (1 + rng.normal(0, 0.02, len(idx))),
        "T_K": t, "B_nT": b + rng.normal(0, 0.2, len(idx)),
    }, index=idx)


def test_finds_the_synthetic_cir():
    ev = detect_cirs(synthetic())
    acc = ev[ev["accepted"]]
    assert len(acc) == 1
    e = acc.iloc[0]
    assert abs((e["start_utc"] - T0) / pd.Timedelta("1h")) <= 6
    assert abs((e["end_utc"] - (T0 + pd.Timedelta("24h"))) / pd.Timedelta("1h")) <= 8
    assert abs((e["si_utc"] - (T0 + pd.Timedelta("12h"))) / pd.Timedelta("1h")) <= 3
    assert e[CRITERIA].all()                    # every criterion passes on the ideal case
    assert e["v_max_kms"] > 600 and e["v_min_kms"] < 400
    assert not e["solar_source_checked"]        # coronal-hole check is not automated


def test_slow_wind_only_gives_nothing():
    assert detect_cirs(synthetic(cir=False)).empty


def test_speed_rise_without_compression_is_rejected():
    ev = detect_cirs(synthetic(compress=False))
    assert not ev["accepted"].any()
    assert not ev["b_compression"].any()


def test_thresholds_come_from_settings():
    assert detect_cirs(synthetic(), CIRSettings(v_hss=700.0)).empty


def test_hourly_needs_enough_minutes():
    df = synthetic(days=2, cir=False)
    df.iloc[60:100] = np.nan                     # second hour keeps only 20 of 60 minutes
    hr = hourly(df, min_coverage=0.5)
    assert np.isnan(hr["V_kms"].iloc[1]) and not np.isnan(hr["V_kms"].iloc[0])
    expected = (5e-9) ** 2 / (2 * 4e-7 * np.pi) * 1e9 + 5e6 * 1.380649e-23 * 5e4 * 1e9
    assert abs(hr["Ptot_nPa"].iloc[0] - expected) / expected < 0.05


def test_load_clean_reads_monthly_files(tmp_path):
    df = synthetic(days=40, cir=False).reset_index()
    for (y, m), part in df.groupby([df.time_utc.dt.year, df.time_utc.dt.month]):
        (tmp_path / str(y)).mkdir(exist_ok=True)
        part.to_csv(tmp_path / str(y) / f"omni_1min_clean_{y}_{m:02d}.csv.gz", index=False)
    out = load_clean(tmp_path, "2008-03-30", "2008-04-02")
    assert out.index[0] == pd.Timestamp("2008-03-30", tz="UTC")
    assert out.index[-1] == pd.Timestamp("2008-04-02 23:59", tz="UTC")
    assert {"V_kms", "B_nT"} <= set(out.columns)
