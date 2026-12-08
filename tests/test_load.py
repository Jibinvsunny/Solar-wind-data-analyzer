import numpy as np
import pandas as pd

from swda.load import load_clean


def test_load_clean_reads_monthly_files(tmp_path):
    idx = pd.date_range("2008-03-01", periods=40 * 1440, freq="1min", tz="UTC", name="time_utc")
    df = pd.DataFrame({"V_kms": np.full(len(idx), 400.0), "B_nT": np.full(len(idx), 5.0),
                       "Np_cm3": np.full(len(idx), 5.0)}, index=idx).reset_index()
    for (y, m), part in df.groupby([df.time_utc.dt.year, df.time_utc.dt.month]):
        (tmp_path / str(y)).mkdir(exist_ok=True)
        part.to_csv(tmp_path / str(y) / f"omni_1min_clean_{y}_{m:02d}.csv.gz", index=False)
    out = load_clean(tmp_path, "2008-03-30", "2008-04-02")
    assert out.index[0] == pd.Timestamp("2008-03-30", tz="UTC")
    assert out.index[-1] == pd.Timestamp("2008-04-02 23:59", tz="UTC")
    assert {"V_kms", "B_nT", "Np_cm3"} <= set(out.columns)
    some = load_clean(tmp_path, "2008-03-30", "2008-03-31", columns=["V_kms"])
    assert list(some.columns) == ["V_kms"]
