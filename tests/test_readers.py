import numpy as np
import pandas as pd

from swda.readers import COLUMN_NAMES, read_omni_lst

# Three real rows from OMNI_2008_RAW.lst (1 Jan 2008), in the fixed-width format.
SAMPLE = (
    "2008   1  0  0   1 999 100 999999    4.72   -1.13    3.89    2.42 99999.9 999.99 9999999. 99.99 999.99 999.99 999.9 99.9    36   -18   -17    14\n"
    "2008   1  0  1   1 999 100     60    4.72   -1.13    3.89    2.42 99999.9 999.99 9999999. 99.99 999.99 999.99 999.9 99.9    34   -16   -17    14\n"
    "2008   1  0  2  21   3  95    202    4.60   -0.77    4.06    1.96   356.5   6.54   65385.  1.66  -0.70   2.49   9.9  5.6    29   -12   -17    13\n"
)


def write_sample(tmp_path):
    f = tmp_path / "OMNI_2008_RAW.lst"
    f.write_text(SAMPLE)
    return f


def test_columns_and_time_index(tmp_path):
    df = read_omni_lst(write_sample(tmp_path))
    assert len(df) == 3
    assert df.index[0] == pd.Timestamp("2008-01-01 00:00", tz="UTC")
    assert df.index[2] == pd.Timestamp("2008-01-01 00:02", tz="UTC")
    assert "SYMH_nT" in df.columns and "n_imf" not in df.columns


def test_fill_values_become_nan(tmp_path):
    df = read_omni_lst(write_sample(tmp_path))
    assert np.isnan(df["V_kms"].iloc[0])
    assert np.isnan(df["T_K"].iloc[0])
    assert np.isnan(df["Pdyn_nPa"].iloc[1])
    assert df["V_kms"].iloc[2] == 356.5
    assert df["T_K"].iloc[2] == 65385.0
    assert df["SYMH_nT"].iloc[0] == -17


def test_keep_counts(tmp_path):
    df = read_omni_lst(write_sample(tmp_path), keep_counts=True)
    assert np.isnan(df["dt_obs_s"].iloc[0])
    assert df["dt_obs_s"].iloc[1] == 60
    assert len(COLUMN_NAMES) == 24
