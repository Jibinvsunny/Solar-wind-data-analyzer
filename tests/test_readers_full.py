import sys
from pathlib import Path

import numpy as np
import pandas as pd

from swda.readers import FULL_COLUMN_NAMES, read_omni_asc, read_omni_lst

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from get_omni_1min import convert_line  # noqa: E402

# Two rows in NASA's 46-column layout. The second is built from the real
# 2008-01-01 00:02 row used in test_readers.py, with illustrative values
# for the extra columns; the first has fill values in the plasma columns.
ASC = (
    "2008   1  0  1 71 99   1 999 100 999999 999999 99.99     60    4.72   -1.13    4.10    2.05    3.89    2.42"
    "    0.21    0.80 99999.9 99999.9 99999.9 99999.9 999.99 9999999. 99.99 999.99 999.99 999.9"
    "  230.11   40.20   -5.12   12.30    1.10    0.40    34   -16    18     2   -17     5    14   0.35 99.9\n"
    "2008   1  0  2 71 71  21   3  95   3840     12  0.05    202    4.60   -0.77    4.20    1.80    4.06    1.96"
    "    0.18    0.75   356.5  -355.9    10.2    -3.4   6.54   65385.  1.66  -0.70   2.49   9.9"
    "  230.11   40.20   -5.12   12.30    1.10    0.40    29   -12    17     2   -17     5    13   0.30  5.6\n"
)


def test_full_reader(tmp_path):
    f = tmp_path / "omni_min2008.asc"
    f.write_text(ASC)
    df = read_omni_asc(f)
    assert len(FULL_COLUMN_NAMES) == 46
    assert df.index[1] == pd.Timestamp("2008-01-01 00:02", tz="UTC")
    assert df["sc_imf"].iloc[0] == 71
    assert np.isnan(df["sc_plasma"].iloc[0])
    assert np.isnan(df["timeshift_s"].iloc[0]) and df["timeshift_s"].iloc[1] == 3840
    assert np.isnan(df["Vx_gse_kms"].iloc[0]) and df["Vx_gse_kms"].iloc[1] == -355.9
    assert df["AU_nT"].iloc[1] == 17 and df["PCN"].iloc[1] == 0.30
    assert np.isnan(df["Mms"].iloc[0]) and df["Mms"].iloc[1] == 5.6


def test_full_and_thesis_files_agree(tmp_path):
    """The 24-column .lst made from an .asc row must read back to the same values."""
    asc = tmp_path / "omni_min2008.asc"
    asc.write_text(ASC)
    lst = tmp_path / "OMNI_2008_RAW.lst"
    lst.write_text("".join(convert_line(line) + "\n" for line in ASC.splitlines()))
    full, thesis = read_omni_asc(asc), read_omni_lst(lst)
    pd.testing.assert_frame_equal(full[thesis.columns], thesis, check_dtype=False)
