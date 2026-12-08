import numpy as np
import pandas as pd

from swda import clean as C
from swda import derived, resample


def frame(n=120, **cols):
    idx = pd.date_range("2015-03-17", periods=n, freq="1min", tz="UTC", name="time_utc")
    base = {
        "B_nT": np.full(n, 8.0), "Bx_nT": np.full(n, -3.0),
        "By_gse_nT": np.full(n, 4.0), "Bz_gse_nT": np.full(n, -2.0),
        "By_gsm_nT": np.full(n, 4.2), "Bz_gsm_nT": np.full(n, -1.5),
        "V_kms": np.full(n, 400.0), "Np_cm3": np.full(n, 5.0), "T_K": np.full(n, 8e4),
        "SYMH_nT": np.full(n, -10.0),
    }
    base.update(cols)
    return pd.DataFrame(base, index=idx)


def test_grid_adds_missing_minutes_and_flags_them():
    df = frame().drop(index=frame().index[10:13])
    out = C.init_flags(C.complete_grid(df))
    assert len(out) == 120
    assert (out["V_kms_flag"].iloc[10:13] == C.MISSING).all()
    assert out["V_kms"].iloc[10:13].isna().all()


def test_unphysical_speed_removes_whole_plasma_minute():
    v = np.full(120, 400.0); v[50] = 5000.0
    out = C.flag_limits(C.init_flags(frame(V_kms=v)))
    assert out["V_kms_flag"].iloc[50] == C.UNPHYSICAL
    assert np.isnan(out["Np_cm3"].iloc[50]) and out["Np_cm3_flag"].iloc[50] == C.UNPHYSICAL


def test_inconsistent_imf_vector_is_removed():
    b = np.full(120, 8.0); b[30] = 2.0          # |<B>| = 5.2 nT > <|B|> = 2 nT: impossible
    out = C.flag_limits(C.init_flags(frame(B_nT=b)))
    assert out["Bz_gsm_nT_flag"].iloc[30] == C.UNPHYSICAL


def test_spike_removed_but_step_kept():
    n = np.full(120, 5.0); n[40] = 40.0          # isolated spike
    v = np.where(np.arange(120) < 80, 400.0, 550.0)   # shock-like step
    out = C.flag_spikes(C.init_flags(frame(Np_cm3=n, V_kms=v)))
    assert out["Np_cm3_flag"].iloc[40] == C.SPIKE
    assert (out["V_kms_flag"] == C.GOOD).all()


def test_short_gap_filled_long_gap_and_jump_kept():
    v = np.full(120, 400.0)
    v[10:13] = np.nan                            # 3-min gap: filled
    v[30:40] = np.nan                            # 10-min gap: kept
    v[60:62] = np.nan; v[62:] = 520.0            # 2-min gap across a jump: kept
    out = C.clean(frame(V_kms=v))
    assert (out["V_kms_flag"].iloc[10:13] == C.INTERPOLATED).all()
    assert out["V_kms"].iloc[10:13].notna().all()
    assert out["V_kms"].iloc[30:40].isna().all()
    assert out["V_kms"].iloc[60:62].isna().all()
    l1 = C.to_level1(out)
    assert l1["V_kms"].iloc[10:13].isna().all()


def test_log_interpolation_for_density():
    n = np.full(120, 5.0); n[20] = np.nan; n[21:] = 6.0
    out = C.clean(frame(Np_cm3=n))
    assert np.isclose(out["Np_cm3"].iloc[20], np.sqrt(5.0 * 6.0))


def test_derived_values():
    d = derived.add_all(frame())
    row = d.iloc[0]
    assert np.isclose(row["Pdyn_calc_nPa"], 2e-6 * 5 * 400**2)
    assert np.isclose(row["Ey_calc_mVm"], 0.6)
    assert 0 <= row["clock_angle_deg"] < 360
    assert np.isclose(row["Texp_K"], (0.031 * 400 - 5.1) ** 2 * 1e3)
    assert row["sector"] == 1.0                  # Bx < 0, By > 0: away
    assert np.isclose(row["VA_kms"], 21.8 * 8 / np.sqrt(5), rtol=0.01)


def test_hourly_needs_enough_measured_minutes():
    v = np.full(120, 400.0); v[60:100] = np.nan   # second hour only 20/60 measured
    cl = derived.add_all(C.clean(frame(V_kms=v)))
    h = resample.resample(cl, "1h")
    assert np.isclose(h["V_kms"].iloc[0], 400.0)
    assert np.isnan(h["V_kms"].iloc[1])
    assert np.isclose(h["cov_plasma"].iloc[1], 20 / 60, atol=1e-3)


def test_removal_reason_survives_gap_filling():
    n = np.full(120, 5.0); n[40] = 40.0          # spike, removed, then its 1-min hole is filled
    v = np.full(120, 400.0); v[20] = 5000.0      # unphysical speed, removed, then filled
    out = C.clean(frame(Np_cm3=n, V_kms=v))
    assert out["Np_cm3_flag"].iloc[40] == C.INTERPOLATED
    assert out["Np_cm3_removed"].iloc[40] == C.SPIKE
    assert out["V_kms_flag"].iloc[20] == C.INTERPOLATED
    assert out["V_kms_removed"].iloc[20] == C.UNPHYSICAL
    assert out["Np_cm3_removed"].iloc[20] == C.UNPHYSICAL       # the whole plasma minute
    assert (out["B_nT_removed"] == 0).all()                    # nothing removed from the field
    assert "Np_cm3_removed" not in resample.resample(derived.add_all(out), "1h")
