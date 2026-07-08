"""Tests for the hardened TEC channel (floor, cuts, 5-min row mapping)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amsg.tec_scan import load_tec_csv, run_tec_scan  # noqa: E402

RNG = np.random.default_rng(7)
N_DAYS = 4
STATIONS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]


def synthetic_frame(sigma=0.4, level=5.0):
    idx = pd.date_range("2019-10-01", periods=N_DAYS * 288, freq="5min",
                        tz="UTC")
    data = {
        st: level + RNG.normal(0.0, sigma, len(idx)) for st in STATIONS
    }
    return pd.DataFrame(data, index=idx).rename_axis("Time")


def write_csv(frame, tmp_path, name="tec.csv"):
    path = tmp_path / name
    frame.reset_index().to_csv(path, index=False)
    return path


def test_quiet_noise_zero_events(tmp_path):
    path = write_csv(synthetic_frame(), tmp_path)
    _, result = run_tec_scan([path], output_path=tmp_path / "out.csv")
    assert len(result) == 0


def test_flat_bump_detected_and_survives(tmp_path):
    frame = synthetic_frame()
    start = pd.Timestamp("2019-10-03 12:00:00+00:00")
    window = (frame.index >= start) & (
        frame.index < start + pd.Timedelta(minutes=30)
    )
    frame.loc[window] += 3.0  # ~7.5 sigma against 0.4 TECU noise
    path = write_csv(frame, tmp_path)
    _, result = run_tec_scan([path], output_path=tmp_path / "out.csv")
    assert len(result) == 1
    ev = result.iloc[0]
    assert ev["direction"] == "up"
    assert bool(ev["survives_cuts"])
    assert not bool(ev["sign_structure_padded"])


def test_sigma_floor_suppresses_quiet_night_wiggle(tmp_path):
    # near-constant night: rolling sigma ~0.01 TECU, a 0.6 TECU wiggle
    # would be z ~60 without the floor; with the 0.15 floor it is z 4
    frame = synthetic_frame(sigma=0.01, level=1.5)
    start = pd.Timestamp("2019-10-03 02:00:00+00:00")
    window = (frame.index >= start) & (
        frame.index < start + pd.Timedelta(minutes=15)
    )
    frame.loc[window] += 0.6
    path = write_csv(frame, tmp_path)
    _, floored = run_tec_scan([path], output_path=tmp_path / "out1.csv")
    assert len(floored) == 0
    _, unfloored = run_tec_scan(
        [path], output_path=tmp_path / "out2.csv", sigma_floor=None
    )
    assert len(unfloored) >= 1


def test_sign_structure_cut_fires_on_opposite_station(tmp_path):
    frame = synthetic_frame()
    start = pd.Timestamp("2019-10-03 12:00:00+00:00")
    window = (frame.index >= start) & (
        frame.index < start + pd.Timedelta(minutes=30)
    )
    frame.loc[window, STATIONS[:7]] += 3.0
    frame.loc[window, "S8"] -= 3.0  # opposite at ~7.5 sigma
    path = write_csv(frame, tmp_path)
    _, result = run_tec_scan([path], output_path=tmp_path / "out.csv")
    assert len(result) == 1
    ev = result.iloc[0]
    assert bool(ev["cut_sign_structure"])
    assert ev["opposite_station"] == "S8"
    assert not bool(ev["survives_cuts"])


def test_boundary_structure_flagged_not_cut(tmp_path):
    # opposite station peaks just BEFORE the event window (boundary
    # structure): in-window it stays between the corroboration z and
    # the cut, the padded peak crosses the cut -> flag, no cut.
    # The 24-row IQR sigma is noisy (+-50%), so the test widens the
    # corridor with a high cut instead of relying on tight amplitudes.
    frame = synthetic_frame()
    start = pd.Timestamp("2019-10-03 12:00:00+00:00")
    window = (frame.index >= start) & (
        frame.index < start + pd.Timedelta(minutes=30)
    )
    frame.loc[window, STATIONS[:7]] += 6.0
    frame.loc[window, "S8"] -= 1.8  # z ~4-8: corroborated, below cut 15
    before = (frame.index >= start - pd.Timedelta(minutes=10)) & (
        frame.index < start
    )
    frame.loc[before, "S8"] -= 8.0  # z ~15-30 just outside: over cut 15
    path = write_csv(frame, tmp_path)
    _, result = run_tec_scan(
        [path], output_path=tmp_path / "out.csv",
        opposite_z=15.0, pad_corroboration_z=3.0,
    )
    assert len(result) == 1
    ev = result.iloc[0]
    assert not bool(ev["cut_sign_structure"])
    assert bool(ev["sign_structure_padded"])
    assert ev["opposite_padded_station"] == "S8"
    assert bool(ev["survives_cuts"])


def test_load_tec_csv_grids_and_scan_start(tmp_path):
    frame = synthetic_frame()
    # poke a hole: loader must re-grid to 5 min with NaN
    holey = frame.drop(frame.index[10:13])
    path = write_csv(holey, tmp_path)
    loaded = load_tec_csv(path)
    assert len(loaded) == len(frame)
    assert loaded.iloc[10].isna().all()
    _, result = run_tec_scan(
        [path], scan_start="2019-10-02", output_path=tmp_path / "out.csv"
    )
    assert len(result) == 0
