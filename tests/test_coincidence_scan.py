import numpy as np
import pandas as pd

from amsg.coincidence_scan import load_station_csv, scan_coincidences


def _quiet_frame(n_stations=8, minutes=3 * 24 * 60, seed=7):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2019-10-05T00:00:00Z", periods=minutes, freq="1min")
    data = {
        f"ST{i:02d}": 100.0 + rng.normal(0.0, 1.0, minutes) for i in range(n_stations)
    }
    return pd.DataFrame(data, index=index)


def test_quiet_noise_produces_no_events():
    frame = _quiet_frame()
    result = scan_coincidences(frame, z_threshold=3.5, min_stations=4)
    assert len(result) == 0


def test_injected_global_transient_is_detected():
    frame = _quiet_frame()
    onset = "2019-10-06T12:00:00Z"
    idx = frame.index.get_loc(pd.Timestamp(onset))
    frame.iloc[idx : idx + 30] += 5.0  # ~5 sigma bump on every station
    result = scan_coincidences(frame, z_threshold=3.0, min_stations=4)
    assert len(result) >= 1
    top = result.iloc[0]
    assert top["direction"] == "up"
    assert top["peak_stations"] >= 4
    start = pd.Timestamp(top["event_start"])
    assert abs((start - pd.Timestamp(onset)).total_seconds()) <= 3600


def test_single_station_glitch_is_ignored():
    frame = _quiet_frame()
    idx = frame.index.get_loc(pd.Timestamp("2019-10-06T12:00:00Z"))
    frame.iloc[idx : idx + 30, 0] += 50.0  # huge glitch on one station only
    result = scan_coincidences(frame, z_threshold=3.0, min_stations=4)
    assert len(result) == 0


def test_stations_hit_excludes_opposite_direction():
    frame = _quiet_frame()
    idx = frame.index.get_loc(pd.Timestamp("2019-10-06T12:00:00Z"))
    frame.iloc[idx : idx + 30, :6] += 5.0   # six stations up
    frame.iloc[idx : idx + 30, 7] -= 5.0    # one station down at the same time
    result = scan_coincidences(frame, z_threshold=3.0, min_stations=4)
    assert len(result) >= 1
    top = result.iloc[0]
    assert top["direction"] == "up"
    hit = top["stations_hit"].split("|")
    assert "ST07" not in hit  # opposite-sign excursion is not event support
    assert set(hit) >= {"ST00", "ST01", "ST02", "ST03"}


def test_load_station_csv_restores_minute_grid(tmp_path):
    # NMDB omits missing minutes instead of sending NaN rows; the loader
    # must reindex so that row-based baselines stay minute-based.
    index = pd.date_range("2019-10-05T00:00:00Z", periods=600, freq="1min")
    frame = pd.DataFrame({"ST00": 100.0, "ST01": 101.0}, index=index)
    gappy = frame.drop(frame.index[100:160])  # a one-hour hole
    csv_path = tmp_path / "gappy.csv"
    gappy.rename_axis("Time").to_csv(csv_path)

    loaded = load_station_csv(csv_path)
    assert len(loaded) == 600
    assert loaded["ST00"].isna().sum() == 60
    assert (loaded.index[1] - loaded.index[0]) == pd.Timedelta(minutes=1)
