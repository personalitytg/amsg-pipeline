import numpy as np
import pandas as pd
import pytest

from amsg.coincidence_scan import scan_coincidences
from amsg.sensitivity import _is_recovered, _pick_injection_times, inject_transient


def _quiet_frame(n_stations=8, minutes=3 * 24 * 60, seed=11):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2019-10-05T00:00:00Z", periods=minutes, freq="1min")
    data = {
        f"ST{i:02d}": 100.0 + rng.normal(0.0, 1.0, minutes) for i in range(n_stations)
    }
    return pd.DataFrame(data, index=index)


def test_injection_boosts_only_window():
    frame = _quiet_frame()
    start = pd.Timestamp("2019-10-06T00:00:00Z")
    boosted = inject_transient(frame, start, 30, 0.05)
    before = frame.loc[start:start + pd.Timedelta(minutes=29)]
    after = boosted.loc[start:start + pd.Timedelta(minutes=29)]
    assert np.allclose(after.to_numpy(), before.to_numpy() * 1.05)
    outside = start + pd.Timedelta(hours=2)
    assert boosted.at[outside, "ST00"] == frame.at[outside, "ST00"]


def test_strong_injection_recovered_weak_missed():
    frame = _quiet_frame()
    start = pd.Timestamp("2019-10-06T12:00:00Z")

    strong = inject_transient(frame, start, 30, 0.05)  # 5 sigma on 1% noise
    events = scan_coincidences(strong, z_threshold=3.0, min_stations=4)
    assert _is_recovered(events, start, 30, 30.0)

    weak = inject_transient(frame, start, 30, 0.002)  # 0.2 sigma
    events = scan_coincidences(weak, z_threshold=3.0, min_stations=4)
    assert not _is_recovered(events, start, 30, 30.0)


def test_injections_avoid_background_events():
    # An injection overlapping a background event is either swallowed by
    # it or trivially "recovered" by it; the picker must stay clear.
    frame = _quiet_frame(minutes=5 * 24 * 60)
    busy = pd.DataFrame(
        [
            {
                "event_start": "2019-10-06T00:00:00+00:00",
                "event_end": "2019-10-08T00:00:00+00:00",
            }
        ]
    )
    rng = np.random.default_rng(5)
    times = _pick_injection_times(
        frame, 6, rng, 30, exclude_events=busy, exclusion_pad_minutes=30.0
    )
    lo = pd.Timestamp("2019-10-06T00:00:00Z") - pd.Timedelta(minutes=30)
    hi = pd.Timestamp("2019-10-08T00:00:00Z") + pd.Timedelta(minutes=30)
    assert times
    for start in times:
        end = start + pd.Timedelta(minutes=29)
        assert end < lo or start > hi


def test_injections_avoid_data_holes():
    frame = _quiet_frame(minutes=5 * 24 * 60)
    hole_lo = pd.Timestamp("2019-10-06T00:00:00Z")
    hole_hi = pd.Timestamp("2019-10-08T00:00:00Z")
    frame.loc[hole_lo:hole_hi] = np.nan
    rng = np.random.default_rng(5)
    times = _pick_injection_times(frame, 6, rng, 30)
    assert times
    for start in times:
        window = frame.loc[start:start + pd.Timedelta(minutes=29)]
        assert window.notna().to_numpy().mean() >= 0.5


def test_picker_raises_when_nothing_fits():
    frame = _quiet_frame(minutes=3 * 24 * 60)
    everything = pd.DataFrame(
        [
            {
                "event_start": str(frame.index[0]),
                "event_end": str(frame.index[-1]),
            }
        ]
    )
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError):
        _pick_injection_times(frame, 4, rng, 30, exclude_events=everything)
