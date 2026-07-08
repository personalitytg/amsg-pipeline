import numpy as np
import pandas as pd

from amsg.coincidence_scan import scan_coincidences
from amsg.scale_ladder import scale_params
from amsg.sensitivity import _is_recovered, inject_transient


def _quiet_frame(n_stations=8, days=14, seed=3):
    minutes = days * 24 * 60
    rng = np.random.default_rng(seed)
    index = pd.date_range("2019-10-01T00:00:00Z", periods=minutes, freq="1min")
    data = {
        f"ST{i:02d}": 100.0 + rng.normal(0.0, 1.0, minutes) for i in range(n_stations)
    }
    return pd.DataFrame(data, index=index)


def _scan_at_scale(frame, scale):
    return scan_coincidences(
        frame, z_threshold=3.0, min_stations=4, **scale_params(scale)
    )


def test_scale_params_grow_with_bin():
    small = scale_params(1)
    large = scale_params(360)
    assert small["baseline_minutes"] == 120
    assert small["baseline_gap_minutes"] == 30
    assert large["baseline_minutes"] == 24 * 360
    assert large["baseline_gap_minutes"] == 6 * 360


def test_slow_bump_visible_only_at_long_scale():
    frame = _quiet_frame()
    start = pd.Timestamp("2019-10-07T00:00:00Z")
    # 6-hour bump at 0.35% of level = 0.35 sigma per minute: invisible in
    # 5-min bins (~0.8 sigma), obvious in 360-min bins (~6.6 sigma).
    slow = inject_transient(frame, start, 360, 0.0035)

    events_fast = _scan_at_scale(slow, 5)
    events_slow = _scan_at_scale(slow, 360)

    assert not _is_recovered(events_fast, start, 360, 60.0)
    assert _is_recovered(events_slow, start, 360, 360.0)


def test_short_spike_visible_only_at_short_scale():
    frame = _quiet_frame()
    start = pd.Timestamp("2019-10-07T00:00:00Z")
    # 2-minute spike at 4% = 4 sigma per minute: clear at 1-min bins,
    # diluted to ~1 sigma in 5-min bins and to nothing at 60-min bins.
    spike = inject_transient(frame, start, 2, 0.04)

    events_1 = _scan_at_scale(spike, 1)
    events_60 = _scan_at_scale(spike, 60)

    assert _is_recovered(events_1, start, 2, 30.0)
    assert not _is_recovered(events_60, start, 2, 60.0)
