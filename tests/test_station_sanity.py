import numpy as np
import pandas as pd

from amsg.station_sanity import apply_mask, mask_intervals, sanity_mask

STATIONS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def _quiet_frame(days=14, seed=3):
    index = pd.date_range("2020-01-01", periods=days * 1440, freq="1min",
                          tz="UTC")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {s: 10000 + rng.normal(0, 15, len(index)) for s in STATIONS},
        index=index,
    )


def test_quiet_network_stays_unmasked():
    mask = sanity_mask(_quiet_frame())
    assert mask.mean().max() < 0.005


def test_single_station_fault_caught_others_untouched():
    frame = _quiet_frame()
    lo = pd.Timestamp("2020-01-08 00:00", tz="UTC")
    hi = pd.Timestamp("2020-01-08 12:00", tz="UTC")
    frame.loc[lo:hi, "CCC"] *= 0.30  # rate drops to 30% - MXCO-class fault
    mask = sanity_mask(frame)
    assert mask.loc[lo:hi, "CCC"].mean() > 0.9
    assert mask.drop(columns="CCC").mean().max() < 0.005


def test_global_event_is_not_masked():
    # all stations move together (GLE/Forbush): station-relative residual
    # stays flat, nothing may be masked
    frame = _quiet_frame()
    lo = pd.Timestamp("2020-01-08 00:00", tz="UTC")
    hi = pd.Timestamp("2020-01-08 06:00", tz="UTC")
    frame.loc[lo:hi] *= 1.10
    mask = sanity_mask(frame)
    assert mask.loc[lo:hi].mean().max() < 0.05


# Real global events are NOT flat: the measured network fingerprint spans
# ~0.33-1.25 relative response, so extremes depart from the network median
# by a large fraction of the event amplitude. The fingerprint below mirrors
# the measured template range (data/rigidity_calibration_2020.yaml).
FINGERPRINT = {"AAA": 1.25, "BBB": 1.2, "CCC": 1.0,
               "DDD": 0.7, "EEE": 0.4, "FFF": 0.35}


def _add_fingerprint_event(frame, lo, hi, mean_amplitude):
    for station, factor in FINGERPRINT.items():
        frame.loc[lo:hi, station] *= 1.0 + mean_amplitude * factor
    return frame


def test_fingerprint_event_is_not_masked():
    # A strong non-flat event: without the network-activity tolerance the
    # high- and low-fingerprint extremes exceed the 2% floor and get
    # masked - clipping exactly the most informative stations.
    frame = _quiet_frame()
    lo = pd.Timestamp("2020-01-08 00:00", tz="UTC")
    hi = pd.Timestamp("2020-01-08 06:00", tz="UTC")
    _add_fingerprint_event(frame, lo, hi, 0.10)
    mask = sanity_mask(frame)
    assert mask.loc[lo:hi].mean().max() < 0.05


def test_fault_during_global_event_still_caught():
    # The tolerance scales with the event, not with the fault: a station
    # dropping to 30% during a 10% event is still tens of percent away
    # from the network and must be masked.
    frame = _quiet_frame()
    lo = pd.Timestamp("2020-01-08 00:00", tz="UTC")
    hi = pd.Timestamp("2020-01-08 06:00", tz="UTC")
    _add_fingerprint_event(frame, lo, hi, 0.10)
    frame.loc[lo:hi, "CCC"] *= 0.30
    mask = sanity_mask(frame)
    assert mask.loc[lo:hi, "CCC"].mean() > 0.9
    assert mask.loc[lo:hi].drop(columns="CCC").mean().max() < 0.05


def test_baseline_freeze_covers_long_fault():
    # 2.5-day fault vs 3-day trailing baseline: without the freeze the
    # baseline absorbs the fault and the mask tail is lost
    frame = _quiet_frame(days=20)
    lo = pd.Timestamp("2020-01-08 00:00", tz="UTC")
    hi = pd.Timestamp("2020-01-10 12:00", tz="UTC")
    frame.loc[lo:hi, "CCC"] *= 0.30
    frozen = sanity_mask(frame, freeze_baseline=True)
    plain = sanity_mask(frame, freeze_baseline=False)
    assert frozen.loc[lo:hi, "CCC"].mean() > 0.9
    assert frozen.loc[lo:hi, "CCC"].mean() > plain.loc[lo:hi, "CCC"].mean()


def test_intervals_and_apply():
    frame = _quiet_frame()
    lo = pd.Timestamp("2020-01-08 00:00", tz="UTC")
    hi = pd.Timestamp("2020-01-08 12:00", tz="UTC")
    frame.loc[lo:hi, "CCC"] *= 0.30
    mask = sanity_mask(frame)
    intervals = mask_intervals(mask)
    assert (intervals["station"] == "CCC").all()
    assert intervals["duration_minutes"].sum() > 600
    cleaned = apply_mask(frame, mask)
    assert cleaned.loc[lo:hi, "CCC"].isna().mean() > 0.9
    assert cleaned["AAA"].isna().sum() == 0
