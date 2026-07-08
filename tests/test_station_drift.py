import numpy as np
import pandas as pd

from amsg.station_drift import drift_report, level_anomalies

STATIONS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]


def _frame(days=360, seed=3):
    index = pd.date_range("2019-01-01", periods=days * 1440, freq="1min",
                          tz="UTC")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {s: 10000 + rng.normal(0, 15, len(index)) for s in STATIONS},
        index=index,
    )


def test_clean_network_not_flagged():
    report = drift_report(_frame())
    assert not report["flagged"].any()


def test_level_step_caught_with_month():
    frame = _frame()
    step_at = pd.Timestamp("2019-08-01", tz="UTC")
    frame.loc[step_at:, "CCC"] *= 1.05  # +5% level step - TXBY class
    report = drift_report(frame).set_index("station")
    assert report.loc["CCC", "flagged"]
    assert report.loc["CCC", "max_step_pct"] > 2.0
    assert report.loc["CCC", "step_at"].startswith("2019-0")
    assert not report.drop("CCC")["flagged"].any()


def test_slow_drift_caught_by_wander():
    frame = _frame()
    # +4% over the year, no single big step
    ramp = np.linspace(0.0, 0.04, len(frame))
    frame["DDD"] *= 1.0 + ramp
    report = drift_report(frame).set_index("station")
    assert report.loc["DDD", "flagged"]
    assert report.loc["DDD", "wander_pct"] > 3.0
    assert report.loc["DDD", "max_step_pct"] < 2.0  # no step, pure drift
    assert not report.drop("DDD")["flagged"].any()


def test_common_modulation_cancels():
    frame = _frame()
    # every station drifts together (solar cycle): nobody is flagged
    ramp = np.linspace(0.0, 0.05, len(frame))
    for st in STATIONS:
        frame[st] *= 1.0 + ramp
    report = drift_report(frame)
    assert not report["flagged"].any()
    anomaly = level_anomalies(frame)
    assert anomaly.abs().max().max() < 1.0


def test_low_coverage_window_excluded():
    frame = _frame()
    lo = pd.Timestamp("2019-06-01", tz="UTC")
    hi = pd.Timestamp("2019-06-25", tz="UTC")
    frame.loc[lo:hi, "EEE"] = np.nan  # near-empty window must not fake a step
    report = drift_report(frame).set_index("station")
    assert not report["flagged"].any()
