"""Tests for the atmospheric veto (diurnal + residual pressure)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amsg.atmos_veto import (  # noqa: E402
    diurnal_template,
    pressure_prediction,
    run_atmos_veto,
    score_against,
)

STATIONS = ["S000", "S060", "S120", "S180", "S240", "S300"]
LONS = {st: float(st[1:]) for st in STATIONS}


def make_calibration() -> dict:
    return {
        "diurnal": {
            st: {"amplitude_pct": 0.2, "phase_lt_hours": 12.0}
            for st in STATIONS
        },
        "pressure": {
            st: {"coef_pct_per_hpa": -0.02} for st in STATIONS
        },
    }


def test_diurnal_template_follows_local_time():
    cal = make_calibration()
    t_mid = pd.Timestamp("2020-06-01 12:00:00+00:00")
    tpl = diurnal_template(cal, LONS, t_mid, STATIONS)
    # At 12 UT the lon-0 station sits at local noon (its maximum), the
    # lon-180 station at local midnight (its minimum).
    assert tpl["S000"] == max(tpl.values)
    assert tpl["S180"] == min(tpl.values)
    assert np.isclose(tpl["S000"], 0.2, atol=1e-6)
    assert np.isclose(tpl["S180"], -0.2, atol=1e-6)


def test_score_flags_matching_amplitude_and_pattern():
    cal = make_calibration()
    t_mid = pd.Timestamp("2020-06-01 12:00:00+00:00")
    tpl = diurnal_template(cal, LONS, t_mid, STATIONS)
    response = tpl * 1.2 + 0.01  # same pattern, comparable amplitude
    score = score_against(response, tpl)
    assert score["suspect"] is True
    assert score["corr"] > 0.9


def test_correlation_alone_does_not_flag_large_events():
    """A strong event aligned with longitude must NOT be called diurnal:
    a 0.2% wave cannot explain a 5% response."""
    cal = make_calibration()
    t_mid = pd.Timestamp("2020-06-01 12:00:00+00:00")
    tpl = diurnal_template(cal, LONS, t_mid, STATIONS)
    response = tpl * 25.0  # perfect correlation, 25x the amplitude
    score = score_against(response, tpl)
    assert score["corr"] > 0.99
    assert score["explained"] < 0.1
    assert score["suspect"] is False


def test_uncorrelated_response_not_flagged():
    cal = make_calibration()
    t_mid = pd.Timestamp("2020-06-01 12:00:00+00:00")
    tpl = diurnal_template(cal, LONS, t_mid, STATIONS)
    rng = np.random.default_rng(1)
    response = pd.Series(rng.normal(0.0, 0.2, len(STATIONS)), index=STATIONS)
    score = score_against(response, tpl)
    assert score["suspect"] in (False, None)


def test_too_few_stations_is_unknown():
    cal = make_calibration()
    t_mid = pd.Timestamp("2020-06-01 12:00:00+00:00")
    tpl = diurnal_template(cal, LONS, t_mid, STATIONS[:3])
    response = tpl * 1.0
    score = score_against(response, tpl)
    assert score["suspect"] is None


def test_pressure_prediction_uses_coefficients():
    cal = make_calibration()
    dp = pd.Series({st: 10.0 for st in STATIONS})
    pred = pressure_prediction(cal, dp)
    assert np.allclose(pred.to_numpy(), -0.2)
    # station without a coefficient is silently absent, not zero
    dp["UNKNOWN"] = 5.0
    pred = pressure_prediction(cal, dp)
    assert "UNKNOWN" not in pred.index


def _write_frame_and_events(tmp_path: Path, responses: pd.Series):
    """Three quiet days, then a 60-min bump with per-station amplitudes."""
    index = pd.date_range("2020-06-01", periods=3 * 1440, freq="1min", tz="UTC")
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {st: 10000.0 + rng.normal(0, 5.0, len(index)) for st in STATIONS},
        index=index,
    )
    start = pd.Timestamp("2020-06-03 11:30:00+00:00")
    end = pd.Timestamp("2020-06-03 12:30:00+00:00")
    window = (frame.index >= start) & (frame.index < end)
    for st in STATIONS:
        frame.loc[window, st] *= 1.0 + responses[st] / 100.0
    csv_path = tmp_path / "stations.csv"
    out = frame.reset_index().rename(columns={"index": "Time"})
    out.to_csv(csv_path, index=False)
    events = pd.DataFrame([{
        "event_id": "c0001",
        "event_start": start.isoformat(),
        "event_end": end.isoformat(),
        "duration_minutes": 60,
        "direction": "up",
        "peak_stations": len(STATIONS),
        "stations_hit": "|".join(STATIONS),
    }])
    events_path = tmp_path / "events.csv"
    events.to_csv(events_path, index=False)
    return csv_path, events_path


def _write_meta_and_calibration(tmp_path: Path):
    meta_path = tmp_path / "stations_meta.csv"
    pd.DataFrame({
        "station": STATIONS,
        "latitude_deg": [50.0] * len(STATIONS),
        "longitude_deg": [LONS[st] for st in STATIONS],
    }).to_csv(meta_path, index=False)
    cal_path = tmp_path / "atmos_cal.yaml"
    with open(cal_path, "w") as fh:
        yaml.safe_dump(make_calibration(), fh)
    return meta_path, cal_path


def test_run_flags_diurnal_shaped_event(tmp_path):
    cal = make_calibration()
    t_mid = pd.Timestamp("2020-06-03 12:00:00+00:00")
    tpl = diurnal_template(cal, LONS, t_mid, STATIONS)
    csv_path, events_path = _write_frame_and_events(tmp_path, tpl * 1.5)
    meta_path, cal_path = _write_meta_and_calibration(tmp_path)
    _, result = run_atmos_veto(
        events_path, csv_path, tmp_path,
        calibration_file=cal_path, stations_csv=meta_path,
        fetch_pressure=False,
    )
    row = result.iloc[0]
    assert row["diurnal_suspect"] == True  # noqa: E712
    # no pressure data was provided: unknown, never clean
    assert row["pressure_suspect"] is None or pd.isna(row["pressure_suspect"])


def test_run_leaves_flat_global_event_alone(tmp_path):
    flat = pd.Series({st: 2.0 for st in STATIONS})  # station-uniform 2%
    csv_path, events_path = _write_frame_and_events(tmp_path, flat)
    meta_path, cal_path = _write_meta_and_calibration(tmp_path)
    _, result = run_atmos_veto(
        events_path, csv_path, tmp_path,
        calibration_file=cal_path, stations_csv=meta_path,
        fetch_pressure=False,
    )
    row = result.iloc[0]
    assert row["diurnal_suspect"] != True  # noqa: E712


def test_run_flags_pressure_shaped_event(tmp_path):
    cal = make_calibration()
    dp = pd.Series({st: (-1.0) ** i * 20.0 for i, st in enumerate(STATIONS)})
    predicted = pressure_prediction(cal, dp)
    csv_path, events_path = _write_frame_and_events(tmp_path, predicted * 1.2)
    meta_path, cal_path = _write_meta_and_calibration(tmp_path)
    _, result = run_atmos_veto(
        events_path, csv_path, tmp_path,
        calibration_file=cal_path, stations_csv=meta_path,
        pressure_anomalies={"c0001": dp},
    )
    row = result.iloc[0]
    assert row["pressure_suspect"] == True  # noqa: E712
