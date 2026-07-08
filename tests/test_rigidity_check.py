import numpy as np
import pandas as pd

from amsg.rigidity_check import (
    fractional_deviation_pct,
    handwriting_passport,
    peak_window_response,
)

STATIONS = ["AAA", "BBB", "CCC", "DDD", "EEE"]
TEMPLATE = {"AAA": 1.5, "BBB": 1.2, "CCC": 1.0, "DDD": 0.7, "EEE": 0.4}
CALIBRATION = {
    "scale_minutes": 60,
    "baseline_minutes": 240,
    "baseline_gap_minutes": 30,
    "trigger_stations": STATIONS,
    "pattern_cut": -0.25,
    "flatness_cut": 0.30,
    "template": TEMPLATE,
    "false_dismissal": 0.10,
}


def test_weather_like_event_passes_both_cuts():
    resp = pd.Series({s: 0.5 * TEMPLATE[s] for s in STATIONS})
    passport = handwriting_passport(resp, CALIBRATION)
    assert passport["verdict"] == "weather"
    assert passport["similarity"] > 0.9
    assert passport["flatness_weather_like"] is True
    assert passport["template_stations_used"] == len(STATIONS)


def test_reduced_station_set_is_tracked():
    # The cuts are quantiles measured on the full template set; a passport
    # backed by a subset must say so instead of scoring silently.
    resp = pd.Series({s: 0.5 * TEMPLATE[s] for s in STATIONS})
    resp[["DDD", "EEE"]] = np.nan
    passport = handwriting_passport(resp, CALIBRATION)
    assert passport["template_stations_used"] == 3
    # with only 3 stations the correlation itself is still computable
    assert passport["similarity"] is not None


def test_too_few_stations_is_unscorable():
    resp = pd.Series({s: 0.5 * TEMPLATE[s] for s in STATIONS})
    resp[["CCC", "DDD", "EEE"]] = np.nan
    passport = handwriting_passport(resp, CALIBRATION)
    assert passport["verdict"] == "unscorable"


def test_flat_signal_flagged_by_flatness_not_pattern():
    # flat signal on top of weather: correlation stays weather-like
    # (affine invariance), only the spread compression can flag it
    weather = pd.Series({s: 0.3 * TEMPLATE[s] for s in STATIONS})
    resp = weather + 3.0
    passport = handwriting_passport(resp, CALIBRATION)
    assert passport["flatness_weather_like"] is False
    assert passport["pattern_weather_like"] is True
    assert passport["verdict"] == "anomalous_flat"


def test_wrong_order_signal_flagged_by_pattern():
    inverted = pd.Series({s: 1.0 / TEMPLATE[s] for s in STATIONS})
    passport = handwriting_passport(inverted, CALIBRATION)
    assert passport["pattern_weather_like"] is False
    assert "anomalous" in passport["verdict"]


def test_incoherent_event_gets_no_score():
    resp = pd.Series({s: -0.2 for s in STATIONS})
    passport = handwriting_passport(resp, CALIBRATION)
    assert passport["verdict"] == "incoherent"
    assert passport["similarity"] is None


def test_peak_window_finds_injected_stretch():
    index = pd.date_range("2020-01-01", periods=4 * 1440, freq="1min", tz="UTC")
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {s: 10000 + rng.normal(0, 10, len(index)) for s in STATIONS},
        index=index,
    )
    # 60-min bump on day 3, +2%
    lo = pd.Timestamp("2020-01-03 12:00", tz="UTC")
    hi = lo + pd.Timedelta(minutes=59)
    frame.loc[lo:hi] *= 1.02
    dev = fractional_deviation_pct(frame, baseline_minutes=240,
                                   baseline_gap_minutes=30)
    # event window much longer than the bump - peak selection must find it
    resp = peak_window_response(
        dev,
        pd.Timestamp("2020-01-03 06:00", tz="UTC"),
        pd.Timestamp("2020-01-03 18:00", tz="UTC"),
        "up",
        STATIONS,
        scale_minutes=60,
    )
    assert (resp > 1.5).all()  # undiluted ~2% response, not ~0.2%
