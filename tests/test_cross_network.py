"""Tests for the cross-network coincidence campaign (NM x INTERMAGNET).

The matching/budget/null machinery is tested on constructed event
lists; the month scan end-to-end on synthetic frames with a coherent
bump planted in both networks (the class the channel exists for).
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amsg.cross_network import (  # noqa: E402
    analytic_expected,
    attribute_coincidences,
    cross_scan_month,
    match_coincidences,
    shift_null,
)

NM_STATIONS = [f"S{i}" for i in range(12)]
MAG_OBS = [f"O{i}" for i in range(8)]


def make_events(rows):
    """rows = [(start, end, direction), ...] -> scanner-like frame."""
    return pd.DataFrame(
        {
            "event_id": [f"c{i:04d}" for i in range(len(rows))],
            "event_start": [r[0] for r in rows],
            "event_end": [r[1] for r in rows],
            "direction": [r[2] if len(r) > 2 else "up" for r in rows],
            "peak_stations": 4,
            "stations_hit": "A|B|C|D",
        }
    )


def test_match_gap_boundary():
    a = make_events([("2020-01-10T00:00+00:00", "2020-01-10T00:30+00:00")])
    at_gap = make_events([("2020-01-10T01:00+00:00",
                           "2020-01-10T01:05+00:00")])
    past_gap = make_events([("2020-01-10T01:01+00:00",
                             "2020-01-10T01:06+00:00")])
    assert match_coincidences(a, at_gap, gap_minutes=30.0) == [(0, 0)]
    assert match_coincidences(a, past_gap, gap_minutes=30.0) == []


def test_match_overlap_and_single_pairing():
    """Overlapping intervals coincide (negative gap); one A-event joins
    at most one coincidence even with two B-events in reach."""
    a = make_events([("2020-01-10T00:00+00:00", "2020-01-10T01:00+00:00")])
    b = make_events([
        ("2020-01-10T00:30+00:00", "2020-01-10T00:40+00:00"),
        ("2020-01-10T01:10+00:00", "2020-01-10T01:20+00:00"),
    ])
    pairs = match_coincidences(a, b, gap_minutes=30.0)
    assert len(pairs) == 1


def test_analytic_expected_formula():
    # 10 * 20 events, 30-min window in a 30-day month
    t = 30 * 1440.0
    assert abs(analytic_expected(10, 20, 30.0, t) - 200 * 60 / t) < 1e-12


def test_shift_null_wraps_inside_span():
    """A circular +8d shift moves the B event onto the A event; the
    unshifted lists do not coincide at all."""
    span = (pd.Timestamp("2020-01-01", tz="UTC"),
            pd.Timestamp("2020-01-31", tz="UTC"))
    a = make_events([("2020-01-10T00:00+00:00", "2020-01-10T00:30+00:00")])
    b = make_events([("2020-01-02T00:00+00:00", "2020-01-02T00:30+00:00")])
    assert match_coincidences(a, b) == []
    shifted = match_coincidences(a, b, shift=pd.Timedelta(days=8), span=span)
    assert shifted == [(0, 0)]
    null = shift_null(a, b, span, shift_days=[8, 3])
    assert null["max"] == 1 and abs(null["mean"] - 0.5) < 1e-12


def _make_omni(index, storm: bool):
    speed = 700.0 if storm else 380.0
    return pd.DataFrame(
        {
            "BZ_GSM": 0.0,
            "flow_speed": speed,
            "proton_density": 4.0,
            "SYM_H": -10.0,
        },
        index=index,
    )


def test_attribution_verdicts():
    idx = pd.date_range("2020-01-09 18:00", "2020-01-10 12:00",
                        freq="1min", tz="UTC")
    nm = make_events([("2020-01-10T00:00+00:00", "2020-01-10T00:30+00:00",
                       "down")])
    mag = make_events([("2020-01-10T00:40+00:00", "2020-01-10T00:50+00:00",
                        "up")])
    mag["opposite_max_z"] = 1.2
    mag["raw_support_nt"] = 5.0
    storm = attribute_coincidences([(0, 0)], nm, mag, _make_omni(idx, True))
    quiet = attribute_coincidences([(0, 0)], nm, mag, _make_omni(idx, False))
    assert storm.iloc[0]["verdict"] == "solar_wind"
    assert quiet.iloc[0]["verdict"] == "unattributed"
    assert quiet.iloc[0]["nm_direction"] == "down"
    assert quiet.iloc[0]["mag_raw_support_nt"] == 5.0
    # the padded sign flag names the pair in quiet wind (the Jan-2020
    # class, part 14) - but a storm verdict still wins
    flagged = mag.copy()
    flagged["sign_structure_padded"] = True
    flagged["opposite_padded_z"] = 5.8
    quiet_f = attribute_coincidences(
        [(0, 0)], nm, flagged, _make_omni(idx, False))
    storm_f = attribute_coincidences(
        [(0, 0)], nm, flagged, _make_omni(idx, True))
    assert quiet_f.iloc[0]["verdict"] == "mag_sign_structure"
    assert quiet_f.iloc[0]["mag_opposite_padded_z"] == 5.8
    assert storm_f.iloc[0]["verdict"] == "solar_wind"


def _synthetic_networks(bump_at: str | None, seed: int = 7):
    """25 days of fit tail + a 30-day month for both networks, plus a
    synthetic SYM-H; optional coherent bump in both networks."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-12-07", periods=55 * 1440, freq="1min",
                        tz="UTC")
    symh = pd.Series(
        np.cumsum(rng.normal(0.0, 0.15, len(idx))), index=idx
    ).rolling(120, min_periods=1).mean()
    mag = pd.DataFrame(
        {o: 20000.0 + 0.7 * symh + rng.normal(0.0, 3.0, len(idx))
         for o in MAG_OBS},
        index=idx,
    )
    nm_idx = idx[idx >= pd.Timestamp("2020-01-01", tz="UTC")]
    nm = pd.DataFrame(
        {s: 100.0 * (1.0 + rng.normal(0.0, 0.004, len(nm_idx)))
         for s in NM_STATIONS},
        index=nm_idx,
    )
    if bump_at is not None:
        t0 = pd.Timestamp(bump_at, tz="UTC")
        t1 = t0 + pd.Timedelta(minutes=29)
        nm.loc[t0:t1] *= 1.02  # 2%: overshoots every NM grid
        mag.loc[t0:t1] += 25.0  # ~0.125% of H, above the 6-sigma channel
    omni = pd.DataFrame(
        {"BZ_GSM": 0.0, "flow_speed": 380.0, "proton_density": 4.0,
         # the raw walk wanders past the storm threshold over 55 days -
         # clip it: the test wants QUIET wind around the planted pair
         "SYM_H": symh.clip(-20.0, 20.0)},
        index=idx,
    )
    return nm, mag, symh, omni


def test_cross_scan_month_finds_planted_coincidence():
    nm, mag, symh, omni = _synthetic_networks("2020-01-15 06:00")
    res = cross_scan_month(
        nm, mag, symh, omni, pd.Timestamp("2020-01-01", tz="UTC"),
        fit_days=25, n_epochs=0,
    )
    assert res["n_coincidences"] >= 1
    coinc = res["coincidences"]
    target = pd.Timestamp("2020-01-15 06:00", tz="UTC")
    starts = pd.to_datetime(coinc["nm_start"], utc=True)
    assert any(abs(s - target) <= pd.Timedelta(minutes=30) for s in starts)
    # quiet synthetic wind -> the pair lands in the attribution queue
    assert (coinc["verdict"] == "unattributed").any()
    # the 2% bump fires the soft NM grid too, and soft pairs get names
    # as well (the diagnostic row is not exempt from the author's rule)
    assert res["n_coincidences_soft"] >= 1
    assert len(res["coincidences_soft"]) == res["n_coincidences_soft"]
    assert (res["coincidences_soft"]["verdict"] == "unattributed").any()


def test_cross_scan_month_clean_background_and_injections():
    nm, mag, symh, omni = _synthetic_networks(None)
    res = cross_scan_month(
        nm, mag, symh, omni, pd.Timestamp("2020-01-01", tz="UTC"),
        fit_days=25, n_epochs=4,
        nm_inject_pct=2.0, mag_inject_pct=0.125,
    )
    assert res["n_coincidences"] == 0
    inj = res["injections"]
    assert inj["n_epochs"] > 0
    # amplitudes far above both thresholds: joint recovery must be full
    assert inj["joint"] == inj["n_epochs"]
