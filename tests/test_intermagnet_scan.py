"""Tests for the hardened INTERMAGNET coincidence channel.

Each structural cut is tested against the failure class it was designed
on (attribution of the part-9 residual background):
- sigma floor      <- c0002 mechanism: night sigma of fractions of a nT
                      turning +-2 nT instrument noise into z 7-14;
- sign structure   <- c0002/c0004: opposite-sign station at 11-22 sigma;
- raw support      <- c0003: event exists only after the index
                      subtraction, raw responses ~0.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amsg.coincidence_scan import robust_zscores, scan_coincidences  # noqa: E402
from amsg.intermagnet_scan import (  # noqa: E402
    fit_sym_betas,
    run_intermagnet_scan,
    structural_cuts,
    subtract_sym,
)

OBS = ["O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8"]


def make_frame(days: int = 4, sigma_nt: float = 3.0, seed: int = 5,
               level: float = 20000.0) -> pd.DataFrame:
    index = pd.date_range("2019-10-01", periods=days * 1440, freq="1min",
                          tz="UTC")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {o: level + rng.normal(0.0, sigma_nt, len(index)) for o in OBS},
        index=index,
    )


def add_bump(frame: pd.DataFrame, start: str, minutes: int, amp_nt: float,
             obs=None) -> pd.DataFrame:
    out = frame.copy()
    t0 = pd.Timestamp(start, tz="UTC")
    t1 = t0 + pd.Timedelta(minutes=minutes - 1)
    out.loc[t0:t1, obs if obs is not None else out.columns] += amp_nt
    return out


def test_sigma_floor_none_changes_nothing():
    """Default None must preserve the neutron-monitor path bit for bit."""
    frame = make_frame()
    z_plain = robust_zscores(frame, 120, 30)
    z_none = robust_zscores(frame, 120, 30, sigma_floor=None)
    pd.testing.assert_frame_equal(z_plain, z_none)
    ev_plain = scan_coincidences(frame, z_threshold=6.0, min_stations=6)
    ev_none = scan_coincidences(frame, z_threshold=6.0, min_stations=6,
                                sigma_floor=None)
    pd.testing.assert_frame_equal(ev_plain, ev_none)


def test_sigma_floor_suppresses_quiet_night_noise():
    """A magnetometer night: sigma drops to ~0.1 nT, and +-2 nT wiggles
    fake a network coincidence unless the sigma has a floor."""
    frame = make_frame(sigma_nt=0.1)
    # instrument-scale wiggle, coherent by chance across the network
    noisy = add_bump(frame, "2019-10-03 02:00", 10, 2.0)
    without = scan_coincidences(noisy, z_threshold=6.0, min_stations=6)
    with_floor = scan_coincidences(noisy, z_threshold=6.0, min_stations=6,
                                   sigma_floor=1.0)
    assert len(without) > 0  # the c0002 failure mode, reproduced
    assert len(with_floor) == 0
    # a real event (tens of nT) still triggers through the floor
    real = add_bump(frame, "2019-10-03 02:00", 30, 25.0)
    assert len(scan_coincidences(real, z_threshold=6.0, min_stations=6,
                                 sigma_floor=1.0)) > 0


def test_beta_fit_recovers_coefficient():
    rng = np.random.default_rng(11)
    index = pd.date_range("2019-09-01", periods=20 * 1440, freq="1min",
                          tz="UTC")
    # a ring-current-like driver: smooth random walk
    symh = pd.Series(
        np.cumsum(rng.normal(0.0, 0.2, len(index))), index=index
    ).rolling(60, min_periods=1).mean()
    true_betas = {o: 0.4 + 0.08 * i for i, o in enumerate(OBS)}
    frame = pd.DataFrame(
        {o: 20000.0 + true_betas[o] * symh
         + rng.normal(0.0, 0.5, len(index)) for o in OBS},
        index=index,
    )
    betas = fit_sym_betas(frame, symh, index[-1])
    for o in OBS:
        assert abs(betas.loc[o, "beta"] - true_betas[o]) < 0.05
    corrected = subtract_sym(frame, symh, betas["beta"])
    # the driver is gone from the scanner's (band-passed) view, where the
    # fit lives; raw series keep a low-frequency tail by construction
    from amsg.intermagnet_scan import bandpass
    resid_corr = bandpass(corrected[OBS[-1]]).corr(bandpass(symh))
    driver_corr = bandpass(frame[OBS[-1]]).corr(bandpass(symh))
    assert driver_corr > 0.9
    assert abs(resid_corr) < 0.1


def _scan_and_cut(corrected, raw, **kwargs):
    events = scan_coincidences(corrected, z_threshold=6.0, min_stations=6,
                               sigma_floor=1.0)
    return structural_cuts(events, corrected, raw, sigma_floor=1.0, **kwargs)


def test_sign_structure_cut_flags_antisymmetric_event():
    """c0002/c0004 class: a 'down' network with one station up at high
    sigma is a current structure, not a global scalar."""
    frame = make_frame()
    corrected = add_bump(frame, "2019-10-03 12:00", 15, -30.0, obs=OBS[:7])
    corrected = add_bump(corrected, "2019-10-03 12:00", 15, +30.0,
                         obs=[OBS[7]])
    result = _scan_and_cut(corrected, corrected)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["cut_sign_structure"] == True  # noqa: E712
    assert row["opposite_station"] == OBS[7]
    assert row["survives_cuts"] == False  # noqa: E712


def test_padded_flag_names_boundary_crossing_structure():
    """The Jan-2020 mechanism (journal parts 13-14): the opposite-sign
    peak sits 1-2 bins BEFORE the window the trigger consolidated,
    while the same station stays opposite inside the window just below
    the cut (CNB: -5.78 outside vs -4.93 inside). The in-window cut
    misses it BY DESIGN (cutting on the pad costs efficiency - part
    14); the padded corroborated flag must name it for attribution."""
    frame = make_frame(sigma_nt=0.1)  # floor 1.0 dominates: z is exact
    corrected = add_bump(frame, "2019-10-03 12:00", 15, -30.0, obs=OBS[:7])
    # opposite structure: peak 2 bins before the event...
    corrected = add_bump(corrected, "2019-10-03 11:50", 10, +40.0,
                         obs=[OBS[7]])
    # ...with an in-window tail between corroboration (4) and cut (5):
    # one minute at +9.5 nT -> z5 = 9.5/5*sqrt(5) = 4.25
    corrected = add_bump(corrected, "2019-10-03 12:00", 1, +9.5,
                         obs=[OBS[7]])
    events = scan_coincidences(corrected, z_threshold=6.0, min_stations=6,
                               sigma_floor=1.0)
    ev = events[pd.to_datetime(events["event_start"], utc=True)
                >= pd.Timestamp("2019-10-03 12:00", tz="UTC")]
    assert len(ev) == 1

    result = structural_cuts(ev, corrected, corrected, sigma_floor=1.0)
    row = result.iloc[0]
    # the cut does not fire - the event keeps its exposure...
    assert row["cut_sign_structure"] == False  # noqa: E712
    assert row["survives_cuts"] == True  # noqa: E712
    # ...but the structure is named for attribution
    assert row["sign_structure_padded"] == True  # noqa: E712
    assert row["opposite_padded_station"] == OBS[7]
    assert float(row["opposite_padded_z"]) >= 5.0
    # and the in-window numbers stay honest (no pad leakage)
    assert float(row["opposite_max_z"]) < 5.0


def test_uncorroborated_pad_spike_not_flagged():
    """Quiet magnetometer background routinely spikes single stations to
    |z| 5-9 right next to a real event (part-14 measurement: a raw pad
    eats 14/16 injections). A pad peak with no in-window opposite
    response at the same station is noise: no cut AND no flag."""
    frame = make_frame(sigma_nt=0.1)
    corrected = add_bump(frame, "2019-10-03 12:00", 15, -30.0, obs=OBS[:7])
    # strong opposite spike strictly before the window, nothing inside
    corrected = add_bump(corrected, "2019-10-03 11:50", 10, +40.0,
                         obs=[OBS[7]])
    events = scan_coincidences(corrected, z_threshold=6.0, min_stations=6,
                               sigma_floor=1.0)
    ev = events[pd.to_datetime(events["event_start"], utc=True)
                >= pd.Timestamp("2019-10-03 12:00", tz="UTC")]
    assert len(ev) == 1
    result = structural_cuts(ev, corrected, corrected, sigma_floor=1.0)
    row = result.iloc[0]
    assert row["cut_sign_structure"] == False  # noqa: E712
    assert row["sign_structure_padded"] == False  # noqa: E712
    assert row["survives_cuts"] == True  # noqa: E712


def test_raw_support_guard_flags_subtraction_artifact():
    """c0003 class: the event exists only in the corrected series (the
    index moved, the network did not) - raw responses carry ~nothing."""
    raw = make_frame()
    corrected = add_bump(raw, "2019-10-03 12:00", 15, 25.0)  # norm artifact
    result = _scan_and_cut(corrected, raw)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["cut_raw_support"] == True  # noqa: E712
    assert row["survives_cuts"] == False  # noqa: E712


def test_coherent_raw_backed_event_survives_cuts():
    """A real global signal: same sign everywhere, present in the raw
    data - must pass both structural cuts."""
    raw = add_bump(make_frame(), "2019-10-03 12:00", 30, 30.0)
    corrected = raw  # a norm that subtracted nothing here
    result = _scan_and_cut(corrected, raw)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["cut_sign_structure"] == False  # noqa: E712
    assert row["cut_raw_support"] == False  # noqa: E712
    assert row["survives_cuts"] == True  # noqa: E712


def test_run_scan_end_to_end(tmp_path):
    """Fit month + scan month through the run function with a synthetic
    index: the injected coherent bump survives, the index-only jump
    (network did not move) is either absent or cut."""
    rng = np.random.default_rng(23)
    index = pd.date_range("2019-09-13", periods=33 * 1440, freq="1min",
                          tz="UTC")
    symh = pd.Series(
        np.cumsum(rng.normal(0.0, 0.15, len(index))), index=index
    ).rolling(120, min_periods=1).mean()
    frame = pd.DataFrame(
        {o: 20000.0 + 0.7 * symh + rng.normal(0.0, 3.0, len(index))
         for o in OBS},
        index=index,
    )
    # a real coherent transient inside the scan month
    frame = add_bump(frame, "2019-10-10 06:00", 30, 30.0)
    csv_path = tmp_path / "imag.csv"
    frame.rename_axis("Time").reset_index().to_csv(csv_path, index=False)

    out_path, result = run_intermagnet_scan(
        [csv_path], "2019-10-01", tmp_path, symh_series=symh,
        output_path=tmp_path / "events.csv",
    )
    assert out_path.exists()
    survivors = result[result["survives_cuts"] == True]  # noqa: E712
    starts = pd.to_datetime(survivors["event_start"], utc=True)
    target = pd.Timestamp("2019-10-10 06:00", tz="UTC")
    assert any(abs(s - target) <= pd.Timedelta(minutes=30) for s in starts)
