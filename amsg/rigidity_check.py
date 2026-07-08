"""Handwriting passport for long-scale coincidence candidates.

Heliospheric "weather" moves every neutron monitor with a reproducible
per-station pattern (the network fingerprint: cutoff rigidity +
asymptotic directions + instrument factors). A candidate event whose
per-station response does not carry that pattern is not ordinary
modulation. This module scores any event against a calibrated weather
template with two independent cuts (measured on 2020, see
experiments/README.md, "Часть 2"):

- pattern:  Pearson similarity of the normalized response vector to the
  weather template. Catches signals with the WRONG ORDER across stations.
  Provably blind to a flat (station-uniform) signal: a flat addition A
  maps responses affinely, R_i = A + w_i*(1 + A/100), and correlation is
  exactly invariant under that.
- flatness: dispersion (std) of the normalized response across stations.
  Weather has large spread (median ~2 on 2020); a flat signal compresses
  it toward zero. This cut is what carries amplitude for flat signals.

The response is measured over the PEAK sub-window of the event (the
scale-long stretch with maximum network deviation): consolidated
long-scale events run for days and a whole-window mean dilutes any
transient of the nominal scale below readability (measured).

Both cuts are set at a chosen false-dismissal rate on calibration
weather. The default calibration is masked (station_sanity applied in
the response measurement, calibration_2020_masked.yaml). Power on the
masked pipeline (2020, flat injections, 19 epochs,
experiments/rigidity_power_curve_masked_results.txt): detection is full
from 0.75%; classification ceiling ~90% from 0.75-1%, operationally
~50% at 2% and ~83% at 3%. The older "operational 95% at 2%" was
partly an artifact of dirty stations in the raw calibration.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .coincidence_scan import load_station_csv
from .station_sanity import apply_mask, sanity_mask

DEFAULT_SCALE_MINUTES = 360
DEFAULT_BASELINE_MINUTES = 8640
DEFAULT_BASELINE_GAP_MINUTES = 2160
DEFAULT_FALSE_DISMISSAL = 0.10


def fractional_deviation_pct(
    frame: pd.DataFrame,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
) -> pd.DataFrame:
    """Percent deviation from the trailing baseline the scanner uses."""
    rolling = frame.rolling(baseline_minutes, min_periods=baseline_minutes // 2)
    baseline = rolling.median().shift(baseline_gap_minutes)
    return (frame / baseline - 1.0) * 100.0


def peak_window_response(
    dev_pct: pd.DataFrame,
    event_start,
    event_end,
    direction: str,
    trigger_stations: list[str],
    scale_minutes: int = DEFAULT_SCALE_MINUTES,
) -> pd.Series:
    """Sign-aligned per-station mean deviation over the peak sub-window.

    For events longer than one scale bin, the sub-window of length
    scale_minutes with the largest mean network deviation (over the
    trigger stations) is used; shorter events use their full window.
    """
    sign = 1.0 if direction == "up" else -1.0
    window = dev_pct.loc[
        pd.Timestamp(event_start):pd.Timestamp(event_end)
    ]
    if len(window) > scale_minutes:
        net = (sign * window[trigger_stations]).mean(axis=1)
        if net.notna().any():
            peak_end = net.rolling(f"{scale_minutes}min").mean().idxmax()
            window = window.loc[
                peak_end - pd.Timedelta(minutes=scale_minutes - 1):peak_end
            ]
    return sign * window.mean()


def normalized_response(
    response: pd.Series, trigger_stations: list[str]
) -> tuple[pd.Series | None, float]:
    """Response scaled by the mean over trigger stations; None if incoherent."""
    mean_resp = float(response[trigger_stations].mean())
    if not np.isfinite(mean_resp) or mean_resp <= 0:
        return None, mean_resp
    rel = (response / mean_resp).replace([np.inf, -np.inf], np.nan)
    return rel, mean_resp


def similarity_to(template: pd.Series, vec: pd.Series) -> float:
    common = template.index.intersection(vec.index)
    a, b = vec[common], template[common]
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or a[mask].std() == 0 or b[mask].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def handwriting_passport(
    response: pd.Series,
    calibration: dict,
) -> dict:
    """Score one event's response vector against the weather calibration."""
    trigger = calibration["trigger_stations"]
    template = pd.Series(calibration["template"], dtype=float)
    rel, mean_resp = normalized_response(response, trigger)
    if rel is None:
        return {
            "mean_response_pct": round(mean_resp, 4) if np.isfinite(mean_resp) else None,
            "n_stations": int(response.notna().sum()),
            "template_stations_used": None,
            "similarity": None,
            "spread": None,
            "pattern_weather_like": None,
            "flatness_weather_like": None,
            "verdict": "incoherent",
        }
    # The cuts are quantiles of similarity/spread distributions measured
    # on the FULL template station set; scoring a materially smaller set
    # silently shifts both distributions and the false-dismissal rate.
    # Track how much of the template actually backs this passport.
    on_template = rel[template.index.intersection(rel.index)]
    template_used = int(np.isfinite(on_template.to_numpy()).sum())
    sim = similarity_to(template, rel)
    spread = float(on_template.std())
    pattern_ok = bool(sim >= calibration["pattern_cut"]) if np.isfinite(sim) else None
    flat_ok = (
        bool(spread >= calibration["flatness_cut"])
        if np.isfinite(spread)
        else None
    )
    if pattern_ok is None or flat_ok is None:
        verdict = "unscorable"
    elif pattern_ok and flat_ok:
        verdict = "weather"
    elif not pattern_ok and not flat_ok:
        verdict = "anomalous_both"
    elif not flat_ok:
        verdict = "anomalous_flat"
    else:
        verdict = "anomalous_pattern"
    return {
        "mean_response_pct": round(mean_resp, 4),
        "n_stations": int(rel.notna().sum()),
        "template_stations_used": template_used,
        "similarity": round(sim, 4) if np.isfinite(sim) else None,
        "spread": round(spread, 4) if np.isfinite(spread) else None,
        "pattern_weather_like": pattern_ok,
        "flatness_weather_like": flat_ok,
        "verdict": verdict,
    }


def calibrate(
    frame: pd.DataFrame,
    events: pd.DataFrame,
    trigger_stations: list[str],
    scale_minutes: int = DEFAULT_SCALE_MINUTES,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    false_dismissal: float = DEFAULT_FALSE_DISMISSAL,
    note: str = "",
) -> dict:
    """Build a calibration (template + cuts) from known-weather events."""
    dev = fractional_deviation_pct(frame, baseline_minutes, baseline_gap_minutes)
    rels = []
    for _, ev in events.iterrows():
        resp = peak_window_response(
            dev, ev["event_start"], ev["event_end"], ev["direction"],
            trigger_stations, scale_minutes,
        )
        rel, _ = normalized_response(resp, trigger_stations)
        if rel is not None:
            rels.append(rel)
    if len(rels) < 10:
        raise ValueError(
            f"Only {len(rels)} coherent weather events - not enough to calibrate."
        )
    rel_matrix = pd.DataFrame(rels)
    template = rel_matrix.median()
    sims = pd.Series([
        similarity_to(rel_matrix.drop(rel_matrix.index[k]).median(),
                      rel_matrix.iloc[k])
        for k in range(len(rel_matrix))
    ])
    spreads = rel_matrix.std(axis=1)
    return {
        "scale_minutes": scale_minutes,
        "baseline_minutes": baseline_minutes,
        "baseline_gap_minutes": baseline_gap_minutes,
        "false_dismissal": false_dismissal,
        "n_weather_events": int(len(rel_matrix)),
        "trigger_stations": list(trigger_stations),
        "pattern_cut": round(float(sims.quantile(false_dismissal)), 4),
        "flatness_cut": round(float(spreads.quantile(false_dismissal)), 4),
        "template": {s: round(float(v), 4) for s, v in template.items()},
        "note": note,
    }


def save_calibration(calibration: dict, path: Path) -> None:
    with open(path, "w") as fh:
        yaml.safe_dump(calibration, fh, sort_keys=False, allow_unicode=True)


def load_calibration(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def run_rigidity_check(
    events_file: Path,
    data_csv: Path,
    calibration_file: Path,
    sanitize: bool = True,
) -> tuple[Path | None, pd.DataFrame]:
    """Passport every event in a coincidence-scan CSV; write alongside it.

    data_csv must be a wide station CSV (Time + one column per station)
    covering each event window plus baseline warm-up
    (baseline + gap minutes before the first event). For a valid
    passport it must cover all 18 template stations of the calibration
    (OULU APTY FSMT INVK IRKT TERA PWNK MXCO LMKS TXBY YKTK JUNG KERG
    KIEL2 NEWK JUNG1 ROME ATHN); below 80% template coverage the cut
    calibration has drifted and the passport warns. The 12-station
    detection set is not enough - it triggers that warning by design.

    sanitize=True (default) applies the station-sanity mask before
    measuring responses: a station in a "valid timestamps, garbage
    rates" stretch (MXCO-class fault) would otherwise contribute a
    fake response and distort the passport. The mask is network-
    tolerant, so real events are not touched (verified on GLE72).
    """
    calibration = load_calibration(Path(calibration_file))
    events = pd.read_csv(events_file)
    output_path = Path(events_file).with_name(
        Path(events_file).stem + "__rigidity_check.csv"
    )
    if events.empty:
        print("Rigidity check: no events to score.")
        return None, events

    # The shared loader reindexes onto the minute grid: the baseline
    # rolling window and guard-gap shift here are row-based, and NMDB
    # holes would otherwise stretch them in wall-clock time.
    frame = load_station_csv(Path(data_csv))
    if sanitize:
        mask = sanity_mask(frame)
        n_masked = int(mask.to_numpy().sum())
        if n_masked:
            per_station = (mask.mean() * 100).sort_values(ascending=False)
            flagged = ", ".join(
                f"{st} {f:.2f}%" for st, f in per_station.items() if f > 0
            )
            print(f"Sanity mask: {n_masked} station-minutes excluded "
                  f"({flagged})")
        frame = apply_mask(frame, mask)

    dev = fractional_deviation_pct(
        frame,
        calibration["baseline_minutes"],
        calibration["baseline_gap_minutes"],
    )
    rows = []
    for _, ev in events.iterrows():
        resp = peak_window_response(
            dev, ev["event_start"], ev["event_end"], ev["direction"],
            calibration["trigger_stations"], calibration["scale_minutes"],
        )
        passport = handwriting_passport(resp, calibration)
        passport["event_start"] = ev["event_start"]
        passport["event_end"] = ev["event_end"]
        rows.append(passport)
    result = pd.DataFrame(rows)[[
        "event_start", "event_end", "verdict", "similarity", "spread",
        "mean_response_pct", "n_stations", "template_stations_used",
        "pattern_weather_like", "flatness_weather_like",
    ]]
    result.to_csv(output_path, index=False)
    n_weather = int((result["verdict"] == "weather").sum())
    print(f"Rigidity check: events={len(result)}, weather-like={n_weather}")
    n_template = len(calibration["template"])
    used = result["template_stations_used"].dropna()
    if len(used) and used.min() < 0.8 * n_template:
        print(
            f"WARNING: only {int(used.min())}/{n_template} template stations "
            "back some passports; the cuts were calibrated on the full "
            "template set and their false-dismissal rate no longer holds. "
            "Recalibrate on the reduced network before trusting verdicts."
        )
    for _, row in result.iterrows():
        print(f"  {row['event_start']}: {row['verdict']} "
              f"sim={row['similarity']} spread={row['spread']}")
    print("Saved:", output_path)
    return output_path, result
