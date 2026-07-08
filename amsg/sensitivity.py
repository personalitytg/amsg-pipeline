"""Injection-based sensitivity calibration for the coincidence scan.

Injects synthetic global transients of known amplitude into real
multi-station data, reruns the coincidence scan, and measures the fraction
recovered. The resulting efficiency curve turns a null result into an upper
limit: "transients stronger than X% would have been detected with
efficiency Y, and none were observed".

Injected profile: flat fractional increase on every station for `duration`
minutes. This is deliberately the simplest template; amplitude is expressed
as a fraction of each station's own count rate, so stations with different
absolute rates are treated uniformly.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .coincidence_scan import (
    DEFAULT_BASELINE_GAP_MINUTES,
    DEFAULT_BASELINE_MINUTES,
    DEFAULT_BIN_MINUTES,
    DEFAULT_MIN_STATIONS,
    DEFAULT_Z_THRESHOLD,
    load_station_csv,
    scan_coincidences,
)

DEFAULT_AMPLITUDES_PCT = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
DEFAULT_DURATION_MINUTES = 30
DEFAULT_INJECTIONS_PER_AMPLITUDE = 24
DEFAULT_INJECTIONS_PER_SCAN = 8
DEFAULT_MATCH_PAD_MINUTES = 30.0
EDGE_GUARD_MINUTES = 12 * 60
MIN_SPACING_MINUTES = 6 * 60


def _exclusion_intervals(
    events: pd.DataFrame | None, pad_minutes: float
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if events is None or events.empty:
        return []
    pad = pd.Timedelta(minutes=pad_minutes)
    starts = pd.to_datetime(events["event_start"], utc=True)
    ends = pd.to_datetime(events["event_end"], utc=True)
    return [(s - pad, e + pad) for s, e in zip(starts, ends)]


def _pick_injection_times(
    frame: pd.DataFrame,
    count: int,
    rng: np.random.Generator,
    duration_minutes: int,
    edge_guard_minutes: int = EDGE_GUARD_MINUTES,
    exclude_events: pd.DataFrame | None = None,
    exclusion_pad_minutes: float = DEFAULT_MATCH_PAD_MINUTES,
    min_valid_fraction: float = 0.5,
) -> list[pd.Timestamp]:
    """Pick well-separated injection start times away from data edges.

    `edge_guard_minutes` must cover the detector warm-up (baseline window +
    guard gap), otherwise injections land where z is still NaN and are
    unrecoverable regardless of amplitude.

    `exclude_events` (typically the no-injection scan of the same frame)
    keeps injections out of background events: an injection overlapping a
    background event is either swallowed by it (false miss with start
    matching) or trivially "recovered" by it (false hit with overlap
    matching) — either way the efficiency measurement stops being about
    the injection. Injection windows falling into data holes (valid
    fraction below `min_valid_fraction`) are rejected for the same reason.
    """
    index = frame.index
    lo = max(EDGE_GUARD_MINUTES, int(edge_guard_minutes))
    hi = len(index) - EDGE_GUARD_MINUTES - duration_minutes
    if hi <= lo:
        raise ValueError("Series too short for injection with edge guards.")
    exclusions = _exclusion_intervals(exclude_events, exclusion_pad_minutes)
    times: list[int] = []
    attempts = 0
    while len(times) < count and attempts < 2000:
        attempts += 1
        pos = int(rng.integers(lo, hi))
        if any(abs(pos - other) < MIN_SPACING_MINUTES for other in times):
            continue
        start = index[pos]
        end = index[pos + duration_minutes - 1]
        if any(s <= end and start <= e for s, e in exclusions):
            continue
        window = frame.iloc[pos:pos + duration_minutes]
        if float(window.notna().to_numpy().mean()) < min_valid_fraction:
            continue
        times.append(pos)
    if not times:
        raise ValueError(
            "No valid injection slots (edge guards, background events and "
            "data holes exclude the whole span)."
        )
    return [index[pos] for pos in sorted(times)]


def inject_transient(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    duration_minutes: int,
    amplitude_fraction: float,
) -> pd.DataFrame:
    end = start + pd.Timedelta(minutes=duration_minutes - 1)
    boosted = frame.copy()
    boosted.loc[start:end] = boosted.loc[start:end] * (1.0 + amplitude_fraction)
    return boosted


def _is_recovered(
    events: pd.DataFrame,
    injection_start: pd.Timestamp,
    duration_minutes: int,
    match_pad_minutes: float,
) -> bool:
    if events.empty:
        return False
    pad = pd.Timedelta(minutes=match_pad_minutes)
    lo = injection_start - pad
    hi = injection_start + pd.Timedelta(minutes=duration_minutes) + pad
    starts = pd.to_datetime(events["event_start"], utc=True)
    return bool(((starts >= lo) & (starts <= hi) & (events["direction"] == "up")).any())


def run_sensitivity(
    csv_path: Path,
    output_path: Path | None = None,
    amplitudes_pct: list[float] | None = None,
    duration_minutes: int = DEFAULT_DURATION_MINUTES,
    injections_per_amplitude: int = DEFAULT_INJECTIONS_PER_AMPLITUDE,
    injections_per_scan: int = DEFAULT_INJECTIONS_PER_SCAN,
    match_pad_minutes: float = DEFAULT_MATCH_PAD_MINUTES,
    seed: int = 42,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    min_stations: int = DEFAULT_MIN_STATIONS,
    bin_minutes: int = DEFAULT_BIN_MINUTES,
):
    csv_path = Path(csv_path)
    frame = load_station_csv(csv_path)
    rng = np.random.default_rng(seed)
    amplitudes = amplitudes_pct or DEFAULT_AMPLITUDES_PCT

    scan_kwargs = {
        "baseline_minutes": baseline_minutes,
        "baseline_gap_minutes": baseline_gap_minutes,
        "z_threshold": z_threshold,
        "min_stations": min_stations,
        "bin_minutes": bin_minutes,
    }

    baseline_events = scan_coincidences(frame, **scan_kwargs)
    print(
        f"Sensitivity: baseline events without injection: {len(baseline_events)} "
        f"(z>={z_threshold}, min_stations={min_stations})"
    )

    rows = []
    for amplitude in amplitudes:
        fraction = amplitude / 100.0
        recovered = 0
        injected = 0
        while injected < injections_per_amplitude:
            batch = min(injections_per_scan, injections_per_amplitude - injected)
            times = _pick_injection_times(
                frame, batch, rng, duration_minutes,
                exclude_events=baseline_events,
                exclusion_pad_minutes=match_pad_minutes + bin_minutes,
            )
            boosted = frame
            for start in times:
                boosted = inject_transient(boosted, start, duration_minutes, fraction)
            events = scan_coincidences(boosted, **scan_kwargs)
            for start in times:
                injected += 1
                if _is_recovered(events, start, duration_minutes, match_pad_minutes):
                    recovered += 1
        efficiency = recovered / injected if injected else 0.0
        rows.append(
            {
                "amplitude_pct": amplitude,
                "duration_minutes": duration_minutes,
                "injected": injected,
                "recovered": recovered,
                "efficiency": round(efficiency, 3),
            }
        )
        print(
            f"  amplitude={amplitude:.2f}% duration={duration_minutes}min "
            f"recovered={recovered}/{injected} efficiency={efficiency:.2f}"
        )

    result = pd.DataFrame(rows)
    if output_path is None:
        output_path = csv_path.with_name(csv_path.stem + "__sensitivity.csv")
    result.to_csv(output_path, index=False)
    print("Saved:", output_path)
    return output_path, result
