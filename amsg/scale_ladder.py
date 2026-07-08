"""Multi-timescale coincidence ladder.

Runs the coincidence scan over a grid of bin sizes so the search covers
transient durations from ~1 minute to ~half a day instead of a single
fixed scale. Every fixed analysis parameter is an implicit assumption
about the signal; the ladder removes the duration assumption.

Per scale:
- baseline window and guard gap grow with the bin (baseline ~24 bins,
  gap ~6 bins, floored at the 1-min-scale defaults),
- candidate events are scanned at that bin size,
- optionally, detection efficiency is measured by injecting bin-matched
  flat transients (duration = one bin) at the requested amplitudes.

Output: per-scale candidate CSVs plus a ladder summary table.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .coincidence_scan import (
    DEFAULT_MIN_STATIONS,
    DEFAULT_Z_THRESHOLD,
    load_station_csv,
    scan_coincidences,
)
from .sensitivity import _is_recovered, _pick_injection_times, inject_transient

DEFAULT_SCALES_MINUTES = [1, 5, 15, 60, 360]
MIN_BASELINE_MINUTES = 120
MAX_BASELINE_MINUTES = 7 * 24 * 60
MIN_GAP_MINUTES = 30
DEFAULT_CHECK_AMPLITUDES_PCT = [1.0, 2.0]
DEFAULT_CHECK_INJECTIONS = 8

# Per-scale z thresholds calibrated on 2019-10 (quiet month) to a
# zero-candidate background. Short scales are Poisson-dominated and work
# at 3 sigma; at 60 min real heliospheric variability enters and the
# threshold must rise to ~6. The 360-min isotropic channel does NOT
# converge with threshold (13-16 candidates at any z in 3.5..6): that
# regime is owned by ordinary solar-wind modulation of cosmic rays and
# needs an OMNI-informed normality model before its candidates mean
# anything. Treat 360-min results as experimental.
DEFAULT_SCALE_THRESHOLDS = {1: 3.0, 5: 3.0, 15: 3.5, 60: 6.0, 360: 6.0}


def scale_params(bin_minutes: int) -> dict:
    baseline = int(min(max(24 * bin_minutes, MIN_BASELINE_MINUTES), MAX_BASELINE_MINUTES))
    gap = int(max(6 * bin_minutes, MIN_GAP_MINUTES))
    return {
        "bin_minutes": int(bin_minutes),
        "baseline_minutes": baseline,
        "baseline_gap_minutes": gap,
    }


def _efficiency_at(
    frame: pd.DataFrame,
    scan_kwargs: dict,
    amplitude_pct: float,
    duration_minutes: int,
    injections: int,
    seed: int,
    baseline_events: pd.DataFrame | None = None,
) -> float:
    """Injection efficiency; injections avoid the frame's own background
    events (baseline_events), otherwise a background event near an
    injection start counts as a recovery — at 360-min scale on real data
    that alone produced "detected 5/6" at amplitudes the channel cannot
    see (measured, experiments/README.md)."""
    rng = np.random.default_rng(seed)
    warmup = (
        scan_kwargs["baseline_minutes"]
        + scan_kwargs["baseline_gap_minutes"]
        + scan_kwargs["bin_minutes"]
    )
    match_pad = max(30.0, scan_kwargs["bin_minutes"])
    try:
        times = _pick_injection_times(
            frame,
            injections,
            rng,
            duration_minutes,
            edge_guard_minutes=warmup,
            exclude_events=baseline_events,
            exclusion_pad_minutes=match_pad + scan_kwargs["bin_minutes"],
        )
    except ValueError:
        return float("nan")
    boosted = frame
    for start in times:
        boosted = inject_transient(
            boosted, start, duration_minutes, amplitude_pct / 100.0
        )
    events = scan_coincidences(boosted, **scan_kwargs)
    recovered = sum(
        _is_recovered(events, start, duration_minutes, match_pad) for start in times
    )
    return recovered / len(times) if times else float("nan")


def run_scale_ladder(
    csv_path: Path,
    output_dir: Path | None = None,
    scales_minutes: list[int] | None = None,
    z_threshold: float | None = None,
    min_stations: int = DEFAULT_MIN_STATIONS,
    check_amplitudes_pct: list[float] | None = None,
    check_injections: int = DEFAULT_CHECK_INJECTIONS,
    seed: int = 42,
    calibrate: bool = True,
):
    """z_threshold=None uses per-scale calibrated defaults."""
    csv_path = Path(csv_path)
    frame = load_station_csv(csv_path)
    scales = scales_minutes or DEFAULT_SCALES_MINUTES
    amplitudes = check_amplitudes_pct or DEFAULT_CHECK_AMPLITUDES_PCT

    if output_dir is None:
        output_dir = csv_path.parent / (csv_path.stem + "__ladder")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for scale in scales:
        params = scale_params(scale)
        scale_z = (
            z_threshold
            if z_threshold is not None
            else DEFAULT_SCALE_THRESHOLDS.get(scale, DEFAULT_Z_THRESHOLD)
        )
        scan_kwargs = {
            **params,
            "z_threshold": scale_z,
            "min_stations": min_stations,
        }
        events = scan_coincidences(frame, **scan_kwargs)
        events.to_csv(output_dir / f"candidates_scale{scale}min.csv", index=False)

        row = {
            "scale_minutes": scale,
            "z_threshold": scale_z,
            "baseline_minutes": params["baseline_minutes"],
            "gap_minutes": params["baseline_gap_minutes"],
            "candidates": len(events),
        }
        if calibrate:
            for amplitude in amplitudes:
                efficiency = _efficiency_at(
                    frame,
                    scan_kwargs,
                    amplitude,
                    duration_minutes=scale,
                    injections=check_injections,
                    seed=seed,
                    baseline_events=events,
                )
                row[f"eff_{amplitude:g}pct"] = (
                    round(efficiency, 3) if efficiency == efficiency else None
                )
        summary_rows.append(row)
        printable = ", ".join(
            f"{key}={value}" for key, value in row.items() if key != "scale_minutes"
        )
        print(f"scale {scale:>4} min: {printable}")

    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "ladder_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("Ladder summary saved:", summary_path)
    return summary_path, summary
