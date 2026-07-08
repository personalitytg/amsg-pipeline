"""Direct multi-station coincidence scan on NMDB count rates.

For each station, compute a robust z-score against its own rolling baseline
(rolling median, MAD-based sigma). Then scan for time bins where at least
`min_stations` stations deviate beyond `z_threshold` simultaneously and in
the same direction. Consecutive triggered bins are consolidated into
candidate events.

This is the GLE-alarm approach pointed at quiet-Sun periods: single-station
glitches cannot trigger it, and the common slow solar modulation is removed
by each station's own rolling baseline.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_BASELINE_MINUTES = 120
DEFAULT_BASELINE_GAP_MINUTES = 30
DEFAULT_Z_THRESHOLD = 3.0
DEFAULT_MIN_STATIONS = 4
DEFAULT_BIN_MINUTES = 5
IQR_TO_SIGMA = 1.349
EVENT_COLUMNS = [
    "event_id",
    "event_start",
    "event_end",
    "duration_minutes",
    "direction",
    "peak_stations",
    "stations_hit",
]


def robust_zscores(
    frame: pd.DataFrame,
    baseline_minutes: int,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    sigma_floor: float | None = None,
) -> pd.DataFrame:
    """Per-station robust z-score against a trailing rolling baseline.

    The baseline is estimated from a window that ends `baseline_gap_minutes`
    before each sample (past-only, with a guard gap). A centered baseline
    would absorb any excursion lasting a substantial fraction of the window,
    hiding exactly the sustained multi-hour events we care about (verified
    on GLE72, 2017-09-10, which a centered baseline misses entirely).

    Spread is IQR-based rather than MAD-based: MAD needs a second rolling
    pass over deviations, which doubles the warm-up during which z is NaN —
    at large bins that blinds the detector for days at the start of each
    data span. IQR comes from the same single window as the median.

    `sigma_floor` clips the rolling sigma from below, in the frame's own
    units. Magnetometer nights are so quiet that sigma drops to fractions
    of a nT and instrument-scale wiggles of ±2 nT turn into z of 7–14
    (INTERMAGNET attribution, c0002); the floor keeps z honest about the
    instrument. None (the default) preserves the neutron-monitor behavior
    exactly: count rates have no comparable quiet-floor problem.
    """
    window = max(3, int(baseline_minutes))
    gap = max(0, int(baseline_gap_minutes))
    rolling = frame.rolling(window, min_periods=window // 2)
    median = rolling.median()
    iqr = rolling.quantile(0.75) - rolling.quantile(0.25)
    baseline = median.shift(gap)
    sigma = (iqr / IQR_TO_SIGMA).shift(gap)
    sigma = sigma.replace(0.0, np.nan)
    if sigma_floor is not None:
        sigma = sigma.clip(lower=float(sigma_floor))
    return (frame - baseline) / sigma


def scan_coincidences(
    frame: pd.DataFrame,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    min_stations: int = DEFAULT_MIN_STATIONS,
    bin_minutes: int = DEFAULT_BIN_MINUTES,
    sigma_floor: float | None = None,
) -> pd.DataFrame:
    """Return candidate coincidence events from a Time-indexed station frame."""
    z = robust_zscores(
        frame, baseline_minutes, baseline_gap_minutes, sigma_floor=sigma_floor
    )
    if bin_minutes > 1:
        # Combine per-bin z-scores by the actual number of valid samples,
        # not the nominal bin width: input data may be coarser than 1 min
        # (NEST silently downgrades long requests) or have gaps, and
        # assuming bin_minutes samples would inflate z on such data.
        grouped = z.resample(f"{bin_minutes}min")
        z = grouped.mean() * np.sqrt(grouped.count())

    pos = (z >= z_threshold).sum(axis=1)
    neg = (z <= -z_threshold).sum(axis=1)
    n_valid = z.notna().sum(axis=1)

    triggered = pd.DataFrame(
        {
            "n_pos": pos,
            "n_neg": neg,
            "n_valid": n_valid,
        }
    )
    triggered["hit"] = (triggered["n_pos"] >= min_stations) | (
        triggered["n_neg"] >= min_stations
    )

    events = []
    current = None
    for ts, row in triggered.iterrows():
        if row["hit"]:
            direction = "up" if row["n_pos"] >= row["n_neg"] else "down"
            count = int(max(row["n_pos"], row["n_neg"]))
            if current is None:
                current = {
                    "start": ts,
                    "end": ts,
                    "direction": direction,
                    "peak_stations": count,
                    "bins": 1,
                }
            else:
                current["end"] = ts
                if count > current["peak_stations"]:
                    # direction follows the peak bin, not the first bin:
                    # a long event may open weakly in one direction and
                    # peak in the other
                    current["peak_stations"] = count
                    current["direction"] = direction
                current["bins"] += 1
        elif current is not None:
            events.append(current)
            current = None
    if current is not None:
        events.append(current)

    rows = []
    for idx, item in enumerate(events, start=1):
        start = item["start"]
        end = item["end"] + pd.Timedelta(minutes=bin_minutes)
        window = z.loc[item["start"]:item["end"]]
        # Only stations deviating in the EVENT's direction: an opposite-sign
        # excursion is not part of the coincidence and listing it would
        # overstate the event's station support.
        if item["direction"] == "up":
            hit = window.ge(z_threshold)
        else:
            hit = window.le(-z_threshold)
        stations_hit = sorted(col for col in window.columns if hit[col].any())
        rows.append(
            {
                "event_id": f"c{idx:04d}",
                "event_start": start.isoformat(),
                "event_end": end.isoformat(),
                "duration_minutes": item["bins"] * bin_minutes,
                "direction": item["direction"],
                "peak_stations": item["peak_stations"],
                "stations_hit": "|".join(stations_hit),
            }
        )
    # Explicit columns so an empty result still writes a header row:
    # "zero candidates" must stay distinguishable from a truncated file.
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def load_station_csv(path: Path, grid_minutes: int | None = 1) -> pd.DataFrame:
    """Load a wide station CSV onto a regular time grid.

    The rolling baseline and guard gap are row-based, so a missing row
    (NMDB omits minutes instead of sending NaN) would stretch the baseline
    window and shrink the gap in wall-clock time. Reindexing onto the full
    grid keeps rows == minutes; gaps become NaN rows, which every
    downstream consumer already treats as data holes.
    """
    df = pd.read_csv(path)
    if "Time" not in df.columns:
        raise ValueError(f"Missing Time column in {path}")
    df["Time"] = pd.to_datetime(df["Time"], utc=True, errors="coerce")
    df = df.dropna(subset=["Time"]).set_index("Time").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if grid_minutes and len(df):
        full_index = pd.date_range(
            df.index[0], df.index[-1], freq=f"{int(grid_minutes)}min"
        )
        df = df.reindex(full_index)
        df.index.name = "Time"
    return df


def run_coincidence_scan(
    csv_path: Path,
    output_path: Path | None = None,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    min_stations: int = DEFAULT_MIN_STATIONS,
    bin_minutes: int = DEFAULT_BIN_MINUTES,
):
    csv_path = Path(csv_path)
    frame = load_station_csv(csv_path)
    result = scan_coincidences(
        frame,
        baseline_minutes=baseline_minutes,
        baseline_gap_minutes=baseline_gap_minutes,
        z_threshold=z_threshold,
        min_stations=min_stations,
        bin_minutes=bin_minutes,
    )

    if output_path is None:
        output_path = csv_path.with_name(csv_path.stem + "__coincidences.csv")
    result.to_csv(output_path, index=False)

    print(
        f"Coincidence scan: stations={len(frame.columns)}, "
        f"bins={bin_minutes}min, z>={z_threshold}, "
        f"min_stations={min_stations}, events={len(result)}"
    )
    for _, row in result.head(20).iterrows():
        print(
            f"  {row['event_id']}: {row['event_start']} "
            f"dur={row['duration_minutes']}min dir={row['direction']} "
            f"peak_stations={row['peak_stations']}"
        )
    print("Saved:", output_path)
    return output_path, result
