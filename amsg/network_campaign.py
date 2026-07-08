"""Month-by-month coincidence campaign over the NMDB archive.

For each month in the range:
1. fetch 1-minute data for the station list (station-wise, cached),
2. run the coincidence scan,
3. run the solar veto on any candidates,
4. verify detection efficiency with a quick injection check,
and append a row to the campaign summary. Per-month candidate lists are
saved alongside the summary.

The campaign output is the raw material for the final claim: over N
months of quiet-Sun data, no unexplained coincident transients above the
calibrated threshold were observed (or: the following candidates were).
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
    robust_zscores,
    scan_coincidences,
)
from .nmdb import fetch_nmdb_stationwise
from .sensitivity import _pick_injection_times, _is_recovered, inject_transient
from .solar_veto import fetch_omni_frame, summarize_event_conditions

DEFAULT_STATIONS = [
    "OULU", "APTY", "FSMT", "INVK", "IRKT", "TERA",
    "PWNK", "MXCO", "LMKS", "TXBY", "YKTK", "JUNG",
]
DEFAULT_CHECK_AMPLITUDE_PCT = 1.5
DEFAULT_CHECK_DURATION_MINUTES = 30
DEFAULT_CHECK_INJECTIONS = 8
MIN_STATIONS_WITH_DATA = 8


def month_starts(start_month: str, months: int) -> list[pd.Timestamp]:
    start = pd.Timestamp(start_month + "-01", tz="UTC")
    return [start + pd.DateOffset(months=i) for i in range(months)]


def _fetch_month_frame(
    project_root: Path,
    stations: list[str],
    month_start: pd.Timestamp,
) -> pd.DataFrame:
    month_end = month_start + pd.DateOffset(months=1)
    days = int((month_end - month_start).days)
    cache_dir = project_root / "data" / "cache" / "nmdb"
    df = fetch_nmdb_stationwise(
        stations=stations,
        start=month_start.to_pydatetime(),
        end=month_end.to_pydatetime(),
        tresolution=1,
        cache_dir=cache_dir,
    )
    if df.empty or "Time" not in df.columns:
        return pd.DataFrame()
    df["Time"] = pd.to_datetime(df["Time"], utc=True, errors="coerce")
    df = df.dropna(subset=["Time"]).set_index("Time").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Reindex to the full 1-minute grid: rolling baseline and guard gap are
    # row-based, so missing rows (NMDB omits them rather than sending NaN)
    # would stretch the baseline window and shrink the gap in wall-clock time.
    full_index = pd.date_range(
        month_start, month_end, freq="1min", inclusive="left", tz="UTC"
    )
    df = df.reindex(full_index)
    df.index.name = "Time"
    # Drop stations with poor coverage; with the full grid in place this is
    # coverage of the calendar month, not of the union of returned rows.
    coverage = df.notna().mean()
    df = df[[col for col in df.columns if coverage[col] >= 0.8]]
    return df


def _live_fraction(
    frame: pd.DataFrame,
    scan_kwargs: dict,
) -> float:
    """Fraction of bins where the trigger could actually fire.

    Each month is scanned independently, so the detector is blind during
    the baseline warm-up at the month start, and any bin where fewer than
    min_stations stations have a valid z cannot trigger regardless of
    what the sky does. "Efficiency 100%" is measured outside those bins
    (the edge guard skips them honestly); the live fraction is what turns
    the monthly zero into an exposure statement.
    """
    z = robust_zscores(
        frame,
        scan_kwargs["baseline_minutes"],
        scan_kwargs["baseline_gap_minutes"],
    )
    bin_minutes = scan_kwargs["bin_minutes"]
    if bin_minutes > 1:
        grouped = z.resample(f"{bin_minutes}min")
        z = grouped.mean() * np.sqrt(grouped.count())
    n_valid = z.notna().sum(axis=1)
    if not len(n_valid):
        return float("nan")
    return float((n_valid >= scan_kwargs["min_stations"]).mean())


def _efficiency_check(
    frame: pd.DataFrame,
    scan_kwargs: dict,
    amplitude_pct: float,
    duration_minutes: int,
    injections: int,
    seed: int,
    baseline_events: pd.DataFrame | None = None,
) -> float:
    rng = np.random.default_rng(seed)
    try:
        times = _pick_injection_times(
            frame, injections, rng, duration_minutes,
            exclude_events=baseline_events,
            exclusion_pad_minutes=30.0 + scan_kwargs["bin_minutes"],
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
        _is_recovered(events, start, duration_minutes, 30.0) for start in times
    )
    return recovered / len(times) if times else float("nan")


def run_network_campaign(
    project_root: Path,
    start_month: str,
    months: int,
    stations: list[str] | None = None,
    output_dir: Path | None = None,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    min_stations: int = DEFAULT_MIN_STATIONS,
    bin_minutes: int = DEFAULT_BIN_MINUTES,
    check_amplitude_pct: float = DEFAULT_CHECK_AMPLITUDE_PCT,
    check_duration_minutes: int = DEFAULT_CHECK_DURATION_MINUTES,
    check_injections: int = DEFAULT_CHECK_INJECTIONS,
    seed: int = 42,
):
    project_root = Path(project_root)
    stations = stations or DEFAULT_STATIONS
    if output_dir is None:
        output_dir = project_root / "data" / "campaign" / f"net_{start_month}_{months}m"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "campaign_summary.csv"

    scan_kwargs = {
        "baseline_minutes": baseline_minutes,
        "baseline_gap_minutes": baseline_gap_minutes,
        "z_threshold": z_threshold,
        "min_stations": min_stations,
        "bin_minutes": bin_minutes,
    }

    summary_rows = []
    for month_start in month_starts(start_month, months):
        label = month_start.strftime("%Y-%m")
        print(f"=== {label} ===")
        frame = _fetch_month_frame(project_root, stations, month_start)
        if frame.empty or len(frame.columns) < MIN_STATIONS_WITH_DATA:
            print(
                f"  insufficient stations with data "
                f"({0 if frame.empty else len(frame.columns)}), skipping"
            )
            summary_rows.append(
                {
                    "month": label,
                    "n_stations": 0 if frame.empty else len(frame.columns),
                    "candidates": None,
                    "quiet_candidates": None,
                    "efficiency_check": None,
                    "live_fraction": None,
                    "status": "skipped_no_data",
                }
            )
            pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
            continue

        events = scan_coincidences(frame, **scan_kwargs)
        events_path = output_dir / f"candidates_{label}.csv"
        events.to_csv(events_path, index=False)

        quiet_count = 0
        status = "ok"
        if not events.empty:
            month_end = month_start + pd.DateOffset(months=1)
            cache_dir = project_root / "data" / "cache" / "hapi"
            try:
                omni = fetch_omni_frame(
                    cache_dir,
                    (month_start - pd.Timedelta(hours=12)).to_pydatetime(),
                    (month_end + pd.Timedelta(hours=12)).to_pydatetime(),
                )
                veto_rows = []
                for _, event in events.iterrows():
                    summary = summarize_event_conditions(
                        omni, event["event_start"], event["event_end"]
                    )
                    summary["event_id"] = event["event_id"]
                    veto_rows.append(summary)
                veto = pd.DataFrame(veto_rows)
                veto.to_csv(output_dir / f"solar_veto_{label}.csv", index=False)
                quiet_count = int((veto["solar_quiet"] == True).sum())  # noqa: E712
            except Exception as exc:
                # A month with candidates but no veto must not read as "ok":
                # the quiet/vetoed split is exactly what the claim rests on.
                print(f"  solar veto failed: {exc}")
                quiet_count = None
                status = "veto_failed"

        efficiency = _efficiency_check(
            frame,
            scan_kwargs,
            check_amplitude_pct,
            check_duration_minutes,
            check_injections,
            seed,
            baseline_events=events,
        )
        live_fraction = _live_fraction(frame, scan_kwargs)

        print(
            f"  stations={len(frame.columns)} candidates={len(events)} "
            f"quiet_candidates={quiet_count} "
            f"efficiency@{check_amplitude_pct}%={efficiency:.2f} "
            f"live={live_fraction:.4f} status={status}"
        )
        summary_rows.append(
            {
                "month": label,
                "n_stations": len(frame.columns),
                "candidates": len(events),
                "quiet_candidates": quiet_count,
                "efficiency_check": round(efficiency, 3)
                if efficiency == efficiency
                else None,
                "live_fraction": round(live_fraction, 4)
                if live_fraction == live_fraction
                else None,
                "status": status,
            }
        )
        # Rewrite the summary after every month: a crash mid-campaign must
        # not cost the rows already computed (candidates CSVs alone don't
        # carry n_stations/efficiency).
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(summary_path, index=False)
    print("Campaign summary saved:", summary_path)
    return summary_path, summary
