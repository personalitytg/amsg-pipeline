"""Slow-drift check: station level wander the trailing mask cannot see.

The station-sanity mask compares each minute against a 3-day trailing
baseline, so a fault that develops slower than the baseline window is
absorbed into it and never flagged. This module is the
complementary long-horizon check: window-median levels per station,
normalized by the station's own span median, with the cross-station
median subtracted so that common modulation (solar cycle, seasonal)
cancels. What remains is station-specific level history.

Two statistics per station:
- max_step_pct: largest level change between consecutive windows -
  catches steps (hardware/config changes);
- wander_pct:   max minus min level anomaly over the span - catches
  slow drifts that never take a single large step.

This is a REPORT, not a mask: a drifting station is still usable for
coincidence detection (the trailing baseline adapts within days); the
flags matter for level-sensitive work - fingerprints, regressions,
cross-year comparisons - where the sane response is to drop or detrend
the flagged station.

Validated violator (2019-2020, experiments/station_drift_2019_2020*):
FSMT - 7.76% wander, the sole flag over the two years, snow on the
detector accumulating over months. The norm-v2-era suspicion of a
"TXBY +5% level step in December 2019" is REFUTED by this module on
the data: TXBY's largest month-to-month step is 0.78% and its span
wander only 1.90% (a smooth ~+1.5% rise over Sep-2019..Mar-2020, not
a step). A number without a saved artifact was not a result.
"""

from pathlib import Path

import pandas as pd

from .coincidence_scan import load_station_csv

DEFAULT_WINDOW_DAYS = 30
DEFAULT_STEP_THRESHOLD_PCT = 2.0
DEFAULT_WANDER_THRESHOLD_PCT = 3.0
DEFAULT_MIN_WINDOW_COVERAGE = 0.5


def level_anomalies(
    frame: pd.DataFrame,
    window_days: int = DEFAULT_WINDOW_DAYS,
    min_window_coverage: float = DEFAULT_MIN_WINDOW_COVERAGE,
) -> pd.DataFrame:
    """Per-window station level anomaly (%), common mode removed.

    Rows: window start; columns: stations. Windows where a station has
    less than min_window_coverage valid minutes give NaN for it.
    """
    grouped = frame.resample(f"{window_days}D")
    levels = grouped.median()
    coverage = grouped.count() / (window_days * 24 * 60)
    levels = levels.where(coverage >= min_window_coverage)
    # station's own span median -> level index around 1.0
    index = levels / levels.median()
    # cross-station median removes common modulation
    anomaly = index.sub(index.median(axis=1), axis=0) * 100.0
    return anomaly


def drift_report(
    frame: pd.DataFrame,
    window_days: int = DEFAULT_WINDOW_DAYS,
    step_threshold_pct: float = DEFAULT_STEP_THRESHOLD_PCT,
    wander_threshold_pct: float = DEFAULT_WANDER_THRESHOLD_PCT,
    min_window_coverage: float = DEFAULT_MIN_WINDOW_COVERAGE,
) -> pd.DataFrame:
    """Per-station drift statistics, sorted by severity."""
    anomaly = level_anomalies(frame, window_days, min_window_coverage)
    rows = []
    for st in anomaly.columns:
        series = anomaly[st].dropna()
        if len(series) < 3:
            rows.append({
                "station": st, "n_windows": len(series),
                "wander_pct": None, "max_step_pct": None,
                "step_at": None, "flagged": None,
            })
            continue
        steps = series.diff().dropna()
        max_step = float(steps.abs().max())
        step_at = steps.abs().idxmax()
        wander = float(series.max() - series.min())
        rows.append({
            "station": st,
            "n_windows": len(series),
            "wander_pct": round(wander, 2),
            "max_step_pct": round(max_step, 2),
            "step_at": step_at.strftime("%Y-%m"),
            "flagged": bool(
                max_step > step_threshold_pct or wander > wander_threshold_pct
            ),
        })
    report = pd.DataFrame(rows)
    return report.sort_values(
        ["flagged", "wander_pct"], ascending=[False, False], na_position="last"
    ).reset_index(drop=True)


def run_station_drift(
    csv_path: Path,
    output_path: Path | None = None,
    window_days: int = DEFAULT_WINDOW_DAYS,
    step_threshold_pct: float = DEFAULT_STEP_THRESHOLD_PCT,
    wander_threshold_pct: float = DEFAULT_WANDER_THRESHOLD_PCT,
    min_window_coverage: float = DEFAULT_MIN_WINDOW_COVERAGE,
) -> tuple[Path, pd.DataFrame]:
    frame = load_station_csv(Path(csv_path))
    report = drift_report(
        frame,
        window_days=window_days,
        step_threshold_pct=step_threshold_pct,
        wander_threshold_pct=wander_threshold_pct,
        min_window_coverage=min_window_coverage,
    )
    if output_path is None:
        output_path = Path(csv_path).with_name(
            Path(csv_path).stem + "__station_drift.csv"
        )
    report.to_csv(output_path, index=False)

    flagged = report[report["flagged"] == True]  # noqa: E712
    print(f"Station drift: {len(flagged)} flagged of {len(report)} "
          f"(step>{step_threshold_pct}% or wander>{wander_threshold_pct}%, "
          f"{window_days}-day windows)")
    for _, row in report.iterrows():
        mark = "FLAG" if row["flagged"] else "    "
        print(f"  {mark} {row['station']:6s} wander={row['wander_pct']}% "
              f"max_step={row['max_step_pct']}% at {row['step_at']} "
              f"(n={row['n_windows']})")
    print("Saved:", output_path)
    return output_path, report
