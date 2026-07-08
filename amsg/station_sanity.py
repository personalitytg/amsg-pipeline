"""Station sanity mask: catch "valid timestamps, garbage rates".

NMDB stations sometimes report data that passes every coverage/NaN
filter while being instrumentally wrong: MXCO 2020-10-20/21 delivered
26% of its normal rate for two days at 99-100% coverage (some counter
sections off); ROME has full-day dropouts to ~zero; FSMT's winter rate
sags under snow. Such stretches silently poison fingerprints and
regressions (they produced the "mystery" negative OOS R2 in norm-v2).

Design rule: the mask is station-RELATIVE. A station is insane when IT
departs while the network does not:

    dev_i   = station / its own trailing median - 1
    resid_i = dev_i - median over stations of dev
    insane  = |rolling median of resid_i| > max(floor, n_sigma * MAD_i)

An absolute mask would blank every station during a real global event
(GLE, Forbush) - exactly the signal the pipeline exists to find. The
coincidence trigger (>=4 stations) is robust to garbage anyway; this
layer protects response measurement, templates and regressions.

Being station-relative is necessary but NOT sufficient: real global
events are not flat. The network fingerprint spans ~0.33-1.25 relative
response (measured, data/rigidity_calibration_2020.yaml), so during a
strong event the high- and low-fingerprint stations depart from the
network median by a large fraction of the event amplitude and a purely
relative threshold would mask exactly the most informative extremes.
Hence the network-activity tolerance: a station is only insane when its
residual exceeds BOTH its own noise threshold and `network_tolerance`
times the network's current common deviation. When the network is quiet
the tolerance is zero and behavior is unchanged; during an event the
allowance scales with the event itself, while a genuine fault (tens of
percent against an event of a few percent) still exceeds it.

The default multiplier (2.0) comes from the measured fingerprint: the
largest relative departure from the network median is ~0.65 (FSMT 1.245
vs median ~0.76), and the median itself shifts when a station fails or
drops out DURING an event, so the multiplier needs headroom above the
clean-case 0.65. The cost is honest: a subtle fault comparable in size
to the concurrent event is tolerated for its duration - such a fault is
indistinguishable from fingerprint variation by construction, and this
layer targets gross "garbage rate" faults.

Baseline freeze: a plain trailing baseline absorbs a long fault within
its window and the residual decays below threshold before the fault
ends (the 2-day MXCO fault was only masked for 20 of ~46 hours by the
one-pass prototype). The second pass recomputes each station's baseline
with pass-1-masked minutes excluded, so the fault cannot pull its own
baseline and stays masked for its full duration.
"""

from pathlib import Path

import pandas as pd

from .coincidence_scan import load_station_csv

DEFAULT_BASELINE_MINUTES = 4320   # trailing 3 days
DEFAULT_SMOOTH_MINUTES = 60
DEFAULT_FLOOR_PCT = 2.0
DEFAULT_N_SIGMA = 6.0
DEFAULT_MIN_RUN_MINUTES = 60
DEFAULT_NETWORK_TOLERANCE = 2.0


def _residual(frame: pd.DataFrame, baseline_minutes: int,
              smooth_minutes: int,
              baseline_source: pd.DataFrame | None = None,
              ) -> tuple[pd.DataFrame, pd.Series]:
    """Smoothed station-relative residual and smoothed network deviation.

    The baseline may be computed on a cleaned copy (baseline_source)
    while deviations are always measured on the original frame.
    """
    if baseline_source is None:
        baseline_source = frame
    baseline = baseline_source.rolling(
        f"{baseline_minutes}min", min_periods=baseline_minutes // 3
    ).median()
    dev = (frame / baseline - 1.0) * 100.0
    net = dev.median(axis=1)
    resid = dev.sub(net, axis=0)
    smooth_resid = resid.rolling(
        f"{smooth_minutes}min", min_periods=smooth_minutes // 2
    ).median()
    smooth_net = net.rolling(
        f"{smooth_minutes}min", min_periods=smooth_minutes // 2
    ).median()
    return smooth_resid, smooth_net


def _threshold(smooth: pd.DataFrame, floor_pct: float,
               n_sigma: float) -> pd.Series:
    sigma = 1.4826 * (smooth - smooth.median()).abs().median()
    return (n_sigma * sigma).clip(lower=floor_pct)


def _prune_short_runs(mask: pd.DataFrame, min_run_minutes: int) -> pd.DataFrame:
    """Keep only mask runs lasting at least min_run_minutes."""
    pruned = {}
    for st in mask.columns:
        flags = mask[st]
        groups = (flags != flags.shift()).cumsum()
        run_len = flags.groupby(groups).transform("size")
        pruned[st] = flags & (run_len >= min_run_minutes)
    return pd.DataFrame(pruned, index=mask.index)


def _flag(smooth: pd.DataFrame, net: pd.Series, threshold: pd.Series,
          network_tolerance: float) -> pd.DataFrame:
    """Insane = beyond own noise threshold AND beyond the network-activity
    tolerance. The tolerance is zero when the network is quiet, so it only
    matters during real global events (see module docstring)."""
    over_threshold = smooth.abs().gt(threshold, axis=1)
    tolerance = (network_tolerance * net.abs()).fillna(0.0)
    over_tolerance = smooth.abs().gt(tolerance, axis=0)
    return over_threshold & over_tolerance


def sanity_mask(
    frame: pd.DataFrame,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    smooth_minutes: int = DEFAULT_SMOOTH_MINUTES,
    floor_pct: float = DEFAULT_FLOOR_PCT,
    n_sigma: float = DEFAULT_N_SIGMA,
    min_run_minutes: int = DEFAULT_MIN_RUN_MINUTES,
    freeze_baseline: bool = True,
    network_tolerance: float = DEFAULT_NETWORK_TOLERANCE,
) -> pd.DataFrame:
    """Boolean mask (True = insane minute) per station.

    frame: minute-resolution counts, DatetimeIndex, one column per station.
    network_tolerance=0 restores the pure station-relative behavior
    (useful only for data known to contain no real events).
    """
    smooth, net = _residual(frame, baseline_minutes, smooth_minutes)
    threshold = _threshold(smooth, floor_pct, n_sigma)
    mask = _prune_short_runs(_flag(smooth, net, threshold, network_tolerance),
                             min_run_minutes)
    if not freeze_baseline or not mask.any().any():
        return mask
    # pass 2: exclude pass-1 minutes from the BASELINE so a long fault
    # cannot absorb itself; deviations are still measured on the raw
    # frame, thresholds are re-derived on clean residuals only
    smooth2, net2 = _residual(frame, baseline_minutes, smooth_minutes,
                              baseline_source=frame.where(~mask))
    threshold2 = _threshold(smooth2.where(~mask), floor_pct, n_sigma)
    return _prune_short_runs(_flag(smooth2, net2, threshold2, network_tolerance),
                             min_run_minutes)


def mask_intervals(mask: pd.DataFrame) -> pd.DataFrame:
    """Tidy list of masked intervals: station, start, end, duration."""
    rows = []
    for st in mask.columns:
        flags = mask[st]
        if not flags.any():
            continue
        groups = (flags != flags.shift()).cumsum()
        for _, g in flags[flags].groupby(groups[flags]):
            rows.append({
                "station": st,
                "start": g.index[0],
                "end": g.index[-1],
                "duration_minutes": int(
                    (g.index[-1] - g.index[0]).total_seconds() / 60 + 1
                ),
            })
    return pd.DataFrame(rows, columns=["station", "start", "end",
                                       "duration_minutes"])


def apply_mask(frame: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Masked minutes become NaN - downstream treats them as data holes."""
    return frame.where(~mask.reindex(frame.index, fill_value=False))


def run_station_sanity(
    csv_path: Path,
    output_path: Path | None = None,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    smooth_minutes: int = DEFAULT_SMOOTH_MINUTES,
    floor_pct: float = DEFAULT_FLOOR_PCT,
    n_sigma: float = DEFAULT_N_SIGMA,
    min_run_minutes: int = DEFAULT_MIN_RUN_MINUTES,
    network_tolerance: float = DEFAULT_NETWORK_TOLERANCE,
) -> tuple[Path, pd.DataFrame]:
    # The shared loader reindexes onto the minute grid, which also makes
    # min_run_minutes count minutes rather than surviving rows.
    frame = load_station_csv(Path(csv_path))

    mask = sanity_mask(
        frame,
        baseline_minutes=baseline_minutes,
        smooth_minutes=smooth_minutes,
        floor_pct=floor_pct,
        n_sigma=n_sigma,
        min_run_minutes=min_run_minutes,
        network_tolerance=network_tolerance,
    )
    intervals = mask_intervals(mask)
    if output_path is None:
        output_path = Path(csv_path).with_name(
            Path(csv_path).stem + "__sanity_mask.csv"
        )
    intervals.to_csv(output_path, index=False)

    frac = (mask.mean() * 100).sort_values(ascending=False)
    print(f"Station sanity: {len(intervals)} masked intervals")
    print("masked fraction of span per station (%):")
    for st, f in frac.items():
        if f > 0:
            print(f"  {st:6s} {f:6.3f}")
    print("Saved:", output_path)
    return output_path, intervals
