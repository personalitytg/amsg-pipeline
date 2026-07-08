"""Hardened coincidence channel for the INTERMAGNET (second) network.

Magnetometers are globally coherent always (Sq, ring current,
pulsations): the NMDB scanner out of the box finds ~550 candidates per
quiet month on raw H (part 8 pilot). This module packages the working
channel measured in parts 8–9 of the experiment journal:

1. **Norm v1 = H − β·SYM-H** (external driver only — never neighbors,
   the LOO lesson of norm-v2 part 1). β is fitted per observatory on a
   preceding fit period, on band-passed series (the scanner's own
   trailing-baseline view), so it is out-of-sample for the scan period.
   The fit removes the trailing Sq template first (fit ONLY): the
   band-pass does not flatten the steep Sq slopes and a contaminated
   fit biases β low by up to ~2x (module validation). At scan time the
   Sq template is deliberately NOT subtracted: measured on October
   2019, it makes the short channel worse (32 → 39 hardened candidates
   — sigma shrinks, the residual common mode is exposed; same mechanism
   as the AR norm on neutron monitors).
2. **Hardened thresholds** z≥6, ≥6 of 8: the canonical NM channel
   (z≥3, ≥4) is not viable on magnetometers under any v1 norm
   (~550 events/month).
3. **Sigma floor in nT**: magnetometer nights drop the rolling sigma to
   fractions of a nT, and instrument-scale ±2 nT wiggles turn into
   z 7–14 (attribution, c0002). The floor keeps z honest.
4. **Sign-structure cut**: a global scalar signal cannot drive stations
   in opposite directions at high sigma. Any station with an
   opposite-sign |z| ≥ `opposite_z` in the event window flags the event
   as a (regional/asymmetric) current-system structure — c0002 (HER
   +11σ against a "down" network) and c0004 (BOU/TUC +21σ positive bay)
   are cut by this alone, no OMNI needed. The cut is measured strictly
   IN-WINDOW. A second, padded measurement is REPORTED but does not
   cut: the opposite peak over the window padded by `sign_pad_bins`
   bins, counted only for stations already opposite in-window at
   ≥ `pad_corroboration_z` (`sign_structure_padded` column). It names
   the boundary-crossing structures the in-window cut misses — the
   Jan-2020 soft pair (journal part 13) had CNB at −5.78 two bins
   before the window and −4.93 inside it. Making the padded
   measurement a CUT was measured and rejected in part 14: a raw pad
   eats 14/16 flat injections at any amplitude (quiet magnetometer
   background routinely spikes single stations to |z| 5–9 — the same
   reason the solo channel needs ≥6 of 8 at z≥6), and even the
   corroborated version costs ~6 п.п. of joint cross-network
   efficiency (60% → 54%) — structural dead time whenever a real
   signal overlaps a background current structure. As a report it
   closes the same attribution gap at zero exposure cost.
5. **Raw-support guard**: the candidate must exist in the RAW data —
   the median band-passed raw response of the hit stations must carry
   the event's sign and at least `raw_min_nt`. c0003 exists only in the
   corrected series (β·SYM-H stamped a fictitious coherent "up" when
   the index moved and the network did not — the index caveat, live);
   its raw support is ~+0.4 nT against a 2 nT instrument-noise scale.

Events that survive the cuts go to the standard veto chain
(`solar_veto` closes fast-stream/storm intervals; measured to transfer
to this network without modification).

Scope of the guarantee (measured, journal part 11): SYM-H is itself
built from low-latitude magnetometers (HON KAK HER of its 4 base
observatories sit inside the pilot network), so a signal that projects
onto the Dst construction like a global scalar is absorbed by the
β·SYM-H term into a mixed-sign residual pattern — at most 5 of 8
stations move the same way, and index-consistent injections through
the full chain recover 0/16 at ANY amplitude (template-only control:
16/16). This channel therefore detects signals that do NOT mimic the
index projection (structured, regionally asymmetric, threshold
~0.05% H); the Dst-like global-scalar class belongs to the
cross-network layer (neutron monitors are immune to the index
subtraction). An out-of-network index proxy would not change this —
any magnetometer index absorbs that class the same way.

CLI:
    python -m amsg intermagnet_scan --csv <fit+scan wide CSVs...> \
        --scan-start 2019-10-01
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .coincidence_scan import (
    load_station_csv,
    robust_zscores,
    scan_coincidences,
)
from .solar_veto import fetch_omni_frame

DEFAULT_Z_THRESHOLD = 6.0
DEFAULT_MIN_STATIONS = 6
DEFAULT_BIN_MINUTES = 5
DEFAULT_BASELINE_MINUTES = 120
DEFAULT_BASELINE_GAP_MINUTES = 30
DEFAULT_SIGMA_FLOOR_NT = 1.0
DEFAULT_OPPOSITE_Z = 5.0
DEFAULT_SIGN_PAD_BINS = 2
DEFAULT_PAD_CORROBORATION_Z = 4.0
DEFAULT_RAW_MIN_NT = 2.0
SQ_TEMPLATE_DAYS = 28
SQ_TEMPLATE_GUARD_DAYS = 2
MIN_FIT_DAYS = 21
SYM_INTERPOLATE_LIMIT_MIN = 10

CUT_COLUMNS = [
    "opposite_max_z",
    "opposite_station",
    "opposite_padded_z",
    "opposite_padded_station",
    "sign_structure_padded",
    "raw_support_nt",
    "raw_support_stations",
    "cut_sign_structure",
    "cut_raw_support",
    "survives_cuts",
]


def bandpass(
    series: pd.Series,
    window_minutes: int = DEFAULT_BASELINE_MINUTES,
    gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
) -> pd.Series:
    """The scanner's own view: deviation from the trailing rolling median."""
    base = series.rolling(
        window_minutes, min_periods=window_minutes // 2
    ).median()
    return series - base.shift(gap_minutes)


def trailing_sq_template(
    frame: pd.DataFrame,
    template_days: int = SQ_TEMPLATE_DAYS,
    guard_days: int = SQ_TEMPLATE_GUARD_DAYS,
) -> pd.DataFrame:
    """Trailing Sq daily profile: per observatory, per minute-of-day, the
    median deviation from a centered 24-h median over `template_days`
    days ending `guard_days` before the current day (causal with a guard
    against the centered median peeking forward)."""
    start = frame.index[0].normalize()
    end = ((frame.index[-1] + pd.Timedelta(days=1)).normalize()
           - pd.Timedelta(minutes=1))
    idx = pd.date_range(start, end, freq="1min")
    padded = frame.reindex(idx)
    dev = padded - padded.rolling(1440, center=True, min_periods=720).median()
    n_days = len(padded) // 1440
    out = pd.DataFrame(index=padded.index, columns=padded.columns,
                       dtype=float)
    for obs in padded.columns:
        daily = pd.DataFrame(dev[obs].to_numpy().reshape(n_days, 1440))
        tmpl = (daily.rolling(template_days, min_periods=template_days // 2)
                .median()
                .shift(guard_days))
        out[obs] = tmpl.to_numpy().reshape(-1)
    return out.reindex(frame.index)


def fit_sym_betas(
    frame: pd.DataFrame,
    symh: pd.Series,
    fit_end: pd.Timestamp,
    window_minutes: int = DEFAULT_BASELINE_MINUTES,
    gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    remove_sq_for_fit: bool = True,
) -> pd.DataFrame:
    """Per-observatory SYM-H coefficient from band-passed series before
    `fit_end` (out-of-sample for the scan period that follows).

    The fit removes the trailing Sq template from H first (fit ONLY —
    the scan-time correction stays β·SYM-H alone): the 120-min band-pass
    does not flatten the steep morning/evening Sq slopes, and fitting on
    Sq-contaminated series biases β low by up to ~2x at European local
    times (measured in the module validation; part 9 fitted this way).
    With the template in the fit, the first `template_days + guard_days`
    days of the fit period carry no usable samples — give the fit a full
    month when possible.
    """
    if remove_sq_for_fit:
        target = frame - trailing_sq_template(frame)
    else:
        target = frame
    bp_sym = bandpass(symh, window_minutes, gap_minutes).loc[:fit_end]
    rows = {}
    for obs in frame.columns:
        y = bandpass(target[obs], window_minutes, gap_minutes).loc[:fit_end]
        pair = pd.concat({"x": bp_sym, "y": y}, axis=1).dropna()
        if len(pair) < 2 or float(pair["x"].std()) == 0.0:
            raise ValueError(
                f"Cannot fit beta for {obs}: {len(pair)} usable fit "
                f"samples before {fit_end}. With the Sq-cleaned fit the "
                f"first ~{SQ_TEMPLATE_DAYS // 2 + SQ_TEMPLATE_GUARD_DAYS} "
                f"days of the fit period are template warm-up."
            )
        beta = float(np.polyfit(pair["x"], pair["y"], 1)[0])
        r = float(pair["x"].corr(pair["y"]))
        rows[obs] = {"beta": beta, "r_fit": r, "n_fit": len(pair)}
    return pd.DataFrame(rows).T


def subtract_sym(
    frame: pd.DataFrame, symh: pd.Series, betas: pd.Series
) -> pd.DataFrame:
    corrected = frame.copy()
    for obs in corrected.columns:
        corrected[obs] = corrected[obs] - betas[obs] * symh
    return corrected


def structural_cuts(
    events: pd.DataFrame,
    corrected: pd.DataFrame,
    raw: pd.DataFrame,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    bin_minutes: int = DEFAULT_BIN_MINUTES,
    sigma_floor: float | None = DEFAULT_SIGMA_FLOOR_NT,
    opposite_z: float = DEFAULT_OPPOSITE_Z,
    raw_min_nt: float = DEFAULT_RAW_MIN_NT,
    sign_pad_bins: int = DEFAULT_SIGN_PAD_BINS,
    pad_corroboration_z: float = DEFAULT_PAD_CORROBORATION_Z,
) -> pd.DataFrame:
    """Append the sign-structure and raw-support columns to a scan result.

    `corrected` is the frame the events were scanned on; `raw` is the
    same span before the norm subtraction. Both cuts report their
    numbers even when they pass — a verdict without the measurement
    behind it is not reviewable.

    Sign-structure windowing: the CUT uses the in-window opposite peak
    only (part-10 semantics — exposure is not spent on neighbors). The
    padded corroborated peak is reported alongside
    (`opposite_padded_z`, `sign_structure_padded`): per station, the
    peak over the window padded by `sign_pad_bins` bins on each side
    (clipped to the scan span), counted only for stations whose
    in-window opposite z is already ≥ `pad_corroboration_z` — it names
    boundary-crossing current structures for attribution. Part 14
    measured why it must not cut: a raw pad eats 14/16 injections
    (quiet background spikes single stations to |z| 5–9), and even
    corroborated it costs ~6 п.п. joint cross-network efficiency —
    dead time whenever a signal overlaps a background structure. The
    raw-support guard stays on the un-padded window — it measures the
    event itself.
    """
    result = events.copy()
    for col in CUT_COLUMNS:
        result[col] = None
    if result.empty:
        return result

    z1 = robust_zscores(
        corrected, baseline_minutes, baseline_gap_minutes,
        sigma_floor=sigma_floor,
    )
    grouped = z1.resample(f"{bin_minutes}min")
    z5 = grouped.mean() * np.sqrt(grouped.count())

    raw_bp = pd.DataFrame(
        {
            obs: bandpass(raw[obs], baseline_minutes, baseline_gap_minutes)
            for obs in raw.columns
        }
    )

    for idx, ev in result.iterrows():
        start = pd.Timestamp(ev["event_start"])
        # event_end is exclusive (start + bins * bin_minutes)
        last_bin = (
            pd.Timestamp(ev["event_end"]) - pd.Timedelta(minutes=bin_minutes)
        )
        sign = 1.0 if ev["direction"] == "up" else -1.0
        pad = pd.Timedelta(minutes=sign_pad_bins * bin_minutes)

        # 1) sign structure: the cut fires on the strongest opposite
        #    5-min z strictly IN-WINDOW; the padded corroborated peak
        #    is reported for attribution, it does not cut (part 14)
        opp_in = (-sign * z5.loc[start:last_bin]).max()
        opp_pad_all = (-sign * z5.loc[start - pad:last_bin + pad]).max()
        opp_pad = opp_pad_all.where(
            opp_in >= pad_corroboration_z, opp_in
        )
        opp_station = opp_in.idxmax() if opp_in.notna().any() else None
        opp_max = float(opp_in.max()) if opp_in.notna().any() else np.nan
        pad_station = opp_pad.idxmax() if opp_pad.notna().any() else None
        pad_max = float(opp_pad.max()) if opp_pad.notna().any() else np.nan
        cut_sign = bool(np.isfinite(opp_max) and opp_max >= opposite_z)
        flag_padded = bool(np.isfinite(pad_max) and pad_max >= opposite_z)

        # 2) raw support: the hit stations' median raw band-passed response
        #    must carry the event's sign and the instrument-noise scale
        hit = [s for s in str(ev["stations_hit"]).split("|") if s]
        raw_window = raw_bp.loc[
            start:pd.Timestamp(ev["event_end"]) - pd.Timedelta(minutes=1)
        ]
        responses = raw_window[hit].mean() if hit else pd.Series(dtype=float)
        support = float((sign * responses).median()) if len(responses) else np.nan
        n_support = int((sign * responses >= raw_min_nt).sum())
        cut_raw = bool(not np.isfinite(support) or support < raw_min_nt)

        result.loc[idx, "opposite_max_z"] = (
            round(opp_max, 2) if np.isfinite(opp_max) else None
        )
        result.loc[idx, "opposite_station"] = opp_station
        result.loc[idx, "opposite_padded_z"] = (
            round(pad_max, 2) if np.isfinite(pad_max) else None
        )
        result.loc[idx, "opposite_padded_station"] = pad_station
        result.loc[idx, "sign_structure_padded"] = flag_padded
        result.loc[idx, "raw_support_nt"] = (
            round(support, 2) if np.isfinite(support) else None
        )
        result.loc[idx, "raw_support_stations"] = n_support
        result.loc[idx, "cut_sign_structure"] = cut_sign
        result.loc[idx, "cut_raw_support"] = cut_raw
        result.loc[idx, "survives_cuts"] = not (cut_sign or cut_raw)
    return result


def run_intermagnet_scan(
    csv_paths: list[Path],
    scan_start,
    project_root: Path,
    output_path: Path | None = None,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    min_stations: int = DEFAULT_MIN_STATIONS,
    bin_minutes: int = DEFAULT_BIN_MINUTES,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    sigma_floor: float | None = DEFAULT_SIGMA_FLOOR_NT,
    opposite_z: float = DEFAULT_OPPOSITE_Z,
    raw_min_nt: float = DEFAULT_RAW_MIN_NT,
    sign_pad_bins: int = DEFAULT_SIGN_PAD_BINS,
    pad_corroboration_z: float = DEFAULT_PAD_CORROBORATION_Z,
    symh_series: pd.Series | None = None,
):
    """Scan the hardened magnetometer channel over `scan_start`-onward.

    `csv_paths` are wide H CSVs (intermagnet_demo output) that together
    cover the fit period (everything before `scan_start`, β fit) and the
    scan period. `symh_series` lets tests inject a synthetic index; by
    default SYM-H comes from the OMNI HAPI cache.
    """
    scan_start = pd.to_datetime(scan_start, utc=True)
    frames = [load_station_csv(Path(p)) for p in csv_paths]
    frame = pd.concat(frames)
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()
    full_idx = pd.date_range(frame.index[0], frame.index[-1], freq="1min")
    frame = frame.reindex(full_idx)
    frame.index.name = "Time"

    fit_days = (scan_start - frame.index[0]).total_seconds() / 86400.0
    if fit_days < MIN_FIT_DAYS:
        print(
            f"WARNING: only {fit_days:.1f} days before scan_start for the "
            f"beta fit (<{MIN_FIT_DAYS}); the coefficients will be noisy."
        )

    if symh_series is None:
        omni = fetch_omni_frame(
            Path(project_root) / "data" / "cache" / "hapi",
            frame.index[0].to_pydatetime(),
            (frame.index[-1] + pd.Timedelta(days=1)).to_pydatetime(),
            chunk_days=7,
        )
        symh_series = omni["SYM_H"].resample("1min").mean()
    symh = (
        symh_series.reindex(frame.index)
        .interpolate(limit=SYM_INTERPOLATE_LIMIT_MIN)
    )
    sym_cov = float(symh.notna().mean())

    fit_end = scan_start - pd.Timedelta(minutes=1)
    betas_df = fit_sym_betas(
        frame, symh, fit_end, baseline_minutes, baseline_gap_minutes
    )
    corrected = subtract_sym(frame, symh, betas_df["beta"])

    scan_frame = corrected.loc[scan_start:]
    raw_frame = frame.loc[scan_start:]
    events = scan_coincidences(
        scan_frame,
        baseline_minutes=baseline_minutes,
        baseline_gap_minutes=baseline_gap_minutes,
        z_threshold=z_threshold,
        min_stations=min_stations,
        bin_minutes=bin_minutes,
        sigma_floor=sigma_floor,
    )
    result = structural_cuts(
        events,
        scan_frame,
        raw_frame,
        baseline_minutes=baseline_minutes,
        baseline_gap_minutes=baseline_gap_minutes,
        bin_minutes=bin_minutes,
        sigma_floor=sigma_floor,
        opposite_z=opposite_z,
        raw_min_nt=raw_min_nt,
        sign_pad_bins=sign_pad_bins,
        pad_corroboration_z=pad_corroboration_z,
    )

    if output_path is None:
        first = Path(csv_paths[-1])
        output_path = first.with_name(first.stem + "__hardened_events.csv")
    result.to_csv(output_path, index=False)

    n_survive = int((result["survives_cuts"] == True).sum())  # noqa: E712
    print(
        f"INTERMAGNET hardened scan: obs={len(frame.columns)}, "
        f"scan {scan_start.date()}..{frame.index[-1].date()}, "
        f"z>={z_threshold}, min_stations={min_stations}, "
        f"sigma_floor={sigma_floor} nT, SYM-H coverage {sym_cov:.3f}"
    )
    print(f"{'obs':5s} {'beta':>7s} {'r_fit':>7s} {'n_fit':>8s}")
    for obs, row in betas_df.iterrows():
        print(
            f"{obs:5s} {row['beta']:7.3f} {row['r_fit']:7.3f} "
            f"{int(row['n_fit']):8d}"
        )
    print(
        f"events: {len(result)}, cut by sign structure "
        f"{int((result['cut_sign_structure'] == True).sum())}, "  # noqa: E712
        f"by raw support {int((result['cut_raw_support'] == True).sum())}, "  # noqa: E712
        f"survive cuts: {n_survive}"
    )
    for _, row in result.iterrows():
        flags = []
        if row["cut_sign_structure"]:
            flags.append(
                f"SIGN({row['opposite_station']} z={row['opposite_max_z']})"
            )
        if row["cut_raw_support"]:
            flags.append(f"RAW({row['raw_support_nt']} nT)")
        if flags:
            verdict = " ".join(flags)
        elif row["sign_structure_padded"]:
            verdict = (
                f"survives (padded sign flag: "
                f"{row['opposite_padded_station']} "
                f"z={row['opposite_padded_z']}) -> solar_veto"
            )
        else:
            verdict = "survives -> solar_veto"
        print(
            f"  {row['event_id']}: {row['event_start']} "
            f"dur={row['duration_minutes']}min dir={row['direction']} "
            f"peak={row['peak_stations']} | {verdict}"
        )
    if n_survive:
        print(
            "Next: run solar_veto --events-file on this output; "
            "survivors of the veto are candidates."
        )
    print("Saved:", output_path)
    return output_path, result
