"""Cross-network coincidence campaign: neutron monitors x INTERMAGNET.

The program's main prize (journal parts 11-12). Motivation, measured:

- The single-network magnetometer channel is structurally blind to a
  Dst-like global scalar (part 11: index-consistent injections recover
  0/16 at ANY amplitude - the beta*SYM-H norm absorbs the signal into a
  mixed-sign residual). Neutron monitors are immune to the index
  subtraction, so a two-network coincidence keeps sensitivity to a
  signal visible to both disciplines.
- Rarity multiplication lets both sides run softer-than-solo
  thresholds: the Q4-2019 pilot (part 12) measured 59% joint efficiency
  at NM 1% amplitude - twice below the NM solo knee of 1.5-2% - at a
  random-coincidence budget of ~0.07/quarter.

Working point (decision recorded in journal part 13):
**NM(z>=2.5, >=4 of 12) x MAG(z>=6, >=4 of 8 chain survivors), interval
gap <= 30 min.** Rationale: the softer NM(z>=2.0) grid buys 82%
efficiency but costs ~1/quarter of random pairs (~4/year) - the channel
stops being "every coincidence is precious" and becomes a standing
attribution queue; z>=2.5 keeps the expected yearly background near
0.3 while landing 59% at NM 1%. The NM(2.0, 4) grid stays in the
campaign output as a diagnostic row (background only, no headline).

The MAG side of a coincidence relaxes min_stations of the hardened solo
channel from 6 to 4: solo it must carry the whole false-alarm burden
(z>=6, >=6 of 8 -> 0 events/quarter), in coincidence mode the NM side
multiplies the rarity. Chain survivors only: norm (H - beta*SYM-H),
sigma floor, sign-structure and raw-support cuts all apply.

Every real coincidence gets a name (author's rule): the campaign runs
solar_veto over each pair inline and reports the verdict; pairs the
veto does not close are the attribution queue with top priority.

Per month the campaign also measures the joint injection efficiency
(default: NM 1.0%, MAG 0.05%, 30-min flat bumps in both networks at the
same epochs, both sides must fire within the gap) - the null result
converts into an upper limit at the working point.

CLI:
    python -m amsg cross_campaign --start 2020-01 --months 12
"""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .coincidence_scan import scan_coincidences
from .intermagnet import fetch_intermagnet_observatorywise
from .intermagnet_scan import (
    DEFAULT_OPPOSITE_Z,
    DEFAULT_PAD_CORROBORATION_Z,
    DEFAULT_RAW_MIN_NT,
    DEFAULT_SIGMA_FLOOR_NT,
    DEFAULT_SIGN_PAD_BINS,
    fit_sym_betas,
    structural_cuts,
    subtract_sym,
)
from .network_campaign import DEFAULT_STATIONS, _fetch_month_frame
from .sensitivity import inject_transient
from .solar_veto import fetch_omni_frame, summarize_event_conditions

DEFAULT_OBSERVATORIES = ["ESK", "NGK", "BOU", "TUC", "HON", "KAK", "CNB", "HER"]

DEFAULT_NM_Z = 2.5
DEFAULT_NM_MIN_STATIONS = 4
NM_DIAGNOSTIC_Z = 2.0
DEFAULT_MAG_Z = 6.0
DEFAULT_MAG_MIN_STATIONS = 4
MAG_EXCLUSION_Z = 4.5

DEFAULT_GAP_MINUTES = 30.0
SHIFT_DAYS = [-14, -10, -7, -5, -3, 3, 5, 7, 10, 14]

DEFAULT_FIT_DAYS = 56
DEFAULT_N_EPOCHS = 8
DEFAULT_NM_INJECT_PCT = 1.0
DEFAULT_MAG_INJECT_PCT = 0.05
DEFAULT_INJECT_DURATION_MIN = 30
EPOCH_EXCLUSION_PAD_MIN = 90
EPOCH_EDGE_HOURS = 12

NM_BASELINE_MINUTES = 120
NM_BASELINE_GAP_MINUTES = 30
BIN_MINUTES = 5


def _intervals(events: pd.DataFrame) -> list[tuple]:
    return [
        (pd.Timestamp(r["event_start"]), pd.Timestamp(r["event_end"]))
        for _, r in events.iterrows()
    ]


def match_coincidences(
    events_a: pd.DataFrame,
    events_b: pd.DataFrame,
    gap_minutes: float = DEFAULT_GAP_MINUTES,
    shift: pd.Timedelta | None = None,
    span: tuple | None = None,
) -> list[tuple]:
    """Index pairs (iloc_a, iloc_b) of events whose interval gap is
    <= gap_minutes. One A-event joins at most one coincidence.

    `shift` displaces the B list circularly inside `span`
    (= (start, end) timestamps) - the empirical null of the campaign.
    """
    iv_b = _intervals(events_b)
    if shift is not None:
        if span is None:
            raise ValueError("circular shift needs the span (start, end)")
        span_start, span_end = span
        length = span_end - span_start
        iv_b = [
            (span_start + (s - span_start + shift) % length,
             span_start + (e - span_start + shift) % length)
            for s, e in iv_b
        ]
    gap = pd.Timedelta(minutes=gap_minutes)
    pairs = []
    for i_a, (s_a, e_a) in enumerate(_intervals(events_a)):
        for i_b, (s_b, e_b) in enumerate(iv_b):
            if max(s_a, s_b) - min(e_a, e_b) <= gap:
                pairs.append((i_a, i_b))
                break
    return pairs


def analytic_expected(
    n_a: int, n_b: int, gap_minutes: float, span_minutes: float
) -> float:
    """Random-coincidence budget n_a * n_b * 2W / T (events treated as
    points, W = gap window)."""
    if span_minutes <= 0:
        return float("nan")
    return n_a * n_b * 2.0 * gap_minutes / span_minutes


def shift_null(
    events_a: pd.DataFrame,
    events_b: pd.DataFrame,
    span: tuple,
    gap_minutes: float = DEFAULT_GAP_MINUTES,
    shift_days: list[float] | None = None,
) -> dict:
    """Empirical null: coincidence counts under circular shifts of the
    B list. Returns mean and max over the shift set."""
    shift_days = shift_days if shift_days is not None else SHIFT_DAYS
    counts = [
        len(match_coincidences(
            events_a, events_b, gap_minutes,
            shift=pd.Timedelta(days=d), span=span,
        ))
        for d in shift_days
    ]
    return {"mean": float(np.mean(counts)), "max": int(np.max(counts))}


def mag_chain_scan(
    mag_frame: pd.DataFrame,
    symh: pd.Series,
    month_start: pd.Timestamp,
    month_end: pd.Timestamp,
    z_threshold: float = DEFAULT_MAG_Z,
    min_stations: int = DEFAULT_MAG_MIN_STATIONS,
    fit_days: int = DEFAULT_FIT_DAYS,
    sigma_floor: float = DEFAULT_SIGMA_FLOOR_NT,
    opposite_z: float = DEFAULT_OPPOSITE_Z,
    raw_min_nt: float = DEFAULT_RAW_MIN_NT,
    sign_pad_bins: int = DEFAULT_SIGN_PAD_BINS,
    pad_corroboration_z: float = DEFAULT_PAD_CORROBORATION_Z,
    betas: pd.Series | None = None,
) -> pd.DataFrame:
    """One month through the full intermagnet_scan chain: beta fit on the
    trailing `fit_days` before the month (out-of-sample), norm, sigma
    floor, structural cuts. Returns ALL scanned events with the cut
    columns; the coincidence side uses the survivors.

    `betas` reuses an already-fitted coefficient set: the fit window is
    strictly before the month, so background / soft-grid / injected
    scans of the same month share the exact same fit by construction.
    """
    fit_start = month_start - pd.Timedelta(days=fit_days)
    window = mag_frame.loc[fit_start:month_end - pd.Timedelta(minutes=1)]
    if betas is None:
        betas = fit_sym_betas(
            window, symh, month_start - pd.Timedelta(minutes=1)
        )["beta"]
    corrected = subtract_sym(window, symh, betas)
    span_c = corrected.loc[month_start:month_end - pd.Timedelta(minutes=1)]
    span_r = mag_frame.loc[month_start:month_end - pd.Timedelta(minutes=1)]
    events = scan_coincidences(
        span_c,
        baseline_minutes=NM_BASELINE_MINUTES,
        baseline_gap_minutes=NM_BASELINE_GAP_MINUTES,
        z_threshold=z_threshold,
        min_stations=min_stations,
        bin_minutes=BIN_MINUTES,
        sigma_floor=sigma_floor,
    )
    return structural_cuts(
        events, span_c, span_r,
        sigma_floor=sigma_floor,
        opposite_z=opposite_z,
        raw_min_nt=raw_min_nt,
        sign_pad_bins=sign_pad_bins,
        pad_corroboration_z=pad_corroboration_z,
    )


def _survivors(mag_events: pd.DataFrame) -> pd.DataFrame:
    if mag_events.empty:
        return mag_events
    return mag_events[mag_events["survives_cuts"] == True].reset_index(  # noqa: E712
        drop=True
    )


def attribute_coincidences(
    pairs: list[tuple],
    nm_events: pd.DataFrame,
    mag_events: pd.DataFrame,
    omni: pd.DataFrame,
    gap_minutes: float = DEFAULT_GAP_MINUTES,
) -> pd.DataFrame:
    """One row per real coincidence: both sides' identities, the interval
    gap, the solar_veto verdict. Verdict semantics: 'solar_wind' when the
    veto closes the pair, 'unknown_wind' when OMNI coverage cannot rule,
    'mag_sign_structure' when the wind is quiet but the MAG side carries
    the padded corroborated sign flag (a boundary-crossing current
    structure of the c0002 class - the Jan-2020 mechanism, named
    automatically; the flag reports, it does not cut - part 14),
    'unattributed' when the wind is quiet and no structure is flagged -
    the top-priority queue."""
    rows = []
    for i_nm, i_mag in pairs:
        nm = nm_events.iloc[i_nm]
        mag = mag_events.iloc[i_mag]
        window_start = min(pd.Timestamp(nm["event_start"]),
                           pd.Timestamp(mag["event_start"]))
        window_end = max(pd.Timestamp(nm["event_end"]),
                         pd.Timestamp(mag["event_end"]))
        veto = summarize_event_conditions(
            omni, window_start, window_end, pad_hours=3.0
        )
        quiet = veto["solar_quiet"]
        flagged = bool(mag.get("sign_structure_padded") or False)
        if quiet is False:
            verdict = "solar_wind"
        elif quiet is None:
            verdict = "unknown_wind"
        elif flagged:
            verdict = "mag_sign_structure"
        else:
            verdict = "unattributed"
        gap = (
            max(pd.Timestamp(nm["event_start"]),
                pd.Timestamp(mag["event_start"]))
            - min(pd.Timestamp(nm["event_end"]),
                  pd.Timestamp(mag["event_end"]))
        ).total_seconds() / 60.0
        rows.append({
            "nm_event_id": nm["event_id"],
            "nm_start": nm["event_start"],
            "nm_end": nm["event_end"],
            "nm_direction": nm["direction"],
            "nm_peak_stations": nm["peak_stations"],
            "nm_stations_hit": nm["stations_hit"],
            "mag_event_id": mag["event_id"],
            "mag_start": mag["event_start"],
            "mag_end": mag["event_end"],
            "mag_direction": mag["direction"],
            "mag_peak_stations": mag["peak_stations"],
            "mag_opposite_max_z": mag["opposite_max_z"],
            "mag_opposite_padded_z": mag.get("opposite_padded_z"),
            "mag_raw_support_nt": mag["raw_support_nt"],
            "gap_minutes": round(gap, 1),
            "solar_quiet": quiet,
            "flow_speed_max": veto["flow_speed_max"],
            "sym_h_min": veto["sym_h_min"],
            "bz_gsm_min": veto["bz_gsm_min"],
            "proton_density_max": veto["proton_density_max"],
            "verdict": verdict,
        })
    return pd.DataFrame(rows)


def _recovered_at(
    events: pd.DataFrame,
    epoch: pd.Timestamp,
    duration_minutes: int,
    pad_minutes: float = DEFAULT_GAP_MINUTES,
) -> bool:
    if events.empty:
        return False
    pad = pd.Timedelta(minutes=pad_minutes)
    starts = pd.to_datetime(events["event_start"], utc=True)
    hi = epoch + pd.Timedelta(minutes=duration_minutes) + pad
    return bool(((starts >= epoch - pad) & (starts <= hi)
                 & (events["direction"] == "up")).any())


def _injection_epochs(
    month_start: pd.Timestamp,
    month_end: pd.Timestamp,
    exclusion_events: list[pd.DataFrame],
    n_epochs: int,
    duration_minutes: int,
    frames: list[pd.DataFrame] | None = None,
) -> list[pd.Timestamp]:
    """Evenly spaced epochs avoiding both networks' soft-grid events
    (honest efficiency: recovering an injection that sits inside a
    background event proves nothing - the lesson of 'detected 5/6').
    Epochs whose window has <50% valid samples in any of `frames` are
    dropped too (the network_campaign convention: an injection into a
    data hole measures the hole, not the channel)."""
    exclusions = []
    for ev in exclusion_events:
        for _, r in ev.iterrows():
            exclusions.append((
                pd.Timestamp(r["event_start"])
                - pd.Timedelta(minutes=EPOCH_EXCLUSION_PAD_MIN),
                pd.Timestamp(r["event_end"])
                + pd.Timedelta(minutes=EPOCH_EXCLUSION_PAD_MIN),
            ))
    grid = pd.date_range(
        month_start + pd.Timedelta(hours=EPOCH_EDGE_HOURS),
        month_end - pd.Timedelta(hours=EPOCH_EDGE_HOURS),
        periods=n_epochs,
    ).round("min")
    epochs = [
        t for t in grid
        if not any(
            lo <= t + pd.Timedelta(minutes=m) <= hi
            for lo, hi in exclusions
            for m in (0, duration_minutes)
        )
    ]
    if frames:
        window = pd.Timedelta(minutes=duration_minutes - 1)
        epochs = [
            t for t in epochs
            if all(
                float(f.loc[t:t + window].notna().mean().mean()) >= 0.5
                for f in frames
            )
        ]
    return epochs


def cross_scan_month(
    nm_frame: pd.DataFrame,
    mag_frame: pd.DataFrame,
    symh: pd.Series,
    omni: pd.DataFrame,
    month_start: pd.Timestamp,
    nm_z: float = DEFAULT_NM_Z,
    nm_min_stations: int = DEFAULT_NM_MIN_STATIONS,
    mag_z: float = DEFAULT_MAG_Z,
    mag_min_stations: int = DEFAULT_MAG_MIN_STATIONS,
    gap_minutes: float = DEFAULT_GAP_MINUTES,
    fit_days: int = DEFAULT_FIT_DAYS,
    n_epochs: int = DEFAULT_N_EPOCHS,
    nm_inject_pct: float = DEFAULT_NM_INJECT_PCT,
    mag_inject_pct: float = DEFAULT_MAG_INJECT_PCT,
    inject_duration_min: int = DEFAULT_INJECT_DURATION_MIN,
) -> dict:
    """One month of the cross-network campaign on already-loaded frames.

    Returns a dict with the working-point event frames, the diagnostic
    NM(2.0) counts, the coincidence list (attributed), the background
    budget (analytic + shift null) and the joint injection efficiency.
    `n_epochs=0` skips the injection block.
    """
    month_end = month_start + pd.DateOffset(months=1)
    span = (month_start, month_end)
    span_minutes = (month_end - month_start).total_seconds() / 60.0

    def scan_nm(frame, z):
        return scan_coincidences(
            frame,
            baseline_minutes=NM_BASELINE_MINUTES,
            baseline_gap_minutes=NM_BASELINE_GAP_MINUTES,
            z_threshold=z,
            min_stations=nm_min_stations,
            bin_minutes=BIN_MINUTES,
        )

    nm_events = scan_nm(nm_frame, nm_z)
    nm_soft = scan_nm(nm_frame, NM_DIAGNOSTIC_Z)

    # one beta fit per month: the fit window (strictly before the month)
    # is identical for the background, soft-grid and injected scans
    fit_window = mag_frame.loc[
        month_start - pd.Timedelta(days=fit_days):
        month_end - pd.Timedelta(minutes=1)
    ]
    betas = fit_sym_betas(
        fit_window, symh, month_start - pd.Timedelta(minutes=1)
    )["beta"]

    mag_all = mag_chain_scan(
        mag_frame, symh, month_start, month_end,
        z_threshold=mag_z, min_stations=mag_min_stations,
        fit_days=fit_days, betas=betas,
    )
    mag_events = _survivors(mag_all)
    # exclusion-only soft MAG grid (epochs must avoid marginal events too)
    mag_soft = _survivors(mag_chain_scan(
        mag_frame, symh, month_start, month_end,
        z_threshold=MAG_EXCLUSION_Z, min_stations=mag_min_stations,
        fit_days=fit_days, betas=betas,
    ))

    pairs = match_coincidences(nm_events, mag_events, gap_minutes)
    pairs_soft = match_coincidences(nm_soft, mag_events, gap_minutes)
    coincidences = attribute_coincidences(
        pairs, nm_events, mag_events, omni, gap_minutes
    )
    # the diagnostic soft-NM grid gets names too (author's rule: a
    # coincidence without a name is not background, it is a work queue)
    coincidences_soft = attribute_coincidences(
        pairs_soft, nm_soft, mag_events, omni, gap_minutes
    )
    budget = {
        "analytic": analytic_expected(
            len(nm_events), len(mag_events), gap_minutes, span_minutes
        ),
        **shift_null(nm_events, mag_events, span, gap_minutes),
    }

    result = {
        "month": month_start.strftime("%Y-%m"),
        "nm_events": nm_events,
        "nm_soft_count": len(nm_soft),
        "mag_all": mag_all,
        "mag_events": mag_events,
        "coincidences": coincidences,
        "coincidences_soft": coincidences_soft,
        "n_coincidences": len(pairs),
        "n_coincidences_soft": len(pairs_soft),
        "budget": budget,
    }

    if n_epochs <= 0:
        return result

    epochs = _injection_epochs(
        month_start, month_end, [nm_soft, mag_soft],
        n_epochs, inject_duration_min,
        frames=[nm_frame, mag_frame],
    )
    nm_boost = nm_frame
    mag_boost = mag_frame
    for t in epochs:
        nm_boost = inject_transient(
            nm_boost, t, inject_duration_min, nm_inject_pct / 100.0
        )
        mag_boost = inject_transient(
            mag_boost, t, inject_duration_min, mag_inject_pct / 100.0
        )
    nm_inj = scan_nm(nm_boost, nm_z)
    mag_inj = _survivors(mag_chain_scan(
        mag_boost, symh, month_start, month_end,
        z_threshold=mag_z, min_stations=mag_min_stations,
        fit_days=fit_days, betas=betas,
    ))
    n_nm = sum(
        _recovered_at(nm_inj, t, inject_duration_min, gap_minutes)
        for t in epochs
    )
    n_mag = sum(
        _recovered_at(mag_inj, t, inject_duration_min, gap_minutes)
        for t in epochs
    )
    n_joint = sum(
        _recovered_at(nm_inj, t, inject_duration_min, gap_minutes)
        and _recovered_at(mag_inj, t, inject_duration_min, gap_minutes)
        for t in epochs
    )
    result["injections"] = {
        "n_epochs": len(epochs),
        "nm_alone": n_nm,
        "mag_alone": n_mag,
        "joint": n_joint,
    }
    return result


def run_cross_campaign(
    project_root: Path,
    start: str,
    months: int,
    nm_stations: list[str] | None = None,
    observatories: list[str] | None = None,
    output_dir: Path | None = None,
    nm_z: float = DEFAULT_NM_Z,
    nm_min_stations: int = DEFAULT_NM_MIN_STATIONS,
    mag_z: float = DEFAULT_MAG_Z,
    mag_min_stations: int = DEFAULT_MAG_MIN_STATIONS,
    gap_minutes: float = DEFAULT_GAP_MINUTES,
    fit_days: int = DEFAULT_FIT_DAYS,
    n_epochs: int = DEFAULT_N_EPOCHS,
    nm_inject_pct: float = DEFAULT_NM_INJECT_PCT,
    mag_inject_pct: float = DEFAULT_MAG_INJECT_PCT,
    inject_duration_min: int = DEFAULT_INJECT_DURATION_MIN,
    omni_fetch_start: str = "2019-01-01",
):
    """Month-by-month cross-network campaign.

    NM data come from the NMDB cache (station-wise, chunked), MAG data
    from the INTERMAGNET cache (observatory-wise), SYM-H/OMNI from the
    HAPI cache. `omni_fetch_start` pins the OMNI chunk grid to the one
    the 2019-2020 campaigns already cached (2019-01-01, 7-day chunks) -
    a different start would re-download the same data under new names.
    """
    nm_stations = nm_stations or DEFAULT_STATIONS
    observatories = observatories or DEFAULT_OBSERVATORIES
    start_ts = pd.Timestamp(start + "-01", tz="UTC")
    end_ts = start_ts + pd.DateOffset(months=months)
    label = f"cross_{start}_{months}m"
    output_dir = output_dir or (
        Path(project_root) / "data" / "campaign" / label
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- one whole-span MAG frame (fit tail included), one OMNI frame ---
    mag_span_start = start_ts - pd.Timedelta(days=fit_days)
    print(
        f"Fetching INTERMAGNET {len(observatories)} observatories "
        f"{mag_span_start.date()}..{end_ts.date()} (cache-aware)..."
    )
    mag_wide = fetch_intermagnet_observatorywise(
        observatories,
        mag_span_start.to_pydatetime(),
        end_ts.to_pydatetime(),
        cache_dir=Path(project_root) / "data" / "cache" / "intermagnet",
    )
    if mag_wide.empty:
        raise RuntimeError("INTERMAGNET returned no data for any observatory")
    mag = mag_wide.set_index(pd.to_datetime(mag_wide["Time"], utc=True))
    mag = mag.drop(columns=["Time"]).sort_index()
    mag = mag[~mag.index.duplicated(keep="first")]
    full_idx = pd.date_range(mag.index[0], mag.index[-1], freq="1min")
    mag = mag.reindex(full_idx)
    mag.index.name = "Time"
    for col in mag.columns:
        mag[col] = pd.to_numeric(mag[col], errors="coerce")

    omni_start = min(
        pd.Timestamp(omni_fetch_start, tz="UTC"), mag_span_start
    )
    omni = fetch_omni_frame(
        Path(project_root) / "data" / "cache" / "hapi",
        omni_start.to_pydatetime(),
        end_ts.to_pydatetime(),
        chunk_days=7,
    )
    symh = omni["SYM_H"].resample("1min").mean().reindex(mag.index).interpolate(
        limit=10
    )

    summary_rows = []
    all_coincidences = []
    month_start = start_ts
    while month_start < end_ts:
        month_label = month_start.strftime("%Y-%m")
        print(f"=== {month_label} ===")
        nm_frame = _fetch_month_frame(project_root, nm_stations, month_start)
        if nm_frame.empty:
            print("  no NM data, skipping")
            summary_rows.append({"month": month_label, "status": "no_nm_data"})
            month_start += pd.DateOffset(months=1)
            continue
        month_end = month_start + pd.DateOffset(months=1)
        mag_cov = float(
            mag.loc[month_start:month_end - pd.Timedelta(minutes=1)]
            .notna().mean().mean()
        )
        res = cross_scan_month(
            nm_frame, mag, symh, omni, month_start,
            nm_z=nm_z, nm_min_stations=nm_min_stations,
            mag_z=mag_z, mag_min_stations=mag_min_stations,
            gap_minutes=gap_minutes, fit_days=fit_days,
            n_epochs=n_epochs, nm_inject_pct=nm_inject_pct,
            mag_inject_pct=mag_inject_pct,
            inject_duration_min=inject_duration_min,
        )

        res["nm_events"].to_csv(
            output_dir / f"nm_events_{month_label}.csv", index=False
        )
        res["mag_all"].to_csv(
            output_dir / f"mag_events_{month_label}.csv", index=False
        )
        res["coincidences"].to_csv(
            output_dir / f"coincidences_{month_label}.csv", index=False
        )
        res["coincidences_soft"].to_csv(
            output_dir / f"coincidences_soft_{month_label}.csv", index=False
        )
        if not res["coincidences"].empty:
            all_coincidences.append(res["coincidences"])
        for _, c in res["coincidences_soft"].iterrows():
            print(
                f"  soft-NM pair: NM {c['nm_start'][:16]} "
                f"{c['nm_direction']} x MAG {c['mag_start'][:16]} "
                f"{c['mag_direction']} -> {c['verdict']} "
                f"(v_max={c['flow_speed_max']}, SYM_min={c['sym_h_min']})"
            )

        inj = res.get("injections", {})
        row = {
            "month": month_label,
            "n_nm_stations": len(nm_frame.columns),
            "mag_coverage": round(mag_cov, 3),
            "nm_events": len(res["nm_events"]),
            "nm_events_soft": res["nm_soft_count"],
            "mag_survivors": len(res["mag_events"]),
            "coincidences": res["n_coincidences"],
            "coincidences_soft_nm": res["n_coincidences_soft"],
            "unattributed": int(
                (res["coincidences"]["verdict"] == "unattributed").sum()
            ) if not res["coincidences"].empty else 0,
            "unattributed_soft": int(
                (res["coincidences_soft"]["verdict"] == "unattributed").sum()
            ) if not res["coincidences_soft"].empty else 0,
            "analytic_expected": round(res["budget"]["analytic"], 3),
            "null_mean": round(res["budget"]["mean"], 2),
            "null_max": res["budget"]["max"],
            "inj_epochs": inj.get("n_epochs"),
            "inj_nm_alone": inj.get("nm_alone"),
            "inj_mag_alone": inj.get("mag_alone"),
            "inj_joint": inj.get("joint"),
            "status": "ok",
        }
        summary_rows.append(row)
        print(
            f"  NM({nm_z},{nm_min_stations}): {row['nm_events']} events, "
            f"MAG survivors: {row['mag_survivors']}, "
            f"coincidences: {row['coincidences']} "
            f"(analytic {row['analytic_expected']}, "
            f"null {row['null_mean']}({row['null_max']})), "
            f"joint inj {row['inj_joint']}/{row['inj_epochs']}"
        )
        month_start = pd.DateOffset(months=1) + month_start

    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "campaign_summary.csv"
    summary.to_csv(summary_path, index=False)

    print()
    ok = summary[summary["status"] == "ok"] if "status" in summary else summary
    if not ok.empty:
        n_coinc = int(ok["coincidences"].sum())
        n_unattr = int(ok["unattributed"].sum())
        n_soft = int(ok["coincidences_soft_nm"].sum())
        n_unattr_soft = int(ok["unattributed_soft"].sum())
        n_joint = int(ok["inj_joint"].fillna(0).sum())
        n_ep = int(ok["inj_epochs"].fillna(0).sum())
        print(
            f"Campaign {label}: {len(ok)} months, "
            f"{n_coinc} coincidences ({n_unattr} unattributed), "
            f"soft-NM diagnostic: {n_soft} ({n_unattr_soft} unattributed), "
            f"analytic budget {ok['analytic_expected'].sum():.2f}, "
            f"joint injection efficiency {n_joint}/{n_ep}"
        )
        if n_unattr or n_unattr_soft:
            print(
                "ATTENTION: unattributed coincidences above - top-priority "
                "attribution queue (author's rule: every candidate gets "
                "a name)."
            )
    print("Saved:", summary_path)
    return summary_path, summary


def run_cross_campaign_cli(args):
    project_root = Path(args.project_root).resolve()
    run_cross_campaign(
        project_root,
        start=args.start,
        months=args.months,
        nm_stations=args.nm_stations,
        observatories=args.observatories,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        nm_z=args.nm_z,
        nm_min_stations=args.nm_min_stations,
        mag_z=args.mag_z,
        mag_min_stations=args.mag_min_stations,
        gap_minutes=args.gap_minutes,
        fit_days=args.fit_days,
        n_epochs=args.n_epochs,
        nm_inject_pct=args.nm_inject_pct,
        mag_inject_pct=args.mag_inject_pct,
    )
