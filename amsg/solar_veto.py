"""Solar-quiet veto for network coincidence candidates.

For each event in a run, summarize solar wind conditions (OMNI) around the
event window and flag whether the Sun was quiet. A coincidence during
disturbed solar wind has a mundane explanation (Forbush decrease, storm
onset, interplanetary shock); only coincidences that survive this veto are
interesting for the exotic-transient search.

Quiet thresholds are deliberately conservative defaults; they can be tuned
via CLI. Values follow common space-weather practice:
- flow_speed below ~450 km/s: no high-speed stream,
- SYM-H above -30 nT: no geomagnetic storm in progress,
- BZ_GSM above -5 nT: no strong southward IMF driving,
- proton density below ~15 1/cc: no shock/sheath compression.
"""

from pathlib import Path

import pandas as pd

from .hapi import fetch_data
from .omni import (
    DEFAULT_CHUNK_DAYS,
    OMNI_BASE_URL,
    OMNI_DATASET_ID,
    OMNI_PARAMETERS,
)

DEFAULT_MAX_FLOW_SPEED = 450.0
DEFAULT_MIN_SYM_H = -30.0
DEFAULT_MIN_BZ_GSM = -5.0
DEFAULT_MAX_PROTON_DENSITY = 15.0
DEFAULT_PAD_HOURS = 6.0
DEFAULT_MIN_COVERAGE = 0.5


def fetch_omni_frame(
    cache_dir: Path,
    start,
    end,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    base_url: str = OMNI_BASE_URL,
    dataset_id: str = OMNI_DATASET_ID,
) -> pd.DataFrame:
    df = fetch_data(
        base_url,
        dataset_id,
        start,
        end,
        OMNI_PARAMETERS,
        cache_dir,
        chunk_days=chunk_days,
    )
    if df.empty:
        raise RuntimeError("No OMNI data returned from HAPI.")
    time_col = OMNI_PARAMETERS[0]
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    df = df.dropna(subset=[time_col]).set_index(time_col).sort_index()
    for col in ["BZ_GSM", "flow_speed", "proton_density", "SYM_H"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def summarize_event_conditions(
    omni: pd.DataFrame,
    event_start,
    event_end,
    pad_hours: float = DEFAULT_PAD_HOURS,
    max_flow_speed: float = DEFAULT_MAX_FLOW_SPEED,
    min_sym_h: float = DEFAULT_MIN_SYM_H,
    min_bz_gsm: float = DEFAULT_MIN_BZ_GSM,
    max_proton_density: float = DEFAULT_MAX_PROTON_DENSITY,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
) -> dict:
    pad = pd.Timedelta(hours=pad_hours)
    start = pd.to_datetime(event_start, utc=True) - pad
    end = pd.to_datetime(event_end, utc=True) + pad
    window = omni.loc[start:end]

    if window.empty:
        return {
            "omni_coverage": 0.0,
            "flow_speed_max": None,
            "sym_h_min": None,
            "bz_gsm_min": None,
            "proton_density_max": None,
            "solar_quiet": None,
        }

    coverage = float(window["flow_speed"].notna().mean())
    flow_speed_max = float(window["flow_speed"].max())
    sym_h_min = float(window["SYM_H"].min())
    bz_gsm_min = float(window["BZ_GSM"].min())
    proton_density_max = float(window["proton_density"].max())

    def _passes(value: float, limit: float, upper: bool) -> bool | None:
        # A parameter with no data in the window is no evidence either way:
        # NaN must not silently read as "passes" or "fails".
        if not pd.notna(value):
            return None
        return bool(value <= limit) if upper else bool(value >= limit)

    checks = [
        _passes(flow_speed_max, max_flow_speed, upper=True),
        _passes(sym_h_min, min_sym_h, upper=False),
        _passes(bz_gsm_min, min_bz_gsm, upper=False),
        _passes(proton_density_max, max_proton_density, upper=True),
    ]
    # Asymmetric verdict: a storm seen in partial data is a storm, but
    # "quiet" needs positive evidence — a disturbance hiding in an OMNI
    # gap must come back as unknown, not as quiet. A false "quiet" is the
    # worst failure mode of this veto: it promotes a mundane event to an
    # interesting candidate.
    if any(check is False for check in checks):
        quiet_verdict: bool | None = False
    elif any(check is None for check in checks) or coverage < min_coverage:
        quiet_verdict = None
    else:
        quiet_verdict = True

    def _round(value: float):
        return round(value, 1) if pd.notna(value) else None

    return {
        "omni_coverage": round(coverage, 3),
        "flow_speed_max": _round(flow_speed_max),
        "sym_h_min": _round(sym_h_min),
        "bz_gsm_min": _round(bz_gsm_min),
        "proton_density_max": _round(proton_density_max),
        "solar_quiet": quiet_verdict,
    }


def run_solar_veto(
    run_dir: Path | None,
    project_root: Path,
    events_file: Path | None = None,
    pad_hours: float = DEFAULT_PAD_HOURS,
    max_flow_speed: float = DEFAULT_MAX_FLOW_SPEED,
    min_sym_h: float = DEFAULT_MIN_SYM_H,
    min_bz_gsm: float = DEFAULT_MIN_BZ_GSM,
    max_proton_density: float = DEFAULT_MAX_PROTON_DENSITY,
    min_coverage: float = DEFAULT_MIN_COVERAGE,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
):
    if events_file is not None:
        events_path = Path(events_file)
        output_path = events_path.with_name(events_path.stem + "__solar_veto.csv")
    elif run_dir is not None:
        run_dir = Path(run_dir)
        events_path = run_dir / "events.csv"
        output_path = run_dir / "solar_veto.csv"
    else:
        raise ValueError("Either run_dir or events_file is required.")
    if not events_path.exists():
        raise FileNotFoundError(f"Missing events file: {events_path}")
    events = pd.read_csv(events_path)
    if events.empty:
        print("Solar veto: no events to check.")
        return None, events

    starts = pd.to_datetime(events["event_start"], utc=True)
    ends = pd.to_datetime(events["event_end"], utc=True)
    pad = pd.Timedelta(hours=pad_hours)
    fetch_start = (starts.min() - pad).to_pydatetime()
    fetch_end = (ends.max() + pad).to_pydatetime()

    cache_dir = Path(project_root) / "data" / "cache" / "hapi"
    omni = fetch_omni_frame(cache_dir, fetch_start, fetch_end, chunk_days=chunk_days)

    rows = []
    for _, event in events.iterrows():
        summary = summarize_event_conditions(
            omni,
            event["event_start"],
            event["event_end"],
            pad_hours=pad_hours,
            max_flow_speed=max_flow_speed,
            min_sym_h=min_sym_h,
            min_bz_gsm=min_bz_gsm,
            max_proton_density=max_proton_density,
            min_coverage=min_coverage,
        )
        summary["event_id"] = event["event_id"]
        summary["event_start"] = event["event_start"]
        summary["event_end"] = event["event_end"]
        rows.append(summary)

    result = pd.DataFrame(rows)
    ordered_cols = [
        "event_id",
        "event_start",
        "event_end",
        "solar_quiet",
        "omni_coverage",
        "flow_speed_max",
        "sym_h_min",
        "bz_gsm_min",
        "proton_density_max",
    ]
    result = result[ordered_cols]
    result.to_csv(output_path, index=False)

    n_quiet = int((result["solar_quiet"] == True).sum())  # noqa: E712
    print(f"Solar veto: events={len(result)}, solar_quiet={n_quiet}")
    for _, row in result.iterrows():
        print(
            f"  {row['event_id']}: quiet={row['solar_quiet']} "
            f"v_max={row['flow_speed_max']} sym_h_min={row['sym_h_min']} "
            f"bz_min={row['bz_gsm_min']} n_max={row['proton_density_max']}"
        )
    print("Saved:", output_path)
    return output_path, result
