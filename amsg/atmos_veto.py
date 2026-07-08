"""Atmospheric veto (veto #2): diurnal anisotropy and residual pressure.

Two known geophysical signals survive NMDB's own pressure correction
and can order station responses into something that looks like a
network coincidence:

- the solar diurnal anisotropy: a real ~24h cosmic-ray wave (a few
  tenths of a percent, measured per station in the calibration) whose
  phase rides LOCAL solar time - stations aligned in longitude peak
  together in UTC;
- residual barometric sensitivity: if a station's correction is
  slightly off, a synoptic pressure swing leaves (coef error) x (swing)
  in the corrected rate - the per-station residual coefficient is
  measured against ERA5 surface pressure in the calibration.

For each candidate event this module measures the per-station response
(mean deviation from the trailing baseline over the event window,
sign-aligned with the event direction) and scores it against both
predictions:

- diurnal:  d_i = A_i * cos(omega * (LST_i(t_mid) - phi_i));
- pressure: q_i = coef_i * dp_i, with dp_i the station's ERA5 surface
  pressure anomaly (centered 6-day median removed) at the event.

A flag needs BOTH a high cross-station correlation with the prediction
AND the prediction actually covering a substantial fraction of the
observed amplitude - correlation alone would flag any signal that
happens to align with longitude. Verdicts are asymmetric in data
coverage (like solar_veto): too few stations with valid
response+prediction, or no pressure data, yields None (unknown), never
a silent "clean".

Scope note: at 1-5 min scales the diurnal wave contributes ~nothing
per bin; the practical customers are the 60-min and 360-min channels
and future cross-networks (magnetometer Sq variation is the same trap
two orders of magnitude larger). For events much longer than 24h the
diurnal template averages toward zero and the check honestly returns
None rather than a fake "clean".
"""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .coincidence_scan import load_station_csv
from .meteo import METEO_PRESSURE_VARS, fetch_open_meteo
from .rigidity_check import fractional_deviation_pct

DEFAULT_CALIBRATION = "data/atmos_calibration_2019_2020.yaml"
DEFAULT_STATIONS_CSV = "data/nmdb_stations.csv"
DEFAULT_BASELINE_MINUTES = 120
DEFAULT_BASELINE_GAP_MINUTES = 30
DEFAULT_MIN_STATIONS = 5
DEFAULT_CORR_CUT = 0.6
DEFAULT_EXPLAINED_CUT = 0.5
PRESSURE_PAD_DAYS = 4  # around the event, for the 6-day anomaly baseline
OMEGA = 2.0 * np.pi / 24.0


def load_calibration(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def diurnal_template(
    calibration: dict,
    longitudes: dict[str, float],
    t_mid: pd.Timestamp,
    stations: list[str],
) -> pd.Series:
    """Expected diurnal deviation (%) per station at t_mid."""
    utc_hours = t_mid.hour + t_mid.minute / 60.0
    values = {}
    for st in stations:
        entry = calibration.get("diurnal", {}).get(st)
        lon = longitudes.get(st)
        if entry is None or lon is None:
            continue
        lst = (utc_hours + lon / 15.0) % 24.0
        values[st] = entry["amplitude_pct"] * np.cos(
            OMEGA * (lst - entry["phase_lt_hours"])
        )
    return pd.Series(values, dtype=float)


def pressure_prediction(
    calibration: dict,
    pressure_anomaly: pd.Series,
) -> pd.Series:
    """Residual-coefficient prediction (%) per station."""
    values = {}
    for st, dp in pressure_anomaly.items():
        entry = calibration.get("pressure", {}).get(st)
        if entry is None or not np.isfinite(dp):
            continue
        values[st] = entry["coef_pct_per_hpa"] * float(dp)
    return pd.Series(values, dtype=float)


def score_against(
    response: pd.Series,
    prediction: pd.Series,
    min_stations: int = DEFAULT_MIN_STATIONS,
    corr_cut: float = DEFAULT_CORR_CUT,
    explained_cut: float = DEFAULT_EXPLAINED_CUT,
) -> dict:
    """Correlation + explained fraction of a prediction vs the response.

    explained = rms(prediction) / rms(response) with NO free gain: the
    prediction is already in physical percent, so this is the fraction
    of the observed amplitude the atmospheric effect can actually
    supply. A GLE whose station pattern happens to align with longitude
    would correlate, but a 0.15% diurnal wave cannot explain a 3%
    event - correlation alone never flags.
    """
    common = response.index.intersection(prediction.index)
    a = response[common].astype(float)
    b = prediction[common].astype(float)
    good = np.isfinite(a) & np.isfinite(b)
    n = int(good.sum())
    if n < min_stations:
        return {"corr": None, "explained": None, "suspect": None, "n_used": n}
    a, b = a[good], b[good]
    rms_resp = float(np.sqrt((a ** 2).mean()))
    rms_pred = float(np.sqrt((b ** 2).mean()))
    if rms_resp == 0 or rms_pred == 0 or a.std() == 0 or b.std() == 0:
        return {"corr": None, "explained": None, "suspect": None, "n_used": n}
    corr = float(np.corrcoef(a, b)[0, 1])
    explained = rms_pred / rms_resp
    suspect = bool(corr >= corr_cut and explained >= explained_cut)
    return {
        "corr": round(corr, 3),
        "explained": round(explained, 3),
        "suspect": suspect,
        "n_used": n,
    }


def event_response(
    dev_pct: pd.DataFrame,
    event_start,
    event_end,
    direction: str,
) -> pd.Series:
    """Sign-aligned mean deviation (%) per station over the event window."""
    sign = 1.0 if direction == "up" else -1.0
    window = dev_pct.loc[pd.Timestamp(event_start):pd.Timestamp(event_end)]
    return sign * window.mean()


def fetch_event_pressure_anomaly(
    latitudes: dict[str, float],
    longitudes: dict[str, float],
    stations: list[str],
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    cache_dir: Path,
) -> pd.Series:
    """ERA5 surface-pressure anomaly (hPa) per station at the event.

    Anomaly = mean pressure over the event window minus the median over
    a +-PRESSURE_PAD_DAYS window around it (the synoptic background the
    calibration regression was measured against).
    """
    pad = timedelta(days=PRESSURE_PAD_DAYS)
    fetch_start = (event_start - pad).to_pydatetime()
    fetch_end = (event_end + pad).to_pydatetime()
    values = {}
    for st in stations:
        lat, lon = latitudes.get(st), longitudes.get(st)
        if lat is None or lon is None:
            continue
        try:
            got = fetch_open_meteo(
                lat, lon, fetch_start, fetch_end, cache_dir,
                hourly_vars=METEO_PRESSURE_VARS,
            )
        except Exception as exc:
            print(f"  pressure fetch failed for {st}: {exc}")
            continue
        key = next((k for k in got if "surface_pressure" in k), None)
        if key is None:
            continue
        series = got[key]
        # Pressure is hourly and moves on synoptic timescales; a sub-hour
        # event window may contain no hourly stamp at all, so sample with
        # a +-1h margin instead of returning a fake "no data".
        margin = pd.Timedelta(hours=1)
        window = series.loc[event_start - margin:event_end + margin]
        if window.empty or not window.notna().any():
            continue
        values[st] = float(window.mean() - series.median())
    return pd.Series(values, dtype=float)


def run_atmos_veto(
    events_file: Path,
    data_csv: Path,
    project_root: Path,
    calibration_file: Path | None = None,
    stations_csv: Path | None = None,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    corr_cut: float = DEFAULT_CORR_CUT,
    explained_cut: float = DEFAULT_EXPLAINED_CUT,
    min_stations: int = DEFAULT_MIN_STATIONS,
    fetch_pressure: bool = True,
    pressure_anomalies: dict[str, pd.Series] | None = None,
) -> tuple[Path | None, pd.DataFrame]:
    """Score every event in a coincidence-scan CSV against both
    atmospheric predictions; write __atmos_veto.csv alongside.

    pressure_anomalies: optional {event_id: Series} override for tests
    and offline runs (skips Open-Meteo entirely).
    """
    project_root = Path(project_root)
    calibration = load_calibration(
        Path(calibration_file) if calibration_file
        else project_root / DEFAULT_CALIBRATION
    )
    meta = pd.read_csv(
        Path(stations_csv) if stations_csv
        else project_root / DEFAULT_STATIONS_CSV,
        comment="#",
    ).set_index("station")
    longitudes = meta["longitude_deg"].astype(float).to_dict()
    latitudes = meta["latitude_deg"].astype(float).to_dict()

    events = pd.read_csv(events_file)
    output_path = Path(events_file).with_name(
        Path(events_file).stem + "__atmos_veto.csv"
    )
    if events.empty:
        print("Atmos veto: no events to check.")
        return None, events

    frame = load_station_csv(Path(data_csv))
    dev = fractional_deviation_pct(frame, baseline_minutes, baseline_gap_minutes)
    meteo_cache = project_root / "data" / "cache" / "meteo"

    rows = []
    for _, ev in events.iterrows():
        start = pd.Timestamp(ev["event_start"])
        end = pd.Timestamp(ev["event_end"])
        t_mid = start + (end - start) / 2
        response = event_response(dev, start, end, ev["direction"])
        stations = [s for s in response.index if np.isfinite(response[s])]

        diurnal = diurnal_template(calibration, longitudes, t_mid, stations)
        d_score = score_against(response, diurnal, min_stations,
                                corr_cut, explained_cut)

        if pressure_anomalies is not None:
            dp = pressure_anomalies.get(ev["event_id"], pd.Series(dtype=float))
        elif fetch_pressure:
            dp = fetch_event_pressure_anomaly(
                latitudes, longitudes, stations, start, end, meteo_cache,
            )
        else:
            dp = pd.Series(dtype=float)
        prediction = pressure_prediction(calibration, dp)
        p_score = score_against(response, prediction, min_stations,
                                corr_cut, explained_cut)

        rows.append({
            "event_id": ev.get("event_id"),
            "event_start": ev["event_start"],
            "event_end": ev["event_end"],
            "diurnal_corr": d_score["corr"],
            "diurnal_explained": d_score["explained"],
            "diurnal_suspect": d_score["suspect"],
            "pressure_corr": p_score["corr"],
            "pressure_explained": p_score["explained"],
            "pressure_suspect": p_score["suspect"],
            "n_stations_diurnal": d_score["n_used"],
            "n_stations_pressure": p_score["n_used"],
        })

    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    n_diurnal = int((result["diurnal_suspect"] == True).sum())  # noqa: E712
    n_pressure = int((result["pressure_suspect"] == True).sum())  # noqa: E712
    print(f"Atmos veto: events={len(result)}, diurnal_suspect={n_diurnal}, "
          f"pressure_suspect={n_pressure}")
    for _, row in result.iterrows():
        print(f"  {row['event_id']}: diurnal corr={row['diurnal_corr']} "
              f"expl={row['diurnal_explained']} suspect={row['diurnal_suspect']} | "
              f"pressure corr={row['pressure_corr']} "
              f"expl={row['pressure_explained']} suspect={row['pressure_suspect']}")
    print("Saved:", output_path)
    return output_path, result
