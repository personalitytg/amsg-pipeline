"""Network coincidence analysis over pipeline events.

Reframes pairwise events as network-level coincidences: for each event,
count how many distinct NMDB stations participate and how geographically
spread they are. A transient seen by many distant, independent stations at
once is qualitatively different evidence than a pairwise correlation --
single-station glitches and local interference cannot produce it.
"""

from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0
DEFAULT_STATIONS_META = Path("data") / "nmdb_stations.csv"
NMDB_SOURCE_PREFIX = "nmdb_"


def load_station_metadata(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#")
    required = {"station", "latitude_deg", "longitude_deg"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Station metadata missing columns: {sorted(missing)}")
    return df.set_index("station")


def _haversine_km(lat_a, lon_a, lat_b, lon_b) -> float:
    phi_a, phi_b = np.radians(lat_a), np.radians(lat_b)
    d_phi = phi_b - phi_a
    d_lambda = np.radians(lon_b - lon_a)
    h = np.sin(d_phi / 2.0) ** 2 + np.cos(phi_a) * np.cos(phi_b) * np.sin(d_lambda / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h)))


def _max_pairwise_distance_km(coords: list[tuple[float, float]]) -> float:
    best = 0.0
    for idx_a in range(len(coords)):
        for idx_b in range(idx_a + 1, len(coords)):
            dist = _haversine_km(*coords[idx_a], *coords[idx_b])
            best = max(best, dist)
    return best


def _event_stations(event) -> list[str]:
    """Station list from either event format.

    Coincidence-scan candidates carry bare station names in
    `stations_hit`; legacy compression-pipeline events carry prefixed
    source ids (nmdb_XXXX, omni_bz, ...) in `sources_involved`, where
    only the nmdb_ entries are stations.
    """
    stations_hit = event.get("stations_hit")
    if stations_hit is not None and not pd.isna(stations_hit):
        return [s.strip() for s in str(stations_hit).split("|") if s.strip()]
    stations = []
    for source_id in str(event.get("sources_involved", "")).split("|"):
        source_id = source_id.strip()
        if source_id.startswith(NMDB_SOURCE_PREFIX):
            stations.append(source_id[len(NMDB_SOURCE_PREFIX):])
    return stations


def analyze_events(events: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, event in events.iterrows():
        stations = _event_stations(event)
        known = [s for s in stations if s in meta.index]
        unknown = sorted(set(stations) - set(known))
        coords = [
            (meta.at[s, "latitude_deg"], meta.at[s, "longitude_deg"]) for s in known
        ]
        latitudes = [c[0] for c in coords]
        max_distance = _max_pairwise_distance_km(coords) if len(coords) >= 2 else 0.0
        rows.append(
            {
                "event_id": event.get("event_id"),
                "event_start": event.get("event_start"),
                "event_end": event.get("event_end"),
                "is_holdout": event.get("is_holdout"),
                "q_value": event.get("q_value"),
                "event_score": event.get("event_score"),
                "n_stations": len(stations),
                "stations": "|".join(sorted(stations)),
                "max_distance_km": round(max_distance, 1),
                "lat_min": min(latitudes) if latitudes else np.nan,
                "lat_max": max(latitudes) if latitudes else np.nan,
                "both_hemispheres": bool(latitudes)
                and min(latitudes) < 0.0 < max(latitudes),
                "stations_without_metadata": "|".join(unknown),
            }
        )
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["n_stations", "max_distance_km"], ascending=False
        ).reset_index(drop=True)
    return result


def run_network_coincidence(
    run_dir: Path | None,
    stations_meta_path: Path,
    min_stations: int = 3,
    events_file: Path | None = None,
):
    if events_file is not None:
        events_path = Path(events_file)
        output_path = events_path.with_name(
            events_path.stem + "__network_coincidence.csv"
        )
    elif run_dir is not None:
        run_dir = Path(run_dir)
        events_path = run_dir / "events.csv"
        output_path = run_dir / "network_coincidence.csv"
    else:
        raise ValueError("Either run_dir or events_file is required.")
    if not events_path.exists():
        raise FileNotFoundError(f"Missing events file: {events_path}")

    events = pd.read_csv(events_path)
    meta = load_station_metadata(stations_meta_path)
    result = analyze_events(events, meta)

    result.to_csv(output_path, index=False)

    total = len(result)
    passing = result[result["n_stations"] >= min_stations] if total else result
    print(
        f"Network coincidence: events={total}, "
        f"with >= {min_stations} stations: {len(passing)}"
    )
    for _, row in passing.head(10).iterrows():
        print(
            f"  {row['event_id']}: {row['event_start']} .. {row['event_end']} "
            f"stations={row['n_stations']} spread={row['max_distance_km']}km "
            f"both_hemispheres={row['both_hemispheres']}"
        )
    print("Saved:", output_path)
    return output_path, result
