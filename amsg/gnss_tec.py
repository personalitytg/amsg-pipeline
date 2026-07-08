"""GNSS TEC connector: world 1x1-degree 5-min TEC maps via CEDAR Madrigal.

Third discipline for the cross-network program: ionospheric total
electron content from the world-wide GNSS receiver network (Madrigal
instrument 8000, kindat 3500, "TEC binned 1 degree by 1 degree by
5 min", MIT Haystack / A. Coster). Data are extracted server-side with
isprintService: one request per day covers the boxes of ALL virtual
stations at once (OR-ranges in the gdlat/glon filters; the server
applies the cross product of the two OR-lists, so assignment of cells
to stations happens client-side, here).

A "virtual station" is a named lat/lon box (default 3x3 degrees)
co-located with the INTERMAGNET observatories of the second network;
its scalar per 5-min epoch is the median vertical TEC (TECU) over the
box cells that reported data. Co-location is deliberate: the third
discipline then watches the same patches of the ionosphere/ground as
the second, and a cross-network candidate has one geography to argue
about, not three.

RULES OF THE ROAD: Madrigal data are open; results built on them must
acknowledge the CEDAR Madrigal database and the MIT Haystack GNSS TEC
group (Rideout & Coster 2006, GPS Solutions 10:219; Vierinen et al.
2016, doi:10.5194/amt-9-1303-2016), see cedar.openmadrigal.org. Do not
hammer the endpoint: fetches are daily-chunked and cached under
data/cache/gnss_tec/.
"""

import hashlib
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

MADRIGAL_BASE_URL = "https://cedar.openmadrigal.org"
INSTRUMENT_CODE = 8000       # World-wide GNSS Receiver Network
KINDAT_BINNED_TEC = 3500     # TEC binned 1x1 degree, 5 min
PREFERRED_CATEGORY = 1       # "default" file of the experiment (final)
BOX_HALF_DEG = 1.5
FETCH_TIMEOUT_S = 600        # a cold isprint over a day file takes minutes

# Virtual stations co-located with the second-network observatories.
DEFAULT_STATIONS: dict[str, tuple[float, float]] = {
    "ESK": (55.31, -3.21),
    "NGK": (52.07, 12.68),
    "BOU": (40.14, -105.24),
    "TUC": (32.17, -110.73),
    "HON": (21.32, -158.00),
    "KAK": (36.23, 140.19),
    "CNB": (-35.32, 149.36),
    "HER": (-34.43, 19.23),
}

USER_FULLNAME = "AMSG pipeline"
USER_EMAIL = "mashkaclaude@proton.me"
USER_AFFILIATION = "independent"


def _parse_time(value):
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Could not parse time '{value}'")
    return parsed.to_pydatetime()


def _format_cache_stamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def station_spec_key(stations: dict[str, tuple[float, float]],
                     box_half_deg: float = BOX_HALF_DEG) -> str:
    """Stable 8-hex key of the station-set geometry for cache names."""
    parts = sorted(
        f"{name}:{lat:.2f}:{lon:.2f}:{box_half_deg:.2f}"
        for name, (lat, lon) in stations.items()
    )
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:8]


def _cache_path(cache_dir: Path, day: datetime, spec_key: str) -> Path:
    return cache_dir / f"{day.astimezone(timezone.utc):%Y%m%d}__{spec_key}.txt"


def _check_boxes(stations: dict[str, tuple[float, float]],
                 box_half_deg: float) -> None:
    for name, (lat, lon) in stations.items():
        if abs(lat) + box_half_deg > 89.5:
            raise ValueError(f"{name}: box touches the pole")
        if abs(lon) + box_half_deg > 180.0:
            raise ValueError(
                f"{name}: box crosses the antimeridian - not supported"
            )


def build_filters(stations: dict[str, tuple[float, float]],
                  box_half_deg: float = BOX_HALF_DEG) -> str:
    """isprint filter string: OR-ranges over gdlat and glon.

    isprint ANDs the two filters, so the server returns the cross
    product of all lat bands with all lon bands; cells outside every
    real box are dropped in `station_frame`. Cheap: the cross product
    of 8 stations is <= 64 boxes of ~9 cells against a 64800-cell map.
    """
    _check_boxes(stations, box_half_deg)
    lat_ranges = "or".join(
        f"{lat - box_half_deg:.2f},{lat + box_half_deg:.2f}"
        for lat, _ in stations.values()
    )
    lon_ranges = "or".join(
        f"{lon - box_half_deg:.2f},{lon + box_half_deg:.2f}"
        for _, lon in stations.values()
    )
    return f"filter=gdlat,{lat_ranges} filter=glon,{lon_ranges}"


def _service_lines(script: str, params: dict) -> list[str]:
    url = f"{MADRIGAL_BASE_URL}/{script}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response:
        text = response.read().decode("utf-8", errors="replace")
    return [line for line in text.splitlines() if line.strip()]


def day_experiment_file(day: datetime) -> str | None:
    """Absolute server path of the day's binned-TEC file, or None."""
    day = day.astimezone(timezone.utc)
    params = {
        "code": INSTRUMENT_CODE,
        "startyear": day.year, "startmonth": day.month, "startday": day.day,
        "starthour": 0, "startmin": 0, "startsec": 0,
        "endyear": day.year, "endmonth": day.month, "endday": day.day,
        "endhour": 23, "endmin": 59, "endsec": 59,
        "local": 0,
    }
    exp_id = None
    for line in _service_lines("getExperimentsService.py", params):
        fields = line.split(",")
        if len(fields) < 10:
            continue
        try:
            starts = (int(fields[7]), int(fields[8]), int(fields[9]))
        except ValueError:
            continue
        if starts == (day.year, day.month, day.day):
            exp_id = fields[0]
            break
    if exp_id is None:
        return None

    candidates = []
    for line in _service_lines("getExperimentFilesService.py",
                               {"id": exp_id}):
        fields = line.split(",")
        if len(fields) < 4:
            continue
        try:
            kindat, category = int(fields[1]), int(fields[3])
        except ValueError:
            continue
        if kindat == KINDAT_BINNED_TEC:
            candidates.append((category, fields[0]))
    if not candidates:
        return None
    preferred = [path for cat, path in candidates
                 if cat == PREFERRED_CATEGORY]
    if preferred:
        return preferred[0]
    return sorted(candidates)[0][1]


def parse_isprint(text: str) -> pd.DataFrame:
    """isprint ascii (ut1_unix gdlat glon tec) -> DataFrame.

    Non-numeric tokens (isprint prints 'missing'/'assumed' markers) and
    malformed lines are dropped.
    """
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        rows.append(parts[:4])
    if not rows:
        return pd.DataFrame(columns=["Time", "gdlat", "glon", "tec"])
    raw = pd.DataFrame(rows, columns=["ut1_unix", "gdlat", "glon", "tec"])
    for col in raw.columns:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna()
    out = pd.DataFrame({
        "Time": pd.to_datetime(raw["ut1_unix"], unit="s", utc=True),
        "gdlat": raw["gdlat"].astype(float),
        "glon": raw["glon"].astype(float),
        "tec": raw["tec"].astype(float),
    })
    return out.reset_index(drop=True)


def fetch_gnss_tec_day(
    day: str | datetime,
    stations: dict[str, tuple[float, float]] | None = None,
    box_half_deg: float = BOX_HALF_DEG,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """One UTC day of box cells for all stations: Time/gdlat/glon/tec."""
    day_dt = _parse_time(day) if isinstance(day, str) else day
    stations = stations or DEFAULT_STATIONS
    cache_dir = cache_dir or Path("data") / "cache" / "gnss_tec"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_path(cache_dir, day_dt,
                             station_spec_key(stations, box_half_deg))

    if cache_path.exists() and not refresh:
        return parse_isprint(cache_path.read_text(encoding="utf-8"))

    file_path = day_experiment_file(day_dt)
    if file_path is None:
        print(f"GNSS TEC: no experiment file for {day_dt:%Y-%m-%d}, skipping")
        return parse_isprint("")

    params = [
        ("file", file_path),
        ("parms", "ut1_unix"),
        ("parms", "gdlat"),
        ("parms", "glon"),
        ("parms", "tec"),
        ("filters", build_filters(stations, box_half_deg)),
        ("user_fullname", USER_FULLNAME),
        ("user_email", USER_EMAIL),
        ("user_affiliation", USER_AFFILIATION),
    ]
    url = (f"{MADRIGAL_BASE_URL}/isprintService.py?"
           f"{urllib.parse.urlencode(params)}")
    with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as response:
        text = response.read().decode("utf-8", errors="replace")
    if "Error occurred" in text or "Traceback" in text:
        raise RuntimeError(
            f"Madrigal isprint error for {day_dt:%Y-%m-%d}: {text[:300]}"
        )
    cache_path.write_text(text, encoding="utf-8")
    return parse_isprint(text)


def station_frame(
    cells: pd.DataFrame,
    stations: dict[str, tuple[float, float]] | None = None,
    box_half_deg: float = BOX_HALF_DEG,
) -> pd.DataFrame:
    """Wide frame: Time + median box TEC (TECU) per virtual station."""
    stations = stations or DEFAULT_STATIONS
    if cells.empty:
        return pd.DataFrame(columns=["Time", *stations])
    pieces = {}
    for name, (lat, lon) in stations.items():
        box = cells[
            cells["gdlat"].between(lat - box_half_deg, lat + box_half_deg)
            & cells["glon"].between(lon - box_half_deg, lon + box_half_deg)
        ]
        if box.empty:
            continue
        pieces[name] = box.groupby("Time")["tec"].median()
    if not pieces:
        return pd.DataFrame(columns=["Time", *stations])
    wide = pd.DataFrame(pieces)
    wide.index.name = "Time"
    return wide.sort_index().reset_index()


def fetch_gnss_tec(
    start: str | datetime,
    end: str | datetime,
    stations: dict[str, tuple[float, float]] | None = None,
    box_half_deg: float = BOX_HALF_DEG,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Wide frame over [start, end): one day-request at a time, cached."""
    start_dt = _parse_time(start) if isinstance(start, str) else start
    end_dt = _parse_time(end) if isinstance(end, str) else end
    stations = stations or DEFAULT_STATIONS

    parts = []
    cursor = start_dt.astimezone(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    while cursor < end_dt:
        cells = fetch_gnss_tec_day(
            cursor, stations, box_half_deg=box_half_deg,
            cache_dir=cache_dir, refresh=refresh,
        )
        wide = station_frame(cells, stations, box_half_deg=box_half_deg)
        if not wide.empty:
            parts.append(wide)
        cursor += timedelta(days=1)
    if not parts:
        return pd.DataFrame(columns=["Time", *stations])
    merged = pd.concat(parts, ignore_index=True)
    merged = merged.drop_duplicates(subset="Time", keep="last")
    mask = (merged["Time"] >= pd.Timestamp(start_dt)) & (
        merged["Time"] < pd.Timestamp(end_dt)
    )
    return merged[mask].sort_values("Time").reset_index(drop=True)


def parse_station_tokens(tokens: list[str]) -> dict[str, tuple[float, float]]:
    """CLI station spec: NAME (known default) or NAME:lat:lon."""
    stations = {}
    for token in tokens:
        if ":" in token:
            name, lat, lon = token.split(":")
            stations[name] = (float(lat), float(lon))
        elif token in DEFAULT_STATIONS:
            stations[token] = DEFAULT_STATIONS[token]
        else:
            raise ValueError(
                f"Unknown station '{token}' - use NAME:lat:lon for "
                f"custom boxes (known: {', '.join(DEFAULT_STATIONS)})"
            )
    return stations


def run_gnss_tec_demo(
    project_root: Path,
    start: str,
    days: int,
    stations: list[str] | None = None,
    box_half_deg: float = BOX_HALF_DEG,
    save_csv: bool = True,
):
    start_dt = _parse_time(start)
    end_dt = start_dt + timedelta(days=int(days))
    station_map = (
        parse_station_tokens(stations) if stations else dict(DEFAULT_STATIONS)
    )
    cache_dir = project_root / "data" / "cache" / "gnss_tec"
    wide = fetch_gnss_tec(
        start_dt, end_dt, station_map,
        box_half_deg=box_half_deg, cache_dir=cache_dir,
    )
    if wide.empty:
        raise RuntimeError("Madrigal returned no TEC data for any station.")

    print("GNSS TEC demo (CEDAR Madrigal, instrument 8000, kindat 3500)")
    print(f"Time range: {start_dt.isoformat()} -> {end_dt.isoformat()}")
    expected = int((end_dt - start_dt).total_seconds() // 300)
    data = wide.drop(columns=["Time"])
    for name in data.columns:
        values = pd.to_numeric(data[name], errors="coerce")
        valid = int(values.notna().sum())
        print(f"  {name}: epochs={valid} coverage={valid / expected:.3f} "
              f"median_TEC={values.median():.2f} TECU")

    if save_csv:
        derived_dir = project_root / "data" / "derived"
        derived_dir.mkdir(parents=True, exist_ok=True)
        joined = "-".join(station_map)
        out_name = (
            f"gnss_tec_{_format_cache_stamp(start_dt)}__"
            f"{_format_cache_stamp(end_dt)}__{joined}.csv"
        )
        output_path = derived_dir / out_name
        wide.to_csv(output_path, index=False)
        print("Saved:", output_path)
    return wide
