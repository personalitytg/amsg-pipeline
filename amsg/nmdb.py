import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

NMDB_BASE_URL = "https://www.nmdb.eu/nest/draw_graph.php"
DEFAULT_DTYPE = "corr_for_efficiency"
DEFAULT_TABCHOICE = "ori"
DEFAULT_YUNITS = 0


def _parse_time(value):
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Could not parse time '{value}'")
    return parsed.to_pydatetime()


def _format_cache_stamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _cache_path(
    cache_dir: Path,
    stations: list[str],
    start: datetime,
    end: datetime,
    dtype: str,
    tresolution: int | None = None,
    tabchoice: str = DEFAULT_TABCHOICE,
    yunits: int = DEFAULT_YUNITS,
) -> Path:
    stations_joined = "-".join(stations)
    resolution_tag = f"__res{tresolution}" if tresolution else ""
    # Tag only non-default tabchoice/yunits so the legacy cache
    # (all fetched with defaults) keeps its byte-identical filenames.
    tabchoice_tag = f"__tab{tabchoice}" if tabchoice != DEFAULT_TABCHOICE else ""
    yunits_tag = f"__yu{yunits}" if yunits != DEFAULT_YUNITS else ""
    name = (
        f"{stations_joined}__{_format_cache_stamp(start)}__{_format_cache_stamp(end)}"
        f"__{dtype}{resolution_tag}{tabchoice_tag}{yunits_tag}.txt"
    )
    return cache_dir / name


def _build_params(
    stations: list[str],
    start: datetime,
    end: datetime,
    dtype: str,
    tabchoice: str,
    yunits: int,
    tresolution: int | None = None,
):
    params = {
        "wget": 1,
        "output": "ascii",
        "tabchoice": tabchoice,
        "dtype": dtype,
        "date_choice": "bydate",
        "start_year": start.year,
        "start_month": f"{start.month:02d}",
        "start_day": f"{start.day:02d}",
        "start_hour": f"{start.hour:02d}",
        "start_min": f"{start.minute:02d}",
        "end_year": end.year,
        "end_month": f"{end.month:02d}",
        "end_day": f"{end.day:02d}",
        "end_hour": f"{end.hour:02d}",
        "end_min": f"{end.minute:02d}",
        "yunits": yunits,
    }
    if tresolution:
        params["tresolution"] = int(tresolution)
    query = urllib.parse.urlencode(params)
    station_params = "&".join(
        urllib.parse.urlencode({"stations[]": station}) for station in stations
    )
    return f"{query}&{station_params}"


def parse_nmdb_text(text: str, station_hint: list[str] | None = None) -> pd.DataFrame:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    header_line = None
    data_lines = []

    for line in lines:
        if line.startswith("#"):
            continue
        if ";" in line:
            data_lines.append(line)
        else:
            header_line = line

    if not header_line:
        raise ValueError("NMDB header line with station names not found.")

    stations = header_line.split()
    if not stations:
        raise ValueError("NMDB header did not include station names.")

    # Single-station responses use a column header like
    # "start_date_time MCORR_E" instead of station names.
    if stations[0] == "start_date_time":
        value_columns = stations[1:]
        if station_hint and len(station_hint) == len(value_columns):
            stations = list(station_hint)
        else:
            stations = value_columns

    n_cols = 1 + len(stations)
    parts_rows = [
        parts
        for parts in ([part.strip() for part in line.split(";")] for line in data_lines)
        if len(parts) >= n_cols
    ]
    if not parts_rows:
        frame = {"Time": pd.Series([], dtype="datetime64[ns, UTC]")}
        for station in stations:
            frame[station] = pd.Series([], dtype=float)
        return pd.DataFrame(frame)

    raw = pd.DataFrame(parts_rows)
    # Vectorized timestamp parse with the fixed NMDB format: the per-row
    # pd.to_datetime it replaces re-guessed the format on every line
    # (~0.7 ms/row, i.e. ~30 s per 28-day chunk — the campaign's hot spot).
    times = pd.to_datetime(
        raw[0], utc=True, errors="coerce", format="%Y-%m-%d %H:%M:%S"
    )
    if times.isna().all():
        times = pd.to_datetime(raw[0], utc=True, errors="coerce")
    valid = times.notna()

    frame = {"Time": times[valid].reset_index(drop=True)}
    for idx, station in enumerate(stations, start=1):
        frame[station] = (
            pd.to_numeric(raw[idx][valid], errors="coerce")
            .astype(float)
            .reset_index(drop=True)
        )
    return pd.DataFrame(frame)


def fetch_nmdb(
    stations: list[str],
    start: str | datetime,
    end: str | datetime,
    dtype: str = DEFAULT_DTYPE,
    tabchoice: str = DEFAULT_TABCHOICE,
    yunits: int = DEFAULT_YUNITS,
    tresolution: int | None = None,
    cache_dir: Path | None = None,
    refresh: bool = False,
):
    if isinstance(start, str):
        start_dt = _parse_time(start)
    else:
        start_dt = start
    if isinstance(end, str):
        end_dt = _parse_time(end)
    else:
        end_dt = end

    cache_dir = cache_dir or Path("data") / "cache" / "nmdb"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_path(
        cache_dir, stations, start_dt, end_dt, dtype, tresolution,
        tabchoice=tabchoice, yunits=yunits,
    )

    if cache_path.exists() and not refresh:
        text = cache_path.read_text(encoding="utf-8")
    else:
        query = _build_params(
            stations, start_dt, end_dt, dtype, tabchoice, yunits, tresolution
        )
        url = f"{NMDB_BASE_URL}?{query}"
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
        cache_path.write_bytes(payload)
        text = payload.decode("utf-8", errors="replace")

    return parse_nmdb_text(text, station_hint=stations)


# NEST row budget per response. A 1-min single-station request longer than
# ~30 days exceeds it and gets silently coarsened (verified: 31 days at
# tresolution=1 returns 2-min data). Keep chunks safely below the cap.
NEST_MAX_ROWS = 43200
MAX_CHUNK_DAYS = 28


def _chunk_spans(start_dt: datetime, end_dt: datetime, tresolution: int | None):
    resolution = max(1, int(tresolution or 1))
    max_minutes = NEST_MAX_ROWS * resolution
    chunk = min(timedelta(days=MAX_CHUNK_DAYS), timedelta(minutes=max_minutes))
    spans = []
    cursor = start_dt
    while cursor < end_dt:
        span_end = min(cursor + chunk, end_dt)
        spans.append((cursor, span_end))
        cursor = span_end
    return spans


def fetch_nmdb_stationwise(
    stations: list[str],
    start: str | datetime,
    end: str | datetime,
    dtype: str = DEFAULT_DTYPE,
    tabchoice: str = DEFAULT_TABCHOICE,
    yunits: int = DEFAULT_YUNITS,
    tresolution: int | None = None,
    cache_dir: Path | None = None,
    refresh: bool = False,
):
    """Fetch stations one request at a time, in row-budget chunks, merge on Time.

    NEST silently coarsens time resolution when a response would exceed its
    row budget (~2000 rows for multi-station, ~43200 for single-station).
    Single-station requests chunked below the budget are the only reliable
    way to get true 1-minute data for many stations over long spans.
    """
    start_dt = _parse_time(start) if isinstance(start, str) else start
    end_dt = _parse_time(end) if isinstance(end, str) else end
    spans = _chunk_spans(start_dt, end_dt, tresolution)

    merged = None
    for station in stations:
        parts = []
        failed = False
        for span_start, span_end in spans:
            try:
                df = fetch_nmdb(
                    stations=[station],
                    start=span_start,
                    end=span_end,
                    dtype=dtype,
                    tabchoice=tabchoice,
                    yunits=yunits,
                    tresolution=tresolution,
                    cache_dir=cache_dir,
                    refresh=refresh,
                )
            except Exception as exc:
                print(f"NMDB: station {station} failed ({exc}), skipping")
                failed = True
                break
            if df.empty or "Time" not in df.columns or station not in df.columns:
                print(f"NMDB: station {station} returned no data, skipping")
                failed = True
                break
            parts.append(df[["Time", station]])
        if failed or not parts:
            continue
        station_df = pd.concat(parts, ignore_index=True)
        station_df = station_df.drop_duplicates(subset="Time", keep="last")
        merged = (
            station_df
            if merged is None
            else merged.merge(station_df, on="Time", how="outer")
        )

    if merged is None:
        return pd.DataFrame()
    return merged.sort_values("Time").reset_index(drop=True)


def parse_start_end(start: str, days: int):
    start_dt = _parse_time(start)
    end_dt = start_dt + timedelta(days=int(days))
    return start_dt, end_dt


def run_nmdb_demo(
    project_root: Path,
    start: str,
    days: int,
    stations: list[str],
    dtype: str = DEFAULT_DTYPE,
    tabchoice: str = DEFAULT_TABCHOICE,
    yunits: int = DEFAULT_YUNITS,
    tresolution: int | None = None,
    save_csv: bool = True,
):
    start_dt, end_dt = parse_start_end(start, days)

    cache_dir = project_root / "data" / "cache" / "nmdb"
    df = fetch_nmdb_stationwise(
        stations=stations,
        start=start_dt,
        end=end_dt,
        dtype=dtype,
        tabchoice=tabchoice,
        yunits=yunits,
        tresolution=tresolution,
        cache_dir=cache_dir,
    )

    if df.empty or "Time" not in df.columns:
        raise RuntimeError("NMDB response did not contain data.")

    time_series = pd.to_datetime(df["Time"], utc=True, errors="coerce")
    df = df.drop(columns=["Time"])

    print("NMDB demo")
    print(f"Time range: {start_dt.isoformat()} -> {end_dt.isoformat()}")

    for station in df.columns:
        values = pd.to_numeric(df[station], errors="coerce")
        total = len(values)
        missing = int(values.isna().sum())
        missing_fraction = missing / total if total else 0.0
        print(
            f"  {station}: points={total - missing} missing_fraction={missing_fraction:.3f}"
        )

    if save_csv:
        derived_dir = project_root / "data" / "derived"
        derived_dir.mkdir(parents=True, exist_ok=True)
        stations_joined = "-".join(stations)
        out_name = f"nmdb_{_format_cache_stamp(start_dt)}__{_format_cache_stamp(end_dt)}__{stations_joined}.csv"
        output_path = derived_dir / out_name
        df_out = pd.DataFrame({"Time": time_series})
        for station in df.columns:
            df_out[station] = pd.to_numeric(df[station], errors="coerce")
        df_out.to_csv(output_path, index=False)
        print("Saved:", output_path)

    return df
