"""INTERMAGNET connector: definitive 1-minute observatory data via BGS GIN.

Second network for the cross-network coincidence idea: ground
magnetometer observatories, fetched observatory-wise in day chunks
(mirroring the NMDB station-wise pattern) from the BGS GIN web service
(https://imag-data.bgs.ac.uk/GIN_V1/GINServices), IAGA-2002 format,
cached under data/cache/intermagnet/.

The pipeline consumes one scalar per observatory: the horizontal
intensity H in nT (hypot(X, Y) when the observatory reports XYZ*,
the reported H column when it reports HDZ*). Horizontal field carries
the ring-current / ionospheric signatures the solar veto knows how to
name, and transient exotic couplings would not care which projection
we watch first.

IAGA-2002 notes: 99999 marks missing data, 88888 "not observed" -
both become NaN. Header lines end with '|'; the column header line
starts with DATE.

CONDITIONS OF USE: INTERMAGNET data come with attribution conditions -
credit INTERMAGNET and the source institutes (www.intermagnet.org)
whenever results built on these data are shared; do not hammer the
GIN endpoint - fetches are chunked and cached.
"""

import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

GIN_BASE_URL = "https://imag-data.bgs.ac.uk/GIN_V1/GINServices"
DEFAULT_PUBLICATION_STATE = "definitive"
MAX_CHUNK_DAYS = 28
MISSING_VALUES = (99999.0, 88888.0)


def _parse_time(value):
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Could not parse time '{value}'")
    return parsed.to_pydatetime()


def _format_cache_stamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _cache_path(
    cache_dir: Path,
    observatory: str,
    start: datetime,
    end: datetime,
    publication_state: str,
) -> Path:
    name = (
        f"{observatory}__{_format_cache_stamp(start)}__"
        f"{_format_cache_stamp(end)}__{publication_state}.txt"
    )
    return cache_dir / name


def parse_iaga2002(text: str) -> pd.DataFrame:
    """Parse IAGA-2002 text into Time + component columns (suffix letters)."""
    header_cols: list[str] | None = None
    rows = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            continue
        if line.startswith("DATE"):
            header_cols = line.replace("|", "").split()
            continue
        if line.endswith("|") or line.startswith("#"):
            continue
        if header_cols is None:
            continue
        parts = line.split()
        if len(parts) != len(header_cols):
            continue
        rows.append(parts)
    if header_cols is None or not rows:
        return pd.DataFrame()
    raw = pd.DataFrame(rows, columns=header_cols)
    times = pd.to_datetime(
        raw["DATE"] + " " + raw["TIME"], utc=True, errors="coerce",
        format="%Y-%m-%d %H:%M:%S.%f",
    )
    out = {"Time": times}
    for col in header_cols[3:]:
        # column names are like ESKX / ESKY / ESKZ / ESKG: keep the
        # component letter, the observatory is known from the request
        component = col[-1]
        values = pd.to_numeric(raw[col], errors="coerce")
        for marker in MISSING_VALUES:
            values = values.mask(values >= marker - 0.5)
        out[component] = values
    frame = pd.DataFrame(out).dropna(subset=["Time"])
    return frame.reset_index(drop=True)


def horizontal_intensity(components: pd.DataFrame) -> pd.Series:
    """H in nT from whatever the observatory reports."""
    if "H" in components.columns:
        return components["H"]
    if "X" in components.columns and "Y" in components.columns:
        return pd.Series(
            np.hypot(components["X"].to_numpy(dtype=float),
                     components["Y"].to_numpy(dtype=float)),
            index=components.index,
        )
    raise ValueError(
        f"Cannot form horizontal intensity from columns "
        f"{list(components.columns)}"
    )


def fetch_intermagnet(
    observatory: str,
    start: str | datetime,
    end: str | datetime,
    publication_state: str = DEFAULT_PUBLICATION_STATE,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """One observatory, one span (<= MAX_CHUNK_DAYS): Time + components."""
    start_dt = _parse_time(start) if isinstance(start, str) else start
    end_dt = _parse_time(end) if isinstance(end, str) else end
    cache_dir = cache_dir or Path("data") / "cache" / "intermagnet"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_path(cache_dir, observatory, start_dt, end_dt,
                             publication_state)

    if cache_path.exists() and not refresh:
        text = cache_path.read_text(encoding="utf-8")
    else:
        days = max(1, int(round((end_dt - start_dt).total_seconds() / 86400)))
        params = {
            "Request": "GetData",
            "format": "Iaga2002",
            "observatoryIagaCode": observatory,
            "samplesPerDay": "minute",
            "publicationState": publication_state,
            "dataStartDate": start_dt.astimezone(timezone.utc).strftime("%Y-%m-%d"),
            "dataDuration": days,
        }
        url = f"{GIN_BASE_URL}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
        text = payload.decode("utf-8", errors="replace")
        if "<html" in text[:200].lower():
            raise RuntimeError(
                f"GIN error for {observatory} {params['dataStartDate']}"
                f"+{days}d: {text[:300]}"
            )
        cache_path.write_bytes(payload)
    return parse_iaga2002(text)


def _chunk_spans(start_dt: datetime, end_dt: datetime):
    chunk = timedelta(days=MAX_CHUNK_DAYS)
    spans = []
    cursor = start_dt
    while cursor < end_dt:
        span_end = min(cursor + chunk, end_dt)
        spans.append((cursor, span_end))
        cursor = span_end
    return spans


def fetch_intermagnet_observatorywise(
    observatories: list[str],
    start: str | datetime,
    end: str | datetime,
    publication_state: str = DEFAULT_PUBLICATION_STATE,
    cache_dir: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Wide frame: Time + one H column (nT) per observatory."""
    start_dt = _parse_time(start) if isinstance(start, str) else start
    end_dt = _parse_time(end) if isinstance(end, str) else end
    spans = _chunk_spans(start_dt, end_dt)

    merged = None
    for obs in observatories:
        parts = []
        failed = False
        for span_start, span_end in spans:
            try:
                df = fetch_intermagnet(
                    obs, span_start, span_end,
                    publication_state=publication_state,
                    cache_dir=cache_dir, refresh=refresh,
                )
            except Exception as exc:
                print(f"INTERMAGNET: observatory {obs} failed ({exc}), skipping")
                failed = True
                break
            if df.empty or "Time" not in df.columns:
                print(f"INTERMAGNET: observatory {obs} returned no data, skipping")
                failed = True
                break
            part = pd.DataFrame({
                "Time": df["Time"],
                obs: horizontal_intensity(df.drop(columns=["Time"])),
            })
            parts.append(part)
        if failed or not parts:
            continue
        obs_df = pd.concat(parts, ignore_index=True)
        obs_df = obs_df.drop_duplicates(subset="Time", keep="last")
        merged = (
            obs_df if merged is None
            else merged.merge(obs_df, on="Time", how="outer")
        )

    if merged is None:
        return pd.DataFrame()
    return merged.sort_values("Time").reset_index(drop=True)


def run_intermagnet_demo(
    project_root: Path,
    start: str,
    days: int,
    observatories: list[str],
    publication_state: str = DEFAULT_PUBLICATION_STATE,
    save_csv: bool = True,
):
    start_dt = _parse_time(start)
    end_dt = start_dt + timedelta(days=int(days))
    cache_dir = project_root / "data" / "cache" / "intermagnet"
    df = fetch_intermagnet_observatorywise(
        observatories, start_dt, end_dt,
        publication_state=publication_state, cache_dir=cache_dir,
    )
    if df.empty:
        raise RuntimeError("INTERMAGNET returned no data for any observatory.")

    print("INTERMAGNET demo")
    print(f"Time range: {start_dt.isoformat()} -> {end_dt.isoformat()}")
    time_series = pd.to_datetime(df["Time"], utc=True, errors="coerce")
    data = df.drop(columns=["Time"])
    expected = int((end_dt - start_dt).total_seconds() // 60)
    for obs in data.columns:
        values = pd.to_numeric(data[obs], errors="coerce")
        valid = int(values.notna().sum())
        print(f"  {obs}: points={valid} coverage={valid / expected:.3f} "
              f"median_H={values.median():.1f} nT")

    if save_csv:
        derived_dir = project_root / "data" / "derived"
        derived_dir.mkdir(parents=True, exist_ok=True)
        joined = "-".join(observatories)
        out_name = (
            f"intermagnet_{_format_cache_stamp(start_dt)}__"
            f"{_format_cache_stamp(end_dt)}__{joined}.csv"
        )
        output_path = derived_dir / out_name
        out = pd.DataFrame({"Time": time_series})
        for obs in data.columns:
            out[obs] = pd.to_numeric(data[obs], errors="coerce")
        out.to_csv(output_path, index=False)
        print("Saved:", output_path)
    return df
