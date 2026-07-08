"""Tests for the GNSS TEC connector (parser, boxes, filters, cache key)."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amsg.gnss_tec import (  # noqa: E402
    _cache_path,
    build_filters,
    parse_isprint,
    parse_station_tokens,
    station_frame,
    station_spec_key,
)

ISPRINT_SAMPLE = """\
1569888000.000       51.00      11.00   2.42259e+00
1569888000.000       52.00      12.00   2.72724e+00
1569888000.000       61.00      11.00   9.99999e+00
1569888300.000       51.00      11.00   2.10000e+00
1569888300.000       52.00      12.00   missing
garbage line
1569888300.000       52.00
"""


def test_parse_isprint_drops_garbage_and_missing():
    df = parse_isprint(ISPRINT_SAMPLE)
    assert list(df.columns) == ["Time", "gdlat", "glon", "tec"]
    # 5 well-formed rows, one of them 'missing' -> dropped
    assert len(df) == 4
    assert df["Time"].dt.tz is not None
    assert df["Time"].iloc[0] == pd.Timestamp("2019-10-01 00:00:00+00:00")
    assert np.isclose(df["tec"].iloc[0], 2.42259)


def test_parse_isprint_empty():
    assert parse_isprint("").empty
    assert parse_isprint("no data here").empty


def test_station_frame_assigns_boxes_and_medians():
    stations = {"A": (51.5, 11.5), "B": (61.0, 11.0)}
    df = parse_isprint(ISPRINT_SAMPLE)
    wide = station_frame(df, stations, box_half_deg=1.5)
    assert list(wide.columns) == ["Time", "A", "B"]
    assert len(wide) == 2
    # A: median of the two cells at epoch 0
    assert np.isclose(wide["A"].iloc[0], np.median([2.42259, 2.72724]))
    # B: the 61N cell belongs to B only
    assert np.isclose(wide["B"].iloc[0], 9.99999)
    # B has no data at the second epoch
    assert np.isnan(wide["B"].iloc[1])


def test_station_frame_cross_product_cells_are_not_double_counted():
    # A cell at (51, 149) sits in the lat band of A and the lon band
    # of B (server cross product) but inside neither real box.
    stations = {"A": (51.0, 11.0), "B": (-35.0, 149.0)}
    text = "1569888000.000 51.00 149.00 5.0\n"
    wide = station_frame(parse_isprint(text), stations, box_half_deg=1.5)
    assert wide.empty


def test_build_filters_or_ranges_and_negative_lon():
    stations = {"A": (51.0, 11.0), "B": (21.32, -158.0)}
    filters = build_filters(stations, box_half_deg=1.5)
    assert filters.startswith("filter=gdlat,49.50,52.50or19.82,22.82")
    assert "filter=glon,9.50,12.50or-159.50,-156.50" in filters


def test_build_filters_rejects_antimeridian_box():
    try:
        build_filters({"X": (0.0, 179.5)}, box_half_deg=1.5)
    except ValueError as exc:
        assert "antimeridian" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_cache_key_is_geometry_sensitive(tmp_path):
    import datetime as dt
    day = dt.datetime(2019, 10, 1, tzinfo=dt.timezone.utc)
    key_a = station_spec_key({"A": (51.0, 11.0)})
    key_b = station_spec_key({"A": (51.0, 12.0)})
    assert key_a != key_b
    path = _cache_path(tmp_path, day, key_a)
    assert path.name == f"20191001__{key_a}.txt"


def test_parse_station_tokens():
    stations = parse_station_tokens(["ESK", "X:10.5:-20.25"])
    assert stations["ESK"][0] > 50
    assert stations["X"] == (10.5, -20.25)
    try:
        parse_station_tokens(["NOPE"])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
