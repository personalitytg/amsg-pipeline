"""Tests for the INTERMAGNET IAGA-2002 parser and H extraction."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amsg.intermagnet import (  # noqa: E402
    _cache_path,
    horizontal_intensity,
    parse_iaga2002,
)

IAGA_XYZ = """\
 Format                 IAGA-2002                                    |
 Source of Data         Test                                         |
 IAGA Code              ESK                                          |
 Reported               XYZG                                         |
 # a comment line that also ends with a pipe                         |
DATE       TIME         DOY     ESKX      ESKY      ESKZ      ESKG   |
2019-10-01 00:00:00.000 274     17588.40   -541.40  46585.30  49797.84
2019-10-01 00:01:00.000 274     17588.20   -541.10  46585.20  49797.68
2019-10-01 00:02:00.000 274     99999.00  99999.00  99999.00  99999.00
2019-10-01 00:03:00.000 274     17586.10   -540.40  88888.00  49797.21
"""

IAGA_HDZ = """\
 Format                 IAGA-2002                                    |
 IAGA Code              ABC                                          |
 Reported               HDZF                                         |
DATE       TIME         DOY     ABCH      ABCD      ABCZ      ABCF   |
2019-10-01 00:00:00.000 274     20000.10    123.40  40000.00  45000.00
2019-10-01 00:01:00.000 274     20000.30    123.50  40000.10  45000.20
"""


def test_parse_xyz_with_missing_markers():
    df = parse_iaga2002(IAGA_XYZ)
    assert list(df.columns) == ["Time", "X", "Y", "Z", "G"]
    assert len(df) == 4
    assert df["X"].iloc[0] == 17588.40
    # 99999 -> NaN across the whole row of markers
    assert np.isnan(df["X"].iloc[2])
    # 88888 (not observed) -> NaN, but the other columns survive
    assert np.isnan(df["Z"].iloc[3])
    assert df["Y"].iloc[3] == -540.40
    assert df["Time"].dt.tz is not None


def test_horizontal_intensity_from_xyz():
    df = parse_iaga2002(IAGA_XYZ)
    h = horizontal_intensity(df.drop(columns=["Time"]))
    expected = np.hypot(17588.40, -541.40)
    assert np.isclose(h.iloc[0], expected)
    assert np.isnan(h.iloc[2])


def test_horizontal_intensity_prefers_reported_h():
    df = parse_iaga2002(IAGA_HDZ)
    h = horizontal_intensity(df.drop(columns=["Time"]))
    assert np.isclose(h.iloc[0], 20000.10)


def test_empty_text_gives_empty_frame():
    assert parse_iaga2002("").empty
    assert parse_iaga2002("garbage without header").empty


def test_cache_path_encodes_span_and_state(tmp_path):
    import datetime as dt
    start = dt.datetime(2019, 10, 1, tzinfo=dt.timezone.utc)
    end = dt.datetime(2019, 10, 29, tzinfo=dt.timezone.utc)
    path = _cache_path(tmp_path, "ESK", start, end, "definitive")
    assert path.name == (
        "ESK__20191001T000000Z__20191029T000000Z__definitive.txt"
    )
