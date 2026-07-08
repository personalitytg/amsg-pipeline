import pandas as pd

from amsg.network_coincidence import analyze_events, _haversine_km


def _meta():
    frame = pd.DataFrame(
        {
            "station": ["OULU", "MXCO", "TERA"],
            "latitude_deg": [65.05, 19.33, -66.65],
            "longitude_deg": [25.47, -99.18, 140.00],
        }
    )
    return frame.set_index("station")


def test_haversine_antipodal_scale():
    half_circumference = _haversine_km(0.0, 0.0, 0.0, 180.0)
    assert 19000 < half_circumference < 21000


def test_analyze_counts_stations_and_spread():
    events = pd.DataFrame(
        [
            {
                "event_id": "e0001",
                "event_start": "2019-10-05T00:00:00+00:00",
                "event_end": "2019-10-05T06:00:00+00:00",
                "sources_involved": "nmdb_OULU|nmdb_MXCO|nmdb_TERA",
            },
            {
                "event_id": "e0002",
                "event_start": "2019-10-10T00:00:00+00:00",
                "event_end": "2019-10-10T02:00:00+00:00",
                "sources_involved": "nmdb_OULU|omni_bz",
            },
        ]
    )
    result = analyze_events(events, _meta())

    assert list(result["event_id"]) == ["e0001", "e0002"]
    top = result.iloc[0]
    assert top["n_stations"] == 3
    assert top["both_hemispheres"]
    assert top["max_distance_km"] > 10000

    single = result.iloc[1]
    assert single["n_stations"] == 1
    assert single["max_distance_km"] == 0.0
    assert not single["both_hemispheres"]


def test_analyze_accepts_coincidence_scan_format():
    # coincidence_scan writes bare station names in stations_hit;
    # the geographic profile must work on that output directly.
    events = pd.DataFrame(
        [
            {
                "event_id": "c0001",
                "event_start": "2019-10-05T00:00:00+00:00",
                "event_end": "2019-10-05T06:00:00+00:00",
                "stations_hit": "OULU|MXCO|TERA",
            }
        ]
    )
    result = analyze_events(events, _meta())
    assert result.iloc[0]["n_stations"] == 3
    assert result.iloc[0]["both_hemispheres"]


def test_analyze_flags_unknown_stations():
    events = pd.DataFrame(
        [
            {
                "event_id": "e0001",
                "event_start": "2019-10-05T00:00:00+00:00",
                "event_end": "2019-10-05T06:00:00+00:00",
                "sources_involved": "nmdb_OULU|nmdb_XXXX",
            }
        ]
    )
    result = analyze_events(events, _meta())
    assert result.iloc[0]["stations_without_metadata"] == "XXXX"
    assert result.iloc[0]["n_stations"] == 2
