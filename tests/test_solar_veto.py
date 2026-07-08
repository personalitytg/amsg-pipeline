import numpy as np
import pandas as pd

from amsg.solar_veto import summarize_event_conditions


def _omni_frame(flow_speed=380.0, sym_h=-5.0, bz=1.0, density=5.0):
    index = pd.date_range("2019-10-05T00:00:00Z", periods=24 * 60, freq="1min")
    return pd.DataFrame(
        {
            "flow_speed": np.full(len(index), flow_speed),
            "SYM_H": np.full(len(index), sym_h),
            "BZ_GSM": np.full(len(index), bz),
            "proton_density": np.full(len(index), density),
        },
        index=index,
    )


def test_quiet_conditions_pass():
    omni = _omni_frame()
    summary = summarize_event_conditions(
        omni, "2019-10-05T10:00:00Z", "2019-10-05T12:00:00Z"
    )
    assert summary["solar_quiet"] is True
    assert summary["omni_coverage"] == 1.0


def test_storm_conditions_vetoed():
    omni = _omni_frame(flow_speed=650.0, sym_h=-80.0)
    summary = summarize_event_conditions(
        omni, "2019-10-05T10:00:00Z", "2019-10-05T12:00:00Z"
    )
    assert summary["solar_quiet"] is False
    assert summary["flow_speed_max"] == 650.0
    assert summary["sym_h_min"] == -80.0


def test_no_omni_coverage_returns_unknown():
    omni = _omni_frame()
    summary = summarize_event_conditions(
        omni, "2020-01-01T00:00:00Z", "2020-01-01T02:00:00Z"
    )
    assert summary["solar_quiet"] is None
    assert summary["omni_coverage"] == 0.0


def _decimate(omni: pd.DataFrame, keep_every: int = 10) -> pd.DataFrame:
    sparse = omni.copy()
    drop = np.ones(len(sparse), dtype=bool)
    drop[::keep_every] = False
    sparse.iloc[drop] = np.nan
    return sparse


def test_low_coverage_quiet_becomes_unknown():
    # "Quiet" from a handful of points is absence of evidence: a storm
    # hiding in an OMNI gap must not promote the event to interesting.
    omni = _decimate(_omni_frame())  # 10% coverage, quiet values
    summary = summarize_event_conditions(
        omni, "2019-10-05T10:00:00Z", "2019-10-05T12:00:00Z"
    )
    assert summary["omni_coverage"] < 0.5
    assert summary["solar_quiet"] is None


def test_low_coverage_storm_still_vetoed():
    # Asymmetry: a storm seen in partial data is still a storm.
    omni = _decimate(_omni_frame(flow_speed=650.0, sym_h=-80.0))
    summary = summarize_event_conditions(
        omni, "2019-10-05T10:00:00Z", "2019-10-05T12:00:00Z"
    )
    assert summary["solar_quiet"] is False


def test_one_parameter_missing_blocks_quiet_verdict():
    # flow_speed present and quiet, SYM_H entirely missing: the verdict
    # must be unknown, not quiet and not vetoed.
    omni = _omni_frame()
    omni["SYM_H"] = np.nan
    summary = summarize_event_conditions(
        omni, "2019-10-05T10:00:00Z", "2019-10-05T12:00:00Z"
    )
    assert summary["solar_quiet"] is None
    assert summary["sym_h_min"] is None
