"""Hardened coincidence channel for the GNSS TEC (third) network.

The third network needs far less machinery than the second: the raw
scanner on box-median TEC gives 17/1/0 candidates per quiet month at
the canonical/hardened/(6, >=6 of 8) grids (part 16 pilot) against
553/193/32 for raw magnetometers — the box median over ~9–12 map cells
already suppresses per-cell noise, and the trailing baseline tracks
the (huge, 105–351% p2p) diurnal wave. No norm subtraction is applied:
there is nothing left that needs one, and both prior networks taught
that subtracting a predictable part exposes the common mode (AR norm,
part 1; Sq template, part 9).

What remains, both transferred from the second network (part 10):

1. **Sigma floor in TECU** (default 0.15): quiet-night rolling sigma
   drops into the tail where it is FICTION — below the map's own
   propagated uncertainty at the box median (dtec ~0.3–0.5 TECU per
   cell / sqrt(~9–12 cells) ≈ 0.1–0.16 TECU). Measured on Oct-2019:
   the floor leaves median sigmas (0.46–0.90 TECU) untouched and clips
   2.3% of station-epochs; the pilot's only hardened survivor got its
   z 12.9 at KAK exactly from a 0.099 TECU night sigma (the c0002
   mechanism of the second network, verbatim).
2. **Sign-structure cut**: a global scalar cannot drive a station the
   opposite way at |z| >= `opposite_z` inside the event window. The
   padded corroborated peak (±`sign_pad_bins` bins, counted only for
   stations already opposite in-window at >= `pad_corroboration_z`)
   is REPORTED as `sign_structure_padded`, never cut — part 14
   measured why (structural dead time on background structures).

The raw-support guard of the second network is NOT carried over as a
cut: it exists to catch norm-subtraction artifacts (class c0003), and
this channel subtracts nothing. `structural_cuts` is reused verbatim
for column uniformity with the cross-network machinery, with
`raw_min_nt=0.0` (vacuous: a triggered event always carries its own
sign in its own data); NOTE the `raw_support_nt` column is in TECU
here — the name keeps the cross-machinery contract.

Data are 5-min native (gnss_tec_demo wide CSV). The shared scanner's
rolling windows count ROWS, so minute-parameters are converted:
baseline 120 min = 24 rows, gap 30 min = 6 rows — the same mapping the
scale ladder uses for coarse bins.

Events that survive the cuts go to the standard veto chain
(solar_veto), and the survivors are the TEC side of the cross-network
coincidence search.

CLI:
    python -m amsg tec_scan --csv <gnss_tec_demo wide CSVs...> \
        [--scan-start 2019-10-01]
"""

from pathlib import Path

import pandas as pd

from .coincidence_scan import scan_coincidences
from .intermagnet_scan import structural_cuts

DEFAULT_Z_THRESHOLD = 6.0
DEFAULT_MIN_STATIONS = 6
DEFAULT_BIN_MINUTES = 5
DEFAULT_BASELINE_MINUTES = 120
DEFAULT_BASELINE_GAP_MINUTES = 30
DEFAULT_SIGMA_FLOOR_TECU = 0.15
DEFAULT_OPPOSITE_Z = 5.0
DEFAULT_SIGN_PAD_BINS = 2
DEFAULT_PAD_CORROBORATION_Z = 4.0
NATIVE_STEP_MINUTES = 5


def load_tec_csv(path: Path) -> pd.DataFrame:
    """gnss_tec_demo wide CSV -> 5-min-gridded Time-indexed frame."""
    raw = pd.read_csv(path)
    if "Time" not in raw.columns:
        raise ValueError(f"{path}: no Time column")
    raw["Time"] = pd.to_datetime(raw["Time"], utc=True)
    frame = raw.set_index("Time").sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    for col in frame.columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.asfreq(f"{NATIVE_STEP_MINUTES}min")


def _rows(minutes: int) -> int:
    return max(1, int(round(minutes / NATIVE_STEP_MINUTES)))


def run_tec_scan(
    csv_paths: list[Path],
    scan_start=None,
    output_path: Path | None = None,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    min_stations: int = DEFAULT_MIN_STATIONS,
    baseline_minutes: int = DEFAULT_BASELINE_MINUTES,
    baseline_gap_minutes: int = DEFAULT_BASELINE_GAP_MINUTES,
    sigma_floor: float | None = DEFAULT_SIGMA_FLOOR_TECU,
    opposite_z: float = DEFAULT_OPPOSITE_Z,
    sign_pad_bins: int = DEFAULT_SIGN_PAD_BINS,
    pad_corroboration_z: float = DEFAULT_PAD_CORROBORATION_Z,
):
    """Scan the hardened TEC channel over the given wide CSVs.

    `scan_start` (optional) drops earlier rows after concatenation —
    with a trailing 120+30 min baseline the warm-up is only ~2.5 h, so
    unlike the magnetometer channel no separate fit period is needed.
    """
    frames = [load_tec_csv(Path(p)) for p in csv_paths]
    frame = pd.concat(frames)
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()
    full_idx = pd.date_range(frame.index[0], frame.index[-1],
                             freq=f"{NATIVE_STEP_MINUTES}min")
    frame = frame.reindex(full_idx)
    frame.index.name = "Time"
    if scan_start is not None:
        frame = frame.loc[pd.to_datetime(scan_start, utc=True):]

    baseline_rows = _rows(baseline_minutes)
    gap_rows = _rows(baseline_gap_minutes)
    events = scan_coincidences(
        frame,
        baseline_minutes=baseline_rows,
        baseline_gap_minutes=gap_rows,
        z_threshold=z_threshold,
        min_stations=min_stations,
        bin_minutes=NATIVE_STEP_MINUTES,
        sigma_floor=sigma_floor,
    )
    result = structural_cuts(
        events,
        frame,
        frame,
        baseline_minutes=baseline_rows,
        baseline_gap_minutes=gap_rows,
        bin_minutes=NATIVE_STEP_MINUTES,
        sigma_floor=sigma_floor,
        opposite_z=opposite_z,
        raw_min_nt=0.0,
        sign_pad_bins=sign_pad_bins,
        pad_corroboration_z=pad_corroboration_z,
    )

    if output_path is None:
        first = Path(csv_paths[-1])
        output_path = first.with_name(first.stem + "__hardened_events.csv")
    result.to_csv(output_path, index=False)

    n_survive = int((result["survives_cuts"] == True).sum())  # noqa: E712
    print(
        f"TEC hardened scan: stations={len(frame.columns)}, "
        f"span {frame.index[0].date()}..{frame.index[-1].date()}, "
        f"z>={z_threshold}, min_stations={min_stations}, "
        f"sigma_floor={sigma_floor} TECU"
    )
    print(
        f"events: {len(result)}, cut by sign structure "
        f"{int((result['cut_sign_structure'] == True).sum())}, "  # noqa: E712
        f"survive cuts: {n_survive}"
    )
    for _, row in result.iterrows():
        if row["cut_sign_structure"]:
            verdict = (
                f"SIGN({row['opposite_station']} z={row['opposite_max_z']})"
            )
        elif row["sign_structure_padded"]:
            verdict = (
                f"survives (padded sign flag: "
                f"{row['opposite_padded_station']} "
                f"z={row['opposite_padded_z']}) -> solar_veto"
            )
        else:
            verdict = "survives -> solar_veto"
        print(
            f"  {row['event_id']}: {row['event_start']} "
            f"dur={row['duration_minutes']}min dir={row['direction']} "
            f"peak={row['peak_stations']} | {verdict}"
        )
    if n_survive:
        print(
            "Next: run solar_veto --events-file on this output; "
            "survivors of the veto are candidates."
        )
    print("Saved:", output_path)
    return output_path, result
