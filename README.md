# AMSG: Quiet-Sun Network Coincidence Search

A CPU-only Python pipeline that searches worldwide neutron monitor data
(NMDB) for **globally coincident transients during quiet solar wind** —
simultaneous count-rate excursions at geographically separated stations that
known space-weather physics does not explain — and, when it finds none,
turns that silence into a calibrated upper limit via signal injection.

The approach follows the "use existing sensor networks for exotic-transient
searches" tradition (GPS.DM atomic clock network, GNOME magnetometers):
no template of the *source* is assumed, only its minimal footprint in data —
many independent instruments deviating together, with known drivers vetoed.

## The detection chain

1. **`coincidence_scan`** — per-station robust z-scores against a
   *trailing* rolling baseline (median/MAD, past-only with a guard gap),
   then a search for time bins where ≥ N stations deviate ≥ zσ in the same
   direction. Consecutive bins consolidate into candidate events.
2. **`solar_veto`** — for each candidate, OMNI solar wind conditions
   (flow speed, SYM-H, BZ_GSM, proton density) around the event window;
   events during disturbed wind are flagged as mundane. The verdict is
   asymmetric in data coverage: a storm seen in partial data is a storm,
   but "quiet" requires ≥50% OMNI coverage and data on all four
   parameters — otherwise the event comes back as unknown, never as
   quiet-by-absence-of-evidence.
3. **`sensitivity`** — injects flat fractional transients of known
   amplitude/duration into the real data and measures recovery efficiency.
   This converts a null result into "transients above X% would have been
   seen with efficiency Y".
4. **`network_campaign`** — runs 1–3 month-by-month over the archive:
   fetch, scan, veto, per-month injection check, summary table with a
   `live_fraction` column (share of bins where the trigger could
   actually fire — baseline warm-up and coverage holes are exposure
   lost, and the upper limit should say so). Injections avoid the
   month's own background events and data holes.
5. **`scale_ladder`** — repeats the scan over a grid of timescales
   (1/5/15/60/360-min bins) with scale-matched baselines, per-scale
   calibrated thresholds and bin-matched injection calibration, removing
   the transient-duration assumption. On 2019-10: zero candidates at
   1–60 min; full-efficiency amplitudes 8% (1 min), 4% (5/15 min),
   2% (60 min). The 360-min isotropic channel is background-dominated by
   ordinary heliospheric modulation (candidates persist at any threshold)
   and is marked experimental pending an OMNI-informed baseline model.
6. **`network_coincidence`** — geographic profile of any event list
   (station count, max pairwise distance, hemisphere coverage) using
   [data/nmdb_stations.csv](data/nmdb_stations.csv). Accepts both the
   coincidence-scan format (`stations_hit`) and the legacy pipeline
   format (`sources_involved`).
7. **`rigidity_check`** — "handwriting passport" for candidates:
   scores the per-station response (peak sub-window) against the
   calibrated weather fingerprint with two cuts — pattern (template
   correlation, catches wrong ordering) and flatness (response spread,
   catches station-uniform signals; correlation alone is provably blind
   to them). Responses are measured through the station-sanity mask by
   default, with the matching calibration
   (`data/rigidity_calibration_2020_masked.yaml`). On the clean
   pipeline: flat-signal classification ceiling ~90% from 0.75–1%
   amplitude, operational ~50% at 2% / 83% at 3% (the earlier "95% at
   2%" was partly propped up by fault-inflated weather spread).
   Out-of-year transfer is measured:
   combined false-dismissal 21.5% on 2019 weather vs 19.5%
   in-sample on 2020, but the pattern cut degrades (10% → 16%) — for
   any new period, recalibrate the cuts on that period's own weather;
   only detection transfers as-is. Across a full solar cycle that rule
   is forced, not optional: three of the 2020 trigger stations do not
   exist in 2008–2009, so the period got its own calibration
   (`data/rigidity_calibration_2008_2009_masked.yaml`, in-sample
   false-dismissal 18.5% on 321 weather events).
   For a valid passport the `--data-csv` must cover **all 18 template
   stations of the calibration** (OULU APTY FSMT INVK IRKT TERA PWNK
   MXCO LMKS TXBY YKTK JUNG KERG KIEL2 NEWK JUNG1 ROME ATHN); below 80%
   template coverage the passport honestly warns that the cut
   calibration has drifted. The canonical 12-station set is the
   DETECTION set — on it the passport prints that warning.
8. **`station_sanity`** — station-relative fault mask for "valid
   timestamps, garbage rates" stretches (partial detector outages,
   snow). Relative to the network median AND tolerant of network-wide
   activity (real events are not flat — the fingerprint spans
   ~0.33–1.25, so a purely relative mask would clip the extremes of
   exactly the strongest events; verified on GLE72). Two-pass baseline
   freeze covers long faults fully.
9. **`atmos_veto`** — atmospheric veto: scores each candidate against
   two measured geophysical predictions that survive NMDB's own
   pressure correction — the solar diurnal anisotropy (a real ~24h
   cosmic-ray wave riding local solar time; per-station amplitude and
   phase calibrated on 2019–2020) and residual barometric sensitivity
   (per-station %/hPa vs ERA5 surface pressure; several stations show
   2–5% correction errors, worth up to ~0.4% per synoptic swing). A
   suspect flag needs BOTH cross-station correlation AND the
   prediction covering ≥50% of the observed amplitude — correlation
   alone never flags (a strong event aligned with longitude correlates
   with the diurnal template, but a 0.15% wave cannot explain a
   multi-percent response). Verdicts are unknown, never clean, when
   pressure data or stations are missing. Validated: GLE72 15/15
   clean; Oct-2019 360-min background 0/14 flagged (atmosphere is a
   measured minority contribution there, ≤~40% of amplitude).
10. **`station_drift`** — long-horizon level check, complementary to
   `station_sanity`: window-median station levels with the network
   common mode removed, flagging steps and slow drifts that a trailing
   baseline absorbs by construction. A report, not a mask — drifting
   stations remain usable for detection, but not for level-sensitive
   work (fingerprints, regressions, cross-year comparisons).
11. **`intermagnet_scan`** — the hardened coincidence channel for the
   second network (INTERMAGNET magnetometers, horizontal intensity H):
   norm = H − β·SYM-H per observatory (β fitted out-of-sample on a
   preceding period, on Sq-cleaned band-passed series; no neighbor
   subtraction ever), thresholds z≥6 / ≥6 of 8 (the canonical NM
   thresholds see ~550 events per quiet month on magnetometers), a
   1 nT sigma floor (quiet-night sigma of fractions of a nT otherwise
   turns ±2 nT instrument noise into z 7–14), and two structural
   cuts from the residual-background attribution: sign structure (a
   global scalar cannot drive a station the opposite way at 5σ+) and
   raw support (the coincidence must exist in the raw data — an event
   born in the index subtraction is an artifact of the norm). A padded
   corroborated sign measurement (±2 bins, counted only for stations
   already opposite in-window ≥4σ) is REPORTED per event
   (`sign_structure_padded`) to name boundary-crossing current
   structures; making it a cut was measured and rejected — a raw pad
   eats 14/16 injections and even the corroborated one costs ~6 pp of
   joint cross-network efficiency (dead time on background
   structures).
   Full-chain background on Oct–Dec 2019: 0 candidates (4/4/2 per
   month without the sigma floor); flat coherent injections survive
   the cuts untouched (15/16 at 0.05% H, 16/16 from 0.1%). Scope,
   measured with index-consistent injections: a signal that projects
   onto the Dst construction like a global scalar is absorbed by the
   β·SYM-H term into a mixed-sign residual (max 5 of 8 stations one
   way) and is invisible to this channel at ANY amplitude (0/16 vs
   16/16 template-only control) — that class belongs to the
   cross-network layer, where neutron monitors are immune to the
   index subtraction; an out-of-network index proxy would not help
   (any magnetometer index absorbs it the same way).
12. **`tec_scan`** — the hardened coincidence channel for the third
   network (GNSS TEC virtual stations from `gnss_tec`): a 0.15 TECU
   sigma floor (the map's own box-median uncertainty scale — quiet
   nights below it turn map noise into fake z, the same mechanism as
   magnetometer nights) plus the sign-structure cut, transferred
   verbatim. No norm subtraction at all: the box median over ~9–12
   map cells is already a zeroth-order norm, and the working point
   (z≥6, ≥6 of 8) sees zero background events per quiet month out of
   the box. Fractional sigma of TEC is ~10–15% of the level, so the
   solo channel is deaf below ~4–5 TECU bumps; the soft coincidence
   side (z≥3, ≥4, for the triple channel where NM × MAG carries the
   rarity) detects from ~1.5–2.6 TECU (knee 30–50% of median TEC).
13. **`cross_network`** — the cross-network coincidence campaign
   (`cross_campaign` CLI): month-by-month NM × INTERMAGNET interval
   matching at the working point NM(z≥2.5, ≥4) × MAG(z≥6, ≥4 chain
   survivors), gap ≤ 30 min. Rarity multiplication lets both sides
   run softer-than-solo thresholds: measured joint efficiency ~60% at
   NM 1% amplitude (twice below the NM solo knee) + MAG 0.05% H, at a
   random-coincidence budget well under one pair per year. Background
   is budgeted analytically (n1·n2·2W/T) and with a circular
   time-shift null; every real coincidence is attributed inline
   (solar_veto verdict in the output; quiet-wind pairs whose MAG side
   carries the padded sign flag are auto-named `mag_sign_structure` —
   the boundary-crossing current-structure class; remaining unclosed
   pairs are flagged as the top-priority attribution queue —
   including the diagnostic soft-NM grid). Joint flat injections into
   both networks convert a null year into an upper limit.

## Validation status

| Check | Result |
|---|---|
| Synthetic quiet noise | 0 false events (z≥3.5, ≥4 stations) |
| Injected 5σ global bump | detected, correct onset time |
| Single-station glitch (50σ) | correctly ignored |
| GLE72 (2017-09-10, real event) | detected: onset 16:40 UT, 9/12 stations; 55-min main event + two 5-min tails in the current scan (the pre-review-fix scan merged them into one 65-min event) |
| Forbush decreases (2017-09-08) | detected (down direction) and solar-vetoed |
| Quiet month (2019-10) | 0 events at working thresholds |
| Background vs thresholds | 0 / 4 / 57 / 568 events as thresholds soften — consistent with noise statistics |

## Campaign result: two full years, 2019 and 2020

12 stations (OULU APTY FSMT INVK IRKT TERA PWNK MXCO LMKS TXBY YKTK JUNG),
1-minute data, deep solar minimum:

> **2019-01 … 2020-12: zero coincident transients (≥4 stations, ≥3σ, 5-min
> bins) in all 24 months. Detection efficiency for 2% / 30-min global
> transients: 100%, verified by injections in every month. Efficiency
> curve: 0.5% → 0%, 1.0% → ~29%, 1.5% → knee, ≥2% → 100%. By duration
> (October ladder): clean at 1–60 min scales with full-efficiency
> amplitudes 8/4/4/2% for 1/5/15/60-min transients.**

Canonical artifacts: `data/campaign/net_2019_12m_iqr_v2/` and
`net_2020_12m_iqr_v2/`. The result is invariant under the MAD→IQR
spread-estimator change (both computed).

The same pipeline over the **previous solar minimum** is also all-zero:
2008-01 … 2009-12 with the 2008 trigger twelve (nine canonical
survivors + KERG/NEWK/NAIN — IRKT/YKTK/TXBY have no NMDB data in
2008), zero coincident transients in all 24 months, 2%/30-min
efficiency 100% in every month, live fraction ≈ 0.998
(`data/campaign/net_2008-01_24m/`). Station count ramps 8 → 12 during
2008 as TERA/JUNG/MXCO come online; PWNK is absent from Feb-2009.

The **cross-network search** is also all-zero over two full years:
2019-01 … 2020-12, neutron monitors × 8 INTERMAGNET observatories at
the working point NM(z≥2.5, ≥4) × MAG(z≥6, ≥4 survivors), zero
coincidences in all 24 months with joint injection efficiency
84/146 ≈ 58% at NM 1% + MAG 0.05% H (60% in 2020, 55% in 2019;
`data/campaign/cross_2020-01_12m/` and `cross_2019-01_12m/`, the
2020 year reproduced with automatic pair attribution in
`cross_2020-01_12m_v2_padattr/`). In 2019 the NM side actually fires
(5 events at the working point vs none in 2020), so the coincidence
machinery is exercised for real, at a random budget of 0.15/year.
The diagnostic soft-NM grid saw 6 pairs in 2020 (analytic ~4.3) and
1 in 2019: 6 closed by the solar-wind veto, 1 a random pair of
marginal events with an ionospheric current structure — attributed
by hand and now named automatically by the padded sign flag
(`mag_sign_structure`).

The **triple-coincidence pilot** (NM × magnetometers × GNSS TEC,
Q4-2019) is clean: zero triple coincidences at a random budget of
~0.0008/quarter (~0.003/yr — two orders below the two-network budget),
triple injection efficiency 13/20 = 65% at NM 1% + MAG 0.05% H +
TEC 50% (~2.6 TECU), consistent with the product of the sides; the
TEC confirmation is free at ≥50% amplitude (20/20). Both soft
MAG × TEC diagnostic pairs are attributed (solar wind veto + the
padded sign-structure class). The value of the third discipline is
not background suppression (NM × MAG was already zero) — it is that
any future candidate must now show itself in three unrelated
physical quantities at once.

The ≥6-h channel is background-dominated by heliospheric modulation
(no per-station norm can fix that — measured), but got a calibrated
classification layer
instead: flat coherent signals are detected from ~0.5–0.75%; the
`rigidity_check` passport separates them from modulation weather with
a ~90% ceiling from 0.75–1% and operationally from ~2–3%.

## Systematics we hit (read before extending)

- **NEST silently coarsens resolution.** `draw_graph.php` caps responses at
  ~43,200 rows for single-station and ~2,000 rows for multi-station
  requests; longer spans are averaged without warning. A 31-day 1-min
  request returns 2-min data. First campaign version produced 46 spurious
  candidates purely from this (all in 31-day months; 30-day months clean).
  Fix: station-wise fetching in ≤28-day chunks (`fetch_nmdb_stationwise`)
  plus bin scaling by *actual* sample count in `coincidence_scan`.
- **Centered baselines swallow long events.** A ±1h centered rolling median
  absorbs any multi-hour excursion — GLE72 was completely invisible until
  the baseline became trailing (past-only) with a guard gap.
- **Raw count rates are globally correlated at all timescales** (solar
  modulation, heliospheric turbulence). Any mutual-information detector on
  raw series finds "shared signal" everywhere. This is why the legacy
  compression pipeline (below) merges everything into month-long
  mega-events: correct behavior, wrong instrument for transient search.

## Quickstart

```bash
pip install -r requirements.txt   # numpy, pandas, pyyaml; Python 3.10+

# Fetch a month of 1-min data for 12 stations (station-wise, chunked, cached)
python -m amsg nmdb_demo --start 2019-10-01 --days 30 --tresolution 1 \
    --stations OULU APTY FSMT INVK IRKT TERA PWNK MXCO LMKS TXBY YKTK JUNG

# Scan it for coincidences
python -m amsg coincidence_scan --csv data/derived/nmdb_<...>.csv

# Solar-wind veto for any candidates
python -m amsg solar_veto --events-file data/derived/nmdb_<...>__coincidences.csv

# Sensitivity curve on the same month
python -m amsg sensitivity --csv data/derived/nmdb_<...>.csv

# Or run the whole thing month-by-month
python -m amsg network_campaign --start 2019-07 --months 6 --check-amplitude 2.0
```

Reproduce the campaign table: the `network_campaign` command above, as-is.

## Legacy: compression-based cross-domain pipeline

The original AMSG core (normalized compression distance / "mutual
surprise" between tokenized series, null via time shifts, BH-FDR, holdout,
shift controls) plus connectors to SWPC, OMNI/HAPI, USGS hydrology/geomag/
seismic, Open-Meteo, Wikimedia pageviews. It remains available (`run`,
`omni_nmdb_demo`, `campaign_run`, controls) and is useful as a
hypothesis-generation tool, but it is **not** the transient detector: on
neutron monitor networks it correctly reports that everything correlates
with everything.

## Repository layout

```
amsg/
  coincidence_scan.py    Robust-z multi-station coincidence detector
  solar_veto.py          OMNI quiet-Sun veto
  sensitivity.py         Injection / recovery efficiency
  network_campaign.py    Month-by-month archive campaign
  network_coincidence.py Geographic event profiling
  scale_ladder.py        Multi-timescale scan (1/5/15/60/360-min bins)
  rigidity_check.py      Handwriting passport vs weather fingerprint
  atmos_veto.py          Atmospheric veto (diurnal wave + residual pressure)
  station_sanity.py      Station-relative fault mask (garbage-rate guard)
  station_drift.py       Long-horizon level check (steps, slow drifts)
  nmdb.py                NMDB NEST connector (station-wise, chunked, 1-min)
  nmdb_quality_scan.py   Station data-quality survey
  intermagnet.py         INTERMAGNET connector (BGS GIN, IAGA-2002, 1-min)
  intermagnet_scan.py    Hardened magnetometer channel (norm, floor, cuts)
  cross_network.py       Cross-network coincidence campaign (NM x MAG)
  gnss_tec.py            GNSS TEC connector (CEDAR Madrigal, 5-min boxes)
  tec_scan.py            Hardened TEC channel (sigma floor + sign cut)

  surprise.py            Legacy NMS / NCD math
  pipeline.py            Legacy windowing, candidates, events, FDR
  tokenize.py, config.py, io.py, hapi.py, omni.py, swpc.py, usgs.py,
  geomag.py, meteo.py, pageviews.py, seismic.py, ...

data/nmdb_stations.csv   Station metadata (coords, cutoff rigidity) — approximate
data/rigidity_calibration_2020_masked.yaml  Weather fingerprint + cuts (default)
data/rigidity_calibration_2020.yaml         Raw-pipeline fingerprint (evidence)
data/rigidity_calibration_2008_2009_masked.yaml  Same, for the 2008-2009 network/period
data/atmos_calibration_2019_2020.yaml  Diurnal wave + residual pressure coefficients

data/campaign/           Campaign outputs (summaries, candidates, vetoes)
configs/                 YAML configs (legacy pipeline)
tests/                   pytest suite (97 tests)
```

## Running tests

```bash
python -m pytest tests/ -q
```

## Connectors and their underlying APIs

| Module | API | Notes |
|---|---|---|
| `amsg/nmdb.py` | `nmdb.eu/nest/draw_graph.php` | Text scrape; see row-cap systematics above |
| `amsg/intermagnet.py` | BGS GIN (`imag-data.bgs.ac.uk`) | IAGA-2002, definitive 1-min, observatory-wise chunks |
| `amsg/gnss_tec.py` | CEDAR Madrigal (`cedar.openmadrigal.org`) | World 1°×1° 5-min TEC maps, server-side box extraction, day chunks |
| `amsg/hapi.py` | CDAWeb HAPI | Generic HAPI client, no extra deps |
| `amsg/swpc.py` | `services.swpc.noaa.gov` | JSON list-of-lists |
| `amsg/usgs.py` | USGS NWIS | Site + parameter codes |
| `amsg/geomag.py` | USGS geomag | H, Z components |
| `amsg/meteo.py` | Open-Meteo archive | No API key |
| `amsg/pageviews.py` | Wikimedia REST | Daily granularity |
| `amsg/seismic.py` | USGS earthquake API | Hourly counts |

Be polite to NMDB: fetches are cached under `data/cache/nmdb/`; do not
hammer the endpoint, and credit NMDB (nmdb.eu) whenever results built
on their data are shared. The same goes for INTERMAGNET
(`data/cache/intermagnet/`): their conditions of use require crediting
INTERMAGNET and the source institutes (www.intermagnet.org). GNSS TEC
data (`data/cache/gnss_tec/`) come from the CEDAR Madrigal database —
acknowledge Madrigal and the MIT Haystack GNSS TEC group (Rideout &
Coster 2006; Vierinen et al. 2016) when sharing results built on them.

## License

AMSG — Copyright (C) 2026 personalitytg

This program is free software: you can redistribute it and/or modify it
under the terms of the **GNU Affero General Public License v3.0** as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version. It is distributed WITHOUT
ANY WARRANTY. See [LICENSE](LICENSE) for the full text, or
<https://www.gnu.org/licenses/agpl-3.0.html>.
