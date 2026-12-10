# NYC congestion pricing and subway ridership

This project studies one outcome during the first year of Manhattan's Congestion Relief Zone toll: subway entries at station complexes inside the zone, compared with entries outside it. The toll began at midnight on January 5, 2025. The analysis window is January 5, 2025 through January 4, 2026.

The primary estimate is the **relative change in average station-complex/day entries inside versus outside the zone**. Descriptive tables also show zone-wide totals. The estimate is not a count of riders who switched from driving, a trip-destination measure, or a causal effect by itself. Stations outside the zone may also be affected by the toll, and a single citywide policy rollout does not provide a clean untreated population.

## Research design

Two workable designs were considered:

1. Compare systemwide daily ridership before and after the toll. This is simple, but it cannot separate the toll from citywide ridership recovery, seasonality, or other changes. It also says nothing about where ridership changed.
2. Compare daily entries at subway station complexes inside the official toll-zone geofence with complexes outside it, using station and date fixed effects, pre-period trend checks, and alternate control groups. This preserves the outcome's location and time detail and makes the comparison explicit. It is the design used here, with the estimate described as a relative change because outside stations may experience spillovers.

The primary difference-in-differences compares the 365 days before implementation (January 5, 2024–January 4, 2025, excluding February 29) with the first 365 days of tolling. A quarterly event study uses the preceding two years to show pre-period differences and post-period dynamics. Sensitivity estimates use three comparison groups: every station outside the zone, Manhattan stations outside the zone, and stations in the other boroughs. The model uses station-complex and date fixed effects, with uncertainty clustered by station and date. These intervals do not create multiple independent toll-zone rollouts; inference remains conditional on one treated zone.

The outcome is the MTA's estimated station-complex entries. The analysis sums fare categories and payment methods once; the `transfers` field is already included in `ridership` and must not be added again. The unit is an entry at a station complex, not a completed subway trip or a passenger's destination.

## Changes from the legacy notebook

The archived notebook compared networkwide subway/bus/rail totals with MTA bridge-and-tunnel crossings. Those crossings include facilities, directions, and trips that do not measure entries into the toll zone, so the two totals cannot establish a shift from driving to transit. Its regression also predicted a mode using a total that already included that mode, while the policy indicator was constant in the pre-policy training window. The new design uses one outcome with a geographic comparison and reports its limits.

## Source data

The analysis starts with the MTA's station-by-hour ridership records, before daily or citywide totals are constructed:

- [MTA Subway Hourly Ridership: 2020–2024](https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-2020-2024/wujg-7c2s)
- [MTA Subway Hourly Ridership: Beginning 2025](https://data.ny.gov/Transportation/MTA-Subway-Hourly-Ridership-Beginning-2025/5wq4-mkjj)
- [MTA Central Business District Geofence: Beginning June 2024](https://data.ny.gov/Transportation/MTA-Central-Business-District-Geofence-Beginning-J/srxy-5nxn)

`src/fetch_data.py` queries the source records through the Socrata API, sums fare categories to station-complex/day, and saves a dated, checksummed compressed snapshot with the official geofence. The saved station-day rows retain station IDs and coordinates for a later neighborhood phase. The hourly source records remain the provenance; this compact archive is sufficient for the current daily analysis and later spatial aggregation.

Supplementary safety, transit-service, travel-activity, weather, event, pedestrian-count, population, and spatial-reference snapshots are cataloged in [`data/README.md`](data/README.md). These are candidate diagnostics and future neighborhood inputs; they are not automatically added as controls.

## Run

From this directory, in an environment with network access:

```bash
python -m pip install -r requirements.txt
python src/fetch_data.py
python src/analyze.py
```

The download is limited to the historical ridership records from January 5, 2022 through December 31, 2024 and all available records from the 2025-onward dataset. It writes immutable, dated snapshots under `data/snapshots/`. The analysis writes descriptive tables, sensitivity estimates, a quarterly event-study table, a chart, and data-quality notes under `outputs/`.

The source datasets update over time. For a reproducible rerun, retain the generated files and manifest together; do not overwrite an earlier snapshot. The downloader creates a new dated filename on each run.

## What would support the result

Before interpreting the estimate, inspect the coverage and duplicate checks in `outputs/data_quality.json`, verify the zone assignment against the official geofence, and examine the pre-period event-study estimates. Reconcile the input-window totals with the MTA's published ridership figures and its [Congestion Relief Zone Tolling First Evaluation Report](https://www.mta.info/document/195631). A separate analyst should be able to reproduce the tables from the saved source snapshots and manifest. Disagreement with a published benchmark should be explained by matching the population, dates, fare categories, and definition of a station entry; it should not be resolved by tuning the model.

The main threats to interpretation are spillovers to stations outside the zone, station-specific service or closure changes, fare-evasion enforcement, the continuing OMNY transition, and the fact that fare-derived counts do not capture every rider. Date effects absorb shocks shared across the city, but they cannot remove station-specific changes. A station's location marks where an entry occurred, not the rider's destination. A flat pre-period event study is useful evidence for the comparison, not proof that the post-period estimate is causal.

Neighborhood outcome maps, bus ridership, vehicle-traffic outcomes, air quality, and revenue remain outside the current analysis. Some source snapshots and spatial references are archived for later work; see [the data archive](data/README.md).
