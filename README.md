# NYC congestion pricing and subway entries

This project asks how subway use changed at station complexes inside Manhattan's Congestion Relief Zone during
the first year of tolling, compared with complexes outside it. Tolling began on January 5, 2025. The outcome is
the MTA's estimate of entries at each station complex, from OMNY and MetroCard taps and swipes.

## Headline

In the first 365 days of tolling (January 5, 2025 to January 4, 2026), average daily entries at the 65 complexes
inside the zone rose 7.4% over the 365 days before, and entries at the 359 complexes outside it rose 9.4%. A
Poisson regression with station-complex and date fixed effects puts the relative change inside the zone at
**-1.0% (95% interval -2.6% to +0.6%)**.

This is a relative change, not the effect of the toll. Before the toll, inside complexes were already gaining on
outside ones: the same design on false toll dates gives +8.2% for 2023 and +4.3% for 2024. That catch-up had faded
to about zero by the last quarter before the toll. Against the same quarter a year earlier, the four toll-year
quarters range from -2.7% to +1.8%, and no interval excludes zero. The MTA's official station totals show the same
pattern.

![Quarterly event study: inside vs. outside complexes, and each quarter vs. the same quarter a year earlier](results/event_study.png)

The chart shows the inside-versus-outside difference by quarter, relative to October 2024 to January 2025 (blue),
and each quarter against the same quarter a year earlier (orange). Before the toll, the orange contrasts fall from
+8.7% to +0.6%. After it, they stay between -2.7% and +1.8%.

A secondary analysis of the second toll year so far (January 5 to December 2, 2026) finds inside complexes doing
3.0% better relative to outside ones (interval +1.4% to +4.5%) than on the same days of 2025. The first-year
estimate is the headline.

The MTA's widely cited "+9% subway trips into the zone" comes from origin-destination (OD) estimates, for January 5
to September 30, 2025. That's a different measure from entries at zone stations, so the OD extension compares trips
directly. From January 5 to December 31, 2025, subway trips from outside the zone to inside rose 7.3% over the same
days of 2024 (+8.3% for the MTA's January-to-September window), but trips that start and end outside the zone rose
8.9%. Relative to those, trips into the zone trailed by 1.4%. In the year before the toll, trips touching the zone
had outgrown them (trips within the zone by 8.5%), the same pre-toll catch-up as in entries. OD totals fall short
of station entries in five summer months of 2024 and 2025; scaling them to entries moves the main relative changes
by at most 0.25 points (see `results/od/`).

The MTA's 2026 OD table runs through October. From January 5 to October 31, 2026, trips from outside the zone to
inside rose 4.7% over the same days of 2025, and trips that start and end outside it rose 1.4%, so trips into the
zone did 3.3% better relative to them (trips within the zone, 4.9% better). Like the secondary analysis of entries,
this is a second look, not the headline.

![Average daily subway trips by where they start and end, by month, 2023 to October 2026](results/od/od_monthly_flows.png)

Bus results come with a caveat first. Bus boardings are estimates from automatic passenger counters (APCs), and
their trend disagrees with the MTA's fare-based Daily Ridership: per day, APC boardings fell 1.1% from 2024 to 2025,
while Daily Ridership `Bus` rose 7.6%, and in some months every area jumps together. The bus data also start in
January 2024, so there's no pre-toll year to check trends against. The bus extension therefore compares areas with
each other, not levels over time, and its evidence is weak and descriptive. In calendar 2025, boardings per day at
stops inside the zone rose 1.9% over 2024, and boardings at stops outside it fell 1.3%, so inside stops did 3.3%
better (4.6% better than Manhattan outside the zone, and 4.7% better on weekday mornings). Queens, whose bus network
was redesigned in mid-2025, rose 7.6%, so the comparison with the other boroughs ranges from +3.1% with Queens to
+8.1% without it. From January to October 2026, inside stops did 3.1% worse relative to outside stops than in the
same months of 2025, so the first-year gain didn't persist (see `results/bus/`).

## What the estimate means

- The estimate compares average station-day entries inside the official zone geofence with entries outside it.
  Busy complexes count more than quiet ones.
- Intervals are clustered by station complex and by date. There is one treated zone, so they're conditional on
  that zone.
- An entry marks where a trip started, not where it went. Stations outside the zone can also be affected by the
  toll. Fare-based counts miss riders who don't pay.

## Results

The curated results are in [`results/`](results/): tables as CSV, charts as PNG, and `results.json`. The notebook
[`notebooks/results.ipynb`](notebooks/results.ipynb) reads only that folder and shows the main tables and every
chart, for phase 1 and for the OD, bus, and forecast extensions, with short explanations. `results/CHECKSUMS.sha256`
and `results/SOURCES.json` tie each file to the run that produced it.

| File | Contents |
| --- | --- |
| `estimates.csv` | Primary estimate, cross-checks, comparison groups, balanced panel, boundary check, and placebo dates. |
| `event_study.csv`, `event_study_year_over_year.csv` | Quarterly estimates and same-quarter-a-year-earlier contrasts. |
| `secondary_estimates.csv`, `event_study_extended*.csv` | The labeled secondary analysis of the second toll year. |
| `coverage_by_period.csv`, `build_report.json` | Coverage, missing station-days, duplicate-key and null checks. |
| `station_assignments.csv` | Zone, comparison group, distance to the boundary, and review flags for every complex. |
| `monthly_by_zone.csv` | Monthly entries, station-days, and OMNY share by zone. |
| `annual_comparison.csv`, `zone_annual_comparison.csv`, `zone_relative_change_by_year.csv` | Benchmarks against MTA Daily Ridership and the official annual station totals. |
| `published_zone_figures.csv` | Published zone figures with what each measures and whether it's comparable. |
| `od/od_changes.csv`, `od/od_changes_scaled_to_entries.csv` | OD extension: changes by flow class, window, and time of day, as published and scaled to station entries. |
| `od/od_benchmarks.csv` | OD changes beside the MTA's and PCAC's published zone figures. |
| `od/od_monthly.csv`, `od/od_window_averages.csv`, `od/od_hourly_profile.csv` | Trips per day by flow class, by month, window, and hour. |
| `od/od_origin_change.csv`, `od/od_destination_change.csv` | Changes by origin and destination complex (for the maps). |
| `od/od_entries_reconciliation_monthly.csv`, `od/od_entries_scale.csv` | OD origin totals vs. phase 1 entries, and the sensitivity's scale factors. |
| `bus/bus_changes.csv`, `bus/bus_relative_changes.csv` | Bus extension: boardings per day by area, window, and time of day, and the inside change relative to each comparison group. |
| `bus/bus_daily_ridership_reconciliation.csv`, `bus/bus_coverage.csv` | APC boardings vs. MTA Daily Ridership `Bus` by month, and the share of rows with counter data. |
| `bus/bus_monthly.csv`, `bus/bus_hourly_profile.csv`, `bus/bus_hourly_change.csv` | Boardings per day by area and month, and by hour. |
| `bus/bus_route_change.csv`, `bus/bus_trip_type_change.csv`, `bus/bus_nta_change.csv` | 2025 vs. 2024 changes by route, service type, and neighborhood tabulation area (NTA). |
| `forecast/forecast_gaps.csv`, `forecast/forecast_balanced_totals.csv` | Forecast extension: observed vs. forecast entries by zone for the 2024 backtest and the first toll year, for each station-level model and for SARIMA on zone totals. |
| `forecast/forecast_backtest_metrics.csv`, `forecast/forecast_gap_by_group.csv`, `forecast/forecast_monthly_gap.csv`, `forecast/forecast_station_gap.csv` | Forecast errors by model and group, and gaps by month and by complex. |
| `forecast/forecast_tuning*.csv`, `forecast/forecast_learning_curve.csv`, `forecast/forecast_residual_acf.csv`, and the other `forecast/` tables | Tuning, diagnostics, and data checks; `forecast/results.json` holds the chosen settings and the reading rule. |
| `profiles/profile_cluster_summary.csv`, `profiles/profile_cluster_change.csv`, `profiles/profile_clusters.csv` | Station profiles: groups of complexes by weekly timing, and each group's inside vs. outside change. |

## Method in brief

- **Data:** MTA Subway Hourly Ridership (`wujg-7c2s` through 2024, `5wq4-mkjj` from 2025), summed on the server to
  station complex x day x payment method x fare class, one month per query, each month checked against an
  independent control total. Entries sum `ridership` once; `transfers` are already included and are never added.
- **Zone:** the union of the official geofence (`srxy-5nxn`) features. Each complex is placed by the coordinate
  set that covers most of its hourly records. Every assignment agrees with the MTA's own `cbd` station flag.
  Complexes near the boundary or with entrances on both sides are flagged, and a sensitivity check drops them.
- **Periods:** January 5, 2024 to January 4, 2025 (without February 29) against January 5, 2025 to January 4, 2026,
  365 days each.
- **Model:** Poisson pseudo-maximum likelihood with station-complex and date fixed effects, two-way clustered
  (Cameron, Gelbach, and Miller), in pyfixest. Cross-checks: OLS on log entries and the raw ratio of means.
- **Checks:** a quarterly event study from 2023, same-quarter contrasts, a joint pretrend test, alternative
  comparison groups, a balanced panel, a boundary check, and two placebo toll dates.
- **Reproduction:** a separate analyst, given only a written specification and the frozen data, rebuilt the
  tables with independent code. All 77 compared quantities matched within tolerance.

## Run it

The pipeline is a set of Python 3.12 scripts in `src/`. Data and intermediate outputs live outside the repository,
in a workspace folder two levels above it. The scripts expect this layout:

```text
workspace/
├── data/
├── outputs/
└── mtaproj/
    └── congestion_pricing_nyc/   (this repository)
```

To use another layout, set `CPN_WORKSPACE` to the folder that holds `data/` and `outputs/`. Paths that start with
`data/` or `outputs/` in this section are in the workspace.

To set up the environment, install the pinned dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

To freeze new copies of the source data, run the two pull scripts. They need the network, and the subway pull took
about 2 hours in December 2026. Each writes a new dated folder and never changes an earlier one:

```bash
.venv/bin/python src/fetch_data.py
.venv/bin/python src/fetch_reference.py
```

The MTA's official ridership workbook and evaluation report can't be downloaded by script. Download them in a
browser and archive them with `src/archive_benchmark.py`.

To rebuild every result from the newest frozen data and execute the notebook, run the pipeline:

```bash
.venv/bin/python src/run_pipeline.py
```

The OD extension has its own pull and analysis. The pull asks the server for grouped tables one month and day of
week at a time, checks each against the server's totals, and took about 4 hours for 2023 to 2025 in December 2026.
The 2026 table, published so far for January to October, is a second pull. The analysis takes each year from the
newest finished pull that holds it, and needs the phase 1 build in `outputs/build/`:

```bash
.venv/bin/python src/fetch_od.py
.venv/bin/python src/fetch_od.py --years 2026 --months 1 2 3 4 5 6 7 8 9 10
.venv/bin/python src/analyze_od.py
.venv/bin/python src/publish_results.py
```

The bus extension first places each bus stop inside or outside the zone with the phase 1 geofence. That step reads
snapshots of the MTA Bus Stops table and the 2020 NTA boundaries from `data/covariates/snapshots/` and checks
them against their manifest. The bus pull works like the OD pull and took about 40 minutes in December 2026:

```bash
.venv/bin/python src/assign_bus_stops.py
.venv/bin/python src/fetch_bus.py
.venv/bin/python src/analyze_bus.py
.venv/bin/python src/publish_results.py
```

The no-toll forecast trains Ridge and random forest models on pre-toll station-days only, backtests them on the
last pre-toll year, and then forecasts the first toll year. It needs the phase 1 build in `outputs/build/`, took
about 9 minutes on a laptop in December 2026, and writes `outputs/forecast/`. The station profiles cluster
complexes by their 2024 hour-of-week departures and need the OD outputs. The publish step copies both into
`results/`:

```bash
.venv/bin/python src/forecast_entries.py
.venv/bin/python src/station_profiles.py
.venv/bin/python src/publish_results.py
```

To run the tests, which include a check of the two-way clustered variance against a hand-coded estimator and a
synthetic panel with a known effect, run pytest:

```bash
.venv/bin/python -m pytest -q tests
```

## Data archive

The frozen inputs used for these results are packaged as a versioned archive by `src/package_archive.py`. Its
checksums are in [`data_archive/`](data_archive/). The current version, v1.1.0, holds the subway pull
(`data/frozen/20261210T155551Z`, January 1, 2022 to December 2, 2026), the station reference tables, the two OD
pulls (2023 to 2025, and January to October 2026), the bus pull (January 2024 to October 2026), the bus stop and
NTA snapshots that the bus and map scripts check, and five MTA documents used as benchmarks.

The deposit, the part meant for sharing, holds only the open data: everything except the MTA documents. It's
attached to this repository's [v1.1.0 release](https://github.com/m-ades/congestion-pricing-nyc/releases/tag/v1.1.0).
To check a download, run `sha256sum -c SHA256SUMS` in the download folder. The MTA documents (the station
ridership workbook, the first evaluation report, the OD overview, and the bus overview and data dictionary) are MTA
publications, so the deposit lists their links and SHA-256 checksums instead of copies. `data_archive/v1.1.0.json`
records which files are in the deposit, where they were uploaded, and the commit each pull ran from. The
[v1.0.0 release](https://github.com/m-ades/congestion-pricing-nyc/releases/tag/v1.0.0) holds the phase 1 inputs
only; its two archives are byte-identical to the ones in v1.1.0.

## Scope and next steps

Phase 1, described here, is frozen. Extensions, each reported separately:

- Subway origin-destination flows into, out of, and around the zone, for 2023 to October 2026 (done: `src/fetch_od.py`,
  `src/analyze_od.py`, results in `results/od/`).
- Bus ridership by stop, inside and outside the zone, for January 2024 to October 2026 (done:
  `src/assign_bus_stops.py`, `src/fetch_bus.py`, `src/analyze_bus.py`, results in `results/bus/`).
- Maps by NTA (activity at facilities, not where residents live; done: `src/maps_nta.py`, maps in the
  workspace's `outputs/maps/`).
- A descriptive forecast of no-toll entries, trained on pre-toll data only (done: `src/forecast_entries.py` and
  `src/charts_forecast.py`, results in `results/forecast/`). In the 2024 backtest, with no toll, observed entries at
  inside complexes already ran 4.3% to 7.6% above each station-level model's forecast, relative to outside ones, so
  the forecast's toll-year gaps aren't interpreted. The fixed-effects estimate stays the headline.
- Station profiles (done: `src/station_profiles.py`, results in `results/profiles/`): k-means on each complex's
  2024 hour-of-week departures finds a morning-departure group and an evening-departure group, which holds 64 of
  the 65 inside complexes.

Traffic, emissions, and toll revenue are out of scope.
