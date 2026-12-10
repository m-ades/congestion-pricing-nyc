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

The MTA's widely cited "+9% subway trips into the zone" counts trips ending in the zone, from origin-destination
estimates, for January 5 to September 30, 2025. That's a different measure from entries at zone stations.

## What the estimate means

- The estimate compares average station-day entries inside the official zone geofence with entries outside it.
  Busy complexes count more than quiet ones.
- Intervals are clustered by station complex and by date. There is one treated zone, so they're conditional on
  that zone.
- An entry marks where a trip started, not where it went. Stations outside the zone can also be affected by the
  toll. Fare-based counts miss riders who don't pay.

## Results

The curated results are in [`results/`](results/): tables as CSV, charts as PNG, and `results.json`. The notebook
[`notebooks/results.ipynb`](notebooks/results.ipynb) reads only that folder and shows every table and chart with
short explanations. `results/CHECKSUMS.sha256` and `results/SOURCES.json` tie each file to the run that produced
it.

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
in the workspace folder that contains it (`../data` and `../outputs` from the repository root). Set
`CPN_WORKSPACE` to use another workspace.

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

To run the tests, which include a check of the two-way clustered variance against a hand-coded estimator and a
synthetic panel with a known effect, run pytest:

```bash
.venv/bin/python -m pytest -q tests
```

## Data archive

The frozen inputs used for these results are packaged as a versioned archive by `src/package_archive.py`. Its
checksums are in [`data_archive/`](data_archive/). The archive holds the subway pull
(`data/frozen/20261210T155551Z`, January 1, 2022 to December 2, 2026), the station reference tables, and the two
MTA benchmark documents.

The public deposit holds only the open data from data.ny.gov: the subway pull and the reference tables. It's
attached to this repository's [v1.0.0 release](https://github.com/m-ades/congestion-pricing-nyc/releases/tag/v1.0.0).
To check a download, run `sha256sum -c SHA256SUMS` in the download folder. The two MTA documents (the station
ridership workbook and the first evaluation report) are MTA publications, so the deposit lists their mta.info links
and SHA-256 checksums instead of copies. `data_archive/v1.0.0.json` records which files are in the deposit and
where they were uploaded.

## Scope and next steps

Phase 1, described here, is frozen. Planned extensions, each reported separately:

- Subway origin-destination flows into, out of, and around the zone, for 2023 to 2025.
- Bus ridership by stop, inside and outside the zone.
- Maps by neighborhood tabulation area (activity at facilities, not where residents live).
- A descriptive forecast of no-toll ridership, trained on pre-toll data only.

Traffic, emissions, and toll revenue are out of scope.
