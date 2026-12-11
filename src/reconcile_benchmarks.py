"""Reconcile the station-day entries with published MTA benchmarks.

Benchmarks:
1. MTA Daily Ridership and Traffic (`sayj-mze2`), mode "Subway": a next-day systemwide estimate. Saved by the
   subway pull.
2. The MTA's official annual subway ridership, by station complex and system total, 2019 to 2025 (the workbook
   linked from mta.info as "Download our subways ridership data", archived in data/benchmarks/).
3. Published figures on subway trips in or into the Congestion Relief Zone, listed with their definitions so
   they can be set beside this project's measure. They are not used to tune anything.

The goal is to explain gaps by definitions (what is counted, which days, which stations), not to adjust the data.
Outputs go to outputs/benchmarks/ (or --out).
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import FROZEN_DIR, OUTPUT_DIR, WORKSPACE, sha256, write_json

BENCHMARK_DIR = WORKSPACE / "data" / "benchmarks"
TOLL_START = date(2025, 1, 5)
BOROUGHS = {"Bx": "Bronx", "B": "Brooklyn", "M": "Manhattan", "Q": "Queens"}
FUZZY_CUTOFF = 0.6

# Published figures about subway ridership and the zone, with what each one measures. Sources were read on
# 2026-12-10. "comparable" says whether this project's station-entry measure can be set
# beside the figure directly.
REPORT = ("MTA Bridges and Tunnels, Congestion Relief Zone Tolling First Evaluation Report (January 2026; "
          "mta.info/document/195631; archived in data/benchmarks/)")
PUBLISHED = [
    {"source": REPORT + ", p. 41 and Table 4-3", "figure": "+9%",
     "measure": "average daily subway trips into the CRZ, from origin-destination estimates (trips ending in the zone)",
     "period": "January 5 to September 30, 2025 vs. the same period of 2024 (January 1 to 4 excluded in all years)",
     "comparable": "no",
     "note": "Destination-based, not entries at zone stations. Table 4-3 gives the same measure for earlier years: "
             "+17% (2022 to 2023) and +2% (2023 to 2024); the report says 2025 continues the pre-toll trend. "
             "Compare in the OD extension. The governor's January 5, 2026 release repeats the +9% without a period."},
    {"source": REPORT + ", Table 4-4", "figure": "2,692,621; 3,120,286; 3,192,829; 3,477,379 (+8.9% in 2025)",
     "measure": "systemwide average daily subway ridership, from MTA Daily Ridership and Traffic",
     "period": "January to September of 2022, 2023, 2024, and 2025", "comparable": "yes",
     "note": "Recomputed from the frozen daily ridership file; see report_table_4_4_check in benchmark_report.json."},
    {"source": "PCAC, 'Ridership Returns: Mapping Post-Congestion Pricing Ridership Trends' (pcac.org)",
     "figure": "+7.1% (20,182,143 more rides)", "measure": "total rides to the CRZ, from origin-destination estimates",
     "period": "2025 vs. 2024", "comparable": "no",
     "note": "Destination-based (trips ending in the zone), not entries at zone stations. Compare in the OD "
             "extension."},
    {"source": "PCAC, same report", "figure": "+7% (40,589 more per day)",
     "measure": "AM peak (5:00 to 9:30 AM, Monday to Friday) subway trips to the CRZ, OD estimates",
     "period": "2025 vs. 2024", "comparable": "no", "note": "Destination-based; morning peak only."},
    {"source": "PCAC, same report", "figure": "+7.5% (60,035 more per weekend day)",
     "measure": "weekend (9 AM to 9 PM) subway trips to the CRZ, OD estimates",
     "period": "2025 vs. 2024", "comparable": "no", "note": "Destination-based; weekends only."},
    {"source": "PCAC, same report", "figure": "1.21 billion to nearly 1.3 billion (+7.7%)",
     "measure": "systemwide subway ridership from the hourly open data", "period": "2024 vs. 2025",
     "comparable": "yes", "note": "Same source table as this project; set beside the calendar-year totals."},
    {"source": "MTA, 'Subway and bus ridership for 2025' (mta.info/agency/new-york-city-transit/ridership/2025)",
     "figure": "1,194,866,357 (2024); 1,281,883,362 (2025); +7.3%",
     "measure": "official annual subway ridership: all passengers entering, including bus transfers; excludes "
                "employees; includes a systemwide adjustment not allocated to stations",
     "period": "calendar years", "comparable": "yes",
     "note": "See the annual and station-level comparison. In the archived workbook, the Systemwide Adjustment row is "
             "blank for 2019 to 2025, and the borough rows sum to the System Total."},
]
# Table 4-4 of the first evaluation report: average daily subway ridership, January to September.
REPORT_TABLE_4_4 = {2022: 2_692_621, 2023: 3_120_286, 2024: 3_192_829, 2025: 3_477_379}

ABBREVIATIONS = [
    (r"\bavenues?\b", "av"), (r"\baves?\b", "av"), (r"\bavs\b", "avs"), (r"\bstreets?\b", "st"),
    (r"\bparkway\b", "pkwy"), (r"\bplace\b", "pl"), (r"\bturnpike\b", "tpke"), (r"\bcenter\b", "ctr"),
    (r"\beast\b", "e"), (r"\bwest\b", "w"), (r"\bnorth\b", "n"), (r"\bsouth\b", "s"), (r"\bsquare\b", "sq"),
    (r"\bnew york university\b", "nyu"), (r"\bwashington\b", "wash"), (r"\bheights\b", "hts"),
    (r"\bboulevard\b", "blvd"), (r"\bjunction\b", "jct"), (r"\bplaza\b", "plaza"),
]


def normalize_name(name: str) -> str:
    """A matching key: lower case, common abbreviations, routes sorted inside each parenthesis."""
    text = name.lower().replace(".", "").replace("’", "'")
    for pattern, replacement in ABBREVIATIONS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"\(([^)]*)\)", lambda m: "(" + ",".join(sorted(p.strip() for p in m.group(1).split(","))) + ")",
                  text)
    text = re.sub(r"\s*([-/])\s*", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def read_official(workbook: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Station rows, system totals, and closures from the MTA workbook (sheet 'Annual Total')."""
    import openpyxl

    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    rows = list(book["Annual Total"].iter_rows(values_only=True))
    header = rows[1]
    years = [h for h in header if isinstance(h, int)]
    year_col = {y: header.index(y) for y in years}
    stations, totals = [], {}
    for row in rows[2:]:
        label = (row[0] or "").strip() if isinstance(row[0], str) else row[0]
        if row[2] in BOROUGHS and label:
            stations.append({"official_name": label, "borough": BOROUGHS[row[2]],
                             "closure_note": row[1] not in (None, ""),
                             **{f"official_{y}": row[year_col[y]] for y in years}})
        elif label in ("Systemwide Adjustment", "System Total", "Total"):
            totals[label] = {y: row[year_col[y]] for y in years}
    closures = pd.DataFrame(list(book["Closures"].iter_rows(values_only=True))[2:],
                            columns=["number", "boro", "segment", "station", "direction", "closed", "opened",
                                     *[f"x{i}" for i in range(6)]]).dropna(subset=["station"])
    return pd.DataFrame(stations), totals, closures[["boro", "station", "direction", "closed", "opened"]]


# Official rows that cover more than one complex in the hourly data. Checked by hand on 2026-12-10.
MANUAL = {
    "Times Sq-42 St (N,Q,R,S,W,1,2,3,7)/42 St (A,C,E)/Bryant Pk (B,D,F,M)/5 Av (7)": ["611", "609"],
}


def crosswalk(official: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Match official station names to complex IDs (one row per pair).

    Order: the manual list; an exact normalized name within the borough; an exact name in any borough (the two
    sources disagree on a few boroughs); then the closest name within the borough (difflib, ratio >= 0.6).
    """
    ours = stations[["station_complex_id", "station_complex", "borough"]].copy()
    ours["key"] = ours.station_complex.map(normalize_name)
    official = official.assign(key=official.official_name.map(normalize_name))
    pairs: list[dict] = []
    taken: set[str] = set()
    done: set[str] = set()

    def take(name: str, ids: list[str], method: str, score: float) -> None:
        for sid in ids:
            pairs.append({"official_name": name, "station_complex_id": sid, "method": method, "score": score})
            taken.add(sid)
        done.add(name)

    for name, ids in MANUAL.items():
        if name in set(official.official_name):
            take(name, ids, "manual", 1.0)
    for same_borough in (True, False):
        for row in official[~official.official_name.isin(done)].itertuples():
            pool = ours[~ours.station_complex_id.isin(taken)]
            if same_borough:
                pool = pool[pool.borough == row.borough]
            hit = pool[pool.key == row.key]
            if len(hit) == 1:
                take(row.official_name, [hit.station_complex_id.iloc[0]],
                     "exact" if same_borough else "exact, other borough", 1.0)
    for row in official[~official.official_name.isin(done)].itertuples():
        pool = ours[(ours.borough == row.borough) & ~ours.station_complex_id.isin(taken)]
        best = difflib.get_close_matches(row.key, pool.key.tolist(), n=1, cutoff=FUZZY_CUTOFF)
        if best:
            take(row.official_name, [pool.loc[pool.key == best[0], "station_complex_id"].iloc[0]], "fuzzy",
                 difflib.SequenceMatcher(None, row.key, best[0]).ratio())
        else:
            pairs.append({"official_name": row.official_name, "station_complex_id": None, "method": "unmatched",
                          "score": np.nan})
    return pd.DataFrame(pairs).merge(ours.drop(columns="key"), on="station_complex_id", how="left")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", type=Path, default=OUTPUT_DIR / "build")
    parser.add_argument("--run", type=Path, help="Subway run folder with the daily ridership file. Default: the "
                                                 "run named in the build report.")
    parser.add_argument("--workbook", type=Path, help="Archived MTA workbook. Default: newest in data/benchmarks.")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "benchmarks")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = {}

    build_manifest = json.loads((args.build / "build_manifest.json").read_text())
    for name in ("station_day.csv.gz", "station_assignments.csv"):
        if sha256(args.build / name) != build_manifest["outputs_sha256"][name]:
            raise ValueError(f"{name} does not match build_manifest.json")
        inputs[f"build/{name}"] = build_manifest["outputs_sha256"][name]
    day = pd.read_csv(args.build / "station_day.csv.gz", dtype={"station_complex_id": str}, parse_dates=["date"])
    stations = pd.read_csv(args.build / "station_assignments.csv", dtype={"station_complex_id": str})
    day = day.merge(stations[["station_complex_id", "zone"]], on="station_complex_id")

    # The build report names the run relative to the workspace (older reports used an absolute path).
    run_dir = args.run or WORKSPACE / json.loads((args.build / "build_report.json").read_text())["subway_run"]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    daily_path = run_dir / manifest["daily_ridership"]["path"]
    if sha256(daily_path) != manifest["daily_ridership"]["sha256"]:
        raise ValueError(f"{daily_path} does not match the run manifest")
    inputs[str(daily_path.relative_to(WORKSPACE))] = manifest["daily_ridership"]["sha256"]

    # 1. Daily: hourly-data entries vs. MTA Daily Ridership "Subway".
    daily = pd.read_csv(daily_path, parse_dates=["date"])
    daily = daily[daily["mode"] == "Subway"].rename(columns={"count": "mta_daily_subway"})[["date", "mta_daily_subway"]]
    ours = day.groupby("date", as_index=False).agg(entries=("entries", "sum"), complexes=("entries", "size"))
    comparison = ours.merge(daily, on="date", how="outer", indicator=True)
    comparison["ratio"] = comparison.entries / comparison.mta_daily_subway
    comparison["weekday"] = comparison.date.dt.day_name()
    both = comparison[comparison._merge == "both"].copy()
    by_year = both.groupby(both.date.dt.year).agg(entries=("entries", "sum"), mta=("mta_daily_subway", "sum"),
                                                  days=("date", "size"))
    by_year["ratio"] = by_year.entries / by_year.mta
    by_weekday = both.groupby("weekday").ratio.median()
    by_month = both.groupby(both.date.dt.to_period("M").astype(str)).agg(
        entries=("entries", "sum"), mta=("mta_daily_subway", "sum")).assign(ratio=lambda d: d.entries / d.mta)

    # 2. Official annual totals and station-level comparison.
    workbook = args.workbook or sorted(BENCHMARK_DIR.glob("*/mta_subway_ridership_*.xlsx"))[-1]
    workbook_manifest = json.loads((workbook.parent / "manifest.json").read_text())
    if sha256(workbook) != workbook_manifest["sha256"]:
        raise ValueError(f"{workbook} does not match its manifest")
    inputs[str(workbook.relative_to(WORKSPACE))] = workbook_manifest["sha256"]
    official, totals, closures = read_official(workbook)
    calendar = day.assign(year=day.date.dt.year)
    full_years = [y for y in sorted(calendar.year.unique())
                  if calendar[calendar.year == y].date.nunique() == (366 if y % 4 == 0 else 365)]
    annual = []
    for year in full_years:
        mine = float(calendar.loc[calendar.year == year, "entries"].sum())
        official_total = totals.get("System Total", totals.get("Total", {})).get(year)
        daily_total = float(daily.loc[daily.date.dt.year == year, "mta_daily_subway"].sum())
        annual.append({"year": year, "hourly_open_data_entries": mine, "mta_official_annual": official_total,
                       "ratio_to_official": mine / official_total if official_total else np.nan,
                       "mta_daily_ridership_sum": daily_total, "ratio_to_daily": mine / daily_total,
                       "official_systemwide_adjustment": totals.get("Systemwide Adjustment", {}).get(year)})
    annual = pd.DataFrame(annual)

    xwalk = crosswalk(official, stations).merge(stations[["station_complex_id", "zone"]], on="station_complex_id",
                                                how="left")
    station_years = [y for y in full_years if f"official_{y}" in official.columns]
    per_station = calendar[calendar.year.isin(station_years)].pivot_table(
        index="station_complex_id", columns="year", values="entries", aggfunc="sum")
    per_station.columns = [f"ours_{y}" for y in per_station.columns]
    linked = xwalk.dropna(subset=["station_complex_id"]).merge(per_station, left_on="station_complex_id",
                                                               right_index=True, how="left")
    zones_per_row = linked.groupby("official_name").zone.nunique()
    if (zones_per_row > 1).any():
        raise ValueError(f"Official rows spanning both zones: {zones_per_row[zones_per_row > 1].index.tolist()}")
    grouped = linked.groupby("official_name").agg(
        station_complex_ids=("station_complex_id", lambda s: ";".join(s)), zone=("zone", "first"),
        method=("method", "first"), **{c: (c, "sum") for c in per_station.columns})
    station_table = official.merge(grouped, left_on="official_name", right_index=True, how="left")
    zone_summary = []
    for year in station_years:
        station_table[f"ratio_{year}"] = station_table[f"ours_{year}"] / station_table[f"official_{year}"]
        matched = station_table.dropna(subset=["zone", f"official_{year}"])
        matched = matched[matched[f"official_{year}"] > 0]
        for zone, group in matched.groupby("zone"):
            zone_summary.append({
                "year": year, "zone": zone, "stations": len(group),
                "ours": float(group[f"ours_{year}"].sum()), "official": float(group[f"official_{year}"].sum()),
                "ratio": float(group[f"ours_{year}"].sum() / group[f"official_{year}"].sum()),
                "median_station_ratio": float((group[f"ours_{year}"] / group[f"official_{year}"]).median())})
    zone_summary = pd.DataFrame(zone_summary)

    # The same inside-vs-outside comparison on both sources: for each pair of consecutive calendar years,
    # (inside total growth) / (outside total growth) - 1. Totals over matched stations, not per station-day means,
    # so this is a check on the data, not a re-estimate of the model.
    wide = zone_summary.pivot(index="year", columns="zone", values=["ours", "official"])
    zone_change = []
    for before, after in zip(station_years, station_years[1:]):
        row = {"year": after, "compared_with": before}
        for source in ("ours", "official"):
            growth = {z: wide.loc[after, (source, z)] / wide.loc[before, (source, z)] for z in ("inside", "outside")}
            row[f"{source}_inside_growth"] = growth["inside"] - 1
            row[f"{source}_outside_growth"] = growth["outside"] - 1
            row[f"{source}_relative_change"] = growth["inside"] / growth["outside"] - 1
        row["difference"] = row["ours_relative_change"] - row["official_relative_change"]
        zone_change.append(row)
    zone_change = pd.DataFrame(zone_change)

    # Recompute the report's Table 4-4 subway row from the frozen daily file (two candidate start days).
    table_4_4 = []
    for year, published in REPORT_TABLE_4_4.items():
        for start_day in (1, 5):
            window = (daily.date >= f"{year}-01-{start_day:02d}") & (daily.date <= f"{year}-09-30")
            mine = (day.date >= f"{year}-01-{start_day:02d}") & (day.date <= f"{year}-09-30")
            recomputed = float(daily.loc[window, "mta_daily_subway"].mean())
            table_4_4.append({"year": year, "window_start": f"{year}-01-{start_day:02d}", "published": published,
                              "daily_ridership_recomputed": recomputed, "gap": recomputed - published,
                              "hourly_entries_average": float(day.loc[mine].groupby("date").entries.sum().mean())})

    # 3. Published zone figures, with this project's nearest descriptive analogs.
    inside = day[day.zone == "inside"]
    pre = inside[(inside.date >= "2024-01-05") & (inside.date < "2025-01-05") & ~((inside.date.dt.month == 2) &
                                                                                   (inside.date.dt.day == 29))]
    post = inside[(inside.date >= "2025-01-05") & (inside.date < "2026-01-05")]
    analogs = {
        "inside_zone_entries_change_first_toll_year_vs_prior_365_days": float(post.entries.sum() / pre.entries.sum() - 1),
        "inside_zone_entries_change_2025_vs_2024_calendar": float(
            inside[inside.date.dt.year == 2025].entries.sum() / inside[inside.date.dt.year == 2024].entries.sum() - 1),
        "systemwide_entries_change_2025_vs_2024_calendar": float(
            day[day.date.dt.year == 2025].entries.sum() / day[day.date.dt.year == 2024].entries.sum() - 1),
    }

    outputs = {
        "daily_comparison.csv": comparison.drop(columns="_merge").assign(
            in_both=comparison._merge == "both"),
        "monthly_ratio_to_daily_ridership.csv": by_month.reset_index(names="month"),
        "annual_comparison.csv": annual,
        "station_annual_comparison.csv": station_table,
        "station_name_crosswalk.csv": xwalk,
        "zone_annual_comparison.csv": zone_summary,
        "zone_relative_change_by_year.csv": zone_change,
        "official_closures.csv": closures,
        "published_zone_figures.csv": pd.DataFrame(PUBLISHED),
    }
    for name, frame in outputs.items():
        frame.to_csv(args.out / name, index=False, lineterminator="\n")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "inputs_sha256": inputs,
        "daily": {"days_compared": len(both), "days_only_in_hourly": int((comparison._merge == "left_only").sum()),
                  "days_only_in_daily": int((comparison._merge == "right_only").sum()),
                  "total_ratio": float(both.entries.sum() / both.mta_daily_subway.sum()),
                  "daily_ratio_percentiles": {str(q): float(both.ratio.quantile(q)) for q in
                                              (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
                  "by_year": by_year.reset_index(names="year").to_dict(orient="records"),
                  "median_ratio_by_weekday": by_weekday.to_dict(),
                  "largest_gaps": both.assign(gap=(both.ratio - 1).abs()).nlargest(10, "gap")[
                      ["date", "entries", "mta_daily_subway", "ratio"]].astype({"date": str}).to_dict(orient="records")},
        "annual": annual.to_dict(orient="records"),
        "station_match": {"official_station_rows": len(official),
                          "pairs_by_method": xwalk.method.value_counts().to_dict(),
                          "fuzzy_pairs": xwalk.loc[xwalk.method == "fuzzy", ["official_name", "station_complex",
                                                                               "score"]].to_dict(orient="records"),
                          "unmatched": xwalk.loc[xwalk.method == "unmatched", "official_name"].tolist(),
                          "complexes_not_in_official": sorted(set(stations.station_complex_id) -
                                                              set(xwalk.station_complex_id.dropna()))},
        "zone_annual": zone_summary.to_dict(orient="records"),
        "zone_relative_change_by_year": zone_change.to_dict(orient="records"),
        "descriptive_analogs": analogs,
        "report_table_4_4_check": table_4_4,
    }
    write_json(args.out / "benchmark_report.json", report)
    write_json(args.out / "benchmark_manifest.json", {
        "generated_at_utc": report["generated_at_utc"], "inputs_sha256": inputs,
        "outputs_sha256": {n: sha256(args.out / n) for n in [*outputs, "benchmark_report.json"]}})
    print(f"Daily: hourly-data entries / MTA Daily Ridership = {report['daily']['total_ratio']:.4f} over "
          f"{len(both):,} days")
    for row in annual.itertuples():
        print(f"{row.year}: ratio to official annual {row.ratio_to_official:.4f}, to daily sum {row.ratio_to_daily:.4f}")
    print(f"Station match: {report['station_match']['pairs_by_method']}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
