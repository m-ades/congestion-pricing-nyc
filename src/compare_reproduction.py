"""Compare an independent reproduction's tables with the pipeline's outputs and list every difference.

The reproduction is written independently of the pipeline code. This script matches its tables to
the pipeline's and writes reproduction_comparison.csv (one row per compared quantity) and a short JSON summary.
A difference is any absolute gap above the stated tolerance; every one is listed, whatever its size.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import OUTPUT_DIR, write_json

TOL_COUNT = 0.0  # counts and sums must match exactly
TOL_ESTIMATE = 1e-6  # coefficients and relative changes
TOL_SE = 1e-3  # standard errors, relative (small-sample corrections may differ)


def _row(table, key, ours, theirs, tolerance, relative=False):
    gap = abs(ours - theirs) if pd.notna(ours) and pd.notna(theirs) else np.nan
    scale = abs(ours) if relative and pd.notna(ours) and ours else 1.0
    return {"table": table, "quantity": key, "pipeline": ours, "reproduction": theirs, "abs_gap": gap,
            "tolerance": tolerance, "relative": relative,
            "differs": bool(np.isnan(gap) or gap / scale > tolerance)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro", type=Path, required=True, help="The reproduction's output folder.")
    parser.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "reproduction")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []

    ours = pd.read_csv(args.outputs / "build" / "station_assignments.csv", dtype={"station_complex_id": str})
    theirs = pd.read_csv(args.repro / "repro_station_assignments.csv", dtype={"station_complex_id": str})
    merged = ours.merge(theirs, on="station_complex_id", how="outer", suffixes=("", "_r"), indicator=True)
    rows.append(_row("assignments", "complexes only in one table", 0, int((merged._merge != "both").sum()), 0))
    both = merged[merged._merge == "both"]
    for column in ("zone", "comparison_group"):
        for sid in both.loc[both[column] != both[f"{column}_r"], "station_complex_id"]:
            rows.append(_row("assignments", f"{column} differs for {sid}", 0, 1, 0))
    for column in ("lat", "lon", "signed_distance_m"):
        gap = (both[column] - both[f"{column}_r"]).abs()
        rows.append(_row("assignments", f"max abs gap in {column}", 0.0, float(gap.max()),
                         0.5 if column == "signed_distance_m" else 1e-6))

    day = pd.read_csv(args.outputs / "build" / "station_day.csv.gz", dtype={"station_complex_id": str})
    day = day.merge(ours[["station_complex_id", "zone"]], on="station_complex_id")
    daily = day.pivot_table(index="date", columns="zone", values="entries", aggfunc="sum").fillna(0)
    daily["all"] = daily.sum(axis=1)
    r_daily = pd.read_csv(args.repro / "repro_daily_totals.csv").set_index("date")
    joined = daily.join(r_daily, how="outer")
    rows.append(_row("daily totals", "dates only in one table", 0, int(joined.isna().any(axis=1).sum()), 0))
    for mine, repro in (("all", "entries_all"), ("inside", "entries_inside"), ("outside", "entries_outside")):
        gap = (joined[mine] - joined[repro]).abs()
        rows.append(_row("daily totals", f"max abs gap, {mine}", 0.0, float(gap.max()), TOL_COUNT))

    coverage = pd.read_csv(args.outputs / "analysis" / "coverage_by_period.csv")
    coverage["period"] = coverage.post.map({0: "pre", 1: "post"})
    r_cov = pd.read_csv(args.repro / "repro_coverage.csv")
    cov = coverage.merge(r_cov, on=["period", "comparison_group"], how="outer", suffixes=("", "_r"))
    for row in cov.itertuples():
        for column in ("stations", "station_days", "missing_station_days", "entries"):
            rows.append(_row("coverage", f"{row.period} {row.comparison_group} {column}",
                             getattr(row, column), getattr(row, f"{column}_r"), TOL_COUNT))

    estimates = pd.read_csv(args.outputs / "analysis" / "estimates.csv").set_index("label")
    r_est = pd.read_csv(args.repro / "repro_estimates.csv").set_index("label")
    pairs = {"primary_ppml": "Primary: inside vs. all outside complexes",
             "ratio_of_means": "Raw 2 x 2 ratio of means",
             "ppml_comparison_outside_manhattan": "Comparison: Manhattan complexes outside the zone",
             "ppml_comparison_outside_other_borough": "Comparison: complexes in other boroughs"}
    for repro_label, label in pairs.items():
        rows.append(_row("estimates", f"{repro_label} relative_change", estimates.loc[label, "relative_change"],
                         r_est.loc[repro_label, "relative_change"], TOL_ESTIMATE))
        if repro_label != "ratio_of_means":
            rows.append(_row("estimates", f"{repro_label} se", estimates.loc[label, "se"],
                             r_est.loc[repro_label, "se"], TOL_SE, relative=True))
            rows.append(_row("estimates", f"{repro_label} observations", estimates.loc[label, "observations_used"],
                             r_est.loc[repro_label, "observations"], 0))

    events = pd.read_csv(args.outputs / "analysis" / "event_study.csv").set_index("quarter")
    r_events = pd.read_csv(args.repro / "repro_event_study.csv").set_index("quarter")
    for k in events.index:
        if k in r_events.index:
            rows.append(_row("event study", f"quarter {k} relative_change", events.loc[k, "relative_change"],
                             r_events.loc[k, "relative_change"], TOL_ESTIMATE))
            if k != -1:
                rows.append(_row("event study", f"quarter {k} se", events.loc[k, "se"], r_events.loc[k, "se"],
                                 TOL_SE, relative=True))
        else:
            rows.append(_row("event study", f"quarter {k} missing in reproduction", 0, np.nan, 0))

    annual = pd.read_csv(args.outputs / "benchmarks" / "annual_comparison.csv").set_index("year")
    r_annual = pd.read_csv(args.repro / "repro_annual_totals.csv").set_index("year")
    for year in annual.index.union(r_annual.index):
        for mine, repro in (("hourly_open_data_entries", "entries"), ("mta_official_annual", "official_system_total"),
                            ("mta_daily_ridership_sum", "daily_ridership_subway_sum")):
            rows.append(_row("annual totals", f"{year} {repro}",
                             annual[mine].get(year, np.nan), r_annual[repro].get(year, np.nan), 0.5))

    table = pd.DataFrame(rows)
    table.to_csv(args.out / "reproduction_comparison.csv", index=False, lineterminator="\n")
    summary = {"compared": len(table), "differences": int(table.differs.sum()),
               "differences_by_table": table[table.differs].groupby("table").size().to_dict()}
    write_json(args.out / "reproduction_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
