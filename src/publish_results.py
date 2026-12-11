"""Copy the curated phase 1 and extension results from outputs/ into the repo's results/ folder.

results/ holds only finished tables (CSV), charts (PNG), and small JSON summaries, a few MB in total, plus
CHECKSUMS.sha256 and SOURCES.json, which tie each file to the outputs and frozen inputs it came from. The results
notebook reads only this folder. Extension results go in subfolders (results/od/, results/bus/,
results/forecast/, results/profiles/), so their file names can't collide with phase 1's. The forecast and profile
steps publish every output their manifests list (not the fitted models).
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from common import OUTPUT_DIR, PROJECT_DIR, sha256, write_json

RESULTS_DIR = PROJECT_DIR / "results"
SELECTED = {
    "build": ["station_assignments.csv", "build_report.json"],
    "analysis": ["estimates.csv", "event_study.csv", "event_study_year_over_year.csv", "coverage_by_period.csv",
                 "monthly_by_zone.csv", "results.json", "event_study.png", "monthly_index.png", "sensitivity.png",
                 "omny_share.png", "secondary_estimates.csv", "event_study_extended.csv",
                 "event_study_extended_comparisons.csv", "event_study_extended.png"],
    "benchmarks": ["annual_comparison.csv", "zone_annual_comparison.csv", "zone_relative_change_by_year.csv",
                   "monthly_ratio_to_daily_ridership.csv",
                   "published_zone_figures.csv", "station_name_crosswalk.csv", "benchmark_report.json"],
    "od": ["od_changes.csv", "od_changes_scaled_to_entries.csv", "od_benchmarks.csv", "od_window_averages.csv",
           "od_monthly.csv", "od_hourly_profile.csv", "od_origin_change.csv", "od_destination_change.csv",
           "od_entries_reconciliation_monthly.csv", "od_entries_scale.csv", "results.json", "od_monthly_flows.png",
           "od_hourly_change_weekday.png", "od_hourly_change_weekend.png"],
    "bus": ["bus_changes.csv", "bus_relative_changes.csv", "bus_monthly.csv", "bus_coverage.csv",
            "bus_daily_ridership_reconciliation.csv", "bus_trip_type_change.csv", "bus_route_change.csv",
            "bus_hourly_change.csv", "bus_hourly_profile.csv", "bus_nta_change.csv", "results.json",
            "bus_monthly_boardings.png", "bus_hourly_change.png"],
    "forecast": ["results.json", "forecast_gaps.csv", "forecast_gap_by_group.csv", "forecast_monthly_gap.csv",
                 "forecast_station_gap.csv", "forecast_balanced_totals.csv", "forecast_backtest_metrics.csv",
                 "forecast_tuning.csv", "forecast_tuning_folds.csv", "forecast_learning_curve.csv",
                 "forecast_permutation_importance.csv", "forecast_partial_dependence.csv",
                 "forecast_residual_acf.csv", "forecast_station_volume.csv", "forecast_anomalies.csv",
                 "forecast_quick_look.csv", "forecast_daily_total_correlation.csv", "forecast_monthly_gap.png",
                 "forecast_backtest_errors.png", "forecast_station_gap_map.png", "forecast_learning_curve.png",
                 "forecast_residual_acf.png", "forecast_station_volume.png"],
    "profiles": ["profile_clusters.csv", "profile_cluster_summary.csv", "profile_cluster_change.csv",
                 "profile_silhouette.csv", "profile_pca_variance.csv", "profile_clusters.png"],
}
MANIFESTS = {"build": "build_manifest.json", "analysis": "analysis_manifest.json",
             "benchmarks": "benchmark_manifest.json", "od": "od_manifest.json", "bus": "bus_manifest.json",
             "forecast": "forecast_manifest.json", "profiles": "profiles_manifest.json"}
# Steps whose files go in a subfolder of results/.
SUBFOLDERS = {"od": "od", "bus": "bus", "forecast": "forecast", "profiles": "profiles"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    sources, checksums = {}, []
    for step, names in SELECTED.items():
        manifest_name = MANIFESTS[step]
        folder = RESULTS_DIR / SUBFOLDERS.get(step, "")
        folder.mkdir(exist_ok=True)
        manifest = json.loads((args.outputs / step / manifest_name).read_text())
        sources[step] = {"manifest": manifest_name, "manifest_sha256": sha256(args.outputs / step / manifest_name),
                         # The forecast manifest keeps them under provenance.
                         "inputs_sha256": (manifest.get("inputs_sha256")
                                           or manifest.get("provenance", {}).get("inputs_sha256"))}
        for name in names:
            source = args.outputs / step / name
            if name in manifest.get("outputs_sha256", {}) and sha256(source) != manifest["outputs_sha256"][name]:
                raise ValueError(f"{source} does not match {manifest_name}")
            target = folder / name
            shutil.copyfile(source, target)
            checksums.append(f"{sha256(target)}  {target.relative_to(RESULTS_DIR).as_posix()}")
    write_json(RESULTS_DIR / "SOURCES.json", {
        "published_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "steps": sources})
    (RESULTS_DIR / "CHECKSUMS.sha256").write_text("\n".join(sorted(checksums, key=lambda l: l.split()[1])) + "\n")
    total = sum(p.stat().st_size for p in RESULTS_DIR.rglob("*") if p.is_file())
    print(f"Published {len(checksums)} files to {RESULTS_DIR} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
