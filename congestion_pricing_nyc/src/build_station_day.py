"""Build the station-complex x day panel and the station zone assignments from a frozen subway pull.

Inputs:
- a subway run folder from fetch_data.py (default: the newest one with a manifest), and
- a reference folder from fetch_reference.py (default: the newest one).

Outputs, in outputs/build/ (or --out):
- station_day.csv.gz: one row per station complex and date. `entries` is ridership summed once over hours,
  payment methods, and fare classes. `transfers` is kept for checks and is never added to `entries`.
- station_assignments.csv: one row per complex, with canonical attributes, the zone assignment, the signed
  distance to the zone boundary, and the review flags described below.
- station_attribute_sets.csv: every distinct name, borough, and coordinate set seen for each complex.
- build_report.json: coverage, missing station-days, duplicate-key counts, and assignment checks.
- build_manifest.json: SHA-256 checksums of every input read and every output written.

Rules:
- Canonical attributes: for each complex, the attribute set (name, borough, latitude, longitude) that covers the
  most hourly source rows over the whole pull; ties go to the set seen most recently. The canonical point is one
  the source itself reports, not an average.
- Zone: the union of all geofence features. A complex is inside when the union covers its canonical point.
  Distances use EPSG:2263 (US survey feet), converted to meters. The signed distance is positive inside.
- Review flags: canonical point within 150 m of the boundary; entry-allowed entrances on both sides of the
  boundary; any other observed coordinate set falling in the other zone; or disagreement with the MTA's own `cbd`
  flag in the stations table.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import unary_union

from common import FROZEN_DIR, OUTPUT_DIR, WORKSPACE, sha256, write_json

REFERENCE_DIR = WORKSPACE / "data" / "reference"
US_FOOT_M = 1200 / 3937
NEAR_BOUNDARY_M = 150.0
FARE_KEY = ["transit_date", "station_complex_id", "payment_method", "fare_class_category"]
ATTRIBUTE_KEY = ["station_complex_id", "station_complex", "borough", "latitude", "longitude"]
TO_2263 = Transformer.from_crs("EPSG:4326", "EPSG:2263", always_xy=True)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def newest(folder: Path, need_manifest: bool) -> Path:
    runs = sorted(p for p in folder.iterdir() if p.is_dir() and (not need_manifest or (p / "manifest.json").is_file()))
    if not runs:
        raise FileNotFoundError(f"No run folders in {folder}")
    return runs[-1]


def chunk_records(run_dir: Path, allow_incomplete: bool) -> tuple[list[dict], bool]:
    manifest = run_dir / "manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text())["monthly_chunks"], True
    if not allow_incomplete:
        raise FileNotFoundError(f"{run_dir} has no manifest.json; the pull is unfinished (see --allow-incomplete)")
    return [json.loads(p.read_text()) for p in sorted((run_dir / "chunks").glob("*.json"))], False


def _rel(path: Path) -> str:
    return str(path.relative_to(WORKSPACE)) if path.is_relative_to(WORKSPACE) else str(path)


def verified(path: Path, expected: str, inputs: dict) -> Path:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}: {actual} != {expected}")
    inputs[_rel(path)] = actual
    return path


def build_station_day(run_dir: Path, records: list[dict], inputs: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Aggregate fare rows to station-days month by month, counting duplicates and nulls on the way."""
    days, attributes, checks = [], [], []
    for record in records:
        files = record["files"]
        fare = pd.read_csv(verified(run_dir / files["station_day_fare"]["path"],
                                    files["station_day_fare"]["sha256"], inputs),
                           dtype={"station_complex_id": str, "payment_method": str, "fare_class_category": str},
                           keep_default_na=False, na_values=[""])
        exact_dupes = int(fare.duplicated().sum())
        key_dupes = int(fare.duplicated(FARE_KEY, keep=False).sum())
        fare = fare.drop_duplicates()
        conflicting = int(fare.duplicated(FARE_KEY, keep=False).sum())
        checks.append({
            "month": record["month"], "fare_rows": len(fare) + exact_dupes, "exact_duplicate_rows": exact_dupes,
            "rows_sharing_a_key": key_dupes, "conflicting_rows_after_dropping_exact": conflicting,
            "null_station_id": int(fare.station_complex_id.isna().sum()),
            "null_payment_method": int(fare.payment_method.isna().sum()),
            "null_fare_class": int(fare.fare_class_category.isna().sum()),
            "null_ridership": int(fare.ridership.isna().sum()),
            "negative_ridership_rows": int((fare.ridership < 0).sum()),
            "ridership": float(fare.ridership.sum()),
            "control_ridership": float(record["control_total"]["values"]["ridership"]),
            "payment_methods": sorted(fare.payment_method.dropna().unique().tolist()),
        })
        if conflicting:
            raise ValueError(f"{record['month']}: {conflicting} fare rows share a key with different values")
        if abs(checks[-1]["ridership"] - checks[-1]["control_ridership"]) > 1e-6 * checks[-1]["control_ridership"]:
            raise ValueError(f"{record['month']}: fare rows sum to {checks[-1]['ridership']}, "
                             f"control total is {checks[-1]['control_ridership']}")
        unexpected = set(checks[-1]["payment_methods"]) - {"omny", "metrocard"}
        if unexpected:
            raise ValueError(f"{record['month']}: unexpected payment methods {sorted(unexpected)}")
        fare["date"] = pd.to_datetime(fare.transit_date.str[:10])
        fare["omny"] = fare.ridership.where(fare.payment_method == "omny", 0.0)
        fare["metrocard"] = fare.ridership.where(fare.payment_method == "metrocard", 0.0)
        day = fare.groupby(["date", "station_complex_id"], as_index=False).agg(
            entries=("ridership", "sum"), entries_omny=("omny", "sum"), entries_metrocard=("metrocard", "sum"),
            transfers=("transfers", "sum"), source_rows=("source_rows", "sum"), fare_rows=("ridership", "size"))
        days.append(day)

        attr = pd.read_csv(verified(run_dir / files["station_attributes"]["path"],
                                    files["station_attributes"]["sha256"], inputs),
                           dtype={"station_complex_id": str, "station_complex": str, "borough": str,
                                  "latitude": str, "longitude": str}, keep_default_na=False)
        attributes.append(attr)

    station_day = pd.concat(days, ignore_index=True)
    key_dupes_across_months = int(station_day.duplicated(["date", "station_complex_id"]).sum())
    if key_dupes_across_months:
        raise ValueError(f"{key_dupes_across_months} station-days appear in more than one month chunk")
    station_day = station_day.sort_values(["date", "station_complex_id"], ignore_index=True)

    sets = pd.concat(attributes, ignore_index=True).groupby(ATTRIBUTE_KEY, as_index=False).agg(
        first_timestamp=("first_timestamp", "min"), last_timestamp=("last_timestamp", "max"),
        source_rows=("source_rows", "sum"))
    fare_checks = {
        "station_day_rows": len(station_day),
        "station_day_duplicate_keys_across_months": key_dupes_across_months,
        "exact_duplicate_fare_rows": sum(c["exact_duplicate_rows"] for c in checks),
        "fare_rows_sharing_a_key": sum(c["rows_sharing_a_key"] for c in checks),
        "monthly": checks,
    }
    return station_day, sets, fare_checks


def geofence_union(path: Path, inputs: dict, manifest: dict | None):
    if manifest:
        verified(path, manifest["geofence"]["sha256"], inputs)
    else:
        inputs[_rel(path)] = sha256(path)
    features = json.loads(path.read_text())["features"]
    union = unary_union([shape(f["geometry"]) for f in features])
    return shapely.transform(union, lambda xy: np.column_stack(TO_2263.transform(xy[:, 0], xy[:, 1]))), len(features)


def signed_distance_m(union_2263, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (inside, signed distance to the boundary in meters, positive inside)."""
    x, y = TO_2263.transform(lon, lat)
    pts = shapely.points(np.column_stack([x, y]))
    inside = shapely.covers(union_2263, pts)
    distance = shapely.distance(union_2263.boundary, pts) * US_FOOT_M
    return inside, np.where(inside, distance, -distance)


def assign_stations(sets: pd.DataFrame, union_2263, reference_dir: Path, inputs: dict) -> tuple[pd.DataFrame, dict]:
    sets = sets.copy()
    sets["lat"] = pd.to_numeric(sets.latitude)
    sets["lon"] = pd.to_numeric(sets.longitude)
    sets["inside"], sets["signed_distance_m"] = signed_distance_m(union_2263, sets.lon.to_numpy(),
                                                                  sets.lat.to_numpy())
    ordered = sets.sort_values(["station_complex_id", "source_rows", "last_timestamp"],
                               ascending=[True, False, False])
    canonical = ordered.drop_duplicates("station_complex_id").reset_index(drop=True)
    sets["coordinates"] = sets.latitude + "," + sets.longitude
    summary = sets.groupby("station_complex_id").agg(
        attribute_sets=("source_rows", "size"), names=("station_complex", "nunique"),
        boroughs=("borough", "nunique"), coordinate_sets=("coordinates", "nunique"),
        any_set_inside=("inside", "any"), all_sets_inside=("inside", "all"),
        source_rows_total=("source_rows", "sum")).reset_index()
    canonical = canonical.merge(summary, on="station_complex_id")
    canonical["canonical_share_of_source_rows"] = canonical.source_rows / canonical.source_rows_total

    # Largest distance from the canonical point to any other observed coordinate set.
    cx, cy = TO_2263.transform(canonical.lon.to_numpy(), canonical.lat.to_numpy())
    canonical["x_2263"], canonical["y_2263"] = cx, cy
    sx, sy = TO_2263.transform(sets.lon.to_numpy(), sets.lat.to_numpy())
    shifts = pd.DataFrame({"station_complex_id": sets.station_complex_id, "sx": sx, "sy": sy}).merge(
        canonical[["station_complex_id", "x_2263", "y_2263"]], on="station_complex_id")
    shifts["shift_m"] = np.hypot(shifts.sx - shifts.x_2263, shifts.sy - shifts.y_2263) * US_FOOT_M
    canonical = canonical.merge(shifts.groupby("station_complex_id", as_index=False).shift_m.max()
                                .rename(columns={"shift_m": "max_coordinate_shift_m"}), on="station_complex_id")
    canonical["other_set_in_other_zone"] = canonical.any_set_inside != canonical.all_sets_inside

    # Entrances that allow entry, from the frozen MTA table.
    reference = json.loads((reference_dir / "manifest.json").read_text())
    by_id = {s["dataset_id"]: s for s in reference["sources"]}
    entrance_path = reference_dir / by_id["i9wp-a4ja"]["path"]
    station_path = reference_dir / by_id["39hk-dx4f"]["path"]
    for path, source in ((entrance_path, by_id["i9wp-a4ja"]), (station_path, by_id["39hk-dx4f"])):
        if sha256(path) != source["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
        inputs[_rel(path)] = source["sha256"]
    entrances = pd.read_csv(entrance_path, dtype=str)
    entry = entrances[entrances.entry_allowed.str.upper() == "YES"].copy()
    entry["inside"], entry["signed_distance_m"] = signed_distance_m(
        union_2263, pd.to_numeric(entry.entrance_longitude).to_numpy(),
        pd.to_numeric(entry.entrance_latitude).to_numpy())
    entry_summary = entry.groupby("complex_id").agg(
        entry_entrances=("inside", "size"), entry_entrances_inside=("inside", "sum"),
        entrance_min_signed_distance_m=("signed_distance_m", "min"),
        entrance_max_signed_distance_m=("signed_distance_m", "max")).reset_index()
    canonical = canonical.merge(entry_summary.rename(columns={"complex_id": "station_complex_id"}),
                                on="station_complex_id", how="left")
    canonical["entry_entrances"] = canonical.entry_entrances.fillna(0).astype(int)
    canonical["entry_entrances_inside"] = canonical.entry_entrances_inside.fillna(0).astype(int)
    canonical["entrances_both_sides"] = ((canonical.entry_entrances_inside > 0) &
                                         (canonical.entry_entrances_inside < canonical.entry_entrances))
    canonical["entrances_majority_inside"] = canonical.entry_entrances_inside > canonical.entry_entrances / 2

    # The MTA's own CBD flag, per constituent station.
    stations = pd.read_csv(station_path, dtype=str)
    stations["cbd_bool"] = stations.cbd.str.lower() == "true"
    mta = stations.groupby("complex_id").cbd_bool.agg(mta_cbd_any="any", mta_cbd_all="all").reset_index()
    canonical = canonical.merge(mta.rename(columns={"complex_id": "station_complex_id"}),
                                on="station_complex_id", how="left")
    canonical["mta_cbd_disagrees"] = canonical.mta_cbd_any.isna() | (canonical.mta_cbd_any != canonical.inside) | (
        canonical.mta_cbd_all != canonical.inside)

    canonical["near_boundary_150m"] = canonical.signed_distance_m.abs() <= NEAR_BOUNDARY_M
    canonical["review_flag"] = (canonical.near_boundary_150m | canonical.entrances_both_sides |
                                canonical.other_set_in_other_zone | canonical.mta_cbd_disagrees)
    canonical["zone"] = np.where(canonical.inside, "inside", "outside")
    canonical["comparison_group"] = np.select(
        [canonical.inside, canonical.borough == "Manhattan"], ["inside", "outside_manhattan"],
        "outside_other_borough")
    columns = ["station_complex_id", "station_complex", "borough", "lat", "lon", "x_2263", "y_2263", "zone",
               "comparison_group", "signed_distance_m", "near_boundary_150m", "entry_entrances",
               "entry_entrances_inside", "entrances_both_sides", "entrances_majority_inside",
               "entrance_min_signed_distance_m", "entrance_max_signed_distance_m", "attribute_sets", "names",
               "boroughs", "coordinate_sets", "canonical_share_of_source_rows", "max_coordinate_shift_m",
               "other_set_in_other_zone", "mta_cbd_any", "mta_cbd_all", "mta_cbd_disagrees", "review_flag",
               "first_timestamp", "last_timestamp", "source_rows_total"]
    out = canonical[columns].sort_values(
        "station_complex_id", key=lambda s: s.str.zfill(6), ignore_index=True)
    report = {
        "complexes": len(out),
        "inside": int((out.zone == "inside").sum()),
        "outside_manhattan": int((out.comparison_group == "outside_manhattan").sum()),
        "outside_other_borough": int((out.comparison_group == "outside_other_borough").sum()),
        "with_more_than_one_attribute_set": int((out.attribute_sets > 1).sum()),
        "with_more_than_one_name": int((out.names > 1).sum()),
        "with_more_than_one_borough": int((out.boroughs > 1).sum()),
        "with_more_than_one_coordinate_set": int((out.coordinate_sets > 1).sum()),
        "max_coordinate_shift_m": float(out.max_coordinate_shift_m.max()),
        "zone_changes_under_another_observed_coordinate_set": out.loc[
            out.other_set_in_other_zone, "station_complex_id"].tolist(),
        "near_boundary_150m": out.loc[out.near_boundary_150m, "station_complex_id"].tolist(),
        "entrances_both_sides": out.loc[out.entrances_both_sides, "station_complex_id"].tolist(),
        "canonical_zone_differs_from_entrance_majority": out.loc[
            (out.entry_entrances > 0) & (out.entrances_majority_inside != (out.zone == "inside")),
            "station_complex_id"].tolist(),
        "mta_cbd_flag_disagrees": out.loc[out.mta_cbd_disagrees, "station_complex_id"].tolist(),
        "without_entrance_records": out.loc[out.entry_entrances == 0, "station_complex_id"].tolist(),
        "review_flag": out.loc[out.review_flag, "station_complex_id"].tolist(),
    }
    return out, report, sets


def coverage(station_day: pd.DataFrame) -> dict:
    dates = pd.date_range(station_day.date.min(), station_day.date.max(), freq="D")
    stations = station_day.station_complex_id.unique()
    per_date = station_day.groupby("date").station_complex_id.nunique().reindex(dates, fill_value=0)
    per_station = station_day.groupby("station_complex_id").date.nunique()
    missing = len(dates) * len(stations) - len(station_day)
    gaps = (len(dates) - per_station).sort_values(ascending=False)
    return {
        "first_date": dates[0].date().isoformat(), "last_date": dates[-1].date().isoformat(),
        "calendar_days": len(dates), "days_with_data": int((per_date > 0).sum()),
        "days_without_data": [d.date().isoformat() for d in per_date.index[per_date == 0]],
        "station_complexes": len(stations), "station_days": len(station_day),
        "missing_station_days": int(missing),
        "complexes_per_day": {"min": int(per_date.min()), "median": float(per_date.median()),
                              "max": int(per_date.max())},
        "complexes_with_missing_days": {k: int(v) for k, v in gaps[gaps > 0].items()},
        "station_days_with_zero_entries": int((station_day.entries == 0).sum()),
    }


def write_csv_gz(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
            frame.to_csv(text, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="Subway run folder. Default: newest with a manifest.")
    parser.add_argument("--reference", type=Path, help="Reference folder. Default: newest.")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "build")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Build from the chunks of an unfinished pull (for development only).")
    parser.add_argument("--geofence", type=Path,
                        help="Geofence GeoJSON for an unfinished pull, which has none yet (development only).")
    args = parser.parse_args()

    run_dir = (args.run or newest(FROZEN_DIR, need_manifest=not args.allow_incomplete)).resolve()
    reference_dir = (args.reference or newest(REFERENCE_DIR, need_manifest=True)).resolve()
    records, complete = chunk_records(run_dir, args.allow_incomplete)
    manifest = json.loads((run_dir / "manifest.json").read_text()) if complete else None
    if args.geofence and complete:
        raise ValueError("--geofence is only for unfinished pulls; a finished pull uses its own geofence")
    geofence_path = args.geofence or run_dir / "raw" / "crz_geofence.geojson"
    args.out.mkdir(parents=True, exist_ok=True)

    inputs: dict[str, str] = {}
    station_day, sets, fare_checks = build_station_day(run_dir, records, inputs)
    union_2263, features = geofence_union(geofence_path, inputs, manifest)
    assignments, assignment_report, sets = assign_stations(sets, union_2263, reference_dir, inputs)

    unknown = set(station_day.station_complex_id) - set(assignments.station_complex_id)
    if unknown:
        raise ValueError(f"Station-days for complexes with no attributes: {sorted(unknown)}")
    station_day["date"] = station_day.date.dt.strftime("%Y-%m-%d")

    outputs = {
        "station_day.csv.gz": station_day,
        "station_assignments.csv": assignments,
        "station_attribute_sets.csv": sets.drop(columns=["lat", "lon", "coordinates"]).sort_values(ATTRIBUTE_KEY),
    }
    for name, frame in outputs.items():
        path = args.out / name
        if name.endswith(".gz"):
            write_csv_gz(frame, path)
        else:
            frame.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
    report = {
        "built_at_utc": _now(), "subway_run": _rel(run_dir), "run_complete": complete,
        "reference_run": _rel(reference_dir), "geofence_features": features,
        "geofence_rule": "union of all features; a point on the boundary counts as inside",
        "coverage": coverage(station_day.assign(date=pd.to_datetime(station_day.date))),
        "duplicates_and_nulls": fare_checks,
        "assignments": assignment_report,
    }
    write_json(args.out / "build_report.json", report)
    write_json(args.out / "build_manifest.json", {
        "built_at_utc": report["built_at_utc"], "run_complete": complete, "inputs_sha256": inputs,
        "outputs_sha256": {name: sha256(args.out / name) for name in [*outputs, "build_report.json"]},
    })
    cov = report["coverage"]
    print(f"{cov['station_days']:,} station-days, {cov['station_complexes']} complexes, "
          f"{cov['first_date']} to {cov['last_date']}; missing station-days {cov['missing_station_days']:,}")
    print(f"Inside {assignment_report['inside']}, outside Manhattan {assignment_report['outside_manhattan']}, "
          f"other boroughs {assignment_report['outside_other_borough']}; "
          f"review flags {len(assignment_report['review_flag'])}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
