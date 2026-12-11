"""Assign bus stops to the Congestion Relief Zone, a borough, and an NTA area, for the bus extension.

Inputs (all read-only, checked by SHA-256):
- the MTA Bus Stops snapshot (`2ucp-7wg5`) in data/covariates/snapshots/, verified against its manifest;
- the CBD geofence from the frozen phase 1 subway pull (the same zone as phase 1);
- the 2020 NTA snapshot (`9nt8-h7nd`), verified against its manifest.

Rules (the same zone rule as the phase 1 subway build):
- Only stop records valid on or after January 1, 2024 (the bus ridership data start then).
- A stop ID can have several coordinate sets over time. The canonical set is the one on the most records; ties go
  to the set valid latest. The zone is decided by the canonical set: inside if the union of the geofence features
  covers it (boundary points count as inside).
- Review flags: canonical point within 150 m of the boundary; another coordinate set falls in the other zone; the
  MTA's own `is_cbd` flag disagrees with the geofence.
- Borough and NTA come from the NTA polygon that covers the canonical point; points in no polygon (water, edges)
  stay blank and are counted.

Writes outputs/bus_build/bus_stop_assignments.csv and bus_stop_manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely import wkt

from build_station_day import NEAR_BOUNDARY_M, geofence_union, signed_distance_m
from common import FROZEN_DIR, OUTPUT_DIR, WORKSPACE, sha256, write_json

SNAPSHOTS = WORKSPACE / "data" / "covariates" / "snapshots"
MASTER_MANIFEST = SNAPSHOTS / "covariates_master_manifest_20261210T154354Z.json"
STOPS_FILE = "source_2ucp-7wg5_20261210T141451Z.csv.gz"
NTA_FILE = "source_9nt8-h7nd_20261210T153831Z.csv.gz"
WINDOW_START = "2024-01-01"
STOP_COLUMNS = ["valid_from", "valid_to", "route_id", "stop_id", "is_cbd", "latitude", "longitude"]


def _manifest_sha256(name: str) -> str:
    """The checksum the master manifest records for one snapshot file."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if "sha256" in node and any(isinstance(v, str) and v.endswith(name) for v in node.values()):
                found.append(node["sha256"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(MASTER_MANIFEST.read_text()))
    if len(set(found)) != 1:
        raise ValueError(f"{MASTER_MANIFEST.name} has {len(set(found))} checksums for {name}")
    return found[0]


def _verified(path: Path, inputs: dict, expected: str | None = None) -> Path:
    digest = sha256(path)
    if expected and digest != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    inputs[str(path.relative_to(WORKSPACE))] = digest
    return path


def canonical_stops(stops: pd.DataFrame) -> pd.DataFrame:
    """One row per stop ID: the canonical coordinate set and how many sets the stop has."""
    sets = (stops.groupby(["stop_id", "latitude", "longitude"])
            .agg(records=("route_id", "size"), last_valid_to=("valid_to", "max"),
                 is_cbd_any=("is_cbd", "any"), is_cbd_all=("is_cbd", "all")).reset_index())
    sets = sets.sort_values(["stop_id", "records", "last_valid_to"], ascending=[True, False, False])
    canonical = sets.drop_duplicates("stop_id").set_index("stop_id")
    canonical["coordinate_sets"] = sets.groupby("stop_id").size()
    canonical["records_total"] = sets.groupby("stop_id")["records"].sum()
    flags = stops.groupby("stop_id")["is_cbd"].agg(["any", "all"])
    canonical["mta_is_cbd_any"], canonical["mta_is_cbd_all"] = flags["any"], flags["all"]
    return canonical.drop(columns=["is_cbd_any", "is_cbd_all"]), sets


def assign(stops: pd.DataFrame, union_2263, ntas: pd.DataFrame) -> pd.DataFrame:
    canonical, sets = canonical_stops(stops)
    inside, distance = signed_distance_m(union_2263, canonical["longitude"].to_numpy(),
                                         canonical["latitude"].to_numpy())
    out = canonical.assign(zone=np.where(inside, "inside", "outside"), signed_distance_m=distance)
    set_inside, _ = signed_distance_m(union_2263, sets["longitude"].to_numpy(), sets["latitude"].to_numpy())
    zones_per_stop = pd.Series(set_inside, index=sets["stop_id"]).groupby(level=0).agg(["any", "all"])
    out["other_set_in_other_zone"] = zones_per_stop["any"] != zones_per_stop["all"]
    out["near_boundary_150m"] = np.abs(out["signed_distance_m"]) <= NEAR_BOUNDARY_M
    out["mta_cbd_disagrees"] = (out["zone"] == "inside") != out["mta_is_cbd_all"]
    out["review_flag"] = out["near_boundary_150m"] | out["other_set_in_other_zone"] | out["mta_cbd_disagrees"]

    points = shapely.points(np.column_stack([out["longitude"], out["latitude"]]))
    polygons = shapely.from_wkt(ntas["the_geom"].to_numpy())
    tree = shapely.STRtree(polygons)
    point_index, polygon_index = tree.query(points, predicate="covered_by")
    match = pd.DataFrame({"point": point_index, "polygon": polygon_index}).drop_duplicates("point")
    for column in ("nta2020", "ntaname", "ntatype", "boroname"):
        values = np.full(len(out), "", dtype=object)
        values[match["point"].to_numpy()] = ntas[column].to_numpy()[match["polygon"].to_numpy()]
        out[column] = values
    out = out.rename(columns={"boroname": "borough"})
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subway-run", type=Path, help="Frozen subway pull (for the geofence). Default: newest.")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "bus_build")
    args = parser.parse_args()
    inputs: dict[str, str] = {}

    run = args.subway_run or sorted(p for p in FROZEN_DIR.iterdir() if (p / "manifest.json").is_file())[-1]
    manifest = json.loads((run / "manifest.json").read_text())
    geofence = _verified(run / manifest["geofence"]["path"], inputs, manifest["geofence"]["sha256"])
    union_2263, features = geofence_union(geofence, {}, None)

    _verified(MASTER_MANIFEST, inputs)
    stops_path = _verified(SNAPSHOTS / STOPS_FILE, inputs, _manifest_sha256(STOPS_FILE))
    nta_path = _verified(SNAPSHOTS / NTA_FILE, inputs, _manifest_sha256(NTA_FILE))
    stops = pd.read_csv(stops_path, usecols=STOP_COLUMNS, dtype={"stop_id": str, "route_id": str})
    stops = stops[stops["valid_to"].str[:10] >= WINDOW_START].copy()
    stops["is_cbd"] = stops["is_cbd"].astype(str).str.lower().eq("true")
    csv.field_size_limit(sys.maxsize)
    with gzip.open(nta_path, "rt", newline="", encoding="utf-8") as handle:
        ntas = pd.DataFrame(list(csv.DictReader(handle)))

    out = assign(stops, union_2263, ntas)
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out / "bus_stop_assignments.csv", index=False, lineterminator="\n")
    summary = {
        "stops": int(len(out)), "inside": int((out["zone"] == "inside").sum()),
        "outside": int((out["zone"] == "outside").sum()),
        "mta_cbd_disagrees": int(out["mta_cbd_disagrees"].sum()),
        "near_boundary_150m": int(out["near_boundary_150m"].sum()),
        "other_set_in_other_zone": int(out["other_set_in_other_zone"].sum()),
        "review_flag": int(out["review_flag"].sum()),
        "more_than_one_coordinate_set": int((out["coordinate_sets"] > 1).sum()),
        "without_nta": int((out["nta2020"] == "").sum()),
        "by_borough": out["borough"].replace("", "(none)").value_counts().to_dict(),
    }
    write_json(args.out / "bus_stop_manifest.json", {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window_start": WINDOW_START, "geofence_features": features, "inputs_sha256": inputs, "summary": summary,
        "outputs_sha256": {"bus_stop_assignments.csv": sha256(args.out / "bus_stop_assignments.csv")}})
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
