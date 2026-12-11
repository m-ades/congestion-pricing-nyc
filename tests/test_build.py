import json

import numpy as np
import pandas as pd

import build_station_day as bsd
from fetch_data import _merge_station_windows


def test_station_windows_merge_by_attribute_set():
    rows = [
        {"station_complex_id": "1", "station_complex": "A", "borough": "M", "latitude": "40.7", "longitude": "-74.0",
         "first_timestamp": "2022-01-08T00:00:00.000", "last_timestamp": "2022-01-14T23:00:00.000", "source_rows": "5"},
        {"station_complex_id": "1", "station_complex": "A", "borough": "M", "latitude": "40.7", "longitude": "-74.0",
         "first_timestamp": "2022-01-01T00:00:00.000", "last_timestamp": "2022-01-07T23:00:00.000", "source_rows": "7"},
        {"station_complex_id": "1", "station_complex": "A", "borough": "M", "latitude": "40.8", "longitude": "-74.0",
         "first_timestamp": "2022-01-03T00:00:00.000", "last_timestamp": "2022-01-03T01:00:00.000", "source_rows": "2"},
    ]
    merged = _merge_station_windows(rows)
    assert len(merged) == 2
    main = next(m for m in merged if m["latitude"] == "40.7")
    assert main["source_rows"] == 12
    assert main["first_timestamp"] == "2022-01-01T00:00:00.000"
    assert main["last_timestamp"] == "2022-01-14T23:00:00.000"


def _square_geofence(tmp_path):
    # A square about 1.1 km on a side, around (40.75, -73.99).
    ring = [[-73.995, 40.745], [-73.985, 40.745], [-73.985, 40.755], [-73.995, 40.755], [-73.995, 40.745]]
    path = tmp_path / "fence.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
    return path


def test_signed_distance_is_positive_inside_and_metric(tmp_path):
    union, features = bsd.geofence_union(_square_geofence(tmp_path), {}, None)
    assert features == 1
    lon = np.array([-73.99, -73.99, -73.98])
    lat = np.array([40.75, 40.7455, 40.75])
    inside, dist = bsd.signed_distance_m(union, lon, lat)
    assert inside.tolist() == [True, True, False]
    assert dist[0] > 400 and dist[1] > 0 and dist[2] < 0
    # 0.0005 degrees of latitude is about 55.5 m.
    assert abs(dist[1] - 55.5) < 2


def _reference(tmp_path, entrances, stations):
    ref = tmp_path / "ref"
    ref.mkdir()
    pd.DataFrame(entrances).to_csv(ref / "e.csv.gz", index=False)
    pd.DataFrame(stations).to_csv(ref / "s.csv.gz", index=False)
    (ref / "manifest.json").write_text(json.dumps({"sources": [
        {"dataset_id": "i9wp-a4ja", "path": "e.csv.gz", "sha256": bsd.sha256(ref / "e.csv.gz")},
        {"dataset_id": "39hk-dx4f", "path": "s.csv.gz", "sha256": bsd.sha256(ref / "s.csv.gz")}]}))
    return ref


def test_canonical_set_has_most_source_rows_and_flags_work(tmp_path):
    union, _ = bsd.geofence_union(_square_geofence(tmp_path), {}, None)
    sets = pd.DataFrame([
        # Complex 1: mostly inside near the edge, with a minor coordinate set outside the square.
        ["1", "One", "Manhattan", "40.7545", "-73.99", "2022-01-01", "2025-01-01", 900],
        ["1", "One", "Manhattan", "40.7560", "-73.99", "2022-01-01", "2025-06-01", 100],
        # Complex 2: well outside, in another borough.
        ["2", "Two", "Brooklyn", "40.70", "-73.95", "2022-01-01", "2025-01-01", 500],
    ], columns=bsd.ATTRIBUTE_KEY + ["first_timestamp", "last_timestamp", "source_rows"])
    ref = _reference(tmp_path,
                     entrances=[{"complex_id": "1", "entry_allowed": "YES", "entrance_latitude": 40.7548,
                                 "entrance_longitude": -73.99},
                                {"complex_id": "1", "entry_allowed": "YES", "entrance_latitude": 40.7553,
                                 "entrance_longitude": -73.99},
                                {"complex_id": "2", "entry_allowed": "YES", "entrance_latitude": 40.70,
                                 "entrance_longitude": -73.95},
                                {"complex_id": "2", "entry_allowed": "NO", "entrance_latitude": 40.75,
                                 "entrance_longitude": -73.99}],
                     stations=[{"complex_id": "1", "cbd": "true"}, {"complex_id": "2", "cbd": "false"}])
    out, report, _ = bsd.assign_stations(sets, union, ref, {})
    one = out.set_index("station_complex_id").loc["1"]
    two = out.set_index("station_complex_id").loc["2"]
    assert one.lat == 40.7545 and one.zone == "inside"
    assert one.near_boundary_150m and one.other_set_in_other_zone and one.entrances_both_sides
    assert one.review_flag and not one.mta_cbd_disagrees
    assert two.zone == "outside" and two.comparison_group == "outside_other_borough"
    assert two.entry_entrances == 1 and not two.review_flag  # the exit-only entrance is ignored
    assert report["zone_changes_under_another_observed_coordinate_set"] == ["1"]
