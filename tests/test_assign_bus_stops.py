import json

import pandas as pd

import assign_bus_stops as abs_
import build_station_day as bsd


def _square_geofence(tmp_path):
    # A square about 1.1 km on a side, around (40.75, -73.99).
    ring = [[-73.995, 40.745], [-73.985, 40.745], [-73.985, 40.755], [-73.995, 40.755], [-73.995, 40.745]]
    path = tmp_path / "fence.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
    return path


def _ntas():
    # Two NTA polygons: the west half and the east half of a box that covers the square and its surroundings.
    west = "POLYGON ((-74.00 40.74, -73.99 40.74, -73.99 40.76, -74.00 40.76, -74.00 40.74))"
    east = "POLYGON ((-73.99 40.74, -73.98 40.74, -73.98 40.76, -73.99 40.76, -73.99 40.74))"
    return pd.DataFrame({"the_geom": [west, east], "nta2020": ["MN01", "MN02"], "ntaname": ["West", "East"],
                         "ntatype": ["0", "0"], "boroname": ["Manhattan", "Manhattan"]})


def _record(stop_id, lat, lon, valid_to, is_cbd, route="M1"):
    return {"stop_id": stop_id, "route_id": route, "latitude": lat, "longitude": lon,
            "valid_from": "2024-01-01", "valid_to": valid_to, "is_cbd": is_cbd}


def test_canonical_set_is_the_most_used_and_ties_go_to_the_latest():
    stops = pd.DataFrame([
        _record("1", 40.750, -73.990, "2024-03-01", True),
        _record("1", 40.750, -73.990, "2024-06-01", True),
        _record("1", 40.751, -73.990, "2025-06-01", True),
        _record("2", 40.770, -73.990, "2024-03-01", False),
        _record("2", 40.771, -73.990, "2025-03-01", False),
    ])
    canonical, sets = abs_.canonical_stops(stops)
    assert canonical.loc["1", "latitude"] == 40.750
    assert canonical.loc["1", "records"] == 2 and canonical.loc["1", "records_total"] == 3
    assert canonical.loc["1", "coordinate_sets"] == 2
    assert canonical.loc["2", "latitude"] == 40.771
    assert len(sets) == 4


def test_assign_zone_flags_and_nta(tmp_path):
    union, _ = bsd.geofence_union(_square_geofence(tmp_path), {}, None)
    stops = pd.DataFrame([
        # Deep inside; MTA agrees.
        _record("a", 40.750, -73.992, "2025-01-01", True),
        # Deep inside; MTA says outside.
        _record("b", 40.750, -73.987, "2025-01-01", False),
        # Outside, about 55 m north of the square; MTA says inside.
        _record("c", 40.7555, -73.990, "2025-01-01", True),
        # Far outside; one older coordinate set inside the square.
        _record("d", 40.7700, -73.990, "2025-01-01", False),
        _record("d", 40.7700, -73.990, "2025-06-01", False),
        _record("d", 40.750, -73.990, "2024-06-01", False),
        # Outside every NTA polygon.
        _record("e", 40.800, -73.990, "2025-01-01", False),
    ])
    out = abs_.assign(stops, union, _ntas()).set_index("stop_id")
    assert out["zone"].to_dict() == {"a": "inside", "b": "inside", "c": "outside", "d": "outside", "e": "outside"}
    assert out["mta_cbd_disagrees"].to_dict() == {"a": False, "b": True, "c": True, "d": False, "e": False}
    assert out.loc["c", "near_boundary_150m"] and not out.loc["a", "near_boundary_150m"]
    assert out.loc["d", "other_set_in_other_zone"] and not out.loc["a", "other_set_in_other_zone"]
    assert out["review_flag"].to_dict() == {"a": False, "b": True, "c": True, "d": True, "e": False}
    assert out.loc["a", "nta2020"] == "MN01" and out.loc["b", "nta2020"] == "MN02"
    assert out.loc["a", "borough"] == "Manhattan"
    assert out.loc["e", "nta2020"] == "" and out.loc["e", "borough"] == ""
