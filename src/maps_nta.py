"""Maps by neighborhood tabulation area (NTA): subway trips ending in the zone, and bus boardings.

Reads the OD extension's per-complex table (outputs/od/od_origin_change.csv), the phase 1 station assignments (for
complex coordinates), the bus extension's per-NTA table (outputs/bus/bus_nta_change.csv), the 2020 NTA
snapshot (`9nt8-h7nd`, checked against its manifest), and the frozen geofence. Writes outputs/maps/: a per-NTA table
(CSV) and a map (PNG) for each, and maps_manifest.json.

The measure is the share of an area's subway trips (by starting station) that end inside the Congestion Relief Zone,
for January 5 to December 31 of each year, and its change in percentage points. A share needs no citywide growth
adjustment, so zero means "no shift toward or away from the zone". NTAs describe where stations are, not where riders
live: a station's trips count for the NTA that contains it. Areas without a subway station are left blank.

The bus map shows each area's change in boardings per day, calendar 2025 vs. 2024, relative to the change at all
stops in an NTA. The bus series has measurement shifts that move every area together, so levels over time aren't
reliable; dividing by the all-stop change compares areas with each other. Areas with fewer than BUS_MIN_DAILY
boardings a day in 2024 (mostly parks and cemeteries) are left blank, because small bases swing widely. Queens is
outlined: its bus network redesign took effect June 29 and August 31, 2025.

Colors follow the dataviz method: a diverging blue-red pair with a gray midpoint, the same number of steps per arm,
classed bins, a legend with every class, and a note.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from pyproj import Transformer

from build_station_day import geofence_union
from charts import DPI, INK, INK_2, SURFACE
from common import FROZEN_DIR, OUTPUT_DIR, WORKSPACE, sha256, write_json

SNAPSHOTS = WORKSPACE / "data" / "covariates" / "snapshots"
MASTER_MANIFEST = SNAPSHOTS / "covariates_master_manifest_20261210T154354Z.json"
NTA_FILE = "source_9nt8-h7nd_20261210T153831Z.csv.gz"
MIDPOINT = "#efefef"
BLUE, RED = "#257de0", "#ec4647"
OUTLINE = "#ffffff"
NO_DATA_EDGE = "#c2c2c2"
# Class edges in percentage points; the middle class is the neutral band.
EDGES = [-np.inf, -2.0, -1.0, -0.25, 0.25, 1.0, 2.0, np.inf]
LABELS = ["-2 or less", "-2 to -1", "-1 to -0.25", "-0.25 to +0.25", "+0.25 to +1", "+1 to +2", "+2 or more"]
# Bus map: class edges in percent (relative change), and the smallest 2024 base that gets a class.
BUS_EDGES = [-np.inf, -10.0, -5.0, -2.0, 2.0, 5.0, 10.0, np.inf]
BUS_LABELS = ["-10% or less", "-10% to -5%", "-5% to -2%", "-2% to +2%", "+2% to +5%", "+5% to +10%",
              "+10% or more"]
BUS_MIN_DAILY = 500.0
ZOOM_PAD_FEET = 4000.0


def _oklab(hex_color: str) -> np.ndarray:
    rgb = np.array([int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005]]) @ lin
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ np.cbrt(lms)


def _hex(lab: np.ndarray) -> str:
    lms = np.array([[1, 0.3963377774, 0.2158037573], [1, -0.1055613458, -0.0638541728],
                    [1, -0.0894841775, -1.2914855480]]) @ lab
    lin = np.array([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965],
                    [-0.0041960863, -0.7034186147, 1.7076147010]]) @ lms ** 3
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in np.clip(rgb, 0, 1))


def diverging_colors(steps: int = 3) -> list[str]:
    """Red arm (dark to light), the gray midpoint, then the blue arm (light to dark), interpolated in OKLab.

    The outer step of each arm is the pole darkened a little, so the extremes read as the strongest classes.
    """
    mid = _oklab(MIDPOINT)
    arms = []
    for pole in (RED, BLUE):
        end = _oklab(pole) * np.array([0.82, 1.0, 1.0])  # darker pole for the outermost class
        arms.append([_hex(mid + (end - mid) * (i / steps)) for i in range(1, steps + 1)])
    return arms[0][::-1] + [MIDPOINT] + arms[1]


def _manifest_sha256(name: str) -> str:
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


def load_ntas(path: Path) -> pd.DataFrame:
    csv.field_size_limit(sys.maxsize)
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        frame = pd.DataFrame(list(csv.DictReader(handle)))
    frame["geometry"] = shapely.from_wkt(frame["the_geom"].to_numpy())
    return frame.drop(columns=["the_geom"])


def complex_ntas(stations: pd.DataFrame, ntas: pd.DataFrame) -> pd.Series:
    """The NTA code that covers each complex's coordinates (blank if none)."""
    points = shapely.points(np.column_stack([stations["lon"], stations["lat"]]))
    point_index, polygon_index = shapely.STRtree(ntas["geometry"].to_numpy()).query(points, predicate="covered_by")
    codes = np.full(len(stations), "", dtype=object)
    first = pd.DataFrame({"p": point_index, "g": polygon_index}).drop_duplicates("p")
    codes[first["p"].to_numpy()] = ntas["nta2020"].to_numpy()[first["g"].to_numpy()]
    return pd.Series(codes, index=stations.index)


def od_share_table(origin_change: pd.DataFrame, stations: pd.DataFrame, ntas: pd.DataFrame) -> pd.DataFrame:
    """Per NTA: trips per day starting there, the share ending inside the zone, and its change in points."""
    stations = stations.assign(nta2020=complex_ntas(stations, ntas))
    frame = origin_change[origin_change["window"] == "jan5_dec31"].merge(
        stations[["station_complex_id", "nta2020"]], on="station_complex_id", how="left")
    if frame["nta2020"].isna().any() or (frame["nta2020"] == "").any():
        raise ValueError("Some complexes have no NTA")
    columns = [f"{kind}_{year}" for kind in ("to_inside", "all") for year in (2023, 2024, 2025)]
    out = frame.groupby("nta2020")[columns].sum()
    out["complexes"] = frame.groupby("nta2020").size()
    for year in (2023, 2024, 2025):
        out[f"share_{year}"] = out[f"to_inside_{year}"] / out[f"all_{year}"].where(out[f"all_{year}"] > 0)
    out["change_points_2023_2024"] = 100 * (out["share_2024"] - out["share_2023"])
    out["change_points_2024_2025"] = 100 * (out["share_2025"] - out["share_2024"])
    names = ntas.set_index("nta2020")[["ntaname", "boroname"]]
    return names.join(out, how="inner").reset_index()


def _to_2263(geometries: np.ndarray) -> np.ndarray:
    transformer = Transformer.from_crs(4326, 2263, always_xy=True)
    return shapely.transform(geometries, lambda xy: np.column_stack(transformer.transform(xy[:, 0], xy[:, 1])))


def _path(geometry) -> MplPath:
    vertices, codes = [], []
    for polygon in getattr(geometry, "geoms", [geometry]):
        for ring in [polygon.exterior, *polygon.interiors]:
            coords = np.asarray(ring.coords)
            vertices.append(coords)
            codes.append([MplPath.MOVETO] + [MplPath.LINETO] * (len(coords) - 2) + [MplPath.CLOSEPOLY])
    return MplPath(np.concatenate(vertices), np.concatenate(codes))


def classify(values: pd.Series, edges: list[float] = EDGES) -> pd.Series:
    """Class index 0 to 6 for each value (NaN stays NaN)."""
    return pd.cut(values, edges, labels=False, right=False)


def bus_relative_table(bus_nta: pd.DataFrame, ntas: pd.DataFrame,
                       min_daily: float = BUS_MIN_DAILY) -> tuple[pd.DataFrame, float]:
    """Per NTA: the 2025 vs. 2024 change in bus boardings per day, relative to the change at all stops in an NTA.

    Returns the table and the all-stop change. Areas below min_daily boardings a day in 2024 keep their numbers but
    are marked small_base, and the map leaves them blank.
    """
    unknown = sorted(set(bus_nta["nta2020"]) - set(ntas["nta2020"]))
    if unknown:
        raise ValueError(f"NTA codes not in the NTA snapshot: {unknown[:5]}")
    all_change = bus_nta["daily_2025"].sum() / bus_nta["daily_2024"].sum() - 1
    out = bus_nta.copy()
    ratio = out["daily_2025"] / out["daily_2024"].where(out["daily_2024"] > 0)
    out["relative_change_percent"] = 100 * (ratio / (1 + all_change) - 1)
    out["small_base"] = out["daily_2024"] < min_daily
    out["queens_redesign"] = out["borough"] == "Queens"
    return out, float(all_change)


def _outline(ax, geometry, **style) -> None:
    for polygon in getattr(geometry, "geoms", [geometry]):
        x, y = polygon.exterior.xy
        ax.plot(x, y, **style)


def bus_change_map(ntas: pd.DataFrame, table: pd.DataFrame, all_change: float, zone_2263, path: Path) -> None:
    """The whole city and a zoom on the zone, colored by each area's change relative to all stops."""
    colors = diverging_colors()
    geometries = _to_2263(ntas["geometry"].to_numpy())
    shown = table[~table["small_base"]].set_index("nta2020")["relative_change_percent"]
    classes = classify(ntas["nta2020"].map(shown), BUS_EDGES)
    queens = shapely.union_all(geometries[(ntas["boroname"] == "Queens").to_numpy()])
    city = shapely.total_bounds(geometries)
    zx0, zy0, zx1, zy1 = shapely.total_bounds(np.array([zone_2263]))
    half = max(zx1 - zx0, zy1 - zy0) / 2 + ZOOM_PAD_FEET
    cx, cy = (zx0 + zx1) / 2, (zy0 + zy1) / 2
    zoom = (cx - half, cy - half, cx + half, cy + half)
    panels = [(city, "New York City"), (zoom, "Around the zone (the box on the city map)")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.9))
    for ax, (bounds, title) in zip(axes, panels):
        filled = [PathPatch(_path(g)) for g, c in zip(geometries, classes) if not pd.isna(c)]
        empty = [PathPatch(_path(g)) for g, c in zip(geometries, classes) if pd.isna(c)]
        ax.add_collection(PatchCollection(empty, facecolor=SURFACE, edgecolor=NO_DATA_EDGE, linewidth=0.3,
                                          hatch="////", zorder=1))
        ax.add_collection(PatchCollection(filled, facecolor=[colors[int(c)] for c in classes.dropna()],
                                          edgecolor=OUTLINE, linewidth=0.3, zorder=2))
        _outline(ax, queens, color=INK, linewidth=0.9, linestyle=(0, (3, 2)), zorder=3)
        _outline(ax, zone_2263, color=INK, linewidth=1.0, zorder=4)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlim(bounds[0], bounds[2])
        ax.set_ylim(bounds[1], bounds[3])
        ax.set_aspect("equal")
        ax.axis("off")
    axes[0].add_patch(plt.Rectangle(zoom[:2], zoom[2] - zoom[0], zoom[3] - zoom[1], fill=False, edgecolor=INK_2,
                                    linewidth=0.8, zorder=5))
    plt.rcParams["hatch.color"] = NO_DATA_EDGE
    keys = [Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(colors, BUS_LABELS)]
    others = [Patch(facecolor=SURFACE, edgecolor=NO_DATA_EDGE, hatch="////",
                    label=f"Fewer than {BUS_MIN_DAILY:,.0f} boardings a day in 2024, or no stops"),
              plt.Line2D([], [], color=INK, linewidth=1.0, label="Congestion Relief Zone"),
              plt.Line2D([], [], color=INK, linewidth=0.9, linestyle=(0, (3, 2)),
                         label="Queens (bus network redesign, 2025)")]
    fig.suptitle("Change in bus boardings by area in the first toll year, relative to all stops",
                 x=0.01, y=0.995, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.94, f"Boardings per day, 2025 vs. 2024, relative to the change at all stops ({all_change:+.1%}), "
             "by the area of the stop", ha="left", va="top", fontsize=8.5, color=INK_2)
    fig.legend(handles=keys, loc="lower center", ncol=len(keys), fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.095), handlelength=1.6, columnspacing=1.2)
    fig.legend(handles=others, loc="lower center", ncol=3, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.06), handlelength=1.6, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.15, 1, 0.92))
    note = ("Source: MTA Bus Stop Ridership Estimates (automatic passenger counts with imputation), calendar 2025 "
            "vs. 2024; 2020 Neighborhood Tabulation Areas (NYC Department of City Planning). The bus series has "
            "measurement shifts that move every area together, so each area is compared with all stops, not with "
            "its own level a year earlier. The data start in January 2024, so there's no pre-toll year, and "
            "January 2025 includes four days before tolling began on January 5. Areas show where stops are, not "
            "where riders live; areas on the zone boundary mix stops inside and outside it. Blue: boardings grew "
            "more than at all stops; red: less. The Queens bus network redesign took effect June 29 and August "
            "31, 2025.")
    fig.text(0.01, 0.035, textwrap.fill(note, 165), ha="left", va="top", fontsize=6.8, color=INK_2)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def share_change_map(ntas: pd.DataFrame, table: pd.DataFrame, zone_2263, path: Path) -> None:
    colors = diverging_colors()
    geometries = _to_2263(ntas["geometry"].to_numpy())
    lookup = table.set_index("nta2020")
    panels = [("change_points_2023_2024", "Year before the toll: 2024 vs. 2023"),
              ("change_points_2024_2025", "First toll year: 2025 vs. 2024")]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.6))
    for ax, (column, title) in zip(axes, panels):
        values = ntas["nta2020"].map(lookup[column])
        classes = classify(values)
        filled = [PathPatch(_path(g)) for g, c in zip(geometries, classes) if not pd.isna(c)]
        empty = [PathPatch(_path(g)) for g, c in zip(geometries, classes) if pd.isna(c)]
        ax.add_collection(PatchCollection(empty, facecolor=SURFACE, edgecolor=NO_DATA_EDGE, linewidth=0.3,
                                          hatch="////", zorder=1))
        ax.add_collection(PatchCollection(filled, facecolor=[colors[int(c)] for c in classes.dropna()],
                                          edgecolor=OUTLINE, linewidth=0.3, zorder=2))
        for ring in getattr(zone_2263, "geoms", [zone_2263]):
            x, y = ring.exterior.xy
            ax.plot(x, y, color=INK, linewidth=1.0, zorder=3)
        ax.set_title(title, fontsize=9.5, loc="left")
        bounds = shapely.total_bounds(geometries)
        ax.set_xlim(bounds[0], bounds[2])
        ax.set_ylim(bounds[1], bounds[3])
        ax.set_aspect("equal")
        ax.axis("off")
    plt.rcParams["hatch.color"] = NO_DATA_EDGE
    classes = [Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(colors, LABELS)]
    others = [Patch(facecolor=SURFACE, edgecolor=NO_DATA_EDGE, hatch="////", label="No station in the OD tables"),
              plt.Line2D([], [], color=INK, linewidth=1.0, label="Congestion Relief Zone")]
    fig.suptitle("Change in the share of an area's subway trips that end inside the zone",
                 x=0.01, y=0.995, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.94, "Percentage points, January 5 to December 31, by the area of the starting station",
             ha="left", va="top", fontsize=8.5, color=INK_2)
    # The classes in one ordered row, red to blue; the other two keys on a row below.
    fig.legend(handles=classes, loc="lower center", ncol=len(classes), fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.095), handlelength=1.6, columnspacing=1.2)
    fig.legend(handles=others, loc="lower center", ncol=2, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, 0.06), handlelength=1.6, columnspacing=2.0)
    fig.tight_layout(rect=(0, 0.15, 1, 0.92))
    note = ("Source: MTA Subway Origin-Destination Ridership Estimates (2023 to 2025), day-of-week averages "
            "weighted by their days; 2020 Neighborhood Tabulation Areas (NYC Department of City Planning). Areas "
            "show where stations are, not where riders live, and a large area with one station (such as JFK Airport) "
            "looks bigger than its trips. Blue: a larger share of the area's trips ended in the zone; red: a "
            "smaller share. Tolling began January 5, 2025.")
    fig.text(0.01, 0.035, textwrap.fill(note, 165), ha="left", va="top", fontsize=6.8, color=INK_2)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--od", type=Path, default=OUTPUT_DIR / "od")
    parser.add_argument("--build", type=Path, default=OUTPUT_DIR / "build")
    parser.add_argument("--bus", type=Path, default=OUTPUT_DIR / "bus")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "maps")
    args = parser.parse_args()
    inputs = {}

    def checked(path: Path, expected: str | None = None) -> Path:
        digest = sha256(path)
        if expected and digest != expected:
            raise ValueError(f"Checksum mismatch: {path}")
        inputs[str(path.relative_to(WORKSPACE)) if path.is_relative_to(WORKSPACE) else str(path)] = digest
        return path

    od_manifest = json.loads((args.od / "od_manifest.json").read_text())
    origin_path = checked(args.od / "od_origin_change.csv", od_manifest["outputs_sha256"]["od_origin_change.csv"])
    stations_path = checked(args.build / "station_assignments.csv")
    bus_manifest = json.loads((args.bus / "bus_manifest.json").read_text())
    bus_path = checked(args.bus / "bus_nta_change.csv", bus_manifest["outputs_sha256"]["bus_nta_change.csv"])
    checked(MASTER_MANIFEST)
    nta_path = checked(SNAPSHOTS / NTA_FILE, _manifest_sha256(NTA_FILE))
    run = sorted(p for p in FROZEN_DIR.iterdir() if (p / "manifest.json").is_file())[-1]
    manifest = json.loads((run / "manifest.json").read_text())
    geofence = checked(run / manifest["geofence"]["path"], manifest["geofence"]["sha256"])
    zone_2263, _ = geofence_union(geofence, {}, None)

    ntas = load_ntas(nta_path)
    stations = pd.read_csv(stations_path, usecols=["station_complex_id", "lat", "lon"])
    table = od_share_table(pd.read_csv(origin_path), stations, ntas)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "nta_od_share_change.csv", index=False, lineterminator="\n", float_format="%.6f")
    share_change_map(ntas, table, zone_2263, args.out / "nta_od_share_change.png")
    bus_table, all_change = bus_relative_table(pd.read_csv(bus_path, dtype={"nta2020": str}), ntas)
    bus_table.to_csv(args.out / "nta_bus_change.csv", index=False, lineterminator="\n", float_format="%.6f")
    bus_change_map(ntas, bus_table, all_change, zone_2263, args.out / "nta_bus_change.png")
    names = ("nta_od_share_change.csv", "nta_od_share_change.png", "nta_bus_change.csv", "nta_bus_change.png")
    outputs = {name: sha256(args.out / name) for name in names}
    write_json(args.out / "maps_manifest.json", {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "inputs_sha256": inputs,
        "class_edges_points": [e for e in EDGES if np.isfinite(e)], "colors": diverging_colors(),
        "bus_class_edges_percent": [e for e in BUS_EDGES if np.isfinite(e)], "bus_min_daily_2024": BUS_MIN_DAILY,
        "bus_all_stop_change": all_change, "outputs_sha256": outputs})
    print(f"{len(table)} NTAs with stations; {int((~bus_table['small_base']).sum())} of {len(bus_table)} NTAs with "
          f"bus stops shown; wrote {args.out}")


if __name__ == "__main__":
    main()
