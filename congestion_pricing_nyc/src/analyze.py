"""Classify station complexes and estimate first-year relative ridership change.

Inputs are one dated fetch manifest, its station-day CSV extracts, and its
official MTA geofence GeoJSON. Outputs are QA notes, station assignments,
descriptive tables, clustered fixed-effects estimates, and figures. The script
fails on duplicate station-day keys, invalid counts, missing coordinates, or
unreadable geometry; incomplete station-day coverage is reported for review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from shapely.geometry import Point, shape
from shapely.ops import unary_union


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "snapshots"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
POLICY_START = pd.Timestamp("2025-01-05")
FIRST_YEAR_END = pd.Timestamp("2026-01-05")
PRE_START = pd.Timestamp("2024-01-05")
EVENT_START = pd.Timestamp("2023-01-05")
KEYS = ["transit_date", "station_complex_id"]


def _latest_manifest() -> Path:
    manifests = sorted(SNAPSHOT_DIR.glob("manifest_*.json"))
    if not manifests:
        raise FileNotFoundError("No data manifest found; run src/fetch_data.py first")
    return manifests[-1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_snapshot(manifest_path: Path) -> tuple[pd.DataFrame, dict, object]:
    manifest = json.loads(manifest_path.read_text())
    frames = []
    for source in manifest["ridership_sources"]:
        path = PROJECT_ROOT / source["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Snapshot listed in manifest is missing: {path}")
        if _sha256(path) != source["sha256"]:
            raise ValueError(f"Snapshot checksum does not match the manifest: {path}")
        frame = pd.read_csv(
            path,
            dtype={"station_complex_id": "string"},
            parse_dates=["transit_date"],
        )
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if data[KEYS].isna().any().any():
        raise ValueError("Station-day snapshot contains missing date or station IDs")
    if data.duplicated(KEYS).any():
        raise ValueError("Station-day snapshot contains duplicate date/station keys")
    if data["ridership"].isna().any() or (data["ridership"] < 0).any():
        raise ValueError("Station-day snapshot contains missing or negative ridership")
    if data[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Station-day snapshot contains missing station coordinates")

    geofence_path = PROJECT_ROOT / manifest["geofence"]["file"]
    if _sha256(geofence_path) != manifest["geofence"]["sha256"]:
        raise ValueError(f"Geofence checksum does not match the manifest: {geofence_path}")
    geojson = json.loads(geofence_path.read_text())
    geometries = [shape(feature["geometry"]) for feature in geojson["features"] if feature.get("geometry")]
    if not geometries:
        raise ValueError("The saved MTA geofence contains no polygon features")
    return data, manifest, unary_union(geometries)


def _station_assignments(data: pd.DataFrame, geofence) -> pd.DataFrame:
    stations = (
        data.sort_values("transit_date")
        .drop_duplicates("station_complex_id", keep="last")
        [["station_complex_id", "station_complex", "borough", "latitude", "longitude"]]
        .copy()
    )
    if not stations["station_complex_id"].is_unique:
        raise ValueError("Station assignment table is not unique by station-complex ID")
    stations["inside_crz"] = [
        bool(geofence.covers(Point(float(lon), float(lat))))
        for lon, lat in zip(stations["longitude"], stations["latitude"])
    ]
    return stations


def _period_sample(
    data: pd.DataFrame,
    stations: pd.DataFrame,
    start: pd.Timestamp,
    split: pd.Timestamp,
    end: pd.Timestamp,
    controls: str,
) -> pd.DataFrame:
    frame = data.loc[
        (data["transit_date"] >= start) & (data["transit_date"] < end)
    ].merge(stations[["station_complex_id", "inside_crz", "borough"]], on="station_complex_id", validate="many_to_one")
    if controls == "manhattan_north":
        frame = frame.loc[frame["inside_crz"] | ((~frame["inside_crz"]) & (frame["borough"] == "Manhattan"))]
    elif controls == "outer_boroughs":
        frame = frame.loc[frame["inside_crz"] | frame["borough"].isin(["Bronx", "Brooklyn", "Queens"])]
    frame = frame.loc[frame["transit_date"] != pd.Timestamp("2024-02-29")].copy()
    frame["post"] = (frame["transit_date"] >= split).astype(int)
    frame["treated_post"] = frame["inside_crz"].astype(int) * frame["post"]
    frame["log_ridership"] = np.log1p(frame["ridership"].astype(float))
    return frame


def _fit_did(frame: pd.DataFrame, control_name: str) -> dict:
    panel = frame.set_index(["station_complex_id", "transit_date"]).sort_index()
    model = PanelOLS.from_formula(
        "log_ridership ~ 1 + treated_post + EntityEffects + TimeEffects",
        data=panel,
        drop_absorbed=True,
    )
    result = model.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)
    coefficient = float(result.params["treated_post"])
    standard_error = float(result.std_errors["treated_post"])
    low, high = coefficient - 1.96 * standard_error, coefficient + 1.96 * standard_error
    return {
        "control_group": control_name,
        "coefficient_log_points": coefficient,
        "clustered_standard_error": standard_error,
        "ci95_low_log_points": low,
        "ci95_high_log_points": high,
        "relative_change_pct": float(np.expm1(coefficient) * 100),
        "ci95_low_pct": float(np.expm1(low) * 100),
        "ci95_high_pct": float(np.expm1(high) * 100),
        "station_complexes": int(frame["station_complex_id"].nunique()),
        "station_days": int(len(frame)),
        "r_squared_within": float(result.rsquared_within),
    }


def _quarter_index(dates: pd.Series) -> pd.Series:
    month_index = (dates.dt.year - 2025) * 12 + dates.dt.month - 1
    month_index = month_index - (dates.dt.day < 5).astype(int)
    return np.floor(month_index / 3).astype(int)


def _fit_event_study(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["event_quarter"] = _quarter_index(frame["transit_date"])
    event_columns = []
    for quarter in range(-8, 4):
        if quarter == -1:
            continue
        suffix = f"m{abs(quarter)}" if quarter < 0 else f"p{quarter}"
        name = f"zone_q_{suffix}"
        frame[name] = ((frame["inside_crz"]) & (frame["event_quarter"] == quarter)).astype(int)
        event_columns.append((quarter, name))
    formula = "log_ridership ~ 1 + " + " + ".join(name for _, name in event_columns) + " + EntityEffects + TimeEffects"
    panel = frame.set_index(["station_complex_id", "transit_date"]).sort_index()
    result = PanelOLS.from_formula(formula, data=panel, drop_absorbed=True).fit(
        cov_type="clustered", cluster_entity=True, cluster_time=True
    )
    rows = []
    for quarter, name in event_columns:
        coefficient = float(result.params[name])
        standard_error = float(result.std_errors[name])
        low, high = coefficient - 1.96 * standard_error, coefficient + 1.96 * standard_error
        rows.append(
            {
                "event_quarter": quarter,
                "reference_quarter": -1,
                "coefficient_log_points": coefficient,
                "clustered_standard_error": standard_error,
                "ci95_low_log_points": low,
                "ci95_high_log_points": high,
                "relative_change_pct": float(np.expm1(coefficient) * 100),
                "ci95_low_pct": float(np.expm1(low) * 100),
                "ci95_high_pct": float(np.expm1(high) * 100),
            }
        )
    return pd.DataFrame(rows).sort_values("event_quarter")


def _write_figures(daily: pd.DataFrame, event: pd.DataFrame, run_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for zone, label, color in [(True, "Inside CRZ", "#b13c36"), (False, "Outside CRZ", "#3f6b8a")]:
        values = daily.loc[daily["inside_crz"] == zone].groupby("transit_date")["ridership"].sum()
        values = values.rolling(28, min_periods=21).mean()
        ax.plot(values.index, values, label=label, color=color, linewidth=1.8)
    ax.axvline(POLICY_START, color="#333333", linestyle="--", linewidth=1, label="Toll starts")
    ax.set(title="Daily subway entries at station complexes", ylabel="Entries (28-day rolling mean)", xlabel="Date")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(run_dir / "daily_zone_entries.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.errorbar(
        event["event_quarter"],
        event["relative_change_pct"],
        yerr=[
            event["relative_change_pct"] - event["ci95_low_pct"],
            event["ci95_high_pct"] - event["relative_change_pct"],
        ],
        fmt="o",
        color="#3f6b8a",
        ecolor="#7c98aa",
        capsize=2,
        markersize=4,
    )
    ax.axhline(0, color="#444444", linewidth=1)
    ax.axvline(-0.5, color="#777777", linestyle="--", linewidth=1)
    ax.set(title="Inside-zone relative change by event quarter", ylabel="Change vs. outside-zone stations (%)", xlabel="Quarter relative to Jan 5, 2025; reference is quarter −1")
    ax.set_xticks(range(-8, 4))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(run_dir / "quarterly_event_study.png", dpi=180)
    plt.close(fig)


def _data_quality(data: pd.DataFrame, manifest: dict, stations: pd.DataFrame) -> dict:
    study = data.loc[
        (data["transit_date"] >= EVENT_START)
        & (data["transit_date"] < FIRST_YEAR_END)
    ]
    dates = pd.date_range(EVENT_START, FIRST_YEAR_END - pd.Timedelta(days=1), freq="D")
    per_station_days = study.groupby("station_complex_id")["transit_date"].nunique()
    expected = len(dates) * len(per_station_days)
    observed = int(study[KEYS].drop_duplicates().shape[0])
    return {
        "manifest": manifest,
        "analysis_window_start": str(EVENT_START.date()),
        "analysis_window_end_exclusive": str(FIRST_YEAR_END.date()),
        "rows_all_snapshots": int(len(data)),
        "first_date": str(data["transit_date"].min().date()),
        "last_date": str(data["transit_date"].max().date()),
        "station_complexes": int(stations["station_complex_id"].nunique()),
        "inside_crz_station_complexes": int(stations["inside_crz"].sum()),
        "outside_crz_station_complexes": int((~stations["inside_crz"]).sum()),
        "duplicate_station_day_keys": int(data.duplicated(KEYS).sum()),
        "negative_or_missing_ridership": int(data["ridership"].isna().sum() + (data["ridership"] < 0).sum()),
        "study_window_observed_station_days": observed,
        "study_window_expected_station_days_if_all_stations_report_daily": expected,
        "study_window_unobserved_station_days": max(expected - observed, 0),
        "station_days_per_station_min": int(per_station_days.min()) if len(per_station_days) else 0,
        "station_days_per_station_max": int(per_station_days.max()) if len(per_station_days) else 0,
        "note": "Unobserved station-days are reported as gaps, not imputed as zero entries.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Use a specific saved snapshot manifest")
    args = parser.parse_args()
    manifest_path = args.manifest or _latest_manifest()
    manifest_path = manifest_path.resolve()
    data, manifest, geofence = _read_snapshot(manifest_path)
    stations = _station_assignments(data, geofence)
    snapshot_id = manifest_path.stem.removeprefix("manifest_")
    run_dir = OUTPUT_DIR / snapshot_id
    run_dir.mkdir(parents=True, exist_ok=True)

    stations.to_csv(run_dir / "station_assignments.csv", index=False)
    quality = _data_quality(data, manifest, stations)
    (run_dir / "data_quality.json").write_text(json.dumps(quality, indent=2) + "\n")

    study = data.loc[
        (data["transit_date"] >= EVENT_START)
        & (data["transit_date"] < FIRST_YEAR_END)
    ].merge(stations[["station_complex_id", "inside_crz", "borough"]], on="station_complex_id", validate="many_to_one")
    daily_zone = (
        study.groupby(["transit_date", "inside_crz"], as_index=False)
        .agg(ridership=("ridership", "sum"), station_complexes=("station_complex_id", "nunique"))
    )
    daily_zone.to_csv(run_dir / "daily_zone_totals.csv", index=False)

    pre = study.loc[(study["transit_date"] >= PRE_START) & (study["transit_date"] < POLICY_START) & (study["transit_date"] != pd.Timestamp("2024-02-29"))]
    post = study.loc[(study["transit_date"] >= POLICY_START) & (study["transit_date"] < FIRST_YEAR_END)]
    descriptive = pd.concat(
        [pre.assign(period="pre_year"), post.assign(period="first_toll_year")],
        ignore_index=True,
    ).groupby(["period", "inside_crz"], as_index=False).agg(
        mean_entries_per_station_day=("ridership", "mean"),
        entries=("ridership", "sum"),
        station_days=("station_complex_id", "size"),
        station_complexes=("station_complex_id", "nunique"),
    )
    descriptive.to_csv(run_dir / "first_year_descriptives.csv", index=False)

    estimates = []
    for control in ("all_outside", "manhattan_north", "outer_boroughs"):
        sample = _period_sample(data, stations, PRE_START, POLICY_START, FIRST_YEAR_END, control)
        estimates.append(_fit_did(sample, control))
    pd.DataFrame(estimates).to_csv(run_dir / "did_sensitivity.csv", index=False)

    event_sample = _period_sample(data, stations, EVENT_START, POLICY_START, FIRST_YEAR_END, "all_outside")
    event_study = _fit_event_study(event_sample)
    event_study.to_csv(run_dir / "quarterly_event_study.csv", index=False)
    _write_figures(study, event_study, run_dir)

    report = [
        "# First-year subway ridership comparison",
        "",
        "This is a relative inside/outside-zone comparison of MTA-estimated station-complex entries. It is not a stand-alone causal estimate.",
        "",
        f"Snapshot: `{manifest_path.relative_to(PROJECT_ROOT)}`",
        "",
        "See `did_sensitivity.csv` for the one-year difference-in-differences estimates and confidence intervals, `quarterly_event_study.csv` for pre-period diagnostics, and `data_quality.json` for coverage and source lineage.",
        "",
        "Interpret the estimate only after checking missing station-days, the quarterly pre-period coefficients, and sensitivity to comparison-group choice. Outside-zone stations may also be affected by the toll.",
    ]
    (run_dir / "research_note.md").write_text("\n".join(report) + "\n")
    print(f"Analysis outputs: {run_dir.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
