"""Extension: bus boardings at stops inside and outside the Congestion Relief Zone, from the frozen bus tables.

Reads a run folder written by fetch_bus.py (data/frozen_bus/<UTC time>/), the bus stop assignments it was pulled
with, and MTA Daily Ridership from the frozen phase 1 pull, and writes tables (CSV), results.json, and
bus_manifest.json to outputs/bus/ (or --out).

What the values are: the MTA's estimated boardings at each stop, from automatic passenger counters (APCs) with
imputation for buses without them, summed over all days with that weekday in a calendar month. NULL means no APC
data, not zero. The MTA says the stop totals won't match route totals or the Bus Hourly Ridership dataset and
strongly discourages using them for fare-evasion conclusions; this script draws none. Everything here is
descriptive: it shows where boardings changed, not what the toll caused.

Method:
- A window's daily average is its boardings divided by its number of days (of the weekdays in the filter). The
  data are monthly, so windows are whole months. Calendar 2025 includes January 1 to 4, before the toll; the
  feb_dec window leaves January out.
- Groups come from the stop assignments: inside the zone; Manhattan outside the zone; the other four boroughs;
  stops in no NTA polygon; and stops not in the assignments. "Outside" is every stop not inside.
- Hour filters use the hour tables: inside from hour_inside, outside as hour_all minus hour_inside.
- The Queens bus network redesign (June 29 and August 31, 2025) changed Queens routes and stops within the first
  toll year, so every comparison is also given with Queens left out of the comparison group, and route-level
  changes for Queens routes are flagged.
- The share of rows with a value (APC coverage) is reported by group and year, since a change in coverage moves the
  totals.
- Holidays stay in their weekday's totals. No adjustment is made.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from common import FROZEN_DIR, OUTPUT_DIR, WORKSPACE, sha256, write_json

FROZEN_BUS_DIR = WORKSPACE / "data" / "frozen_bus"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAYS = DAYS[:5]
KINDS = ["control", "hour_all", "stop", "route_all", "hour_inside", "route_inside"]
VALUE, COUNT, NONNULL = "boardings", "source_rows", "rows_with_value"
OTHER_BOROUGHS = ["Bronx", "Brooklyn", "Queens", "Staten Island"]
GROUPS = ["all_stops", "inside", "outside", "manhattan_outside", "other_boroughs", "other_boroughs_without_queens",
          "no_borough", "not_in_assignments"]
GROUP_LABELS = {
    "all_stops": "All stops",
    "inside": "Inside the zone",
    "outside": "Outside the zone (every stop not inside)",
    "manhattan_outside": "Manhattan outside the zone",
    "other_boroughs": "Bronx, Brooklyn, Queens, and Staten Island",
    "other_boroughs_without_queens": "Bronx, Brooklyn, and Staten Island",
    "no_borough": "Stops in no NTA polygon",
    "not_in_assignments": "Stops not in the stop assignments",
}
# (first month, last month) within a year, inclusive.
WINDOWS = {"calendar_year": (1, 12), "feb_dec": (2, 12), "jan_oct": (1, 10)}
FILTERS = {
    "all_days": (DAYS, range(24)),
    "weekday_5_to_10am": (WEEKDAYS, range(5, 10)),
    "weekend_9am_to_9pm": (["Saturday", "Sunday"], range(9, 21)),
}
# (window, before year, after year): the first toll year, and the second toll year so far (data end in October).
COMPARISONS = [("calendar_year", 2024, 2025), ("feb_dec", 2024, 2025), ("jan_oct", 2024, 2025),
               ("jan_oct", 2025, 2026)]
QUEENS_REDESIGN = ["2025-06-29", "2025-08-31"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def latest_run(partial: bool = False) -> Path:
    runs = sorted(p for p in FROZEN_BUS_DIR.iterdir() if p.is_dir() and
                  ((p / "manifest.json").is_file() or (partial and (p / "run_settings.json").is_file())))
    if not runs:
        raise FileNotFoundError(f"No bus run in {FROZEN_BUS_DIR}")
    return runs[-1]


def load_run(run_dir: Path, partial: bool = False) -> tuple[dict[str, pd.DataFrame], dict, dict]:
    """Read every monthly table of a run, checking each file's checksum. A partial run (no manifest) needs partial."""
    settings = json.loads((run_dir / "run_settings.json").read_text())
    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        chunks = json.loads(manifest_path.read_text())["monthly_chunks"]
        complete = True
    elif partial:
        chunks = [json.loads(p.read_text()) for p in sorted((run_dir / "chunks").glob("*.json"))]
        complete = False
    else:
        raise FileNotFoundError(f"{run_dir} has no manifest (unfinished run); pass --partial for a development run")
    frames: dict[str, list[pd.DataFrame]] = {kind: [] for kind in KINDS}
    for chunk in chunks:
        for kind in KINDS:
            item = chunk["files"][kind]
            path = run_dir / item["path"]
            if sha256(path) != item["sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")
            frames[kind].append(pd.read_csv(path, dtype={"stop_id": str, "route_id": str, "trip_type": str,
                                                          "hour": str, "month": str}))
    tables = {}
    for kind, parts in frames.items():
        frame = pd.concat(parts, ignore_index=True)
        frame[VALUE] = frame[VALUE].fillna(0.0)
        frame["year"] = frame["month"].str[:4].astype(int)
        if "hour" in frame:
            frame["hour"] = frame["hour"].astype(int)
        tables[kind] = frame
    provenance = {"bus_run": str(run_dir.relative_to(WORKSPACE)) if run_dir.is_relative_to(WORKSPACE)
                  else str(run_dir), "bus_run_complete": complete, "months": [c["month"] for c in chunks],
                  "manifest_sha256": sha256(manifest_path) if complete else None}
    return tables, settings, provenance


def day_counts(months: list[str]) -> pd.DataFrame:
    """Number of days of each weekday in each month (labels YYYY-MM)."""
    parts = []
    for label in months:
        start = pd.Timestamp(f"{label}-01")
        days = pd.date_range(start, start + pd.offsets.MonthEnd(0), freq="D")
        parts.append(pd.DataFrame({"month": label, "weekday": days.day_name()}))
    return pd.concat(parts).groupby(["month", "weekday"]).size().rename("days").reset_index()


def stop_groups(assignments: pd.DataFrame) -> pd.DataFrame:
    """One row per assigned stop with its zone, borough, NTA, and comparison group."""
    frame = assignments[["stop_id", "zone", "borough", "nta2020", "ntaname", "review_flag"]].copy()
    frame["borough"] = frame["borough"].fillna("")
    frame["nta2020"] = frame["nta2020"].fillna("")
    group = pd.Series("no_borough", index=frame.index)
    group[frame["borough"].isin(OTHER_BOROUGHS)] = "other_boroughs"
    group[frame["borough"] == "Manhattan"] = "manhattan_outside"
    group[frame["zone"] == "inside"] = "inside"
    frame["group"] = group
    return frame


def stop_totals(stop: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """The stop table with each stop's group (stops not in the assignments get not_in_assignments)."""
    merged = stop.merge(groups, on="stop_id", how="left")
    merged["group"] = merged["group"].fillna("not_in_assignments")
    merged["borough"] = merged["borough"].fillna("")
    return merged


def group_month(stops: pd.DataFrame) -> pd.DataFrame:
    """Boardings, rows, and rows with a value by month, weekday, and group, with the combined groups added."""
    base = stops.groupby(["month", "weekday", "group"])[[VALUE, COUNT, NONNULL]].sum()
    wide = base.unstack("group", fill_value=0)
    out = {}
    for measure in (VALUE, COUNT, NONNULL):
        frame = wide[measure].reindex(columns=GROUPS, fill_value=0).copy()
        frame.columns.name = "group"
        frame["all_stops"] = wide[measure].sum(axis=1)
        frame["outside"] = frame["all_stops"] - frame["inside"]
        queens = stops[stops["borough"] == "Queens"].groupby(["month", "weekday"])[measure].sum()
        frame["other_boroughs_without_queens"] = frame["other_boroughs"] - queens.reindex(frame.index, fill_value=0)
        out[measure] = frame
    return pd.concat(out, names=["measure"]).stack().rename("value").reset_index()


def check_inside(tables: dict[str, pd.DataFrame], stops: pd.DataFrame) -> None:
    """The inside hour table must add up to the stop table at inside stops, and the stop table to the control."""
    keys = ["month", "weekday"]
    control = tables["control"].set_index(keys)[VALUE]
    from_stops = stops.groupby(keys)[VALUE].sum()
    inside_stops = stops[stops["group"] == "inside"].groupby(keys)[VALUE].sum()
    inside_hours = tables["hour_inside"].groupby(keys)[VALUE].sum()
    for name, (a, b) in {"stop table vs control": (from_stops, control),
                         "inside hours vs inside stops": (inside_hours, inside_stops)}.items():
        a, b = a.align(b, fill_value=0.0)
        if (a - b).abs().max() > 0.01:
            raise ValueError(f"{name}: largest difference {(a - b).abs().max()}")


def _window_months(window: str, year: int) -> list[str]:
    first, last = WINDOWS[window]
    return [f"{year}-{m:02d}" for m in range(first, last + 1)]


def window_values(tables: dict[str, pd.DataFrame], groups_by_month: pd.DataFrame, days: pd.DataFrame,
                  window: str, year: int, filter_name: str) -> dict | None:
    """Daily-average boardings for each group in one window, year, and filter. None if any month is missing."""
    months = _window_months(window, year)
    have = set(tables["control"]["month"])
    if not set(months) <= have:
        return None
    weekdays, hours = FILTERS[filter_name]
    n_days = int(days[days["month"].isin(months) & days["weekday"].isin(weekdays)]["days"].sum())
    out = {"days": n_days}
    if filter_name == "all_days":
        values = groups_by_month[(groups_by_month["measure"] == VALUE) & groups_by_month["month"].isin(months)]
        totals = values.groupby("group")["value"].sum()
        for group in GROUPS:
            out[group] = float(totals.get(group, 0.0)) / n_days
        return out
    def hour_sum(frame):
        rows = frame[frame["month"].isin(months) & frame["weekday"].isin(weekdays) & frame["hour"].isin(hours)]
        return float(rows[VALUE].sum())
    all_stops, inside = hour_sum(tables["hour_all"]), hour_sum(tables["hour_inside"])
    out.update({"all_stops": all_stops / n_days, "inside": inside / n_days, "outside": (all_stops - inside) / n_days})
    return out


def changes(tables, groups_by_month, days) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Percent change in daily-average boardings for each comparison, filter, and group, and inside relative to
    each comparison group."""
    rows = []
    for window, before, after in COMPARISONS:
        for filter_name in FILTERS:
            a = window_values(tables, groups_by_month, days, window, before, filter_name)
            b = window_values(tables, groups_by_month, days, window, after, filter_name)
            if a is None or b is None:
                continue
            for group in [g for g in GROUPS if g in a and g in b]:
                rows.append({"window": window, "before_year": before, "after_year": after, "filter": filter_name,
                             "group": group, "label": GROUP_LABELS[group], "days_before": a["days"],
                             "days_after": b["days"], "daily_before": a[group], "daily_after": b[group],
                             "change": b[group] / a[group] - 1 if a[group] else float("nan")})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, pd.DataFrame()
    relative = []
    for (window, before, after, filter_name), part in frame.groupby(["window", "before_year", "after_year",
                                                                     "filter"], sort=False):
        change = part.set_index("group")["change"]
        for base in ("outside", "other_boroughs", "other_boroughs_without_queens", "manhattan_outside"):
            if base in change and "inside" in change:
                relative.append({"window": window, "before_year": before, "after_year": after,
                                 "filter": filter_name, "relative_to": base,
                                 "inside_change": change["inside"], "base_change": change[base],
                                 "inside_relative": (1 + change["inside"]) / (1 + change[base]) - 1})
    return frame, pd.DataFrame(relative)


def coverage(groups_by_month: pd.DataFrame) -> pd.DataFrame:
    """Share of source rows with a value (APC coverage), by group and year."""
    wide = groups_by_month.pivot_table(index=["month", "group"], columns="measure", values="value",
                                       aggfunc="sum").reset_index()
    wide["year"] = wide["month"].str[:4].astype(int)
    out = wide.groupby(["group", "year"])[[COUNT, NONNULL]].sum().astype("int64")
    out["share_with_value"] = out[NONNULL] / out[COUNT]
    return out.reset_index()


def monthly_table(groups_by_month: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    """Daily-average boardings by month and group (all days)."""
    values = groups_by_month[groups_by_month["measure"] == VALUE].groupby(["month", "group"])["value"].sum()
    n_days = days.groupby("month")["days"].sum()
    frame = values.unstack("group").reindex(columns=GROUPS)
    frame = frame.div(n_days.reindex(frame.index), axis=0)
    frame.insert(0, "days", n_days.reindex(frame.index))
    return frame.reset_index()


def daily_ridership_reconciliation(tables: dict[str, pd.DataFrame], daily_path: Path) -> pd.DataFrame:
    """APC boardings vs. MTA Daily Ridership `Bus` by month. The ratio is reported, not interpreted."""
    daily = pd.read_csv(daily_path)
    daily = daily[daily["mode"] == "Bus"].copy()
    daily["month"] = daily["date"].str[:7]
    by_month = daily.groupby("month").agg(daily_ridership=("count", "sum"), days_reported=("count", "size"))
    apc = tables["control"].groupby("month")[VALUE].sum().rename("apc_boardings")
    frame = by_month.join(apc, how="inner")
    frame["days_in_month"] = [pd.Timestamp(f"{m}-01").days_in_month for m in frame.index]
    frame["ratio"] = frame["apc_boardings"] / frame["daily_ridership"]
    return frame.reset_index()


def full_years(tables: dict[str, pd.DataFrame]) -> list[int]:
    months = set(tables["control"]["month"])
    return sorted({int(m[:4]) for m in months
                   if all(f"{m[:4]}-{n:02d}" in months for n in range(1, 13))})


def stop_change(stops: pd.DataFrame, days: pd.DataFrame, before: int, after: int) -> pd.DataFrame:
    """Daily-average boardings per stop in two full years (all days), with the stop's zone, borough, and NTA."""
    n_days = {year: int(days[days["month"].str[:4] == str(year)]["days"].sum()) for year in (before, after)}
    part = stops[stops["year"].isin([before, after])]
    totals = part.groupby(["stop_id", "year"])[VALUE].sum().unstack("year", fill_value=0.0)
    totals = totals.reindex(columns=[before, after], fill_value=0.0)
    info = part.drop_duplicates("stop_id").set_index("stop_id")[["group", "borough", "nta2020", "ntaname",
                                                                 "zone", "review_flag"]]
    out = info.join(totals)
    out[f"daily_{before}"] = out.pop(before) / n_days[before]
    out[f"daily_{after}"] = out.pop(after) / n_days[after]
    out["change"] = out[f"daily_{after}"] / out[f"daily_{before}"] - 1
    return out.reset_index()


def nta_change(per_stop: pd.DataFrame, before: int, after: int) -> pd.DataFrame:
    """Per-stop daily averages summed by NTA (stops in no NTA polygon or not assigned are left out)."""
    part = per_stop[per_stop["nta2020"].fillna("") != ""]
    out = part.groupby(["nta2020", "ntaname", "borough"]).agg(
        stops=("stop_id", "size"), inside_stops=("zone", lambda z: int((z == "inside").sum())),
        **{f"daily_{before}": (f"daily_{before}", "sum"), f"daily_{after}": (f"daily_{after}", "sum")})
    out["change"] = out[f"daily_{after}"] / out[f"daily_{before}"] - 1
    return out.reset_index()


def route_change(tables: dict[str, pd.DataFrame], days: pd.DataFrame, before: int, after: int) -> pd.DataFrame:
    """Daily-average boardings per route and trip type in two full years: all stops and inside stops."""
    n_days = {year: int(days[days["month"].str[:4] == str(year)]["days"].sum()) for year in (before, after)}
    keys = ["route_id", "trip_type"]
    parts = {}
    for kind, name in (("route_all", "all"), ("route_inside", "inside")):
        frame = tables[kind]
        frame = frame[frame["year"].isin([before, after])]
        totals = frame.groupby(keys + ["year"])[VALUE].sum().unstack("year", fill_value=0.0)
        totals = totals.reindex(columns=[before, after], fill_value=0.0)
        for year in (before, after):
            parts[f"{name}_daily_{year}"] = totals[year] / n_days[year]
    out = pd.DataFrame(parts).fillna(0.0)
    out["all_change"] = out[f"all_daily_{after}"] / out[f"all_daily_{before}"] - 1
    out["inside_change"] = out[f"inside_daily_{after}"] / out[f"inside_daily_{before}"] - 1
    out = out.reset_index()
    out["queens_route"] = out["route_id"].str.startswith("Q")
    out["serves_zone"] = (out[f"inside_daily_{before}"] > 0) | (out[f"inside_daily_{after}"] > 0)
    return out.sort_values(f"inside_daily_{before}", ascending=False)


def trip_type_change(tables: dict[str, pd.DataFrame], days: pd.DataFrame, before: int, after: int) -> pd.DataFrame:
    """Daily-average boardings by trip type (local, limited, select, express), all stops and inside stops."""
    routes = route_change(tables, days, before, after)
    cols = [f"all_daily_{before}", f"all_daily_{after}", f"inside_daily_{before}", f"inside_daily_{after}"]
    out = routes.groupby("trip_type")[cols].sum()
    out["all_change"] = out[cols[1]] / out[cols[0]] - 1
    out["inside_change"] = out[cols[3]] / out[cols[2]] - 1
    return out.reset_index()


def hourly_profile(tables: dict[str, pd.DataFrame], days: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Daily-average boardings by year, weekday or weekend, and hour, inside and outside (full years only)."""
    rows = []
    for year in years:
        months = _window_months("calendar_year", year)
        for day_type, weekdays in (("weekday", WEEKDAYS), ("weekend", ["Saturday", "Sunday"])):
            n_days = int(days[days["month"].isin(months) & days["weekday"].isin(weekdays)]["days"].sum())
            sums = {}
            for kind in ("hour_all", "hour_inside"):
                frame = tables[kind]
                part = frame[frame["month"].isin(months) & frame["weekday"].isin(weekdays)]
                sums[kind] = part.groupby("hour")[VALUE].sum().reindex(range(24), fill_value=0.0)
            for hour in range(24):
                inside = sums["hour_inside"][hour] / n_days
                rows.append({"year": year, "day_type": day_type, "hour": hour, "days": n_days, "inside": inside,
                             "outside": sums["hour_all"][hour] / n_days - inside})
    return pd.DataFrame(rows)


def build(run_dir: Path, partial: bool, out: Path, charts: bool = True) -> dict:
    tables, settings, provenance = load_run(run_dir, partial)
    assignments_path = WORKSPACE / settings["assignments"]["path"]
    if sha256(assignments_path) != settings["assignments"]["sha256"]:
        raise ValueError(f"{assignments_path} changed since the bus pull")
    assignments = pd.read_csv(assignments_path, dtype={"stop_id": str, "nta2020": str})
    groups = stop_groups(assignments)
    inside_ids = sorted(groups.loc[groups["zone"] == "inside", "stop_id"])
    if inside_ids != settings["inside_stop_ids"]:
        raise ValueError("Inside stops differ from the pull's run settings")
    stops = stop_totals(tables["stop"], groups)
    check_inside(tables, stops)
    days = day_counts(sorted(set(tables["control"]["month"])))
    by_group = group_month(stops)
    change_frame, relative = changes(tables, by_group, days)
    years = full_years(tables)

    out.mkdir(parents=True, exist_ok=True)
    written = {}

    def save(name: str, frame: pd.DataFrame) -> None:
        path = out / name
        frame.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
        written[name] = sha256(path)

    save("bus_changes.csv", change_frame)
    save("bus_relative_changes.csv", relative)
    save("bus_monthly.csv", monthly_table(by_group, days))
    save("bus_coverage.csv", coverage(by_group))
    frozen_runs = sorted(p for p in FROZEN_DIR.iterdir() if (p / "manifest.json").is_file())
    daily_path = frozen_runs[-1] / "raw" / "mta_daily_ridership.csv.gz"
    reconciliation = daily_ridership_reconciliation(tables, daily_path)
    save("bus_daily_ridership_reconciliation.csv", reconciliation)
    by_year = reconciliation.assign(year=reconciliation["month"].str[:4]).groupby("year")[
        ["apc_boardings", "daily_ridership"]].sum()
    results = {"generated_at_utc": _now(), "provenance": provenance, "full_years": years,
               "unassigned_stops": int(stops.loc[stops["group"] == "not_in_assignments", "stop_id"].nunique()),
               "queens_redesign": QUEENS_REDESIGN,
               "daily_ridership_ratio": {
                   "note": "APC boardings / MTA Daily Ridership Bus. The MTA says not to compare the two directly; "
                           "the ratio is reported because it moves, which limits comparisons of levels over time.",
                   "monthly_min": float(reconciliation["ratio"].min()),
                   "monthly_max": float(reconciliation["ratio"].max()),
                   "by_year": (by_year["apc_boardings"] / by_year["daily_ridership"]).round(6).to_dict()}}
    if {2024, 2025} <= set(years):
        per_stop = stop_change(stops, days, 2024, 2025)
        save("bus_stop_change.csv", per_stop)
        save("bus_nta_change.csv", nta_change(per_stop, 2024, 2025))
        save("bus_route_change.csv", route_change(tables, days, 2024, 2025))
        save("bus_trip_type_change.csv", trip_type_change(tables, days, 2024, 2025))
        save("bus_hourly_profile.csv", hourly_profile(tables, days, [2024, 2025]))
    results["relative_changes"] = relative.to_dict(orient="records") if not relative.empty else []
    write_json(out / "results.json", results)
    written["results.json"] = sha256(out / "results.json")
    if charts:
        import charts_bus
        for name in charts_bus.draw_all(out, tables, by_group, days):
            written[name] = sha256(out / name)
    write_json(out / "bus_manifest.json", {
        "generated_at_utc": _now(), "provenance": provenance,
        "inputs_sha256": {"assignments": sha256(assignments_path), "daily_ridership": sha256(daily_path)},
        "outputs_sha256": written})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="Bus run folder (default: newest finished run).")
    parser.add_argument("--partial", action="store_true", help="Allow an unfinished run (development only).")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "bus")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()
    run_dir = (args.run or latest_run(args.partial)).resolve()
    results = build(run_dir, args.partial, args.out, charts=not args.no_charts)
    print(json.dumps({k: v for k, v in results.items() if k != "relative_changes"}, indent=1))


if __name__ == "__main__":
    main()
