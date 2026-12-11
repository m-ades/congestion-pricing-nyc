"""Extension: subway trips into, out of, and within the Congestion Relief Zone, from the frozen OD tables.

Reads run folders written by fetch_od.py (data/frozen_od/<UTC time>/), the phase 1 station assignments, and the
phase 1 station-day panel, and writes tables (CSV), results.json, and od_manifest.json to outputs/od/ (or --out).
Each year comes whole from the newest finished run that holds it: 2023 to 2025 from the first pull, 2026 (January to
October, the months published so far) from a later one.

What the OD values are: the MTA's estimated trips for an origin complex, destination complex, and hour, averaged
over the days with that day of week in a calendar month. Destinations are inferred from the same card's next
swipe or tap, and each origin's trips are scaled up to its full ridership. Everything here is descriptive: it shows
where trips went, not what the toll caused.

Method:
- Every average is weighted by the number of days with that day of week in the window, so a window average is
  trips per calendar day. A window starting January 5 weights January by its days from the 5th on, but the January
  averages themselves include January 1 to 4. In 2025 those are the four days before the toll; the public tables
  can't separate them.
- Flow classes come from the origin side (all trips by origin, and trips to inside complexes by origin) and are
  checked against the destination side; the run stops if the two disagree.
- Holidays stay in the averages of their day of week, as published. No adjustment is made.
- The second toll year so far (2026) is compared on January 5 to October 31 with the same days of 2025, beside the
  same comparison of 2025 with 2024, so the two toll years are read on matching months.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from common import OUTPUT_DIR, WORKSPACE, sha256, write_json

FROZEN_OD_DIR = WORKSPACE / "data" / "frozen_od"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAYS = DAYS[:5]
KEYS = ["year", "month", "day_of_week", "hour_of_day"]
VALUE = "sum_avg_ridership"
ORIGIN = "origin_station_complex_id"
DESTINATION = "destination_station_complex_id"
KIND_FILES = ["origin_all", "origin_to_inside", "dest_from_inside", "dest_all"]
CLASSES = ["all_trips", "ending_inside", "inside_to_inside", "outside_to_inside", "manhattan_outside_to_inside",
           "other_boroughs_to_inside", "inside_to_outside", "outside_to_outside"]
CLASS_LABELS = {
    "all_trips": "All trips",
    "ending_inside": "Trips ending inside the zone, from any origin",
    "inside_to_inside": "Inside to inside",
    "outside_to_inside": "Outside to inside",
    "manhattan_outside_to_inside": "Manhattan outside the zone to inside",
    "other_boroughs_to_inside": "Other boroughs to inside",
    "inside_to_outside": "Inside to outside",
    "outside_to_outside": "Outside to outside",
}
# Windows within one calendar year. jan5_sep30 is the MTA report's window, calendar_year is PCAC's.
WINDOWS = {
    "jan5_sep30": lambda year: (date(year, 1, 5), date(year, 9, 30)),
    "jan5_oct31": lambda year: (date(year, 1, 5), date(year, 10, 31)),
    "jan5_dec31": lambda year: (date(year, 1, 5), date(year, 12, 31)),
    "calendar_year": lambda year: (date(year, 1, 1), date(year, 12, 31)),
}
# (days of week, hours). The hourly data can't cut the AM peak at 9:30, so hour 9 (9:00 to 9:59) is included.
FILTERS = {
    "all_days": (DAYS, range(24)),
    "weekday_5_to_10am": (WEEKDAYS, range(5, 10)),
    "weekend_9am_to_9pm": (["Saturday", "Sunday"], range(9, 21)),
}
BENCHMARKS = [
    {"source": "MTA, Congestion Relief Zone Tolling First Evaluation Report (January 2026), Table 4-3",
     "published": 0.09, "published_text": "+9% average daily subway trips into the CRZ",
     "published_period": "January 5 to September 30, 2025 vs. the same days of 2024", "window": "jan5_sep30",
     "filter": "all_days", "from_year": 2024, "to_year": 2025,
     "note": "The report's level (about 90,000 to 130,000 trips a day, Figure 4-2) can't be reproduced from the "
             "public tables with any definition tried; only percent changes are compared."},
    {"source": "MTA, same report, Table 4-3", "published": 0.02, "published_text": "+2%",
     "published_period": "January 5 to September 30, 2024 vs. 2023", "window": "jan5_sep30", "filter": "all_days",
     "from_year": 2023, "to_year": 2024, "note": "Before the toll."},
    {"source": "PCAC, Ridership Returns", "published": 0.071, "published_text": "+7.1% (20,182,143 more rides)",
     "published_period": "2025 vs. 2024 (calendar years, as far as the page says)", "window": "calendar_year",
     "filter": "all_days", "from_year": 2024, "to_year": 2025, "published_increase": 20_182_143,
     "increase_unit": "rides a year",
     "note": "Destinations in the CRZ, origins outside it. Calendar 2025 includes January 1 to 4, before the toll."},
    {"source": "PCAC, same report", "published": 0.07, "published_text": "+7% (40,589 more a day)",
     "published_period": "2025 vs. 2024", "window": "calendar_year", "filter": "weekday_5_to_10am",
     "from_year": 2024, "to_year": 2025, "published_increase": 40_589, "increase_unit": "rides a weekday",
     "note": "PCAC's AM peak is 5:00 to 9:30 AM; this project's is 5:00 to 9:59 AM (hourly data). The page also "
             "labels this change 7.1% in one place."},
    {"source": "PCAC, same report", "published": 0.075, "published_text": "+7.5% (60,035 more a weekend day)",
     "published_period": "2025 vs. 2024", "window": "calendar_year", "filter": "weekend_9am_to_9pm",
     "from_year": 2024, "to_year": 2025, "published_increase": 60_035, "increase_unit": "rides a weekend day",
     "note": "PCAC averages Saturday and Sunday together; the percent change doesn't depend on that."},
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def latest_runs(partial: bool = False, folder: Path | None = None) -> list[Path]:
    """The newest finished run for each year (oldest run first). A run that adds no new year isn't used."""
    folder = folder or FROZEN_OD_DIR
    runs = sorted((p for p in folder.iterdir() if p.is_dir() and
                   ((p / "manifest.json").is_file() or (partial and (p / "run_settings.json").is_file()))),
                  reverse=True)
    if not runs:
        raise FileNotFoundError(f"No OD run in {folder}")
    chosen, covered = [], set()
    for run in runs:
        years = set(json.loads((run / "run_settings.json").read_text())["years"]) - covered
        if years:
            chosen.append(run)
            covered |= years
    return sorted(chosen)


def comparison_label(after_year: int) -> str:
    if after_year < 2025:
        return "before the toll"
    return {2025: "first toll year", 2026: "second toll year"}.get(after_year, f"toll year {after_year - 2024}")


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
    frames: dict[str, list[pd.DataFrame]] = {kind: [] for kind in KIND_FILES}
    for chunk in chunks:
        for kind in KIND_FILES:
            item = chunk["files"][kind]
            path = run_dir / item["path"]
            if sha256(path) != item["sha256"]:
                raise ValueError(f"Checksum mismatch: {path}")
            frames[kind].append(pd.read_csv(path))
    tables = {kind: pd.concat(parts, ignore_index=True) for kind, parts in frames.items()}
    provenance = {"od_run": str(run_dir.relative_to(WORKSPACE)) if run_dir.is_relative_to(WORKSPACE) else str(run_dir),
                  "od_run_complete": complete, "months": [c["month"] for c in chunks],
                  "manifest_sha256": sha256(manifest_path) if complete else None}
    return tables, settings, provenance


def load_runs(run_dirs: list[Path], partial: bool = False) -> tuple[dict[str, pd.DataFrame], dict, dict]:
    """Combine runs: each year comes from the newest run (latest folder name) that holds it. The runs must share the
    station assignments and inside complexes."""
    parts: dict[str, list[pd.DataFrame]] = {kind: [] for kind in KIND_FILES}
    runs, covered, settings = [], set(), None
    for run_dir in sorted(run_dirs, reverse=True):
        tables, run_settings, provenance = load_run(run_dir, partial)
        if settings is None:
            settings = run_settings
        elif (run_settings["assignments"]["sha256"] != settings["assignments"]["sha256"]
              or run_settings["inside_complex_ids"] != settings["inside_complex_ids"]):
            raise ValueError(f"{run_dir} used different station assignments from the newer OD run")
        years = sorted(set(run_settings["years"]) - covered)
        if not years:
            continue
        covered |= set(years)
        for kind in KIND_FILES:
            parts[kind].append(tables[kind][tables[kind]["year"].isin(years)])
        runs.append({**provenance, "years": years,
                     "months": [m for m in provenance["months"] if int(m[:4]) in years]})
    if settings is None:
        raise FileNotFoundError("No OD run given")
    combined = {kind: pd.concat(frames, ignore_index=True) for kind, frames in parts.items()}
    runs.sort(key=lambda r: r["od_run"])
    provenance = {"od_runs": runs, "od_run_complete": all(r["od_run_complete"] for r in runs),
                  "months": sorted(m for r in runs for m in r["months"])}
    return combined, settings, provenance


def day_counts(start: date, end: date) -> pd.DataFrame:
    """Number of days of each day of week in each month of the inclusive window [start, end]."""
    days = pd.date_range(start, end, freq="D")
    frame = pd.DataFrame({"year": days.year, "month": days.month, "day_of_week": days.day_name()})
    return frame.groupby(["year", "month", "day_of_week"]).size().rename("days").reset_index()


def _by_group(frame: pd.DataFrame, id_col: str, groups: dict[int, str]) -> pd.DataFrame:
    group = frame[id_col].map(groups).fillna("outside_unassigned")
    return (frame.assign(group=group).groupby(KEYS + ["group"])[VALUE].sum()
            .unstack("group", fill_value=0.0))


def flow_table(tables: dict[str, pd.DataFrame], groups: dict[int, str]) -> pd.DataFrame:
    """Flow classes for each year, month, day of week, and hour, checked against the destination side.

    groups maps complex IDs to inside, outside_manhattan, or outside_other_borough. A complex missing from it is
    counted as outside (and reported by the caller).
    """
    origin_all = _by_group(tables["origin_all"], ORIGIN, groups)
    to_inside = _by_group(tables["origin_to_inside"], ORIGIN, groups).reindex(origin_all.index, fill_value=0.0)
    dest_all = _by_group(tables["dest_all"], DESTINATION, groups).reindex(origin_all.index, fill_value=0.0)
    from_inside = _by_group(tables["dest_from_inside"], DESTINATION, groups).reindex(origin_all.index,
                                                                                     fill_value=0.0)
    col = lambda frame, name: frame[name] if name in frame else 0.0
    outside = lambda frame: frame.drop(columns=["inside"], errors="ignore").sum(axis=1)
    flows = pd.DataFrame(index=origin_all.index)
    flows["all_trips"] = origin_all.sum(axis=1)
    flows["ending_inside"] = to_inside.sum(axis=1)
    flows["inside_to_inside"] = col(to_inside, "inside")
    flows["outside_to_inside"] = outside(to_inside)
    flows["manhattan_outside_to_inside"] = col(to_inside, "outside_manhattan")
    flows["other_boroughs_to_inside"] = col(to_inside, "outside_other_borough")
    flows["inside_to_outside"] = col(origin_all, "inside") - flows["inside_to_inside"]
    flows["outside_to_outside"] = outside(origin_all) - flows["outside_to_inside"]
    checks = {"all trips (destination side)": (flows["all_trips"], dest_all.sum(axis=1)),
              "ending inside (destination side)": (flows["ending_inside"], col(dest_all, "inside")),
              "inside to inside (destination side)": (flows["inside_to_inside"], col(from_inside, "inside")),
              "inside to outside (destination side)": (flows["inside_to_outside"], outside(from_inside))}
    for name, (left, right) in checks.items():
        gap = (left - right).abs()
        if (gap > 1e-6 * right.abs().clip(lower=1.0)).any():
            raise ValueError(f"Origin and destination sides disagree: {name}, largest gap {gap.max()}")
    return flows[CLASSES]


def window_average(flows: pd.DataFrame, start: date, end: date, days_of_week=DAYS,
                   hours=range(24)) -> tuple[pd.Series, int]:
    """Trips per day for each class over [start, end], on the given days of week and hours."""
    counts = day_counts(start, end)
    counts = counts[counts["day_of_week"].isin(list(days_of_week))]
    # A slice is missing only if it has no rows at all; a slice with no trips in the chosen hours counts as zero.
    slices = flows.index.droplevel("hour_of_day").unique()
    hourly = flows[flows.index.get_level_values("hour_of_day").isin(list(hours))]
    daily = (hourly.groupby(level=["year", "month", "day_of_week"]).sum()
             .reindex(slices, fill_value=0.0).reset_index())
    merged = counts.merge(daily, on=["year", "month", "day_of_week"], how="left", indicator=True)
    missing = merged[merged["_merge"] != "both"]
    if len(missing):
        months = sorted({f"{y}-{m:02d}" for y, m in zip(missing["year"], missing["month"])})
        raise LookupError(f"No OD data for {', '.join(months)}")
    total_days = int(counts["days"].sum())
    return merged[CLASSES].mul(merged["days"], axis=0).sum() / total_days, total_days


def window_table(flows: pd.DataFrame, years: list[int]) -> tuple[pd.DataFrame, list[str]]:
    rows, skipped = [], []
    for window, bounds in WINDOWS.items():
        for name, (days_of_week, hours) in FILTERS.items():
            for year in years:
                start, end = bounds(year)
                try:
                    average, days = window_average(flows, start, end, days_of_week, hours)
                except LookupError as exc:
                    skipped.append(f"{window} {name} {year}: {exc}")
                    continue
                for cls, value in average.items():
                    rows.append({"window": window, "filter": name, "year": year, "start": start.isoformat(),
                                 "end": end.isoformat(), "days": days, "class": cls, "trips_per_day": value})
    return pd.DataFrame(rows), skipped


CHANGE_COLUMNS = ["window", "filter", "class", "from_year", "to_year", "comparison", "trips_per_day_from",
                  "trips_per_day_to", "change", "increase_per_day", "increase_in_window",
                  "change_relative_to_outside_to_outside"]


def changes(windows: pd.DataFrame) -> pd.DataFrame:
    """Year-over-year changes for each window, filter, and class, also relative to outside-to-outside trips."""
    rows = []
    if windows.empty:
        return pd.DataFrame(rows, columns=CHANGE_COLUMNS)
    wide = windows.pivot_table(index=["window", "filter", "class"], columns="year", values="trips_per_day")
    days = windows.drop_duplicates(["window", "filter", "year"]).set_index(["window", "filter", "year"])["days"]
    for (window, name, cls), values in wide.iterrows():
        years = sorted(y for y in values.index if pd.notna(values[y]))
        for before, after in zip(years, years[1:]):
            reference = wide.loc[(window, name, "outside_to_outside")]
            ratio = values[after] / values[before]
            rows.append({
                "window": window, "filter": name, "class": cls, "from_year": before, "to_year": after,
                "comparison": comparison_label(after),
                "trips_per_day_from": values[before], "trips_per_day_to": values[after],
                "change": ratio - 1, "increase_per_day": values[after] - values[before],
                "increase_in_window": values[after] * days[(window, name, after)]
                                      - values[before] * days[(window, name, before)],
                "change_relative_to_outside_to_outside": ratio / (reference[after] / reference[before]) - 1,
            })
    return pd.DataFrame(rows, columns=CHANGE_COLUMNS)


def benchmark_table(change_rows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in BENCHMARKS:
        for cls in ("outside_to_inside", "ending_inside"):
            match = change_rows[(change_rows["window"] == item["window"]) & (change_rows["filter"] == item["filter"])
                                & (change_rows["class"] == cls) & (change_rows["from_year"] == item["from_year"])
                                & (change_rows["to_year"] == item["to_year"])]
            row = {key: item.get(key) for key in ("source", "published_text", "published", "published_period",
                                                  "window", "filter", "from_year", "to_year",
                                                  "published_increase", "increase_unit", "note")}
            row["class"] = cls
            if len(match):
                found = match.iloc[0]
                row["this_project"] = found["change"]
                row["gap_points"] = 100 * (found["change"] - item["published"])
                row["this_project_increase"] = (found["increase_in_window"] if item.get("increase_unit") ==
                                                "rides a year" else found["increase_per_day"])
            rows.append(row)
    return pd.DataFrame(rows)


def monthly_table(flows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (year, month), _ in flows.groupby(level=["year", "month"]):
        start = date(year, month, 1)
        end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).date()
        average, days = window_average(flows, start, end)
        weekday, _ = window_average(flows, start, end, WEEKDAYS)
        rows.append({"year": year, "month": month, "days": days,
                     **{cls: average[cls] for cls in CLASSES},
                     **{f"{cls}_weekday": weekday[cls] for cls in ("ending_inside", "outside_to_inside")}})
    return pd.DataFrame(rows)


def hourly_profile(flows: pd.DataFrame, years: list[int], window: str = "jan5_dec31") -> pd.DataFrame:
    """Trips per day at each hour, weekdays and weekends, for each class and year, with year-over-year changes."""
    rows = []
    for year in years:
        start, end = WINDOWS[window](year)
        for day_type, days_of_week in (("weekday", WEEKDAYS), ("weekend", ["Saturday", "Sunday"])):
            for hour in range(24):
                average, _ = window_average(flows, start, end, days_of_week, [hour])
                rows.extend({"day_type": day_type, "hour_of_day": hour, "class": cls, "year": year,
                             "trips_per_day": value} for cls, value in average.items())
    wide = pd.DataFrame(rows).pivot_table(index=["day_type", "hour_of_day", "class"], columns="year",
                                          values="trips_per_day")
    wide.columns = [f"trips_{year}" for year in wide.columns]
    for before, after in zip(years, years[1:]):
        wide[f"change_{before}_{after}"] = wide[f"trips_{after}"] / wide[f"trips_{before}"] - 1
    wide = wide.reset_index()
    wide.insert(0, "window", window)
    return wide


def _per_complex(frame: pd.DataFrame, id_col: str, start: date, end: date) -> pd.Series:
    """Trips per day by complex over [start, end]. A complex with no row for a slice had no trips in it."""
    counts = day_counts(start, end)
    merged = frame.merge(counts, on=["year", "month", "day_of_week"])
    return (merged[VALUE] * merged["days"]).groupby(merged[id_col]).sum() / counts["days"].sum()


def complex_changes(tables: dict[str, pd.DataFrame], groups: dict[int, str], years: list[int],
                    window: str = "jan5_dec31") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per origin complex: trips per day to the zone and in all; per destination complex: from the zone and in all."""
    out = {}
    for side, id_col, zone_kind, all_kind, zone_name in (
            ("origin", ORIGIN, "origin_to_inside", "origin_all", "to_inside"),
            ("destination", DESTINATION, "dest_from_inside", "dest_all", "from_inside")):
        parts = []
        for year in years:
            start, end = WINDOWS[window](year)
            parts.append(pd.DataFrame({f"{zone_name}_{year}": _per_complex(tables[zone_kind], id_col, start, end),
                                       f"all_{year}": _per_complex(tables[all_kind], id_col, start, end)}))
        frame = pd.concat(parts, axis=1).fillna(0.0)
        for before, after in zip(years, years[1:]):
            for measure in (zone_name, "all"):
                old, new = frame[f"{measure}_{before}"], frame[f"{measure}_{after}"]
                frame[f"{measure}_change_{before}_{after}"] = (new / old.where(old > 0)) - 1
                frame[f"{measure}_increase_{before}_{after}"] = new - old
        frame.index.name = "station_complex_id"
        frame.insert(0, "group", frame.index.map(groups).fillna("outside_unassigned"))
        frame.insert(1, "window", window)
        out[side] = frame.reset_index()
    return out["origin"], out["destination"]


def hour_of_week(tables: dict[str, pd.DataFrame], year: int) -> pd.DataFrame:
    """Average trips at each day of week and hour in one year, by complex, as origin and as destination."""
    counts = day_counts(date(year, 1, 1), date(year, 12, 31))
    per_day = counts.groupby("day_of_week")["days"].sum()
    parts = []
    for kind, id_col, name in (("origin_all", ORIGIN, "origin_trips"), ("dest_all", DESTINATION,
                                                                       "destination_trips")):
        frame = tables[kind][tables[kind]["year"] == year].merge(counts, on=["year", "month", "day_of_week"])
        total = (frame[VALUE] * frame["days"]).groupby([frame[id_col], frame["day_of_week"],
                                                         frame["hour_of_day"]]).sum()
        total.index.names = ["station_complex_id", "day_of_week", "hour_of_day"]
        parts.append((total / total.index.get_level_values("day_of_week").map(per_day).to_numpy()).rename(name))
    profile = pd.concat(parts, axis=1)
    ids = sorted(profile.index.get_level_values(0).unique())
    full = pd.MultiIndex.from_product([ids, DAYS, range(24)], names=profile.index.names)
    profile = profile.reindex(full, fill_value=0.0).reset_index()
    profile.insert(0, "year", year)
    return profile


def entries_reconciliation(origin_all: pd.DataFrame, station_day: pd.DataFrame,
                           groups: dict[int, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly OD origin trips vs. phase 1 entries, for complex-months with entries on every calendar day."""
    years = sorted(origin_all["year"].unique())
    counts = pd.concat([day_counts(date(y, 1, 1), date(y, 12, 31)) for y in years])
    od = origin_all.merge(counts, on=["year", "month", "day_of_week"])
    od = ((od[VALUE] * od["days"]).groupby([od["year"], od["month"], od[ORIGIN]]).sum()
          .rename("od_trips").rename_axis(["year", "month", "station_complex_id"]))
    day = pd.to_datetime(station_day["date"])
    entries = station_day.assign(year=day.dt.year, month=day.dt.month)
    months = set(zip(origin_all["year"], origin_all["month"]))
    entries = entries[[ym in months for ym in zip(entries["year"], entries["month"])]]
    entries = entries.groupby(["year", "month", "station_complex_id"]).agg(
        entries=("entries", "sum"), days_with_entries=("entries", "size"))
    merged = od.to_frame().join(entries, how="outer").reset_index()
    merged["calendar_days"] = [pd.Period(f"{y}-{m:02d}").days_in_month for y, m in zip(merged["year"],
                                                                                         merged["month"])]
    merged["complete"] = (merged["days_with_entries"] == merged["calendar_days"]) & merged["od_trips"].notna()
    merged["group"] = merged["station_complex_id"].map(groups).fillna("outside_unassigned")
    merged["zone"] = merged["group"].where(merged["group"] == "inside", "outside")
    merged["ratio"] = merged["od_trips"] / merged["entries"]
    complete = merged[merged["complete"]]
    monthly = complete.groupby(["year", "month", "zone"])[["od_trips", "entries"]].sum()
    monthly["complexes"] = complete.groupby(["year", "month", "zone"]).size()
    monthly["ratio"] = monthly["od_trips"] / monthly["entries"]
    return merged, monthly.reset_index()


# The zone each class's trips start in; the sensitivity scales a class by its origin zone's factor.
ORIGIN_ZONE = {"inside_to_inside": "inside", "inside_to_outside": "inside", "outside_to_inside": "outside",
               "manhattan_outside_to_inside": "outside", "other_boroughs_to_inside": "outside",
               "outside_to_outside": "outside"}


def entries_scale(origin_all: pd.DataFrame, station_day: pd.DataFrame, groups: dict[int, str]) -> pd.DataFrame:
    """Phase 1 entries / OD origin trips for each year, month, day of week, and origin zone (all complexes).

    Some month-weekdays of the OD tables fall short of the entries (June to August 2024, July and August 2025): the
    published averages fall short there. For the sensitivity only.
    """
    zone = origin_all[ORIGIN].map(groups).fillna("outside_unassigned")
    od = origin_all.assign(zone=zone.where(zone == "inside", "outside"))
    od = od.groupby(["year", "month", "day_of_week", "zone"])[VALUE].sum().rename("od_average").reset_index()
    years = sorted(od["year"].unique())
    counts = pd.concat([day_counts(date(y, 1, 1), date(y, 12, 31)) for y in years])
    od = od.merge(counts, on=["year", "month", "day_of_week"])
    od["od_trips"] = od["od_average"] * od["days"]
    day = pd.to_datetime(station_day["date"])
    entries = station_day.assign(year=day.dt.year, month=day.dt.month, day_of_week=day.dt.day_name())
    entries = entries[entries["year"].isin(years)]
    group = entries["station_complex_id"].map(groups).fillna("outside_unassigned")
    entries = entries.assign(zone=group.where(group == "inside", "outside"))
    entries = entries.groupby(["year", "month", "day_of_week", "zone"])["entries"].sum().reset_index()
    out = od.merge(entries, on=["year", "month", "day_of_week", "zone"], how="left")
    if out["entries"].isna().any():
        raise LookupError("Entries missing for some OD month-weekdays")
    out["factor"] = out["entries"] / out["od_trips"]
    return out


def scaled_flows(flows: pd.DataFrame, scale: pd.DataFrame) -> pd.DataFrame:
    """Flows with each class scaled by its origin zone's factor; the two sums are rebuilt from the scaled parts."""
    factors = scale.pivot_table(index=["year", "month", "day_of_week"], columns="zone", values="factor")
    keys = pd.MultiIndex.from_arrays([flows.index.get_level_values(k) for k in ("year", "month", "day_of_week")])
    out = flows.copy()
    for cls, zone in ORIGIN_ZONE.items():
        out[cls] = flows[cls].to_numpy() * factors[zone].reindex(keys).to_numpy()
    out["ending_inside"] = out["inside_to_inside"] + out["outside_to_inside"]
    out["all_trips"] = out["inside_to_inside"] + out["inside_to_outside"] + out["outside_to_inside"] + \
        out["outside_to_outside"]
    if out.isna().any().any():
        raise LookupError("A scale factor is missing for some flows")
    return out[CLASSES]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, nargs="+",
                        help="OD run folders. Default: the newest finished run for each year.")
    parser.add_argument("--partial", action="store_true",
                        help="Allow an unfinished run (development only; outputs are labeled partial).")
    parser.add_argument("--build", type=Path, default=OUTPUT_DIR / "build")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "od")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()
    run_dirs = [p.resolve() for p in (args.run or latest_runs(args.partial))]
    tables, settings, provenance = load_runs(run_dirs, args.partial)

    assignments_path = args.build / "station_assignments.csv"
    if sha256(assignments_path) != settings["assignments"]["sha256"]:
        raise ValueError(f"{assignments_path} differs from the assignments the OD run used")
    assignments = pd.read_csv(assignments_path)
    groups = dict(zip(assignments["station_complex_id"], assignments["comparison_group"]))
    if sorted(assignments.loc[assignments["zone"] == "inside", "station_complex_id"]) != \
            settings["inside_complex_ids"]:
        raise ValueError("Inside complexes differ from the OD run's settings")
    station_day_path = args.build / "station_day.csv.gz"
    station_day = pd.read_csv(station_day_path, usecols=["date", "station_complex_id", "entries"])

    flows = flow_table(tables, groups)
    years = sorted(flows.index.get_level_values("year").unique())
    windows, skipped = window_table(flows, years)
    change_rows = changes(windows)
    bench = benchmark_table(change_rows)
    monthly = monthly_table(flows)
    # Per-complex tables need every month of their window; a partial run may have only some.
    full_years = sorted(windows.loc[(windows["window"] == "jan5_dec31") & (windows["filter"] == "all_days"),
                                    "year"].unique()) if len(windows) else []
    reconciliation, reconciliation_monthly = entries_reconciliation(tables["origin_all"], station_day, groups)
    scale = entries_scale(tables["origin_all"], station_day, groups)
    scaled_windows, _ = window_table(scaled_flows(flows, scale), years)
    scaled_changes = changes(scaled_windows)
    seen = set(tables["origin_all"][ORIGIN]) | set(tables["dest_all"][DESTINATION])

    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {"od_flows_hourly.csv": flows.reset_index(), "od_monthly.csv": monthly,
               "od_window_averages.csv": windows, "od_changes.csv": change_rows, "od_benchmarks.csv": bench,
               "od_entries_reconciliation.csv": reconciliation,
               "od_entries_reconciliation_monthly.csv": reconciliation_monthly,
               "od_entries_scale.csv": scale, "od_changes_scaled_to_entries.csv": scaled_changes}
    if full_years:
        origin_change, destination_change = complex_changes(tables, groups, [int(y) for y in full_years])
        outputs["od_hourly_profile.csv"] = hourly_profile(flows, [int(y) for y in full_years])
        outputs["od_origin_change.csv"] = origin_change
        outputs["od_destination_change.csv"] = destination_change
    if (2024 in years and sorted(tables["origin_all"].loc[tables["origin_all"]["year"] == 2024, "month"].unique())
            == list(range(1, 13))):
        outputs["station_hour_of_week_2024.csv"] = hour_of_week(tables, 2024)
    for name, frame in outputs.items():
        frame.to_csv(args.out / name, index=False, lineterminator="\n")
    if not args.no_charts:
        from charts_od import draw_all
        draw_all(args.out, outputs)

    def pick(window, name, cls, before, after, frame=change_rows):
        row = frame[(frame["window"] == window) & (frame["filter"] == name) & (frame["class"] == cls)
                    & (frame["from_year"] == before) & (frame["to_year"] == after)]
        return None if row.empty else row.iloc[0].to_dict()

    complete = reconciliation[reconciliation["complete"]]
    results = {
        "generated_at_utc": _now(), "provenance": provenance,
        "label": "Extension (descriptive): subway trips by origin and inferred destination, from MTA OD estimates.",
        "partial_run": not provenance["od_run_complete"], "years": years, "skipped_windows": skipped,
        "complexes_in_od": len(seen), "complexes_not_in_assignments": sorted(int(i) for i in seen - set(groups)),
        "class_labels": CLASS_LABELS,
        "headline_first_toll_year": {cls: pick("jan5_dec31", "all_days", cls, 2024, 2025) for cls in CLASSES},
        "pre_toll_year": {cls: pick("jan5_dec31", "all_days", cls, 2023, 2024) for cls in CLASSES},
        "second_toll_year_so_far": {
            "window": "January 5 to October 31, 2026 vs. the same days of 2025",
            "changes": {cls: pick("jan5_oct31", "all_days", cls, 2025, 2026) for cls in CLASSES},
            "first_toll_year_same_window": {cls: pick("jan5_oct31", "all_days", cls, 2024, 2025) for cls in CLASSES},
        } if 2026 in years else None,
        "sensitivity_scaled_to_entries": {
            "note": "Each class scaled by its origin zone's entries / OD factor for each month and day of week, "
                    "so origin totals equal phase 1 entries. Assumes the trips missing from the OD averages had "
                    "the same destinations as the rest.",
            "factor_range": [float(scale["factor"].min()), float(scale["factor"].max())],
            "month_weekdays_off_by_more_than_1pct": int(((scale["factor"] - 1).abs() > 0.01).sum()),
            "first_toll_year": {cls: pick("jan5_dec31", "all_days", cls, 2024, 2025, scaled_changes)
                                for cls in CLASSES},
            "pre_toll_year": {cls: pick("jan5_dec31", "all_days", cls, 2023, 2024, scaled_changes)
                              for cls in CLASSES},
            "second_toll_year_so_far": ({cls: pick("jan5_oct31", "all_days", cls, 2025, 2026, scaled_changes)
                                         for cls in CLASSES} if 2026 in years else None)},
        "entries_reconciliation": {
            "complex_months_compared": int(len(complete)),
            "overall_ratio": float(complete["od_trips"].sum() / complete["entries"].sum()) if len(complete) else None,
            "ratio_quantiles": complete["ratio"].quantile([0.01, 0.05, 0.5, 0.95, 0.99]).to_dict(),
            "note": "The MTA scales each origin's trips to its ridership, so the ratio should be near 1."},
        "notes": [
            "Window averages weight each day-of-week average by its number of days in the window.",
            "Windows starting January 5 use January averages that include January 1 to 4; in 2025 these are the "
            "four days before the toll.",
            "The AM peak uses hours 5 to 9 (5:00 to 9:59 AM); PCAC's ends at 9:30 AM.",
            "Holidays stay in the averages of their day of week.",
            "Destinations are inferred from the next swipe or tap; bus legs and walking aren't seen.",
            "Changes are descriptive. Phase 1 found inside-vs-outside pretrends, so before-toll changes are shown "
            "beside the first toll year.",
            "2026 holds January to October, the months published so far; windows that need later months are "
            "skipped for 2026."],
    }
    write_json(args.out / "results.json", results)
    files = sorted(p.name for p in args.out.iterdir() if p.is_file() and p.name != "od_manifest.json")
    write_json(args.out / "od_manifest.json", {
        "generated_at_utc": results["generated_at_utc"], **provenance,
        "inputs_sha256": {"station_assignments.csv": sha256(assignments_path),
                          "station_day.csv.gz": sha256(station_day_path)},
        "outputs_sha256": {f: sha256(args.out / f) for f in files}})
    headline = results["headline_first_toll_year"]["ending_inside"]
    if headline:
        print(f"Trips ending inside, January 5 to December 31, 2025 vs. 2024: {headline['change']:+.2%}")
    if skipped:
        print(f"Skipped {len(skipped)} year-windows that need months the data don't have yet")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
