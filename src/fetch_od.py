"""Freeze the subway origin-destination (OD) source data for the flow extension.

The MTA's OD tables (2023, 2024, 2025, and 2026 so far) hold one row per origin complex x destination complex x
month x day of week x hour. Each value is the estimated ridership for that pair and hour, averaged over the days
with that day of week in the calendar month. A full table is about 116 to 121 million rows, too many to download,
and the server times out on grouped queries over a whole month (tested 2026-12-10). This script therefore asks the
server for small grouped tables, one month and one day of week at a time:

- control: the ungrouped sum and row count of the slice.
- origin_all: sum by origin complex and hour, all destinations.
- origin_to_inside: sum by origin complex and hour, destinations inside the Congestion Relief Zone only.
- dest_from_inside: sum by destination complex and hour, origins inside the zone only.
- dest_all: sum by destination complex and hour, all origins.
- origin_names (once a month, Mondays at 8 AM): complex names and coordinates as the OD table gives them. The
  hour limit keeps the query fast: over a whole day the server times out (tested 2026-12-10).

The four flow classes (inside to inside, outside to inside, inside to outside, outside to outside) follow by
subtraction. Every slice is checked: both "all" tables must add up to the control total, and the zone tables
must agree with each other and with the "all" tables. The inside complexes are the phase 1 build's 65 complexes
(outputs/build/station_assignments.csv); their IDs and the file's checksum are saved with the run.

The values are averages per day of week, not totals. To get monthly or period totals, weight each day of week by
the number of those days in the month (done in the analysis, not here).

Each run writes a new folder, data/frozen_od/<UTC time>/, and never changes an earlier one. A run that stops partway
can continue with --resume <folder>; months already saved are kept only if their checksums still match.
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import subprocess
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from common import OUTPUT_DIR, PROJECT_DIR, WORKSPACE, request_bytes, sha256, socrata_json, write_json
from fetch_data import _chunk_is_intact, _metadata, _now, _write_csv_gz
from fetch_data import _environment as _phase1_environment

HOST = "data.ny.gov"
DATASETS = {2023: "uhf3-t34z", 2024: "jsu2-fbtj", 2025: "y2qv-fytt", 2026: "28vm-gjqr"}  # 2026: "Beginning 2026"
# 2024 and 2025 first: they carry the first toll year and its comparison year.
DEFAULT_YEARS = [2024, 2025, 2023]
FROZEN_OD_DIR = WORKSPACE / "data" / "frozen_od"
DEFAULT_ASSIGNMENTS = OUTPUT_DIR / "build" / "station_assignments.csv"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# A grouped slice returns about 10,200 rows (424 complexes x 24 hours), so one page usually holds it.
PAGE_SIZE = 12_000
QUICK_ATTEMPTS = 2  # tries before an hour range longer than one hour is split
NAMES_HOUR = 8  # the names query covers one hour; every complex has trips at 8 AM
VALUE = "sum_avg_ridership"
COUNT = "od_rows"
KINDS = {
    "origin_all": ("origin_station_complex_id", None),
    "origin_to_inside": ("origin_station_complex_id", "destination_station_complex_id"),
    "dest_from_inside": ("destination_station_complex_id", "origin_station_complex_id"),
    "dest_all": ("destination_station_complex_id", None),
}
NAME_FIELDS = ["year", "month", "origin_station_complex_id", "origin_station_complex_name", "origin_latitude",
               "origin_longitude", COUNT]
CONTROL_FIELDS = ["year", "month", "day_of_week", VALUE, COUNT]


def _environment() -> dict:
    """fetch_data's environment record, with the commit looked up in this repository.

    fetch_data.py (frozen with phase 1) runs Git one folder above the project. That folder stopped being the
    repository root on 2026-12-10, so it records no commit; the 2026 OD pull's manifest has git_commit null.
    """
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(PROJECT_DIR), *args], capture_output=True, text=True,
                              check=True).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", str(PROJECT_DIR / "src")))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {**_phase1_environment(), "git_commit": commit, "src_has_uncommitted_changes": dirty}


def _kind_fields(kind: str) -> list[str]:
    return ["year", "month", "day_of_week", "hour_of_day", KINDS[kind][0], VALUE, COUNT]


def _slice_where(year: int, month: int, day: str) -> str:
    return f"year = {year} AND month = {month} AND day_of_week = '{day}'"


def _grouped_params(kind: str, inside_ids: list[int]) -> dict:
    key, restricted = KINDS[kind]
    params = {"$select": f"{key}, day_of_week, hour_of_day, sum(estimated_average_ridership) AS {VALUE}, "
                         f"count(*) AS {COUNT}",
              "$group": f"{key}, day_of_week, hour_of_day",
              "$order": f"{key}, day_of_week, hour_of_day"}
    if restricted:
        params["filter"] = f"{restricted} in ({','.join(str(i) for i in inside_ids)})"
    return params


def _query(dataset_id: str, params: dict, attempts: int = 6) -> tuple[list, str]:
    """socrata_json, also retrying responses cut off mid-body.

    common.request_bytes retries network errors, but http.client.IncompleteRead (the server closing a chunked
    response early, seen 2026-12-10) isn't one of them. common.py stays unchanged because the phase 1 pull used it.
    """
    for attempt in range(attempts):
        try:
            return socrata_json(HOST, dataset_id, params, attempts=1)
        except (RuntimeError, http.client.HTTPException) as exc:
            last = exc.__cause__ if isinstance(exc, RuntimeError) and exc.__cause__ else exc
            if attempt < attempts - 1:
                time.sleep(min(5 * 2**attempt, 120))
    raise RuntimeError(f"{dataset_id}: query failed after {attempts} attempts: {last!r}") from last


def _paged(dataset_id: str, params: dict, attempts: int) -> tuple[list[dict], list[dict]]:
    rows, pages, offset = [], [], 0
    while True:
        page_params = {**params, "$limit": PAGE_SIZE, "$offset": offset}
        page, url = _query(dataset_id, page_params, attempts=attempts)
        pages.append({"url": url, "rows": len(page), "retrieved_at_utc": _now()})
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            return rows, pages
        offset += PAGE_SIZE


def _grouped_split(dataset_id: str, params: dict, where: str, first_hour: int = 0,
                   end_hour: int = 24) -> tuple[list[dict], list[dict]]:
    """Run a grouped query over hours [first_hour, end_hour). If the server keeps failing, halve the hour range.

    A range longer than one hour gets QUICK_ATTEMPTS tries before it is split; a single hour gets the full retry
    schedule and raises if it still fails. Failures are kept in the page record.
    """
    query = {key: value for key, value in params.items() if key != "filter"}
    clauses = [where] + ([params["filter"]] if "filter" in params else [])
    if (first_hour, end_hour) != (0, 24):
        clauses.append(f"hour_of_day >= {first_hour} AND hour_of_day < {end_hour}")
    query["$where"] = " AND ".join(clauses)
    hours = end_hour - first_hour
    try:
        rows, pages = _paged(dataset_id, query, attempts=QUICK_ATTEMPTS if hours > 1 else 6)
    except RuntimeError as exc:
        if hours <= 1:
            raise
        middle = first_hour + hours // 2
        cause = type(exc.__cause__).__name__ if exc.__cause__ else str(exc)
        print(f"      hours {first_hour}..{end_hour}: {cause}; splitting at {middle}", flush=True)
        failure = {"hours": [first_hour, end_hour], "failed": cause, "split_at": middle, "retrieved_at_utc": _now()}
        first_rows, first_pages = _grouped_split(dataset_id, params, where, first_hour, middle)
        last_rows, last_pages = _grouped_split(dataset_id, params, where, middle, end_hour)
        return first_rows + last_rows, [failure] + first_pages + last_pages
    for page in pages:
        page["hours"] = [first_hour, end_hour]
    return rows, pages


def _close(a: Decimal, b: Decimal) -> bool:
    """Server sums are decimal strings; allow only rounding-level differences."""
    return abs(a - b) <= Decimal("0.001") + abs(b) * Decimal("1e-12")


def check_slice(label: str, control: dict, tables: dict[str, list[dict]], inside: set[int]) -> dict:
    """Check that the grouped tables of one month-day slice agree with the control total and with each other.

    Returns the flow-class sums for the slice. Raises ValueError on any mismatch.
    """
    def total(kind: str, zone: str | None = None) -> tuple[Decimal, int]:
        key = KINDS[kind][0]
        rows = [r for r in tables[kind]
                if zone is None or (int(r[key]) in inside) == (zone == "inside")]
        return sum((Decimal(r[VALUE]) for r in rows), Decimal(0)), sum(int(r[COUNT]) for r in rows)

    expected = (Decimal(control[VALUE]), int(control[COUNT]))
    checks = {
        "origin_all = control": (total("origin_all"), expected),
        "dest_all = control": (total("dest_all"), expected),
        "origin_to_inside = dest_all at inside destinations": (total("origin_to_inside"),
                                                                total("dest_all", "inside")),
        "dest_from_inside = origin_all at inside origins": (total("dest_from_inside"),
                                                           total("origin_all", "inside")),
        "inside to inside, origin side = destination side": (total("origin_to_inside", "inside"),
                                                              total("dest_from_inside", "inside")),
    }
    for name, ((value, count), (want_value, want_count)) in checks.items():
        if count != want_count or not _close(value, want_value):
            raise ValueError(f"{label}: {name} failed: {value} ({count} rows) vs {want_value} ({want_count} rows)")
    for restricted, full in (("origin_to_inside", "origin_all"), ("dest_from_inside", "dest_all")):
        key = KINDS[full][0]
        full_rows = {(r[key], r["hour_of_day"]): r for r in tables[full]}
        for row in tables[restricted]:
            match = full_rows.get((row[key], row["hour_of_day"]))
            if match is None or int(row[COUNT]) > int(match[COUNT]) or Decimal(row[VALUE]) > Decimal(match[VALUE]) \
                    + Decimal("0.001"):
                raise ValueError(f"{label}: {restricted} row {row} exceeds its {full} row {match}")
    for kind, rows in tables.items():
        days = {r["day_of_week"] for r in rows}
        if len(days) > 1 or (days and days != {control["day_of_week"]}):
            raise ValueError(f"{label}: {kind} has day_of_week values {sorted(days)}")

    origin_inside, _ = total("origin_all", "inside")
    to_inside_from_inside, _ = total("origin_to_inside", "inside")
    to_inside_from_outside, _ = total("origin_to_inside", "outside")
    origin_outside, _ = total("origin_all", "outside")
    return {"inside_to_inside": str(to_inside_from_inside),
            "outside_to_inside": str(to_inside_from_outside),
            "inside_to_outside": str(origin_inside - to_inside_from_inside),
            "outside_to_outside": str(origin_outside - to_inside_from_outside)}


def _fetch_month(run_dir: Path, year: int, month: int, inside_ids: list[int], known_ids: set[int]) -> dict:
    dataset_id = DATASETS[year]
    label = f"{year}-{month:02d}"
    inside = set(inside_ids)
    rows_by_kind: dict[str, list[dict]] = {kind: [] for kind in KINDS}
    controls, slices, pages = [], [], {kind: [] for kind in [*KINDS, "control", "origin_names"]}
    names: list[dict] = []
    for day in DAYS:
        where = _slice_where(year, month, day)
        control_params = {"$select": f"sum(estimated_average_ridership) AS {VALUE}, count(*) AS {COUNT}",
                          "$where": where}
        control_rows, control_url = _query(dataset_id, control_params)
        control = {"year": year, "month": month, "day_of_week": day, VALUE: control_rows[0].get(VALUE) or "0",
                   COUNT: control_rows[0].get(COUNT) or "0"}
        pages["control"].append({"url": control_url, "rows": 1, "retrieved_at_utc": _now()})
        if int(control[COUNT]) == 0:
            raise ValueError(f"{label} {day}: no OD rows in {dataset_id}")
        tables = {}
        for kind in KINDS:
            rows, kind_pages = _grouped_split(dataset_id, _grouped_params(kind, inside_ids), where)
            for page in kind_pages:
                page["day_of_week"] = day
            pages[kind].extend(kind_pages)
            tables[kind] = [{"year": year, "month": month, **row} for row in rows]
        classes = check_slice(f"{label} {day}", control, tables, inside)
        for kind in KINDS:
            rows_by_kind[kind].extend(tables[kind])
        controls.append(control)
        seen = {int(r[KINDS["origin_all"][0]]) for r in tables["origin_all"]} | \
               {int(r[KINDS["dest_all"][0]]) for r in tables["dest_all"]}
        slices.append({"day_of_week": day, "control": {VALUE: control[VALUE], COUNT: int(control[COUNT])},
                       "flow_classes": classes, "complexes": len(seen),
                       "complexes_not_in_assignments": sorted(seen - known_ids)})
        print(f"    {label} {day}: {int(control[COUNT]):,} OD rows, {len(seen)} complexes", flush=True)
        if day == "Monday":
            name_rows, name_pages = _grouped_split(dataset_id, {
                "$select": (f"origin_station_complex_id, origin_station_complex_name, origin_latitude, "
                            f"origin_longitude, count(*) AS {COUNT}"),
                "$group": "origin_station_complex_id, origin_station_complex_name, origin_latitude, origin_longitude",
                "$order": "origin_station_complex_id, origin_station_complex_name, origin_latitude, origin_longitude",
            }, where, NAMES_HOUR, NAMES_HOUR + 1)
            pages["origin_names"].extend(name_pages)
            names = [{"year": year, "month": month, **row} for row in name_rows]

    files = {}
    for kind, rows in rows_by_kind.items():
        path = run_dir / "raw" / f"od_{kind}_{label}.csv.gz"
        _write_csv_gz(path, _kind_fields(kind), rows)
        files[kind] = {"path": str(path.relative_to(run_dir)), "rows": len(rows), "bytes": path.stat().st_size,
                       "sha256": sha256(path)}
    for kind, fields, rows in (("control", CONTROL_FIELDS, controls), ("origin_names", NAME_FIELDS, names)):
        path = run_dir / "raw" / f"od_{kind}_{label}.csv.gz"
        _write_csv_gz(path, fields, rows)
        files[kind] = {"path": str(path.relative_to(run_dir)), "rows": len(rows), "bytes": path.stat().st_size,
                       "sha256": sha256(path)}
    record = {"month": label, "dataset_id": dataset_id, "year": year, "month_number": month, "files": files,
              "od_rows": sum(int(c[COUNT]) for c in controls), "days": slices, "checks_passed": True,
              "query_pages": pages}
    write_json(run_dir / "chunks" / f"{label}.json", record)
    return record


def _load_assignments(path: Path) -> tuple[list[int], set[int]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    inside = sorted(int(r["station_complex_id"]) for r in rows if r["zone"] == "inside")
    return inside, {int(r["station_complex_id"]) for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS, choices=sorted(DATASETS))
    parser.add_argument("--months", type=int, nargs="+", default=list(range(1, 13)), choices=range(1, 13),
                        metavar="MONTH", help="Months to pull (default: all 12). For test runs.")
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS,
                        help="Phase 1 station assignments; complexes with zone = inside define the zone.")
    parser.add_argument("--resume", type=Path, help="Continue an unfinished run folder.")
    args = parser.parse_args()

    if args.resume:
        run_dir = args.resume.resolve()
        settings = json.loads((run_dir / "run_settings.json").read_text())
        assignments = WORKSPACE / settings["assignments"]["path"]
        if sha256(assignments) != settings["assignments"]["sha256"]:
            raise ValueError(f"{assignments} changed since the run started")
    else:
        assignments = args.assignments.resolve()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = FROZEN_OD_DIR / stamp
        for folder in ("raw", "chunks", "metadata"):
            (run_dir / folder).mkdir(parents=True)
        inside_ids, known = _load_assignments(assignments)
        start_metadata = {}
        for year in args.years:
            meta = json.loads(request_bytes(f"https://{HOST}/api/views/{DATASETS[year]}.json",
                                            accept="application/json"))
            od_rows = next((c.get("cachedContents", {}).get("non_null") for c in meta.get("columns", [])
                            if c.get("fieldName") == "estimated_average_ridership"), None)
            start_metadata[DATASETS[year]] = {"rows_updated_at": meta.get("rowsUpdatedAt"),
                                              "column_non_null_rows": int(od_rows) if od_rows is not None else None}
        settings = {"started_at_utc": _now(), "years": args.years, "months": args.months,
                    "datasets": {str(y): DATASETS[y] for y in args.years},
                    "assignments": {"path": str(assignments.relative_to(WORKSPACE)), "sha256": sha256(assignments),
                                    "complexes": len(known), "inside_complexes": len(inside_ids)},
                    "inside_complex_ids": inside_ids, "days": DAYS, "page_size": PAGE_SIZE,
                    "source_metadata_at_start": start_metadata}
        write_json(run_dir / "run_settings.json", settings)
    inside_ids, known = _load_assignments(assignments)
    if inside_ids != settings["inside_complex_ids"]:
        raise ValueError("Inside complexes differ from the run settings")
    print(f"Run folder: {run_dir}", flush=True)

    months = []
    for year in settings["years"]:
        for month in settings["months"]:
            label = f"{year}-{month:02d}"
            record = _chunk_is_intact(run_dir, label)
            if record:
                print(f"  {label}: already saved, checksums match", flush=True)
            else:
                record = _fetch_month(run_dir, year, month, inside_ids, known)
                print(f"  {label}: {record['od_rows']:,} OD rows, saved", flush=True)
            months.append(record)

    sources = [_metadata(run_dir, HOST, DATASETS[year]) for year in settings["years"]]
    coverage = {}
    for year in settings["years"]:
        dataset_id = DATASETS[year]
        start = settings["source_metadata_at_start"][dataset_id]
        meta = json.loads((run_dir / "metadata" / f"{dataset_id}.json").read_text())
        pulled = sum(m["od_rows"] for m in months if m["dataset_id"] == dataset_id)
        coverage[dataset_id] = {
            "od_rows_pulled": pulled, "table_rows_in_metadata": start["column_non_null_rows"],
            # True when the pull holds every row of the table (a year in progress has fewer than 12 months); None
            # when only some months were pulled and the counts differ.
            "all_rows_covered": (True if pulled == start["column_non_null_rows"]
                                 else False if len(settings["months"]) == 12 else None),
            "rows_updated_at_start": start["rows_updated_at"], "rows_updated_at_end": meta.get("rowsUpdatedAt"),
            "unchanged_during_run": start["rows_updated_at"] == meta.get("rowsUpdatedAt")}
    manifest = {
        "purpose": "Frozen OD inputs for the flow extension: trips into, out of, and within the Congestion Relief "
                   "Zone.",
        "finished_at_utc": _now(),
        "settings": settings,
        "rules": ["Values are estimated average ridership per day of week and hour within a calendar month; "
                  "weight by the number of those days in the month to get totals.",
                  "Flow classes follow by subtraction: outside to outside = origin_all at outside origins minus "
                  "origin_to_inside at outside origins.",
                  "The zone is the phase 1 build's inside complexes, listed in settings.inside_complex_ids."],
        "sources": sources,
        "coverage": coverage,
        "monthly_chunks": months,
        "environment": _environment(),
    }
    write_json(run_dir / "manifest.json", manifest)
    print(f"Manifest: {run_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
