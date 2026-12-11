"""Freeze the bus stop ridership source data for the bus extension.

MTA Bus Stop Ridership Estimates: Beginning 2024 (`fvdm-uavx`) holds one row per month x weekday x hour x route x
trip type x stop x direction x stop sequence, about 3.3 million rows a month. Each value is the estimated number of
boardings, from automatic passenger counters (APCs) with imputation for buses without them, summed over all days
with that weekday in the month: a monthly total, not a daily average (checked 2026-12-10 against MTA Daily Ridership,
comparing months with four and five Mondays). NULL means no APC data, not zero: sums skip NULLs, and every table
counts rows and rows with a value.

A whole month grouped by stop, route, trip type, and weekday takes over two minutes (tested 2026-12-10), so the script
asks the server for small grouped tables, one month at a time:

- control: boardings, rows, and rows with a value, by weekday.
- hour_all: the same by weekday and hour, all stops.
- stop: the same by stop and weekday, all hours (one query per weekday).
- route_all: the same by route, trip type, and weekday.
- hour_inside and route_inside: as hour_all and route_all, for stops inside the Congestion Relief Zone only. The stop
  IDs go to the server in chunks of STOP_CHUNK; each chunk's rows keep their chunk number.

Checks for every month: each table for all stops adds up to the control for every weekday; the inside tables add up
to the stop table at inside stops; group keys are unique. Stops in the data but not in the stop assignments are
counted, with their boardings (they can't be placed in a zone).

The inside stops are those with zone = inside in outputs/bus_build/bus_stop_assignments.csv (from
src/assign_bus_stops.py); their IDs and the file's checksum are saved with the run.

Each run writes a new folder, data/frozen_bus/<UTC time>/, and never changes an earlier one. A run that stops partway
can continue with --resume <folder>; months already saved are kept only if their checksums still match.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from common import OUTPUT_DIR, WORKSPACE, request_bytes, sha256, write_json
from fetch_data import _chunk_is_intact, _metadata, _now, _write_csv_gz
from fetch_od import _close, _environment, _query

HOST = "data.ny.gov"
DATASET = "fvdm-uavx"
FROZEN_BUS_DIR = WORKSPACE / "data" / "frozen_bus"
DEFAULT_ASSIGNMENTS = OUTPUT_DIR / "bus_build" / "bus_stop_assignments.csv"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
PAGE_SIZE = 50_000
STOP_CHUNK = 300  # stop IDs per inside query; keeps the URL under about 4,000 characters
VALUE = "boardings"
COUNT = "source_rows"
NONNULL = "rows_with_value"
MEASURES = f"sum(estimated_ridership) AS {VALUE}, count(*) AS {COUNT}, count(estimated_ridership) AS {NONNULL}"
TABLES = {
    "control": ["weekday"],
    "hour_all": ["weekday", "hour"],
    "stop": ["stop_id", "weekday"],
    "route_all": ["route_id", "trip_type", "weekday"],
    "hour_inside": ["weekday", "hour"],
    "route_inside": ["route_id", "trip_type", "weekday"],
}
INSIDE_TABLES = ("hour_inside", "route_inside")
STOP_ID = re.compile(r"^[0-9A-Za-z_-]+$")


def table_fields(kind: str) -> list[str]:
    chunk = ["stop_chunk"] if kind in INSIDE_TABLES else []
    return ["month", *TABLES[kind], *chunk, VALUE, COUNT, NONNULL]


def month_where(label: str) -> str:
    return f"month = '{label}-01T00:00:00'"


def months_between(first: str, last: str) -> list[str]:
    """Month labels from first to last inclusive, both as YYYY-MM."""
    year, month = int(first[:4]), int(first[5:7])
    labels = []
    while f"{year}-{month:02d}" <= last:
        labels.append(f"{year}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return labels


def stop_chunks(stop_ids: list[str], size: int | None = None) -> list[list[str]]:
    size = size or STOP_CHUNK
    bad = [s for s in stop_ids if not STOP_ID.match(s)]
    if bad:
        raise ValueError(f"Stop IDs that can't go in a query: {bad[:5]}")
    return [stop_ids[i:i + size] for i in range(0, len(stop_ids), size)]


def stop_filter(chunk: list[str]) -> str:
    return "stop_id in (" + ",".join(f"'{s}'" for s in chunk) + ")"


def _paged(params: dict) -> tuple[list[dict], list[dict]]:
    rows, pages, offset = [], [], 0
    while True:
        page, url = _query(DATASET, {**params, "$limit": PAGE_SIZE, "$offset": offset})
        pages.append({"url": url, "rows": len(page), "retrieved_at_utc": _now()})
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            return rows, pages
        offset += PAGE_SIZE


def _grouped(keys: list[str], where: str) -> tuple[list[dict], list[dict]]:
    group = ", ".join(keys)
    return _paged({"$select": f"{group}, {MEASURES}", "$where": where, "$group": group, "$order": group})


def _normalize(rows: list[dict], label: str, kind: str, chunk: int | None = None) -> list[dict]:
    """Add the month (and chunk), and write a group whose values are all NULL as an empty boardings field."""
    out = []
    for row in rows:
        row = {"month": label, **row, VALUE: row.get(VALUE, ""), COUNT: row[COUNT], NONNULL: row[NONNULL]}
        for key in TABLES[kind]:
            row.setdefault(key, "")
        if chunk is not None:
            row["stop_chunk"] = chunk
        out.append(row)
    return out


def _totals(rows: list[dict], stops: set[str] | None = None) -> dict[str, tuple[Decimal, int, int]]:
    sums: dict[str, list] = defaultdict(lambda: [Decimal(0), 0, 0])
    for row in rows:
        if stops is not None and row["stop_id"] not in stops:
            continue
        total = sums[row["weekday"]]
        total[0] += Decimal(row[VALUE] or 0)
        total[1] += int(row[COUNT])
        total[2] += int(row[NONNULL])
    return {day: tuple(total) for day, total in sums.items()}


def _same(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    return all(_close(a[d][0], b[d][0]) and a[d][1:] == b[d][1:] for d in a)


def check_month(label: str, tables: dict[str, list[dict]], inside: set[str], known: set[str]) -> dict:
    """Check one month's tables against the control and each other. Returns a summary; raises ValueError."""
    control = _totals(tables["control"])
    if set(control) != set(DAYS):
        raise ValueError(f"{label}: control has weekdays {sorted(control)}")
    for kind in ("hour_all", "stop", "route_all"):
        if not _same(_totals(tables[kind]), control):
            raise ValueError(f"{label}: {kind} doesn't add up to the control")
    at_inside = _totals(tables["stop"], inside)
    for kind in INSIDE_TABLES:
        if not _same(_totals(tables[kind]), at_inside):
            raise ValueError(f"{label}: {kind} doesn't add up to the stop table at inside stops")
    for kind, rows in tables.items():
        keys = TABLES[kind] + (["stop_chunk"] if kind in INSIDE_TABLES else [])
        seen = {tuple(r[k] for k in keys) for r in rows}
        if len(seen) != len(rows):
            raise ValueError(f"{label}: {kind} has repeated group keys")
    stops = {r["stop_id"] for r in tables["stop"]}
    unknown = stops - known
    unknown_totals = _totals(tables["stop"], unknown)

    def plain(totals):
        return {d: {VALUE: str(v), COUNT: c, NONNULL: n} for d, (v, c, n) in sorted(totals.items())}

    return {"control": plain(control), "inside": plain(at_inside), "stops": len(stops),
            "inside_stops_with_rows": len(stops & inside),
            "stops_not_in_assignments": sorted(unknown),
            "not_in_assignments": plain(unknown_totals),
            "hours": sorted({r["hour"] for r in tables["hour_all"]})}


def _fetch_month(run_dir: Path, label: str, inside_ids: list[str], known: set[str]) -> dict:
    where = month_where(label)
    tables: dict[str, list[dict]] = {kind: [] for kind in TABLES}
    pages: dict[str, list[dict]] = {kind: [] for kind in TABLES}

    def run(kind: str, clause: str, chunk: int | None = None) -> None:
        rows, kind_pages = _grouped(TABLES[kind], clause)
        tables[kind].extend(_normalize(rows, label, kind, chunk))
        for page in kind_pages:
            if chunk is not None:
                page["stop_chunk"] = chunk
        pages[kind].extend(kind_pages)

    for kind in ("control", "hour_all", "route_all"):
        run(kind, where)
    for day in DAYS:
        run("stop", f"{where} AND weekday = '{day}'")
    for number, chunk in enumerate(stop_chunks(inside_ids)):
        for kind in INSIDE_TABLES:
            run(kind, f"{where} AND {stop_filter(chunk)}", number)
    summary = check_month(label, tables, set(inside_ids), known)

    files = {}
    for kind, rows in tables.items():
        path = run_dir / "raw" / f"bus_{kind}_{label}.csv.gz"
        _write_csv_gz(path, table_fields(kind), rows)
        files[kind] = {"path": str(path.relative_to(run_dir)), "rows": len(rows), "bytes": path.stat().st_size,
                       "sha256": sha256(path)}
    source_rows = sum(c for _, c, _ in _totals(tables["control"]).values())
    record = {"month": label, "dataset_id": DATASET, "files": files, "source_rows": source_rows,
              "checks_passed": True, "summary": summary, "query_pages": pages}
    write_json(run_dir / "chunks" / f"{label}.json", record)
    return record


def _load_assignments(path: Path) -> tuple[list[str], set[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    inside = sorted(r["stop_id"] for r in rows if r["zone"] == "inside")
    return inside, {r["stop_id"] for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--months", nargs="+", metavar="YYYY-MM",
                        help="Months to pull (default: every month in the table). For test runs.")
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS,
                        help="Bus stop assignments; stops with zone = inside define the zone.")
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
        span, span_url = _query(DATASET, {"$select": "min(month) AS first, max(month) AS last"})
        table_months = months_between(span[0]["first"][:7], span[0]["last"][:7])
        months = args.months or table_months
        missing = sorted(set(months) - set(table_months))
        if missing:
            raise ValueError(f"Months not in the table: {missing}")
        meta = json.loads(request_bytes(f"https://{HOST}/api/views/{DATASET}.json", accept="application/json"))
        table_rows = next((c.get("cachedContents", {}).get("non_null") for c in meta.get("columns", [])
                           if c.get("fieldName") == "month"), None)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = FROZEN_BUS_DIR / stamp
        for folder in ("raw", "chunks", "metadata"):
            (run_dir / folder).mkdir(parents=True)
        inside_ids, known = _load_assignments(assignments)
        settings = {"started_at_utc": _now(), "dataset_id": DATASET, "months": months,
                    "table_months": {"first": table_months[0], "last": table_months[-1], "url": span_url},
                    "assignments": {"path": str(assignments.relative_to(WORKSPACE)), "sha256": sha256(assignments),
                                    "stops": len(known), "inside_stops": len(inside_ids)},
                    "inside_stop_ids": inside_ids, "stop_chunk": STOP_CHUNK, "page_size": PAGE_SIZE,
                    "source_metadata_at_start": {"rows_updated_at": meta.get("rowsUpdatedAt"),
                                                 "table_rows": int(table_rows) if table_rows is not None else None}}
        write_json(run_dir / "run_settings.json", settings)
    inside_ids, known = _load_assignments(assignments)
    if inside_ids != settings["inside_stop_ids"]:
        raise ValueError("Inside stops differ from the run settings")
    print(f"Run folder: {run_dir}", flush=True)

    months = []
    for label in settings["months"]:
        record = _chunk_is_intact(run_dir, label)
        if record:
            print(f"  {label}: already saved, checksums match", flush=True)
        else:
            record = _fetch_month(run_dir, label, inside_ids, known)
            print(f"  {label}: {record['source_rows']:,} source rows, {record['summary']['stops']:,} stops, "
                  f"saved", flush=True)
        months.append(record)

    source = _metadata(run_dir, HOST, DATASET)
    meta = json.loads((run_dir / "metadata" / f"{DATASET}.json").read_text())
    start = settings["source_metadata_at_start"]
    pulled = sum(m["source_rows"] for m in months)
    every_month = settings["months"] == months_between(settings["table_months"]["first"],
                                                       settings["table_months"]["last"])
    coverage = {"source_rows_pulled": pulled, "table_rows_in_metadata": start["table_rows"],
                "all_rows_covered": pulled == start["table_rows"] if every_month else None,
                "rows_updated_at_start": start["rows_updated_at"], "rows_updated_at_end": meta.get("rowsUpdatedAt"),
                "unchanged_during_run": start["rows_updated_at"] == meta.get("rowsUpdatedAt")}
    manifest = {
        "purpose": "Frozen bus stop ridership inputs for the bus extension: boardings at stops inside and outside "
                   "the Congestion Relief Zone.",
        "finished_at_utc": _now(),
        "settings": settings,
        "rules": ["Values are estimated boardings summed over all days with that weekday in the month (monthly "
                  "totals); divide by the number of those days for a daily average.",
                  "NULL means no APC data, not zero; rows_with_value counts the rows with a value.",
                  "The zone is the stop assignments' inside stops, listed in settings.inside_stop_ids.",
                  "The MTA strongly discourages using this dataset for fare-evasion conclusions."],
        "sources": [source],
        "coverage": coverage,
        "monthly_chunks": months,
        "environment": _environment(),
    }
    write_json(run_dir / "manifest.json", manifest)
    print(f"Manifest: {run_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
