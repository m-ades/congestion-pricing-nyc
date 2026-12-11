"""Freeze the subway source data for the congestion pricing analysis.

The script asks the NY Open Data server to sum the MTA's hourly subway records to station complex x day x payment
method x fare class, one calendar month per query. Every month is checked against an independent control total
(the ungrouped sum of ridership, transfers, and source rows for that month). The script also saves station
attributes as they appear over time, the official CBD geofence, MTA Daily Ridership for benchmarks, and dataset
metadata.

Each run writes a new folder, data/frozen/<UTC time>/, and never changes an earlier one. A run that stops partway
can continue with --resume <folder>; months already saved are kept only if their checksums still match.
`transfers` is saved beside `ridership` for checks and is never added to it.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import platform
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from common import FROZEN_DIR, PROJECT_DIR, REPO_ROOT, request_bytes, sha256, socrata_json, write_json

HOST = "data.ny.gov"
HOURLY_BEFORE_2025 = "wujg-7c2s"
HOURLY_FROM_2025 = "5wq4-mkjj"
GEOFENCE = "srxy-5nxn"
DAILY_RIDERSHIP = "sayj-mze2"
PAGE_SIZE = 50_000
# The server resets the station-attribute query on windows of two weeks or more (tested 2026-12-10), so it runs
# in 7-day windows. Any window that still fails is halved, down to one day.
STATION_WINDOW_DAYS = 7
QUICK_ATTEMPTS = 2  # tries before a window longer than one day is split
DAY_FIELDS = ["transit_date", "station_complex_id", "payment_method", "fare_class_category",
              "ridership", "transfers", "source_rows"]
STATION_FIELDS = ["station_complex_id", "station_complex", "borough", "latitude", "longitude",
                  "first_timestamp", "last_timestamp", "source_rows"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _next_month(day: date) -> date:
    return date(day.year + day.month // 12, day.month % 12 + 1, 1)


def _months(start: date, end: date) -> list[tuple[date, date]]:
    """Calendar-month chunks covering [start, end)."""
    chunks, cursor = [], start
    while cursor < end:
        chunk_end = min(_next_month(cursor), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end
    return chunks


def _label(start: date, end: date) -> str:
    """'YYYY-MM' for a whole calendar month, otherwise the explicit date range."""
    if start.day == 1 and end == _next_month(start):
        return f"{start:%Y-%m}"
    return f"{start.isoformat()}_to_{end.isoformat()}"


def _where(start: date, end: date) -> str:
    return (f"transit_mode = 'subway' AND transit_timestamp >= '{start.isoformat()}T00:00:00' "
            f"AND transit_timestamp < '{end.isoformat()}T00:00:00'")


def _paged(dataset_id: str, params: dict, attempts: int = 6) -> tuple[list[dict], list[dict]]:
    """Run a grouped query page by page; return rows and a record of every page."""
    rows, pages, offset = [], [], 0
    while True:
        page_params = {**params, "$limit": PAGE_SIZE, "$offset": offset}
        page, url = socrata_json(HOST, dataset_id, page_params, attempts=attempts)
        pages.append({"url": url, "parameters": page_params, "rows": len(page), "retrieved_at_utc": _now()})
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            return rows, pages
        offset += PAGE_SIZE


def _paged_split(dataset_id: str, params: dict, start: date, end: date) -> tuple[list[dict], list[dict]]:
    """Run a grouped query over [start, end). If the server keeps resetting it, halve the window and recurse.

    Windows longer than one day get QUICK_ATTEMPTS tries before they are split; a one-day window gets the full
    retry schedule and raises if it still fails. Failed attempts are kept in the page record.
    """
    days = (end - start).days
    try:
        rows, pages = _paged(dataset_id, {**params, "$where": _where(start, end)},
                             attempts=QUICK_ATTEMPTS if days > 1 else 6)
    except RuntimeError as exc:
        if days <= 1:
            raise
        middle = start + timedelta(days=days // 2)
        cause = type(exc.__cause__).__name__ if exc.__cause__ else str(exc)
        print(f"    {start}..{end}: {cause}; splitting at {middle}", flush=True)
        failure = {"window": [start.isoformat(), end.isoformat()], "failed": cause, "split_at": middle.isoformat(),
                   "retrieved_at_utc": _now()}
        first_rows, first_pages = _paged_split(dataset_id, params, start, middle)
        last_rows, last_pages = _paged_split(dataset_id, params, middle, end)
        return first_rows + last_rows, [failure] + first_pages + last_pages
    for page in pages:
        page["window"] = [start.isoformat(), end.isoformat()]
    return rows, pages


def _merge_station_windows(rows: list[dict]) -> list[dict]:
    """Combine station-attribute rows from several windows: one row per distinct attribute set."""
    keys = STATION_FIELDS[:5]
    merged: dict[tuple, dict] = {}
    for row in rows:
        key = tuple(row.get(field, "") for field in keys)
        entry = merged.setdefault(key, {**dict(zip(keys, key)), "first_timestamp": row["first_timestamp"],
                                        "last_timestamp": row["last_timestamp"], "source_rows": 0})
        entry["first_timestamp"] = min(entry["first_timestamp"], row["first_timestamp"])
        entry["last_timestamp"] = max(entry["last_timestamp"], row["last_timestamp"])
        entry["source_rows"] += int(float(row["source_rows"]))
    return [merged[key] for key in sorted(merged)]


def _write_csv_gz(path: Path, fields: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fields})
    temporary.replace(path)


def _fetch_month(run_dir: Path, start: date, end: date) -> dict:
    dataset_id = HOURLY_BEFORE_2025 if start < date(2025, 1, 1) else HOURLY_FROM_2025
    day_rows, day_pages = _paged_split(dataset_id, {
        "$select": ("date_trunc_ymd(transit_timestamp) AS transit_date, station_complex_id, payment_method, "
                    "fare_class_category, sum(ridership) AS ridership, sum(transfers) AS transfers, "
                    "count(*) AS source_rows"),
        "$group": "transit_date, station_complex_id, payment_method, fare_class_category",
        "$order": "transit_date, station_complex_id, payment_method, fare_class_category",
    }, start, end)
    station_params = {
        "$select": ("station_complex_id, station_complex, borough, latitude, longitude, "
                    "min(transit_timestamp) AS first_timestamp, max(transit_timestamp) AS last_timestamp, "
                    "count(*) AS source_rows"),
        "$group": "station_complex_id, station_complex, borough, latitude, longitude",
        "$order": "station_complex_id, station_complex, borough, latitude, longitude",
    }
    window_rows, station_pages, cursor = [], [], start
    while cursor < end:
        window_end = min(cursor + timedelta(days=STATION_WINDOW_DAYS), end)
        rows, pages = _paged_split(dataset_id, station_params, cursor, window_end)
        window_rows.extend(rows)
        station_pages.extend(pages)
        cursor = window_end
    station_rows = _merge_station_windows(window_rows)
    control_params = {"$select": "sum(ridership) AS ridership, sum(transfers) AS transfers, count(*) AS source_rows",
                      "$where": _where(start, end)}
    control, control_url = socrata_json(HOST, dataset_id, control_params)
    if not day_rows:
        raise ValueError(f"No subway rows for {start}..{end} in {dataset_id}")

    grouped = {k: sum(float(r[k]) for r in day_rows) for k in ("ridership", "transfers", "source_rows")}
    expected = {k: float(control[0][k]) for k in grouped}
    for key in grouped:
        if abs(grouped[key] - expected[key]) > 1e-6 * max(1.0, abs(expected[key])):
            raise ValueError(f"{start:%Y-%m}: grouped {key} {grouped[key]} != control total {expected[key]}")
    station_source_rows = sum(r["source_rows"] for r in station_rows)
    if station_source_rows != expected["source_rows"]:
        raise ValueError(f"{start:%Y-%m}: station-attribute windows cover {station_source_rows} source rows, "
                         f"control total is {expected['source_rows']}")

    label = _label(start, end)
    day_path = run_dir / "raw" / f"subway_station_day_fare_{label}.csv.gz"
    station_path = run_dir / "raw" / f"subway_station_attributes_{label}.csv.gz"
    _write_csv_gz(day_path, DAY_FIELDS, day_rows)
    _write_csv_gz(station_path, STATION_FIELDS, station_rows)
    record = {
        "month": label, "dataset_id": dataset_id, "start_inclusive": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "files": {
            "station_day_fare": {"path": str(day_path.relative_to(run_dir)), "rows": len(day_rows),
                                 "bytes": day_path.stat().st_size, "sha256": sha256(day_path)},
            "station_attributes": {"path": str(station_path.relative_to(run_dir)), "rows": len(station_rows),
                                   "bytes": station_path.stat().st_size, "sha256": sha256(station_path)},
        },
        "control_total": {"url": control_url, "parameters": control_params, "values": expected,
                          "matched_grouped_sums": True, "retrieved_at_utc": _now()},
        "first_date": min(r["transit_date"][:10] for r in day_rows),
        "last_date": max(r["transit_date"][:10] for r in day_rows),
        "query_pages": {"station_day_fare": day_pages, "station_attributes": station_pages},
    }
    write_json(run_dir / "chunks" / f"{label}.json", record)
    return record


def _chunk_is_intact(run_dir: Path, label: str) -> dict | None:
    path = run_dir / "chunks" / f"{label}.json"
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    for item in record["files"].values():
        file_path = run_dir / item["path"]
        if not file_path.is_file() or sha256(file_path) != item["sha256"]:
            return None
    return record


def _metadata(run_dir: Path, host: str, dataset_id: str) -> dict:
    url = f"https://{host}/api/views/{dataset_id}.json"
    meta = json.loads(request_bytes(url, accept="application/json"))
    path = run_dir / "metadata" / f"{dataset_id}.json"
    write_json(path, meta)
    updated = meta.get("rowsUpdatedAt")
    return {"dataset_id": dataset_id, "title": meta.get("name"), "url": url, "retrieved_at_utc": _now(),
            "rows_updated_at_utc": datetime.fromtimestamp(updated, timezone.utc).isoformat() if updated else None,
            "file": str(path.relative_to(run_dir)), "sha256": sha256(path)}


def _latest_complete_day() -> tuple[date, dict]:
    params = {"$select": "max(transit_timestamp) AS latest", "$where": "transit_mode = 'subway'"}
    rows, url = socrata_json(HOST, HOURLY_FROM_2025, params)
    latest = datetime.fromisoformat(rows[0]["latest"][:19])
    end = latest.date() + timedelta(days=1) if latest.hour == 23 else latest.date()
    return end, {"url": url, "latest_source_timestamp": rows[0]["latest"], "end_exclusive": end.isoformat()}


def _environment() -> dict:
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no", "--", str(PROJECT_DIR / "src")],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"python": sys.version, "platform": platform.platform(), "git_commit": commit,
            "src_has_uncommitted_changes": dirty,
            "script_sha256": {p.name: sha256(p) for p in sorted((PROJECT_DIR / "src").glob("*.py"))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2022, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, help="End date, exclusive. Default: latest complete day.")
    parser.add_argument("--resume", type=Path, help="Continue an unfinished run folder.")
    args = parser.parse_args()

    if args.resume:
        run_dir = args.resume.resolve()
        state = json.loads((run_dir / "run_settings.json").read_text())
        start, end = date.fromisoformat(state["start_inclusive"]), date.fromisoformat(state["end_exclusive"])
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = FROZEN_DIR / stamp
        (run_dir / "raw").mkdir(parents=True)
        (run_dir / "chunks").mkdir()
        (run_dir / "metadata").mkdir()
        if args.end:
            end, end_info = args.end, {"end_exclusive": args.end.isoformat(), "source": "--end argument"}
        else:
            end, end_info = _latest_complete_day()
        start = args.start
        write_json(run_dir / "run_settings.json", {"started_at_utc": _now(), "start_inclusive": start.isoformat(),
                                                   "end_exclusive": end.isoformat(), "end_detection": end_info})
    print(f"Run folder: {run_dir}", flush=True)

    months = []
    for chunk_start, chunk_end in _months(start, end):
        label = _label(chunk_start, chunk_end)
        record = _chunk_is_intact(run_dir, label)
        if record:
            print(f"  {label}: already saved, checksums match", flush=True)
        else:
            record = _fetch_month(run_dir, chunk_start, chunk_end)
            files = record["files"]["station_day_fare"]
            print(f"  {label}: {files['rows']:,} grouped rows, "
                  f"{record['control_total']['values']['source_rows']:,.0f} source rows", flush=True)
        months.append(record)

    geofence_url = f"https://{HOST}/resource/{GEOFENCE}.geojson?$limit=1000"
    geojson = json.loads(request_bytes(geofence_url, accept="application/geo+json"))
    if geojson.get("type") != "FeatureCollection" or not geojson.get("features"):
        raise ValueError(f"Unexpected geofence response from {geofence_url}")
    geofence_path = run_dir / "raw" / "crz_geofence.geojson"
    geofence_path.write_text(json.dumps(geojson, separators=(",", ":")) + "\n", encoding="utf-8")

    daily_rows, daily_pages = _paged(DAILY_RIDERSHIP, {
        "$select": "date, mode, count",
        "$where": f"date >= '{start.isoformat()}T00:00:00' AND date < '{end.isoformat()}T00:00:00'",
        "$order": "date, mode",
    })
    daily_path = run_dir / "raw" / "mta_daily_ridership.csv.gz"
    _write_csv_gz(daily_path, ["date", "mode", "count"], daily_rows)

    manifest = {
        "purpose": "Frozen inputs for the subway-entry comparison inside and outside the Congestion Relief Zone.",
        "finished_at_utc": _now(),
        "settings": json.loads((run_dir / "run_settings.json").read_text()),
        "rules": ["Only transit_mode = 'subway' rows (the tram and Staten Island Railway are excluded).",
                  "Ridership is summed over hours, payment methods, and fare classes once.",
                  "Transfers are kept for checks and are never added to ridership."],
        "sources": [_metadata(run_dir, HOST, d) for d in (HOURLY_BEFORE_2025, HOURLY_FROM_2025, GEOFENCE,
                                                           DAILY_RIDERSHIP)],
        "monthly_chunks": months,
        "geofence": {"dataset_id": GEOFENCE, "url": geofence_url, "features": len(geojson["features"]),
                     "path": str(geofence_path.relative_to(run_dir)), "sha256": sha256(geofence_path),
                     "retrieved_at_utc": _now()},
        "daily_ridership": {"dataset_id": DAILY_RIDERSHIP, "rows": len(daily_rows), "query_pages": daily_pages,
                            "path": str(daily_path.relative_to(run_dir)), "sha256": sha256(daily_path)},
        "environment": _environment(),
    }
    write_json(run_dir / "manifest.json", manifest)
    print(f"Manifest: {run_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
