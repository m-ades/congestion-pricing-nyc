"""Download a compact, immutable station-day archive from MTA Open Data.

The module reads the official hourly fare-class tables through Socrata, sums
ridership to station-complex/day, and saves those extracts alongside the MTA
geofence and a checksum manifest. Network, HTTP, and malformed-response errors
are raised with the affected source URL; partial extracts are removed.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "snapshots"
NY_OPEN_DATA = "https://data.ny.gov"
PAGE_SIZE = 50_000
FIELDS = [
    "transit_date",
    "station_complex_id",
    "station_complex",
    "borough",
    "latitude",
    "longitude",
    "ridership",
]
SOURCES = [
    {
        "dataset_id": "wujg-7c2s",
        "title": "MTA Subway Hourly Ridership: 2020-2024",
        "start": "2022-01-05",
        "end": "2025-01-05",
    },
]


def _request(url: str, *, accept: str, timeout: int = 45) -> bytes:
    """Fetch one public Socrata response, retrying transient failures."""
    request = Request(
        url,
        headers={
            "Accept": accept,
            "User-Agent": "nyc-congestion-pricing-analysis/1.0",
        },
    )
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except HTTPError as exc:
            last_error = exc
            if exc.code < 500 and exc.code != 429:
                break
        except (URLError, TimeoutError) as exc:
            last_error = exc
        if attempt < 2:
            time.sleep(2**attempt)
    raise RuntimeError(f"Could not retrieve {url}: {last_error}") from last_error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _query_parameters(start: str, end: str, offset: int) -> dict:
    where = [
        "transit_mode = 'subway'",
        f"transit_timestamp >= '{start}T00:00:00'",
    ]
    if end:
        where.append(f"transit_timestamp < '{end}T00:00:00'")
    params = {
        "$select": (
            "date_trunc_ymd(transit_timestamp) AS transit_date, "
            "station_complex_id, station_complex, borough, latitude, longitude, "
            "sum(ridership) AS ridership"
        ),
        "$where": " AND ".join(where),
        "$group": (
            "date_trunc_ymd(transit_timestamp), station_complex_id, "
            "station_complex, borough, latitude, longitude"
        ),
        "$order": "transit_date, station_complex_id",
        "$limit": PAGE_SIZE,
        "$offset": offset,
    }
    return params


def _month_ranges(start: str, end: str) -> list[tuple[str, str]]:
    """Split a source window into calendar-month requests for Socrata."""
    cursor = date.fromisoformat(start)
    end_date = date.fromisoformat(end)
    ranges = []
    while cursor < end_date:
        if cursor.month == 12:
            next_month = date(cursor.year + 1, 1, 1)
        else:
            next_month = date(cursor.year, cursor.month + 1, 1)
        chunk_end = min(next_month, end_date)
        ranges.append((cursor.isoformat(), chunk_end.isoformat()))
        cursor = chunk_end
    return ranges


def _download_station_days(source: dict[str, str], end: str | None, path: Path) -> dict:
    """Write a source's grouped rows to gzip CSV and return lineage metadata."""
    dataset_id = source["dataset_id"]
    row_count = 0
    first_date: str | None = None
    last_date: str | None = None
    query_pages = []
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with temporary.open("wb") as compressed_file:
            with gzip.GzipFile(fileobj=compressed_file, mode="wb", mtime=0) as zipped:
                with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
                    writer = csv.DictWriter(text, fieldnames=FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    for chunk_start, chunk_end in _month_ranges(source["start"], end):
                        offset = 0
                        while True:
                            params = _query_parameters(chunk_start, chunk_end, offset)
                            url = f"{NY_OPEN_DATA}/resource/{dataset_id}.json?{urlencode(params)}"
                            payload = json.loads(_request(url, accept="application/json"))
                            if not isinstance(payload, list):
                                raise ValueError(f"Expected a JSON row list from {url}")
                            query_pages.append({"url": url, "parameters": params})
                            if not payload:
                                break
                            for row in payload:
                                if any(field not in row for field in FIELDS):
                                    raise ValueError(f"Unexpected columns returned by {url}")
                                writer.writerow(row)
                                day = str(row["transit_date"])[:10]
                                first_date = first_date or day
                                last_date = day
                                row_count += 1
                            if len(payload) < PAGE_SIZE:
                                break
                            offset += PAGE_SIZE
        if row_count == 0:
            raise ValueError(f"No grouped rows returned for dataset {dataset_id}")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {
        "dataset_id": dataset_id,
        "title": source["title"],
        "url": f"{NY_OPEN_DATA}/resource/{dataset_id}.json",
        "start_inclusive": source["start"],
        "end_exclusive": end,
        "rows": row_count,
        "first_date": first_date,
        "last_date": last_date,
        "query_pages": query_pages,
        "file": str(path.relative_to(PROJECT_ROOT)),
        "sha256": _sha256(path),
    }


def main() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc)
    stamp = retrieved_at.strftime("%Y%m%dT%H%M%SZ")
    # Stop at yesterday in New York so the archive contains complete local days.
    today_ny = datetime.now(ZoneInfo("America/New_York")).date()
    current = {
        "dataset_id": "5wq4-mkjj",
        "title": "MTA Subway Hourly Ridership: Beginning 2025",
        "start": "2025-01-05",
        "end": None,
    }
    end = today_ny.isoformat()
    sources = [*SOURCES, current]
    records = []
    for source in sources:
        source_end = source["end"] or end
        name = f"station_day_{source['dataset_id']}_{stamp}.csv.gz"
        records.append(
            _download_station_days(source, source_end, SNAPSHOT_DIR / name)
        )

    geofence_url = f"{NY_OPEN_DATA}/resource/srxy-5nxn.geojson?$limit=1000"
    geofence = json.loads(_request(geofence_url, accept="application/geo+json"))
    if geofence.get("type") != "FeatureCollection" or not geofence.get("features"):
        raise ValueError(f"Unexpected geofence GeoJSON returned by {geofence_url}")
    geofence_path = SNAPSHOT_DIR / f"crz_geofence_{stamp}.geojson"
    geofence_path.write_text(json.dumps(geofence, separators=(",", ":")) + "\n")

    manifest = {
        "retrieved_at_utc": retrieved_at.isoformat(),
        "daily_source_note": (
            "Station-day values are sums of MTA hourly ridership over all fare "
            "categories and payment methods; transfers are already included."
        ),
        "ridership_sources": records,
        "geofence": {
            "dataset_id": "srxy-5nxn",
            "title": "MTA Central Business District Geofence: Beginning June 2024",
            "url": geofence_url,
            "file": str(geofence_path.relative_to(PROJECT_ROOT)),
            "features": len(geofence["features"]),
            "sha256": _sha256(geofence_path),
        },
    }
    manifest_path = SNAPSHOT_DIR / f"manifest_{stamp}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(records)} ridership extracts and geofence:")
    for item in records:
        print(f"  {item['file']}: {item['rows']:,} rows, {item['first_date']}–{item['last_date']}")
    print(f"  {manifest_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
