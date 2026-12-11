"""Freeze the static station reference tables used to check zone assignments.

- MTA Subway Entrances and Exits: 2024 (`i9wp-a4ja`): one row per entrance or exit, with its complex ID,
  coordinates, and whether it allows entry.
- MTA Subway Stations (`39hk-dx4f`): one row per constituent station, with its complex ID, GTFS coordinates, and
  the MTA's own `cbd` flag.

Each run writes data/reference/<UTC time>/ with the raw rows, the dataset metadata, and a manifest with row counts
and SHA-256 checksums. It never changes an earlier run.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from datetime import datetime, timezone

from common import WORKSPACE, request_bytes, sha256, socrata_json, write_json

HOST = "data.ny.gov"
SOURCES = {
    "i9wp-a4ja": "subway_entrances",
    "39hk-dx4f": "subway_stations",
}
REFERENCE_DIR = WORKSPACE / "data" / "reference"
PAGE_SIZE = 50_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fetch_all(dataset_id: str) -> tuple[list[dict], list[dict]]:
    rows, pages, offset = [], [], 0
    while True:
        params = {"$limit": PAGE_SIZE, "$offset": offset, "$order": ":id"}
        page, url = socrata_json(HOST, dataset_id, params)
        pages.append({"url": url, "parameters": params, "rows": len(page), "retrieved_at_utc": _now()})
        rows.extend(page)
        if len(page) < PAGE_SIZE:
            return rows, pages
        offset += PAGE_SIZE


def main() -> None:
    run_dir = REFERENCE_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True)
    records = []
    for dataset_id, name in SOURCES.items():
        meta = json.loads(request_bytes(f"https://{HOST}/api/views/{dataset_id}.json", accept="application/json"))
        meta_path = run_dir / f"{dataset_id}_metadata.json"
        write_json(meta_path, meta)
        fields = [c["fieldName"] for c in meta["columns"] if not c["fieldName"].startswith(":@")]
        rows, pages = _fetch_all(dataset_id)
        data_path = run_dir / f"{name}_{dataset_id}.csv.gz"
        with data_path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
                writer = csv.DictWriter(text, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    # Point columns arrive as GeoJSON objects; keep them as JSON text.
                    writer.writerow({f: json.dumps(row[f]) if isinstance(row.get(f), dict) else row.get(f, "")
                                     for f in fields})
        updated = meta.get("rowsUpdatedAt")
        records.append({
            "dataset_id": dataset_id, "title": meta.get("name"), "rows": len(rows), "query_pages": pages,
            "rows_updated_at_utc": datetime.fromtimestamp(updated, timezone.utc).isoformat() if updated else None,
            "path": data_path.name, "sha256": sha256(data_path),
            "metadata_path": meta_path.name, "metadata_sha256": sha256(meta_path),
        })
        print(f"{dataset_id} ({meta.get('name')}): {len(rows):,} rows", flush=True)
    write_json(run_dir / "manifest.json", {"finished_at_utc": _now(), "host": HOST, "sources": records})
    print(f"Manifest: {run_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
