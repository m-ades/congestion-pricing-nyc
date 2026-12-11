"""Package the frozen inputs as a versioned archive for sharing (for example on Zenodo or as a GitHub release).

It writes one .tar.gz per input to outputs/archive/<version>/, plus SHA256SUMS:

- Phase 1: the subway pull, the reference tables, and each benchmark folder.
- Extensions (added in v1.1.0): each OD run the OD analysis reads (the newest finished run for each year), the bus
  pull the bus analysis reads, and the two covariate snapshots that the bus stop assignment and the NTA maps check
  by checksum (MTA Bus Stops and 2020 NTA boundaries), with the master manifest that records their queries and
  checksums. Other covariate snapshots aren't used by the code, so they aren't packaged.

It also writes data_archive/<version>.sha256 and data_archive/<version>.json in the repo, so anyone who downloads
the archive can check it. Archives are byte-for-byte reproducible: an input packaged again gets the same checksum.
Each archive unpacks to its own folder under the workspace's data/ folder, for example frozen_od/<UTC time>/.

outputs/archive/<version>/deposit/ is the set meant for a public deposit: the open-data archives (everything except
the benchmark folders), their SHA256SUMS, a README.md for the deposit page, and EXTERNAL_DOCUMENTS.json. The MTA
documents in the benchmark folders are MTA publications, not open data, so they're listed there with their source
links and checksums instead of being redistributed.

Nothing is uploaded: uploading is a separate, manual step.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from analyze_bus import latest_run as latest_bus_run
from analyze_od import latest_runs as latest_od_runs
from assign_bus_stops import MASTER_MANIFEST, NTA_FILE, SNAPSHOTS, STOPS_FILE, _manifest_sha256
from common import OUTPUT_DIR, PROJECT_DIR, WORKSPACE, sha256, write_json


def _with_manifest(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if (p / "manifest.json").is_file())


def _folder_input(kind: str, folder: Path) -> dict:
    """One archive per run folder, holding every finished file in it."""
    return {"kind": kind, "name": f"cpn_{kind}_{folder.name}.tar.gz", "folder": folder, "base": folder.parent.parent,
            "files": sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.endswith(".part")),
            "manifest": folder / "manifest.json"}


def _covariates_input() -> dict:
    """The two snapshots the code reads, checked against the master manifest, and the manifest itself."""
    for name in (STOPS_FILE, NTA_FILE):
        if sha256(SNAPSHOTS / name) != _manifest_sha256(name):
            raise ValueError(f"Checksum mismatch: {SNAPSHOTS / name}")
    stamp = MASTER_MANIFEST.stem.rsplit("_", 1)[-1]
    return {"kind": "covariates", "name": f"cpn_covariates_{stamp}.tar.gz", "folder": None,
            "base": SNAPSHOTS.parent.parent, "files": sorted([MASTER_MANIFEST, SNAPSHOTS / STOPS_FILE,
                                                              SNAPSHOTS / NTA_FILE]),
            "manifest": MASTER_MANIFEST}


def _tar(files: list[Path], base: Path, target: Path) -> None:
    """Write a byte-for-byte reproducible .tar.gz: fixed member order, owners, times, and gzip header."""
    def reset(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        return info

    # tarfile's own "w:gz" mode stamps the current time into the gzip header, so open the gzip stream here.
    with target.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=9,
                                                 mtime=0) as zipped, \
            tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(base)), filter=reset)


# Open data from data.ny.gov and NYC Open Data; the MTA documents in the benchmark folders are linked, not
# redistributed.
PUBLIC_KINDS = ("subway", "reference", "od", "bus", "covariates")


def _month_name(month: str) -> str:
    return datetime.strptime(month, "%Y-%m").strftime("%B %Y")


def _month_span(first: str, last: str) -> str:
    """For example "January to October 2026", or "January 2024 to October 2026" across years."""
    start, end = _month_name(first), _month_name(last)
    if first[:4] == last[:4]:
        start = start.rsplit(" ", 1)[0]
    return f"{start} to {end}"


def _od_row(item: dict) -> str:
    settings = json.loads((item["folder"] / "run_settings.json").read_text())
    years = sorted(settings["years"])
    datasets = ", ".join(f"{year} `{settings['datasets'][str(year)]}`" for year in years)
    months = sorted(settings["months"])
    span = (f"{years[0]} to {years[-1]}" if months == list(range(1, 13)) else
            _month_span(f"{years[0]}-{months[0]:02d}", f"{years[-1]}-{months[-1]:02d}"))
    return (f"| `{item['name']}` | MTA Subway Origin-Destination Ridership Estimate ({datasets}), {span}, summed on "
            f"the data.ny.gov server for each month and day of week by hour and origin or destination complex: all "
            f"trips, and trips to or from the 65 station complexes inside the zone; a control total for each slice; "
            f"complex names; dataset metadata; and `manifest.json`. |")


def _bus_row(item: dict) -> str:
    settings = json.loads((item["folder"] / "run_settings.json").read_text())
    months = sorted(settings["months"])
    return (f"| `{item['name']}` | MTA Bus Stop Ridership Estimates: Beginning 2024 (`{settings['dataset_id']}`), "
            f"{_month_span(months[0], months[-1])}, summed on the data.ny.gov server for each month "
            f"into tables by weekday and hour, by stop, and by route and trip type, for all stops and for the stops "
            f"inside the zone; a control total for each month; dataset metadata; and `manifest.json`. |")


def _deposit_readme(version: str, items: list[dict], external: list[dict]) -> str:
    by_kind = {}
    for item in items:
        by_kind.setdefault(item["kind"], []).append(item)
    subway = by_kind["subway"][0]
    settings = json.loads((subway["folder"] / "run_settings.json").read_text())
    last_day = (datetime.fromisoformat(settings["end_exclusive"]) - timedelta(days=1)).date().isoformat()
    covariates = by_kind["covariates"][0]["name"]
    rows = [f"| `{subway['name']}` | MTA Subway Hourly Ridership (`wujg-7c2s` through 2024, `5wq4-mkjj` from 2025), "
            f"summed on the data.ny.gov server to station complex x day x payment method x fare class, one file per "
            f"month, {settings['start_inclusive']} to {last_day}; station names and coordinates as reported each "
            f"month; the MTA Central Business District Geofence (`srxy-5nxn`); MTA Daily Ridership and Traffic "
            f"(`sayj-mze2`); dataset metadata; and `manifest.json` with every query, control total, and file "
            f"checksum. |",
            f"| `{by_kind['reference'][0]['name']}` | MTA Subway Entrances and Exits: 2024 (`i9wp-a4ja`) and MTA "
            f"Subway Stations (`39hk-dx4f`), with metadata and `manifest.json`. |",
            *[_od_row(item) for item in by_kind["od"]],
            *[_bus_row(item) for item in by_kind["bus"]],
            f"| `{covariates}` | Two source snapshots that the bus stop assignment and the neighborhood maps check "
            f"by SHA-256: MTA Bus Stops (`2ucp-7wg5`, every route, direction, and stop version, from data.ny.gov) "
            f"and 2020 Neighborhood Tabulation Areas (`9nt8-h7nd`, boundaries, from NYC Open Data). Also the "
            f"collection's master manifest, which records each snapshot's query, row count, and checksum; it also "
            f"lists snapshots that aren't included here. |",
            f"| `SHA256SUMS` | SHA-256 checksums of the archives. |",
            f"| `EXTERNAL_DOCUMENTS.json` | The MTA documents the analysis also used, which aren't included. |"]
    documents = "\n".join(f"- {d['title']}. Source: {d['source_url']}. Saved by the project as `{d['file_name']}`, "
                          f"{d['bytes']:,} bytes, SHA-256 `{d['sha256']}`." for d in external)
    files = "\n".join(rows)
    return f"""# NYC subway and bus ridership inside and outside the Congestion Relief Zone: frozen inputs ({version})

This deposit holds the frozen open-data inputs of an analysis of subway entries at station complexes inside and
outside Manhattan's Congestion Relief Zone, before and after vehicle tolling began on January 5, 2025. It also holds
the inputs of two extensions: subway trips between the zone and the rest of the system (origin-destination
estimates), and bus boardings at stops inside and outside the zone.

## Files

| File | Contents |
| --- | --- |
{files}

Each archive unpacks to its own folder: `frozen/`, `reference/`, `frozen_od/`, `frozen_bus/`, or
`covariates/snapshots/`. To use the archives with the project's code, extract them in the workspace's `data/`
folder.

## Check the files

To check the archives after you download them, run `sha256sum -c SHA256SUMS` in the download folder. Inside each
run archive, `manifest.json` lists the SHA-256 checksum of every file. Each part of a pull was checked at download
against an independent control total, recorded in its `chunks/<month>.json`:

- Subway: the ungrouped sum of ridership, transfers, and records for each month.
- Origin-destination: the ungrouped sum and row count for each month and day of week. The tables for all trips
  must add up to it, and the tables for trips to or from the zone must agree with each other.
- Bus: boardings, rows, and rows with a value for each month and weekday. The tables for all stops must add up to
  it, and the tables for stops inside the zone must add up to the stop table at those stops.

The covariate snapshots are checked against the checksums in the master manifest.

## Documents not included

The analysis also used the following MTA documents, from mta.info and from the dataset pages on data.ny.gov.
They're MTA publications rather than data tables, so they aren't redistributed here. To use them, download them
from their source links and compare their checksums. If the MTA has since changed a document, its checksum won't
match.

{documents}

## Source and terms

The subway, origin-destination, bus ridership, and bus stop data were published by the Metropolitan Transportation
Authority (MTA) on data.ny.gov, and the dataset metadata credits the MTA (https://www.mta.info/open-data). The 2020
Neighborhood Tabulation Areas were published on NYC Open Data (data.cityofnewyork.us), and the dataset metadata
credits the NYC Department of City Planning. The files are saved query results. Most tables were summed on the
server, and the manifests record every query. Check each publisher's open-data terms before you reuse the data.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", required=True, help="Archive version label, for example v1.1.0.")
    args = parser.parse_args()
    # The newest subway pull and reference run; every benchmark folder (each holds a different document); the OD
    # runs and the bus pull that the analyses read; the covariate snapshots the code checks.
    items = [_folder_input("subway", _with_manifest(WORKSPACE / "data" / "frozen")[-1]),
             _folder_input("reference", _with_manifest(WORKSPACE / "data" / "reference")[-1]),
             *[_folder_input("benchmarks", p) for p in _with_manifest(WORKSPACE / "data" / "benchmarks")],
             *[_folder_input("od", p) for p in latest_od_runs()],
             _folder_input("bus", latest_bus_run()),
             _covariates_input()]
    out = OUTPUT_DIR / "archive" / args.version
    out.mkdir(parents=True, exist_ok=False)
    sums, record = [], {"version": args.version, "created_at_utc": datetime.now(timezone.utc).isoformat(
        timespec="seconds"), "files": {}}
    for item in items:
        target = out / item["name"]
        _tar(item["files"], item["base"], target)
        digest = sha256(target)
        sums.append(f"{digest}  {target.name}")
        source = ({"source_folder": str(item["folder"].relative_to(WORKSPACE))} if item["folder"] else
                  {"source_files": [str(p.relative_to(WORKSPACE)) for p in item["files"]]})
        record["files"][target.name] = {**source, "sha256": digest, "bytes": target.stat().st_size,
                                        "source_manifest_sha256": sha256(item["manifest"])}
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    deposit = out / "deposit"
    deposit.mkdir()
    deposit_sums, external = [], []
    for item in items:
        name = item["name"]
        if item["kind"] in PUBLIC_KINDS:
            os.link(out / name, deposit / name)  # a hard link: the same bytes, no second copy
            deposit_sums.append(f"{record['files'][name]['sha256']}  {name}")
        else:
            manifest = json.loads(item["manifest"].read_text())
            external.append({"title": manifest["title"], "source_url": manifest["source_url"],
                             "file_name": manifest["path"], "bytes": manifest["bytes"],
                             "sha256": manifest["sha256"], "in_local_archive": name})
    (deposit / "SHA256SUMS").write_text("\n".join(deposit_sums) + "\n")
    write_json(deposit / "EXTERNAL_DOCUMENTS.json", external)
    (deposit / "README.md").write_text(_deposit_readme(args.version, items, external))
    record["deposit"] = {"files": [line.split()[1] for line in deposit_sums], "external_documents": external,
                         "readme_sha256": sha256(deposit / "README.md"), "uploaded": False}
    repo_dir = PROJECT_DIR / "data_archive"
    repo_dir.mkdir(exist_ok=True)
    (repo_dir / f"{args.version}.sha256").write_text("\n".join(sums) + "\n")
    write_json(repo_dir / f"{args.version}.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
