"""Package the frozen inputs as a versioned archive for sharing (for example on Zenodo or as a GitHub release).

It writes one .tar.gz per input folder (the subway pull, the reference tables, and each benchmark folder) to
outputs/archive/<version>/, plus SHA256SUMS. It also writes data_archive/<version>.sha256 and
data_archive/<version>.json in the repo, so anyone who downloads the archive can check it.

outputs/archive/<version>/deposit/ is the set meant for a public deposit (Zenodo): only the open-data archives
(the subway pull and the reference tables, from data.ny.gov), their SHA256SUMS, a README.md for the deposit page,
and EXTERNAL_DOCUMENTS.json. The MTA documents in the benchmark folders are MTA publications, not open data, so
they're listed there with their source links and checksums instead of being redistributed.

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

from common import OUTPUT_DIR, PROJECT_DIR, WORKSPACE, sha256, write_json


def _with_manifest(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if (p / "manifest.json").is_file())


def _tar(source: Path, target: Path) -> None:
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
        for path in sorted(source.rglob("*")):
            if path.is_file() and not path.name.endswith(".part"):
                archive.add(path, arcname=str(path.relative_to(source.parent.parent)), filter=reset)


PUBLIC_KINDS = ("subway", "reference")  # open data from data.ny.gov; MTA documents are linked, not redistributed


def _deposit_readme(version: str, folders: list[tuple[str, Path]], external: list[dict]) -> str:
    subway = dict(folders)["subway"]
    settings = json.loads((subway / "run_settings.json").read_text())
    last_day = (datetime.fromisoformat(settings["end_exclusive"]) - timedelta(days=1)).date().isoformat()
    names = {kind: f"cpn_{kind}_{folder.name}.tar.gz" for kind, folder in folders if kind in PUBLIC_KINDS}
    documents = "\n".join(f"- {d['title']}. Source: {d['source_url']}. Saved by the project as `{d['file_name']}`, "
                          f"{d['bytes']:,} bytes, SHA-256 `{d['sha256']}`." for d in external)
    return f"""# NYC subway entries inside and outside the Congestion Relief Zone: frozen inputs ({version})

This deposit holds the frozen open-data inputs of an analysis of subway entries at station complexes inside and
outside Manhattan's Congestion Relief Zone, before and after vehicle tolling began on January 5, 2025.

## Files

| File | Contents |
| --- | --- |
| `{names["subway"]}` | MTA Subway Hourly Ridership (`wujg-7c2s` through 2024, `5wq4-mkjj` from 2025), summed on the data.ny.gov server to station complex x day x payment method x fare class, one file per month, {settings["start_inclusive"]} to {last_day}; station names and coordinates as reported each month; the MTA Central Business District Geofence (`srxy-5nxn`); MTA Daily Ridership and Traffic (`sayj-mze2`); dataset metadata; and `manifest.json` with every query, control total, and file checksum. |
| `{names["reference"]}` | MTA Subway Entrances and Exits: 2024 (`i9wp-a4ja`) and MTA Subway Stations (`39hk-dx4f`), with metadata and `manifest.json`. |
| `SHA256SUMS` | SHA-256 checksums of the two archives. |
| `EXTERNAL_DOCUMENTS.json` | The MTA documents the analysis also used, which aren't included. |

## Check the files

To check the archives after you download them, run `sha256sum -c SHA256SUMS` in the download folder. Inside each
archive, `manifest.json` lists the SHA-256 checksum of every file. Each monthly subway file was checked at download
against an independent control total (the ungrouped sum of ridership, transfers, and records for that month),
recorded in its `chunks/<month>.json`.

## Documents not included

The analysis also used two documents from mta.info. They're MTA publications rather than open data, so they aren't
redistributed here. To use them, download them from the MTA and compare their checksums. If the MTA has since
changed a document, its checksum won't match.

{documents}

## Source and terms

All data in this deposit were published by the Metropolitan Transportation Authority (MTA) on data.ny.gov, and
the dataset metadata credits the MTA (https://www.mta.info/open-data). The files are saved query results. The
hourly subway records were summed on the server, and each month's station attributes were queried in 7-day windows
and merged; the manifests record every query. Check the MTA's open-data terms before you reuse the data.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Archive version label, for example v1.0.0.")
    args = parser.parse_args()
    # The newest subway pull and reference run; every benchmark folder (each holds a different document).
    folders = [("subway", _with_manifest(WORKSPACE / "data" / "frozen")[-1]),
               ("reference", _with_manifest(WORKSPACE / "data" / "reference")[-1]),
               *[("benchmarks", p) for p in _with_manifest(WORKSPACE / "data" / "benchmarks")]]
    out = OUTPUT_DIR / "archive" / args.version
    out.mkdir(parents=True, exist_ok=False)
    sums, record = [], {"version": args.version, "created_at_utc": datetime.now(timezone.utc).isoformat(
        timespec="seconds"), "files": {}}
    for kind, folder in folders:
        target = out / f"cpn_{kind}_{folder.name}.tar.gz"
        _tar(folder, target)
        digest = sha256(target)
        sums.append(f"{digest}  {target.name}")
        record["files"][target.name] = {"source_folder": str(folder.relative_to(WORKSPACE)), "sha256": digest,
                                        "bytes": target.stat().st_size,
                                        "source_manifest_sha256": sha256(folder / "manifest.json")}
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")

    deposit = out / "deposit"
    deposit.mkdir()
    deposit_sums, external = [], []
    for kind, folder in folders:
        name = f"cpn_{kind}_{folder.name}.tar.gz"
        if kind in PUBLIC_KINDS:
            os.link(out / name, deposit / name)  # a hard link: the same bytes, no second copy
            deposit_sums.append(f"{record['files'][name]['sha256']}  {name}")
        else:
            manifest = json.loads((folder / "manifest.json").read_text())
            external.append({"title": manifest["title"], "source_url": manifest["source_url"],
                             "file_name": manifest["path"], "bytes": manifest["bytes"],
                             "sha256": manifest["sha256"], "in_local_archive": name})
    (deposit / "SHA256SUMS").write_text("\n".join(deposit_sums) + "\n")
    write_json(deposit / "EXTERNAL_DOCUMENTS.json", external)
    (deposit / "README.md").write_text(_deposit_readme(args.version, folders, external))
    record["deposit"] = {"files": [line.split()[1] for line in deposit_sums], "external_documents": external,
                         "readme_sha256": sha256(deposit / "README.md"), "uploaded": False}
    repo_dir = PROJECT_DIR / "data_archive"
    repo_dir.mkdir(exist_ok=True)
    (repo_dir / f"{args.version}.sha256").write_text("\n".join(sums) + "\n")
    write_json(repo_dir / f"{args.version}.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
