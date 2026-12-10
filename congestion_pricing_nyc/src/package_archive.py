"""Package the frozen inputs as a versioned archive for sharing (for example on Zenodo or as a GitHub release).

It writes one .tar.gz per input folder (the subway pull, the reference tables, and each benchmark folder) to
outputs/archive/<version>/, plus SHA256SUMS. It also writes data_archive/<version>.sha256 and
data_archive/<version>.json in the repo, so anyone who downloads the archive can check it. Nothing is uploaded:
uploading is a separate, manual step.
"""

from __future__ import annotations

import argparse
import gzip
import json
import tarfile
from datetime import datetime, timezone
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
    repo_dir = PROJECT_DIR / "data_archive"
    repo_dir.mkdir(exist_ok=True)
    (repo_dir / f"{args.version}.sha256").write_text("\n".join(sums) + "\n")
    write_json(repo_dir / f"{args.version}.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
