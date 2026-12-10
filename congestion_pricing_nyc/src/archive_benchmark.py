"""Archive a published benchmark file that had to be downloaded by hand or by another tool.

Some MTA documents can't be fetched by the pipeline (the site refuses scripted downloads). This script copies such
a file into data/benchmarks/<UTC time>/, records where it came from, and writes its SHA-256 checksum, so later
steps read a fixed, verifiable copy.

Example:
    python src/archive_benchmark.py --file ~/Downloads/report.pdf \
        --source-url https://www.mta.info/document/195631 --title "MTA first-year CRZ report" \
        --retrieved-by "browser download"
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime, timezone
from pathlib import Path

from common import WORKSPACE, sha256, write_json

BENCHMARK_DIR = WORKSPACE / "data" / "benchmarks"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--retrieved-by", required=True, help="How the file was obtained.")
    parser.add_argument("--name", help="File name to store it under. Default: the original name.")
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = BENCHMARK_DIR / stamp
    run_dir.mkdir(parents=True)
    target = run_dir / (args.name or args.file.name)
    shutil.copyfile(args.file, target)
    write_json(run_dir / "manifest.json", {
        "archived_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": args.title, "source_url": args.source_url, "retrieved_by": args.retrieved_by,
        "path": target.name, "bytes": target.stat().st_size, "sha256": sha256(target),
    })
    print(f"Archived {target}")


if __name__ == "__main__":
    main()
