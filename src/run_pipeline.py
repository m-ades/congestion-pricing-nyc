# run phase 1 from frozen inputs: build, analyze, reconcile, publish, then execute notebooks/results.ipynb
# the data pulls need the network and run separately, first

from __future__ import annotations

import subprocess
import sys
import time

from common import PROJECT_DIR

SRC = PROJECT_DIR / "src"
STEPS = [
    [sys.executable, str(SRC / "build_station_day.py")],
    [sys.executable, str(SRC / "analyze_entries.py")],
    [sys.executable, str(SRC / "reconcile_benchmarks.py")],
    [sys.executable, str(SRC / "publish_results.py")],
    [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
     "--ExecutePreprocessor.timeout=600", str(PROJECT_DIR / "notebooks" / "results.ipynb")],
]


def main() -> None:
    for command in STEPS:
        started = time.time()
        print(f"\n$ {' '.join(command)}", flush=True)
        subprocess.run(command, check=True, cwd=PROJECT_DIR)
        print(f"  done in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
