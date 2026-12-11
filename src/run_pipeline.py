"""Run phase 1 from frozen inputs to the published results and the executed results notebook.

Steps, in order (each stops the run if it fails):
1. build_station_day.py: station-day panel and zone assignments from the newest finished subway pull.
2. analyze_entries.py: estimates, event study, sensitivity checks, and charts.
3. reconcile_benchmarks.py: comparison with MTA Daily Ridership and the official annual ridership.
4. publish_results.py: copy the curated files into results/.
5. Execute notebooks/results.ipynb from top to bottom, in place.

The data pulls (fetch_data.py, fetch_reference.py) need the network and are run separately, before this.
"""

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
