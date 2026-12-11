"""Shared paths and helpers for the congestion pricing pipeline.

Data and outputs live outside the Git repo, in the workspace folder that contains it. Set CPN_WORKSPACE to use a
different workspace, for example when an independent analyst reruns the pipeline elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parent
WORKSPACE = Path(os.environ.get("CPN_WORKSPACE", REPO_ROOT.parent)).resolve()
FROZEN_DIR = WORKSPACE / "data" / "frozen"
OUTPUT_DIR = WORKSPACE / "outputs"
USER_AGENT = "cpn-research-pipeline/2.0"


def request_bytes(url: str, *, accept: str, timeout: int = 180, attempts: int = 6) -> bytes:
    """Fetch a public URL, retrying throttling, server errors, resets, and timeouts with backoff."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            with urlopen(Request(url, headers={"Accept": accept, "User-Agent": USER_AGENT}), timeout=timeout) as resp:
                return resp.read()
        except HTTPError as exc:
            last_error = exc
            if exc.code < 500 and exc.code != 429:
                break
        except (URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
        if attempt < attempts - 1:
            time.sleep(min(5 * 2**attempt, 120))
    raise RuntimeError(f"Could not retrieve {url}: {last_error}") from last_error


def socrata_json(host: str, dataset_id: str, params: dict, attempts: int = 6) -> tuple[list, str]:
    """Run one SoQL query and return (rows, url)."""
    url = f"https://{host}/resource/{dataset_id}.json?{urlencode(params)}"
    payload = json.loads(request_bytes(url, accept="application/json", attempts=attempts))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON row list from {url}")
    return payload, url


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)
