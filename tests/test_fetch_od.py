import http.client
import re
from collections import Counter, defaultdict
from decimal import Decimal

import pytest

import fetch_od
from fetch_od import COUNT, VALUE, check_slice

INSIDE = {1, 2}


def _synthetic_pairs():
    """Pair-level OD rows for one day of week: 4 complexes (1 and 2 inside), 3 hours, values with 4 decimals."""
    pairs = []
    for origin in (1, 2, 3, 4):
        for destination in (1, 2, 3, 4):
            if (origin, destination) == (4, 3):
                continue  # an unpopulated pair, as in the real tables
            for hour in (0, 1, 2):
                value = Decimal(origin * 10 + destination) + Decimal(hour) / 3
                pairs.append((origin, destination, hour, value.quantize(Decimal("0.0001"))))
    return pairs


def _group(pairs, key_index, restrict_index=None):
    sums = defaultdict(lambda: [Decimal(0), 0])
    for pair in pairs:
        if restrict_index is not None and pair[restrict_index] not in INSIDE:
            continue
        cell = sums[(pair[key_index], pair[2])]
        cell[0] += pair[3]
        cell[1] += 1
    name = "origin_station_complex_id" if key_index == 0 else "destination_station_complex_id"
    return [{name: str(k), "day_of_week": "Monday", "hour_of_day": str(h), VALUE: str(v), COUNT: str(n)}
            for (k, h), (v, n) in sorted(sums.items())]


def _tables(pairs):
    return {"origin_all": _group(pairs, 0), "origin_to_inside": _group(pairs, 0, 1),
            "dest_from_inside": _group(pairs, 1, 0), "dest_all": _group(pairs, 1)}


def _control(pairs):
    return {"day_of_week": "Monday", VALUE: str(sum(p[3] for p in pairs)), COUNT: str(len(pairs))}


def test_check_slice_returns_the_four_flow_classes():
    pairs = _synthetic_pairs()
    classes = check_slice("test", _control(pairs), _tables(pairs), INSIDE)
    want = defaultdict(Decimal)
    for origin, destination, _, value in pairs:
        name = f"{'inside' if origin in INSIDE else 'outside'}_to_{'inside' if destination in INSIDE else 'outside'}"
        want[name] += value
    assert {k: Decimal(v) for k, v in classes.items()} == dict(want)
    assert sum(Decimal(v) for v in classes.values()) == Decimal(_control(pairs)[VALUE])


@pytest.mark.parametrize("kind", ["origin_all", "origin_to_inside", "dest_from_inside", "dest_all"])
def test_check_slice_rejects_a_table_that_disagrees(kind):
    pairs = _synthetic_pairs()
    tables = _tables(pairs)
    tables[kind][0][COUNT] = str(int(tables[kind][0][COUNT]) + 1)
    with pytest.raises(ValueError):
        check_slice("test", _control(pairs), tables, INSIDE)


def test_check_slice_rejects_a_wrong_control_total():
    pairs = _synthetic_pairs()
    control = _control(pairs)
    control[VALUE] = str(Decimal(control[VALUE]) + Decimal("0.5"))
    with pytest.raises(ValueError, match="control"):
        check_slice("test", control, _tables(pairs), INSIDE)


def test_check_slice_rejects_a_mixed_day_of_week():
    pairs = _synthetic_pairs()
    tables = _tables(pairs)
    tables["dest_all"][0]["day_of_week"] = "Tuesday"
    with pytest.raises(ValueError, match="day_of_week"):
        check_slice("test", _control(pairs), tables, INSIDE)


def _hours(where):
    match = re.search(r"hour_of_day >= (\d+) AND hour_of_day < (\d+)", where)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 24)


def test_grouped_split_halves_failing_hour_ranges_and_tiles_the_day(monkeypatch):
    calls = Counter()

    def fake_socrata_json(host, dataset_id, params, attempts=6):
        first, end = _hours(params["$where"])
        calls[(first, end)] += 1
        assert "destination_station_complex_id in (1,2)" in params["$where"]
        if end - first > 6:
            raise RuntimeError("reset") from ConnectionResetError()
        return [{"hour_of_day": str(h)} for h in range(first, end)], f"url {first} {end}"

    monkeypatch.setattr(fetch_od, "socrata_json", fake_socrata_json)
    monkeypatch.setattr(fetch_od.time, "sleep", lambda seconds: None)
    params = fetch_od._grouped_params("origin_to_inside", [1, 2])
    rows, pages = fetch_od._grouped_split("x", params, "year = 2024 AND month = 1 AND day_of_week = 'Monday'")
    assert sorted(int(r["hour_of_day"]) for r in rows) == list(range(24))
    failures = [p for p in pages if "failed" in p]
    assert [f["hours"] for f in failures] == [[0, 24], [0, 12], [12, 24]]
    assert all(f["failed"] == "ConnectionResetError" for f in failures)
    assert calls == {(0, 24): fetch_od.QUICK_ATTEMPTS, (0, 12): fetch_od.QUICK_ATTEMPTS,
                     (12, 24): fetch_od.QUICK_ATTEMPTS, (0, 6): 1, (6, 12): 1, (12, 18): 1, (18, 24): 1}


def test_grouped_split_raises_when_a_single_hour_fails(monkeypatch):
    calls = []

    def always_fails(host, dataset_id, params, attempts=6):
        calls.append(params["$where"])
        raise RuntimeError("reset") from TimeoutError()

    monkeypatch.setattr(fetch_od, "socrata_json", always_fails)
    monkeypatch.setattr(fetch_od.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError):
        fetch_od._grouped_split("x", fetch_od._grouped_params("origin_all", [1]), "year = 2024", 5, 6)
    assert len(calls) == 6


def test_query_retries_a_response_cut_off_mid_body(monkeypatch):
    responses = [http.client.IncompleteRead(b"partial"), ([{"n": "1"}], "url")]

    def flaky(host, dataset_id, params, attempts=6):
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    sleeps = []
    monkeypatch.setattr(fetch_od, "socrata_json", flaky)
    monkeypatch.setattr(fetch_od.time, "sleep", sleeps.append)
    assert fetch_od._query("x", {}) == ([{"n": "1"}], "url")
    assert sleeps == [5]


def test_environment_records_this_repository_commit():
    """The frozen fetch_data lookup runs one folder up, which isn't the repository any more."""
    import subprocess

    from common import PROJECT_DIR
    head = subprocess.run(["git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode != 0:
        pytest.skip("not run from a Git checkout")
    env = fetch_od._environment()
    assert env["git_commit"] == head.stdout.strip()
    assert isinstance(env["src_has_uncommitted_changes"], bool)
    assert "fetch_od.py" in env["script_sha256"]
