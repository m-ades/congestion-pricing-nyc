import gzip
import csv
import itertools
import re
from collections import defaultdict

import pytest

import fetch_bus as fb


def _source_rows():
    """Synthetic source rows: two inside stops, one outside stop, one stop not in the assignments."""
    rows = []
    stops = {"101": "M1", "102": "M1", "201": "M2", "999": "M2"}
    for n, (day, hour, (stop, route), trip) in enumerate(
            itertools.product(fb.DAYS, ["07", "08"], stops.items(), ["local", "limited"])):
        value = None if n % 7 == 3 else (n % 11) + (0.5 if n % 5 == 0 else 0)
        rows.append({"weekday": day, "hour": hour, "stop_id": stop, "route_id": route, "trip_type": trip,
                     "estimated_ridership": value})
    # One group whose values are all NULL: stop 201 has no data on Sundays at 07, limited.
    for row in rows:
        if (row["stop_id"], row["weekday"], row["hour"], row["trip_type"]) == ("201", "Sunday", "07", "limited"):
            row["estimated_ridership"] = None
    return rows


def _fake_grouped(source):
    def grouped(keys, where):
        rows = source
        day = re.search(r"weekday = '(\w+)'", where)
        if day:
            rows = [r for r in rows if r["weekday"] == day.group(1)]
        chunk = re.search(r"stop_id in \(([^)]*)\)", where)
        if chunk:
            wanted = {s.strip("'") for s in chunk.group(1).split(",")}
            rows = [r for r in rows if r["stop_id"] in wanted]
        groups = defaultdict(list)
        for r in rows:
            groups[tuple(r[k] for k in keys)].append(r["estimated_ridership"])
        out = []
        for key, values in sorted(groups.items()):
            row = dict(zip(keys, key))
            present = [v for v in values if v is not None]
            if present:
                row[fb.VALUE] = str(sum(present))
            row[fb.COUNT] = str(len(values))
            row[fb.NONNULL] = str(len(present))
            out.append(row)
        return out, [{"url": f"fake?{where}", "rows": len(out)}]
    return grouped


def _tables(source, inside):
    grouped = _fake_grouped(source)
    tables = {}
    for kind in ("control", "hour_all", "route_all"):
        tables[kind] = fb._normalize(grouped(fb.TABLES[kind], "m")[0], "2024-01", kind)
    tables["stop"] = []
    for day in fb.DAYS:
        tables["stop"] += fb._normalize(grouped(fb.TABLES["stop"], f"m AND weekday = '{day}'")[0], "2024-01", "stop")
    for kind in fb.INSIDE_TABLES:
        tables[kind] = []
        for number, chunk in enumerate(fb.stop_chunks(sorted(inside), size=1)):
            rows = grouped(fb.TABLES[kind], f"m AND {fb.stop_filter(chunk)}")[0]
            tables[kind] += fb._normalize(rows, "2024-01", kind, number)
    return tables


def test_months_between_crosses_years():
    assert fb.months_between("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]
    assert fb.months_between("2024-01", "2024-01") == ["2024-01"]


def test_stop_chunks_and_filter():
    chunks = fb.stop_chunks([str(i) for i in range(7)], size=3)
    assert [len(c) for c in chunks] == [3, 3, 1]
    assert fb.stop_filter(["1", "22"]) == "stop_id in ('1','22')"
    with pytest.raises(ValueError):
        fb.stop_chunks(["1", "2'; drop"])
    assert fb.month_where("2025-03") == "month = '2025-03-01T00:00:00'"


def test_check_month_passes_and_reports():
    inside = {"101", "102"}
    tables = _tables(_source_rows(), inside)
    summary = fb.check_month("2024-01", tables, inside, known={"101", "102", "201"})
    assert summary["stops"] == 4 and summary["inside_stops_with_rows"] == 2
    assert summary["stops_not_in_assignments"] == ["999"]
    assert set(summary["control"]) == set(fb.DAYS)
    assert summary["hours"] == ["07", "08"]
    # The all-NULL group is kept with an empty boardings field.
    empty = [r for r in tables["route_all"] if r[fb.VALUE] == ""]
    assert not empty  # route totals mix stops, so no route group is all NULL
    stop_201_sunday = next(r for r in tables["stop"] if (r["stop_id"], r["weekday"]) == ("201", "Sunday"))
    assert int(stop_201_sunday[fb.NONNULL]) < int(stop_201_sunday[fb.COUNT])


@pytest.mark.parametrize("kind", ["hour_all", "stop", "route_all", "hour_inside", "route_inside"])
def test_check_month_rejects_a_changed_value(kind):
    inside = {"101", "102"}
    tables = _tables(_source_rows(), inside)
    row = next(r for r in tables[kind] if r[fb.VALUE])
    row[fb.VALUE] = str(float(row[fb.VALUE]) + 1)
    with pytest.raises(ValueError):
        fb.check_month("2024-01", tables, inside, known={"101", "102", "201"})


def test_check_month_rejects_repeated_keys_and_missing_weekdays():
    inside = {"101", "102"}
    tables = _tables(_source_rows(), inside)
    tables["hour_all"].append(dict(tables["hour_all"][0], **{fb.VALUE: "0", fb.COUNT: "0", fb.NONNULL: "0"}))
    with pytest.raises(ValueError, match="repeated"):
        fb.check_month("2024-01", tables, inside, known=set())
    source = [r for r in _source_rows() if r["weekday"] != "Sunday"]
    with pytest.raises(ValueError, match="weekdays"):
        fb.check_month("2024-01", _tables(source, inside), inside, known=set())


def test_fetch_month_writes_checked_files(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "_grouped", _fake_grouped(_source_rows()))
    monkeypatch.setattr(fb, "STOP_CHUNK", 1)
    for folder in ("raw", "chunks"):
        (tmp_path / folder).mkdir()
    record = fb._fetch_month(tmp_path, "2024-01", ["101", "102"], {"101", "102", "201"})
    assert record["checks_passed"] and record["source_rows"] == len(_source_rows())
    assert set(record["files"]) == set(fb.TABLES)
    with gzip.open(tmp_path / record["files"]["hour_inside"]["path"], "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {r["stop_chunk"] for r in rows} == {"0", "1"}
    assert list(rows[0]) == fb.table_fields("hour_inside")
    assert (tmp_path / "chunks" / "2024-01.json").is_file()
