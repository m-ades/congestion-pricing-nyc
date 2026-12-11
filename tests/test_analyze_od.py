import json
from datetime import date

import pandas as pd
import pytest

import analyze_od as od

GROUPS = {1: "inside", 2: "inside", 3: "outside_manhattan", 4: "outside_other_borough"}
INSIDE = {1, 2}


def _pairs(years=(2024, 2025), growth=1.10, monday_factor=1.0, hours=(7, 8, 12)):
    """Pair-level synthetic OD rows. Trips to inside complexes grow by `growth` in 2025; nothing else changes."""
    rows = []
    for year in years:
        for month in range(1, 13):
            for day in od.DAYS:
                for hour in hours:
                    for origin in GROUPS:
                        for destination in GROUPS:
                            if origin == destination:
                                continue
                            value = (origin * 10 + destination) * (1.5 if hour == 8 else 1.0)
                            value *= monday_factor if day == "Monday" else 1.0
                            if year == 2025 and destination in INSIDE:
                                value *= growth
                            rows.append((year, month, day, hour, origin, destination, value))
    return pd.DataFrame(rows, columns=["year", "month", "day_of_week", "hour_of_day", "o", "d", "v"])


def _tables(pairs):
    def grouped(frame, key, name):
        out = frame.groupby(["year", "month", "day_of_week", "hour_of_day", key]).agg(
            sum_avg_ridership=("v", "sum"), od_rows=("v", "size")).reset_index()
        return out.rename(columns={key: name})

    to_inside = pairs[pairs["d"].isin(INSIDE)]
    from_inside = pairs[pairs["o"].isin(INSIDE)]
    return {"origin_all": grouped(pairs, "o", od.ORIGIN), "origin_to_inside": grouped(to_inside, "o", od.ORIGIN),
            "dest_from_inside": grouped(from_inside, "d", od.DESTINATION),
            "dest_all": grouped(pairs, "d", od.DESTINATION)}


def test_day_counts():
    january = od.day_counts(date(2024, 1, 1), date(2024, 1, 31)).set_index("day_of_week")["days"]
    assert january.to_dict() == {"Friday": 4, "Monday": 5, "Saturday": 4, "Sunday": 4, "Thursday": 4,
                                 "Tuesday": 5, "Wednesday": 5}
    assert od.day_counts(date(2025, 1, 5), date(2025, 9, 30))["days"].sum() == 269
    assert od.day_counts(date(2024, 2, 1), date(2024, 2, 29))["days"].sum() == 29


def test_flow_classes_match_pair_level_sums():
    pairs = _pairs()
    flows = od.flow_table(_tables(pairs), GROUPS)
    cell = pairs[(pairs.year == 2025) & (pairs.month == 3) & (pairs.day_of_week == "Friday") & (pairs.hour_of_day == 8)]
    got = flows.loc[(2025, 3, "Friday", 8)]
    inside_o, inside_d = cell.o.isin(INSIDE), cell.d.isin(INSIDE)
    assert got["inside_to_inside"] == pytest.approx(cell[inside_o & inside_d].v.sum())
    assert got["outside_to_inside"] == pytest.approx(cell[~inside_o & inside_d].v.sum())
    assert got["inside_to_outside"] == pytest.approx(cell[inside_o & ~inside_d].v.sum())
    assert got["outside_to_outside"] == pytest.approx(cell[~inside_o & ~inside_d].v.sum())
    assert got["manhattan_outside_to_inside"] == pytest.approx(cell[(cell.o == 3) & inside_d].v.sum())
    assert got["ending_inside"] == pytest.approx(cell[inside_d].v.sum())
    assert got["all_trips"] == pytest.approx(cell.v.sum())


def test_flow_table_rejects_a_destination_side_that_disagrees():
    tables = _tables(_pairs())
    tables["dest_all"].loc[0, od.VALUE] += 5.0
    with pytest.raises(ValueError, match="disagree"):
        od.flow_table(tables, GROUPS)


def test_window_average_weights_each_day_of_week_by_its_days():
    pairs = _pairs(years=(2024,), monday_factor=2.0)
    flows = od.flow_table(_tables(pairs), GROUPS)
    average, days = od.window_average(flows, date(2024, 1, 1), date(2024, 1, 31))
    plain = pairs[(pairs.month == 1) & (pairs.day_of_week == "Tuesday")].v.sum()  # one ordinary day
    assert days == 31
    assert average["all_trips"] == pytest.approx((5 * 2 * plain + 26 * plain) / 31)  # 5 Mondays at double


def test_window_average_reports_missing_months():
    pairs = _pairs(years=(2024,))
    flows = od.flow_table(_tables(pairs[pairs.month != 3]), GROUPS)
    with pytest.raises(LookupError, match="2024-03"):
        od.window_average(flows, date(2024, 1, 5), date(2024, 9, 30))


def test_changes_recover_growth_into_the_zone_only():
    flows = od.flow_table(_tables(_pairs()), GROUPS)
    windows, skipped = od.window_table(flows, [2024, 2025])
    assert not skipped
    result = od.changes(windows).set_index(["window", "filter", "class"])
    for window in od.WINDOWS:
        for name in od.FILTERS:
            row = lambda cls: result.loc[(window, name, cls)]
            assert row("ending_inside")["change"] == pytest.approx(0.10)
            assert row("outside_to_inside")["change"] == pytest.approx(0.10)
            assert row("inside_to_outside")["change"] == pytest.approx(0.0, abs=1e-12)
            assert row("outside_to_outside")["change"] == pytest.approx(0.0, abs=1e-12)
            assert row("ending_inside")["change_relative_to_outside_to_outside"] == pytest.approx(0.10)
    bench = od.benchmark_table(od.changes(windows))
    mta = bench[(bench["from_year"] == 2024) & (bench["window"] == "jan5_sep30")]
    assert mta["this_project"].tolist() == pytest.approx([0.10, 0.10])


def test_hour_of_week_profile_is_the_average_at_each_hour():
    pairs = _pairs(years=(2024,))
    profile = od.hour_of_week(_tables(pairs), 2024).set_index(["station_complex_id", "day_of_week", "hour_of_day"])
    want = pairs[(pairs.o == 3) & (pairs.hour_of_day == 8) & (pairs.month == 1) & (pairs.day_of_week == "Sunday")].v.sum()
    assert profile.loc[(3, "Sunday", 8), "origin_trips"] == pytest.approx(want)
    assert profile.loc[(3, "Sunday", 3), "origin_trips"] == 0.0
    assert len(profile) == 4 * 7 * 24


def test_entries_reconciliation_ratio_is_one_when_entries_equal_od_origins():
    tables = _tables(_pairs(years=(2024,), hours=(8,)))
    days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    rows = []
    origin = tables["origin_all"].set_index(["month", "day_of_week", od.ORIGIN])[od.VALUE]
    for day in days:
        for complex_id in GROUPS:
            rows.append({"date": day.strftime("%Y-%m-%d"), "station_complex_id": complex_id,
                         "entries": origin[(day.month, day.day_name(), complex_id)]})
    station_day = pd.DataFrame(rows)
    station_day = station_day[~((station_day.station_complex_id == 4) & (station_day.date == "2024-06-10"))]
    merged, monthly = od.entries_reconciliation(tables["origin_all"], station_day, GROUPS)
    assert merged.loc[merged["complete"], "ratio"].tolist() == pytest.approx([1.0] * int(merged["complete"].sum()))
    june_4 = merged[(merged.month == 6) & (merged.station_complex_id == 4)]
    assert not june_4["complete"].iloc[0]
    assert set(monthly["zone"]) == {"inside", "outside"}


def test_charts_are_written_for_full_years(tmp_path):
    import charts_od

    flows = od.flow_table(_tables(_pairs(years=(2023, 2024, 2025))), GROUPS)
    tables = {"od_monthly.csv": od.monthly_table(flows),
              "od_hourly_profile.csv": od.hourly_profile(flows, [2023, 2024, 2025])}
    profile = tables["od_hourly_profile.csv"]
    assert {"change_2023_2024", "change_2024_2025"} <= set(profile.columns)
    changes = profile.loc[profile["class"] == "ending_inside", "change_2024_2025"].dropna()  # hours with trips
    assert len(changes) == 2 * 3 and changes.tolist() == pytest.approx([0.10] * 6)  # 2 day types x 3 hours
    charts_od.draw_all(tmp_path, tables)
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [
        "od_hourly_change_weekday.png", "od_hourly_change_weekend.png", "od_monthly_flows.png"]


def test_scaling_to_entries_restores_short_month_weekdays():
    pairs = _pairs(years=(2024,), hours=(8,))
    tables = _tables(pairs)
    origin = tables["origin_all"].set_index(["month", "day_of_week", od.ORIGIN])[od.VALUE]
    rows = []
    for day in pd.date_range("2024-01-01", "2024-12-31", freq="D"):
        # Entries exceed the OD averages by 25% on July Fridays, as if the published averages fell short there.
        boost = 1.25 if (day.month, day.day_name()) == (7, "Friday") else 1.0
        for complex_id in GROUPS:
            rows.append({"date": day.strftime("%Y-%m-%d"), "station_complex_id": complex_id,
                         "entries": boost * origin[(day.month, day.day_name(), complex_id)]})
    scale = od.entries_scale(tables["origin_all"], pd.DataFrame(rows), GROUPS)
    july_friday = (scale.month == 7) & (scale.day_of_week == "Friday")
    assert scale.loc[july_friday, "factor"].tolist() == pytest.approx([1.25, 1.25])
    assert scale.loc[~july_friday, "factor"].tolist() == pytest.approx([1.0] * int((~july_friday).sum()))
    flows = od.flow_table(tables, GROUPS)
    scaled = od.scaled_flows(flows, scale)
    hit = (flows.index.get_level_values("month") == 7) & (flows.index.get_level_values("day_of_week") == "Friday")
    assert (scaled[hit] / flows[hit]).stack().tolist() == pytest.approx([1.25] * int(hit.sum()) * len(od.CLASSES))
    assert scaled[~hit].to_numpy() == pytest.approx(flows[~hit].to_numpy())


def _write_run(folder, years, months, tables, assignments_sha="abc", complete=True):
    """A run folder in fetch_od.py's layout: one CSV per kind and month, listed with checksums in the manifest."""
    (folder / "raw").mkdir(parents=True)
    (folder / "run_settings.json").write_text(json.dumps(
        {"years": list(years), "assignments": {"sha256": assignments_sha}, "inside_complex_ids": sorted(INSIDE)}))
    chunks = []
    for year in years:
        for month in months:
            files = {}
            for kind in od.KIND_FILES:
                path = folder / "raw" / f"{kind}_{year}-{month:02d}.csv"
                table = tables[kind]
                table[(table["year"] == year) & (table["month"] == month)].to_csv(path, index=False)
                files[kind] = {"path": str(path.relative_to(folder)), "sha256": od.sha256(path)}
            chunks.append({"month": f"{year}-{month:02d}", "files": files})
    if complete:
        (folder / "manifest.json").write_text(json.dumps({"monthly_chunks": chunks}))
    return folder


def test_latest_runs_take_each_year_from_the_newest_finished_run(tmp_path):
    def run(name, years, complete=True):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "run_settings.json").write_text(json.dumps({"years": years}))
        if complete:
            (folder / "manifest.json").write_text("{}")
        return folder

    older = run("20261201T000000Z", [2024])
    main = run("20261210T191919Z", [2024, 2025, 2023])
    later = run("20261211T025609Z", [2026])
    run("20261212T000000Z", [2026], complete=False)
    assert od.latest_runs(folder=tmp_path) == [main, later]
    assert older not in od.latest_runs(folder=tmp_path)


def test_comparison_labels_name_each_toll_year():
    assert [od.comparison_label(y) for y in (2024, 2025, 2026)] == ["before the toll", "first toll year",
                                                                    "second toll year"]


def test_runs_combine_and_2026_is_compared_on_matching_months(tmp_path):
    pairs = _pairs(years=(2024, 2025, 2026))
    pairs = pairs[(pairs["year"] < 2026) | (pairs["month"] <= 10)]
    tables = _tables(pairs)
    first = _write_run(tmp_path / "20261210T191919Z", [2024, 2025], range(1, 13), tables)
    second = _write_run(tmp_path / "20261211T025609Z", [2026], range(1, 11), tables)
    combined, settings, provenance = od.load_runs([first, second])
    assert sorted(combined["origin_all"]["year"].unique()) == [2024, 2025, 2026]
    assert [r["years"] for r in provenance["od_runs"]] == [[2024, 2025], [2026]]
    assert provenance["od_run_complete"] and len(provenance["months"]) == 34
    windows, skipped = od.window_table(od.flow_table(combined, GROUPS), [2024, 2025, 2026])
    assert any(item.startswith("jan5_dec31 all_days 2026") for item in skipped)
    rows = od.changes(windows).set_index(["window", "filter", "class", "to_year"])
    second_year = rows.loc[("jan5_oct31", "all_days", "outside_to_inside", 2026)]
    assert second_year["comparison"] == "second toll year"
    assert second_year["change"] == pytest.approx(1 / 1.10 - 1)
    assert rows.loc[("jan5_oct31", "all_days", "outside_to_outside", 2026), "change"] == pytest.approx(0.0)


def test_runs_with_different_assignments_are_refused(tmp_path):
    tables = _tables(_pairs(years=(2025,)))
    first = _write_run(tmp_path / "a", [2025], range(1, 13), tables, assignments_sha="one")
    second = _write_run(tmp_path / "b", [2026], [], tables, assignments_sha="two")
    with pytest.raises(ValueError):
        od.load_runs([first, second])


def test_chart_source_names_the_years_shown():
    from charts_od import _monthly_span

    full = pd.DataFrame({"year": [2023] * 12 + [2025] * 12, "month": list(range(1, 13)) * 2})
    partial = pd.concat([full, pd.DataFrame({"year": [2026] * 10, "month": range(1, 11)})])
    assert _monthly_span(full) == "2023 to 2025"
    assert _monthly_span(partial) == "2023 to October 2026"
