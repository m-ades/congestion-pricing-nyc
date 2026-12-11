import itertools

import pandas as pd
import pytest

import analyze_bus as ab

# stop: (zone, borough, NTA, route, trip type, boardings a day at each of hours 7, 8, and 12)
STOPS = {
    "101": ("inside", "Manhattan", "MN01", "M1", "local", 40.0),
    "102": ("inside", "Manhattan", "MN01", "X1", "express", 20.0),
    "201": ("outside", "Manhattan", "MN02", "M1", "local", 30.0),
    "301": ("outside", "Brooklyn", "BK01", "B1", "local", 50.0),
    "401": ("outside", "Queens", "QN01", "Q1", "local", 60.0),
    "501": ("outside", "", "", "B1", "local", 5.0),
}
HOURS = [7, 8, 12]


def _growth(stop, month):
    year = int(month[:4])
    if STOPS[stop][0] == "inside":
        return 1.1 ** (year - 2024)
    if STOPS[stop][1] == "Queens" and month >= "2025-07":
        return 1.2  # a redesign-like jump in Queens only
    return 1.0


def _raw(months):
    days = ab.day_counts(months).set_index(["month", "weekday"])["days"]
    rows = []
    for month, day, hour, stop in itertools.product(months, ab.DAYS, HOURS, STOPS):
        zone, borough, nta, route, trip, base = STOPS[stop]
        value = base * _growth(stop, month) * days[(month, day)]
        rows.append({"month": month, "weekday": day, "hour": hour, "stop_id": stop, "route_id": route,
                     "trip_type": trip, ab.VALUE: value, ab.COUNT: 2, ab.NONNULL: 1 if stop == "401" else 2})
    return pd.DataFrame(rows)


def _tables(months):
    raw = _raw(months)
    measures = [ab.VALUE, ab.COUNT, ab.NONNULL]
    inside = raw[raw["stop_id"].isin([s for s, v in STOPS.items() if v[0] == "inside"])]
    tables = {
        "control": raw.groupby(["month", "weekday"])[measures].sum().reset_index(),
        "hour_all": raw.groupby(["month", "weekday", "hour"])[measures].sum().reset_index(),
        "stop": raw.groupby(["month", "stop_id", "weekday"])[measures].sum().reset_index(),
        "route_all": raw.groupby(["month", "route_id", "trip_type", "weekday"])[measures].sum().reset_index(),
        "hour_inside": inside.groupby(["month", "weekday", "hour"])[measures].sum().reset_index(),
        "route_inside": inside.groupby(["month", "route_id", "trip_type", "weekday"])[measures].sum().reset_index(),
    }
    for frame in tables.values():
        frame["year"] = frame["month"].str[:4].astype(int)
    return tables


def _assignments():
    return pd.DataFrame([{"stop_id": s, "zone": v[0], "borough": v[1], "nta2020": v[2], "ntaname": v[2] + " name",
                          "review_flag": False} for s, v in STOPS.items()])


@pytest.fixture(scope="module")
def built():
    months = [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)] + \
        [f"2026-{m:02d}" for m in range(1, 11)]
    tables = _tables(months)
    stops = ab.stop_totals(tables["stop"], ab.stop_groups(_assignments()))
    ab.check_inside(tables, stops)
    days = ab.day_counts(months)
    by_group = ab.group_month(stops)
    return tables, stops, days, by_group


def test_day_counts_cover_each_month():
    days = ab.day_counts(["2024-02", "2025-02"]).groupby("month")["days"].sum()
    assert days.to_dict() == {"2024-02": 29, "2025-02": 28}


def test_known_changes_are_recovered(built):
    tables, stops, days, by_group = built
    frame, relative = ab.changes(tables, by_group, days)
    first = frame[(frame["before_year"] == 2024) & (frame["after_year"] == 2025)]
    for _, row in first[first["group"] == "inside"].iterrows():
        assert row["change"] == pytest.approx(0.10), (row["window"], row["filter"])
    for group in ("manhattan_outside", "other_boroughs_without_queens", "no_borough"):
        assert first[first["group"] == group]["change"].abs().max() == pytest.approx(0.0, abs=1e-12)
    # Queens jumps from July 2025, so the comparison groups that include it rise.
    calendar = first[(first["window"] == "calendar_year") & (first["filter"] == "all_days")].set_index("group")
    assert calendar.loc["other_boroughs", "change"] > 0
    rel = relative[(relative["before_year"] == 2024) & (relative["window"] == "calendar_year")]
    no_queens = rel[rel["relative_to"] == "other_boroughs_without_queens"]
    assert no_queens["inside_relative"].tolist() == pytest.approx([0.10] * len(no_queens))
    assert set(no_queens["filter"]) == {"all_days"}  # hour filters have only inside and outside
    hour_rel = rel[(rel["relative_to"] == "outside")].set_index("filter")["inside_relative"]
    assert set(hour_rel.index) == set(ab.FILTERS)
    second = frame[(frame["before_year"] == 2025) & (frame["group"] == "inside")]
    assert second["change"].tolist() == pytest.approx([0.10] * len(second))


def test_hour_filter_outside_is_all_minus_inside(built):
    tables, _, days, by_group = built
    values = ab.window_values(tables, by_group, days, "calendar_year", 2024, "weekday_5_to_10am")
    # Hours 7 and 8 only: inside stops 40 + 20 a day each hour.
    assert values["inside"] == pytest.approx(2 * 60.0)
    assert values["outside"] == pytest.approx(2 * (30 + 50 + 60 + 5.0))
    assert ab.window_values(tables, by_group, days, "calendar_year", 2027, "all_days") is None


def test_coverage_and_monthly(built):
    _, _, days, by_group = built
    cov = ab.coverage(by_group).set_index(["group", "year"])["share_with_value"]
    assert cov[("inside", 2024)] == 1.0 and cov[("other_boroughs", 2024)] == pytest.approx(0.75)
    monthly = ab.monthly_table(by_group, days).set_index("month")
    assert monthly.loc["2024-03", "inside"] == pytest.approx(3 * 60.0)
    assert monthly.loc["2025-03", "inside"] == pytest.approx(3 * 66.0)


def test_stop_nta_route_and_trip_type_changes(built):
    tables, stops, days, _ = built
    per_stop = ab.stop_change(stops, days, 2024, 2025).set_index("stop_id")
    assert per_stop.loc["101", "change"] == pytest.approx(0.10)
    assert per_stop.loc["201", "change"] == pytest.approx(0.0, abs=1e-12)
    nta = ab.nta_change(per_stop.reset_index(), 2024, 2025).set_index("nta2020")
    assert "" not in nta.index and nta.loc["MN01", "inside_stops"] == 2
    assert nta.loc["MN01", "change"] == pytest.approx(0.10)
    routes = ab.route_change(tables, days, 2024, 2025).set_index(["route_id", "trip_type"])
    assert routes.loc[("X1", "express"), "inside_change"] == pytest.approx(0.10)
    assert routes.loc[("Q1", "local"), "queens_route"] and not routes.loc[("Q1", "local"), "serves_zone"]
    trip = ab.trip_type_change(tables, days, 2024, 2025).set_index("trip_type")
    assert trip.loc["express", "inside_change"] == pytest.approx(0.10)


def test_check_inside_rejects_a_mismatch(built):
    tables, stops, _, _ = built
    changed = dict(tables, hour_inside=tables["hour_inside"].assign(
        **{ab.VALUE: tables["hour_inside"][ab.VALUE] + 1}))
    with pytest.raises(ValueError):
        ab.check_inside(changed, stops)


def test_hourly_profile(built):
    tables, _, days, _ = built
    profile = ab.hourly_profile(tables, days, [2024, 2025]).set_index(["year", "day_type", "hour"])
    assert profile.loc[(2024, "weekday", 7), "inside"] == pytest.approx(60.0)
    assert profile.loc[(2025, "weekend", 12), "inside"] == pytest.approx(66.0)
    assert profile.loc[(2024, "weekday", 3), "inside"] == 0.0


def test_charts_are_written(built, tmp_path):
    import charts_bus

    tables, _, days, by_group = built
    written = charts_bus.draw_all(tmp_path, tables, by_group, days)
    assert written == ["bus_monthly_boardings.png", "bus_hourly_change.png", "bus_hourly_change.csv"]
    assert all((tmp_path / name).stat().st_size > 0 for name in written)
