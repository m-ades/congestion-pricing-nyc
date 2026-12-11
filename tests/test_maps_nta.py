import numpy as np
import pytest
import pandas as pd
import shapely

import maps_nta as mn


def test_diverging_colors_have_a_gray_middle_and_equal_arms():
    colors = mn.diverging_colors()
    assert len(colors) == 7 and colors[3] == mn.MIDPOINT
    lightness = [mn._oklab(c)[0] for c in colors]
    # each arm gets darker away from the middle
    assert lightness[0] < lightness[1] < lightness[2] < lightness[3]
    assert lightness[6] < lightness[5] < lightness[4] < lightness[3]


def test_classes_follow_the_edges():
    values = pd.Series([-3.0, -2.0, -0.5, 0.0, 0.25, 1.5, 2.0, np.nan])
    assert mn.classify(values).tolist()[:7] == [0, 1, 2, 3, 4, 5, 6]
    assert np.isnan(mn.classify(values).iloc[7])


def test_od_share_table_sums_complexes_by_nta():
    ntas = pd.DataFrame({"nta2020": ["A", "B", "C"], "ntaname": ["a", "b", "c"], "boroname": ["X", "X", "Y"],
                         "geometry": [shapely.box(0, 0, 1, 1), shapely.box(1, 0, 2, 1), shapely.box(5, 5, 6, 6)]})
    stations = pd.DataFrame({"station_complex_id": [1, 2, 3], "lon": [0.5, 0.6, 1.5], "lat": [0.5, 0.5, 0.5]})
    origin = pd.DataFrame({"station_complex_id": [1, 2, 3], "window": "jan5_dec31",
                           "to_inside_2023": [10.0, 30.0, 5.0], "all_2023": [100.0, 100.0, 10.0],
                           "to_inside_2024": [20.0, 30.0, 5.0], "all_2024": [100.0, 100.0, 10.0],
                           "to_inside_2025": [20.0, 20.0, 6.0], "all_2025": [100.0, 100.0, 10.0]})
    table = mn.od_share_table(origin, stations, ntas).set_index("nta2020")
    assert list(table.index) == ["A", "B"]  # the third nta has no station
    assert table.loc["A", "complexes"] == 2
    assert table.loc["A", "share_2024"] == 0.25
    assert table.loc["A", "change_points_2023_2024"] == pytest.approx(5.0)
    assert table.loc["A", "change_points_2024_2025"] == pytest.approx(-5.0)
    assert table.loc["B", "change_points_2024_2025"] == pytest.approx(10.0)


def test_bus_relative_table_divides_by_the_all_stop_change():
    ntas = pd.DataFrame({"nta2020": ["A", "B", "C"]})
    bus = pd.DataFrame({"nta2020": ["A", "B", "C"], "borough": ["Queens", "Bronx", "Bronx"],
                        "daily_2024": [1000.0, 1000.0, 100.0], "daily_2025": [1100.0, 900.0, 200.0]})
    table, all_change = mn.bus_relative_table(bus, ntas, min_daily=500)
    assert all_change == pytest.approx(2200 / 2100 - 1)
    table = table.set_index("nta2020")
    assert table.loc["A", "relative_change_percent"] == pytest.approx(100 * (1.1 / (2200 / 2100) - 1))
    assert table.loc["B", "relative_change_percent"] == pytest.approx(100 * (0.9 / (2200 / 2100) - 1))
    assert table["small_base"].tolist() == [False, False, True]
    assert table["queens_redesign"].tolist() == [True, False, False]
    with pytest.raises(ValueError):
        mn.bus_relative_table(bus.assign(nta2020=["A", "B", "Z"]), ntas)


def test_bus_classes_follow_the_bus_edges():
    values = pd.Series([-12.0, -10.0, -3.0, 0.0, 2.0, 7.0, 10.0])
    assert mn.classify(values, mn.BUS_EDGES).tolist() == [0, 1, 2, 3, 4, 5, 6]


def test_bus_change_map_renders(tmp_path):
    ntas = pd.DataFrame({"nta2020": ["A", "B", "C"], "boroname": ["Manhattan", "Queens", "Bronx"],
                         "geometry": [shapely.box(-74.00, 40.70, -73.98, 40.72),
                                      shapely.box(-73.98, 40.70, -73.96, 40.72),
                                      shapely.box(-73.96, 40.70, -73.94, 40.72)]})
    bus = pd.DataFrame({"nta2020": ["A", "B", "C"], "borough": ["Manhattan", "Queens", "Bronx"],
                        "daily_2024": [1000.0, 1000.0, 100.0], "daily_2025": [1100.0, 900.0, 200.0]})
    table, all_change = mn.bus_relative_table(bus, ntas)
    zone = mn._to_2263(np.array([shapely.box(-73.995, 40.705, -73.985, 40.715)]))[0]
    path = tmp_path / "bus_map.png"
    mn.bus_change_map(ntas, table, all_change, zone, path)
    assert path.stat().st_size > 10_000
