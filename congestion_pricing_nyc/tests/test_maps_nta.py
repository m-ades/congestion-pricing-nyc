import numpy as np
import pytest
import pandas as pd
import shapely

import maps_nta as mn


def test_diverging_colors_have_a_gray_middle_and_equal_arms():
    colors = mn.diverging_colors()
    assert len(colors) == 7 and colors[3] == mn.MIDPOINT
    lightness = [mn._oklab(c)[0] for c in colors]
    # Each arm gets darker away from the middle.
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
    assert list(table.index) == ["A", "B"]  # C has no station
    assert table.loc["A", "complexes"] == 2
    assert table.loc["A", "share_2024"] == 0.25
    assert table.loc["A", "change_points_2023_2024"] == pytest.approx(5.0)
    assert table.loc["A", "change_points_2024_2025"] == pytest.approx(-5.0)
    assert table.loc["B", "change_points_2024_2025"] == pytest.approx(10.0)
