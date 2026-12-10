from datetime import date

import numpy as np
import pandas as pd
import pytest

import analyze_entries as ae


def _panel(start="2022-01-01", end="2026-01-04", stations=("1", "2")):
    dates = pd.date_range(start, end, freq="D")
    frame = pd.DataFrame([(d, s) for d in dates for s in stations], columns=["date", "station"])
    frame["inside"] = (frame.station == stations[0]).astype(int)
    frame["entries"] = 100.0
    return frame


@pytest.mark.parametrize("toll", [ae.TOLL_START, *ae.PLACEBO_DATES])
def test_each_period_has_365_days_without_february_29(toll):
    sample = ae.period_sample(_panel(), toll)
    assert sample.groupby("post").date.nunique().to_dict() == {0: 365, 1: 365}
    assert not ((sample.date.dt.month == 2) & (sample.date.dt.day == 29)).any()
    assert sample.date.min() == pd.Timestamp(toll.replace(year=toll.year - 1))
    assert sample.loc[sample.post == 1, "date"].min() == pd.Timestamp(toll)


def test_primary_window_matches_the_specification():
    sample = ae.period_sample(_panel(), date(2025, 1, 5))
    assert sample.date.min() == pd.Timestamp("2024-01-05")
    assert sample.loc[sample.post == 0, "date"].max() == pd.Timestamp("2025-01-04")
    assert sample.date.max() == pd.Timestamp("2026-01-04")
    assert (sample.treat_post == sample.inside * sample.post).all()


@pytest.mark.parametrize("day,quarter", [
    ("2023-01-05", -8), ("2023-04-04", -8), ("2023-04-05", -7), ("2024-10-05", -1), ("2025-01-04", -1),
    ("2025-01-05", 0), ("2025-04-04", 0), ("2025-04-05", 1), ("2025-10-05", 3), ("2026-01-04", 3),
])
def test_quarter_boundaries(day, quarter):
    assert ae.quarter_of(pd.Series(pd.to_datetime([day])))[0] == quarter


def test_dates_outside_the_event_window_get_no_quarter():
    q = ae.quarter_of(pd.Series(pd.to_datetime(["2023-01-04", "2026-01-05"])))
    assert q.isna().all()


def test_window_sample_rejects_unequal_windows():
    with pytest.raises(ValueError):
        ae.window_sample(_panel(), (date(2024, 1, 5), date(2024, 3, 1)), (date(2025, 1, 5), date(2025, 3, 5)))


def test_window_sample_drops_february_29():
    sample = ae.window_sample(_panel(), (date(2024, 2, 1), date(2024, 3, 1)), (date(2025, 2, 1), date(2025, 3, 1)))
    assert sample.groupby("post").date.nunique().to_dict() == {0: 29, 1: 29}
    assert not ((sample.date.dt.month == 2) & (sample.date.dt.day == 29)).any()
