"""Tests for the no-toll forecast: leakage and validation checks,
the custom transformers against check_estimator, and a synthetic panel with a known inside-zone change."""

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.model_selection import cross_validate
from sklearn.utils import Bunch
from sklearn.utils.estimator_checks import check_estimator

import forecast_entries as fe

FORBIDDEN = ("RidgeCV", "GradientBoostingRegressor", "HistGradientBoostingRegressor", "StackingRegressor",
             "SimpleImputer", "KNNImputer", "IterativeImputer")
SMALL = {"seasonal_naive": {}, "ridge": {"alpha": 1.0, "trend": False},
         "forest": {"criterion": "poisson", "n_estimators": 10, "n_jobs": 1},
         "ridge_plus_forest": {"alpha": 1.0, "trend": False, "n_estimators": 10, "n_jobs": 1}}


def synthetic_rows(stations: int = 6, start: str = "2022-01-01", end: str = "2023-12-31", effect: float = 0.0,
                   seed: int = 0) -> pd.DataFrame:
    """Complex levels, a weekly and an annual cycle, Poisson noise; the first half of the complexes are inside the
    zone and change by `effect` from the toll date on."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end)
    frames = []
    for s in range(stations):
        inside = int(s < stations // 2)
        mean = (400 * (s + 1) * np.where(dates.dayofweek >= 5, 0.6, 1.0)
                * (1 + 0.1 * np.sin(2 * np.pi * dates.dayofyear / 365.25))
                * np.where((dates >= fe.TOLL) & bool(inside), 1 + effect, 1.0))
        frames.append(pd.DataFrame({"date": dates, "station": str(100 + s), "station_complex": f"c{s}",
                                    "borough": "Manhattan" if inside else "Queens",
                                    "zone": "inside" if inside else "outside", "inside": inside,
                                    "entries": rng.poisson(mean).clip(min=1).astype(float)}))
    return pd.concat(frames).sort_values(["date", "station"]).reset_index(drop=True)


def _estimators(obj, seen=None) -> list:
    """Every estimator inside a model: its parameters and, once fitted, its fitted parts."""
    seen = seen if seen is not None else []
    if isinstance(obj, BaseEstimator) and all(obj is not s for s in seen):
        seen.append(obj)
        for value in list(obj.get_params(deep=True).values()) + list(vars(obj).values()):
            _estimators(value, seen)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _estimators(value, seen)
    return seen


# Random splits mix future dates into training.
def test_folds_put_every_training_date_before_every_test_date_with_a_gap():
    rows = synthetic_rows(stations=3)
    folds = fe.date_folds(rows.date)
    assert len(folds) == fe.N_TUNING_FOLDS
    for train, test in folds:
        assert (rows.date.iloc[test].min() - rows.date.iloc[train].max()).days > fe.GAP_DAYS
        assert not set(rows.date.iloc[train]) & set(rows.date.iloc[test])
    pre = synthetic_rows(stations=2, end="2025-01-04")
    before = pre.date < fe.BACKTEST_START  # the final backtest: no gap, like the real forecast
    assert pre.date[before].max() + pd.Timedelta(days=1) == pre.date[~before].min()
    with pytest.raises(ValueError):
        fe.date_folds(rows.date[rows.date != pd.Timestamp("2023-03-01")])


# Default k-fold trains on later rows to predict earlier ones.
def test_every_search_uses_the_date_blocked_folds(monkeypatch):
    rows = synthetic_rows(stations=3)
    X, y = fe.design(rows), rows.entries.to_numpy()
    folds = fe.date_folds(rows.date)
    used = []
    original = fe.make_search

    def recording(estimator, grid, cv):
        used.append(cv)
        return original(estimator, grid, cv)

    monkeypatch.setattr(fe, "make_search", recording)
    monkeypatch.setattr(fe, "RIDGE_GRID", {"regressor__ridge__alpha": [1.0], "regressor__encode__trend": ["drop"]})
    monkeypatch.setattr(fe, "FOREST_GRID", {"criterion": ["poisson"], "n_estimators": [5], "n_jobs": [1]})
    monkeypatch.setattr(fe, "HYBRID_GRID", {"n_estimators": [5], "n_jobs": [1]})
    chosen, table = fe.tune(X, y, folds)
    assert len(used) == 4 and all(cv is folds for cv in used)
    assert set(table.model) == set(fe.MODELS)


# Out-of-bag scores evaluate random rows from training dates.
def test_forests_have_no_out_of_bag_score():
    rows = synthetic_rows(stations=3, end="2022-12-31")
    X, y = fe.design(rows), rows.entries.to_numpy()
    for name in ("forest", "ridge_plus_forest"):
        forest = fe.make_model(name, SMALL[name]).fit(X, y).pipeline_.named_steps["forest"]
        assert forest.oob_score is False and not hasattr(forest, "oob_score_")


# No RidgeCV, gradient boosting, stacking, or imputer anywhere.
def test_no_ridgecv_boosting_stacking_or_imputer_in_any_model():
    rows = synthetic_rows(stations=3, end="2022-12-31")
    X, y = fe.design(rows), rows.entries.to_numpy()
    for name in fe.MODELS:
        model = fe.make_model(name, SMALL[name])
        for estimator in _estimators(model) + _estimators(model.fit(X, y)):
            assert type(estimator).__name__ not in FORBIDDEN
    source = inspect.getsource(fe)
    assert not any(name in source for name in FORBIDDEN)


# Missing station-days stay missing; the training rows equal the observed station-days.
def test_missing_station_days_stay_missing():
    rows = synthetic_rows(stations=3, end="2022-12-31")
    rows = rows.drop(index=rows.sample(200, random_state=1).index).reset_index(drop=True)
    X = fe.design(rows)
    assert len(X) == len(rows) and not X.isna().any().any()
    assert (X.station.astype(int).astype(str) == rows.station).all()


# Lagged ridership features carry post-toll behavior into the projection.
def test_post_cutoff_entries_change_no_feature_or_forecast():
    rows = synthetic_rows(stations=4, end="2026-01-04")
    changed = rows.assign(entries=np.where(rows.date >= fe.TOLL, rows.entries * 3, rows.entries))
    pd.testing.assert_frame_equal(fe.design(rows), fe.design(changed))
    X = fe.design(rows)
    train, post = (rows.date < fe.TOLL).to_numpy(), (rows.date >= fe.TOLL).to_numpy()
    for name in fe.MODELS:
        first = fe.make_model(name, SMALL[name]).fit(X[train], rows.entries[train]).predict(X[post])
        second = fe.make_model(name, SMALL[name]).fit(X[train], changed.entries[train]).predict(X[post])
        np.testing.assert_array_equal(first, second)
    naive = fe.SeasonalNaive().fit(X[train], rows.entries[train])
    _, sources = naive.predict_with_sources(X[post])
    last_day = (rows.date[post] == fe.FORECAST_END).to_numpy()
    assert set(sources[last_day]) == {"lag_728"}  # 364 days earlier is after the cutoff


# Impurity-based importances favor the complex ID.
def test_importance_table_comes_from_permutation_importance(monkeypatch):
    rows = synthetic_rows(stations=3, end="2022-06-30")
    X, y = fe.design(rows), rows.entries.to_numpy()
    calls = []

    def stub(model, X, y, **kwargs):
        calls.append(kwargs)
        return Bunch(importances_mean=np.arange(X.shape[1], dtype=float), importances_std=np.zeros(X.shape[1]))

    monkeypatch.setattr(fe, "permutation_importance", stub)
    table = fe.importance_table({"ridge": fe.make_model("ridge", SMALL["ridge"]).fit(X, y)}, X, y)
    assert len(calls) == 1
    expected = {c: float(i) for i, c in enumerate(X.columns) if c in fe.INSPECT_COLUMNS}
    assert dict(zip(table.feature, table.importance_mean)) == expected


# Scalers, encoders, or baselines fitted on all rows leak across folds.
def test_each_fold_fits_its_baseline_and_scaler_on_its_own_training_rows():
    rows = synthetic_rows(stations=3)
    X, y = fe.design(rows), rows.entries.to_numpy()
    folds = fe.date_folds(rows.date)
    for name in ("forest", "ridge"):
        result = cross_validate(fe.make_model(name, {**SMALL[name], **({"trend": True} if name == "ridge" else {})}),
                                X, y, cv=folds, scoring=fe.fold_scores, return_estimator=True)
        for estimator, (train, _) in zip(result["estimator"], folds):
            part = rows.iloc[train]
            if name == "forest":
                recent = part[part.date > part.date.max() - pd.Timedelta(days=fe.BASELINE_DAYS)]
                expected = (np.log(recent.entries)
                            .groupby([recent.station.astype(float), X.day_type.iloc[recent.index]]).mean())
                np.testing.assert_allclose(np.sort(estimator.baseline_.means_.to_numpy()), np.sort(expected.to_numpy()))
            else:
                scaler = estimator.regressor_.named_steps["encode"].named_transformers_["trend"]
                assert scaler.mean_[0] == pytest.approx(X.trend.iloc[train].mean())


@pytest.mark.parametrize("estimator", [fe.CalendarFeatures(), fe.StationBaseline()], ids=lambda e: type(e).__name__)
def test_custom_transformers_pass_check_estimator(estimator):
    check_estimator(estimator)


def test_calendar_features_mark_holidays_and_day_types():
    days = fe.day_number(pd.DatetimeIndex(["2024-07-04", "2024-07-06", "2024-07-07", "2024-07-08"]))
    features = fe.CalendarFeatures().fit(days.reshape(-1, 1)).transform(days.reshape(-1, 1))
    assert features[:, 0].tolist() == [2, 1, 2, 0]  # holiday, Saturday, Sunday, weekday
    assert features[0, 3] == 1 and features[0, 6] == pytest.approx(1.0)  # holiday flag; rbf_july_4 at its peak


def test_window_quarters_start_on_the_fifth():
    dates = pd.Series(pd.to_datetime(["2025-01-05", "2025-04-04", "2025-04-05", "2025-10-05", "2026-01-04"]))
    assert fe.window_quarter(dates, fe.TOLL).tolist() == [1, 1, 2, 4, 4]


def test_forecast_recovers_a_known_inside_change():
    rows = synthetic_rows(stations=8, end="2026-01-04", effect=-0.10)
    pre = rows[rows.date < fe.TOLL].reset_index(drop=True)
    post = rows[rows.date >= fe.TOLL].reset_index(drop=True)
    X_pre, X_post = fe.design(pre), fe.design(post)
    for name in ("ridge", "forest"):
        model = fe.make_model(name, {**SMALL[name], **({"n_estimators": 30} if name == "forest" else {})})
        gaps = fe.zone_gaps(post, {name: model.fit(X_pre, pre.entries).predict(X_post)}, "test")
        values = {g["measure"]: g for g in gaps}
        assert values["inside_relative"]["value"] == pytest.approx(-0.10, abs=0.02)
        assert values["gap_outside"]["value"] == pytest.approx(0.0, abs=0.02)
        assert values["inside_relative"]["ci_low"] <= values["inside_relative"]["value"] <= \
            values["inside_relative"]["ci_high"]


def test_main_runs_end_to_end_on_a_synthetic_panel(monkeypatch, tmp_path):
    rows = synthetic_rows(stations=6, end="2026-01-04", effect=-0.05)
    reads = []

    def fake_load_rows(build_dir, start, end):
        reads.append((start, end))
        part = rows[(rows.date >= start) & (rows.date <= end)].reset_index(drop=True)
        return part, None, {"build_dir": "synthetic"}

    monkeypatch.setattr(fe, "load_rows", fake_load_rows)
    monkeypatch.setattr(fe, "N_COMPLEXES", 6)
    monkeypatch.setattr(fe, "RIDGE_GRID", {"regressor__ridge__alpha": [1.0], "regressor__encode__trend": ["drop"]})
    monkeypatch.setattr(fe, "FOREST_GRID", {"criterion": ["poisson"], "n_estimators": [10], "n_jobs": [1]})
    monkeypatch.setattr(fe, "HYBRID_GRID", {"n_estimators": [10], "n_jobs": [1]})
    monkeypatch.setattr("sys.argv", ["forecast_entries.py", "--out", str(tmp_path), "--no-charts"])
    fe.main()
    assert reads == [(fe.TRAIN_START, fe.TOLL - pd.Timedelta(days=1)), (fe.TOLL, fe.FORECAST_END)]
    results = __import__("json").loads((tmp_path / "results.json").read_text())
    gaps = pd.DataFrame(results["gaps"])
    forecast_rel = gaps[(gaps.window == "forecast_2025") & (gaps.measure == "inside_relative")].set_index("model")
    assert forecast_rel.loc["forest", "value"] == pytest.approx(-0.05, abs=0.02)
    manifest = __import__("json").loads((tmp_path / "forecast_manifest.json").read_text())
    assert manifest["stage"] == "complete" and "forecast_gaps.csv" in manifest["outputs_sha256"]
    assert len(manifest["models_sha256"]) == len(fe.MODELS)
