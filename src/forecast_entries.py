"""Extension: a descriptive no-toll forecast of daily entries at station complexes.

Problem frame, fixed before any fit (also written to forecast_manifest.json):
- Target: daily entries per station complex, fare categories summed once, as in phase 1. Unit: station-day.
- Population: the 424 subway complexes of phase 1. The two Staten Island Railway stations (501, 502) are left out;
  they appear on three days in all.
- Horizon: 365 days. The final forecast trains on January 1, 2022 to January 4, 2025 and forecasts January 5, 2025
  to January 4, 2026.
- Selection measure: mean absolute error of log entries on date-blocked tuning folds that use only 2022 and 2023.
  Also reported: RMSE, MAE, MAPE, and the error in zone totals.
- Backtest: trains through January 4, 2024 and forecasts January 5, 2024 to January 4, 2025 (scored without
  February 29, as in phase 1). It runs once per model after tuning and chooses nothing.
- Reading rule, fixed before the post-toll year is loaded: if a model's backtest interval for the inside-relative
  gap excludes zero, the model already misses inside complexes without a toll, and its forecast-year gap isn't
  interpreted.

Models: the seasonal-naive baseline (same complex, same weekday 52 weeks earlier), Ridge on log entries, a random
forest on entries relative to each complex's own baseline, Ridge plus a forest on Ridge's residuals, and SARIMA on
zone-level daily totals. Features are known in advance (complex identity and calendar terms); no lagged entries.

The panel is one file, so it's read in full, but post-toll rows are dropped at once and read again only in
final_forecast(), after the configuration is written to the manifest.

The gap between observed and forecast entries is descriptive. It isn't evidence that the toll caused anything; the
fixed-effects comparison of phase 1 stays the main result.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import _check_feature_names_in, check_is_fitted, validate_data

from analyze_entries import load_panel
from common import OUTPUT_DIR, sha256, write_json

EPOCH = pd.Timestamp("1970-01-01")
TRAIN_START = pd.Timestamp("2022-01-01")
TUNING_END = pd.Timestamp("2023-12-31")
BACKTEST_START = pd.Timestamp("2024-01-05")
TOLL = pd.Timestamp("2025-01-05")
FORECAST_END = pd.Timestamp("2026-01-04")
LEFT_OUT = {"501", "502"}
N_COMPLEXES = 424
N_TUNING_FOLDS = 4
TUNING_TEST_DAYS = 91
GAP_DAYS = 28
BLOCK_DAYS = 28
BOOT_REPS = 1000
RANDOM_STATE = 0
N_JOBS = 4
N_ESTIMATORS = 100
BASELINE_DAYS = 364
KEY_DATES = ("new_year", "memorial_day", "july_4", "labor_day", "thanksgiving", "christmas")
RIDGE_GRID = {"regressor__ridge__alpha": [0.1, 1.0, 10.0, 100.0],
              "regressor__encode__trend": [StandardScaler(), "drop"]}
FOREST_GRID = {"criterion": ["squared_error", "poisson"], "min_samples_leaf": [20, 100],
               "max_features": [0.5, 1.0], "max_samples": [0.25, 0.5]}
HYBRID_GRID = {"min_samples_leaf": [20, 100], "max_features": [0.5, 1.0]}
FOREST_FEATURES = ["station", "day_type", "dow", "doy_bucket", "holiday", *[f"rbf_{k}" for k in KEY_DATES]]
MODELS = ("seasonal_naive", "ridge", "forest", "ridge_plus_forest")
MODEL_LABELS = {"seasonal_naive": "Seasonal naive", "ridge": "Ridge", "forest": "Random forest",
                "ridge_plus_forest": "Ridge plus forest", "sarima": "SARIMA (zone totals)"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')} {message}", flush=True)


def day_number(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((pd.DatetimeIndex(dates) - EPOCH).days, dtype=np.int64)


# ---------------------------------------------------------------- calendar features (stateless, known in advance)

def _key_dates(year: int) -> dict[str, date]:
    may31, sep1, nov1 = date(year, 5, 31), date(year, 9, 1), date(year, 11, 1)
    return {"new_year": date(year, 1, 1),
            "memorial_day": may31 - timedelta(days=may31.weekday()),  # last Monday of May
            "july_4": date(year, 7, 4),
            "labor_day": sep1 + timedelta(days=(7 - sep1.weekday()) % 7),  # first Monday of September
            "thanksgiving": nov1 + timedelta(days=(3 - nov1.weekday()) % 7 + 21),  # fourth Thursday
            "christmas": date(year, 12, 25)}


class CalendarFeatures(TransformerMixin, BaseEstimator):
    """Calendar terms for each input column of day numbers (days since January 1, 1970).

    Output per column: day type (0 weekday, 1 Saturday, 2 Sunday or federal holiday), day of week, a day-of-year
    bucket, a federal-holiday flag, RBF similarity to six key dates (rbf_kernel on the distance in days), and a
    linear trend in years since `origin`. Nothing is learned from the data, so fitting on any rows leaks nothing.
    """

    def __init__(self, buckets: int = 24, rbf_gamma: float = 0.1, origin: int = 18993):  # 18993 = 2022-01-01
        self.buckets = buckets
        self.rbf_gamma = rbf_gamma
        self.origin = origin

    def fit(self, X, y=None):
        validate_data(self, X, dtype="numeric")
        return self

    def _one(self, days: np.ndarray) -> np.ndarray:
        dates = pd.to_datetime(days, unit="D")
        years = range(int(dates.year.min()) - 1, int(dates.year.max()) + 2)
        holidays = USFederalHolidayCalendar().holidays(pd.Timestamp(years.start, 1, 1),
                                                       pd.Timestamp(years.stop - 1, 12, 31))
        holiday = np.isin(days, day_number(holidays))
        dow = np.asarray(dates.dayofweek)
        day_type = np.where(holiday | (dow == 6), 2, np.where(dow == 5, 1, 0))
        bucket = (np.asarray(dates.dayofyear) - 1) * self.buckets // 366
        columns = [day_type, dow, bucket, holiday]
        x = days.astype(float).reshape(-1, 1)
        for key in KEY_DATES:
            keys = np.array([(_key_dates(y)[key] - date(1970, 1, 1)).days for y in years], dtype=float).reshape(-1, 1)
            columns.append(rbf_kernel(x, keys, gamma=self.rbf_gamma).max(axis=1))
        columns.append((days - self.origin) / 365.25)
        return np.column_stack(columns).astype(np.float64)

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype="numeric", reset=False)
        return np.hstack([self._one(np.floor(X[:, j]).astype(np.int64)) for j in range(X.shape[1])])

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        names = ["day_type", "dow", "doy_bucket", "holiday", *[f"rbf_{k}" for k in KEY_DATES], "trend"]
        columns = _check_feature_names_in(self, input_features)
        if len(columns) == 1:
            return np.array(names, dtype=object)
        return np.array([f"{c}_{n}" for c in columns for n in names], dtype=object)


class StationBaseline(TransformerMixin, BaseEstimator):
    """Mean of y by group over the last `window_days` of the training rows.

    The last input column is the day number; the other columns form the group key (complex and day type here).
    Fitted on training rows only, so a fold's baseline never sees its test rows. Groups not seen in the window get
    the window's overall mean.
    """

    def __init__(self, window_days: int = BASELINE_DAYS):
        self.window_days = window_days

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype="numeric", y_numeric=True)
        keep = X[:, -1] > X[:, -1].max() - self.window_days
        self.overall_ = float(np.mean(y[keep]))
        keys = X[keep, :-1]
        if keys.shape[1]:
            frame = pd.DataFrame(keys)
            frame["y"] = y[keep]
            self.means_ = frame.groupby(list(range(keys.shape[1])))["y"].mean()
        else:
            self.means_ = None
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype="numeric", reset=False)
        if self.means_ is None:
            return np.full((X.shape[0], 1), self.overall_)
        keys = X[:, :-1]
        index = (pd.Index(keys[:, 0]) if keys.shape[1] == 1
                 else pd.MultiIndex.from_arrays([keys[:, j] for j in range(keys.shape[1])]))
        values = self.means_.reindex(index).to_numpy(dtype=float)
        return np.where(np.isnan(values), self.overall_, values).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        _check_feature_names_in(self, input_features)
        return np.array(["baseline"], dtype=object)


def design(rows: pd.DataFrame) -> pd.DataFrame:
    """Model inputs for station-day rows: complex identity, the day number, and calendar terms. No entries.

    `inside` rides along for the zone-total scores; every model selects its own columns and ignores it.
    """
    days = pd.DataFrame({"day": day_number(rows["date"])})
    calendar = CalendarFeatures(origin=int(day_number(pd.DatetimeIndex([TRAIN_START]))[0]))
    features = calendar.set_output(transform="pandas").fit_transform(days)
    return pd.concat([pd.DataFrame({"station": rows["station"].astype(int).to_numpy(dtype=float),
                                    "day": days["day"].to_numpy(dtype=float),
                                    "inside": rows["inside"].to_numpy(dtype=float)}), features], axis=1)


# ---------------------------------------------------------------- models

def _add_station_day_type(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(station_day_type=X["station"] * 3 + X["day_type"])


class SmearedLogRegressor(TransformedTargetRegressor):
    """Fits log entries and reports entries, times Duan's smearing factor from the training residuals.

    exp(predicted log) estimates a median, which runs below the mean; the factor corrects the level.
    """

    def __init__(self, regressor=None):
        super().__init__(regressor=regressor, func=np.log, inverse_func=np.exp, check_inverse=False)

    def fit(self, X, y, **fit_params):
        super().fit(X, y, **fit_params)
        residual = np.log(np.asarray(y, dtype=float)) - self.regressor_.predict(X)
        self.smearing_ = float(np.mean(np.exp(residual)))
        return self

    def predict(self, X, **predict_params):
        return super().predict(X, **predict_params) * self.smearing_


def ridge_model(alpha: float = 1.0, trend: bool = True) -> SmearedLogRegressor:
    """Ridge on one-hot complex, complex x day type, weekday, and day-of-year bucket, the holiday flag, the RBF terms,
    and an optional linear trend. Only the trend is standardized: the RBF terms already lie between 0 and 1, like the
    one-hot columns, and standardizing them divides by a near-zero spread when a training window holds no instance
    of a key date (a 6-month window without Memorial Day), which made predictions overflow."""
    encode = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), ["station", "station_day_type", "dow", "doy_bucket"]),
        ("flags", "passthrough", ["holiday"]),
        ("rbf", "passthrough", make_column_selector(pattern="^rbf_")),
        ("trend", StandardScaler() if trend else "drop", ["trend"])], sparse_threshold=1.0)
    return SmearedLogRegressor(Pipeline([("interact", FunctionTransformer(_add_station_day_type)),
                                         ("encode", encode), ("ridge", Ridge(alpha=alpha))]))


def _forest_pipeline(criterion: str, min_samples_leaf: int, max_features: float, max_samples: float,
                     max_depth, n_estimators: int, n_jobs: int, random_state: int) -> Pipeline:
    encode = ColumnTransformer(
        [("station", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["station"])],
        remainder="passthrough")
    forest = RandomForestRegressor(n_estimators=n_estimators, criterion=criterion, min_samples_leaf=min_samples_leaf,
                                   max_features=max_features, max_samples=max_samples, max_depth=max_depth,
                                   bootstrap=True, oob_score=False, n_jobs=n_jobs, random_state=random_state)
    return Pipeline([("encode", encode), ("forest", forest)])


class BaselineForest(RegressorMixin, BaseEstimator):
    """Random forest on entries relative to each complex's own baseline, so it predicts ratios, not raw levels.

    The baseline is the complex's mean log entries by day type over the last 52 weeks of training (StationBaseline,
    fitted on training rows only). criterion="squared_error" fits log entries minus the baseline (with a smearing
    factor back on the entry scale); criterion="poisson" fits entries divided by exp(baseline).
    """

    def __init__(self, criterion: str = "squared_error", min_samples_leaf: int = 20, max_features: float = 0.5,
                 max_samples: float = 0.5, max_depth=None, n_estimators: int = N_ESTIMATORS,
                 window_days: int = BASELINE_DAYS, n_jobs: int = N_JOBS, random_state: int = RANDOM_STATE):
        self.criterion = criterion
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.window_days = window_days
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _base(self, X: pd.DataFrame) -> np.ndarray:
        return self.baseline_.transform(X[["station", "day_type", "day"]].to_numpy()).ravel()

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, dtype=float)
        log_y = np.log(y)
        self.baseline_ = StationBaseline(self.window_days).fit(X[["station", "day_type", "day"]].to_numpy(), log_y)
        base = self._base(X)
        target = log_y - base if self.criterion == "squared_error" else y / np.exp(base)
        self.pipeline_ = _forest_pipeline(self.criterion, self.min_samples_leaf, self.max_features, self.max_samples,
                                          self.max_depth, self.n_estimators, self.n_jobs, self.random_state)
        self.pipeline_.fit(X[FOREST_FEATURES], target)
        if self.criterion == "squared_error":
            fitted = self.pipeline_.predict(X[FOREST_FEATURES])
            self.smearing_ = float(np.mean(np.exp(log_y - base - fitted)))
        else:
            self.smearing_ = 1.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "pipeline_")
        base, fitted = self._base(X), self.pipeline_.predict(X[FOREST_FEATURES])
        if self.criterion == "squared_error":
            return np.exp(base + fitted) * self.smearing_
        return np.exp(base) * fitted


class RidgePlusForest(RegressorMixin, BaseEstimator):
    """Ridge carries the trend and the station levels; a forest models what Ridge leaves (log residuals)."""

    def __init__(self, alpha: float = 1.0, trend: bool = True, min_samples_leaf: int = 20, max_features: float = 0.5,
                 max_samples: float = 0.5, n_estimators: int = N_ESTIMATORS, n_jobs: int = N_JOBS,
                 random_state: int = RANDOM_STATE):
        self.alpha = alpha
        self.trend = trend
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.n_estimators = n_estimators
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y):
        log_y = np.log(np.asarray(y, dtype=float))
        self.ridge_ = ridge_model(self.alpha, self.trend).fit(X, y)
        residual = log_y - self.ridge_.regressor_.predict(X)
        self.pipeline_ = _forest_pipeline("squared_error", self.min_samples_leaf, self.max_features, self.max_samples,
                                          None, self.n_estimators, self.n_jobs, self.random_state)
        self.pipeline_.fit(X[FOREST_FEATURES], residual)
        self.smearing_ = float(np.mean(np.exp(residual - self.pipeline_.predict(X[FOREST_FEATURES]))))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "pipeline_")
        return np.exp(self.ridge_.regressor_.predict(X) + self.pipeline_.predict(X[FOREST_FEATURES])) * self.smearing_


class SeasonalNaive(RegressorMixin, BaseEstimator):
    """Same complex, same weekday 52 weeks (364 days) earlier, from training rows only.

    When that day isn't in training (missing, or after the cutoff, as for the last day of a 365-day horizon), it
    uses 104 weeks earlier, then the complex's weekday mean over the last 52 weeks of training.
    """

    def fit(self, X: pd.DataFrame, y):
        frame = pd.DataFrame({"station": X["station"].to_numpy(), "day": X["day"].to_numpy(),
                              "y": np.asarray(y, dtype=float)})
        self.values_ = frame.set_index(["station", "day"])["y"]
        last = frame[frame.day > frame.day.max() - BASELINE_DAYS]
        self.weekday_means_ = last.assign(dow=(last.day + 3) % 7).groupby(["station", "dow"])["y"].mean()
        self.overall_ = float(frame.y.mean())
        return self

    def predict_with_sources(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        station, day = X["station"].to_numpy(), X["day"].to_numpy()
        pred = np.full(len(X), np.nan)
        source = np.full(len(X), "overall_mean", dtype=object)
        for lag, name in ((364, "lag_364"), (728, "lag_728")):
            miss = np.isnan(pred)
            found = self.values_.reindex(pd.MultiIndex.from_arrays([station[miss], day[miss] - lag])).to_numpy()
            pred[miss], source[np.flatnonzero(miss)[~np.isnan(found)]] = found, name
        miss = np.isnan(pred)
        found = self.weekday_means_.reindex(pd.MultiIndex.from_arrays([station[miss], (day[miss] + 3) % 7])).to_numpy()
        pred[miss], source[np.flatnonzero(miss)[~np.isnan(found)]] = found, "weekday_mean"
        source[np.isnan(pred)] = "overall_mean"
        return np.where(np.isnan(pred), self.overall_, pred), source

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "values_")
        return self.predict_with_sources(X)[0]


def make_model(name: str, params: dict | None = None):
    params = params or {}
    if name == "seasonal_naive":
        return SeasonalNaive()
    if name == "ridge":
        return ridge_model(params.get("alpha", 1.0), params.get("trend", True))
    if name == "forest":
        return BaselineForest(**params)
    if name == "ridge_plus_forest":
        return RidgePlusForest(**params)
    raise ValueError(name)


# ---------------------------------------------------------------- folds, scores, searches

def date_folds(dates: pd.Series, n_splits: int = N_TUNING_FOLDS, test_days: int = TUNING_TEST_DAYS,
               gap_days: int = GAP_DAYS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining folds over unique dates, mapped back to rows, so no date falls on both sides."""
    values = pd.DatetimeIndex(dates).normalize()
    unique = np.unique(values)
    if (np.diff(unique) != np.timedelta64(1, "D")).any():
        raise ValueError("Tuning dates aren't consecutive, so a gap in dates wouldn't be a gap in days")
    folds = []
    for train, test in TimeSeriesSplit(n_splits=n_splits, test_size=test_days, gap=gap_days).split(unique):
        folds.append((np.flatnonzero(np.isin(values, unique[train])), np.flatnonzero(np.isin(values, unique[test]))))
    return folds


def mae_log(y, pred) -> float:
    return float(np.mean(np.abs(np.log(np.asarray(y, dtype=float)) - np.log(np.asarray(pred, dtype=float)))))


def median_abs_log(y, pred) -> float:
    """Reported beside the selection measure: a few closure days (1 or 2 entries) dominate the mean of log errors."""
    return float(np.median(np.abs(np.log(np.asarray(y, dtype=float)) - np.log(np.asarray(pred, dtype=float)))))


def fold_scores(estimator, X: pd.DataFrame, y) -> dict[str, float]:
    """Selection score (negative MAE of log entries) plus zone-total errors, from one prediction."""
    y, pred = np.asarray(y, dtype=float), estimator.predict(X)
    inside = X["inside"].to_numpy() == 1
    e_in = pred[inside].sum() / y[inside].sum() - 1
    e_out = pred[~inside].sum() / y[~inside].sum() - 1
    return {"neg_mae_log": -mae_log(y, pred), "median_abs_log_error": median_abs_log(y, pred),
            "inside_total_error": float(e_in),
            "outside_total_error": float(e_out), "inside_relative_error": float((1 + e_in) / (1 + e_out) - 1)}


def make_search(estimator, grid: dict, folds: list) -> GridSearchCV:
    """Grid search on the date-blocked folds only (never default k-fold), ranked by MAE of log entries."""
    return GridSearchCV(estimator, grid, cv=folds, scoring=fold_scores, refit=False, n_jobs=1,
                        error_score="raise")


def _readable(params: dict) -> dict:
    out = {}
    for key, value in params.items():
        short = key.split("__")[-1]
        if short == "trend":
            value = not (isinstance(value, str) and value == "drop") if not isinstance(value, bool) else value
        out[short] = value
    return out


def tune(X: pd.DataFrame, y: np.ndarray, folds: list) -> tuple[dict, pd.DataFrame]:
    """Choose each model's hyperparameters on the tuning folds; returns the choices and every configuration."""
    tables, chosen = [], {}
    searches = {"ridge": (ridge_model(), RIDGE_GRID), "forest": (BaselineForest(), FOREST_GRID)}
    for name, (estimator, grid) in searches.items():
        log(f"tuning {name}")
        search = make_search(estimator, grid, folds).fit(X, y)
        tables.append(_cv_table(name, search.cv_results_))
        chosen[name] = _readable(search.cv_results_["params"][int(np.argmax(search.cv_results_["mean_test_neg_mae_log"]))])
    log("tuning ridge_plus_forest")
    hybrid = RidgePlusForest(alpha=chosen["ridge"]["alpha"], trend=chosen["ridge"]["trend"])
    search = make_search(hybrid, HYBRID_GRID, folds).fit(X, y)
    tables.append(_cv_table("ridge_plus_forest", search.cv_results_))
    best = _readable(search.cv_results_["params"][int(np.argmax(search.cv_results_["mean_test_neg_mae_log"]))])
    chosen["ridge_plus_forest"] = {"alpha": chosen["ridge"]["alpha"], "trend": chosen["ridge"]["trend"], **best}
    log("scoring seasonal_naive on the folds")
    search = make_search(SeasonalNaive(), {}, folds).fit(X, y)
    tables.append(_cv_table("seasonal_naive", search.cv_results_))
    chosen["seasonal_naive"] = {}
    return chosen, pd.concat(tables, ignore_index=True)


def _cv_table(model: str, results: dict) -> pd.DataFrame:
    rows = []
    for i, params in enumerate(results["params"]):
        row = {"model": model, "params": json.dumps(_readable(params), default=str),
               "mean_mae_log": -results["mean_test_neg_mae_log"][i], "std_mae_log": results["std_test_neg_mae_log"][i],
               "mean_median_abs_log_error": results["mean_test_median_abs_log_error"][i],
               "mean_fit_seconds": results["mean_fit_time"][i]}
        for k in range(N_TUNING_FOLDS):
            row[f"fold{k + 1}_mae_log"] = -results[f"split{k}_test_neg_mae_log"][i]
            for metric in ("median_abs_log_error", "inside_total_error", "outside_total_error", "inside_relative_error"):
                row[f"fold{k + 1}_{metric}"] = results[f"split{k}_test_{metric}"][i]
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- evaluation helpers

def metrics(y, pred) -> dict[str, float]:
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    return {"rows": int(len(y)), "mae_log": mae_log(y, pred), "median_abs_log_error": median_abs_log(y, pred),
            "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
            "mae": float(np.mean(np.abs(pred - y))), "mape": float(np.mean(np.abs(pred - y) / y)),
            "total_error": float(pred.sum() / y.sum() - 1)}


def window_quarter(dates: pd.Series, start: pd.Timestamp) -> np.ndarray:
    """Quarter of a 365-day window that starts on the 5th of a month: 1 = days 5 of month 1 to 4 of month 4."""
    months = (dates.dt.year - start.year) * 12 + (dates.dt.month - start.month) - (dates.dt.day < start.day)
    return (months // 3 + 1).to_numpy()


def evaluation_frame(rows: pd.DataFrame, train: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Groups for error analysis: zone, borough, size quintile (training mean entries), day type, quarter."""
    size = train.groupby("station").entries.mean()
    quintile = pd.qcut(size.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    day_type = np.select([rows["day_type"] == 0, rows["day_type"] == 1], ["weekday", "saturday"],
                         "sunday_or_holiday")
    return pd.DataFrame({"zone": rows["zone"].to_numpy(), "borough": rows["borough"].to_numpy(),
                         "size_quintile": rows["station"].map(quintile).to_numpy(), "day_type": day_type,
                         "quarter": window_quarter(rows["date"], start)}, index=rows.index)


def group_metrics(y: np.ndarray, predictions: dict[str, np.ndarray], groups: pd.DataFrame) -> pd.DataFrame:
    out = []
    for model, pred in predictions.items():
        out.append({"model": model, "group": "all", "value": "all", **metrics(y, pred)})
        for column in ("zone", "borough", "size_quintile", "day_type", "quarter"):
            for value, index in groups.groupby(column).indices.items():
                out.append({"model": model, "group": column, "value": str(value), **metrics(y[index], pred[index])})
        for (zone, quarter), index in groups.groupby(["zone", "quarter"]).indices.items():
            out.append({"model": model, "group": "zone_quarter", "value": f"{zone} q{quarter}",
                        **metrics(y[index], pred[index])})
    return pd.DataFrame(out)


def block_bootstrap(daily: pd.DataFrame, reps: int = BOOT_REPS, block: int = BLOCK_DAYS,
                    seed: int = RANDOM_STATE) -> dict[str, tuple[float, float]]:
    """Circular moving-block bootstrap over dates (28-day blocks) for the zone gaps (observed / forecast - 1)."""
    values = daily[["obs_inside", "pred_inside", "obs_outside", "pred_outside"]].to_numpy()
    n = len(values)
    starts = np.random.default_rng(seed).integers(0, n, size=(reps, math.ceil(n / block)))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    sums = values[index].sum(axis=1)
    gap_in, gap_out = sums[:, 0] / sums[:, 1] - 1, sums[:, 2] / sums[:, 3] - 1
    draws = {"gap_inside": gap_in, "gap_outside": gap_out, "inside_relative": (1 + gap_in) / (1 + gap_out) - 1}
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in draws.items()}


def zone_gaps(rows: pd.DataFrame, predictions: dict[str, np.ndarray], label: str) -> list[dict]:
    out = []
    for model, pred in predictions.items():
        frame = pd.DataFrame({"date": rows["date"].to_numpy(), "inside": rows["inside"].to_numpy(),
                              "obs": rows["entries"].to_numpy(), "pred": pred})
        daily = frame.pivot_table(index="date", columns="inside", values=["obs", "pred"], aggfunc="sum")
        daily.columns = [f"{v}_{'inside' if z == 1 else 'outside'}" for v, z in daily.columns]
        totals = daily.sum()
        g_in = totals.obs_inside / totals.pred_inside - 1
        g_out = totals.obs_outside / totals.pred_outside - 1
        rel = (1 + g_in) / (1 + g_out) - 1
        ci = block_bootstrap(daily)
        for name, value in (("gap_inside", g_in), ("gap_outside", g_out), ("inside_relative", rel)):
            out.append({"window": label, "model": model, "measure": name, "value": float(value),
                        "ci_low": ci[name][0], "ci_high": ci[name][1], "days": int(len(daily))})
    return out


def balanced_stations(rows: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> set[str]:
    window = rows[(rows.date >= start) & (rows.date <= end)]
    days = window.date.nunique()
    counts = window.groupby("station").date.nunique()
    return set(counts[counts == days].index)


def _sarima_exog(dates: pd.DatetimeIndex) -> pd.DataFrame:
    calendar = CalendarFeatures().fit(day_number(dates).reshape(-1, 1)).transform(day_number(dates).reshape(-1, 1))
    doy = np.asarray(dates.dayofyear, dtype=float)
    frame = pd.DataFrame({"holiday": calendar[:, 3]}, index=dates)
    for k in (1, 2):
        frame[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        frame[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    return frame


def sarima_forecast(train_daily: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """SARIMA(1,0,1)(1,1,1,7) on log daily totals, with holiday and annual Fourier terms as exogenous inputs."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    train_daily = train_daily.asfreq("D")
    if train_daily.isna().any():
        raise ValueError("SARIMA training series has missing days")
    model = SARIMAX(np.log(train_daily), exog=_sarima_exog(train_daily.index), order=(1, 0, 1),
                    seasonal_order=(1, 1, 1, 7))
    fit = model.fit(disp=False, maxiter=200)
    forecast = fit.get_forecast(len(dates), exog=_sarima_exog(dates)).predicted_mean
    return pd.Series(np.exp(forecast.to_numpy()), index=dates)


def balanced_totals(train: pd.DataFrame, test: pd.DataFrame, predictions: dict[str, np.ndarray], label: str,
                    end: pd.Timestamp) -> list[dict]:
    """Zone totals over complexes present every day from January 1, 2022 to the end of the window, with SARIMA."""
    keep = balanced_stations(pd.concat([train, test]), TRAIN_START, end)
    out = []
    test_dates = pd.date_range(test.date.min(), end)
    for zone in ("inside", "outside"):
        tr = train[(train.station.isin(keep)) & (train.zone == zone)].groupby("date").entries.sum()
        mask = (test.station.isin(keep) & (test.zone == zone)).to_numpy()
        observed = test[mask].groupby("date").entries.sum()
        sarima = sarima_forecast(tr, test_dates).reindex(observed.index)
        totals = {"sarima": sarima.sum()}
        for model, pred in predictions.items():
            totals[model] = pred[mask].sum()
        for model, total in totals.items():
            out.append({"window": label, "zone": zone, "model": model, "complexes": len(keep & set(
                test[test.zone == zone].station)), "observed": float(observed.sum()), "forecast": float(total),
                "gap": float(observed.sum() / total - 1)})
    return out


# ---------------------------------------------------------------- descriptive pieces (pre-toll only)

def quick_looks(pre: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Station-day entries by zone and day type, daily-total correlations by year, and station volumes."""
    day_type = np.select([pre["day_type"] == 0, pre["day_type"] == 1], ["weekday", "saturday"], "sunday_or_holiday")
    percentiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    describe = (pre.assign(day_type_name=day_type).groupby(["zone", "day_type_name"]).entries
                .describe(percentiles=percentiles).reset_index())
    daily = pre.pivot_table(index="date", columns="zone", values="entries", aggfunc="sum")
    weekday_norm = daily.groupby([daily.index.year, daily.index.dayofweek]).transform("mean")
    rows = []
    for year, frame in daily.groupby(daily.index.year):
        if frame.index.min().month != 1 or frame.index.max() != pd.Timestamp(year, 12, 31):
            continue
        dev = frame - weekday_norm.loc[frame.index]
        rows.append({"year": year, "days": len(frame), "pearson_daily_totals": frame.inside.corr(frame.outside),
                     "pearson_after_removing_weekday_means": dev.inside.corr(dev.outside)})
    volume = pre[(pre.date >= BACKTEST_START) & (pre.date < TOLL)].groupby("station").entries.mean()
    return describe, pd.DataFrame(rows), volume


def anomalies(pre: pd.DataFrame, contamination: float = 0.001) -> pd.DataFrame:
    """Unusual station-days for review only (nothing is dropped): IsolationForest on log entries relative to the
    complex's weekday mean for that year, with the neighboring days' deviations."""
    frame = pre[["station", "station_complex", "zone", "date", "entries"]].sort_values(["station", "date"]).copy()
    frame["log"] = np.log(frame.entries)
    frame["norm"] = frame.groupby(["station", frame.date.dt.year, frame.date.dt.dayofweek]).log.transform("mean")
    frame["deviation"] = frame.log - frame.norm
    by_station = frame.groupby("station")
    for name, shift in (("previous", 1), ("next", -1)):
        neighbor = by_station.deviation.shift(shift)
        adjacent = (by_station.date.shift(shift) - frame.date).abs() == pd.Timedelta(days=1)
        frame[f"deviation_{name}"] = neighbor.where(adjacent, 0.0).fillna(0.0)
    features = frame[["deviation", "deviation_previous", "deviation_next"]].to_numpy()
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=RANDOM_STATE)
    flagged = model.fit_predict(features) == -1
    frame["score"] = model.score_samples(features)
    out = frame[flagged].assign(weekday_norm_entries=lambda f: np.exp(f.norm)).sort_values("score")
    return out[["station", "station_complex", "zone", "date", "entries", "weekday_norm_entries", "deviation",
                "deviation_previous", "deviation_next", "score"]]


# ---------------------------------------------------------------- inspection (a date-blocked validation fold)

INSPECT_COLUMNS = ["station", "day_type", "dow", "doy_bucket", "holiday", *[f"rbf_{k}" for k in KEY_DATES], "trend"]


def importance_table(models: dict, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Permutation importance (increase in MAE of log entries) on a validation fold. Impurity importances, which
    favor many-valued features such as the complex, aren't reported."""
    scorer = make_scorer(mae_log, greater_is_better=False)
    rows = []
    for name, model in models.items():
        result = permutation_importance(model, X, y, scoring=scorer, n_repeats=3, random_state=RANDOM_STATE,
                                        n_jobs=1)
        for i, column in enumerate(X.columns):
            if column in INSPECT_COLUMNS:
                rows.append({"model": name, "feature": column, "importance_mean": float(result.importances_mean[i]),
                             "importance_std": float(result.importances_std[i])})
    return pd.DataFrame(rows).sort_values(["model", "importance_mean"], ascending=[True, False])


def partial_dependence_table(models: dict, X: pd.DataFrame, sample: int = 4000) -> pd.DataFrame:
    rows = []
    X = X.sample(min(sample, len(X)), random_state=RANDOM_STATE)
    for name, model in models.items():
        for feature in ("doy_bucket", "day_type"):
            result = partial_dependence(model, X, [feature], kind="average", categorical_features=[feature])
            average = result["average"][0]
            for value, prediction in zip(result["grid_values"][0], average):
                rows.append({"model": name, "feature": feature, "value": float(value),
                             "average_prediction": float(prediction),
                             "relative_to_mean": float(prediction / average.mean() - 1)})
    return pd.DataFrame(rows)


def residual_acf(rows: pd.DataFrame, predictions: dict[str, np.ndarray], lags: int = 28) -> pd.DataFrame:
    """ACF and PACF of the daily mean log residual (observed minus forecast) across complexes."""
    from statsmodels.tsa.stattools import acf, pacf

    out = []
    for model, pred in predictions.items():
        daily = (pd.Series(np.log(rows.entries.to_numpy()) - np.log(pred), index=rows.date.to_numpy())
                 .groupby(level=0).mean())
        bound = 1.96 / math.sqrt(len(daily))
        for kind, values in (("acf", acf(daily, nlags=lags)), ("pacf", pacf(daily, nlags=lags))):
            for lag, value in enumerate(values):
                if lag:
                    out.append({"model": model, "kind": kind, "lag": lag, "value": float(value), "bound": bound})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- stages

def load_rows(build_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Station-days of the population from start to end (inclusive), with zone and borough."""
    panel, stations, provenance = load_panel(build_dir)
    rows = panel[(panel.date >= start) & (panel.date <= end) & ~panel.station.isin(LEFT_OUT)]
    rows = rows[["date", "station", "station_complex", "borough", "zone", "inside", "entries"]]
    return rows.sort_values(["date", "station"]).reset_index(drop=True), stations, provenance


def fit_predict(config: dict, train: pd.DataFrame, X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[dict, dict]:
    fitted, predictions = {}, {}
    for name in MODELS:
        log(f"fitting {name} on {len(X_train):,} rows")
        model = make_model(name, config["chosen"][name]).fit(X_train, train.entries.to_numpy())
        fitted[name], predictions[name] = model, model.predict(X_test)
    return fitted, predictions


def backtest(config: dict, pre: pd.DataFrame, X_pre: pd.DataFrame) -> dict:
    """Train through January 4, 2024; forecast the last pre-toll year. Chooses nothing."""
    train_mask = (pre.date < BACKTEST_START).to_numpy()
    test_mask = ((pre.date >= BACKTEST_START) & ~((pre.date.dt.month == 2) & (pre.date.dt.day == 29))).to_numpy()
    train, test = pre[train_mask], pre[test_mask].reset_index(drop=True)
    X_train, X_test = X_pre[train_mask], X_pre[test_mask].reset_index(drop=True)
    fitted, predictions = fit_predict(config, train, X_train, X_test)
    _, sources = fitted["seasonal_naive"].predict_with_sources(X_test)
    groups = evaluation_frame(test.assign(day_type=X_test["day_type"]), train, BACKTEST_START)
    return {"test": test, "X_test": X_test, "predictions": predictions,
            "metrics": group_metrics(test.entries.to_numpy(), predictions, groups),
            "gaps": zone_gaps(test, predictions, "backtest_2024"),
            "balanced": balanced_totals(train, test, predictions, "backtest_2024", TOLL - pd.Timedelta(days=1)),
            "naive_sources": pd.Series(sources).value_counts().to_dict(), "train_mask": train_mask}


def learning_curves(config: dict, pre: pd.DataFrame, X_pre: pd.DataFrame) -> pd.DataFrame:
    """MAE of log entries on the 2024 backtest year by months of training (6 to 24, the most recent). A diagnostic:
    the training window is fixed in advance (all data from January 1, 2022) and isn't chosen from this."""
    train_rows = np.flatnonzero((pre.date < BACKTEST_START).to_numpy())
    order = np.argsort(pre.date.to_numpy()[train_rows].astype("datetime64[D]").astype(np.int64), kind="stable")
    train_rows = train_rows[order[::-1]]  # most recent first, so learning_curve's train[:n] is the last n rows
    test_rows = np.flatnonzero(((pre.date >= BACKTEST_START) &
                                ~((pre.date.dt.month == 2) & (pre.date.dt.day == 29))).to_numpy())
    sizes = [int((pre.date.iloc[train_rows] >= BACKTEST_START - pd.DateOffset(months=m)).sum()) for m in (6, 12, 18, 24)]
    scorer = make_scorer(mae_log, greater_is_better=False)
    out = []
    for name in ("ridge", "forest"):
        log(f"learning curve: {name}")
        _, _, scores = learning_curve(make_model(name, config["chosen"][name]), X_pre, pre.entries.to_numpy(),
                                      train_sizes=sizes, cv=[(train_rows, test_rows)], scoring=scorer, shuffle=False,
                                      n_jobs=1, error_score="raise")
        for months, size, score in zip((6, 12, 18, 24), sizes, scores[:, 0]):
            out.append({"model": name, "training_months": months, "training_rows": size, "mae_log": -float(score)})
    return pd.DataFrame(out)


def inspect_last_fold(config: dict, X_tune: pd.DataFrame, y_tune: np.ndarray, folds: list) -> tuple:
    train, test = folds[-1]
    models = {name: make_model(name, config["chosen"][name]).fit(X_tune.iloc[train], y_tune[train])
              for name in ("ridge", "forest", "ridge_plus_forest")}
    X_test = X_tune.iloc[test][INSPECT_COLUMNS + ["day"]].copy()
    return (importance_table(models, X_test, y_tune[test]), partial_dependence_table(models, X_test))


def final_forecast(config: dict, build_dir: Path, pre: pd.DataFrame, X_pre: pd.DataFrame, out: Path) -> dict:
    """The only function that reads post-toll rows. Trains on all pre-toll data and forecasts the first toll year."""
    post, _, _ = load_rows(build_dir, TOLL, FORECAST_END)
    if post.date.nunique() != 365:
        raise ValueError(f"Forecast year has {post.date.nunique()} days, expected 365")
    X_post = design(post)
    fitted, predictions = fit_predict(config, pre, X_pre, X_post)
    models_dir = out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name, model in fitted.items():
        path = models_dir / f"{name}.joblib"
        joblib.dump(model, path, compress=3)
        saved[path.name] = sha256(path)
    groups = evaluation_frame(post.assign(day_type=X_post["day_type"]), pre, TOLL)
    gap_by_group = []
    for model, pred in predictions.items():
        for column in ("zone", "borough", "size_quintile", "day_type", "quarter"):
            for value, index in groups.groupby(column).indices.items():
                obs = post.entries.to_numpy()[index]
                gap_by_group.append({"model": model, "group": column, "value": str(value), "rows": len(index),
                                     "observed": float(obs.sum()), "forecast": float(pred[index].sum()),
                                     "gap": float(obs.sum() / pred[index].sum() - 1)})
    station_gap = (pd.DataFrame({"station": post.station, "station_complex": post.station_complex,
                                 "zone": post.zone, "borough": post.borough, "observed": post.entries,
                                 "forecast": predictions[config["primary_model"]]})
                   .groupby(["station", "station_complex", "zone", "borough"], as_index=False)[["observed", "forecast"]]
                   .sum())
    station_gap["gap"] = station_gap.observed / station_gap.forecast - 1
    return {"post": post, "predictions": predictions, "gaps": zone_gaps(post, predictions, "forecast_2025"),
            "balanced": balanced_totals(pre, post, predictions, "forecast_2025", FORECAST_END),
            "gap_by_group": pd.DataFrame(gap_by_group), "station_gap": station_gap, "models_sha256": saved}


def monthly_gaps(windows: list[tuple[str, pd.DataFrame, np.ndarray]]) -> pd.DataFrame:
    out = []
    for label, rows, pred in windows:
        frame = pd.DataFrame({"month": rows.date.dt.to_period("M").astype(str), "zone": rows.zone,
                              "observed": rows.entries.to_numpy(), "forecast": pred, "date": rows.date})
        grouped = frame.groupby(["month", "zone"]).agg(observed=("observed", "sum"), forecast=("forecast", "sum"),
                                                        days=("date", "nunique")).reset_index()
        grouped["gap"] = grouped.observed / grouped.forecast - 1
        out.append(grouped.assign(window=label))
    return pd.concat(out, ignore_index=True)


def redraw_charts(out: Path) -> None:
    """Redraw the charts from a finished run's CSVs; refit nothing. The manifest's output checksums are refreshed."""
    import charts_forecast

    manifest = json.loads((out / "forecast_manifest.json").read_text())
    if manifest.get("stage") != "complete":
        raise ValueError("The run in this folder isn't complete")
    charts_forecast.draw_all(out)
    manifest["outputs_sha256"] = {p.name: sha256(p) for p in sorted(out.glob("*"))
                                  if p.is_file() and p.name != "forecast_manifest.json"}
    manifest["charts_redrawn_at_utc"] = _now()
    write_json(out / "forecast_manifest.json", manifest)
    log("charts redrawn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", type=Path, default=OUTPUT_DIR / "build")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "forecast")
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--charts-only", action="store_true",
                        help="Redraw the charts from the CSVs in --out and refresh the manifest's checksums.")
    args = parser.parse_args()
    if args.charts_only:
        redraw_charts(args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    started = _now()

    pre, stations, provenance = load_rows(args.build, TRAIN_START, TOLL - pd.Timedelta(days=1))
    if pre.station.nunique() != N_COMPLEXES:
        raise ValueError(f"Expected {N_COMPLEXES} complexes before the toll, found {pre.station.nunique()}")
    X_pre = design(pre)
    pre = pre.assign(day_type=X_pre["day_type"].to_numpy())
    log(f"pre-toll rows: {len(pre):,}, complexes: {pre.station.nunique()}, days: {pre.date.nunique()}")

    describe, correlations, volume = quick_looks(pre)
    describe.to_csv(args.out / "forecast_quick_look.csv", index=False)
    correlations.to_csv(args.out / "forecast_daily_total_correlation.csv", index=False)
    volume.rename("mean_daily_entries_2024").to_csv(args.out / "forecast_station_volume.csv")
    log("anomaly review list")
    anomalies(pre).to_csv(args.out / "forecast_anomalies.csv", index=False, date_format="%Y-%m-%d")

    tune_mask = (pre.date <= TUNING_END).to_numpy()
    X_tune, y_tune = X_pre[tune_mask].reset_index(drop=True), pre.entries.to_numpy()[tune_mask]
    folds = date_folds(pre.date[tune_mask])
    fold_dates = pd.DataFrame([{"fold": k + 1, "train_start": pre.date[tune_mask].iloc[tr].min(),
                                "train_end": pre.date[tune_mask].iloc[tr].max(),
                                "test_start": pre.date[tune_mask].iloc[te].min(),
                                "test_end": pre.date[tune_mask].iloc[te].max()} for k, (tr, te) in enumerate(folds)])
    fold_dates.to_csv(args.out / "forecast_tuning_folds.csv", index=False, date_format="%Y-%m-%d")
    chosen, tuning = tune(X_tune, y_tune, folds)
    tuning.to_csv(args.out / "forecast_tuning.csv", index=False)
    scores = {m: float(tuning[tuning.model == m].mean_mae_log.min()) for m in MODELS}
    primary = min(("ridge", "forest", "ridge_plus_forest"), key=lambda m: scores[m])

    config = {"stage": "configured", "configured_at_utc": _now(), "chosen": chosen, "tuning_mae_log": scores,
              "primary_model": primary,
              "frame": {"target": "daily entries per station complex", "unit": "station-day",
                        "population": "424 subway complexes (501 and 502 left out)",
                        "training_start": str(TRAIN_START.date()), "tuning_end": str(TUNING_END.date()),
                        "backtest": "train through 2024-01-04; forecast 2024-01-05 to 2025-01-04 without 2024-02-29",
                        "forecast": "train 2022-01-01 to 2025-01-04; forecast 2025-01-05 to 2026-01-04",
                        "horizon_days": 365, "selection_measure": "mean absolute error of log entries",
                        "tuning_folds": {"n_splits": N_TUNING_FOLDS, "test_days": TUNING_TEST_DAYS,
                                         "gap_days": GAP_DAYS},
                        "reading_rule": ("If a model's backtest 95% interval for the inside-relative gap excludes "
                                         "zero, its forecast-year gap isn't interpreted."),
                        "bootstrap": {"block_days": BLOCK_DAYS, "reps": BOOT_REPS, "kind": "circular moving block"}},
              "grids": {"ridge": {"alpha": RIDGE_GRID["regressor__ridge__alpha"], "trend": [True, False]},
                        "forest": FOREST_GRID, "ridge_plus_forest": HYBRID_GRID},
              "fixed": {"n_estimators": N_ESTIMATORS, "n_jobs": N_JOBS, "random_state": RANDOM_STATE,
                        "baseline_days": BASELINE_DAYS, "forest_max_depth": None}}
    write_json(args.out / "forecast_manifest.json", {**config, "provenance": provenance})
    log(f"configuration written; primary model {primary}")

    bt = backtest(config, pre, X_pre)
    bt["metrics"].to_csv(args.out / "forecast_backtest_metrics.csv", index=False)
    importance, dependence = inspect_last_fold(config, X_tune, y_tune, folds)
    importance.to_csv(args.out / "forecast_permutation_importance.csv", index=False)
    dependence.to_csv(args.out / "forecast_partial_dependence.csv", index=False)
    acf_table = residual_acf(bt["test"], {m: bt["predictions"][m] for m in ("ridge", "forest", "ridge_plus_forest")})
    acf_table.to_csv(args.out / "forecast_residual_acf.csv", index=False)
    curves = learning_curves(config, pre, X_pre)
    curves.to_csv(args.out / "forecast_learning_curve.csv", index=False)

    final = final_forecast(config, args.build, pre, X_pre, args.out)
    gaps = pd.DataFrame(bt["gaps"] + final["gaps"])
    gaps.to_csv(args.out / "forecast_gaps.csv", index=False)
    pd.DataFrame(bt["balanced"] + final["balanced"]).to_csv(args.out / "forecast_balanced_totals.csv", index=False)
    final["gap_by_group"].to_csv(args.out / "forecast_gap_by_group.csv", index=False)
    final["station_gap"].to_csv(args.out / "forecast_station_gap.csv", index=False)
    monthly = monthly_gaps([("backtest_2024", bt["test"], bt["predictions"][primary]),
                            ("forecast_2025", final["post"], final["predictions"][primary])])
    monthly.to_csv(args.out / "forecast_monthly_gap.csv", index=False)

    overall = bt["metrics"][bt["metrics"].group == "all"].set_index("model")
    backtest_rel = gaps[(gaps.window == "backtest_2024") & (gaps.measure == "inside_relative")].set_index("model")
    reading = {m: {"backtest_inside_relative": float(backtest_rel.loc[m, "value"]),
                   "interval": [float(backtest_rel.loc[m, "ci_low"]), float(backtest_rel.loc[m, "ci_high"])],
                   "interpreted": bool(backtest_rel.loc[m, "ci_low"] <= 0 <= backtest_rel.loc[m, "ci_high"])}
               for m in MODELS}
    results = {"generated_at_utc": _now(), "primary_model": primary, "chosen": chosen, "tuning_mae_log": scores,
               "backtest_mae_log": overall.mae_log.to_dict(),
               "beats_seasonal_naive_in_backtest": {m: bool(overall.loc[m, "mae_log"] < overall.loc["seasonal_naive",
                                                                                                    "mae_log"])
                                                    for m in MODELS if m != "seasonal_naive"},
               "seasonal_naive_sources_backtest": {k: int(v) for k, v in bt["naive_sources"].items()}, "reading_rule": reading,
               "gaps": gaps.to_dict(orient="records"),
               "note": ("Descriptive: observed / forecast - 1. Not evidence that the toll caused anything; the "
                        "phase 1 fixed-effects comparison is the main result.")}
    write_json(args.out / "results.json", results)

    if not args.no_charts:
        import charts_forecast
        charts_forecast.draw_all(args.out)
    outputs = {p.name: sha256(p) for p in sorted(args.out.glob("*")) if p.is_file() and p.name != "forecast_manifest.json"}
    write_json(args.out / "forecast_manifest.json", {
        **config, "stage": "complete", "started_at_utc": started, "finished_at_utc": _now(),
        "provenance": provenance, "models_sha256": final["models_sha256"],
        "versions": {"python_packages": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                                         "numpy": np.__version__, "joblib": joblib.__version__,
                                         "statsmodels": version("statsmodels")}},
        "outputs_sha256": outputs})
    log("done")


if __name__ == "__main__":
    main()
