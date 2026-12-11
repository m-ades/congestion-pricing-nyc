"""Phase 1: subway entries at station complexes inside vs. outside the Congestion Relief Zone.

Reads the station-day panel and station assignments written by build_station_day.py, and writes tables (CSV),
charts (PNG), results.json, and analysis_manifest.json to outputs/analysis/ (or --out).

Design:
- Primary sample: the 365 days before the toll (January 5, 2024 to January 4, 2025, without February 29, 2024)
  and the first 365 days of tolling (January 5, 2025 to January 4, 2026).
- Primary model: Poisson regression (PPML) of station-day entries on inside x post, with station-complex and date
  fixed effects. exp(beta) - 1 is the relative change in average station-day entries inside the zone, compared
  with outside it. It is a descriptive comparison, not automatically a causal effect.
- Uncertainty: two-way clustered by station complex and date (Cameron, Gelbach, and Miller). There is one treated
  zone, so every interval is conditional on that one zone.
- Cross-checks: OLS on log entries with the same fixed effects, and the raw 2 x 2 ratio of means.
- Event study: quarters -8 to +3 around the toll, reference quarter -1, plus each quarter from -4 on compared with
  the same quarter a year earlier (before the toll, this is a placebo check of the same form).
- Sensitivity: comparison groups, a balanced panel, excluding boundary-flagged complexes, and placebo toll dates.

Missing station-days are left missing, not set to zero: a missing row means no reported entries, which can be a
closure or a reporting gap. The balanced-panel check shows whether this matters.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

from common import OUTPUT_DIR, WORKSPACE, sha256, write_json

TOLL_START = date(2025, 1, 5)
PLACEBO_DATES = (date(2023, 1, 5), date(2024, 1, 5))
REFERENCE_QUARTER = -1
TWO_WAY = {"CRV1": "station + date"}
Z95 = stats.norm.ppf(0.975)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _shift_years(day: date, years: int) -> date:
    return day.replace(year=day.year + years)


def load_panel(build_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the build outputs after checking them against the build manifest."""
    manifest = json.loads((build_dir / "build_manifest.json").read_text())
    inputs = {}
    for name in ("station_day.csv.gz", "station_assignments.csv"):
        actual = sha256(build_dir / name)
        if actual != manifest["outputs_sha256"][name]:
            raise ValueError(f"{name} does not match build_manifest.json")
        inputs[name] = actual
    if not manifest.get("run_complete", False):
        print("WARNING: the build came from an unfinished pull; results are for development only.")
    day = pd.read_csv(build_dir / "station_day.csv.gz", dtype={"station_complex_id": str}, parse_dates=["date"])
    stations = pd.read_csv(build_dir / "station_assignments.csv", dtype={"station_complex_id": str})
    panel = day.merge(stations[["station_complex_id", "station_complex", "borough", "zone", "comparison_group",
                                "review_flag"]], on="station_complex_id", how="left", validate="many_to_one")
    if panel.zone.isna().any():
        raise ValueError("Station-days without a zone assignment")
    panel = panel.rename(columns={"station_complex_id": "station"})
    panel["station"] = panel.station.astype("string")
    panel["inside"] = (panel.zone == "inside").astype(int)
    shown = build_dir.resolve()
    shown = shown.relative_to(WORKSPACE) if shown.is_relative_to(WORKSPACE) else shown
    return panel, stations, {"build_dir": str(shown), "inputs_sha256": inputs,
                             "build_run_complete": manifest.get("run_complete", False)}


def period_sample(panel: pd.DataFrame, toll: date) -> pd.DataFrame:
    """The 365 days before `toll` and the 365 days from it, without February 29. Adds `post` and `treat_post`."""
    start, end = _shift_years(toll, -1), _shift_years(toll, 1)
    window = panel[(panel.date >= pd.Timestamp(start)) & (panel.date < pd.Timestamp(end))]
    window = window[~((window.date.dt.month == 2) & (window.date.dt.day == 29))].copy()
    window["post"] = (window.date >= pd.Timestamp(toll)).astype(int)
    window["treat_post"] = window.inside * window.post
    days = window.groupby("post").date.nunique()
    expected = {0: 365, 1: 365}
    if days.to_dict() != expected:
        raise ValueError(f"Toll date {toll}: days per period {days.to_dict()}, expected 365 each")
    return window


def _interval(beta: float, se: float) -> dict:
    return {"beta": beta, "se": se, "relative_change": float(np.expm1(beta)),
            "ci95_low": float(np.expm1(beta - Z95 * se)), "ci95_high": float(np.expm1(beta + Z95 * se)),
            "p_value_normal": float(2 * stats.norm.sf(abs(beta / se))) if se > 0 else float("nan")}


def two_way_vcov(fit) -> tuple[np.ndarray, str]:
    """The two-way clustered covariance, with a conservative fallback when it is not positive definite.

    The Cameron, Gelbach, and Miller estimate is V_station + V_date - V_intersection, which can fail to be positive
    definite. In that case this returns V_station + V_date (dropping the subtraction), which is positive definite
    and conservative, and says so in the method string.
    """
    v = np.asarray(fit._vcov, dtype=float)
    if np.linalg.eigvalsh(v).min() > 0:
        return v, "two-way clustered (Cameron, Gelbach, and Miller)"
    v_station = np.asarray(fit.vcov({"CRV1": "station"})._vcov, dtype=float)
    v_date = np.asarray(fit.vcov({"CRV1": "date"})._vcov, dtype=float)
    fit.vcov(TWO_WAY)
    return v_station + v_date, ("conservative fallback: station-clustered plus date-clustered, without the "
                                "intersection term (the two-way estimate was not positive definite)")


def _coef_and_se(fit, name: str) -> tuple[float, float, str]:
    v, method = two_way_vcov(fit)
    i = list(fit._coefnames).index(name)
    return float(fit.coef()[name]), float(np.sqrt(v[i, i])), method


def fit_did(sample: pd.DataFrame, label: str) -> dict:
    """PPML with station and date fixed effects; two-way clustered, with one-way variants for comparison."""
    fit = pf.fepois("entries ~ treat_post | station + date", data=sample, vcov=TWO_WAY)
    beta, se, method = _coef_and_se(fit, "treat_post")
    result = {"label": label, "model": "PPML, station and date fixed effects", **_interval(beta, se),
              "variance_method": method}
    for name, vcov in (("station", {"CRV1": "station"}), ("date", {"CRV1": "date"}), ("hetero", "hetero")):
        result[f"se_one_way_{name}"] = float(fit.vcov(vcov).se()["treat_post"])
    fit.vcov(TWO_WAY)
    result.update(_sample_counts(sample, int(fit._N)))
    return result


def _sample_counts(sample: pd.DataFrame, used: int) -> dict:
    return {
        "observations": len(sample), "observations_used": used,
        "stations_inside": int(sample.loc[sample.inside == 1, "station"].nunique()),
        "stations_outside": int(sample.loc[sample.inside == 0, "station"].nunique()),
        "dates": int(sample.date.nunique()),
        "zero_entry_station_days": int((sample.entries == 0).sum()),
        "first_date": sample.date.min().date().isoformat(), "last_date": sample.date.max().date().isoformat(),
    }


def fit_log_ols(sample: pd.DataFrame, label: str) -> dict:
    """OLS on log entries (zero-entry station-days dropped): a change in station-weighted mean log entries."""
    positive = sample[sample.entries > 0].assign(log_entries=lambda d: np.log(d.entries))
    fit = pf.feols("log_entries ~ treat_post | station + date", data=positive, vcov=TWO_WAY)
    beta, se, method = _coef_and_se(fit, "treat_post")
    result = {"label": label, "model": "OLS on log entries, station and date fixed effects",
              **_interval(beta, se), "variance_method": method}
    result.update(_sample_counts(positive, int(fit._N)))
    result["zero_entry_station_days_dropped"] = int((sample.entries == 0).sum())
    return result


def ratio_of_means(sample: pd.DataFrame, label: str) -> dict:
    means = sample.groupby(["inside", "post"]).entries.mean()
    ratio = (means[(1, 1)] / means[(1, 0)]) / (means[(0, 1)] / means[(0, 0)])
    return {"label": label, "model": "Raw 2 x 2 ratio of mean station-day entries", "relative_change": ratio - 1,
            "mean_inside_pre": means[(1, 0)], "mean_inside_post": means[(1, 1)],
            "mean_outside_pre": means[(0, 0)], "mean_outside_post": means[(0, 1)],
            **_sample_counts(sample, len(sample))}


def balanced(sample: pd.DataFrame) -> pd.DataFrame:
    days = sample.date.nunique()
    full = sample.groupby("station").date.nunique()
    return sample[sample.station.isin(full[full == days].index)]


def sensitivity(panel: pd.DataFrame, primary: pd.DataFrame) -> list[dict]:
    rows = []
    for group, name in (("outside_manhattan", "Comparison: Manhattan complexes outside the zone"),
                        ("outside_other_borough", "Comparison: complexes in other boroughs")):
        subset = primary[(primary.inside == 1) | (primary.comparison_group == group)]
        rows.append(fit_did(subset, name))
    rows.append(fit_did(balanced(primary), "Balanced panel (complexes present on all 730 days)"))
    rows.append(fit_did(primary[~primary.review_flag.astype(bool)], "Excluding boundary-flagged complexes"))
    for placebo in PLACEBO_DATES:
        rows.append(fit_did(period_sample(panel, placebo), f"Placebo toll date {placebo.isoformat()}"))
    return rows


def quarter_of(dates: pd.Series, last_quarter: int = 3) -> pd.Series:
    """Quarter index relative to the toll start (quarter 0 is January 5 to April 4, 2025), from -8 to last_quarter."""
    starts = [pd.Timestamp(TOLL_START) + pd.DateOffset(months=3 * k) for k in range(-8, last_quarter + 2)]
    position = np.searchsorted(np.array(starts, dtype="datetime64[ns]"), dates.to_numpy(), side="right") - 1
    quarter = pd.Series(position - 8, index=dates.index)
    quarter[(position < 0) | (position >= len(starts) - 1)] = np.nan
    return quarter


def _quarter_bounds(k: int) -> tuple[date, date]:
    start = (pd.Timestamp(TOLL_START) + pd.DateOffset(months=3 * k)).date()
    return start, (pd.Timestamp(TOLL_START) + pd.DateOffset(months=3 * (k + 1))).date() - timedelta(days=1)


def _nominal_days(k: int) -> int:
    start, end = _quarter_bounds(k)
    days = pd.date_range(start, end)
    return int((~((days.month == 2) & (days.day == 29))).sum())


def event_study(panel: pd.DataFrame, last_quarter: int = 3) -> tuple[pd.DataFrame, dict]:
    """Quarterly event study from quarter -8 to last_quarter (the last one may be partial)."""
    quarters = range(-8, last_quarter + 1)
    start = _shift_years(TOLL_START, -2)
    end = min(_quarter_bounds(last_quarter)[1] + timedelta(days=1), panel.date.max().date() + timedelta(days=1))
    sample = panel[(panel.date >= pd.Timestamp(start)) & (panel.date < pd.Timestamp(end))]
    sample = sample[~((sample.date.dt.month == 2) & (sample.date.dt.day == 29))].copy()
    sample["quarter"] = quarter_of(sample.date, last_quarter).astype(int)
    fit = pf.fepois(f"entries ~ i(quarter, inside, ref={REFERENCE_QUARTER}) | station + date", data=sample,
                    vcov=TWO_WAY)
    names = list(fit._coefnames)
    two_way_min_eigenvalue = float(np.linalg.eigvalsh(np.asarray(fit._vcov, dtype=float)).min())
    vcov, variance_method = two_way_vcov(fit)
    coef = np.asarray(fit.coef())
    index = {int(n.split("::")[1].split(":")[0]): i for i, n in enumerate(names)}

    rows = []
    for k in quarters:
        q_start, q_end = _quarter_bounds(k)
        days = int(sample.loc[sample.quarter == k, "date"].nunique())
        row = {"quarter": k, "start": q_start.isoformat(), "end": min(q_end, end - timedelta(days=1)).isoformat(),
               "days": days, "partial": days < _nominal_days(k)}
        if k == REFERENCE_QUARTER:
            row.update({"beta": 0.0, "se": 0.0, "relative_change": 0.0, "ci95_low": 0.0, "ci95_high": 0.0,
                        "reference": True})
        else:
            i = index[k]
            row.update(_interval(float(coef[i]), float(np.sqrt(vcov[i, i]))), reference=False)
        rows.append(row)
    table = pd.DataFrame(rows)

    # Same-season contrasts, beta_k - beta_other, so that the holiday-heavy reference quarter doesn't drive them:
    # - the pre-toll year's quarters (-4 to -1) against the same season a year earlier (k - 4), a placebo check
    #   of the same form as the post-period contrasts;
    # - post quarters against the same season before the toll (k - 4 in year one, k - 8 in year two);
    # - year-two quarters against the same season in year one (k - 4).
    year_over_year = []
    for k in range(-4, last_quarter + 1):
        if k < 0:
            targets = [(k - 4, "same season a year earlier, both before the toll")]
        elif k <= 3:
            targets = [(k - 4, "same season, before the toll")]
        else:
            targets = [(k - 8, "same season, before the toll"), (k - 4, "same season, first toll year")]
        for other, comparison in targets:
            weights = np.zeros(len(names))  # the reference quarter has no coefficient: its beta is 0
            if k in index:
                weights[index[k]] = 1.0
            if other in index:
                weights[index[other]] = -1.0
            diff, se = float(weights @ coef), float(np.sqrt(weights @ vcov @ weights))
            year_over_year.append({"quarter": k, "compared_with_quarter": other, "comparison": comparison,
                                   "partial": bool(table.loc[table.quarter == k, "partial"].iloc[0]),
                                   **_interval(diff, se)})

    pre = [index[k] for k in quarters if k < REFERENCE_QUARTER]
    b_pre, v_pre = coef[pre], vcov[np.ix_(pre, pre)]
    wald = float(b_pre @ np.linalg.solve(v_pre, b_pre))
    clusters = int(min(sample.station.nunique(), sample.date.nunique()))
    pretrend = {"quarters": [k for k in quarters if k < REFERENCE_QUARTER], "wald_chi2": wald,
                "df": len(pre), "p_value_chi2": float(stats.chi2.sf(wald, len(pre))),
                "f_stat": wald / len(pre), "f_df2": clusters - 1,
                "p_value_f": float(stats.f.sf(wald / len(pre), len(pre), clusters - 1))}
    summary = {"sample": _sample_counts(sample, int(fit._N)), "year_over_year": year_over_year,
               "pretrend_test": pretrend, "variance_method": variance_method,
               "two_way_vcov_min_eigenvalue": two_way_min_eigenvalue,
               "used_vcov_min_eigenvalue": float(np.linalg.eigvalsh(vcov).min())}
    return table, summary


def window_sample(panel: pd.DataFrame, pre: tuple[date, date], post: tuple[date, date]) -> pd.DataFrame:
    """Station-days in an inclusive pre window and post window, without February 29; both must have equal days."""
    def days(window):
        span = pd.date_range(*window)
        return span[~((span.month == 2) & (span.day == 29))]

    pre_days, post_days = days(pre), days(post)
    if len(pre_days) != len(post_days):
        raise ValueError(f"Windows differ in length: {len(pre_days)} pre days, {len(post_days)} post days")
    sample = panel[panel.date.isin(pre_days.union(post_days))].copy()
    sample["post"] = sample.date.isin(post_days).astype(int)
    sample["treat_post"] = sample.inside * sample.post
    return sample


def secondary(panel: pd.DataFrame) -> tuple[list[dict], date]:
    """Secondary, labeled analysis of the second toll year so far (January 5, 2026 to the last day of data).

    Each comparison uses the same calendar days in both periods, so seasons match:
    - year two vs. the pre-period (2024);
    - the first toll year on the same calendar days vs. the pre-period, to compare the two years like for like;
    - year two vs. the same days of the first toll year.
    """
    last = panel.date.max().date()
    year_two_start = date(2026, 1, 5)
    if last < year_two_start:
        return [], last
    def back(years: int) -> tuple[date, date]:
        return _shift_years(year_two_start, -years), _shift_years(last, -years)
    rows = [
        fit_did(window_sample(panel, back(2), (year_two_start, last)),
                f"Year two so far (2026-01-05 to {last}) vs. same days of the pre-period"),
        fit_did(window_sample(panel, back(2), back(1)),
                f"Year one on the same calendar days (2025-01-05 to {back(1)[1]}) vs. the pre-period"),
        fit_did(window_sample(panel, back(1), (year_two_start, last)),
                f"Year two so far vs. same days of year one"),
    ]
    return rows, last


def descriptives(panel: pd.DataFrame, primary: pd.DataFrame) -> dict[str, pd.DataFrame]:
    days = primary.groupby("post").date.nunique()
    groups = primary.groupby(["post", "comparison_group"])
    coverage = groups.agg(stations=("station", "nunique"), station_days=("entries", "size"),
                          entries=("entries", "sum"), entries_omny=("entries_omny", "sum")).reset_index()
    coverage["possible_station_days"] = coverage.stations * coverage.post.map(days)
    coverage["missing_station_days"] = coverage.possible_station_days - coverage.station_days
    coverage["mean_entries_per_station_day"] = coverage.entries / coverage.station_days
    coverage["omny_share"] = coverage.entries_omny / coverage.entries
    coverage["period"] = coverage.post.map({0: "pre (2024-01-05 to 2025-01-04)", 1: "post (2025-01-05 to 2026-01-04)"})

    month = panel.assign(month=panel.date.dt.to_period("M").astype(str))
    monthly = month.groupby(["month", "zone"]).agg(
        station_days=("entries", "size"), stations=("station", "nunique"), entries=("entries", "sum"),
        entries_omny=("entries_omny", "sum"), days_with_data=("date", "nunique")).reset_index()
    # A month at either end of the data can be partial; charts leave those out.
    monthly["calendar_days"] = pd.PeriodIndex(monthly.month, freq="M").days_in_month
    monthly["complete_month"] = monthly.days_with_data == monthly.calendar_days
    monthly["mean_entries_per_station_day"] = monthly.entries / monthly.station_days
    monthly["omny_share"] = monthly.entries_omny / monthly.entries
    base = primary[primary.post == 0].groupby("zone").entries.mean()
    monthly["index_pre_period_100"] = 100 * monthly.mean_entries_per_station_day / monthly.zone.map(base)
    return {"coverage_by_period.csv": coverage, "monthly_by_zone.csv": monthly}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", type=Path, default=OUTPUT_DIR / "build")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "analysis")
    parser.add_argument("--no-charts", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    panel, stations, provenance = load_panel(args.build)
    primary = period_sample(panel, TOLL_START)
    main_fit = fit_did(primary, "Primary: inside vs. all outside complexes")
    cross_checks = [fit_log_ols(primary, "OLS on log entries"), ratio_of_means(primary, "Raw 2 x 2 ratio of means")]
    sens = [main_fit, *sensitivity(panel, primary)]
    events, event_summary = event_study(panel)
    tables = descriptives(panel, primary)

    estimates = pd.DataFrame([main_fit, *cross_checks, *sens[1:]])
    tables["estimates.csv"] = estimates
    tables["event_study.csv"] = events
    tables["event_study_year_over_year.csv"] = pd.DataFrame(event_summary["year_over_year"])
    secondary_rows, last_day = secondary(panel)
    extended_summary = None
    if secondary_rows:
        tables["secondary_estimates.csv"] = pd.DataFrame(secondary_rows)
        last_quarter = int(quarter_of(pd.Series([pd.Timestamp(last_day)]), 12).iloc[0])
        extended, extended_summary = event_study(panel, last_quarter)
        tables["event_study_extended.csv"] = extended
        tables["event_study_extended_comparisons.csv"] = pd.DataFrame(extended_summary["year_over_year"])
    for name, frame in tables.items():
        frame.to_csv(args.out / name, index=False, lineterminator="\n")
    if not args.no_charts:
        from charts import draw_all
        draw_all(args.out, tables)
    results = {
        "generated_at_utc": _now(), "provenance": provenance, "toll_start": TOLL_START.isoformat(),
        "uncertainty_note": ("95% intervals from two-way clustering by station complex and date. There is one "
                             "treated zone, so the intervals are conditional on that zone and do not reflect "
                             "uncertainty about how a different zone would respond."),
        "primary": main_fit, "cross_checks": cross_checks, "sensitivity": sens[1:],
        "event_study": event_summary,
        "secondary": {"label": ("Secondary analysis, not the primary result: the second toll year so far, "
                                "compared on matching calendar days."),
                      "last_day": last_day.isoformat(), "estimates": secondary_rows,
                      "extended_event_study": extended_summary},
        "pyfixest_version": pf.__version__,
    }
    write_json(args.out / "results.json", results)
    files = sorted(p.name for p in args.out.iterdir() if p.is_file() and p.name != "analysis_manifest.json")
    write_json(args.out / "analysis_manifest.json", {"generated_at_utc": results["generated_at_utc"],
                                                     **provenance,
                                                     "outputs_sha256": {f: sha256(args.out / f) for f in files}})
    print(f"Primary: {main_fit['relative_change']:+.2%} "
          f"(95% CI {main_fit['ci95_low']:+.2%} to {main_fit['ci95_high']:+.2%})")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
