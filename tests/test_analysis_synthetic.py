"""End-to-end check of analyze_entries.py on a synthetic build with a known effect."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
import pytest

import analyze_entries as ae
from build_station_day import sha256, write_csv_gz

EFFECT = 0.08


def make_build(folder: Path, effect=EFFECT, seed=3, stations=60, inside=15):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", "2026-12-02", freq="D")
    ids = [str(i) for i in range(1, stations + 1)]
    size = np.exp(rng.normal(8, 0.8, stations))
    day_effect = np.exp(0.15 * np.sin(np.arange(len(dates)) * 2 * np.pi / 7) + rng.normal(0, 0.05, len(dates)))
    s, d = np.meshgrid(np.arange(stations), np.arange(len(dates)), indexing="ij")
    s, d = s.ravel(), d.ravel()
    treated = (s < inside) & (dates[d] >= pd.Timestamp("2025-01-05"))
    mu = size[s] * day_effect[d] * np.where(treated, 1 + effect, 1.0)
    entries = rng.poisson(mu * rng.gamma(50, 1 / 50, len(s))).astype(float)
    omny = np.round(entries * 0.6)
    frame = pd.DataFrame({"date": dates[d].strftime("%Y-%m-%d"), "station_complex_id": np.array(ids)[s],
                          "entries": entries, "entries_omny": omny, "entries_metrocard": entries - omny,
                          "transfers": 0.0, "source_rows": 24, "fare_rows": 2})
    frame = frame.drop(index=frame.sample(200, random_state=seed).index)  # a few missing station-days
    stations_frame = pd.DataFrame({
        "station_complex_id": ids, "station_complex": [f"Station {i}" for i in ids],
        "borough": ["Manhattan" if i < inside + 10 else "Queens" for i in range(stations)],
        "zone": ["inside" if i < inside else "outside" for i in range(stations)],
        "comparison_group": ["inside" if i < inside else "outside_manhattan" if i < inside + 10
                             else "outside_other_borough" for i in range(stations)],
        "review_flag": [i == 0 for i in range(stations)]})
    folder.mkdir(parents=True, exist_ok=True)
    write_csv_gz(frame, folder / "station_day.csv.gz")
    stations_frame.to_csv(folder / "station_assignments.csv", index=False)
    (folder / "build_manifest.json").write_text(json.dumps({"run_complete": True, "outputs_sha256": {
        n: sha256(folder / n) for n in ("station_day.csv.gz", "station_assignments.csv")}}))
    return folder


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    return make_build(tmp_path_factory.mktemp("build"))


def test_primary_recovers_the_known_effect(build):
    panel, _, _ = ae.load_panel(build)
    result = ae.fit_did(ae.period_sample(panel, ae.TOLL_START), "test")
    assert abs(result["relative_change"] - EFFECT) < 0.01
    assert result["ci95_low"] < EFFECT < result["ci95_high"]
    assert result["dates"] == 730 and result["stations_inside"] == 15


def test_placebos_are_near_zero(build):
    panel, _, _ = ae.load_panel(build)
    for toll in ae.PLACEBO_DATES:
        assert abs(ae.fit_did(ae.period_sample(panel, toll), "p")["relative_change"]) < 0.01


def test_event_study_is_flat_before_and_shifted_after(build):
    panel, _, _ = ae.load_panel(build)
    table, summary = ae.event_study(panel)
    assert list(table.quarter) == list(range(-8, 4))
    est = table[~table.reference]
    target = np.where(est.quarter >= 0, np.log1p(EFFECT), 0.0)
    assert (np.abs(est.beta - target) < 4 * est.se).all()  # within 4 standard errors of the truth
    assert summary["pretrend_test"]["df"] == 7
    yoy = pd.DataFrame(summary["year_over_year"])
    assert list(yoy.quarter) == list(range(-4, 4)) and (yoy.compared_with_quarter == yoy.quarter - 4).all()
    truth = np.where(yoy.quarter >= 0, np.log1p(EFFECT), 0.0)  # pre-toll rows are placebo contrasts
    assert (np.abs(yoy.beta - truth) < 4 * yoy.se).all()
    assert summary["used_vcov_min_eigenvalue"] > 0


def test_two_period_ppml_equals_ratio_of_means_on_a_balanced_panel(build):
    panel, _, _ = ae.load_panel(build)
    sample = ae.balanced(ae.period_sample(panel, ae.TOLL_START))
    collapsed = sample.groupby(["station", "post", "inside"], as_index=False).entries.mean()
    collapsed["treat_post"] = collapsed.inside * collapsed.post
    fit = pf.fepois("entries ~ treat_post | station + post", data=collapsed)
    ratio = ae.ratio_of_means(sample, "r")["relative_change"]
    assert np.isclose(np.expm1(fit.coef()["treat_post"]), ratio, rtol=1e-6)


def test_command_line_run_writes_every_output(build, tmp_path):
    out = tmp_path / "analysis"
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, str(src / "analyze_entries.py"), "--build", str(build), "--out", str(out)],
                   check=True, capture_output=True, text=True)
    expected = {"estimates.csv", "event_study.csv", "event_study_year_over_year.csv", "coverage_by_period.csv",
                "monthly_by_zone.csv", "results.json", "analysis_manifest.json", "event_study.png",
                "monthly_index.png", "sensitivity.png", "omny_share.png", "secondary_estimates.csv",
                "event_study_extended.csv", "event_study_extended_comparisons.csv", "event_study_extended.png"}
    assert expected <= {p.name for p in out.iterdir()}
    results = json.loads((out / "results.json").read_text())
    assert abs(results["primary"]["relative_change"] - EFFECT) < 0.01
    estimates = pd.read_csv(out / "estimates.csv")
    assert len(estimates) == 9


def test_fallback_variance_is_positive_and_labeled(build):
    panel, _, _ = ae.load_panel(build)
    for result in ae.sensitivity(panel, ae.period_sample(panel, ae.TOLL_START)):
        assert result["se"] > 0 and np.isfinite(result["se"])
        assert result["variance_method"].startswith(("two-way", "conservative"))


def test_secondary_windows_match_calendar_days_and_recover_the_effect(build):
    panel, _, _ = ae.load_panel(build)
    rows, last = ae.secondary(panel)
    assert last.isoformat() == "2026-12-02"
    year_two, year_one_same_days, two_vs_one = rows
    assert year_two["dates"] == 2 * 332 and year_one_same_days["dates"] == 2 * 332
    for row, truth in ((year_two, np.log1p(EFFECT)), (year_one_same_days, np.log1p(EFFECT)), (two_vs_one, 0.0)):
        assert abs(row["beta"] - truth) < 4 * row["se"]


def test_extended_event_study_marks_the_partial_quarter(build):
    panel, _, _ = ae.load_panel(build)
    table, summary = ae.event_study(panel, 7)
    assert list(table.quarter) == list(range(-8, 8))
    assert table.set_index("quarter").loc[7, "partial"] and not table.set_index("quarter").loc[6, "partial"]
    assert table.set_index("quarter").loc[7, "end"] == "2026-12-02"
    comparisons = pd.DataFrame(summary["year_over_year"])
    assert set(comparisons.comparison) == {"same season a year earlier, both before the toll",
                                           "same season, before the toll", "same season, first toll year"}
    assert comparisons[comparisons.quarter == 5].compared_with_quarter.tolist() == [-3, 1]
