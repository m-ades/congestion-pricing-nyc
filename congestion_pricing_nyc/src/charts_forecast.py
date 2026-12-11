"""Charts (PNG) for the no-toll forecast extension. Each reads a CSV that forecast_entries.py wrote beside it.

Style follows the project's charts: one y-axis, the validated blue and orange pair for inside and outside (orange is
below 3:1 contrast on white, so those lines carry a legend), single-color small multiples where there are more than
two series, and the map palette from maps_nta.py for the map of complexes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch, PathPatch

from charts import AXIS, DPI, INK, INK_2, INSIDE, MARKER, OUTSIDE, PCT, SURFACE, TOLL, _finish
from common import FROZEN_DIR, OUTPUT_DIR, sha256

LABELS = {"seasonal_naive": "Seasonal naive", "ridge": "Ridge", "forest": "Random forest",
          "ridge_plus_forest": "Ridge plus forest"}
SOURCE = "Source: MTA Subway Hourly Ridership (data.ny.gov), station-complex daily entries."


def monthly_gap(out: Path, primary: str) -> None:
    frame = pd.read_csv(out / "forecast_monthly_gap.csv")
    frame = frame[frame.days >= 7].assign(month=lambda f: pd.PeriodIndex(f.month, freq="M").to_timestamp())
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.axvline(TOLL, color=INK_2, linewidth=0.8, zorder=1)
    for window, text, x in (("backtest_2024", "Backtest: trained through Jan 4, 2024 (no toll)", 0.01),
                            ("forecast_2025", "Forecast: trained through Jan 4, 2025", 0.53)):
        ax.text(x, 0.98, text, transform=ax.transAxes, va="top", color=INK_2, fontsize=8)
        for zone, color, name in (("inside", INSIDE, "Inside the zone"), ("outside", OUTSIDE, "Outside the zone")):
            series = frame[(frame.window == window) & (frame.zone == zone)].sort_values("month")
            ax.plot(series.month, series.gap, color=color, linewidth=1.6, zorder=2,
                    label=name if window == "backtest_2024" else None)
            ax.plot(series.month, series.gap, color=color, linestyle="none", zorder=3, **MARKER)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("Observed entries vs. forecast")
    ax.set_title(f"Observed entries relative to the no-toll forecast ({LABELS[primary].lower()}), by month")
    ax.legend(loc="lower left", fontsize=8)
    _finish(fig, ax, out / "forecast_monthly_gap.png",
            "Observed / forecast - 1, summed over complexes in each zone. The model with the lowest tuning error is "
            "shown. Months with fewer than 7 days in a window are left out (January 2025 has 4 backtest days, "
            "January 2026 has 4 forecast days). In the backtest year, with no toll, the model already "
            "under-forecasts inside complexes more than outside ones, so by the rule set before the toll year was "
            "loaded, the forecast-year gap isn't interpreted. Descriptive, not an effect of the toll. " + SOURCE)


def backtest_errors(out: Path) -> None:
    table = pd.read_csv(out / "forecast_backtest_metrics.csv", dtype={"value": str})
    order = [("zone", v, f"Zone: {v}") for v in ("inside", "outside")]
    order += [("borough", v, f"Borough: {v}") for v in sorted(table[table.group == "borough"].value.unique())]
    order += [("size_quintile", str(q), f"Size quintile {q}" + {"1": " (smallest)", "5": " (largest)"}.get(str(q), ""))
              for q in range(1, 6)]
    order += [("day_type", v, f"Day type: {name}") for v, name in
              (("weekday", "weekday"), ("saturday", "Saturday"), ("sunday_or_holiday", "Sunday or holiday"))]
    order += [("quarter", str(q), f"Quarter {q} of the year") for q in range(1, 5)]
    models = list(LABELS)
    fig, axes = plt.subplots(1, len(models), figsize=(9.4, 0.26 * len(order) + 1.4), sharey=True, sharex=True)
    for ax, model in zip(axes, models):
        rows = table[table.model == model].set_index(["group", "value"])
        values = [rows.loc[(g, v), "total_error"] for g, v, _ in order]
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
        ax.hlines(y, 0, values, color=INSIDE, linewidth=1.2, zorder=2)
        ax.plot(values, y, linestyle="none", color=INSIDE, zorder=3, **MARKER)
        ax.set_title(LABELS[model], fontsize=9.5)
        ax.xaxis.set_major_formatter(PCT)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(order))[::-1])
    axes[0].set_yticklabels([label for _, _, label in order], fontsize=8)
    fig.suptitle("Backtest error in total entries by group, last pre-toll year", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    _finish(fig, axes[0], out / "forecast_backtest_errors.png",
            "Forecast / observed - 1 for January 5, 2024 to January 4, 2025 (without February 29), from models trained "
            "through January 4, 2024. Size quintiles rank complexes by mean daily entries in training. Quarters start "
            "on the 5th: quarter 1 is January 5 to April 4. " + SOURCE)


def learning_curve(out: Path) -> None:
    table = pd.read_csv(out / "forecast_learning_curve.csv")
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for model, color in (("ridge", INSIDE), ("forest", OUTSIDE)):
        series = table[table.model == model]
        ax.plot(series.training_months, series.mae_log, color=color, linewidth=1.6, label=LABELS[model], zorder=2)
        ax.plot(series.training_months, series.mae_log, color=color, linestyle="none", zorder=3, **MARKER)
    ax.set_xticks([6, 12, 18, 24])
    ax.set_xlabel("Months of training before January 5, 2024 (most recent)")
    ax.set_ylabel("Mean absolute error of log entries")
    ax.set_title("Backtest error by length of training")
    ax.legend(loc="upper right", fontsize=8)
    _finish(fig, ax, out / "forecast_learning_curve.png",
            "Scored on January 5, 2024 to January 4, 2025 (without February 29). A diagnostic only: the training "
            "window was fixed in advance (all data from January 1, 2022), not chosen from this chart. " + SOURCE)


def residual_acf(out: Path) -> None:
    table = pd.read_csv(out / "forecast_residual_acf.csv")
    models = [m for m in LABELS if m in set(table.model)]
    fig, axes = plt.subplots(len(models), 2, figsize=(7.5, 1.7 * len(models) + 0.8), sharex=True, sharey=True)
    for i, model in enumerate(models):
        for j, kind in enumerate(("acf", "pacf")):
            ax = axes[i, j]
            rows = table[(table.model == model) & (table.kind == kind)]
            ax.axhspan(-rows.bound.iloc[0], rows.bound.iloc[0], color="#eeeeee", zorder=1, linewidth=0)
            ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
            ax.vlines(rows.lag, 0, rows.value, color=INSIDE, linewidth=1.4, zorder=2)
            ax.set_title(f"{LABELS[model]}: {kind.upper()}", fontsize=9)
            ax.set_xticks([1, 7, 14, 21, 28])
    fig.suptitle("Autocorrelation of daily mean log residuals, backtest year", x=0.01, ha="left", fontsize=11,
                 fontweight="bold")
    fig.tight_layout()
    _finish(fig, axes[-1, 0], out / "forecast_residual_acf.png",
            "Residual: log observed minus log forecast, averaged over complexes each day. Gray band: +/- 1.96 / "
            "sqrt(days). Bars outside it at lags 7, 14, ... mean weekly patterns the model left in the errors. "
            + SOURCE)


def station_volume(out: Path) -> None:
    volume = pd.read_csv(out / "forecast_station_volume.csv").mean_daily_entries_2024
    top = volume.sort_values(ascending=False)
    share = top.head(int(round(len(top) * 0.1))).sum() / top.sum()
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    bins = np.logspace(np.log10(volume.min()), np.log10(volume.max()), 30)
    ax.hist(volume, bins=bins, color=INSIDE, edgecolor=SURFACE, linewidth=1.0, zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel("Mean daily entries, January 5, 2024 to January 4, 2025 (log scale)")
    ax.set_ylabel("Complexes")
    ax.set_title("Station-complex volumes are heavily skewed")
    ax.grid(axis="x", visible=False)
    _finish(fig, ax, out / "forecast_station_volume.png",
            f"{len(volume)} complexes. The busiest 10% carry {share:.0%} of entries. " + SOURCE)


def station_gap_map(out: Path) -> None:
    import maps_nta as mn
    from build_station_day import geofence_union

    gaps = pd.read_csv(out / "forecast_station_gap.csv", dtype={"station": str})
    stations = pd.read_csv(OUTPUT_DIR / "build" / "station_assignments.csv", dtype={"station_complex_id": str},
                           usecols=["station_complex_id", "x_2263", "y_2263"])
    gaps = gaps.merge(stations, left_on="station", right_on="station_complex_id", how="left")
    if sha256(mn.SNAPSHOTS / mn.NTA_FILE) != mn._manifest_sha256(mn.NTA_FILE):
        raise ValueError(f"{mn.NTA_FILE} does not match its manifest")
    ntas = mn.load_ntas(mn.SNAPSHOTS / mn.NTA_FILE)
    geometries = mn._to_2263(ntas["geometry"].to_numpy())
    run = sorted(p for p in FROZEN_DIR.iterdir() if (p / "manifest.json").is_file())[-1]
    manifest = json.loads((run / "manifest.json").read_text())
    if sha256(run / manifest["geofence"]["path"]) != manifest["geofence"]["sha256"]:
        raise ValueError("The geofence does not match the subway pull manifest")
    zone, _ = geofence_union(run / manifest["geofence"]["path"], {}, None)
    edges = [-np.inf, -10.0, -5.0, -2.0, 2.0, 5.0, 10.0, np.inf]
    labels = ["-10% or less", "-10% to -5%", "-5% to -2%", "-2% to +2%", "+2% to +5%", "+5% to +10%", "+10% or more"]
    colors = mn.diverging_colors()
    overall = gaps.observed.sum() / gaps.forecast.sum() - 1
    relative = (1 + gaps.gap) / (1 + overall) - 1  # the model's citywide level error moves every complex together
    classes = mn.classify(100 * relative, edges).astype(int)
    fig, ax = plt.subplots(figsize=(7.0, 6.6))
    ax.add_collection(PatchCollection([PathPatch(mn._path(g)) for g in geometries], facecolor="#f7f7f7",
                                      edgecolor="#d9d9d9", linewidth=0.3, zorder=1))
    for polygon in getattr(zone, "geoms", [zone]):
        ax.plot(*polygon.exterior.xy, color=INK, linewidth=1.0, zorder=2)
    ax.scatter(gaps.x_2263, gaps.y_2263, c=[colors[c] for c in classes], s=22, edgecolors=SURFACE, linewidths=0.6,
               zorder=3)
    bounds = shapely.total_bounds(geometries)
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_aspect("equal")
    ax.axis("off")
    keys = [Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(colors, labels)]
    keys.append(plt.Line2D([], [], color=INK, linewidth=1.0, label="Congestion Relief Zone"))
    ax.legend(handles=keys, loc="upper left", fontsize=7.5, frameon=False, title="Relative to all complexes",
              title_fontsize=8)
    results = json.loads((out / "results.json").read_text())
    ax.set_title(f"Observed entries vs. the no-toll forecast ({LABELS[results['primary_model']].lower()}) by complex, "
                 f"relative to all complexes ({overall:+.1%})", fontsize=9.5, loc="left")
    _finish(fig, ax, out / "forecast_station_gap_map.png",
            "Each dot is a station complex: its observed / forecast ratio for January 5, 2025 to January 4, 2026 "
            "(model trained on January 1, 2022 to January 4, 2025), divided by the ratio for all complexes, so the "
            "model's citywide level error drops out. A first look before area maps. The model already misses inside "
            "complexes in the 2024 backtest, so this isn't read as anything about the toll. Complexes closed for part "
            "of the year (such as the 11 in the Rockaway closure, January 17 to May 19, 2025) are scored only on "
            "observed days. " + SOURCE + " 2020 NTAs (NYC Department of City Planning).")


def draw_all(out: Path) -> list[str]:
    primary = json.loads((out / "results.json").read_text())["primary_model"]
    monthly_gap(out, primary)
    backtest_errors(out)
    learning_curve(out)
    residual_acf(out)
    station_volume(out)
    station_gap_map(out)
    return ["forecast_monthly_gap.png", "forecast_backtest_errors.png", "forecast_learning_curve.png",
            "forecast_residual_acf.png", "forecast_station_volume.png", "forecast_station_gap_map.png"]
