"""Static charts (PNG) for the bus extension. Each chart has a CSV table beside it with the same numbers.

Style follows the OD charts (charts_od.py): one y-axis per panel, 2 px lines for the toll years, hairline gridlines,
text in text inks. The form is emphasis: the first toll year (2025) in the accent blue, 2024 in gray, and 2026 (the
second toll year, January to October so far) in the same blue but dashed. Lines are also told apart by a legend and,
where they sit apart, by end labels, so identity never rests on shade alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import analyze_bus as ab
from charts import AXIS, INK_2, PCT, _finish
from charts_od import ACCENT, CONTEXT, MONTHS, TRIPS, _end_names, _header

TOLL_YEAR = 2025
PANELS = [("inside", "Inside the zone"), ("manhattan_outside", "Manhattan outside the zone"),
          ("other_boroughs_without_queens", "Bronx, Brooklyn, and Staten Island"), ("queens", "Queens")]
SOURCE = ("Source: MTA Bus Stop Ridership Estimates (automatic passenger counts with imputation), monthly totals by "
          "weekday divided by the days in each month. Zone: stops inside the Congestion Relief Zone geofence. "
          "Tolling began January 5, 2025; January 2025 includes four days before it.")


SHIFTS = ("All areas jump together in some months (for example September 2026), and the ratio of these boardings "
          "to fare-based Daily Ridership moves between 1.6 and 2.0 from month to month: compare areas with each "
          "other, not levels over time.")


def _year_style(year: int) -> dict:
    if year == TOLL_YEAR:
        return {"color": ACCENT, "linestyle": "-", "linewidth": 2.0, "zorder": 3}
    if year > TOLL_YEAR:
        return {"color": ACCENT, "linestyle": (0, (4, 2)), "linewidth": 1.5, "zorder": 2}
    return {"color": CONTEXT, "linestyle": "-", "linewidth": 1.5, "zorder": 2}


def monthly_boardings(monthly: pd.DataFrame, path: Path) -> None:
    frame = monthly.copy()
    frame["queens"] = frame["other_boroughs"] - frame["other_boroughs_without_queens"]
    frame["year"] = frame["month"].str[:4].astype(int)
    frame["month_number"] = frame["month"].str[5:7].astype(int)
    years = sorted(frame["year"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.6))
    for ax, (group, label) in zip(axes.flat, PANELS):
        ends = []
        for year in years:
            rows = frame[frame["year"] == year].sort_values("month_number")
            ax.plot(rows["month_number"], rows[group], **_year_style(year))
            ends.append((str(year), rows["month_number"].iloc[-1], rows[group].iloc[-1]))
        ax.set_title(label, fontsize=9.5)
        ax.yaxis.set_major_formatter(TRIPS)
        ax.set_xticks(range(1, 13), MONTHS, fontsize=7)
        ax.set_xlim(0.6, 13.2)
        low, high = ax.get_ylim()
        ax.set_ylim(low - 0.04 * (high - low), high + 0.04 * (high - low))
        if group == "queens":
            # Redesign phases began June 29 and August 31, 2025: placed between the month points.
            for x in (6 + 14 / 30, 8 + 16 / 31):
                ax.axvline(x, color=AXIS, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
            ax.annotate("2025 redesign phases", (6 + 14 / 30, ax.get_ylim()[1]), xytext=(-4, -2),
                        textcoords="offset points", fontsize=7, color=INK_2, va="top", ha="right")
        _end_names(ax, ends)
    for ax in axes[:, 0]:
        ax.set_ylabel("Boardings per day")
    handles = [Line2D([], [], **{k: v for k, v in _year_style(y).items() if k != "zorder"}) for y in years]
    labels = [f"{y} (Jan to Oct)" if y > TOLL_YEAR else str(y) for y in years]
    _header(fig, "Average daily bus boardings by where the stop is, by month", handles, labels)
    _finish(fig, axes[1, 0], path, SOURCE + " " + SHIFTS)


def hourly_change(profile: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Change in boardings at each hour, 2025 vs. 2024, inside and outside, weekdays and weekends."""
    wide = profile.pivot_table(index=["day_type", "hour"], columns="year", values=["inside", "outside"])
    table = pd.DataFrame({zone: wide[(zone, 2025)] / wide[(zone, 2024)] - 1 for zone in ("inside", "outside")})
    styles = {"inside": {"color": ACCENT, "linewidth": 2.0, "zorder": 3, "label": "Stops inside the zone"},
              "outside": {"color": CONTEXT, "linewidth": 1.5, "zorder": 2, "label": "Stops outside the zone"}}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    for ax, (day_type, label) in zip(axes, (("weekday", "Weekdays"), ("weekend", "Weekends"))):
        part = table.loc[day_type]
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
        for zone, style in styles.items():
            ax.plot(part.index, part[zone], **{k: v for k, v in style.items() if k != "label"})
        ax.set_title(label, fontsize=9.5)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_xticks(range(0, 24, 3), ["12 AM", "3 AM", "6 AM", "9 AM", "12 PM", "3 PM", "6 PM", "9 PM"],
                      fontsize=7)
    axes[0].set_ylabel("Change in boardings at that hour")
    handles = [Line2D([], [], **{k: v for k, v in s.items() if k not in ("zorder", "label")}) for s in styles.values()]
    _header(fig, "Change in bus boardings by hour, 2025 vs. 2024", handles, [s["label"] for s in styles.values()])
    _finish(fig, axes[0], path, SOURCE + " Hours are the hour of boarding. Overnight hours have few boardings, so "
            "their changes swing widely.")
    return table.reset_index()


def draw_all(out: Path, tables: dict[str, pd.DataFrame], by_group: pd.DataFrame, days: pd.DataFrame) -> list[str]:
    """Draw every chart the data allow; returns the file names written (charts and their tables)."""
    written = []
    monthly = ab.monthly_table(by_group, days)
    if len(monthly):
        monthly_boardings(monthly, out / "bus_monthly_boardings.png")
        written.append("bus_monthly_boardings.png")
    years = ab.full_years(tables)
    if {2024, 2025} <= set(years):
        table = hourly_change(ab.hourly_profile(tables, days, [2024, 2025]), out / "bus_hourly_change.png")
        table.to_csv(out / "bus_hourly_change.csv", index=False, lineterminator="\n", float_format="%.6f")
        written += ["bus_hourly_change.png", "bus_hourly_change.csv"]
    return written
