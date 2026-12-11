"""Static charts (PNG) for the OD extension. Each chart has a CSV table beside it with the same numbers.

Style follows the phase 1 charts (charts.py): one y-axis per panel, 2 px lines, hairline gridlines, text in text
inks. The form is emphasis: the first toll year in the accent blue, the second toll year so far (2026) in a darker
blue with long dashes, earlier years in gray, told apart by line style (2024 solid, 2023 dashed) as well as by a
legend and end labels, so identity never rests on shade alone. The two blues pass the palette validator
(normal-vision Delta E 16.0, worst color-vision-deficiency Delta E 15.2).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from charts import AXIS, INK, INK_2, INSIDE, PCT, SURFACE, _finish

ACCENT = INSIDE  # categorical slot 1, the validated blue
CONTEXT = "#8c8c8c"
SECOND = "#0d4d9f"  # the second toll year: a darker step of the accent hue
TOLL_YEAR = 2025
PANELS = [("outside_to_inside", "Outside the zone to inside"), ("inside_to_inside", "Inside to inside"),
          ("inside_to_outside", "Inside to outside"), ("outside_to_outside", "Outside to outside")]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December"]
def _trips(value: float, _=None) -> str:
    """4.25M, 4.5M, 5M, 715K: as many decimals as the tick needs (up to two), so ticks are never rounded away."""
    number, suffix = (value / 1e6, "M") if abs(value) >= 1e6 else (value / 1e3, "K")
    return f"{number:,.2f}".rstrip("0").rstrip(".") + suffix


TRIPS = FuncFormatter(_trips)
def _source(span: str) -> str:
    """The source line, naming the years the chart shows (for example "2023 to 2025" or "2023 to October 2026")."""
    return (f"Source: MTA Subway Origin-Destination Ridership Estimates, {span}. Day-of-week averages weighted by "
            "their days in each month. Zone: the 65 station complexes inside the Congestion Relief Zone. Tolling "
            "began January 5, 2025; the January 2025 averages include four days before it.")


def _monthly_span(monthly: pd.DataFrame) -> str:
    first, last = int(monthly["year"].min()), int(monthly["year"].max())
    last_month = int(monthly.loc[monthly["year"] == last, "month"].max())
    return f"{first} to {last}" if last_month == 12 else f"{first} to {MONTH_NAMES[last_month - 1]} {last}"


def _year_style(year: int) -> dict:
    if year == TOLL_YEAR:
        return {"color": ACCENT, "linestyle": "-", "linewidth": 2.0, "zorder": 3}
    if year == TOLL_YEAR + 1:
        return {"color": SECOND, "linestyle": (0, (6, 2)), "linewidth": 2.0, "zorder": 4}
    return {"color": CONTEXT, "linestyle": "-" if year == TOLL_YEAR - 1 else (0, (4, 3)), "linewidth": 1.5,
            "zorder": 2}


def _header(fig, title: str, handles: list, labels: list[str]) -> None:
    """Title on the first line, legend on its own line below it, both aligned left."""
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), fontsize=8, bbox_to_anchor=(0.005, 0.955),
               handlelength=2.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.935))


def _end_names(ax, ends: list[tuple[str, float, float]]) -> None:
    """Name each line at its end, unless two ends sit too close (the legend then carries identity)."""
    low, high = ax.get_ylim()
    values = sorted(v for _, _, v in ends)
    if any(b - a < 0.07 * (high - low) for a, b in zip(values, values[1:])):
        return
    for name, x, value in ends:
        ax.annotate(name, (x, value), xytext=(5, 0), textcoords="offset points", va="center", color=INK,
                    fontsize=7.5)


def monthly_flows(monthly: pd.DataFrame, path: Path, note: str = "") -> None:
    years = sorted(monthly["year"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.6))
    for ax, (cls, label) in zip(axes.flat, PANELS):
        ends = []
        for year in years:
            rows = monthly[monthly["year"] == year].sort_values("month")
            ax.plot(rows["month"], rows[cls], **_year_style(year))
            ends.append((str(year), rows["month"].iloc[-1], rows[cls].iloc[-1]))
        ax.set_title(label, fontsize=9.5)
        ax.yaxis.set_major_formatter(TRIPS)
        ax.set_xticks(range(1, 13), MONTHS, fontsize=7)
        ax.set_xlim(0.6, 13.2)
        low, high = ax.get_ylim()
        ax.set_ylim(low - 0.04 * (high - low), high + 0.04 * (high - low))
        _end_names(ax, ends)
    for ax in axes[:, 0]:
        ax.set_ylabel("Trips per day")
    handles = [Line2D([], [], **{k: v for k, v in _year_style(y).items() if k != "zorder"}) for y in years]
    _header(fig, "Average daily subway trips by where they start and end, by month", handles,
            [str(y) for y in years])
    _finish(fig, axes[1, 0], path, " ".join(filter(None, [note, _source(_monthly_span(monthly))])))


def hourly_change(profile: pd.DataFrame, path: Path, day_type: str = "weekday") -> None:
    rows = profile[profile["day_type"] == day_type]
    series = [(c, f"{c.split('_')[1]} to {c.split('_')[2]}") for c in sorted(rows.filter(like="change_").columns)]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.6), sharex=True, sharey=True)
    for ax, (cls, label) in zip(axes.flat, PANELS):
        part = rows[rows["class"] == cls].sort_values("hour_of_day")
        ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
        for column, name in series:
            ax.plot(part["hour_of_day"], part[column], **_year_style(int(column.split("_")[2])))
        ax.set_title(label, fontsize=9.5)
        ax.yaxis.set_major_formatter(PCT)
        ax.set_xticks(range(0, 24, 3), ["12 AM", "3 AM", "6 AM", "9 AM", "12 PM", "3 PM", "6 PM", "9 PM"],
                      fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("Change in trips at that hour")
    handles = [Line2D([], [], **{k: v for k, v in _year_style(int(c.split("_")[2])).items() if k != "zorder"})
               for c, _ in series]
    _header(fig, f"Change in {day_type} subway trips by hour, January 5 to December 31 vs. a year earlier", handles,
            [name for _, name in series])
    years = sorted({int(year) for c, _ in series for year in c.split("_")[1:]})
    _finish(fig, axes[1, 0], path, _source(f"{years[0]} to {years[-1]}")
            + " Hours are start hours of the trip (rounded down).")


def _shortfall_note(tables: dict[str, pd.DataFrame]) -> str:
    """Name the months whose OD origin totals are more than 0.3% below station entries."""
    rec = tables.get("od_entries_reconciliation_monthly.csv")
    if rec is None or rec.empty:
        return ""
    worst = rec.groupby(["year", "month"])["ratio"].min()
    low = worst[worst < 0.997]
    if low.empty:
        return ""
    names = [f"{MONTHS[m - 1]} {y}" for y, m in low.index]
    listed = names[0] if len(names) == 1 else (" and ".join(names) if len(names) == 2
                                               else ", ".join(names[:-1]) + ", and " + names[-1])
    return (f"In {listed}, the OD totals are {1 - low.max():.1%} to {1 - low.min():.1%} below station entries, "
            f"so those months read low.")


def draw_all(out: Path, tables: dict[str, pd.DataFrame]) -> None:
    monthly = tables.get("od_monthly.csv")
    if monthly is not None and len(monthly):
        monthly_flows(monthly, out / "od_monthly_flows.png", _shortfall_note(tables))
    profile = tables.get("od_hourly_profile.csv")
    if profile is not None and len(profile) and len(profile.filter(like="change_").columns):
        hourly_change(profile, out / "od_hourly_change_weekday.png", "weekday")
        hourly_change(profile, out / "od_hourly_change_weekend.png", "weekend")
