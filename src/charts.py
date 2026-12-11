"""Static charts (PNG) for the phase 1 results. Each chart has a CSV table beside it with the same numbers.

Style follows the project's data-visualization rules: one y-axis, 2 px lines, markers of at least 8 px with a
surface-colored ring, hairline solid gridlines, text in text inks (never series colors), a legend or direct labels
for two series, and the validated categorical pair (slot 1 blue, slot 2 orange; orange is below 3:1 contrast on
white, so its lines are direct-labeled).
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

INSIDE = "#257de0"
OUTSIDE = "#f47230"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
TOLL = pd.Timestamp("2025-01-05")
DPI = 200

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "legend.frameon": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})
def _signed_pct(value: float, _=None) -> str:
    """Signed percent for axis ticks, with one decimal only when the tick needs it (+2.5%, +10%)."""
    if abs(value) < 1e-12:
        return "0%"
    text = f"{value * 100:+.1f}"
    return (text[:-2] if text.endswith(".0") else text) + "%"


PCT = FuncFormatter(_signed_pct)
MARKER = {"marker": "o", "markersize": 6, "markeredgecolor": SURFACE, "markeredgewidth": 1.2}


def _finish(fig, ax, path: Path, note: str) -> None:
    """Put the source note below the x-axis title, aligned with the left edge of the axis labels."""
    fig.canvas.draw()
    box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(box.x0, box.y0 - 0.02, textwrap.fill(note, 150), ha="left", va="top", color=INK_2, fontsize=7)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _end_labels(ax, ends: list[tuple], fmt) -> None:
    """Label line ends with name and value, unless two ends sit too close (then the legend carries identity)."""
    low, high = ax.get_ylim()
    values = sorted(v for _, _, v in ends)
    if any(b - a < 0.06 * (high - low) for a, b in zip(values, values[1:])):
        return
    for name, x, value in ends:
        ax.annotate(f"{name}  {fmt(value)}", (x, value), xytext=(6, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=8)


def event_study(events: pd.DataFrame, yoy: pd.DataFrame, path: Path,
                title: str = "Subway entries inside the Congestion Relief Zone compared with outside, by quarter",
                note: str = "") -> None:
    # One definition for the whole orange series: each quarter against the same quarter a year earlier.
    yoy = yoy[yoy.compared_with_quarter == yoy.quarter - 4]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.axhline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.axvline(-0.5, color=INK_2, linewidth=0.8, zorder=1)
    ax.annotate("Toll starts\nJan 5, 2025", xy=(-0.5, 0.98), xycoords=ax.get_xaxis_transform(), xytext=(-5, 0),
                textcoords="offset points", va="top", ha="right", color=INK_2, fontsize=8)
    est = events[~events.reference]
    ax.errorbar(est.quarter, est.relative_change,
                yerr=[est.relative_change - est.ci95_low, est.ci95_high - est.relative_change],
                fmt="none", ecolor=INSIDE, elinewidth=1.4, capsize=0, zorder=2)
    ax.plot(events.quarter, events.relative_change, linestyle="none", color=INSIDE, zorder=3,
            label="Inside vs. outside, relative to quarter -1", **MARKER)
    ref = events[events.reference]
    ax.plot(ref.quarter, ref.relative_change, linestyle="none", marker="o", markersize=6, markerfacecolor=SURFACE,
            markeredgecolor=INSIDE, markeredgewidth=1.4, zorder=3)
    shifted = yoy.quarter + 0.25
    ax.errorbar(shifted, yoy.relative_change,
                yerr=[yoy.relative_change - yoy.ci95_low, yoy.ci95_high - yoy.relative_change],
                fmt="none", ecolor=OUTSIDE, elinewidth=1.4, capsize=0, zorder=2)
    ax.plot(shifted, yoy.relative_change, linestyle="none", color=OUTSIDE, zorder=3,
            label="Quarter vs. same quarter a year earlier", **{**MARKER, "marker": "D", "markersize": 5.5})
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xticks(list(events.quarter))
    partial = events.get("partial", pd.Series(False, index=events.index)).astype(bool)
    ax.set_xticklabels([(f"{q:+d}" if q else "0") + ("*" if p else "") for q, p in zip(events.quarter, partial)])
    if partial.any():
        last = events[partial].iloc[-1]
        note = f"* Partial quarter: {last.start} to {last.end}. " + note
    ax.set_xlabel("Quarter relative to the toll start (quarter -1 = Oct 5, 2024 to Jan 4, 2025, the reference)")
    ax.set_ylabel("Relative change in average station-day entries")
    ax.set_title(title, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, borderaxespad=0.2)
    _finish(fig, ax, path, note + "PPML with station-complex and date fixed effects. Bars: 95% intervals, two-way "
                                  "clustered by complex and date, conditional on one treated zone. Source: MTA "
                                  "Subway Hourly Ridership (data.ny.gov).")


def _complete_months(monthly: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Months with data on every calendar day, and a note naming any partial month left out."""
    complete = monthly.get("complete_month", pd.Series(True, index=monthly.index)).astype(bool)
    partial = monthly[~complete].drop_duplicates("month")
    note = "".join(f"{pd.Period(r.month, freq='M').strftime('%B %Y')} is left out: it has data on only "
                   f"{r.days_with_data} of {r.calendar_days} days. " for r in partial.itertuples())
    frame = monthly[complete]
    return frame.assign(month=pd.PeriodIndex(frame.month, freq="M").to_timestamp()), note


def monthly_index(monthly: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    frame, partial_note = _complete_months(monthly)
    ax.axhline(100, color=AXIS, linewidth=0.8, zorder=1)
    ax.axvline(TOLL, color=INK_2, linewidth=0.8, zorder=1)
    ax.text(TOLL + pd.Timedelta(days=12), 0.98, "Toll starts", transform=ax.get_xaxis_transform(), va="top",
            color=INK_2, fontsize=8)
    ends = []
    for zone, color, name in (("inside", INSIDE, "Inside the zone"), ("outside", OUTSIDE, "Outside the zone")):
        series = frame[frame.zone == zone].sort_values("month")
        ax.plot(series.month, series.index_pre_period_100, color=color, linewidth=1.6, label=name, zorder=2)
        last = series.iloc[-1]
        ax.plot([last.month], [last.index_pre_period_100], color=color, linestyle="none", zorder=3, **MARKER)
        ends.append((name, last.month, last.index_pre_period_100))
    _end_labels(ax, ends, lambda v: f"{v:.0f}")
    ax.set_ylabel("Average station-day entries (pre-period average = 100)")
    ax.set_title("Monthly subway entries per station-day, inside and outside the zone")
    ax.legend(loc="lower right", fontsize=8)
    ax.margins(x=0.02)
    _finish(fig, ax, path, "Calendar months; January 2025 includes 4 pre-toll days. Pre-period: Jan 5, 2024 to "
                           "Jan 4, 2025. " + partial_note + "Source: MTA Subway Hourly Ridership (data.ny.gov).")


def sensitivity(estimates: pd.DataFrame, path: Path) -> None:
    rows = estimates.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(rows) + 1.2))
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
    has_ci = rows.ci95_low.notna()
    ax.errorbar(rows.relative_change[has_ci], rows.index[has_ci],
                xerr=[rows.relative_change[has_ci] - rows.ci95_low[has_ci],
                      rows.ci95_high[has_ci] - rows.relative_change[has_ci]],
                fmt="none", ecolor=INSIDE, elinewidth=1.4, capsize=0, zorder=2)
    ax.plot(rows.relative_change, rows.index, linestyle="none", color=INSIDE, zorder=3, **MARKER)
    for i, row in rows.iterrows():
        ax.annotate(f"{row.relative_change:+.1%}", (row.ci95_high if pd.notna(row.ci95_high) else
                                                   row.relative_change, i),
                    xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
    ax.set_yticks(rows.index)
    ax.set_yticklabels(rows.label)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("Relative change in average station-day entries, inside vs. outside")
    ax.set_title("Primary estimate, cross-checks, and sensitivity checks")
    fallback = rows.variance_method.fillna("").str.startswith("conservative")
    extra = (" Marked rows (*) use a conservative station-plus-date variance because the two-way estimate was not "
             "positive definite." if fallback.any() else "")
    ax.set_yticklabels([f"{label} *" if flag else label for label, flag in zip(rows.label, fallback)])
    _finish(fig, ax, path, "Bars: 95% intervals, two-way clustered by complex and date, conditional on one "
                           "treated zone. The raw ratio of means has no interval. Placebo rows use a false toll "
                           "date one or two years early." + extra)


def omny_share(monthly: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    frame, partial_note = _complete_months(monthly)
    ax.axvline(TOLL, color=INK_2, linewidth=0.8, zorder=1)
    ax.set_ylim(0, 1)
    ends = []
    for zone, color, name in (("inside", INSIDE, "Inside the zone"), ("outside", OUTSIDE, "Outside the zone")):
        series = frame[frame.zone == zone].sort_values("month")
        ax.plot(series.month, series.omny_share, color=color, linewidth=1.6, label=name, zorder=2)
        last = series.iloc[-1]
        ax.plot([last.month], [last.omny_share], color=color, linestyle="none", zorder=3, **MARKER)
        ends.append((name, last.month, last.omny_share))
    _end_labels(ax, ends, lambda v: f"{v:.0%}")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Share of entries paid with OMNY")
    ax.set_title("OMNY share of subway entries, by month")
    ax.legend(loc="upper left", fontsize=8)
    _finish(fig, ax, path, "Share of summed ridership with payment method OMNY; the rest is MetroCard. " +
            partial_note + "Source: MTA Subway Hourly Ridership (data.ny.gov).")


def draw_all(out: Path, tables: dict[str, pd.DataFrame]) -> None:
    event_study(tables["event_study.csv"], tables["event_study_year_over_year.csv"], out / "event_study.png")
    monthly_index(tables["monthly_by_zone.csv"], out / "monthly_index.png")
    sensitivity(tables["estimates.csv"], out / "sensitivity.png")
    omny_share(tables["monthly_by_zone.csv"], out / "omny_share.png")
    if "event_study_extended.csv" in tables:
        event_study(tables["event_study_extended.csv"], tables["event_study_extended_comparisons.csv"],
                    out / "event_study_extended.png",
                    title="Secondary: the quarterly comparison extended into the second toll year",
                    note="Secondary analysis; the primary result covers quarters 0 to +3. ")
