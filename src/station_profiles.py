"""Station-complex profiles: PCA and k-means on each complex's pre-toll hour-of-week departures, to describe where
entries changed differently.

Reads outputs/od/station_hour_of_week_2024.csv (checked against od_manifest.json): average trips starting at each
complex by day of week and hour in 2024, the year before the toll. Each complex's 168 values become shares of its
week, so clusters reflect timing (commuter or leisure, morning or evening), not size. PCA keeps the components that
explain 90% of the variance; k-means runs for k = 2 to 8 and keeps the k with the highest silhouette score. Every
step is fitted on pre-toll data only.

Then, for each cluster and zone, the change in average station-day entries from the 365 days before the toll to the
first 365 days of tolling (phase 1's periods; the raw ratio of means, not a model). Descriptive.

Writes outputs/profiles/: cluster assignments, PCA explained variance, silhouette scores, cluster mean profiles,
the change by cluster and zone, a chart, and profiles_manifest.json.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from analyze_entries import TOLL_START, load_panel, period_sample
from charts import DPI, INK_2, INSIDE, SURFACE, _finish
from common import OUTPUT_DIR, sha256, write_json

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
VARIANCE_KEPT = 0.90
K_RANGE = range(2, 9)
RANDOM_STATE = 0


def profile_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """Complexes x 168 hour-of-week cells (Monday 0:00 first), each row as shares of the complex's week."""
    table = table.assign(slot=table.day_of_week.map({d: i for i, d in enumerate(DAYS)}) * 24 + table.hour_of_day)
    wide = table.pivot(index="station_complex_id", columns="slot", values="origin_trips").sort_index(axis=1)
    if wide.shape[1] != 168 or wide.isna().any().any():
        raise ValueError("Every complex needs all 168 hour-of-week cells")
    return wide.div(wide.sum(axis=1), axis=0)


def cluster_profiles(shares: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """PCA to 90% of the variance, then k-means with k chosen by silhouette. Clusters are numbered by weekend share."""
    pca = PCA(random_state=RANDOM_STATE).fit(shares)
    kept = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), VARIANCE_KEPT) + 1)
    scores = PCA(n_components=kept, random_state=RANDOM_STATE).fit_transform(shares)
    silhouette, labels = [], {}
    for k in K_RANGE:
        labels[k] = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit_predict(scores)
        silhouette.append({"k": k, "silhouette": float(silhouette_score(scores, labels[k]))})
    silhouette = pd.DataFrame(silhouette)
    best = int(silhouette.loc[silhouette.silhouette.idxmax(), "k"])
    raw = pd.Series(labels[best], index=shares.index)
    weekend = shares.loc[:, 120:].sum(axis=1).groupby(raw).mean().sort_values()
    order = {old: new for new, old in enumerate(weekend.index, start=1)}
    variance = pd.DataFrame({"component": np.arange(1, len(pca.explained_variance_ratio_) + 1),
                             "explained_variance_ratio": pca.explained_variance_ratio_,
                             "cumulative": np.cumsum(pca.explained_variance_ratio_)}).head(20)
    return raw.map(order).rename("cluster"), silhouette, variance, scores


def describe_clusters(shares: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    """Timing measures per cluster: weekday 6-9 AM and 4-7 PM departure shares, and the weekend share."""
    weekday = [d * 24 + h for d in range(5) for h in range(24)]
    am = [d * 24 + h for d in range(5) for h in (6, 7, 8)]
    pm = [d * 24 + h for d in range(5) for h in (16, 17, 18)]
    measures = pd.DataFrame({"weekday_6_to_9am_share": shares[am].sum(axis=1),
                             "weekday_4_to_7pm_share": shares[pm].sum(axis=1),
                             "weekend_share": 1 - shares[weekday].sum(axis=1)})
    return measures.groupby(clusters).mean().assign(complexes=clusters.value_counts().sort_index())


def change_by_cluster(primary: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    """Average station-day entries before and after the toll, by cluster and zone (raw ratio of means)."""
    frame = primary.assign(cluster=primary.station.astype(str).map(clusters))
    frame = frame[frame.cluster.notna()]
    rows = []
    for (cluster, zone), part in frame.groupby(["cluster", "zone"]):
        before, after = part[part.post == 0].entries.mean(), part[part.post == 1].entries.mean()
        rows.append({"cluster": int(cluster), "zone": zone, "complexes": part.station.nunique(),
                     "mean_entries_before": before, "mean_entries_after": after, "change": after / before - 1})
    out = pd.DataFrame(rows)
    pivot = out.pivot(index="cluster", columns="zone", values="change")
    out["inside_relative_to_outside"] = out.cluster.map((1 + pivot.inside) / (1 + pivot.outside) - 1)
    return out


def profile_chart(shares: pd.DataFrame, clusters: pd.Series, summary: pd.DataFrame, path: Path) -> None:
    k = int(clusters.max())
    fig, axes = plt.subplots(k, 1, figsize=(7.5, 1.35 * k + 0.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cluster in zip(axes, range(1, k + 1)):
        mean = shares[clusters == cluster].mean() * 100
        ax.plot(range(168), mean.to_numpy(), color=INSIDE, linewidth=1.4)
        for d in range(1, 7):
            ax.axvline(d * 24, color="#dddddd", linewidth=0.6, zorder=0)
        row = summary.loc[cluster]
        ax.set_title(f"Cluster {cluster}: {int(row.complexes)} complexes, {int(row.inside_complexes)} inside the zone; "
                     f"weekend share {row.weekend_share:.0%}", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[-1].set_xticks([d * 24 + 12 for d in range(7)])
    axes[-1].set_xticklabels([d[:3] for d in DAYS])
    fig.supylabel("Share of the week's departures (%)", fontsize=9, color=INK_2)
    fig.suptitle("Hour-of-week departure profiles of station-complex clusters, 2024", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    _finish(fig, axes[-1], path, "Mean share of each complex's weekly trips starting in each hour (Monday 0:00 "
            "first). Clusters from k-means on PCA scores of the 2024 profiles, k chosen by silhouette. Source: MTA "
            "Subway Origin-Destination Ridership Estimates, 2024.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--od", type=Path, default=OUTPUT_DIR / "od")
    parser.add_argument("--build", type=Path, default=OUTPUT_DIR / "build")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "profiles")
    args = parser.parse_args()
    od_manifest = json.loads((args.od / "od_manifest.json").read_text())
    source = args.od / "station_hour_of_week_2024.csv"
    if sha256(source) != od_manifest["outputs_sha256"]["station_hour_of_week_2024.csv"]:
        raise ValueError(f"{source} does not match od_manifest.json")
    table = pd.read_csv(source, dtype={"station_complex_id": str})
    if set(table.year) != {2024}:
        raise ValueError("Profiles must come from 2024 only (pre-toll)")
    shares = profile_matrix(table)
    clusters, silhouette, variance, _ = cluster_profiles(shares)

    panel, stations, provenance = load_panel(args.build)
    primary = period_sample(panel, TOLL_START)
    zone = stations.set_index("station_complex_id").zone
    summary = describe_clusters(shares, clusters)
    summary["inside_complexes"] = clusters.groupby(clusters).apply(lambda s: int((zone.reindex(s.index) == "inside").sum()))
    change = change_by_cluster(primary, clusters)

    args.out.mkdir(parents=True, exist_ok=True)
    assignments = pd.DataFrame({"station_complex_id": clusters.index, "cluster": clusters.to_numpy()}).merge(
        stations[["station_complex_id", "station_complex", "borough", "zone"]], on="station_complex_id", how="left")
    assignments.to_csv(args.out / "profile_clusters.csv", index=False)
    silhouette.to_csv(args.out / "profile_silhouette.csv", index=False)
    variance.to_csv(args.out / "profile_pca_variance.csv", index=False)
    summary.reset_index().to_csv(args.out / "profile_cluster_summary.csv", index=False)
    change.to_csv(args.out / "profile_cluster_change.csv", index=False)
    profile_chart(shares, clusters, summary, args.out / "profile_clusters.png")
    names = ["profile_clusters.csv", "profile_silhouette.csv", "profile_pca_variance.csv",
             "profile_cluster_summary.csv", "profile_cluster_change.csv", "profile_clusters.png"]
    write_json(args.out / "profiles_manifest.json", {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": {"outputs/od/station_hour_of_week_2024.csv": sha256(source), **provenance["inputs_sha256"]},
        "variance_kept": VARIANCE_KEPT, "k_range": list(K_RANGE), "chosen_k": int(clusters.max()),
        "random_state": RANDOM_STATE, "outputs_sha256": {n: sha256(args.out / n) for n in names}})
    print(f"{len(shares)} complexes, k = {int(clusters.max())}; wrote {args.out}")


if __name__ == "__main__":
    main()
