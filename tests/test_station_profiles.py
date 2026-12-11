import numpy as np
import pandas as pd

import station_profiles as sp


def _table(seed: int = 0) -> pd.DataFrame:
    """Twenty complexes with a morning peak and ten with an evening peak, with noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(30):
        peak = 8 if c < 20 else 17
        for d, day in enumerate(sp.DAYS):
            for h in range(24):
                base = 100 * np.exp(-0.5 * ((h - peak) / 1.5) ** 2) if d < 5 else 30.0
                rows.append({"year": 2024, "station_complex_id": str(c), "day_of_week": day, "hour_of_day": h,
                             "origin_trips": base + 5 + rng.uniform(0, 2)})
    return pd.DataFrame(rows)


def test_profiles_become_weekly_shares():
    shares = sp.profile_matrix(_table())
    assert shares.shape == (30, 168)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)


def test_two_clear_shapes_give_two_clusters_ordered_by_weekend_share():
    shares = sp.profile_matrix(_table())
    clusters, silhouette, variance, _ = sp.cluster_profiles(shares)
    assert clusters.max() == 2 and silhouette.loc[silhouette.silhouette.idxmax(), "k"] == 2
    morning, evening = [str(c) for c in range(20)], [str(c) for c in range(20, 30)]
    assert clusters[morning].nunique() == 1 and clusters[evening].nunique() == 1
    assert clusters["0"] != clusters["25"]
    assert variance.cumulative.is_monotonic_increasing
