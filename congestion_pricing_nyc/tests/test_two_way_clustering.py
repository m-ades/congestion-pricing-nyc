"""Check pyfixest's two-way clustered PPML variance against a hand-coded sandwich."""

import numpy as np
import pandas as pd
import pyfixest as pf


def _panel(seed=1, stations=20, dates=30):
    rng = np.random.default_rng(seed)
    s, d = np.repeat(np.arange(stations), dates), np.tile(np.arange(dates), stations)
    treat_post = ((s < 6) & (d >= 15)).astype(float)
    mu = np.exp(3 + rng.normal(0, 0.5, stations)[s] + rng.normal(0, 0.3, dates)[d] + 0.1 * treat_post)
    y = rng.poisson(mu * rng.gamma(5, 1 / 5, len(s)))
    return pd.DataFrame({"station": s, "date": d, "treat_post": treat_post, "entries": y})


def _ppml_dummies(df):
    """PPML by Newton's method with explicit dummies; returns coefficients, mu, and the design matrix."""
    X = np.column_stack([df.treat_post, pd.get_dummies(df.station, dtype=float),
                         pd.get_dummies(df.date, drop_first=True, dtype=float)])
    y = df.entries.to_numpy(float)
    beta = np.zeros(X.shape[1])
    beta[1:1 + df.station.nunique()] = np.log(y.mean())
    for _ in range(100):
        mu = np.exp(X @ beta)
        step = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-12:
            break
    return beta, np.exp(X @ beta), X, y


def _crv(X, resid, bread, groups):
    scores = X * resid[:, None]
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        sg = scores[groups == g].sum(axis=0)
        meat += np.outer(sg, sg)
    return bread @ meat @ bread


def test_fepois_two_way_matches_cameron_gelbach_miller():
    df = _panel()
    beta, mu, X, y = _ppml_dummies(df)
    bread = np.linalg.inv(X.T @ (mu[:, None] * X))
    resid = y - mu
    v_station = _crv(X, resid, bread, df.station.to_numpy())
    v_date = _crv(X, resid, bread, df.date.to_numpy())
    v_both = _crv(X, resid, bread, np.arange(len(df)))  # station x date is one observation
    se_manual = np.sqrt((v_station + v_date - v_both)[0, 0])

    fit = pf.fepois("entries ~ treat_post | station + date", data=df, vcov={"CRV1": "station + date"},
                    ssc=pf.ssc(k_adj=False, G_adj=False))
    assert np.isclose(fit.coef()["treat_post"], beta[0], rtol=1e-6)
    assert np.isclose(fit.se()["treat_post"], se_manual, rtol=1e-4)


def test_two_way_default_ssc_uses_min_cluster_count():
    df = _panel(seed=2)
    raw = pf.fepois("entries ~ treat_post | station + date", data=df, vcov={"CRV1": "station + date"},
                    ssc=pf.ssc(k_adj=False, G_adj=False)).se()["treat_post"]
    adjusted = pf.fepois("entries ~ treat_post | station + date", data=df, vcov={"CRV1": "station + date"},
                         ssc=pf.ssc(k_adj=False, G_adj=True)).se()["treat_post"]
    g = min(df.station.nunique(), df.date.nunique())
    assert np.isclose(adjusted, raw * np.sqrt(g / (g - 1)), rtol=1e-6)
