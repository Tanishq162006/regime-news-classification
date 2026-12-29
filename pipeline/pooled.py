"""Pooled multi-stock regression. The design is fixed in docs/POOLED_TEST_RULE.md.

Each stock keeps its own intercept, market beta, news slope and SMB/HML/MOM
loadings. The shifts of the first three relative to bull-dormant, and the FOMC
and earnings responses per bucket, are common to all stocks.

Errors are Driscoll-Kraay (scores summed over stocks within a day, then
Newey-West over days). Q-values come from a Romano-Wolf stepdown on a block wild
bootstrap that imposes each null and gives every stock the same draw on the same day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.regression import MIN_BUCKET_DAYS, _eligible_days

SHIFT_BUCKETS = ["bull_active", "bear_active", "bear_dormant"]
ALL_BUCKETS = ["bull_dormant", *SHIFT_BUCKETS]
OWN = ["const", "mkt_rf", "news", "smb", "hml", "mom"]

# Hypothesis -> weights on the common coefficients; expected sign is positive.
CONTRASTS: dict[str, dict[str, float]] = {
    "H1":      {"beta_mkt__bull_active": 1.0},
    "H2":      {"beta_mkt__bear_active": 1.0, "beta_mkt__bull_active": -1.0},
    "H4 bull": {"theta_news__bull_active": 1.0},
    "H4 bear": {"theta_news__bear_active": 1.0, "theta_news__bear_dormant": -1.0},
}
USES_BUCKETS = {"H1": ["bull_active", "bull_dormant"], "H2": ["bear_active", "bull_active"],
                "H4 bull": ["bull_active", "bull_dormant"], "H4 bear": ["bear_active", "bear_dormant"]}


def stock_design(panel: pd.DataFrame, ticker: str, state_col: str = "news_state_vol"
                 ) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.Series]:
    """(y, own regressors, common regressors, bucket label) for one stock."""
    t = ticker.lower()
    df = panel.loc[_eligible_days(panel, state_col)].copy()
    df["y"] = df[f"ret_{t}"] - df["rf"]
    df = df.dropna(subset=["y", "mkt_rf", "smb", "hml", "mom", "mp_surprise", "sent_innov"])
    df["news"] = df["sent_innov"] / df["sent_innov"].std()
    df["const"] = 1.0
    regime = np.where(df["is_bull"], "bull", "bear")
    state = np.where(df[state_col].astype(bool), "active", "dormant")
    bucket = pd.Series([f"{r}_{s}" for r, s in zip(regime, state)], index=df.index)
    sue = df["sue"].fillna(0.0) if "sue" in df else pd.Series(0.0, index=df.index)
    common = {}
    for b in SHIFT_BUCKETS:
        d = (bucket == b).astype(float)
        common[f"alpha__{b}"] = d
        common[f"beta_mkt__{b}"] = d * df["mkt_rf"]
        common[f"theta_news__{b}"] = d * df["news"]
    for b in ALL_BUCKETS:
        d = (bucket == b).astype(float)
        common[f"theta_fomc__{b}"] = d * df["mp_surprise"]
        common[f"theta_sue__{b}"] = d * sue
    return df["y"], df[OWN], pd.DataFrame(common), bucket


def _lrv(s: np.ndarray, lags: int) -> np.ndarray:
    """Bartlett long-run variance of a sum over axis 0 (one per column)."""
    v = (s * s).sum(axis=0)
    for l in range(1, lags + 1):
        v = v + 2.0 * (1.0 - l / (lags + 1.0)) * (s[l:] * s[:-l]).sum(axis=0)
    return v


def run_pooled(panels: dict[str, pd.DataFrame], state_col: str = "news_state_vol", lags: int = 5,
               n_boot: int = 1000, block_len: int = 10, seed: int = 7) -> dict:
    """Returns dict with ``tests``, ``coefs``, ``buckets`` and ``n_obs``."""
    data = {t: stock_design(p, t, state_col) for t, p in panels.items()}
    dates = pd.DatetimeIndex(sorted(set().union(*[d[0].index for d in data.values()])))
    T = len(dates)
    names = list(next(iter(data.values()))[2].columns)
    used = [c for c in names if any((d[2][c] != 0).any() for d in data.values())]

    # Partial the own-stock regressors out, stock by stock (Frisch-Waugh-Lovell).
    parts, XX, Xy = [], 0.0, 0.0
    for y, Z, C, _ in data.values():
        q, _r = np.linalg.qr(Z.to_numpy())
        x, yv = C[used].to_numpy(), y.to_numpy()
        x, yv = x - q @ (q.T @ x), yv - q @ (q.T @ yv)
        parts.append((dates.get_indexer(y.index), q, x, yv))
        XX, Xy = XX + x.T @ x, Xy + x.T @ yv
    if np.linalg.cond(XX) > 1e14:
        raise ValueError("common regressors are collinear in this sample")
    A = np.linalg.inv(XX)
    b = A @ Xy

    R = np.zeros((len(CONTRASTS), len(used)))
    for i, w in enumerate(CONTRASTS.values()):
        for c, v in w.items():
            if c in used:
                R[i, used.index(c)] = v
    L = np.vstack([np.eye(len(used)), R]) @ A          # every coefficient, then every contrast
    scores = np.zeros((T, L.shape[0]))
    resid = []
    for pos, _q, x, yv in parts:
        e = yv - x @ b
        resid.append(e)
        np.add.at(scores, pos, (x @ L.T) * e[:, None])
    se = np.sqrt(_lrv(scores, lags))
    k = len(used)
    est, se_c = R @ b, se[k:]

    # Bucket sizes count different dates: stocks on the same day are not independent.
    lab = pd.concat({t: d[3] for t, d in data.items()}, names=["ticker", "date"]).rename("bucket").reset_index()
    buckets = lab.groupby("bucket").agg(stock_days=("date", "size"), dates=("date", "nunique")).reindex(ALL_BUCKETS, fill_value=0)
    testable = np.array([(buckets.loc[USES_BUCKETS[h], "dates"] >= MIN_BUCKET_DAYS).all() for h in CONTRASTS])
    testable &= (R != 0).any(axis=1) & (se_c > 0)

    # Block wild bootstrap: one sign per block of days, shared by all stocks.
    rng = np.random.default_rng(seed)
    offset = rng.integers(0, block_len, size=n_boot)
    block = (np.arange(T)[:, None] + offset[None, :]) // block_len
    signs = rng.choice([-1.0, 1.0], size=(block.max() + 1, n_boot))
    W = np.take_along_axis(signs, block, axis=0)
    t_boot = np.full((len(R), n_boot), np.nan)
    for i in np.flatnonzero(testable):
        shift = A @ R[i] * est[i] / (R[i] @ A @ R[i])  # imposes the null of contrast i
        e0 = [e + x @ shift for (_p, _q, x, _y), e in zip(parts, resid)]
        d = A @ sum((x * e[:, None]).T @ W[pos] for (pos, _q, x, _y), e in zip(parts, e0))
        s_boot = np.zeros((T, n_boot))
        for (pos, q, x, _y), e in zip(parts, e0):
            ew = e[:, None] * W[pos]
            ew -= q @ (q.T @ ew) + x @ d               # refitted residuals
            s_boot[pos] += (x @ L[k + i])[:, None] * ew  # dates are unique within a stock
        t_boot[i] = np.abs(R[i] @ d) / np.sqrt(_lrv(s_boot, lags))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_obs = est / se_c

    qv = np.full(len(R), np.nan)
    order = [i for i in np.argsort(-np.abs(np.nan_to_num(t_obs))) if testable[i]]
    last = 0.0
    for r, i in enumerate(order):
        top = t_boot[order[r:]].max(axis=0)
        last = max(last, (1 + (top >= abs(t_obs[i])).sum()) / (n_boot + 1))
        qv[i] = last

    tests = pd.DataFrame({"hypothesis": list(CONTRASTS), "diff": est, "se": se_c, "t": t_obs,
                          "q": qv, "testable": testable})
    coefs = pd.DataFrame({"coef": used, "estimate": b, "se": se[:k], "t": b / se[:k]})
    return {"tests": tests, "coefs": coefs, "buckets": buckets.reset_index(),
            "n_obs": sum(len(e) for e in resid), "n_stocks": len(data), "n_dates": T}
