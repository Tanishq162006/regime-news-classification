"""4-bucket conditional regression (design doc §3.3).

Estimates the spec

    r_excess_t = Σ α_{k,n} D_{k,n}
               + Σ β_{k,n} MKT_t D_{k,n}
               + Σ θ^FOMC_{k,n} MP_t D_{k,n}
               + Σ θ^SUE_{k,n} SUE_t D_{k,n}
               + Σ θ^news_{k,n} sent_innov_t D_{k,n}
               + γ' [SMB_t, HML_t, MOM_t]
               + ε_t

with HAC (Newey-West, lags=5) covariance. Then performs all pairwise Wald
tests of H₀: coef^j_{k,n} = coef^j_{k',n'} for each of the five RHS
coefficients j ∈ {α, β_mkt, θ_FOMC, θ_SUE, θ_news} across the four
buckets {(bull,active), (bull,dormant), (bear,active), (bear,dormant)}
— C(4,2) × 5 = 30 tests per stock — and applies a stepdown
Romano-Wolf bootstrap correction for FWER control.

Outputs: ``RegressionResult`` with the fitted model, coefficient table,
pairwise Wald table (with RW-adjusted q-values), and per-bucket sample
sizes for under-identification warnings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ---- Bucket definitions -------------------------------------------------

BUCKETS: list[tuple[str, str]] = [
    ("bull", "active"),
    ("bull", "dormant"),
    ("bear", "active"),
    ("bear", "dormant"),
]

INTERACTION_VARS: dict[str, str] = {
    "alpha":     "_one",          # intercept (handled separately)
    "beta_mkt":  "mkt_rf",
    "theta_fomc": "mp_surprise",
    "theta_sue":  "sue_filled",
    "theta_news": "sent_innov",
}

CONTROL_VARS: list[str] = ["smb", "hml", "mom"]


def _bucket_dummies(panel: pd.DataFrame) -> pd.DataFrame:
    """Return a frame with one boolean column per bucket name."""
    out = pd.DataFrame(index=panel.index)
    for k, n in BUCKETS:
        col = f"D_{k}_{n}"
        if n == "active":
            mask = panel["news_state"].astype(bool)
        else:
            mask = ~panel["news_state"].astype(bool)
        if k == "bull":
            mask = mask & panel["is_bull"].astype(bool)
        else:
            mask = mask & panel["is_bear"].astype(bool)
        out[col] = mask.astype(int)
    return out


def build_design(panel: pd.DataFrame, ticker: str) -> tuple[pd.Series, pd.DataFrame, list[str], list[str]]:
    """Construct (y, X, bucket_names, coefficient_names_in_X) for the 4-bucket spec.

    ``sue_filled`` zero-fills missing SUE so non-event days don't drop from the
    sample (the dummy structure ensures the SUE term only contributes on
    earnings days anyway via the contemporaneous value).
    """
    df = panel.copy()
    df["sue_filled"] = df.get("sue", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["_one"] = 1.0

    needed = ["mkt_rf", "smb", "hml", "mom", "mp_surprise", "sent_innov", "news_state", "is_bull", "is_bear"]
    for c in needed:
        if c not in df.columns:
            raise KeyError(f"panel missing required column: {c}")

    rcol = f"ret_{ticker.lower()}"
    excol = f"excess_ret_{ticker.lower()}"
    if excol not in df.columns:
        df[excol] = df[rcol] - df["rf"]

    dummies = _bucket_dummies(df)
    df = df.join(dummies)

    X_cols: list[str] = []
    parts: list[pd.Series] = []
    for name, src in INTERACTION_VARS.items():
        for k, n in BUCKETS:
            d_col = f"D_{k}_{n}"
            interaction = df[src] * df[d_col]
            col = f"{name}__{k}_{n}"
            interaction.name = col
            parts.append(interaction)
            X_cols.append(col)

    for c in CONTROL_VARS:
        parts.append(df[c].rename(c))
        X_cols.append(c)

    X = pd.concat(parts, axis=1)
    y = df[excol]

    valid = X.dropna().index.intersection(y.dropna().index)
    return y.loc[valid], X.loc[valid], [f"{k}_{n}" for k, n in BUCKETS], X_cols


def fit_hac(y: pd.Series, X: pd.DataFrame, lags: int = 5) -> sm.regression.linear_model.RegressionResultsWrapper:
    """OLS with Newey-West HAC covariance."""
    model = sm.OLS(y, X)
    return model.fit(cov_type="HAC", cov_kwds={"maxlags": lags})


# ---- Pairwise Wald + Romano-Wolf ----------------------------------------

def _coef_index(X_cols: list[str], coef_name: str, bucket: str) -> int:
    target = f"{coef_name}__{bucket}"
    return X_cols.index(target)


def pairwise_wald(res, X_cols: list[str], bucket_names: list[str]) -> pd.DataFrame:
    """All C(4,2) pairwise Wald tests for each of the 5 coefficient families.

    Returns a long DataFrame with columns
    [coef, bucket_a, bucket_b, diff, se_diff, t_stat, p_value].
    """
    beta = res.params.to_numpy()
    cov = res.cov_params().to_numpy()
    rows = []
    for coef in INTERACTION_VARS:
        for a, b in combinations(bucket_names, 2):
            ia = _coef_index(X_cols, coef, a)
            ib = _coef_index(X_cols, coef, b)
            R = np.zeros(len(beta))
            R[ia] = 1.0
            R[ib] = -1.0
            diff = float(R @ beta)
            var = float(R @ cov @ R)
            if var <= 0:
                t_stat = np.nan
                p = np.nan
            else:
                se = np.sqrt(var)
                t_stat = diff / se
                from scipy.stats import norm
                p = 2 * (1 - norm.cdf(abs(t_stat)))
            rows.append({
                "coef": coef,
                "bucket_a": a,
                "bucket_b": b,
                "diff": diff,
                "se_diff": (var ** 0.5) if var > 0 else np.nan,
                "t_stat": t_stat,
                "p_value": p,
            })
    return pd.DataFrame(rows)


def romano_wolf(p_values: np.ndarray, t_stats: np.ndarray, R_block: np.ndarray, beta: np.ndarray, cov: np.ndarray,
                B: int = 1000, seed: int = 7) -> np.ndarray:
    """Romano-Wolf stepdown bootstrap for FWER control on the family of |t|-stats.

    We bootstrap from the joint asymptotic distribution of ``R_block @ beta``
    under H₀ (multivariate normal centered at zero with covariance
    ``R_block @ cov @ R_block.T``), compute the max |t|-stat across each
    bootstrap draw, and use that null distribution to get a stepdown p-value
    for each test ordered by descending |t|. Returns adjusted q-values aligned
    to the original ``p_values`` order.

    See Romano & Wolf (2005) "Stepwise Multiple Testing as Formalized Data Snooping".
    """
    rng = np.random.default_rng(seed)
    K = R_block.shape[0]
    Sigma = R_block @ cov @ R_block.T
    # Symmetrize + jitter for numerical PD
    Sigma = 0.5 * (Sigma + Sigma.T)
    Sigma = Sigma + 1e-10 * np.eye(K)
    se = np.sqrt(np.maximum(np.diag(Sigma), 0))

    try:
        L = np.linalg.cholesky(Sigma)
    except np.linalg.LinAlgError:
        # fallback: eigen-decomp
        w, V = np.linalg.eigh(Sigma)
        w = np.clip(w, 0, None)
        L = V * np.sqrt(w)

    Z = rng.standard_normal((K, B))
    boot_diffs = L @ Z                 # (K, B) draws under H0 (mean 0)
    boot_t = np.abs(boot_diffs) / se[:, None]

    abs_t = np.abs(t_stats)
    order = np.argsort(-abs_t)         # descending |t|
    q = np.empty(K, dtype=float)
    running_max = np.zeros(B)
    prev_q = 0.0
    for rank, idx in enumerate(order):
        candidates = order[rank:]      # remaining hypotheses
        max_t_boot = boot_t[candidates].max(axis=0)
        running_max = np.maximum(running_max, max_t_boot)  # not used; we re-pool each step
        p = float((max_t_boot >= abs_t[idx]).mean())
        # monotone stepdown: enforce non-decreasing q
        q[idx] = max(p, prev_q)
        prev_q = q[idx]
    return q


def adjust_pairwise_rw(res, pairs: pd.DataFrame, X_cols: list[str], bucket_names: list[str],
                       B: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Add an ``rw_qvalue`` column via Romano-Wolf stepdown per coefficient family."""
    out = pairs.copy()
    out["rw_qvalue"] = np.nan
    beta = res.params.to_numpy()
    cov = res.cov_params().to_numpy()

    for coef, sub in out.groupby("coef", sort=False):
        K = len(sub)
        R_block = np.zeros((K, len(beta)))
        for k, (_, row) in enumerate(sub.iterrows()):
            ia = _coef_index(X_cols, coef, row["bucket_a"])
            ib = _coef_index(X_cols, coef, row["bucket_b"])
            R_block[k, ia] = 1.0
            R_block[k, ib] = -1.0
        q = romano_wolf(sub["p_value"].to_numpy(),
                        sub["t_stat"].to_numpy(),
                        R_block, beta, cov, B=B, seed=seed)
        out.loc[sub.index, "rw_qvalue"] = q
    return out


# ---- Coefficient table & bucket sample sizes ----------------------------

def coefficient_table(res, X_cols: list[str], bucket_names: list[str]) -> pd.DataFrame:
    """Long table of (coef_family, bucket, estimate, se, t, p)."""
    rows = []
    beta = res.params
    se = res.bse
    t = res.tvalues
    p = res.pvalues
    for coef in INTERACTION_VARS:
        for b in bucket_names:
            col = f"{coef}__{b}"
            if col not in beta.index:
                continue
            rows.append({
                "coef": coef,
                "bucket": b,
                "estimate": float(beta[col]),
                "se": float(se[col]),
                "t": float(t[col]),
                "p": float(p[col]),
            })
    return pd.DataFrame(rows)


def bucket_counts(panel: pd.DataFrame) -> pd.DataFrame:
    """Count trading days in each of the 4 buckets — flag those with n < 100."""
    rows = []
    for k, n in BUCKETS:
        if n == "active":
            mask = panel["news_state"].astype(bool)
        else:
            mask = ~panel["news_state"].astype(bool)
        if k == "bull":
            mask = mask & panel["is_bull"].astype(bool)
        else:
            mask = mask & panel["is_bear"].astype(bool)
        n_obs = int(mask.sum())
        rows.append({"bucket": f"{k}_{n}", "n": n_obs, "underidentified": n_obs < 100})
    return pd.DataFrame(rows)


# ---- Top-level result container -----------------------------------------

@dataclass
class RegressionResult:
    res: object
    X_cols: list[str]
    bucket_names: list[str]
    coef_table: pd.DataFrame
    pairs: pd.DataFrame
    bucket_n: pd.DataFrame
    n_obs: int = 0
    r2: float = 0.0


def run_regression(panel: pd.DataFrame, ticker: str, hac_lags: int = 5,
                   rw_bootstrap: int = 1000, seed: int = 7) -> RegressionResult:
    y, X, bucket_names, X_cols = build_design(panel, ticker)
    if len(y) < len(X.columns) + 30:
        raise ValueError(f"Too few observations ({len(y)}) for spec with {len(X.columns)} regressors")
    res = fit_hac(y, X, lags=hac_lags)
    coefs = coefficient_table(res, X_cols, bucket_names)
    pairs = pairwise_wald(res, X_cols, bucket_names)
    pairs = adjust_pairwise_rw(res, pairs, X_cols, bucket_names, B=rw_bootstrap, seed=seed)
    bucket_n = bucket_counts(panel.loc[y.index])
    return RegressionResult(
        res=res, X_cols=X_cols, bucket_names=bucket_names,
        coef_table=coefs, pairs=pairs, bucket_n=bucket_n,
        n_obs=int(res.nobs), r2=float(res.rsquared),
    )


if __name__ == "__main__":
    import sys

    ROOT = Path(__file__).resolve().parent.parent
    ticker = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").upper()
    panel = pd.read_parquet(ROOT / "data" / "processed" / f"{ticker}_panel_full.parquet")
    # Need is_bull / is_bear; if not present, attach
    if "is_bull" not in panel.columns:
        from pipeline.regime import attach_regime
        panel = attach_regime(panel)

    out = run_regression(panel, ticker)
    print(f"n_obs={out.n_obs}  R²={out.r2:.4f}")
    print()
    print("=== bucket sample sizes ===")
    print(out.bucket_n.to_string(index=False))
    print()
    print("=== coefficient table (interaction terms only) ===")
    print(out.coef_table.round(4).to_string(index=False))
    print()
    print("=== pairwise Wald tests (top 10 by |t|, with RW q-values) ===")
    top = out.pairs.reindex(out.pairs["t_stat"].abs().sort_values(ascending=False).index).head(10)
    print(top.round(4).to_string(index=False))

    coef_path = ROOT / "data" / "processed" / f"{ticker}_coefficients.parquet"
    pairs_path = ROOT / "data" / "processed" / f"{ticker}_wald_pairs.parquet"
    out.coef_table.to_parquet(coef_path)
    out.pairs.to_parquet(pairs_path)
    print(f"\nwrote {coef_path}\nwrote {pairs_path}")
