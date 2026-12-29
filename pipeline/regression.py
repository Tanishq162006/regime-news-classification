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
— C(4,2) × 5 = 30 tests per stock — and applies a Romano-Wolf stepdown
correction for FWER control, using a studentized moving-block wild bootstrap.

Reading the coefficients:

* ``mp_surprise`` is positive for tightening, so θ_FOMC < 0 means the stock
  falls when rates rise.
* θ_news under the full-sample ``news_state`` is partly selected on: days are
  labelled active because the return–news slope is significant there, so an
  active–dormant gap is partly built in. Use ``state_col="news_state_rt"``
  (labels from past data only) to test that gap.
* θ_FOMC and θ_SUE rest on a handful of event days per bucket. Coefficients
  with too few are flagged ``reliable=False`` and are not tested.

Outputs: ``RegressionResult`` with the fitted model, coefficient table,
pairwise Wald table (with RW-adjusted q-values), and per-bucket sample
sizes for under-identification warnings.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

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

# News state → column marking the days on which that state is defined.
ELIGIBLE_COL: dict[str, str] = {
    "news_state":    "news_eligible",
    "news_state_rt": "news_eligible_rt",
    "news_state_vol":  "news_eligible_vol",
    "news_state_same": "news_eligible_same",
}

# Families identified by event days → their count column in ``bucket_counts``.
EVENT_COUNTS: dict[str, str] = {
    "theta_fomc": "n_fomc_moves",
    "theta_sue":  "n_earnings",
}

MIN_EVENTS = 10         # event days a bucket needs for θ_FOMC / θ_SUE
MIN_BUCKET_DAYS = 100   # days a bucket needs for any coefficient
MAX_ABS_SUE = 1.0       # earnings days with a larger surprise are left out


def _bucket_dummies(panel: pd.DataFrame, state_col: str = "news_state") -> pd.DataFrame:
    """Return a frame with one 0/1 column per bucket name."""
    out = pd.DataFrame(index=panel.index)
    active = panel[state_col].astype(bool)
    for k, n in BUCKETS:
        mask = (active if n == "active" else ~active) & panel[f"is_{k}"].astype(bool)
        out[f"D_{k}_{n}"] = mask.astype(int)
    return out


def _with_news_regressor(panel: pd.DataFrame, state_col: str) -> pd.DataFrame:
    """The one-sided state goes with the one-sided innovation."""
    if state_col.endswith("_rt") and "sent_innov_rt" in panel.columns:
        return panel.assign(sent_innov=panel["sent_innov_rt"])
    return panel


def _eligible_days(panel: pd.DataFrame, state_col: str) -> pd.Series:
    """Days with a defined news state and a defined regime (not warm-up).

    Earnings days with |SUE| > MAX_ABS_SUE are left out whole: SUE divides by
    expected EPS, so it explodes when that is near zero.
    """
    ok = panel[state_col].notna()
    elig = ELIGIBLE_COL.get(state_col)
    if elig in panel.columns:
        ok &= panel[elig].eq(True)
    if "sue" in panel.columns:
        ok &= ~(panel["sue"].abs() > MAX_ABS_SUE)
    return ok & (panel["is_bull"].eq(True) | panel["is_bear"].eq(True))


def build_design(panel: pd.DataFrame, ticker: str,
                 state_col: str = "news_state") -> tuple[pd.Series, pd.DataFrame, list[str], list[str]]:
    """Construct (y, X, bucket_names, coefficient_names_in_X) for the 4-bucket spec.

    ``sue_filled`` zero-fills missing SUE so non-event days don't drop from the
    sample (the dummy structure ensures the SUE term only contributes on
    earnings days anyway via the contemporaneous value).

    ``y.index`` is the estimation sample: days without news data, ineligible
    days and regime warm-up are gone. Columns the sample can't identify (no
    event, or no day, in that bucket) are left out of X.
    """
    needed = ["mkt_rf", "smb", "hml", "mom", "mp_surprise", "sent_innov", state_col, "is_bull", "is_bear"]
    for c in needed:
        if c not in panel.columns:
            raise KeyError(f"panel missing required column: {c}")

    df = panel.loc[_eligible_days(panel, state_col)].copy()
    df["sue_filled"] = df.get("sue", pd.Series(0.0, index=df.index)).fillna(0.0)
    df["_one"] = 1.0

    rcol = f"ret_{ticker.lower()}"
    excol = f"excess_ret_{ticker.lower()}"
    if excol not in df.columns:
        df[excol] = df[rcol] - df["rf"]

    df = df.join(_bucket_dummies(df, state_col))

    parts: list[pd.Series] = []
    for name, src in INTERACTION_VARS.items():
        for k, n in BUCKETS:
            interaction = df[src] * df[f"D_{k}_{n}"]
            parts.append(interaction.rename(f"{name}__{k}_{n}"))
    for c in CONTROL_VARS:
        parts.append(df[c].rename(c))

    X = pd.concat(parts, axis=1).astype(float)
    y = df[excol]
    valid = X.notna().all(axis=1) & y.notna()
    y, X = y.loc[valid], _drop_unidentified(X.loc[valid])
    return y, X, [f"{k}_{n}" for k, n in BUCKETS], list(X.columns)


def _drop_unidentified(X: pd.DataFrame) -> pd.DataFrame:
    """Drop all-zero columns, then any that are collinear with earlier ones."""
    X = X.loc[:, (X != 0).any()]
    if len(X) < X.shape[1]:
        return X  # too short to fit; run_regression raises
    scaled = X.to_numpy() / np.linalg.norm(X.to_numpy(), axis=0)
    r = np.linalg.qr(scaled, mode="r")
    return X.loc[:, np.abs(np.diag(r)) > 1e-8]


def fit_hac(y: pd.Series, X: pd.DataFrame, lags: int = 5) -> sm.regression.linear_model.RegressionResultsWrapper:
    """OLS with Newey-West HAC covariance."""
    model = sm.OLS(y, X)
    return model.fit(cov_type="HAC", cov_kwds={"maxlags": lags})


# ---- Pairwise Wald + Romano-Wolf ----------------------------------------

def _contrast(X_cols: list[str], coef: str, a: str, b: str) -> np.ndarray | None:
    """Row vector for coef_a − coef_b, or None if either side isn't in X."""
    ca, cb = f"{coef}__{a}", f"{coef}__{b}"
    if ca not in X_cols or cb not in X_cols:
        return None
    r = np.zeros(len(X_cols))
    r[X_cols.index(ca)] = 1.0
    r[X_cols.index(cb)] = -1.0
    return r


def pairwise_wald(res, X_cols: list[str], bucket_names: list[str], coefs: pd.DataFrame) -> pd.DataFrame:
    """All C(4,2) pairwise Wald tests for each of the 5 coefficient families.

    Returns a long DataFrame with columns
    [coef, bucket_a, bucket_b, diff, se_diff, t_stat, p_value, testable].
    ``testable`` needs both sides reliable in ``coefs``; otherwise p is NaN.
    """
    beta = res.params.to_numpy()
    cov = res.cov_params().to_numpy()
    reliable = coefs.set_index(["coef", "bucket"])["reliable"]
    rows = []
    for coef in INTERACTION_VARS:
        for a, b in combinations(bucket_names, 2):
            diff = se = t_stat = np.nan
            r = _contrast(X_cols, coef, a, b)
            if r is not None:
                diff = float(r @ beta)
                var = float(r @ cov @ r)
                if var > 0:
                    se = var ** 0.5
                    t_stat = diff / se
            testable = bool(reliable[coef, a] and reliable[coef, b] and np.isfinite(t_stat))
            rows.append({
                "coef": coef,
                "bucket_a": a,
                "bucket_b": b,
                "diff": diff,
                "se_diff": se,
                "t_stat": t_stat,
                "p_value": 2 * norm.sf(abs(t_stat)) if testable else np.nan,
                "testable": testable,
            })
    return pd.DataFrame(rows)


def bootstrap_t(X: np.ndarray, resid: np.ndarray, R: np.ndarray, est: np.ndarray, lags: int = 5, block_len: int = 10,
                B: int = 1000, seed: int = 7) -> np.ndarray:
    """|t| of each contrast (rows of R) in B block wild bootstrap samples, shape (K, B).

    X is held fixed. For each contrast the null (R β = 0) is imposed: residuals
    come from the fit restricted to it. ``est`` is R β̂. Each contiguous block of
    residuals gets one Rademacher sign, with a random block offset per
    replication; the model is refit and the contrast divided by its own HAC SE.
    All contrasts share the same draws.

    Unrestricted residuals are close to zero on high-leverage days, which makes
    p-values far too small when one or two events carry a coefficient.
    """
    rng = np.random.default_rng(seed)
    n = len(resid)
    P = np.linalg.pinv(X)              # (k, n); β̂ = P y
    Z = P.T @ R.T                      # (n, K); R β̂ = Z' y
    ZZ = [Z[l:] * Z[:n - l] for l in range(lags + 1)]
    # Restricted residuals, one column per contrast.
    E0 = resid[:, None] + Z * (est / (Z * Z).sum(axis=0))
    row = np.arange(n)[:, None]
    out = []
    for lo in range(0, B, 250):        # chunks keep memory small
        b = min(250, B - lo)
        signs = rng.choice([-1.0, 1.0], size=(n // block_len + 2, b))
        block = (row + rng.integers(block_len, size=b)) // block_len
        w = np.take_along_axis(signs, block, axis=0)
        t = np.empty((Z.shape[1], b))
        for k in range(Z.shape[1]):
            e = E0[:, [k]] * w
            u = e - X @ (P @ e)        # refitted residuals
            # Bartlett HAC variance of Σ_t z_t u_t
            var = ZZ[0][:, k] @ (u * u)
            for l in range(1, lags + 1):
                var += 2 * (1 - l / (lags + 1)) * (ZZ[l][:, k] @ (u[l:] * u[:n - l]))
            t[k] = np.abs(Z[:, k] @ e) / np.sqrt(var)
        out.append(t)
    return np.concatenate(out, axis=1)


def romano_wolf(t_stats: np.ndarray, boot_t: np.ndarray) -> np.ndarray:
    """Romano-Wolf stepdown adjusted p-values for one family of contrasts.

    ``boot_t`` is the (K, B) output of ``bootstrap_t``. Hypotheses are taken in
    order of descending |t|; each is compared with the max bootstrap |t| over
    those not yet stepped past, and p-values are kept non-decreasing.

    See Romano & Wolf (2005) "Stepwise Multiple Testing as Formalized Data Snooping".
    """
    abs_t = np.abs(t_stats)
    B = boot_t.shape[1]
    order = np.argsort(-abs_t)         # descending |t|
    q = np.empty(len(abs_t))
    prev_q = 0.0
    for rank, idx in enumerate(order):
        max_t = boot_t[order[rank:]].max(axis=0)
        p = (1 + np.sum(max_t >= abs_t[idx])) / (B + 1)
        q[idx] = prev_q = max(p, prev_q)
    return q


def adjust_pairwise_rw(res, pairs: pd.DataFrame, X_cols: list[str], lags: int = 5, block_len: int = 10,
                       B: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Add Romano-Wolf q-values for the testable contrasts.

    ``rw_qvalue`` controls FWER within a coefficient family, ``rw_qvalue_all``
    across every testable contrast of the stock.
    """
    out = pairs.copy()
    out["rw_qvalue"] = np.nan
    out["rw_qvalue_all"] = np.nan
    test = out[out["testable"]]
    if test.empty:
        return out

    R = np.array([_contrast(X_cols, c, a, b) for c, a, b in
                  test[["coef", "bucket_a", "bucket_b"]].itertuples(index=False)])
    t = test["t_stat"].to_numpy()
    boot_t = bootstrap_t(res.model.exog, np.asarray(res.resid), R, R @ np.asarray(res.params), lags=lags,
                         block_len=block_len, B=B, seed=seed)

    out.loc[test.index, "rw_qvalue_all"] = romano_wolf(t, boot_t)
    for coef in test["coef"].unique():
        fam = (test["coef"] == coef).to_numpy()
        out.loc[test.index[fam], "rw_qvalue"] = romano_wolf(t[fam], boot_t[fam])
    return out


# ---- Coefficient table & bucket sample sizes ----------------------------

def coefficient_table(res, bucket_names: list[str], bucket_n: pd.DataFrame,
                      min_events: int = MIN_EVENTS) -> pd.DataFrame:
    """Long table of (coef_family, bucket, estimate, se, t, p, n_events, reliable).

    ``n_events`` is the number of event days behind θ_FOMC / θ_SUE and the
    number of bucket days for the other families. Coefficients not in the
    design get NaN estimates.
    """
    counts = bucket_n.set_index("bucket")
    rows = []
    for coef in INTERACTION_VARS:
        for b in bucket_names:
            col = f"{coef}__{b}"
            fitted = col in res.params.index
            n_events = int(counts.loc[b, EVENT_COUNTS.get(coef, "n")])
            enough = counts.loc[b, "n"] >= MIN_BUCKET_DAYS
            if coef in EVENT_COUNTS:
                enough = enough and n_events >= min_events
            rows.append({
                "coef": coef,
                "bucket": b,
                "estimate": float(res.params[col]) if fitted else np.nan,
                "se": float(res.bse[col]) if fitted else np.nan,
                "t": float(res.tvalues[col]) if fitted else np.nan,
                "p": float(res.pvalues[col]) if fitted else np.nan,
                "n_events": n_events,
                "reliable": bool(fitted and enough),
            })
    return pd.DataFrame(rows)


def bucket_counts(panel: pd.DataFrame, state_col: str = "news_state") -> pd.DataFrame:
    """Count days and event days in each bucket — flag those with n < MIN_BUCKET_DAYS.

    Counts every row given, so pass the estimation sample.
    """
    dummies = _bucket_dummies(panel, state_col).astype(bool)
    sue = panel["sue"].fillna(0.0) if "sue" in panel.columns else pd.Series(0.0, index=panel.index)
    rows = []
    for k, n in BUCKETS:
        mask = dummies[f"D_{k}_{n}"]
        n_obs = int(mask.sum())
        rows.append({
            "bucket": f"{k}_{n}",
            "n": n_obs,
            "underidentified": n_obs < MIN_BUCKET_DAYS,
            "n_earnings": int((sue[mask] != 0).sum()),
            "n_fomc_moves": int((panel.loc[mask, "mp_surprise"] != 0).sum()),
        })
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
                   rw_bootstrap: int = 1000, seed: int = 7, state_col: str = "news_state",
                   block_len: int = 10, min_events: int = MIN_EVENTS) -> RegressionResult:
    panel = _with_news_regressor(panel, state_col)
    y, X, bucket_names, X_cols = build_design(panel, ticker, state_col)
    if len(y) < len(X.columns) + 30:
        raise ValueError(f"Too few observations ({len(y)}) for spec with {len(X.columns)} regressors")
    res = fit_hac(y, X, lags=hac_lags)
    bucket_n = bucket_counts(panel.loc[y.index], state_col)
    coefs = coefficient_table(res, bucket_names, bucket_n, min_events=min_events)
    pairs = pairwise_wald(res, X_cols, bucket_names, coefs)
    pairs = adjust_pairwise_rw(res, pairs, X_cols, lags=hac_lags, block_len=block_len,
                               B=rw_bootstrap, seed=seed)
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
    print(f"=== pairwise Wald tests (top 10 of {out.pairs['testable'].sum()} testable by |t|, with RW q-values) ===")
    tested = out.pairs[out.pairs["testable"]].drop(columns="testable")
    top = tested.reindex(tested["t_stat"].abs().sort_values(ascending=False).index).head(10)
    print(top.round(4).to_string(index=False))

    coef_path = ROOT / "data" / "processed" / f"{ticker}_coefficients.parquet"
    pairs_path = ROOT / "data" / "processed" / f"{ticker}_wald_pairs.parquet"
    out.coef_table.to_parquet(coef_path)
    out.pairs.to_parquet(pairs_path)
    print(f"\nwrote {coef_path}\nwrote {pairs_path}")
