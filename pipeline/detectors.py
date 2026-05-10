"""News-active period detectors (design doc §3.2).

Three independent detectors with different failure modes; ensemble via
2-of-3 voting + 5-day median smoother:

* **Detector A — Kalman time-varying β.**
  ``r_t = α + β_t · sent_innov_t + ε_t``,  ``β_{t+1} = β_t + η_t``.
  Active where the smoothed 95% credible interval on β_t excludes zero.
* **Detector B — Rolling Granger causality.**
  60-day window, lag-5 F-test. Active where p < 0.05.
* **Detector C — Bai-Perron multiple structural breaks.**
  ``ruptures.Pelt`` on the regression residuals. Active inside any
  segment where |β_seg| > 1.96 · SE(β_seg).

Each detector returns a boolean Series aligned to the panel index. ``ensemble``
combines them and applies the smoother.

All inputs to detectors must be backward-looking (lag-1 sent_innov is the
correct RHS — the assembler/loader passes ``sent_innov`` already aligned to
date *t*; use ``shift(1)`` if you want strict no-look-ahead).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Detector A — Kalman time-varying β
# ----------------------------------------------------------------------

class KalmanResult(NamedTuple):
    beta_smoothed: pd.Series
    beta_se: pd.Series
    active: pd.Series  # 95% CI excludes zero
    sigma_eta: float
    sigma_eps: float


def _kalman_tv_beta(y: np.ndarray, x: np.ndarray, sigma_eta: float, sigma_eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Forward Kalman + RTS smoother for r_t = β_t x_t + ε with β as random walk.

    Returns smoothed (β, P) where P is posterior variance.
    """
    n = len(y)
    beta_pred = np.zeros(n)
    P_pred = np.zeros(n)
    beta_filt = np.zeros(n)
    P_filt = np.zeros(n)

    # Diffuse prior
    beta_filt[0] = 0.0
    P_filt[0] = 1e6

    for t in range(1, n):
        beta_pred[t] = beta_filt[t - 1]
        P_pred[t] = P_filt[t - 1] + sigma_eta ** 2
        S = (x[t] ** 2) * P_pred[t] + sigma_eps ** 2
        if S <= 0 or np.isnan(S):
            beta_filt[t] = beta_pred[t]
            P_filt[t] = P_pred[t]
            continue
        K = P_pred[t] * x[t] / S
        innov = y[t] - x[t] * beta_pred[t]
        beta_filt[t] = beta_pred[t] + K * innov
        P_filt[t] = (1 - K * x[t]) * P_pred[t]

    # RTS smoother
    beta_smooth = beta_filt.copy()
    P_smooth = P_filt.copy()
    for t in range(n - 2, -1, -1):
        if P_pred[t + 1] <= 0 or np.isnan(P_pred[t + 1]):
            continue
        C = P_filt[t] / P_pred[t + 1]
        beta_smooth[t] = beta_filt[t] + C * (beta_smooth[t + 1] - beta_pred[t + 1])
        P_smooth[t] = P_filt[t] + (C ** 2) * (P_smooth[t + 1] - P_pred[t + 1])

    return beta_smooth, P_smooth


def _kalman_loglik(params: np.ndarray, y: np.ndarray, x: np.ndarray) -> float:
    sigma_eta = max(np.exp(params[0]), 1e-8)
    sigma_eps = max(np.exp(params[1]), 1e-8)
    n = len(y)
    beta_pred = 0.0
    P_pred = 1e6
    ll = 0.0
    for t in range(1, n):
        S = (x[t] ** 2) * P_pred + sigma_eps ** 2
        if S <= 0:
            return 1e10
        innov = y[t] - x[t] * beta_pred
        ll += -0.5 * (np.log(2 * np.pi * S) + innov ** 2 / S)
        K = P_pred * x[t] / S
        beta_filt = beta_pred + K * innov
        P_filt = (1 - K * x[t]) * P_pred
        beta_pred = beta_filt
        P_pred = P_filt + sigma_eta ** 2
    return -ll


def detector_kalman(returns: pd.Series, sent_innov: pd.Series, fit_mle: bool = True) -> KalmanResult:
    """Return KalmanResult with active mask where 95% CI on β_t excludes zero."""
    df = pd.concat([returns.rename("y"), sent_innov.rename("x")], axis=1).dropna()
    y = df["y"].to_numpy()
    x = df["x"].to_numpy()

    if fit_mle and len(y) > 50:
        from scipy.optimize import minimize

        res = minimize(
            _kalman_loglik,
            x0=np.array([np.log(1e-3), np.log(np.std(y) or 1e-3)]),
            args=(y, x),
            method="Nelder-Mead",
            options={"maxiter": 200, "xatol": 1e-3, "fatol": 1e-3},
        )
        sigma_eta = float(np.exp(res.x[0]))
        sigma_eps = float(np.exp(res.x[1]))
    else:
        sigma_eta = 1e-3
        sigma_eps = float(np.std(y) or 1e-3)

    beta_smooth, P_smooth = _kalman_tv_beta(y, x, sigma_eta, sigma_eps)
    se = np.sqrt(np.maximum(P_smooth, 0))
    z_low = beta_smooth - 1.96 * se
    z_high = beta_smooth + 1.96 * se
    active = (z_low > 0) | (z_high < 0)

    full_idx = returns.index
    beta_s = pd.Series(np.nan, index=full_idx)
    se_s = pd.Series(np.nan, index=full_idx)
    act_s = pd.Series(False, index=full_idx)
    beta_s.loc[df.index] = beta_smooth
    se_s.loc[df.index] = se
    act_s.loc[df.index] = active
    return KalmanResult(beta_smoothed=beta_s, beta_se=se_s, active=act_s,
                        sigma_eta=sigma_eta, sigma_eps=sigma_eps)


# ----------------------------------------------------------------------
# Detector B — Rolling Granger causality
# ----------------------------------------------------------------------

def detector_granger(returns: pd.Series, sent_innov: pd.Series,
                     window: int = 60, lags: int = 5, alpha: float = 0.05) -> pd.Series:
    """For each window centered at t, F-test on lagged sent_innov coefficients.

    Active = window-centered p-value < alpha.
    Implemented as a manual restricted/unrestricted OLS comparison to avoid
    the per-window overhead of statsmodels.tsa.stattools.grangercausalitytests.
    """
    df = pd.concat([returns.rename("y"), sent_innov.rename("x")], axis=1).dropna()
    y = df["y"].to_numpy()
    x = df["x"].to_numpy()
    n = len(y)
    pvals = np.full(n, np.nan)

    half = window // 2
    for c in range(half + lags, n - half):
        lo, hi = c - half, c + half
        ywin = y[lo:hi]
        xwin = x[lo:hi]
        m = len(ywin)
        if m < 4 * lags + 2:
            continue
        Y = ywin[lags:]
        X_unr = np.ones((m - lags, 1 + 2 * lags))
        for k in range(1, lags + 1):
            X_unr[:, k] = ywin[lags - k:m - k]
            X_unr[:, lags + k] = xwin[lags - k:m - k]
        X_res = X_unr[:, :1 + lags]

        try:
            beta_unr, *_ = np.linalg.lstsq(X_unr, Y, rcond=None)
            beta_res, *_ = np.linalg.lstsq(X_res, Y, rcond=None)
        except np.linalg.LinAlgError:
            continue
        rss_unr = float(((Y - X_unr @ beta_unr) ** 2).sum())
        rss_res = float(((Y - X_res @ beta_res) ** 2).sum())
        df_num = lags
        df_den = (m - lags) - X_unr.shape[1]
        if df_den <= 0 or rss_unr <= 0:
            continue
        F = ((rss_res - rss_unr) / df_num) / (rss_unr / df_den)
        # F → p via scipy
        try:
            from scipy.stats import f as f_dist
            pvals[c] = float(1 - f_dist.cdf(F, df_num, df_den))
        except Exception:
            continue

    full_idx = returns.index
    p_series = pd.Series(np.nan, index=full_idx)
    p_series.loc[df.index] = pvals
    active = (p_series < alpha).fillna(False)
    active.attrs["pvalues"] = p_series  # for diagnostics
    return active


# ----------------------------------------------------------------------
# Detector C — Bai-Perron-style multiple structural breaks
# ----------------------------------------------------------------------

def detector_bai_perron(returns: pd.Series, sent_innov: pd.Series,
                        penalty: float | None = None,
                        min_size: int = 60) -> pd.Series:
    """Find breakpoints in the r_t = α + β · sent_innov_t residual signal,
    then flag days inside segments where |β_seg| > 1.96 · SE(β_seg)."""
    import ruptures as rpt
    from scipy import stats as sst

    df = pd.concat([returns.rename("y"), sent_innov.rename("x")], axis=1).dropna()
    if len(df) < 3 * min_size:
        return pd.Series(False, index=returns.index)

    y = df["y"].to_numpy()
    x = df["x"].to_numpy()

    if penalty is None:
        penalty = float(np.log(len(y)) * np.var(y))  # BIC-like

    algo = rpt.Pelt(model="rbf", min_size=min_size).fit(np.c_[y, x])
    bkps = algo.predict(pen=penalty)

    active = np.zeros(len(y), dtype=bool)
    starts = [0] + bkps[:-1]
    for s, e in zip(starts, bkps):
        if e - s < min_size:
            continue
        ys, xs = y[s:e], x[s:e]
        X = np.column_stack([np.ones(len(xs)), xs])
        try:
            beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
            resid = ys - X @ beta
            sigma2 = (resid ** 2).sum() / max(len(ys) - 2, 1)
            cov = sigma2 * np.linalg.inv(X.T @ X)
            se_b = float(np.sqrt(cov[1, 1]))
        except (np.linalg.LinAlgError, ValueError):
            continue
        if se_b <= 0:
            continue
        t_stat = beta[1] / se_b
        if abs(t_stat) > sst.norm.ppf(0.975):
            active[s:e] = True

    full_idx = returns.index
    s = pd.Series(False, index=full_idx)
    s.loc[df.index] = active
    return s


# ----------------------------------------------------------------------
# Ensemble
# ----------------------------------------------------------------------

@dataclass
class DetectorBundle:
    a: pd.Series
    b: pd.Series
    c: pd.Series
    raw: pd.Series        # 2-of-3 vote, unsmoothed
    news_state: pd.Series  # smoothed 5-day median


def ensemble(a: pd.Series, b: pd.Series, c: pd.Series, smooth_window: int = 5) -> DetectorBundle:
    a = a.astype(int).fillna(0)
    b = b.astype(int).fillna(0)
    c = c.astype(int).fillna(0)
    votes = a + b + c
    raw = (votes >= 2).astype(bool)
    if smooth_window and smooth_window > 1:
        sm = raw.rolling(smooth_window, center=True, min_periods=1).median().fillna(0).astype(bool)
    else:
        sm = raw
    sm.name = "news_state"
    return DetectorBundle(a=a.astype(bool), b=b.astype(bool), c=c.astype(bool),
                          raw=raw.rename("news_state_raw"), news_state=sm)


def run_all(returns: pd.Series, sent_innov: pd.Series,
            granger_window: int = 60, granger_lags: int = 5,
            bp_min_size: int = 60, smooth_window: int = 5) -> DetectorBundle:
    print("[detectors] Kalman …")
    A = detector_kalman(returns, sent_innov)
    print(f"[detectors]   σ_η={A.sigma_eta:.4g}  σ_ε={A.sigma_eps:.4g}  active={A.active.sum()}")
    print("[detectors] Granger …")
    B = detector_granger(returns, sent_innov, window=granger_window, lags=granger_lags)
    print(f"[detectors]   active={B.sum()}")
    print("[detectors] Bai-Perron …")
    C = detector_bai_perron(returns, sent_innov, min_size=bp_min_size)
    print(f"[detectors]   active={C.sum()}")
    bundle = ensemble(A.active, B, C, smooth_window=smooth_window)
    print(f"[detectors] ensemble active (raw)={bundle.raw.sum()}  smoothed={bundle.news_state.sum()}")
    return bundle


if __name__ == "__main__":
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    ticker = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").upper()
    panel = pd.read_parquet(ROOT / "data" / "processed" / f"{ticker}_panel_with_news.parquet")
    rcol = f"ret_{ticker.lower()}"
    bundle = run_all(panel[rcol], panel["sent_innov"])
    out = panel.join(bundle.news_state).join(
        bundle.a.rename("det_kalman").astype(int)
    ).join(
        bundle.b.rename("det_granger").astype(int)
    ).join(
        bundle.c.rename("det_bai_perron").astype(int)
    )
    out_path = ROOT / "data" / "processed" / f"{ticker}_panel_full.parquet"
    out.to_parquet(out_path)
    print(f"[detectors] wrote {out_path}")
