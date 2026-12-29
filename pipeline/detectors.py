"""News-active period detectors (design doc §3.2).

Three independent detectors with different failure modes; ensemble via
2-of-3 voting + 5-day median smoother:

* **Detector A — Kalman time-varying β.**
  ``r_t = α + β_t · sent_innov_t + ε_t``,  ``β_{t+1} = β_t + η_t``.
  Active where the smoothed 95% credible interval on β_t excludes zero.
* **Detector B — Rolling Granger causality.**
  60-day window, lag-5 F-test. Active where p < 0.05.
* **Detector C — Bai-Perron multiple structural breaks.**
  Exact least-squares segmentation of the return–news regression with a BIC
  penalty. Active inside any segment where |β_seg| > 1.96 · SE(β_seg).

Each detector returns a boolean Series aligned to the panel index. ``ensemble``
combines them and applies the smoother.

Two versions of the news state:

* ``run_all`` — **full-sample**. The Kalman estimate is smoothed, the Granger
  window and the median smoother are centred, and breaks are found on the whole
  sample, so the label for day *t* uses data from after *t* and from *t* itself.
  Descriptive only: because the label is chosen where the return–news slope is
  significant, a larger θ_news in the active state is partly built in.
* ``run_one_sided`` — **real-time**. The label for day *t* uses only days before
  *t*. This is the version that can test H4.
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


def _fit_kalman_variances(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """ML estimates of (σ_η, σ_ε) by a grid search over the signal-to-noise ratio.

    σ_ε is concentrated out, so the likelihood has one free parameter. It is
    often nearly flat, where a local optimiser depends on its starting point.
    """
    grid = np.concatenate([[0.0], np.logspace(-10, 0, 81)])  # share of x·β_t moves per day
    q = grid / max(float(np.var(x)), 1e-300)
    beta, P = np.zeros(len(q)), np.full(len(q), 1e8)
    sum_log, sum_sq, m = np.zeros(len(q)), np.zeros(len(q)), 0
    for yt, xt in zip(y, x):
        if xt == 0.0:
            P = P + q
            continue
        S = xt * xt * P + 1.0
        v = yt - xt * beta
        if m > 0:  # the first informative day only pins down the diffuse prior
            sum_log += np.log(S)
            sum_sq += v * v / S
        m += 1
        K = P * xt / S
        beta = beta + K * v
        P = P / S + q
    if m < 3:
        return 0.0, float(np.std(y) or 1e-3)
    s2 = sum_sq / (m - 1)
    best = int(np.argmin((m - 1) * np.log(s2) + sum_log))
    return float(np.sqrt(q[best] * s2[best])), float(np.sqrt(s2[best]))


def detector_kalman(returns: pd.Series, sent_innov: pd.Series, fit_mle: bool = True) -> KalmanResult:
    """Return KalmanResult with active mask where 95% CI on β_t excludes zero."""
    df = pd.concat([returns.rename("y"), sent_innov.rename("x")], axis=1).dropna()
    y = df["y"].to_numpy()
    x = df["x"].to_numpy()

    if fit_mle and len(y) > 50:
        sigma_eta, sigma_eps = _fit_kalman_variances(y, x)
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
    if window < 4 * lags + 2:
        raise ValueError(f"Granger window {window} is too short for {lags} lags; need at least {4 * lags + 2}")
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

def _segment_breaks(y: np.ndarray, x: np.ndarray, penalty: float, min_size: int) -> list[int]:
    """Segment ends minimising Σ RSS(r = α + β·x per segment) + penalty per segment.

    Exact dynamic programme; cumulative sums give every segment's RSS in O(1).
    """
    n = len(y)
    c = np.zeros((6, n + 1))
    c[:, 1:] = np.cumsum([np.ones(n), x, y, x * x, x * y, y * y], axis=1)
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    prev = np.zeros(n + 1, dtype=int)
    for e in range(min_size, n + 1):
        starts = np.arange(0, e - min_size + 1)
        m, sx, sy, sxx, sxy, syy = c[:, e, None] - c[:, starts]
        vx = sxx - sx * sx / m
        cxy = sxy - sx * sy / m
        rss = syy - sy * sy / m - np.divide(cxy * cxy, vx, out=np.zeros_like(vx), where=vx > 1e-18)
        total = best[starts] + rss + penalty
        k = int(np.argmin(total))
        best[e], prev[e] = total[k], starts[k]
    ends, e = [], n
    while e > 0:
        ends.append(e)
        e = int(prev[e])
    return ends[::-1]


def detector_bai_perron(returns: pd.Series, sent_innov: pd.Series,
                        penalty: float | None = None,
                        min_size: int = 60) -> pd.Series:
    """Find breaks in the regression r_t = α + β · sent_innov_t, then flag days
    inside segments where |β_seg| > 1.96 · SE(β_seg).

    Default penalty is BIC: 3 parameters per segment (α, β, break date) times
    log(n) times the residual variance of the no-break regression.
    """
    df = pd.concat([returns.rename("y"), sent_innov.rename("x")], axis=1).dropna()
    out = pd.Series(False, index=returns.index)
    n = len(df)
    if n < 3 * min_size:
        return out

    y, x = df["y"].to_numpy(), df["x"].to_numpy()

    def ols(ys: np.ndarray, xs: np.ndarray) -> tuple[float, float, float]:
        dx = xs - xs.mean()
        sxx = float(dx @ dx)
        if sxx <= 1e-18:
            return 0.0, np.inf, float(np.var(ys))
        b = float(dx @ ys) / sxx
        s2 = float(((ys - ys.mean() - b * dx) ** 2).sum()) / (len(ys) - 2)
        return b, float(np.sqrt(s2 / sxx)), s2

    if penalty is None:
        penalty = 3.0 * float(np.log(n)) * ols(y, x)[2]

    active = np.zeros(n, dtype=bool)
    lo = 0
    for hi in _segment_breaks(y, x, penalty, min_size):
        b, se, _ = ols(y[lo:hi], x[lo:hi])
        active[lo:hi] = abs(b) > 1.96 * se
        lo = hi
    out.loc[df.index] = active
    return out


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
    eligible: pd.Series | None = None  # days on which a label is defined


def ensemble(a: pd.Series, b: pd.Series, c: pd.Series, smooth_window: int = 5) -> DetectorBundle:
    a = a.astype(int).fillna(0)
    b = b.astype(int).fillna(0)
    c = c.astype(int).fillna(0)
    votes = a + b + c
    raw = (votes >= 2).astype(bool)
    if smooth_window and smooth_window > 1:
        sm = raw.rolling(smooth_window, center=True, min_periods=1).median() > 0.5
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
    bundle.eligible = returns.notna() & sent_innov.notna()
    bundle.news_state &= bundle.eligible
    print(f"[detectors] ensemble active (raw)={bundle.raw.sum()}  smoothed={bundle.news_state.sum()}")
    return bundle


# ----------------------------------------------------------------------
# One-sided (real-time) detectors
# ----------------------------------------------------------------------

ONE_SIDED_BURN_IN = 252   # days of history required before the first label
KALMAN_REFIT = 252        # re-estimate variances once a year
BP_REFIT = 21             # re-estimate breaks once a month
BP_LOOKBACK = 756         # trailing window for the break search


def _kalman_one_sided(y: np.ndarray, x: np.ndarray, burn_in: int, refit: int) -> np.ndarray:
    """Active at t if the 95% interval of the one-step-ahead β_t|t-1 excludes zero."""
    n = len(y)
    active = np.zeros(n, dtype=bool)
    for lo in range(burn_in, n, refit):
        s_eta, s_eps = _fit_kalman_variances(y[:lo], x[:lo])
        hi = min(lo + refit, n)
        beta, P = 0.0, 1e6
        for t in range(hi):
            P_pred = P + s_eta ** 2
            if t >= lo:
                active[t] = abs(beta) > 1.96 * np.sqrt(P_pred)
            S = x[t] ** 2 * P_pred + s_eps ** 2
            K = P_pred * x[t] / S
            beta += K * (y[t] - x[t] * beta)
            P = (1 - K * x[t]) * P_pred
    return active


def _granger_one_sided(returns: pd.Series, sent_innov: pd.Series, window: int, lags: int) -> np.ndarray:
    """The centred test at c covers [c-half, c+half); relabel it to day c+half."""
    centred = detector_granger(returns, sent_innov, window=window, lags=lags).to_numpy()
    half = window // 2
    out = np.zeros(len(centred), dtype=bool)
    out[half:] = centred[:len(centred) - half]
    return out


def _bai_perron_one_sided(returns: pd.Series, sent_innov: pd.Series, burn_in: int,
                          refit: int, lookback: int, min_size: int) -> np.ndarray:
    """Label the next ``refit`` days with the state of the latest segment so far."""
    n = len(returns)
    active = np.zeros(n, dtype=bool)
    for lo in range(burn_in, n, refit):
        past = slice(max(0, lo - lookback), lo)
        seg = detector_bai_perron(returns.iloc[past], sent_innov.iloc[past], min_size=min_size)
        active[lo:lo + refit] = bool(seg.iloc[-1])
    return active


def run_one_sided(returns: pd.Series, sent_innov: pd.Series,
                  granger_window: int = 60, granger_lags: int = 5,
                  bp_min_size: int = 60, smooth_window: int = 5,
                  burn_in: int = ONE_SIDED_BURN_IN) -> DetectorBundle:
    """Real-time ensemble. Labels are only defined where ``bundle.eligible`` is True.

    Pass ``sent_innov_rt``: the full-sample innovation carries later data in its
    AR coefficients, and the detectors amplify even small differences.
    """
    if 3 * bp_min_size > burn_in:
        raise ValueError(f"bp_min_size={bp_min_size} needs {3 * bp_min_size} days of history; burn-in is {burn_in}")
    df = pd.concat([returns.rename("y"), sent_innov.rename("x")], axis=1).dropna()
    y, x = df["y"], df["x"]
    if len(df) <= burn_in:
        raise ValueError(f"need more than {burn_in} days with news data, got {len(df)}")

    def full(arr: np.ndarray) -> pd.Series:
        return pd.Series(arr, index=df.index).reindex(returns.index, fill_value=False)

    a = _kalman_one_sided(y.to_numpy(), x.to_numpy(), burn_in, KALMAN_REFIT)
    b = _granger_one_sided(y, x, granger_window, granger_lags)
    c = _bai_perron_one_sided(y, x, burn_in, BP_REFIT, BP_LOOKBACK, bp_min_size)
    raw = pd.Series((a.astype(int) + b + c) >= 2, index=df.index)
    state = raw.rolling(smooth_window, min_periods=1).median() > 0.5  # trailing
    eligible = np.arange(len(df)) >= burn_in
    return DetectorBundle(a=full(a), b=full(b), c=full(c),
                          raw=full(raw.to_numpy()).rename("news_state_raw"),
                          news_state=full(state.to_numpy() & eligible).rename("news_state"),
                          eligible=full(eligible))


def attach_news_states(panel: pd.DataFrame, ret_col: str, **kwargs) -> pd.DataFrame:
    """Add both news states. ``*_rt`` columns are the one-sided version, built on ``sent_innov_rt``."""
    out = panel.copy()
    for suffix, runner in (("", run_all), ("_rt", run_one_sided)):
        b = runner(panel[ret_col], panel[f"sent_innov{suffix}"], **kwargs)
        out[f"news_state{suffix}"] = b.news_state.astype(bool)
        out[f"news_eligible{suffix}"] = b.eligible.astype(bool)
        out[f"det_kalman{suffix}"] = b.a.astype(int)
        out[f"det_granger{suffix}"] = b.b.astype(int)
        out[f"det_bai_perron{suffix}"] = b.c.astype(int)
    return out


if __name__ == "__main__":
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    ticker = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").upper()
    panel = pd.read_parquet(ROOT / "data" / "processed" / f"{ticker}_panel_with_news.parquet")
    rcol = f"ret_{ticker.lower()}"
    out = attach_news_states(panel, rcol)
    out_path = ROOT / "data" / "processed" / f"{ticker}_panel_full.parquet"
    out.to_parquet(out_path)
    print(f"[detectors] wrote {out_path}")
