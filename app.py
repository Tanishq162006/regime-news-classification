"""Streamlit single-stock explorer (design doc §9 Step 7).

Run:
    streamlit run app.py

Sidebar:
    ticker, start/end, regime params (DMA window, drawdown threshold),
    detector params (Granger window, BP min-segment, smoother window),
    news source (csv real corpus / empty).

Main panel (six sections):
    1. Price chart with bull/bear shading + news-active windows
    2. Time-varying β_news with 95% CI + active-window flags
    3. 4-bucket coefficient heatmap (5 panels: α, β_mkt, θ_FOMC, θ_SUE, θ_news)
    4. Pairwise Wald test table + Romano-Wolf q-values
    5. Detector validation summary
    6. Per-bucket sample sizes (warns if any < 100)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent

from pipeline.assemble import assemble_panel
from pipeline.regime import RegimeParams, attach_regime
from pipeline.features import attach_news_features, build_news_features, build_features_from_timeline
from pipeline.detectors import detector_kalman, detector_granger, detector_bai_perron, ensemble
from pipeline.regression import run_regression, BUCKETS
from pipeline.validation import validate_all

st.set_page_config(page_title="Regime × News-State Explorer", layout="wide")
sns.set_theme(style="whitegrid", context="notebook")


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------

st.sidebar.title("Configuration")
ticker = st.sidebar.text_input("Ticker", value="AAPL").upper()

col1, col2 = st.sidebar.columns(2)
start = col1.date_input("Start", value=pd.Timestamp("2010-01-01")).isoformat()
end = col2.date_input("End", value=pd.Timestamp("2025-12-31")).isoformat()

st.sidebar.subheader("Regime")
ma_window = st.sidebar.slider("DMA window", 50, 400, 200, step=10)
drawdown = st.sidebar.slider("Drawdown threshold (enter bear)", 0.05, 0.30, 0.15, step=0.01)
recovery = st.sidebar.slider("Recovery threshold (exit bear)", 0.05, 0.40, 0.20, step=0.01)

st.sidebar.subheader("Detectors")
granger_window = st.sidebar.slider("Granger window (days)", 30, 180, 60, step=10)
granger_lags = st.sidebar.slider("Granger lags", 1, 10, 5)
bp_min = st.sidebar.slider("Bai-Perron min segment", 30, 240, 60, step=10)
smooth = st.sidebar.slider("Ensemble smoother window", 1, 21, 5, step=2)

st.sidebar.subheader("News source")
news_source = st.sidebar.selectbox(
    "News source", ["gdelt_timeline", "csv", "empty"], index=0,
    help="gdelt_timeline = pre-aggregated daily V2Tone (default, fast); "
         "csv = article-level CSV/Parquet with FinBERT scoring; "
         "empty = no news (Phase 1 only)."
)
news_csv_path = None
if news_source == "csv":
    news_csv_path = st.sidebar.text_input(
        "CSV / Parquet path",
        value="data/raw/news_AAPL.parquet",
        help="Path to your news corpus. See README for free sources."
    )

run = st.sidebar.button("Recompute", type="primary")


# ----------------------------------------------------------------------
# Cached pipeline
# ----------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_panel(ticker: str, start: str, end: str) -> pd.DataFrame:
    panel_path = ROOT / "data" / "processed" / f"{ticker}_panel.parquet"
    if not panel_path.exists():
        assemble_panel(ticker, start, end, news_source="empty")
    return pd.read_parquet(panel_path)


@st.cache_data(show_spinner=False)
def _load_news_panel(ticker: str, news_source: str, news_csv: str | None) -> pd.DataFrame:
    """Score news, aggregate daily features, return base panel + features."""
    base = _load_panel(ticker, start, end)
    if news_source == "gdelt_timeline":
        timeline_path = ROOT / "data" / "raw" / f"news_{ticker}_timeline.parquet"
        if not timeline_path.exists():
            from pipeline.news_loaders.gdelt_timeline import GdeltTimelineLoader
            timeline = GdeltTimelineLoader().load(ticker, start, end)
            timeline.to_parquet(timeline_path, index=False)
        else:
            timeline = pd.read_parquet(timeline_path)
        bundle = build_features_from_timeline(timeline)
    elif news_source == "csv" and news_csv:
        from pipeline.news import CsvNewsLoader
        news = CsvNewsLoader(path=news_csv).load(ticker, start, end)
        bundle = build_news_features(news, use_finbert=True)
    else:
        news = pd.DataFrame(columns=["date", "ticker", "headline", "body", "source"])
        bundle = build_news_features(news, use_finbert=True)

    enriched = attach_news_features(base, bundle.daily)
    enriched.attrs["sentiment_method"] = bundle.method
    return enriched


@st.cache_data(show_spinner=False)
def _attach_state(_panel: pd.DataFrame, ma: int, dd: float, rec: float,
                  g_win: int, g_lags: int, bp: int, smo: int) -> tuple[pd.DataFrame, dict]:
    p = attach_regime(_panel.copy(), RegimeParams(ma_window=ma, drawdown=dd, recovery=rec))
    rcol = f"ret_{ticker.lower()}"
    A = detector_kalman(p[rcol], p["sent_innov"])
    B = detector_granger(p[rcol], p["sent_innov"], window=g_win, lags=g_lags)
    C = detector_bai_perron(p[rcol], p["sent_innov"], min_size=bp)
    bundle = ensemble(A.active, B, C, smooth_window=smo)
    p["news_state"] = bundle.news_state.astype(bool)
    p["det_kalman"] = bundle.a.astype(int)
    p["det_granger"] = bundle.b.astype(int)
    p["det_bai_perron"] = bundle.c.astype(int)
    diag = {
        "kalman_sigma_eta": A.sigma_eta,
        "kalman_sigma_eps": A.sigma_eps,
        "kalman_active_n": int(bundle.a.sum()),
        "granger_active_n": int(bundle.b.sum()),
        "bp_active_n": int(bundle.c.sum()),
        "ensemble_active_n": int(bundle.news_state.sum()),
        "beta_smoothed": A.beta_smoothed,
        "beta_se": A.beta_se,
    }
    return p, diag


# ----------------------------------------------------------------------
# Main computation
# ----------------------------------------------------------------------

st.title(f"Regime × News-State Explorer — {ticker}")
st.caption("Single-stock conditional asset pricing per Tanishq Jain / DLQF research design v0.1")

with st.spinner("Loading panel + news features…"):
    base = _load_news_panel(ticker, news_source, news_csv_path)
    method = base.attrs.get("sentiment_method", "?")
st.caption(f"Sentiment scoring method: **{method}** — news source: **{news_source}**")

with st.spinner("Running regime + detectors…"):
    panel, diag = _attach_state(base, ma_window, drawdown, recovery,
                                granger_window, granger_lags, bp_min, smooth)

with st.spinner("Fitting 4-bucket regression…"):
    try:
        result = run_regression(panel, ticker, hac_lags=5, rw_bootstrap=500)
    except Exception as exc:
        st.error(f"Regression failed: {exc}")
        st.stop()


# ----------------------------------------------------------------------
# Section 1 — Price chart with overlays
# ----------------------------------------------------------------------

st.header("1 · Price + regime + news-active overlay")
fig, ax = plt.subplots(figsize=(13, 5.5))
close = panel[f"close_{ticker.lower()}"]
ax.plot(close.index, close, color="tab:blue", lw=0.9, label=f"{ticker} close")
ax.set_yscale("log")

state = panel["news_state"].astype(int)
trans = state.diff().fillna(state.iloc[0]).astype(int)
ns_starts = state.index[trans == 1]
ns_ends = state.index[trans == -1]
if len(ns_starts) > len(ns_ends):
    ns_ends = ns_ends.append(pd.DatetimeIndex([state.index[-1]]))
for s, e in zip(ns_starts, ns_ends):
    ax.axvspan(s, e, color="tab:orange", alpha=0.10)

bdiff = panel["is_bear"].astype(int).diff()
b_starts = panel.index[bdiff == 1]
b_ends = panel.index[bdiff == -1]
if len(b_starts) > len(b_ends):
    b_ends = b_ends.append(pd.DatetimeIndex([panel.index[-1]]))
for s, e in zip(b_starts, b_ends):
    ax.axvspan(s, e, color="tab:gray", alpha=0.18)

fomc = panel.index[panel["is_fomc"]]
earn = panel.index[panel["is_earnings"]]
ax.scatter(fomc, close.loc[fomc], marker="v", color="tab:purple", s=14, label="FOMC", zorder=5)
ax.scatter(earn, close.loc[earn], marker="o", color="tab:red", s=20, label="earnings", zorder=5)

handles, labels = ax.get_legend_handles_labels()
handles.append(mpatches.Patch(color="tab:orange", alpha=0.4, label="news-active"))
handles.append(mpatches.Patch(color="tab:gray", alpha=0.4, label="bear regime"))
ax.legend(handles=handles, loc="upper left")
ax.set_title(f"{ticker} — log-rebased")
st.pyplot(fig, clear_figure=True)


# ----------------------------------------------------------------------
# Section 2 — Time-varying β_news with CI
# ----------------------------------------------------------------------

st.header("2 · Kalman time-varying β (sent_innov → return)")
beta_s = diag["beta_smoothed"]
beta_se = diag["beta_se"]
ci_low = beta_s - 1.96 * beta_se
ci_high = beta_s + 1.96 * beta_se

fig, ax = plt.subplots(figsize=(13, 4.5))
ax.fill_between(beta_s.index, ci_low, ci_high, color="tab:blue", alpha=0.20, label="95% CI")
ax.plot(beta_s.index, beta_s, color="tab:blue", lw=1.0, label="β_t (smoothed)")
ax.axhline(0, color="black", lw=0.7)
ax.set_ylabel("β_news,t")
ax.set_title(f"σ_η = {diag['kalman_sigma_eta']:.4g}   σ_ε = {diag['kalman_sigma_eps']:.4g}")
ax.legend(loc="upper left")
st.pyplot(fig, clear_figure=True)


# ----------------------------------------------------------------------
# Section 3 — Coefficient heatmap
# ----------------------------------------------------------------------

st.header("3 · 4-bucket coefficients (HAC SE)")
bucket_order = [f"{k}_{n}" for k, n in BUCKETS]
coef_table = result.coef_table.copy()
coef_table["bucket"] = pd.Categorical(coef_table["bucket"], categories=bucket_order, ordered=True)

families = ["alpha", "beta_mkt", "theta_fomc", "theta_sue", "theta_news"]
fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), sharey=True)
for ax, fam in zip(axes, families):
    sub = coef_table[coef_table["coef"] == fam].sort_values("bucket")
    grid = sub.pivot(index="bucket", columns="coef", values="estimate")
    annot = sub.apply(lambda r: f"{r['estimate']:.3g}\n(t={r['t']:.1f})", axis=1).to_frame()
    annot.index = sub["bucket"]
    annot.columns = [fam]
    sns.heatmap(grid, annot=annot.values, fmt="", center=0, cmap="RdBu_r",
                cbar=False, linewidths=0.5, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(fam)
st.pyplot(fig, clear_figure=True)


# ----------------------------------------------------------------------
# Section 4 — Wald table with RW q-values
# ----------------------------------------------------------------------

st.header("4 · Pairwise Wald tests + Romano-Wolf q-values")
tab = result.pairs.copy()
tab["sig"] = tab["rw_qvalue"].map(lambda q: "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "")
tab = tab[["coef", "bucket_a", "bucket_b", "diff", "se_diff", "t_stat", "p_value", "rw_qvalue", "sig"]]
tab = tab.sort_values(["coef", "rw_qvalue"]).reset_index(drop=True)

st.dataframe(
    tab.style.format({
        "diff": "{:+.4g}", "se_diff": "{:.4g}", "t_stat": "{:+.2f}",
        "p_value": "{:.4f}", "rw_qvalue": "{:.4f}",
    }),
    height=420,
    use_container_width=True,
)
st.caption("`***` q < .001  `**` q < .01  `*` q < .05  (FWER controlled within each coefficient family)")


# ----------------------------------------------------------------------
# Section 5 — Validation
# ----------------------------------------------------------------------

st.header("5 · Detector validation")
with st.spinner("Running validation battery…"):
    try:
        report = validate_all(panel, panel["news_state"], ticker)
    except Exception as exc:
        st.warning(f"Validation skipped: {exc}")
        report = None

if report is not None:
    cols = st.columns(5)
    cols[0].metric("Earnings hit rate", f"{report.earnings_hit_rate:.0%}",
                   help=f"{report.earnings_hit_n}/{report.earnings_total_n} large-CAR earnings days flagged within ±2 trading days. Target ≥ 70%.")
    cols[1].metric("FOMC overlap", f"{report.fomc_overlap:.0%}", help="Fraction of FOMC days flagged news-active.")
    cols[2].metric("Placebo active", f"{report.placebo_active_frac:.1%}",
                   delta="should be ≈ 0%", delta_color="inverse")
    cols[3].metric("Train active", f"{report.train_active_frac:.0%}")
    cols[4].metric("Test active", f"{report.test_active_frac:.0%}")


# ----------------------------------------------------------------------
# Section 6 — Bucket sample sizes
# ----------------------------------------------------------------------

st.header("6 · Per-bucket sample sizes")
bn = result.bucket_n.copy()
fig, ax = plt.subplots(figsize=(8, 3))
colors = ["tab:red" if u else "tab:blue" for u in bn["underidentified"]]
ax.barh(bn["bucket"], bn["n"], color=colors, alpha=0.85)
for i, (n, u) in enumerate(zip(bn["n"], bn["underidentified"])):
    ax.text(n, i, f"  {n:,}" + ("  ⚠" if u else ""), va="center", fontsize=10)
ax.axvline(100, color="black", lw=0.8, ls="--")
ax.set_xlabel("trading days in bucket")
st.pyplot(fig, clear_figure=True)
if bn["underidentified"].any():
    bad = bn[bn["underidentified"]]["bucket"].tolist()
    st.warning(f"Under-identified buckets (n < 100): {', '.join(bad)} — coefficients in these cells are unreliable.")


# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------

st.divider()
st.caption(f"n_obs = {result.n_obs:,}   R² = {result.r2:.4f}   "
           f"detectors active: K={diag['kalman_active_n']}, G={diag['granger_active_n']}, "
           f"BP={diag['bp_active_n']}, ensemble={diag['ensemble_active_n']}")
