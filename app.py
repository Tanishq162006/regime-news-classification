"""Streamlit single-stock explorer (design doc §9 Step 7).

Run:
    streamlit run app.py

Sidebar:
    ticker, start/end, regime params (DMA window, drawdown threshold),
    detector params (Granger window, BP min-segment, smoother window),
    news source (GDELT timeline / csv real corpus / empty),
    news state (previous-day volume / same-day volume / detectors full-sample /
    detectors one-sided).

Main panel (six sections):
    1. Price chart with bull/bear shading + news-active windows
    2. Time-varying β_news with 95% CI (Kalman, one of the robustness detectors)
    3. 4-bucket coefficient heatmap (5 panels: α, β_mkt, θ_FOMC, θ_SUE, θ_news);
       cells resting on too few events are grey
    4. Pairwise Wald test table + Romano-Wolf q-values
    5. News-state validation summary
    6. Per-bucket sample sizes and event counts (warns if any < 100 days)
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

from pipeline.attention import attach_volume_state
from pipeline.regime import RegimeParams, attach_regime
from pipeline.features import RT_BURN_IN, attach_news_features, build_news_features, build_features_from_timeline
from pipeline.detectors import ONE_SIDED_BURN_IN, attach_news_states, detector_kalman
from pipeline.regression import run_regression, BUCKETS
from pipeline.validation import validate_all
from scripts.run_pipeline import load_panel, load_timeline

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

st.sidebar.subheader("Detectors (robustness)")
st.sidebar.caption("These affect only the two detector states, not the volume states.")
granger_lags = st.sidebar.slider("Granger lags", 1, 10, 5)
# The F-test needs at least 4·lags + 2 days; round up to the slider step.
granger_min = max(30, -(-(4 * granger_lags + 2) // 10) * 10)
granger_window = st.sidebar.slider("Granger window (days)", granger_min, 180, 60, step=10)
# The one-sided version needs three segments inside its burn-in.
bp_min = st.sidebar.slider("Bai-Perron min segment", 30, ONE_SIDED_BURN_IN // 30 * 10, 60, step=10)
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

st.sidebar.subheader("News state")
# label -> (column suffix, what it is for)
NEWS_STATES = {
    "news volume (previous day)": ("_vol", "Main rule. Active if the stock's share of all GDELT articles on the "
        "previous trading day was above the 80th percentile of the 60 days before it. "
        "Known before the day's return and not based on returns or sentiment."),
    "news volume (same day)": ("_same", "Descriptive. Same cut on the day's own volume. Large price moves create "
        "news the same day, so this state partly selects days by the size of their return."),
    "detectors, full-sample": ("", "Robustness, descriptive. Kalman, Granger and Bai-Perron vote. Days are active "
        "where the return-news slope is significant over the whole history, so this state cannot test H4."),
    "detectors, one-sided": ("_rt", "Robustness. The same three detectors, using only earlier days."),
}
state_choice = st.sidebar.radio("Label used in the regression", list(NEWS_STATES), index=0)
suffix, state_note = NEWS_STATES[state_choice]
volume_state = suffix in ("_vol", "_same")
state_col = f"news_state{suffix}"
st.sidebar.caption("The first is the main result. The second is descriptive. "
                   "The two detector states are robustness checks.")

run = st.sidebar.button("Recompute", type="primary")


# ----------------------------------------------------------------------
# Cached pipeline
# ----------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _load_news_panel(ticker: str, start: str, end: str,
                     news_source: str, news_csv: str | None) -> pd.DataFrame:
    """Score news, aggregate daily features, return base panel + features."""
    base, _ = load_panel(ticker, start, end)
    if news_source == "gdelt_timeline":
        timeline, _ = load_timeline(ticker, start, end)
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
def _attach_state(panel: pd.DataFrame, ticker: str, ma: int, dd: float, rec: float,
                  g_win: int, g_lags: int, bp: int, smo: int,
                  detectors: bool) -> tuple[pd.DataFrame, dict | None]:
    p = attach_regime(panel, RegimeParams(ma_window=ma, drawdown=dd, recovery=rec))
    p = attach_volume_state(p)
    if not detectors:
        return p, None
    rcol = f"ret_{ticker.lower()}"
    p = attach_news_states(p, rcol, granger_window=g_win, granger_lags=g_lags,
                           bp_min_size=bp, smooth_window=smo)
    kalman = detector_kalman(p[rcol], p["sent_innov"])  # β path and SE for section 2
    diag = {
        "kalman_sigma_eta": kalman.sigma_eta,
        "kalman_sigma_eps": kalman.sigma_eps,
        "beta_smoothed": kalman.beta_smoothed,
        "beta_se": kalman.beta_se,
    }
    return p, diag


# ----------------------------------------------------------------------
# Main computation
# ----------------------------------------------------------------------

st.title(f"Regime × News-State Explorer — {ticker}")
st.caption("Single-stock conditional asset pricing per Tanishq Jain / DLQF research design v0.1")

with st.spinner("Loading panel + news features…"):
    try:
        base = _load_news_panel(ticker, start, end, news_source, news_csv_path)
    except Exception as exc:
        st.error(f"Loading failed: {exc}")
        st.stop()
    method = base.attrs.get("sentiment_method", "?")
st.caption(f"Sentiment scoring method: **{method}** — news source: **{news_source}**")

if volume_state and base["news_share"].notna().sum() == 0:
    st.error("The volume states need GDELT's article counts, which this news source does not have. "
             "Choose gdelt_timeline, or a detector state if you use article files.")
    st.stop()

enough_history = bool(base["sent_innov_rt"].notna().sum() > ONE_SIDED_BURN_IN)
if not volume_state and not enough_history:
    st.error(f"{int(base['has_news_data'].sum())} trading days have news data. The one-sided detectors "
             f"use the first {RT_BURN_IN} to fit the sentiment model and the next "
             f"{ONE_SIDED_BURN_IN} as detector history, so more are needed. "
             "Choose another news source, a longer window or a volume state.")
    st.stop()

with st.spinner("Running regime + detectors…"):
    panel, diag = _attach_state(base, ticker, ma_window, drawdown, recovery,
                                granger_window, granger_lags, bp_min, smooth, enough_history)

if not panel[f"news_eligible{suffix}"].any():
    st.error("No day has a defined news state in this window. Choose a longer one.")
    st.stop()

with st.spinner("Fitting 4-bucket regression…"):
    try:
        result = run_regression(panel, ticker, hac_lags=5, rw_bootstrap=500, state_col=state_col)
    except Exception as exc:
        st.error(f"Regression failed: {exc}")
        st.stop()

# Days with a defined label. The rest (no news data, or not enough history yet)
# are not dormant days, and the regression leaves them out.
sample = panel[panel[f"news_eligible{suffix}"]]
st.caption(f"News state: **{state_choice}**. Labels defined: "
           f"{sample.index.min().date()} to {sample.index.max().date()}.")
st.caption(state_note)


# ----------------------------------------------------------------------
# Section 1 — Price chart with overlays
# ----------------------------------------------------------------------

st.header("1 · Price + regime + news-active overlay")
fig, ax = plt.subplots(figsize=(13, 5.5))
close = panel[f"close_{ticker.lower()}"]
ax.plot(close.index, close, color="tab:blue", lw=0.9, label=f"{ticker} close")
ax.set_yscale("log")

state = panel[state_col].astype(int)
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
handles.append(mpatches.Patch(color="tab:orange", alpha=0.4, label=f"news-active ({state_choice})"))
handles.append(mpatches.Patch(color="tab:gray", alpha=0.4, label="bear regime"))
ax.legend(handles=handles, loc="upper left")
ax.set_title(f"{ticker} — log-rebased")
st.pyplot(fig, clear_figure=True)


# ----------------------------------------------------------------------
# Section 2 — Time-varying β_news with CI
# ----------------------------------------------------------------------

st.header("2 · Kalman time-varying β (sent_innov → return)")
st.caption("Part of the robustness detectors: the Kalman detector marks a day active where this interval "
           "excludes zero. It does not decide the volume states. Smoothed over the full sample, "
           "whichever news state is selected.")
if diag is None:
    st.info("Not enough news history to run the detectors in this window.")
else:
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
    sub = coef_table[coef_table["coef"] == fam].set_index("bucket").reindex(bucket_order)
    shown = sub["estimate"].where(sub["reliable"].astype(bool))
    lim = shown.abs().max()
    lim = lim if lim > 0 else 1.0  # also covers all-NaN
    ax.set_facecolor("lightgrey")  # shows through where a cell is masked
    sns.heatmap(shown.to_frame(fam), mask=shown.isna().to_frame(fam), cmap="RdBu_r",
                vmin=-lim, vmax=lim, cbar=False, linewidths=0.5, ax=ax)
    for i, (_, row) in enumerate(sub.iterrows()):
        if pd.isna(row["estimate"]):
            text = "not estimated"
        else:
            text = f"{row['estimate']:.3g}\n(t={row['t']:.1f})"
        dark = pd.notna(shown.iloc[i]) and abs(shown.iloc[i]) > 0.6 * lim
        ax.text(0.5, i + 0.5, text, ha="center", va="center", fontsize=10,
                color="white" if dark else "dimgrey" if pd.isna(shown.iloc[i]) else "black")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(fam)
st.pyplot(fig, clear_figure=True)
st.caption("Grey cells rest on too few events (counts in section 6) and should not be interpreted. "
           "θ_FOMC is the response to a change in the target rate, positive = tightening, so a "
           "negative value means the stock falls when rates rise.")


# ----------------------------------------------------------------------
# Section 4 — Wald table with RW q-values
# ----------------------------------------------------------------------

st.header("4 · Pairwise Wald tests + Romano-Wolf q-values")
tab = result.pairs.copy()
# NaN q-values (untestable pairs) compare False and get no star.
tab["sig"] = tab["rw_qvalue"].map(lambda q: "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "")
tab = tab[["coef", "bucket_a", "bucket_b", "diff", "se_diff", "t_stat", "p_value",
           "rw_qvalue", "rw_qvalue_all", "sig", "testable"]]
tab = tab.sort_values(["coef", "rw_qvalue"]).reset_index(drop=True)

st.dataframe(
    tab.style.format({
        "diff": "{:+.4g}", "se_diff": "{:.4g}", "t_stat": "{:+.2f}",
        "p_value": "{:.4f}", "rw_qvalue": "{:.4f}", "rw_qvalue_all": "{:.4f}",
    }, na_rep="–"),
    height=420,
    use_container_width=True,
)
st.caption("`***` q < .001  `**` q < .01  `*` q < .05, from `rw_qvalue` (FWER controlled within each "
           "coefficient family). `rw_qvalue_all` controls it across all contrasts. "
           "Pairs with too few events in either bucket are not tested and show –.")


# ----------------------------------------------------------------------
# Section 5 — Validation
# ----------------------------------------------------------------------

def pct(x: float, digits: int = 0) -> str:
    return "n/a" if pd.isna(x) else f"{x:.{digits}%}"


st.header("5 · News-state validation")
with st.spinner("Running validation battery…"):
    try:
        report = validate_all(panel, panel[state_col], ticker)
    except Exception as exc:
        st.warning(f"Validation skipped: {exc}")
        report = None

if report is not None:
    cols = st.columns(5)
    cols[0].metric("Earnings hit rate", pct(report.earnings_hit_rate),
                   help=f"{report.earnings_hit_n}/{report.earnings_total_n} large-CAR earnings days flagged within ±2 trading days. Target ≥ 70%.")
    cols[1].metric("FOMC overlap", pct(report.fomc_overlap), help="Fraction of FOMC days flagged news-active.")
    cols[2].metric("Placebo active", pct(report.placebo_active_frac, 1),
                   help="Mean over 20 shuffles of the sentiment series. Should be ≈ 0%.")
    cols[3].metric("Train active", pct(report.train_active_frac))
    cols[4].metric("Test active", pct(report.test_active_frac))
    if volume_state:
        st.caption("Placebo and train/test do not apply: the volume state is a fixed cut on article "
                   "counts, with no fitted model to rerun. The 70% earnings target was set for the detectors.")
    else:
        st.caption("All five use the selected news state. Placebo and train/test rerun its detectors "
                   "at their default settings, not the sidebar's.")


# ----------------------------------------------------------------------
# Section 6 — Bucket sample sizes
# ----------------------------------------------------------------------

st.header("6 · Per-bucket sample sizes and event counts")
bn = result.bucket_n.copy()
fig, ax = plt.subplots(figsize=(8, 3))
colors = ["tab:red" if u else "tab:blue" for u in bn["underidentified"]]
ax.barh(bn["bucket"], bn["n"], color=colors, alpha=0.85)
for i, row in enumerate(bn.itertuples()):
    ax.text(row.n, i, f"  {row.n:,} days, {row.n_earnings} earnings, {row.n_fomc_moves} rate changes",
            va="center", fontsize=9)
ax.set_xlim(0, bn["n"].max() * 1.8)
ax.axvline(100, color="black", lw=0.8, ls="--")
ax.set_xlabel("trading days in bucket")
st.pyplot(fig, clear_figure=True)
if bn["underidentified"].any():
    bad = bn[bn["underidentified"]]["bucket"].tolist()
    st.warning(f"Under-identified buckets (n < 100): {', '.join(bad)} — coefficients in these cells are unreliable.")
st.caption("θ_SUE is identified only by the earnings days in a bucket, and θ_FOMC only by the FOMC days "
           "on which the target rate changed.")


# ----------------------------------------------------------------------
# Footer
# ----------------------------------------------------------------------

st.divider()
active = f"active days ({state_choice}): {int(sample[state_col].sum()):,} of {len(sample):,}"
if not volume_state:
    active += (f" (K={panel[f'det_kalman{suffix}'].sum()}, G={panel[f'det_granger{suffix}'].sum()}, "
               f"BP={panel[f'det_bai_perron{suffix}'].sum()})")
st.caption(f"n_obs = {result.n_obs:,}   R² = {result.r2:.4f}   {active}")
