"""Generate notebooks/02_phase2_news_features.ipynb (GDELT timeline schema)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "02_phase2_news_features.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []

cells.append(nbf.v4.new_markdown_cell("""# Phase 2 — News features (GDELT timeline + sent_innov)

Inspection of the daily news feature pipeline using **GDELT 2.0 TimelineTone**
as the sentiment source (rather than per-article FinBERT scoring):

1. Two API calls to GDELT return daily `vol` (article count) and `sent` (mean V2Tone) for the entire window.
2. Compute `sent_innov` = AR(5) residual of `sent` with `vol` controls. **This is the proper RHS variable; raw `sent` is never used in regression.**

GDELT V2Tone substitutes for FinBERT — sentiment is pre-computed across GDELT's
global news graph rather than scored per-article on local hardware. Tradeoff:
we lose article-level `dispersion` and TF-IDF `novelty` features, but those
aren't in the regression spec — only `vol`, `sent`, and `sent_innov` enter.

Requires `data/raw/news_<TICKER>_timeline.parquet` from
`scripts/fetch_gdelt_news.py` or `pipeline/news_loaders/gdelt_timeline.py`."""))

cells.append(nbf.v4.new_code_cell("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (12, 4)

TICKER = "AAPL"
RAW_TIMELINE = ROOT / "data" / "raw" / f"news_{TICKER}_timeline.parquet"
PANEL_FULL = ROOT / "data" / "processed" / f"{TICKER}_panel_with_news.parquet"
assert RAW_TIMELINE.exists(), (
    f"GDELT timeline not found at {RAW_TIMELINE}. "
    f"Run: python -m pipeline.news_loaders.gdelt_timeline --ticker {TICKER}"
)
print("timeline file:", RAW_TIMELINE)
print("panel file   :", PANEL_FULL, "exists =", PANEL_FULL.exists())"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Load GDELT timeline"))

cells.append(nbf.v4.new_code_cell("""from pipeline.features import build_features_from_timeline, attach_news_features

timeline = pd.read_parquet(RAW_TIMELINE)
print(f"timeline rows: {len(timeline):,}")
print(f"date range   : {timeline['date'].min()} → {timeline['date'].max()}")
print(f"vol mean     : {timeline['vol'].mean():.1f}, max: {timeline['vol'].max()}")
print(f"sent range   : [{timeline['sent'].min():.3f}, {timeline['sent'].max():.3f}]")
timeline.head()"""))

cells.append(nbf.v4.new_markdown_cell("## 2. Compute sent_innov + daily features"))

cells.append(nbf.v4.new_code_cell("""bundle = build_features_from_timeline(timeline, lags=5)
print("method:", bundle.method)
daily = bundle.daily.copy()
print(f"daily features shape: {daily.shape}")
daily.describe().round(3)"""))

cells.append(nbf.v4.new_code_cell("""# 2-panel time series: vol + sent
fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
axes[0].plot(daily.index, daily["vol"], color="tab:gray", lw=0.7)
axes[0].set_ylabel("vol (article count)")
axes[0].set_title(f"{TICKER} — daily article volume")
axes[0].grid(True, alpha=0.3)
axes[1].plot(daily.index, daily["sent"], color="tab:blue", lw=0.7)
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylabel("sent (V2Tone / 10)")
axes[1].set_xlabel("date")
axes[1].set_title(f"{TICKER} — daily mean sentiment (GDELT V2Tone)")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Raw `sent` vs `sent_innov`\n\nThe AR(5) innovation removes autocorrelation and reactive content. We expect `sent_innov` to be ~white-noise around zero with no momentum."))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
axes[0].plot(daily.index, daily["sent"], color="tab:blue", lw=0.6)
axes[0].set_title("raw sent_t (GDELT V2Tone, normalized)")
axes[0].axhline(0, color="black", lw=0.5)
axes[0].set_ylabel("sent")
axes[1].plot(daily.index, daily["sent_innov"], color="tab:red", lw=0.6)
axes[1].set_title("sent_innov_t (AR(5) residual w/ vol controls)")
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylabel("sent_innov")
axes[1].set_xlabel("date")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_code_cell("""# Autocorrelation diagnostic — sent should be sticky, sent_innov should not.
from statsmodels.tsa.stattools import acf

s = daily["sent"].dropna()
si = daily["sent_innov"].dropna()
acf_sent = acf(s, nlags=20, fft=True)
acf_innov = acf(si, nlags=20, fft=True)

fig, ax = plt.subplots(figsize=(10, 4))
xs = np.arange(len(acf_sent))
width = 0.4
ax.bar(xs - width/2, acf_sent, width=width, label="sent", color="tab:blue", alpha=0.85)
ax.bar(xs + width/2, acf_innov, width=width, label="sent_innov", color="tab:red", alpha=0.85)
ax.axhline(0, color="black", lw=0.5)
ax.axhline(1.96 / np.sqrt(len(daily)), color="gray", lw=0.5, ls="--", label="±1.96/√N")
ax.axhline(-1.96 / np.sqrt(len(daily)), color="gray", lw=0.5, ls="--")
ax.set_xlabel("lag")
ax.set_ylabel("autocorrelation")
ax.set_title("sent vs sent_innov — autocorrelation function")
ax.legend()
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 4. sent_innov vs return\n\nThe contemporaneous return → sentiment-innovation relationship. With dense daily news for a mega-cap like AAPL, we expect a small but statistically meaningful positive correlation, with much of the daily noise being uninformative."))

cells.append(nbf.v4.new_code_cell("""panel = pd.read_parquet(ROOT / "data" / "processed" / f"{TICKER}_panel.parquet")
panel = attach_news_features(panel, daily)
panel.index = pd.to_datetime(panel.index)

ret_col = f"ret_{TICKER.lower()}"
sub = panel[panel["sent_innov"].abs() > 0.005]  # focus on days with non-trivial innovation

corr = sub[[ret_col, "sent_innov"]].corr().iloc[0, 1]

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(sub["sent_innov"], sub[ret_col] * 100, s=6, alpha=0.4, color="tab:blue")
ax.axhline(0, color="black", lw=0.5)
ax.axvline(0, color="black", lw=0.5)
ax.set_xlabel("sent_innov_t")
ax.set_ylabel(f"return_{TICKER.lower()} (%)")
ax.set_title(f"{TICKER} — return vs sent_innov  (Pearson ρ = {corr:.3f}, n={len(sub):,})")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""## Phase 2 features takeaways

- **GDELT TimelineTone** gives us pre-computed daily sentiment over the full 2017–2025 window in two HTTP calls. No FinBERT, no per-article processing.
- `sent_innov` autocorrelation is suppressed relative to raw `sent` — the AR(5) residual transformation does real work.
- The detectors in notebook 03 localize the time-varying return ↔ sent_innov relationship — most days are noise, only some windows carry structural signal.

**Next: notebook 03 — detectors + ensemble + validation.**"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}")
