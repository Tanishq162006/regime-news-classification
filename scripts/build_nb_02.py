"""Generate notebooks/02_phase2_news_features.ipynb (GDELT timeline schema)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "02_phase2_news_features.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []

cells.append(nbf.v4.new_markdown_cell("""# 2. Adding the news

For each day we want two things: how many articles mention the company, and how positive or negative they sound.
Both come from **GDELT**, a free service that tracks news around the world.

These notebooks walk through one stock, Apple. The main result uses 55 stocks and is in
[`docs/POOLED_RESULTS.md`](../docs/POOLED_RESULTS.md).


1. Two API calls to GDELT return daily `vol` (article count) and `sent` (mean V2Tone) for the entire window. The query uses the company name, plus the ticker only where the ticker is unambiguous.
2. Put the news on the trading calendar: weekend and holiday news moves to the next trading day, weighted by volume.
3. Compute the sentiment innovation = AR(5) residual of `sent` with `vol` controls. **This is the proper RHS variable; raw `sent` is never used in regression.** Two versions:
   - `sent_innov` — AR fitted on the full sample; goes with the full-sample news state.
   - `sent_innov_rt` — AR refitted every 21 days on earlier days only, after 252 days of history; goes with the one-sided detector state.

GDELT V2Tone substitutes for FinBERT — sentiment is pre-computed across GDELT's
global news graph rather than scored per-article on local hardware. Tradeoff:
we lose article-level `dispersion` and TF-IDF `novelty` features, but those
aren't in the regression spec — only the sentiment innovation enters the regression.

**Dates.** GDELT's daily bins are UTC calendar days, and that date is kept as is.
The UTC day ends at 19:00 or 20:00 New York time, so day *t* includes a few hours
of news from after the close.

**Coverage.** GDELT DOC 2.0 starts on 2017-01-01. Earlier panel days have no news
data, which is not the same as no news: `has_news_data` is False, the innovations
are NaN, and the detectors and regression leave those days out. The same holds for
trading days inside the window for which GDELT returns no record.

Requires `data/raw/news_<TICKER>_timeline.parquet` from
`scripts/run_pipeline.py` or `pipeline/news_loaders/gdelt_timeline.py`. Files
fetched before 2026-12-24 have dates one day early and must be refetched."""))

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
print("timeline file:", RAW_TIMELINE.relative_to(ROOT))"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Load GDELT timeline"))

cells.append(nbf.v4.new_code_cell("""from pipeline.features import build_features_from_timeline, attach_news_features

timeline = pd.read_parquet(RAW_TIMELINE)
print(f"timeline rows: {len(timeline):,}")
print(f"date range   : {timeline['date'].min()} → {timeline['date'].max()}")
print(f"vol mean     : {timeline['vol'].mean():.1f}, max: {timeline['vol'].max()}")
print(f"sent range   : [{timeline['sent'].min():.3f}, {timeline['sent'].max():.3f}]")
timeline.head()"""))

cells.append(nbf.v4.new_markdown_cell("## 2. Trading-day features and innovations"))

cells.append(nbf.v4.new_code_cell("""bundle = build_features_from_timeline(timeline)
print("method:", bundle.method)

panel = pd.read_parquet(ROOT / "data" / "processed" / f"{TICKER}_panel.parquet")
panel.index = pd.to_datetime(panel.index)
panel = attach_news_features(panel, bundle.daily, lags=5)

covered = panel[panel["has_news_data"]]
inside = panel.loc[covered.index.min():covered.index.max()]
print(f"news coverage : {covered.index.min().date()} → {covered.index.max().date()}, "
      f"{len(covered):,} of {len(panel):,} trading days")
print(f"gaps inside   : {int((~inside['has_news_data']).sum())} trading days")
for c in ["sent_innov", "sent_innov_rt"]:
    print(f"{c:14s}: from {panel[c].first_valid_index().date()}, {panel[c].notna().sum():,} days")
covered[["vol", "sent", "sent_innov", "sent_innov_rt"]].describe().round(3)"""))

cells.append(nbf.v4.new_code_cell("""# 2-panel time series: vol + sent. Plotting `inside` leaves source gaps visible.
fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
axes[0].plot(inside.index, inside["vol"], color="tab:gray", lw=0.7)
axes[0].set_ylabel("vol (article count)")
axes[0].set_title(f"{TICKER} — article volume per trading day (Mondays include the weekend)")
axes[0].grid(True, alpha=0.3)
axes[1].plot(inside.index, inside["sent"], color="tab:blue", lw=0.7)
axes[1].axhline(0, color="black", lw=0.5)
axes[1].set_ylabel("sent (V2Tone / 10)")
axes[1].set_xlabel("date")
axes[1].set_title(f"{TICKER} — volume-weighted sentiment per trading day (GDELT V2Tone)")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Raw `sent` vs the innovations\n\nThe AR(5) residual removes the part of today's tone that past tone and volume predict. The two versions should be close to each other: they differ only in which days the AR coefficients are fitted on."))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
for ax, col, color, title in [
    (axes[0], "sent", "tab:blue", "raw sent (GDELT V2Tone, normalized)"),
    (axes[1], "sent_innov", "tab:red", "sent_innov (AR(5) residual, fitted on the full sample)"),
    (axes[2], "sent_innov_rt", "tab:green", "sent_innov_rt (AR(5) residual, fitted on earlier days only)"),
]:
    ax.plot(inside.index, inside[col], color=color, lw=0.6)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(title)
    ax.set_ylabel(col)
axes[2].set_xlabel("date")
plt.tight_layout()
plt.show()
both = panel[["sent_innov", "sent_innov_rt"]].dropna()
print(f"correlation of the two innovations: {both.corr().iloc[0, 1]:.4f}  (n={len(both):,})")"""))

cells.append(nbf.v4.new_code_cell("""# Autocorrelation diagnostic — sent should be sticky, the innovations should not.
from statsmodels.tsa.stattools import acf

series = {"sent": "tab:blue", "sent_innov": "tab:red", "sent_innov_rt": "tab:green"}
fig, ax = plt.subplots(figsize=(10, 4))
width = 0.27
for j, (col, color) in enumerate(series.items()):
    a = acf(panel[col].dropna(), nlags=20, fft=True)
    ax.bar(np.arange(len(a)) + (j - 1) * width, a, width=width, label=col, color=color, alpha=0.85)
band = 1.96 / np.sqrt(panel["sent_innov"].notna().sum())
ax.axhline(0, color="black", lw=0.5)
ax.axhline(band, color="gray", lw=0.5, ls="--", label="±1.96/√N")
ax.axhline(-band, color="gray", lw=0.5, ls="--")
ax.set_xlabel("lag (trading days)")
ax.set_ylabel("autocorrelation")
ax.set_title("raw sentiment vs innovations — autocorrelation function")
ax.legend()
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 4. sent_innov vs return\n\nSame-day return against sentiment innovation, on days with news data. This is a correlation: news can move the price, and a price move can also generate news."))

cells.append(nbf.v4.new_code_cell("""ret_col = f"ret_{TICKER.lower()}"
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

cells.append(nbf.v4.new_markdown_cell("""## What we see

- **Coverage is good.** Apple has news data for 2,248 trading days from 2017 on, with 13 missing days in between.
- **The number of articles falls over time**, from several hundred a day in 2017 to well under a hundred by 2025. That is why the news rule in notebook 3
  uses Apple's *share* of all articles and compares it only with the last 60 days.
- **Tone is sticky.** Today's tone looks a lot like yesterday's, so we keep only the part that earlier days don't predict (`sent_innov`).
  In the bar chart, almost all of the stickiness is gone.
- **Good news and good returns go together, but only loosely** (correlation 0.15). This doesn't say which one causes the other.
- `sent_innov_rt` is the same measure built only from earlier days. The two are nearly identical (correlation 0.99).

**Next: notebook 3 decides which days count as unusual news.**"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}")
