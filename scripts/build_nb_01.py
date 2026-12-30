"""Generate notebooks/01_phase1_data_panel.ipynb from inline cell sources."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "01_phase1_data_panel.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []

cells.append(nbf.v4.new_markdown_cell("""# 1. The daily data

Everything starts from one table with a row for every trading day: prices, market factors, interest rate
decisions and earnings. This notebook loads that table for Apple and checks that it looks right.

These notebooks walk through one stock, Apple. The main result uses 55 stocks and is in
[`docs/POOLED_RESULTS.md`](../docs/POOLED_RESULTS.md).

**Sources** (all free):
- Prices: yfinance (ticker + SPY benchmark)
- Factors: Ken French FF5 + momentum (direct ZIP fetch)
- FOMC: hardcoded statement dates 2010–2025 + FRED `DFEDTARU` change as a Kuttner-surprise *proxy* (positive = tightening); weekend announcements move to the next trading day
- Earnings: yfinance; after-close announcements are dated to the next trading day
- News: added in notebook 2

**Run** `python -m pipeline.assemble AAPL` first if `data/processed/AAPL_panel.parquet` is missing."""))

cells.append(nbf.v4.new_code_cell("""# Add repo root to path so `pipeline.*` imports work from the notebook
import sys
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
PANEL_PATH = ROOT / "data" / "processed" / f"{TICKER}_panel.parquet"
print("panel file:", PANEL_PATH.relative_to(ROOT), "| exists:", PANEL_PATH.exists())"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Load panel"))

cells.append(nbf.v4.new_code_cell("""# If the panel doesn't exist yet, build it.
if not PANEL_PATH.exists():
    from pipeline.assemble import assemble_panel
    assemble_panel(TICKER, "2010-01-01", "2025-12-31", news_source="empty")

panel = pd.read_parquet(PANEL_PATH)
panel.index = pd.to_datetime(panel.index)
print(f"shape: {panel.shape}")
print(f"date range: {panel.index.min().date()} → {panel.index.max().date()}")
print(f"columns: {list(panel.columns)}")
panel.head()"""))

cells.append(nbf.v4.new_markdown_cell("## 2. Coverage timeline\n\nWhich variables are populated when? `sue` is only defined on earnings days, so its row is pale by construction; an empty stretch means missing earnings history."))

cells.append(nbf.v4.new_code_cell("""# Per-column non-null indicator over time, grouped by quarter for readability.
nonnull = panel.notna().astype(int)
nonnull = nonnull.resample("QE").mean()  # fraction of days in each quarter where col is non-null

fig, ax = plt.subplots(figsize=(13, 6))
sns.heatmap(nonnull.T, cmap="Greens", cbar_kws={"label": "fraction of trading days non-null"}, ax=ax)
ax.set_title(f"{TICKER} — data coverage by quarter")
ax.set_xlabel("")
ax.set_ylabel("")
# Thin x-tick labels to year-ends
xticks = [i for i, ts in enumerate(nonnull.index) if ts.month == 12]
ax.set_xticks([t + 0.5 for t in xticks])
ax.set_xticklabels([nonnull.index[t].year for t in xticks], rotation=0)
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Price chart with FOMC + earnings overlays"))

cells.append(nbf.v4.new_code_cell("""close_col = f"close_{TICKER.lower()}"
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

# Top: ticker close + SPY (rebased to 100 at start)
rebased = panel[[close_col, "close_spy"]].copy()
rebased = rebased / rebased.iloc[0] * 100
ax1.plot(rebased.index, rebased[close_col], label=TICKER, lw=1.4)
ax1.plot(rebased.index, rebased["close_spy"], label="SPY", lw=1.0, alpha=0.7)

fomc_days = panel.index[panel["is_fomc"]]
earn_days = panel.index[panel["is_earnings"]]
ax1.scatter(fomc_days, rebased.loc[fomc_days, close_col], marker="v", color="tab:purple", s=18, label="FOMC", zorder=5)
ax1.scatter(earn_days, rebased.loc[earn_days, close_col], marker="o", color="tab:red", s=22, label="earnings", zorder=5)
ax1.set_ylabel("price (rebased to 100)")
ax1.set_yscale("log")
ax1.set_title(f"{TICKER} vs SPY — log-rebased, FOMC + earnings markers")
ax1.legend(loc="upper left")

# Bottom: monetary surprise bars on FOMC days only
ax2.bar(fomc_days, panel.loc[fomc_days, "mp_surprise"] * 100, width=10, color="tab:purple")
ax2.axhline(0, color="black", lw=0.5)
ax2.set_ylabel("MP surprise\\n(Δ DFEDTARU, %)")
ax2.set_xlabel("date")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 4. Returns: distribution + rolling volatility"))

cells.append(nbf.v4.new_code_cell("""ret_col = f"ret_{TICKER.lower()}"
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

axes[0].hist(panel[ret_col].dropna() * 100, bins=120, alpha=0.8, color="tab:blue")
axes[0].axvline(0, color="black", lw=0.5)
axes[0].set_title(f"{TICKER} daily returns (%)")
axes[0].set_xlabel("return (%)")
axes[0].set_ylabel("frequency")
mu = panel[ret_col].mean() * 100
sd = panel[ret_col].std() * 100
sk = panel[ret_col].skew()
kt = panel[ret_col].kurt()
axes[0].text(0.97, 0.97, f"μ={mu:.3f}%\\nσ={sd:.3f}%\\nskew={sk:.2f}\\nkurt={kt:.2f}",
             transform=axes[0].transAxes, ha="right", va="top",
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

# Rolling 21-day annualized vol
vol = panel[ret_col].rolling(21).std() * np.sqrt(252) * 100
axes[1].plot(vol.index, vol, color="tab:orange", lw=0.9)
axes[1].set_title(f"{TICKER} rolling 21d annualized vol (%)")
axes[1].set_xlabel("date")
axes[1].set_ylabel("vol (%)")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 5. Factor correlation heatmap\n\nSanity check on FF5 + MOM + ticker excess return."))

cells.append(nbf.v4.new_code_cell("""factor_cols = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom", f"excess_ret_{TICKER.lower()}"]
corr = panel[factor_cols].corr()

fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(corr, annot=True, fmt=".2f", center=0, cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title(f"Factor correlation — {TICKER}, full sample")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 6. Summary stats + NaN audit"))

cells.append(nbf.v4.new_code_cell("""nan_pct = (panel.isna().mean() * 100).round(2).rename("nan_%")
desc = panel.describe(percentiles=[0.05, 0.5, 0.95]).T
desc = desc.join(nan_pct, how="left")
desc.round(4)"""))

cells.append(nbf.v4.new_markdown_cell("""## 7. Sanity test — do event days carry more |return|?

Crude check that FOMC and earnings days are *visible* in the return distribution. We expect |return| to be elevated on event days; if it isn't, the date alignment is wrong."""))

cells.append(nbf.v4.new_code_cell("""abs_ret = panel[ret_col].abs() * 100
groups = pd.DataFrame({
    "all days": abs_ret,
    "FOMC days": abs_ret.where(panel["is_fomc"]),
    "earnings days": abs_ret.where(panel["is_earnings"]),
}).melt(var_name="bucket", value_name="abs_ret_pct").dropna()

fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=groups, x="bucket", y="abs_ret_pct", showfliers=False, ax=ax)
sns.stripplot(data=groups[groups["bucket"] != "all days"], x="bucket", y="abs_ret_pct",
              color="black", size=2.5, alpha=0.4, ax=ax)
ax.set_title(f"{TICKER} |daily return| by event bucket")
ax.set_ylabel("|return| (%)")
ax.set_xlabel("")
plt.tight_layout()
plt.show()

print("means:")
print(groups.groupby("bucket")["abs_ret_pct"].agg(["mean", "median", "count"]).round(3))"""))

cells.append(nbf.v4.new_markdown_cell("""## What we see

- The table covers 4,022 trading days, from 2010-01-05 to 2025-12-30, and the market factors have no gaps.
- **The dates line up.** Apple moves 3.9% on an average earnings day, against 1.2% on an average day. If the earnings dates were off by a day,
  that gap would mostly disappear.
- Days with an interest rate announcement are a little livelier than usual (1.8%), but much less so than earnings days.
- There are 129 rate announcements and 64 earnings reports. Most announcements leave the rate unchanged, so only the days with a change tell us about rates.
- `sue` is the earnings surprise: (actual - expected) / |expected|. It is only filled in on earnings days.
- `news_count` is a placeholder and stays at zero. The real news data comes next.

**Next: notebook 2 adds the news.**"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}")
