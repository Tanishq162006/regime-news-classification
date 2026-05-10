"""Generate notebooks/03_phase2_detectors.ipynb."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "03_phase2_detectors.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []

cells.append(nbf.v4.new_markdown_cell("""# Phase 2 — Detectors + ensemble + validation

Three independent detectors of news-active periods, combined by 2-of-3
ensemble vote and smoothed by a 5-day median filter:

| Detector | What it asks |
|---|---|
| **A — Kalman TV-β** | Is the smoothed 95% CI on β_t excluding zero? |
| **B — Rolling Granger** | Do lagged sent_innov terms add predictive power? |
| **C — Bai-Perron breaks** | Are we inside a segment with a significant β? |

Plus the §3 regime indicator (200-DMA + 15% drawdown on SPY → bull/bear).

Validation battery (design doc §6 + Step 6):
- Earnings hit rate (target ≥ 70%)
- FOMC overlap (sanity stat)
- Placebo (label shuffle, target ≈ 0)
- OOS train/test stability"""))

cells.append(nbf.v4.new_code_cell("""import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (13, 4)

TICKER = "AAPL"
PANEL_PATH = ROOT / "data" / "processed" / f"{TICKER}_panel_with_news.parquet"
print("panel file:", PANEL_PATH, "exists =", PANEL_PATH.exists())"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Load + attach regime"))

cells.append(nbf.v4.new_code_cell("""from pipeline.regime import attach_regime, RegimeParams

panel = pd.read_parquet(PANEL_PATH)
panel.index = pd.to_datetime(panel.index)
panel = attach_regime(panel, RegimeParams())

print(f"shape: {panel.shape}")
print(f"bull days: {int(panel['is_bull'].sum())}  bear days: {int(panel['is_bear'].sum())}")
print()
# Bear episodes
diff = panel["is_bear"].astype(int).diff()
enters = panel.index[diff == 1]
exits = panel.index[diff == -1]
print("Bear episodes:")
for s, e in zip(enters, exits):
    print(f"  {s.date()} → {e.date()}  ({(e - s).days} days)")
if len(enters) > len(exits):
    print(f"  {enters[-1].date()} → (open)")"""))

cells.append(nbf.v4.new_markdown_cell("## 2. Run all three detectors + ensemble"))

cells.append(nbf.v4.new_code_cell("""from pipeline.detectors import detector_kalman, detector_granger, detector_bai_perron, ensemble

ret_col = f"ret_{TICKER.lower()}"
y = panel[ret_col]
x = panel["sent_innov"]

print("Detector A — Kalman …")
A = detector_kalman(y, x)
print(f"  σ_η={A.sigma_eta:.4g}  σ_ε={A.sigma_eps:.4g}  active days={A.active.sum():,}")

print("Detector B — Granger …")
B = detector_granger(y, x, window=60, lags=5)
print(f"  active days={B.sum():,}")

print("Detector C — Bai-Perron …")
C = detector_bai_perron(y, x, min_size=60)
print(f"  active days={C.sum():,}")

bundle = ensemble(A.active, B, C, smooth_window=5)
print(f"\\nensemble raw = {bundle.raw.sum():,} days  smoothed = {bundle.news_state.sum():,} days")"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Time-varying β with 95% credible interval (Detector A)"))

cells.append(nbf.v4.new_code_cell("""ci_low = A.beta_smoothed - 1.96 * A.beta_se
ci_high = A.beta_smoothed + 1.96 * A.beta_se

fig, ax = plt.subplots(figsize=(13, 5))
ax.fill_between(A.beta_smoothed.index, ci_low, ci_high, color="tab:blue", alpha=0.20, label="95% CI")
ax.plot(A.beta_smoothed.index, A.beta_smoothed, color="tab:blue", lw=1.0, label="β_t (smoothed)")
ax.axhline(0, color="black", lw=0.7)

# Shade active windows
active_idx = A.active[A.active].index
if len(active_idx):
    for d in active_idx:
        ax.axvspan(d, d + pd.Timedelta(days=1), color="tab:orange", alpha=0.05)

ax.set_title(f"{TICKER} — Kalman time-varying β_t   (sent_innov → return)")
ax.set_ylabel("β_t")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 4. Detector agreement — votes over time"))

cells.append(nbf.v4.new_code_cell("""votes = pd.DataFrame({
    "A (Kalman)": A.active.astype(int),
    "B (Granger)": B.astype(int),
    "C (Bai-Perron)": C.astype(int),
    "ensemble": bundle.news_state.astype(int),
})

# 30-day rolling mean of each detector for readability
roll = votes.rolling(30, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(13, 5))
for col, color in zip(roll.columns, ["tab:blue", "tab:green", "tab:red", "black"]):
    lw = 1.6 if col == "ensemble" else 0.9
    ax.plot(roll.index, roll[col], label=col, lw=lw, color=color, alpha=0.9)
ax.set_ylim(-0.05, 1.05)
ax.set_ylabel("30-day rolling fraction active")
ax.set_title(f"{TICKER} — detector agreement over time")
ax.legend(loc="upper right")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 5. Final news_state overlay on price chart\n\nShaded bands = ensemble news-active windows. Earnings ● and FOMC ▽ as in Phase 1."))

cells.append(nbf.v4.new_code_cell("""close = panel[f"close_{TICKER.lower()}"]
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(close.index, close, color="tab:blue", lw=0.9, label=f"{TICKER} close (log)")
ax.set_yscale("log")

state = bundle.news_state.astype(int)
trans = state.diff().fillna(state.iloc[0]).astype(int)
starts = state.index[trans == 1]
ends = state.index[trans == -1]
if len(starts) > len(ends):
    ends = ends.append(pd.DatetimeIndex([state.index[-1]]))
for s, e in zip(starts, ends):
    ax.axvspan(s, e, color="tab:orange", alpha=0.12)

# Bear regime shading
diff = panel["is_bear"].astype(int).diff()
b_starts = panel.index[diff == 1]
b_ends = panel.index[diff == -1]
if len(b_starts) > len(b_ends):
    b_ends = b_ends.append(pd.DatetimeIndex([panel.index[-1]]))
for s, e in zip(b_starts, b_ends):
    ax.axvspan(s, e, color="tab:gray", alpha=0.18)

fomc = panel.index[panel["is_fomc"]]
earn = panel.index[panel["is_earnings"]]
ax.scatter(fomc, close.loc[fomc], marker="v", color="tab:purple", s=18, label="FOMC", zorder=5)
ax.scatter(earn, close.loc[earn], marker="o", color="tab:red", s=22, label="earnings", zorder=5)

# Custom legend entries
import matplotlib.patches as mpatches
handles, labels = ax.get_legend_handles_labels()
handles.append(mpatches.Patch(color="tab:orange", alpha=0.4, label="news-active (ensemble)"))
handles.append(mpatches.Patch(color="tab:gray", alpha=0.4, label="bear regime"))
ax.legend(handles=handles, loc="upper left")
ax.set_title(f"{TICKER} — news-active windows × bear regime overlay")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 6. Validation battery"))

cells.append(nbf.v4.new_code_cell("""from pipeline.validation import validate_all

# Inject the news_state into the panel for validate_all
panel_v = panel.join(bundle.news_state, how="left")
panel_v["news_state"] = panel_v["news_state"].fillna(False).astype(bool)

report = validate_all(panel_v, panel_v["news_state"], TICKER)
print()
print("─" * 50)
print(f"  earnings hit rate  : {report.earnings_hit_n}/{report.earnings_total_n} = {report.earnings_hit_rate:.1%}  (target ≥ 70%)")
print(f"  FOMC overlap on-day: {report.fomc_overlap:.1%}")
print(f"  FOMC overlap ±2d   : {report.detail['fomc_overlap_w2']:.1%}")
print(f"  placebo active     : {report.placebo_active_frac:.1%}  (should ≈ 0%)")
print(f"  train active       : {report.train_active_frac:.1%}")
print(f"  test active        : {report.test_active_frac:.1%}")
print("─" * 50)"""))

cells.append(nbf.v4.new_markdown_cell("""## Phase 2 takeaways

To interpret these results meaningfully, supply a real news corpus at
`data/raw/news_<TICKER>.parquet`. Diagnostics to inspect:

- Active fraction of each individual detector — A (Kalman), B (Granger), C (Bai-Perron) — should disagree often (different failure modes).
- Ensemble news-state should concentrate around earnings windows, regulatory events, sector shocks, and macro inflection points — not be uniformly always-on or always-off.
- Placebo (label shuffle, design doc §6) should drop ensemble active fraction to ≈ 0% — this is the falsifiability check.
- Earnings hit rate target ≥ 70% (design doc §6).

**Next: Phase 3 — 4-bucket regression with the cross of regime × news_state.**"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}")
