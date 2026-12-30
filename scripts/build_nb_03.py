"""Generate notebooks/03_phase2_detectors.ipynb."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "03_phase2_detectors.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []

cells.append(nbf.v4.new_markdown_cell("""# 3. Which days had unusual news?

This is the key step: sorting days into "active" (unusual news the day before) and "dormant" (ordinary news).
The main rule simply counts articles. Three statistical detectors serve as a second opinion.

These notebooks walk through one stock, Apple. The main result uses 55 stocks and is in
[`docs/POOLED_RESULTS.md`](../docs/POOLED_RESULTS.md).

**Main rule: abnormal news volume on the previous day** (`news_state_vol`). Day *t* is
news-active if the stock's share of all GDELT articles on day *t*-1 was above the 80th
percentile of its own previous 60 trading days. No smoothing, no returns, no sentiment.
The rule was written down in `docs/NEWS_STATE_RULE.md` before it was run.

- Why volume: the corrected detectors mark almost every day active (AAPL 89%, JPM 99.7%,
  full-sample), which leaves too few dormant days to compare with. They ask whether a
  return–news relationship exists, not whether there is more news than usual.
- Why the previous day: a large price move creates news the same day, so a state based on
  day *t*'s own volume partly selects days by the size of their return. That same-day
  version (`news_state_same`) is shown as a description only.

**Robustness check: the detector ensemble.** Three independent detectors of
news-active periods, combined by 2-of-3 vote and smoothed by a 5-day median filter:

| Detector | What it asks |
|---|---|
| **A — Kalman TV-β** | Is the smoothed 95% CI on β_t excluding zero? |
| **B — Rolling Granger** | Do lagged sent_innov terms add predictive power? |
| **C — Bai-Perron breaks** | Are we inside a segment with a significant β? (exact least-squares segmentation, BIC penalty) |

Two versions of the detector state:

- **Full-sample** (`news_state`): smoothed Kalman estimate, centred windows, breaks
  found on the whole history. The label for day *t* uses day *t* and later days.
  Descriptive only.
- **One-sided** (`news_state_rt`): the label for day *t* uses only earlier days. It is
  built on `sent_innov_rt`, whose AR model is also fitted on earlier days only. That
  model needs 252 days of history and the detectors another 252, so the first label
  comes about two years after the news data starts.

The full-sample label is chosen where the return–news slope is significant, so a
larger θ_news on active days is partly built in and it cannot test H4. The volume state
and the one-sided label can.

Days outside the news source's coverage (before 2017 for GDELT) have no label in
any version. They are not counted as dormant.

The notebook also adds the bull or bear label from SPY (15% fall to start a bear market; 20% recovery and a close above the 200-day average to end it), lagged one
day: the regime for day *t* uses closes up to the day before.

Checks at the end:
- Earnings hit rate (target ≥ 70%); after-close announcements are dated to the next trading day
- FOMC overlap (sanity stat)
- Placebo (label shuffle, target ≈ 0)
- OOS train/test stability

The last two apply to the detectors only. The volume rule fits no model, so there is
nothing to refit and they are reported as n/a."""))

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
print("panel file:", PANEL_PATH.relative_to(ROOT), "| exists:", PANEL_PATH.exists())"""))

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

cells.append(nbf.v4.new_markdown_cell("## 2. The four news states\n\nFirst the volume states, then the detector ensemble."))

cells.append(nbf.v4.new_code_cell("""from pipeline.attention import attach_volume_state

panel = attach_volume_state(panel)

STATES = [("volume, previous day", "_vol"), ("volume, same day", "_same"),
          ("detectors, full-sample", ""), ("detectors, one-sided", "_rt")]

rows = []
for label, sfx in STATES[:2]:
    ok = panel[f"news_eligible{sfx}"]
    rows.append({
        "state": label,
        "first day": ok[ok].index.min().date(),
        "labelled days": int(ok.sum()),
        "active days": int(panel.loc[ok, f"news_state{sfx}"].sum()),
        "active share": round(float(panel.loc[ok, f"news_state{sfx}"].mean()), 3),
    })
pd.DataFrame(rows).set_index("state").T"""))

cells.append(nbf.v4.new_code_cell("""from pipeline.detectors import attach_news_states, detector_kalman

ret_col = f"ret_{TICKER.lower()}"
panel = attach_news_states(panel, ret_col, granger_window=60, granger_lags=5,
                           bp_min_size=60, smooth_window=5)
A = detector_kalman(panel[ret_col], panel["sent_innov"])  # β path and SE for section 3

rows = []
for label, sfx in STATES[2:]:
    ok = panel[f"news_eligible{sfx}"]
    rows.append({
        "version": label,
        "first day": ok[ok].index.min().date(),
        "labelled days": int(ok.sum()),
        "A (Kalman)": int(panel.loc[ok, f"det_kalman{sfx}"].sum()),
        "B (Granger)": int(panel.loc[ok, f"det_granger{sfx}"].sum()),
        "C (Bai-Perron)": int(panel.loc[ok, f"det_bai_perron{sfx}"].sum()),
        "ensemble": int(panel.loc[ok, f"news_state{sfx}"].sum()),
        "ensemble share": round(float(panel.loc[ok, f"news_state{sfx}"].mean()), 3),
    })
pd.DataFrame(rows).set_index("version").T"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Time-varying β with 95% credible interval (Detector A, robustness)\n\nShading marks the days detector A flags, not the volume state."))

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

cells.append(nbf.v4.new_markdown_cell("## 4. Detector agreement — votes over time (robustness, full-sample version)\n\nThe Kalman line sits right under the black ensemble line, because Bai-Perron is always on and Kalman then decides the vote."))

cells.append(nbf.v4.new_code_cell("""labelled = panel[panel["news_eligible"]]
votes = pd.DataFrame({
    "A (Kalman)": labelled["det_kalman"],
    "B (Granger)": labelled["det_granger"],
    "C (Bai-Perron)": labelled["det_bai_perron"],
    "ensemble": labelled["news_state"].astype(int),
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

cells.append(nbf.v4.new_markdown_cell("## 5. Final news_state overlay on price chart\n\nShaded bands = news-active days under the main rule. Set `STATE_COL` to `news_state_same`, `news_state` or `news_state_rt` for the others. No bands can appear before the news data starts. Earnings ● and FOMC ▽ as in Phase 1."))

cells.append(nbf.v4.new_code_cell("""STATE_COL = "news_state_vol"
close = panel[f"close_{TICKER.lower()}"]
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(close.index, close, color="tab:blue", lw=0.9, label=f"{TICKER} close (log)")
ax.set_yscale("log")

state = panel[STATE_COL].astype(int)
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
handles.append(mpatches.Patch(color="tab:orange", alpha=0.4, label=f"news-active ({STATE_COL})"))
handles.append(mpatches.Patch(color="tab:gray", alpha=0.4, label="bear regime"))
ax.legend(handles=handles, loc="upper left")
ax.set_title(f"{TICKER} — news-active windows × bear regime overlay")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 6. Validation battery\n\nRun for each state. Earnings and FOMC figures count only the days that state labels. The placebo and train/test checks rerun the detectors behind a detector state and are n/a for the volume states. The 70% earnings target was set for the detectors."))

cells.append(nbf.v4.new_code_cell("""from pipeline.validation import validate_all

reports = {}
for label, sfx in STATES:
    # validate_all picks the checks from the state's column name.
    reports[label] = validate_all(panel, panel[f"news_state{sfx}"], TICKER)

def pct(x):
    return "n/a" if pd.isna(x) else f"{x:.1%}"

for label, report in reports.items():
    print()
    print("─" * 50)
    print(f"  {label}")
    print(f"  earnings hit rate  : {report.earnings_hit_n}/{report.earnings_total_n} = {pct(report.earnings_hit_rate)}  (target ≥ 70%)")
    print(f"  FOMC overlap on-day: {pct(report.fomc_overlap)}")
    print(f"  FOMC overlap ±2d   : {pct(report.detail['fomc_overlap_w2'])}")
    print(f"  placebo active     : {pct(report.placebo_active_frac)}  (should ≈ 0%)")
    print(f"  train active       : {pct(report.train_active_frac)}")
    print(f"  test active        : {pct(report.test_active_frac)}")
print("─" * 50)"""))

cells.append(nbf.v4.new_markdown_cell("""## What we see

- **The main rule behaves as expected.** 464 of 2,207 days are active, or 21%, spread across all years. It aims for roughly the top fifth.
- **It picks up big earnings news.** Of the 15 earnings reports where Apple moved at least 5%, 14 have an active day within two days.
- **The three detectors disagree with each other.** Bai-Perron calls every day active, Kalman 1,980 of 2,223 and Granger only 64.
- **Together they mark 89% of days as active.** They ask whether news and returns are linked, and for Apple they usually are. That leaves few quiet days to
  compare with, so article volume is the main rule and the detectors are a second opinion.
- **With the news tone shuffled, the full-sample detectors find nothing** (0% in all 20 shuffles), as they should. The version that uses only earlier days
  is less reliable: 5% on average, and 48% in one shuffle.

**Next: notebook 4 compares the four groups of days.**"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}")
