"""Generate notebooks/04_phase3_regression.ipynb."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "04_phase3_regression.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []

cells.append(nbf.v4.new_markdown_cell("""# 4. Does Apple behave differently after unusual news?

We now have four groups of days: bull or bear market, with or without unusual news the day before. One regression gives
each group its own beta (how much Apple moves with the market) and its own reaction to rate changes, earnings and news tone.
Then we test whether the groups differ.

These notebooks walk through one stock, Apple. The main result uses 55 stocks and is in
[`docs/POOLED_RESULTS.md`](../docs/POOLED_RESULTS.md).

The regression:

$$r^{ex}_t = \\sum_{k,n} \\alpha_{k,n} D_{k,n}
          + \\sum_{k,n} \\beta_{k,n} \\text{MKT}_t D_{k,n}
          + \\sum_{k,n} \\theta^{FOMC}_{k,n} \\text{MP}_t D_{k,n}
          + \\sum_{k,n} \\theta^{SUE}_{k,n} \\text{SUE}_t D_{k,n}
          + \\sum_{k,n} \\theta^{news}_{k,n} \\text{sent\\_innov}_t D_{k,n}
          + \\gamma' [\\text{SMB}, \\text{HML}, \\text{MOM}]_t + \\varepsilon_t$$

with HAC standard errors (Newey-West, lags = 5).

Then compares buckets with up to C(4,2) × 5 = 30 pairwise Wald tests and
applies a Romano-Wolf stepdown correction for FWER control. The null distribution
comes from a studentized block wild bootstrap: residuals are sign-flipped in blocks
of 10 days, the model is refit, and each contrast is divided by its own HAC SE.
Two q-values are reported: `rw_qvalue` within a coefficient family and
`rw_qvalue_all` across every tested contrast.

**News states**, in the order shown:
1. **Volume, previous day** (`_vol`) — the main result. Active if the stock's share of all
   GDELT articles on day *t*-1 was above the 80th percentile of the 60 days before.
   Fixed in `docs/NEWS_STATE_RULE.md` before it was run.
2. **Volume, same day** (`_same`) — descriptive. Large price moves create same-day news.
3. **Detectors, full-sample** — robustness, descriptive (Kalman, Granger, Bai-Perron).
4. **Detectors, one-sided** (`_rt`) — robustness, using only earlier days.

**Sample.** Only days with a defined news state enter. GDELT starts in 2017, so
2010–2016 is left out rather than counted as dormant. The one-sided detector state
also needs about two years of history first, and its regression uses `sent_innov_rt`.
The other three use `sent_innov`. The regime is lagged one day.

**Event counts.** θ_SUE is identified by earnings days and θ_FOMC by FOMC days on
which the target rate changed. A coefficient is marked unreliable, and not tested,
if its bucket has fewer than 100 days or, for these two, fewer than 10 such events.

**Sign of θ_FOMC.** `mp_surprise` is the change in the target rate, positive =
tightening. A negative θ_FOMC means the stock falls when rates rise.

Hypotheses, as fixed in `docs/NEWS_STATE_RULE.md`. Supported means the expected sign
and a within-family q below 0.05 under the main rule:
- **H1**: β_{bull,active} > β_{bull,dormant}
- **H2**: β_{bear,active} > β_{bull,active}
- **H3**: θ^FOMC_{bear,active} vs θ^FOMC_{bear,dormant}, only if both have 10 rate changes
- **H4**: θ^news_{bull,active} > θ^news_{bull,dormant}, and the same in bear

**H4.** The volume state is not selected on the return–news slope, so it is a fair test.
The one-sided detector state is a check on it. Full-sample detector labels are chosen
where the slope is significant, so a gap in θ^news is partly built in there."""))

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
PANEL_PATH = ROOT / "data" / "processed" / f"{TICKER}_panel_full.parquet"
print("panel:", PANEL_PATH.relative_to(ROOT), "| exists:", PANEL_PATH.exists())"""))

cells.append(nbf.v4.new_code_cell("""from pipeline.regime import attach_regime
from pipeline.regression import run_regression, BUCKETS

panel = pd.read_parquet(PANEL_PATH)
panel.index = pd.to_datetime(panel.index)
if "is_bull" not in panel.columns:
    panel = attach_regime(panel)
assert "news_state_vol" in panel.columns, (
    f"{PANEL_PATH} predates the volume news state. "
    f"Run: python scripts/run_pipeline.py --ticker {TICKER}"
)

STATES = {
    "volume, previous day (main)": "news_state_vol",
    "volume, same day (descriptive)": "news_state_same",
    "detectors, full-sample (robustness)": "news_state",
    "detectors, one-sided (robustness)": "news_state_rt",
}
results = {
    label: run_regression(panel, TICKER, hac_lags=5, rw_bootstrap=1000, state_col=col)
    for label, col in STATES.items()
}
for label, r in results.items():
    print(f"{label:36s} n_obs = {r.n_obs:,}   R² = {r.r2:.4f}")"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Per-bucket sample sizes and event counts\n\nBuckets with n < 100 are under-identified. `n_earnings` and `n_fomc_moves` are the days that identify θ_SUE and θ_FOMC."))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharey=True)
for ax, (label, r) in zip(axes.flat, results.items()):
    bn = r.bucket_n
    colors = ["tab:red" if u else "tab:blue" for u in bn["underidentified"]]
    ax.barh(bn["bucket"], bn["n"], color=colors, alpha=0.85)
    for i, row in enumerate(bn.itertuples()):
        ax.text(row.n, i, f"  {row.n:,}d, {row.n_earnings} earn, {row.n_fomc_moves} rate chg",
                va="center", fontsize=9)
    ax.set_xlim(0, bn["n"].max() * 1.8)
    ax.axvline(100, color="black", lw=0.8, ls="--", label="n=100 threshold")
    ax.set_xlabel("trading days in bucket")
    ax.set_title(f"{TICKER} — {label}")
axes[0, 0].legend(loc="lower right")
plt.tight_layout()
plt.show()
pd.concat({label: r.bucket_n.set_index("bucket") for label, r in results.items()})"""))

cells.append(nbf.v4.new_markdown_cell("## 2. Coefficient heatmap (5 panels)\n\nOne row of panels per news state (main result on top), one panel per coefficient family. Cells show the point estimate and t-stat; color = signed magnitude. Grey cells are unreliable (too few days or events) and should not be interpreted."))

cells.append(nbf.v4.new_code_cell("""buckets = [f"{k}_{n}" for k, n in BUCKETS]
coef_families = ["alpha", "beta_mkt", "theta_fomc", "theta_sue", "theta_news"]
fig, axes = plt.subplots(len(results), 5, figsize=(20, 4.5 * len(results)), sharey=True)

for axrow, (label, r) in zip(axes, results.items()):
    for ax, fam in zip(axrow, coef_families):
        sub = r.coef_table[r.coef_table["coef"] == fam].set_index("bucket").reindex(buckets)
        shown = sub["estimate"].where(sub["reliable"].astype(bool))
        lim = shown.abs().max()
        lim = lim if lim > 0 else 1.0  # also covers all-NaN
        ax.set_facecolor("lightgrey")  # shows through where a cell is masked
        sns.heatmap(shown.to_frame(fam), mask=shown.isna().to_frame(fam), cmap="RdBu_r",
                    vmin=-lim, vmax=lim, cbar=False, linewidths=0.5, ax=ax)
        for i, (_, row) in enumerate(sub.iterrows()):
            text = "not estimated" if pd.isna(row["estimate"]) else f"{row['estimate']:.4g}\\n(t={row['t']:.2f})"
            dark = pd.notna(shown.iloc[i]) and abs(shown.iloc[i]) > 0.6 * lim
            ax.text(0.5, i + 0.5, text, ha="center", va="center", fontsize=10,
                    color="white" if dark else "dimgrey" if pd.isna(shown.iloc[i]) else "black")
        ax.set_xlabel("")
        ax.set_ylabel(label if fam == coef_families[0] else "")
        ax.set_title(fam)

plt.suptitle(f"{TICKER} — 4-bucket conditional coefficients (HAC SE)", y=1.02)
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Pairwise Wald tests (with Romano-Wolf q-values)\n\nFor each coefficient family we compare all 6 bucket pairs. Stars use `rw_qvalue`, which controls FWER within a family. Pairs with an unreliable coefficient on either side are not tested and stay blank."))

cells.append(nbf.v4.new_code_cell("""def stars(q):
    return " ***" if q < 0.001 else " **" if q < 0.01 else " *" if q < 0.05 else ""

fig, axes = plt.subplots(2, 2, figsize=(20, 13), sharey=True)
for ax, (label, r) in zip(axes.flat, results.items()):
    pairs = r.pairs.copy()
    pairs["pair"] = pairs["bucket_a"] + " vs " + pairs["bucket_b"]
    pairs["t_stat"] = pairs["t_stat"].where(pairs["testable"])
    heat_t = pairs.pivot(index="pair", columns="coef", values="t_stat")[coef_families]
    heat_q = pairs.pivot(index="pair", columns="coef", values="rw_qvalue")[coef_families]
    annot = heat_t.astype(object)
    for i in heat_t.index:
        for c in heat_t.columns:
            t, q = heat_t.loc[i, c], heat_q.loc[i, c]
            annot.loc[i, c] = "" if pd.isna(q) else f"{t:.1f}\\n(q={q:.2f}){stars(q)}"
    lim = heat_t.abs().max().max()
    lim = lim if lim > 0 else 1.0
    ax.set_facecolor("lightgrey")
    sns.heatmap(heat_t, mask=heat_t.isna(), annot=annot.to_numpy(), fmt="", cmap="RdBu_r",
                vmin=-lim, vmax=lim, linewidths=0.5, ax=ax,
                cbar_kws={"label": "t-stat (positive → bucket_a > bucket_b)"})
    ax.set_title(f"{TICKER} — {label}\\n* q<.05  ** q<.01  *** q<.001")
    ax.set_xlabel("coefficient family")
    ax.set_ylabel("bucket pair")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 4. Hypothesis check (H1 / H2 / H3 / H4)\n\nThe first block is the test. The others are descriptive or robustness checks. The signs in brackets are the expected ones."))

cells.append(nbf.v4.new_code_cell("""def lookup_pair(pairs, coef, a, b):
    m = (pairs["coef"] == coef) & (pairs["bucket_a"] == a) & (pairs["bucket_b"] == b)
    if m.sum():
        return pairs.loc[m].iloc[0]
    m2 = (pairs["coef"] == coef) & (pairs["bucket_a"] == b) & (pairs["bucket_b"] == a)
    row = pairs.loc[m2].iloc[0].copy()
    row["diff"] = -row["diff"]
    row["t_stat"] = -row["t_stat"]
    return row

def fmt(row, label):
    if not row["testable"]:
        print(f"  {label:50s} not testable (too few days or events)")
        return
    print(f"  {label:50s} diff={row['diff']:+.4g}  t={row['t_stat']:+.2f}  "
          f"q={row['rw_qvalue']:.4f}  q_all={row['rw_qvalue_all']:.4f}")

for version, r in results.items():
    p = r.pairs
    print("=" * 20, version, "=" * 20)
    print("H1: β_mkt  bull_active vs bull_dormant  (expect > 0)")
    fmt(lookup_pair(p, "beta_mkt", "bull_active", "bull_dormant"), "β_bull_active − β_bull_dormant")

    print("H2: β_mkt  bear_active vs bull_active  (expect > 0)")
    fmt(lookup_pair(p, "beta_mkt", "bear_active", "bull_active"), "β_bear_active − β_bull_active")

    print("H3: θ_FOMC  bear_active vs bear_dormant  (needs 10 rate changes in both)")
    fmt(lookup_pair(p, "theta_fomc", "bear_active", "bear_dormant"), "θ_FOMC bear_active − bear_dormant")

    note = "  [cannot test H4]" if STATES[version] == "news_state" else ""
    print(f"H4: θ_news  active vs dormant within each regime  (expect > 0){note}")
    fmt(lookup_pair(p, "theta_news", "bull_active", "bull_dormant"), "θ_news bull_active − bull_dormant")
    fmt(lookup_pair(p, "theta_news", "bear_active", "bear_dormant"), "θ_news bear_active − bear_dormant")
    print()"""))

cells.append(nbf.v4.new_markdown_cell("""## What we see

Under the main rule, **nothing is significant for Apple**:

- **H1, beta after unusual news in a bull market:** no difference (-0.007, q = 0.93).
- **H2, bear against bull markets:** can't be tested, because there are only 87 active days in bear markets and we need 100.
- **H3, interest rates:** can't be tested. There were 2 rate changes on active bear-market days and we need 10.
- **H4, news tone:** the reaction is a little stronger on active days (+0.011), but that could easily be chance (q = 0.53). In bear markets it can't be tested.

The other definitions don't give a consistent picture. With same-day news, beta looks higher (+0.22) but isn't significant (q = 0.07). With the detectors that use only earlier
days, it is significantly *lower* (-0.27, q = 0.006), the opposite of H1.

One stock isn't enough to settle this, which is why the main test uses 55. There, unusual news doesn't change beta the next day either:
[`docs/POOLED_RESULTS.md`](../docs/POOLED_RESULTS.md).

A note on reading the tables: a negative `theta_fomc` means the stock falls when rates rise. `rw_qvalue` adjusts for the tests within one family of coefficients,
and `rw_qvalue_all` for all tests together.

To try other settings or stocks, run `streamlit run app.py`."""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}")
