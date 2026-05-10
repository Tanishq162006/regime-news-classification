"""Generate notebooks/04_phase3_regression.ipynb."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "04_phase3_regression.ipynb"

nb = nbf.v4.new_notebook()
cells: list = []

cells.append(nbf.v4.new_markdown_cell("""# Phase 3 — 4-bucket conditional regression

Fits the full §3.3 specification:

$$r^{ex}_t = \\sum_{k,n} \\alpha_{k,n} D_{k,n}
          + \\sum_{k,n} \\beta_{k,n} \\text{MKT}_t D_{k,n}
          + \\sum_{k,n} \\theta^{FOMC}_{k,n} \\text{MP}_t D_{k,n}
          + \\sum_{k,n} \\theta^{SUE}_{k,n} \\text{SUE}_t D_{k,n}
          + \\sum_{k,n} \\theta^{news}_{k,n} \\text{sent\\_innov}_t D_{k,n}
          + \\gamma' [\\text{SMB}, \\text{HML}, \\text{MOM}]_t + \\varepsilon_t$$

with HAC standard errors (Newey-West, lags = 5).

Then runs all C(4,2) × 5 = 30 pairwise Wald tests across buckets and
applies a Romano-Wolf stepdown bootstrap for FWER control.

Hypotheses to inspect (design doc §3.3):
- **H1**: β_{bull,active} ≠ β_{bull,dormant}
- **H2**: β_{bear,active} ≫ β_{bull,active}
- **H3**: θ^FOMC_{bear,active} most extreme of the four
- **H4**: θ^news_{·,active} ≫ θ^news_{·,dormant}  (validates the detector)"""))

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
print("panel:", PANEL_PATH, "exists =", PANEL_PATH.exists())"""))

cells.append(nbf.v4.new_code_cell("""from pipeline.regime import attach_regime
from pipeline.regression import run_regression, BUCKETS

panel = pd.read_parquet(PANEL_PATH)
panel.index = pd.to_datetime(panel.index)
if "is_bull" not in panel.columns:
    panel = attach_regime(panel)

result = run_regression(panel, TICKER, hac_lags=5, rw_bootstrap=1000)
print(f"n_obs = {result.n_obs:,}   R² = {result.r2:.4f}")"""))

cells.append(nbf.v4.new_markdown_cell("## 1. Per-bucket sample sizes\n\nWarn on any bucket with n < 100 (under-identified)."))

cells.append(nbf.v4.new_code_cell("""bn = result.bucket_n.copy()
fig, ax = plt.subplots(figsize=(8, 3.5))
colors = ["tab:red" if u else "tab:blue" for u in bn["underidentified"]]
ax.barh(bn["bucket"], bn["n"], color=colors, alpha=0.85)
for i, (n, u) in enumerate(zip(bn["n"], bn["underidentified"])):
    txt = f"{n:,}" + ("  ⚠ <100" if u else "")
    ax.text(n, i, "  " + txt, va="center", fontsize=10)
ax.axvline(100, color="black", lw=0.8, ls="--", label="n=100 threshold")
ax.set_xlabel("trading days in bucket")
ax.set_title(f"{TICKER} — per-bucket sample sizes")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
bn"""))

cells.append(nbf.v4.new_markdown_cell("## 2. Coefficient heatmap (5 panels)\n\nOne panel per coefficient family. Cells show point estimate; color = signed magnitude; annotation includes t-stat in brackets."))

cells.append(nbf.v4.new_code_cell("""coef_table = result.coef_table.copy()
coef_table["bucket"] = pd.Categorical(coef_table["bucket"],
                                      categories=[f"{k}_{n}" for k, n in BUCKETS],
                                      ordered=True)

coef_families = ["alpha", "beta_mkt", "theta_fomc", "theta_sue", "theta_news"]
fig, axes = plt.subplots(1, 5, figsize=(20, 4.5), sharey=True)

for ax, fam in zip(axes, coef_families):
    sub = coef_table[coef_table["coef"] == fam].sort_values("bucket")
    grid = sub.pivot(index="bucket", columns="coef", values="estimate")
    annot = sub.apply(lambda r: f"{r['estimate']:.4g}\\n(t={r['t']:.2f})", axis=1).to_frame()
    annot.index = sub["bucket"]
    annot.columns = [fam]
    sns.heatmap(grid, annot=annot.values, fmt="", center=0, cmap="RdBu_r",
                cbar=False, linewidths=0.5, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(fam)

plt.suptitle(f"{TICKER} — 4-bucket conditional coefficients (HAC SE)", y=1.02)
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 3. Pairwise Wald tests (with Romano-Wolf q-values)\n\nFor each coefficient family we test all 6 bucket pairs. q-values are FWER-controlled via stepdown bootstrap."))

cells.append(nbf.v4.new_code_cell("""pairs = result.pairs.copy()
pairs["sig"] = pairs["rw_qvalue"].map(lambda q: "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "")

# Compact heatmap: rows = (bucket_a, bucket_b), cols = coefficient family, value = signed t
pairs["pair"] = pairs["bucket_a"] + " vs " + pairs["bucket_b"]
heat_t = pairs.pivot_table(index="pair", columns="coef", values="t_stat")
heat_q = pairs.pivot_table(index="pair", columns="coef", values="rw_qvalue")

# Annotate cells with "t (q)"
annot = heat_t.copy().astype(object)
for r in heat_t.index:
    for c in heat_t.columns:
        t = heat_t.loc[r, c]
        q = heat_q.loc[r, c]
        if pd.isna(t):
            annot.loc[r, c] = ""
        else:
            star = " ***" if q < 0.001 else " **" if q < 0.01 else " *" if q < 0.05 else ""
            annot.loc[r, c] = f"{t:.1f}\\n(q={q:.2f}){star}"

fig, ax = plt.subplots(figsize=(11, 6.5))
sns.heatmap(heat_t, annot=annot.values, fmt="", center=0, cmap="RdBu_r",
            cbar_kws={"label": "t-stat (positive → bucket_a > bucket_b)"},
            linewidths=0.5, ax=ax)
ax.set_title(f"{TICKER} — pairwise Wald tests with Romano-Wolf q-values\\n* q<.05  ** q<.01  *** q<.001")
ax.set_xlabel("coefficient family")
ax.set_ylabel("bucket pair")
plt.tight_layout()
plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("## 4. Hypothesis check (H1 / H2 / H3 / H4)"))

cells.append(nbf.v4.new_code_cell("""def lookup_pair(coef, a, b):
    m = (pairs["coef"] == coef) & (pairs["bucket_a"] == a) & (pairs["bucket_b"] == b)
    if m.sum():
        return pairs.loc[m].iloc[0]
    m2 = (pairs["coef"] == coef) & (pairs["bucket_a"] == b) & (pairs["bucket_b"] == a)
    row = pairs.loc[m2].iloc[0].copy()
    row["diff"] = -row["diff"]
    row["t_stat"] = -row["t_stat"]
    return row

def fmt(row, label):
    print(f"  {label:50s} diff={row['diff']:+.4g}  t={row['t_stat']:+.2f}  q={row['rw_qvalue']:.4f}")

print("H1: β_mkt  bull_active vs bull_dormant")
fmt(lookup_pair("beta_mkt", "bull_active", "bull_dormant"), "β_bull_active − β_bull_dormant")

print("H2: β_mkt  bear_active vs bull_active  (expect bear > bull)")
fmt(lookup_pair("beta_mkt", "bear_active", "bull_active"), "β_bear_active − β_bull_active")

print("H3: θ_FOMC  bear_active vs others (expect bear_active most extreme)")
for other in ["bull_active", "bull_dormant", "bear_dormant"]:
    fmt(lookup_pair("theta_fomc", "bear_active", other), f"θ_FOMC bear_active − {other}")

print("H4: θ_news  active vs dormant within each regime (expect active >> dormant)")
fmt(lookup_pair("theta_news", "bull_active", "bull_dormant"), "θ_news bull_active − bull_dormant")
fmt(lookup_pair("theta_news", "bear_active", "bear_dormant"), "θ_news bear_active − bear_dormant")"""))

cells.append(nbf.v4.new_markdown_cell("""## Phase 3 takeaways

The 4-bucket × 5-coefficient design produces a 23-parameter HAC-OLS spec
(20 interactions + 3 controls). With a real news corpus in place, inspect:

- Per-bucket sample sizes — flag any bucket with n < 100 as under-identified.
- H1: β_mkt(bull,active) ≠ β_mkt(bull,dormant) — does market loading shift across news states within the same regime?
- H2: β_mkt(bear,active) ≫ β_mkt(bull,active) — news-driven amplification interacting with bear regimes?
- H3: θ_FOMC(bear,active) most extreme of the four — macro shocks landing hardest when bear + news-driven?
- H4: θ_news(·,active) ≫ θ_news(·,dormant) — does the detector validate itself by construction?
- Romano-Wolf q-values give FWER-controlled significance across the 6 pairwise tests per coefficient family.

**Phase 3 also ships a Streamlit app**: `streamlit run app.py` — sidebar parameter controls + 6-panel main view (price chart, time-varying β, coefficient heatmap, Wald table, validation summary, bucket sizes)."""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w") as f:
    nbf.write(nb, f)
print(f"wrote {OUT}")
