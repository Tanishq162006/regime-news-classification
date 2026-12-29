"""Where the bear-market rise in beta comes from: by sector, by the stock's usual beta, by stock.

    python scripts/regime_by_sector.py

Added after the pooled result; describes it. Thirds are sorted on the beta from a
market-only regression over the stock's whole sample. Writes
results/regime_by_sector.parquet and results/regime_by_stock.parquet.
"""
import os
import sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pipeline.pooled as pooled
import scripts.pooled_checks as pc
from pipeline.regression import run_regression
B = "beta_mkt__"
C = {"bear dormant - bull dormant": {B + "bear_dormant": 1}, "bear active - bull active": {B + "bear_active": 1, B + "bull_active": -1},
     "bear active - bear dormant": {B + "bear_active": 1, B + "bear_dormant": -1}, "bull active - bull dormant": {B + "bull_active": 1}}


def run(job):
    name, keep, *cut = job  # cut: first and last day to leave out
    pooled.CONTRASTS = C
    pooled.USES_BUCKETS = {k: [c.split("__")[1] for c in w] for k, w in C.items()}
    panels = {t: pc.PANELS[t] for t in keep}
    if cut:
        panels = {t: p[(p.index < cut[0]) | (p.index > cut[1])] for t, p in panels.items()}
    o = pooled.run_pooled(panels, n_boot=500)
    return o["tests"].assign(group=name, stocks=len(keep))

def beta(t):
    c = run_regression(pc.PANELS[t], t, rw_bootstrap=50, state_col="news_state_vol").coef_table
    y, Z, _, _ = pooled.stock_design(pc.PANELS[t], t)
    b = c[c.coef == "beta_mkt"].set_index("bucket").estimate.rename(t)
    b["overall"] = np.polyfit(Z["mkt_rf"], y, 1)[0]
    return b


def main() -> None:
    U = pc.UNIVERSE
    with ProcessPoolExecutor(6, initializer=pc.load_all) as ex:
        b = pd.DataFrame(list(ex.map(beta, U.index)))
        low = list(b.overall.sort_values().index)
        jobs = [("all", list(U.index))] + [(s, list(g.index)) for s, g in U.groupby(U)]
        jobs += [("without Utilities and Real Estate", list(U[~U.isin(["Utilities", "Real Estate"])].index)),
                 ("lowest-beta third", low[:18]), ("middle third", low[18:37]), ("highest-beta third", low[37:]),
                 ("all, without the 2020 bear market", list(U.index), "2020-03-10", "2020-05-26"),
                 ("all, without 2020", list(U.index), "2020-01-01", "2020-12-31")]
        a = pd.concat(ex.map(run, jobs), ignore_index=True)
    b["sector"] = U
    a.to_parquet(ROOT / "results" / "regime_by_sector.parquet", index=False)
    b.rename_axis("ticker").reset_index().to_parquet(ROOT / "results" / "regime_by_stock.parquet", index=False)
    print(a[["group", "stocks", "hypothesis", "diff", "se", "t"]].round(3).to_string(index=False))
    print(b.round(3).to_string())


if __name__ == "__main__":
    main()
