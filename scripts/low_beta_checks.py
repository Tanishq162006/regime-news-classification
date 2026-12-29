"""What drives the low-beta result: checks around scripts/low_beta_test.py, added after it.

    python scripts/low_beta_checks.py      -> results/low_beta_checks.parquet, results/low_beta_episodes.parquet
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline.pooled as pooled
import scripts.low_beta_test as lb
from pipeline.regime import regime_from_benchmark

SECTOR = pd.read_csv(ROOT / "data" / "universe.csv", keep_default_na=False).set_index("ticker")["sector"]
UNSEEN, SEEN = ["2000-2009", "2010-2016"], ["2017-2025"]
JOBS = [("unseen", UNSEEN, {}), ("unseen, without the 2008-09 bear market", UNSEEN, {"skip": "2008-01"}),
        ("unseen, without the years 2008 and 2009", UNSEEN, {"years": [2008, 2009]}),
        ("unseen, market factor only", UNSEEN, {"own": ["const", "mkt_rf"]}),
        ("unseen, without Utilities and Real Estate", UNSEEN, {"sectors": ["Utilities", "Real Estate"]}),
        ("2017-2025", SEEN, {}), ("2017-2025, without the 2020 bear market", SEEN, {"skip": "2020-03"}),
        ("2017-2025, without the year 2020", SEEN, {"years": [2020]}),
        ("2017-2025, market factor only", SEEN, {"own": ["const", "mkt_rf"]}),
        ("2017-2025, without Utilities and Real Estate", SEEN, {"sectors": ["Utilities", "Real Estate"]})]


def run(job: tuple) -> pd.DataFrame:
    name, windows, opt = job

    def design(_p, key, _s):
        d, b = lb.DATA[key]
        if "skip" in opt:
            d = d[~d["episode"].eq(opt["skip"])]
        d = d[~d.index.year.isin(opt.get("years", []))]
        x = d["is_bear"].astype(float)
        common = pd.DataFrame({"a": x, "k0": x * d["mkt_rf"], "k1": x * d["mkt_rf"] * (b - 1.0)})
        return d["y"], d[opt.get("own", lb.OWN)], common, pd.Series(np.where(x > 0, "bear_dormant", "bull_dormant"), index=d.index)

    pooled.stock_design = design
    pooled.CONTRASTS, pooled.USES_BUCKETS = {"k1": {"k1": 1.0}}, {"k1": ["bear_dormant", "bull_dormant"]}
    keys = {k: None for k in lb.DATA if k.split(" ")[1] in windows and SECTOR[k.split(" ")[0]] not in opt.get("sectors", [])}
    o = pooled.run_pooled(keys, n_boot=500)
    return o["tests"].rename(columns={"q": "p"}).assign(check=name, stock_windows=o["n_stocks"])


def episodes() -> pd.DataFrame:
    spy = lb.load_returns()["SPY"].dropna()
    r = regime_from_benchmark(spy)["is_bear"]
    peak, rows = spy.cummax(), []
    for _, g in r[r].groupby((r != r.shift()).cumsum()[r]):
        seg = spy.loc[g.index[0]:g.index[-1]]
        rows.append({"from": g.index[0], "to": g.index[-1], "days": len(g), "deepest_fall": (seg / peak.loc[seg.index] - 1).min(),
                     "daily_vol": spy.pct_change().loc[seg.index].std()})
    return pd.DataFrame(rows)


def main() -> None:
    with ProcessPoolExecutor(max_workers=4, initializer=lb.build) as pool:
        out = pd.concat(pool.map(run, JOBS), ignore_index=True)
    out.to_parquet(ROOT / "results" / "low_beta_checks.parquet", index=False)
    e = episodes()
    e.to_parquet(ROOT / "results" / "low_beta_episodes.parquet", index=False)
    print(out[["check", "diff", "se", "t", "p", "stock_windows"]].round(4).to_string(index=False))
    print(e.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
