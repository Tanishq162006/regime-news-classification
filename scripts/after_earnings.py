"""Beta on and after earnings days. Rule: docs/EARNINGS_RULE.md.

    python scripts/after_earnings.py   -> results/after_earnings.parquet, results/after_earnings_days.parquet
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline.pooled as pooled
import scripts.pooled_checks as checks
from pipeline.regression import MAX_ABS_SUE

MAIN_DESIGN = pooled.stock_design
TWO = {"day0": (0, 0), "after": (1, 5)}
SPLIT = {"day0": (0, 0), "day1": (1, 1), "days2_5": (2, 5)}
DAYS = {f"d{k}": (k, k) for k in range(-5, 11)}
# name -> (windows, news terms, first day, last day, keep extreme surprises, years left out)
JOBS = {
    "test": (TWO, True, "2017", "2025", False, []),
    "day 1 and days 2-5": (SPLIT, True, "2017", "2025", False, []),
    "each day": (DAYS, True, "2017", "2025", False, []),
    "extreme surprises kept": (TWO, True, "2017", "2025", True, []),
    "without 2020": (TWO, True, "2017", "2025", False, [2020]),
    "no news terms, 2017-2025": (TWO, False, "2017", "2025", False, []),
    "no news terms, 2010-2016": (TWO, False, "2010", "2016", False, []),
    "no news terms, 2010-2025": (TWO, False, "2010", "2025", False, []),
    "no news terms, 2010-2025, day 1 and days 2-5": (SPLIT, False, "2010", "2025", False, []),
}


def event_day(is_earnings: pd.Series) -> pd.Series:
    """Trading days since the last announcement (0 to 10) or until the next one (-5 to -1); NaN elsewhere."""
    n = np.arange(len(is_earnings))
    at = pd.Series(np.where(is_earnings, n, np.nan), index=is_earnings.index)
    since, until = n - at.ffill(), n - at.bfill()
    return since.where(since <= 10).fillna(until.where(until >= -5))


def plain_design(panel: pd.DataFrame, ticker: str, _state: str) -> tuple:
    """The pooled design without news: own betas and factor loadings, common bear-market shifts and event terms."""
    df = panel[(panel["is_bull"] | panel["is_bear"]) & ~(panel["sue"].abs() > MAX_ABS_SUE)].copy()
    df["y"] = df[f"ret_{ticker.lower()}"] - df["rf"]
    df = df.dropna(subset=["y", "mkt_rf", "smb", "hml", "mom", "mp_surprise"])
    df["const"] = 1.0
    bear, sue = df["is_bear"].astype(float), df["sue"].fillna(0.0)
    common = pd.DataFrame({"alpha__bear": bear, "beta__bear": bear * df["mkt_rf"]})
    for name, d in (("bull", 1 - bear), ("bear", bear)):
        common[f"fomc__{name}"], common[f"sue__{name}"] = d * df["mp_surprise"], d * sue
    bucket = pd.Series(np.where(df["is_bear"], "bear_dormant", "bull_dormant"), index=df.index)
    return df["y"], df[["const", "mkt_rf", "smb", "hml", "mom"]], common, bucket


def run(name: str) -> pd.DataFrame:
    windows, news, first, last, keep, out = JOBS[name]
    if not checks.PANELS:
        checks.load_all()
    panels = {}
    for t, p in checks.PANELS.items():
        p = p.assign(event_day=event_day(p["is_earnings"])).loc[first:last]
        if keep:
            p = p.assign(sue=p["sue"].where(~(p["sue"].abs() > MAX_ABS_SUE), 0.0))
        panels[t] = p[~p.index.year.isin(out)]
    dates: dict[str, set] = {w: set() for w in windows}
    size = dict.fromkeys(windows, 0)

    def design(panel, ticker, state):
        y, own, common, bucket = (MAIN_DESIGN if news else plain_design)(panel, ticker, state)
        day = panel["event_day"].reindex(y.index)
        for w, (a, b) in windows.items():
            d = day.between(a, b)
            dates[w] |= set(y.index[d])
            size[w] += int(d.sum())
            common[f"alpha__{w}"], common[f"beta__{w}"] = d.astype(float), d * own["mkt_rf"]
        return y, own, common, bucket

    pooled.stock_design = design
    pooled.CONTRASTS = {w: {f"beta__{w}": 1.0} for w in windows}
    pooled.USES_BUCKETS = {w: ["bull_dormant"] for w in windows}
    o = pooled.run_pooled(panels, n_boot=1000)
    t = o["tests"].rename(columns={"hypothesis": "window"})
    return t.assign(run=name, stock_days=t["window"].map(size), dates=t["window"].map(lambda w: len(dates[w])),
                    lo=t["diff"] - 1.96 * t["se"], hi=t["diff"] + 1.96 * t["se"], n_obs=o["n_obs"])


def main() -> None:
    with ProcessPoolExecutor(max_workers=5) as pool:
        r = pd.concat(list(pool.map(run, JOBS)), ignore_index=True)
    r[r["run"] != "each day"].to_parquet(ROOT / "results" / "after_earnings.parquet", index=False)
    r[r["run"] == "each day"].to_parquet(ROOT / "results" / "after_earnings_days.parquet", index=False)
    cols = ["run", "window", "diff", "lo", "hi", "t", "q", "stock_days", "dates", "n_obs"]
    print(r[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
