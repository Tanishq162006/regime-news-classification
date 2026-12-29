"""Robustness grid fixed in docs/NEWS_STATE_RULE.md: every cell is reported.

    python scripts/robustness_grid.py --tickers AAPL,JPM

Varies the news-volume cut-off and window, and adds the same-day version and the
two detector states. Writes results/robustness_grid.parquet, one row per
ticker x version x hypothesis.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per process; stocks run in parallel
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.attention import QUANTILE, WINDOW, attach_volume_state
from pipeline.regression import run_regression

# (name, coefficient, bucket expected to be larger, bucket compared with)
HYPOTHESES = [
    ("H1", "beta_mkt", "bull_active", "bull_dormant"),
    ("H2", "beta_mkt", "bear_active", "bull_active"),
    ("H3", "theta_fomc", "bear_active", "bear_dormant"),
    ("H4 bull", "theta_news", "bull_active", "bull_dormant"),
    ("H4 bear", "theta_news", "bear_active", "bear_dormant"),
]


def hypothesis_rows(result) -> list[dict]:
    rows = []
    pairs = result.pairs.set_index(["coef", "bucket_a", "bucket_b"])
    for name, coef, hi, lo in HYPOTHESES:
        flip = (coef, hi, lo) not in pairs.index
        r = pairs.loc[(coef, lo, hi) if flip else (coef, hi, lo)]
        sign = -1 if flip else 1
        rows.append({"hypothesis": name, "diff": sign * r["diff"], "t": sign * r["t_stat"],
                     "q": r["rw_qvalue"], "q_all": r["rw_qvalue_all"], "testable": bool(r["testable"])})
    return rows


def grid(ticker: str) -> pd.DataFrame:
    panel = pd.read_parquet(ROOT / "data" / "processed" / f"{ticker}_panel_full.parquet")
    versions = [(f"volume q{q:.0%} w{w}", attach_volume_state(panel, window=w, quantile=q), "news_state_vol")
                for w in (WINDOW, 120, 250) for q in (0.70, QUANTILE, 0.90)]
    versions += [("same-day volume", panel, "news_state_same"),
                 ("detectors, full-sample", panel, "news_state"),
                 ("detectors, one-sided", panel, "news_state_rt")]
    rows = []
    for name, p, col in versions:
        res = run_regression(p, ticker, state_col=col)
        n = res.bucket_n.set_index("bucket")["n"]
        active = (n["bull_active"] + n["bear_active"]) / n.sum()
        rows += [{"ticker": ticker, "version": name, "active_share": active, **r} for r in hypothesis_rows(res)]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", required=True)
    tickers = [t.strip().upper() for t in ap.parse_args().tickers.split(",")]
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = pd.concat(pool.map(grid, tickers), ignore_index=True)
    path = ROOT / "results" / "robustness_grid.parquet"
    path.parent.mkdir(exist_ok=True)
    out.to_parquet(path, index=False)
    print(f"wrote {path} ({len(out)} rows)")
