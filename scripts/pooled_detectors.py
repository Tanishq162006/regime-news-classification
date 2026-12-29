"""Pooled test with the detector news states, by the rule in docs/POOLED_TEST_RULE.md.

    python scripts/pooled_detectors.py

A robustness check on the news-volume state. Every run uses the same stock-days: those on
which both the one-sided detector state and the news-volume state are defined. Writes
results/pooled_detectors.parquet (one row per state x contrast) and
results/pooled_detector_shares.parquet (share of active days per stock).
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline.pooled as pooled
import scripts.pooled_checks as checks
from pipeline.detectors import attach_news_states

STATES = {
    "news volume, same days": "news_state_vol",
    "detector vote, one-sided": "news_state_rt",
    "Kalman alone, one-sided": "det_kalman_rt",
    "Granger alone, one-sided": "det_granger_rt",
    "Bai-Perron alone, one-sided": "det_bai_perron_rt",
    "detector vote, full sample": "news_state",
}
WITHIN_BEAR = {"bear active - bear dormant": checks.WITHIN_BEAR["bear active - bear dormant"]}


def label(ticker: str) -> tuple[str, pd.DataFrame]:
    with contextlib.redirect_stdout(io.StringIO()):
        p = attach_news_states(checks.PANELS[ticker], f"ret_{ticker.lower()}")
    return ticker, p[p["news_eligible_rt"] & p["news_eligible_vol"]]


def run(job: tuple[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    name, panels = job
    main = pooled.run_pooled(panels, state_col=STATES[name], n_boot=1000)
    saved = pooled.CONTRASTS, pooled.USES_BUCKETS
    try:  # not one of H1-H4, so kept out of their family
        pooled.CONTRASTS = WITHIN_BEAR
        pooled.USES_BUCKETS = {k: [c.split("__")[1] for c in w] for k, w in WITHIN_BEAR.items()}
        extra = pooled.run_pooled(panels, state_col=STATES[name], n_boot=1000)
    finally:
        pooled.CONTRASTS, pooled.USES_BUCKETS = saved
    b = main["buckets"].set_index("bucket")["stock_days"]
    return pd.concat([main["tests"], extra["tests"]]).assign(
        state=name, stocks=main["n_stocks"], dates=main["n_dates"], stock_days=main["n_obs"], **b.to_dict())


def main() -> None:
    with ProcessPoolExecutor(max_workers=6, initializer=checks.load_all) as pool:
        panels = dict(pool.map(label, checks.UNIVERSE.index))
    shares = pd.DataFrame({name: {t: p[col].astype(bool).mean() for t, p in panels.items()} for name, col in STATES.items()})
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = pd.concat(pool.map(run, [(name, panels) for name in STATES]), ignore_index=True)
    out.to_parquet(ROOT / "results" / "pooled_detectors.parquet", index=False)
    shares.rename_axis("ticker").reset_index().to_parquet(ROOT / "results" / "pooled_detector_shares.parquet", index=False)
    print(shares.describe().T[["min", "25%", "50%", "75%", "max"]].round(3).to_string())
    print(out.drop(columns=["stocks", "testable"]).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
