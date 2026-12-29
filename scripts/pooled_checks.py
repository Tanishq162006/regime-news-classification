"""Checks around the pooled test. They describe it; they do not replace it.

    python scripts/pooled_checks.py

Two side checks logged in docs/POOLED_TEST_RULE.md before the final run (without BAC,
without thin-news stocks); the rest were added after seeing the result. Writes
results/pooled_checks.parquet, one row per check x contrast.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline.pooled as pooled
from pipeline.attention import attach_volume_state
from pipeline.features import attach_news_features, build_features_from_timeline
from pipeline.regime import attach_regime
from scripts.fetch_universe import END, START
from scripts.run_pipeline import load_panel, load_timeline

THIN = 10  # median articles a day
BETA = "beta_mkt__"
WITHIN_BEAR = {
    "bear active - bear dormant": {BETA + "bear_active": 1, BETA + "bear_dormant": -1},
    "same, minus the bull gap": {BETA + "bear_active": 1, BETA + "bear_dormant": -1, BETA + "bull_active": -1},
}
UNIVERSE = pd.read_csv(ROOT / "data" / "universe.csv", keep_default_na=False).set_index("ticker")["sector"]
PANELS: dict[str, pd.DataFrame] = {}
MEDIAN: dict[str, float] = {}


def load_all() -> None:
    for t in UNIVERSE.index:
        panel, _ = load_panel(t, START, END)
        news, _ = load_timeline(t, START, END, verbose=False)
        MEDIAN[t] = news["vol"].median()
        PANELS[t] = attach_volume_state(attach_regime(attach_news_features(panel, build_features_from_timeline(news).daily)))


def check(job: tuple[str, str, object]) -> pd.DataFrame:
    name, kind, arg = job
    panels, col = PANELS, "news_state_vol"
    saved = pooled.CONTRASTS, pooled.USES_BUCKETS
    if kind == "drop":
        panels = {t: p for t, p in PANELS.items() if t not in arg}
    elif kind == "thin":
        panels = {t: p for t, p in PANELS.items() if MEDIAN[t] >= THIN}
    elif kind == "dates":
        panels = {t: p[(p.index < arg[0]) | (p.index > arg[1])] for t, p in PANELS.items()}
    elif kind == "rule":
        panels = {t: attach_volume_state(p, quantile=arg[0], window=arg[1]) for t, p in PANELS.items()}
    elif kind == "state":
        col = arg
    try:
        if kind == "contrasts":
            pooled.CONTRASTS = arg
            pooled.USES_BUCKETS = {k: [c.split("__")[1] for c in w] for k, w in arg.items()}
        out = pooled.run_pooled(panels, state_col=col, n_boot=500)
    finally:
        pooled.CONTRASTS, pooled.USES_BUCKETS = saved
    return out["tests"].assign(check=name, stocks=out["n_stocks"])


def main() -> None:
    jobs = [("without BAC", "drop", ["BAC"]), (f"without stocks under {THIN} articles a day", "thin", None),
            ("within bear markets", "contrasts", WITHIN_BEAR),
            ("without 15 Feb-30 Apr 2020", "dates", ("2020-02-15", "2020-04-30")),
            ("without 2020", "dates", ("2020-01-01", "2020-12-31")),
            ("without 2022", "dates", ("2022-01-01", "2022-12-31")),
            ("same-day news volume", "state", "news_state_same")]
    jobs += [(f"cut-off {q:.0%}, window {w}", "rule", (q, w)) for w in (60, 120, 250) for q in (0.70, 0.80, 0.90)]
    jobs += [(f"without {s}", "drop", list(g.index)) for s, g in UNIVERSE.groupby(UNIVERSE)]
    with ProcessPoolExecutor(max_workers=4, initializer=load_all) as pool:
        out = pd.concat(pool.map(check, jobs), ignore_index=True)
    out.to_parquet(ROOT / "results" / "pooled_checks.parquet", index=False)
    print(out[["check", "stocks", "hypothesis", "diff", "se", "t", "q"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
