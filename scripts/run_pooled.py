"""Pooled test over every fetched stock, by the rule in docs/POOLED_TEST_RULE.md.

    python scripts/run_pooled.py

Writes results/pooled_{tests,coefs,buckets,stocks}.parquet. Reports nothing
until MIN_STOCKS stocks are usable, as the rule requires.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.attention import attach_volume_state
from pipeline.features import attach_news_features, build_features_from_timeline
from pipeline.pooled import run_pooled, stock_design
from pipeline.regime import attach_regime
from scripts.fetch_universe import END, START
from scripts.run_pipeline import load_panel, load_timeline

MIN_STOCKS = 30
MIN_DAYS = 1500


def main() -> None:
    universe = pd.read_csv(ROOT / "data" / "universe.csv", keep_default_na=False)
    panels, status = {}, []
    for t in universe["ticker"]:
        if not (ROOT / "data" / "raw" / f"news_{t}_timeline.parquet").exists():
            status.append((t, 0, "no news data yet"))
            continue
        panel, _ = load_panel(t, START, END)
        news, _ = load_timeline(t, START, END, verbose=False)
        p = attach_volume_state(attach_regime(attach_news_features(panel, build_features_from_timeline(news).daily)))
        n = len(stock_design(p, t)[0])
        status.append((t, n, "used" if n >= MIN_DAYS else f"dropped: under {MIN_DAYS} days"))
        if n >= MIN_DAYS:
            panels[t] = p
    stocks = pd.DataFrame(status, columns=["ticker", "days", "status"])
    print(stocks["status"].value_counts().to_string())
    if len(panels) < MIN_STOCKS:
        sys.exit(f"{len(panels)} usable stocks; the rule needs {MIN_STOCKS} before any pooled result is reported.")
    out = run_pooled(panels)
    (ROOT / "results").mkdir(exist_ok=True)
    for name, table in (("tests", out["tests"]), ("coefs", out["coefs"]), ("buckets", out["buckets"]), ("stocks", stocks)):
        table.to_parquet(ROOT / "results" / f"pooled_{name}.parquet", index=False)
    print(f"\n{out['n_stocks']} stocks, {out['n_dates']} dates, {out['n_obs']} stock-days")
    print(out["buckets"].to_string(index=False))
    print(out["tests"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
