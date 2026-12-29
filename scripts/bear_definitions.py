"""Low-beta and news results under other bear-market definitions. Rule: docs/LOW_BETA_RULE.md (Changes).

    python scripts/bear_definitions.py      -> results/bear_definitions.parquet, results/bear_definitions_news.parquet
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline.pooled as pooled
import scripts.low_beta_test as lb
import scripts.pooled_checks as checks
from pipeline.regime import RegimeParams, regime_from_benchmark

SETTINGS: dict[str, RegimeParams | None] = {
    f"fall {d}%, rise {r}%": RegimeParams(drawdown=d / 100, recovery=r / 100) for d in (10, 15, 20) for r in (15, 20, 25)}
SETTINGS["fall 15%, rise 20%, no average"] = RegimeParams(require_above_ma=False)
SETTINGS["below the 200-day average"] = None
PERIODS = {"2000-2016": (["2000-2009", "2010-2016"], [2008, 2009]), "2017-2025": (["2017-2025"], [2020])}
DESIGN, CONTRASTS, USES = pooled.stock_design, pooled.CONTRASTS, pooled.USES_BUCKETS


def regime(spy: pd.Series, setting: str) -> pd.DataFrame:
    params = SETTINGS[setting]
    if params is not None:
        return regime_from_benchmark(spy, params)
    ma = spy.rolling(200, min_periods=200).mean()
    out = pd.DataFrame({"is_bull": spy >= ma, "is_bear": spy < ma})
    return out.shift(1, fill_value=False)


@lru_cache(maxsize=1)
def stock_data(setting: str) -> dict:
    lb.DATA, lb.STOCKS = {}, []
    lb.regime_from_benchmark = lambda spy: regime(spy.dropna(), setting)
    lb.build()
    return lb.DATA


def low_beta(job: tuple[str, str, bool]) -> dict:
    setting, period, drop = job
    windows, years = PERIODS[period]
    data = {k: v for k, v in stock_data(setting).items() if k.split(" ")[1] in windows}
    if drop:
        data = {k: (d[~d.index.year.isin(years)], b) for k, (d, b) in data.items()}
    lb.DATA, lb.ONLY = data, None
    pooled.stock_design = lb.design
    pooled.CONTRASTS, pooled.USES_BUCKETS = {"k1": {"k1": 1.0}}, {"k1": ["bear_dormant", "bull_dormant"]}
    o = pooled.run_pooled({k: None for k in data}, n_boot=1000)
    r, b = o["tests"].iloc[0], o["buckets"].set_index("bucket")
    return {"setting": setting, "period": period, "crash_years": "out" if drop else "in", "k1": r["diff"], "se": r["se"], "t": r["t"],
            "p": r["q"], "testable": r["testable"], "bear_dates": b.loc["bear_dormant", "dates"], "dates": o["n_dates"]}


def low_beta_runs(setting: str) -> list[dict]:
    return [low_beta((setting, p, d)) for p in PERIODS for d in (False, True)]


def news(job: tuple[str, bool]) -> pd.DataFrame:
    setting, earnings = job
    pooled.stock_design, pooled.CONTRASTS, pooled.USES_BUCKETS = DESIGN, CONTRASTS, USES
    if not checks.PANELS:
        checks.load_all()
    reg = regime(lb.load_returns()["SPY"].dropna(), setting)
    panels = {t: p.assign(**{c: reg[c].reindex(p.index, fill_value=False) for c in reg}) for t, p in checks.PANELS.items()}
    if not earnings:  # added after the result, to see whether H4 rests on earnings days
        panels = {t: p[~p["is_earnings"].astype(bool)] for t, p in panels.items()}
    o = pooled.run_pooled(panels, n_boot=1000 if earnings else 500)
    c = o["coefs"].set_index("coef")
    return o["tests"].assign(setting=setting, earnings_days="in" if earnings else "out", bear_dormant_shift=c.loc["beta_mkt__bear_dormant", "estimate"],
                             bear_dormant_t=c.loc["beta_mkt__bear_dormant", "t"])


def main() -> None:
    lb.load_returns()  # downloads once if needed
    with ProcessPoolExecutor(max_workers=6) as pool:
        a, b = pool.map(low_beta_runs, SETTINGS), pool.map(news, [(s, e) for e in (True, False) for s in SETTINGS])
        a, b = pd.DataFrame([row for rows in a for row in rows]), pd.concat(list(b), ignore_index=True)
    a.to_parquet(ROOT / "results" / "bear_definitions.parquet", index=False)
    b.to_parquet(ROOT / "results" / "bear_definitions_news.parquet", index=False)
    print(a.round(4).to_string(index=False))
    print(b[b["testable"]].pivot(index=["setting"], columns=["earnings_days", "hypothesis"], values="q").round(3).to_string())


if __name__ == "__main__":
    main()
