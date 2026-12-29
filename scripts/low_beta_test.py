"""Do low betas rise in bear markets in years that did not suggest it? Rule: docs/LOW_BETA_RULE.md.

    python scripts/low_beta_test.py

Writes results/low_beta_tests.parquet, results/low_beta_coefs.parquet and
results/low_beta_stocks.parquet.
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
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline.pooled as pooled
from pipeline.factors import load_factors
from pipeline.regime import regime_from_benchmark

UNIVERSE = list(pd.read_csv(ROOT / "data" / "universe.csv", keep_default_na=False)["ticker"])
# test window -> (first day, last day, first and last day of the years behind the sorting beta)
WINDOWS = {"2000-2009": ("2000-01-01", "2009-12-31", "1995-01-01", "1999-12-31"),
           "2010-2016": ("2010-01-01", "2016-12-31", "2005-01-01", "2009-12-31"),
           "2017-2025": ("2017-01-01", "2025-12-31", "2012-01-01", "2016-12-31")}
MIN_SORT, MIN_TEST = 500, 750
OWN = ["const", "mkt_rf", "smb", "hml", "mom"]
CONTRASTS = {"k1": {"k1": 1.0}, "k0": {"k0": 1.0}, "shift at beta 0.5": {"k0": 1.0, "k1": -0.5},
             "shift at beta 1.5": {"k0": 1.0, "k1": 0.5}}
DATA: dict[str, tuple] = {}
STOCKS: list[dict] = []


def load_returns() -> pd.DataFrame:
    path = ROOT / "data" / "raw" / "prices_universe_1993_2025.parquet"
    if not path.exists():
        px = yf.download(UNIVERSE + ["SPY"], start="1993-01-01", end="2025-12-31", auto_adjust=True, progress=False)["Close"]
        missing = [t for t in UNIVERSE + ["SPY"] if t not in px or px[t].notna().sum() < 1000]
        if missing:
            sys.exit(f"no prices for {missing}; run again")
        px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
        px.to_parquet(path)
    return pd.read_parquet(path)


def build() -> None:
    px, ff = load_returns(), load_factors("1993-01-01", "2025-12-31")
    bear = regime_from_benchmark(px["SPY"])
    episode = (bear["is_bear"] & ~bear["is_bear"].shift(1, fill_value=False)).cumsum().where(bear["is_bear"])
    first = pd.Series(bear.index, index=bear.index).groupby(episode).min().dt.strftime("%Y-%m")
    for w, (a, b, sa, sb) in WINDOWS.items():
        for t in UNIVERSE:
            d = pd.DataFrame({"y": px[t].pct_change(fill_method=None)}).join(ff, how="inner").dropna()
            d["y"] -= d["rf"]
            s, d = d.loc[sa:sb], d.loc[a:b].join(bear).join(episode.map(first).rename("episode"))
            d = d[d["is_bull"] | d["is_bear"]]
            if len(s) < MIN_SORT or len(d) < MIN_TEST:
                continue
            sort_beta = np.polyfit(s["mkt_rf"], s["y"], 1)[0]
            d["const"] = 1.0
            z = {r: d[d[c]] for r, c in (("bull", "is_bull"), ("bear", "is_bear"))}
            fit = {r: np.linalg.lstsq(g[OWN], g["y"], rcond=None)[0][1] for r, g in z.items()}
            STOCKS.append({"window": w, "ticker": t, "sort_beta": sort_beta, "days": len(d), "bear_days": len(z["bear"]), **fit})
            DATA[f"{t} {w}"] = (d, sort_beta)


def design(_panel, key: str, _state: str) -> tuple:
    d, b = DATA[key]
    if ONLY:  # one bear market: leave the days of the others out
        d = d[d["episode"].isna() | d["episode"].eq(ONLY)]
    x = d["is_bear"].astype(float)
    common = pd.DataFrame({"a": x, "k0": x * d["mkt_rf"], "k1": x * d["mkt_rf"] * (b - 1.0)})
    return d["y"], d[OWN], common, pd.Series(np.where(d["is_bear"], "bear_dormant", "bull_dormant"), index=d.index)


ONLY: str | None = None


def run(job: tuple[str, list[str], str | None]) -> tuple[pd.DataFrame, pd.DataFrame]:
    global ONLY
    name, windows, ONLY = job
    keys = {k: None for k in DATA if k.split(" ")[1] in windows
            and (ONLY is None or DATA[k][0]["episode"].eq(ONLY).any())}
    pooled.stock_design = design
    rows = []
    for c, w in CONTRASTS.items():  # one at a time: k1 is the only test, the rest is descriptive
        pooled.CONTRASTS, pooled.USES_BUCKETS = {c: w}, {c: ["bear_dormant", "bull_dormant"]}
        pooled.MIN_BUCKET_DAYS = 20
        o = pooled.run_pooled(keys, n_boot=1000 if c == "k1" else 200)
        rows.append(o["tests"].rename(columns={"q": "p"}))
    b = o["buckets"].set_index("bucket")
    return pd.concat(rows).assign(sample=name, stock_windows=o["n_stocks"], stock_days=o["n_obs"],
                                  bear_dates=b.loc["bear_dormant", "dates"]), o["coefs"].assign(sample=name)


def main() -> None:
    build()
    s = pd.DataFrame(STOCKS)
    s["shift"] = s["bear"] - s["bull"]
    episodes = sorted({e for d, _ in DATA.values() for e in d["episode"].dropna().unique()})
    where = {e: [w for w in WINDOWS if any(DATA[k][0]["episode"].eq(e).any() for k in DATA if k.endswith(w))] for e in episodes}
    jobs = [("unseen years, 2000-2016", ["2000-2009", "2010-2016"], None)] + [(w, [w], None) for w in WINDOWS]
    jobs += [(f"bear market from {e}", where[e], e) for e in episodes]
    with ProcessPoolExecutor(max_workers=4, initializer=build) as pool:
        out = list(pool.map(run, jobs))
    tests, coefs = (pd.concat([o[i] for o in out], ignore_index=True) for i in (0, 1))
    tests.to_parquet(ROOT / "results" / "low_beta_tests.parquet", index=False)
    coefs.to_parquet(ROOT / "results" / "low_beta_coefs.parquet", index=False)
    s.to_parquet(ROOT / "results" / "low_beta_stocks.parquet", index=False)
    print(tests[["sample", "hypothesis", "diff", "se", "t", "p", "stock_windows", "bear_dates", "stock_days"]].round(4).to_string(index=False))
    for w, g in s.groupby("window"):
        lo = g["sort_beta"] < 1
        print(f"{w}: {len(g)} stocks; sorting beta < 1: {(g['shift'][lo] > 0).sum()} of {lo.sum()} rise; "
              f">= 1: {(g['shift'][~lo] > 0).sum()} of {(~lo).sum()}; SD of beta bull {g['bull'].std():.2f} bear {g['bear'].std():.2f}")


if __name__ == "__main__":
    main()
