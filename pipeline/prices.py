"""Daily price loader (yfinance).

Pulls adjusted-close prices for a target ticker plus the SPY benchmark,
returns a tidy DataFrame indexed by date with simple + log returns.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
BENCHMARK = "SPY"


def _download(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(
        symbol,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df.empty:
        raise RuntimeError(f"yfinance returned empty frame for {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df


def load_prices(ticker: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    """Return daily panel with columns: close_<t>, close_spy, ret_<t>, ret_spy, logret_<t>, logret_spy."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"prices_{ticker}_{start}_{end}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    stock = _download(ticker, start, end)[["Close"]].rename(columns={"Close": f"close_{ticker.lower()}"})
    bench = _download(BENCHMARK, start, end)[["Close"]].rename(columns={"Close": "close_spy"})

    df = stock.join(bench, how="inner")
    df[f"ret_{ticker.lower()}"] = df[f"close_{ticker.lower()}"].pct_change()
    df["ret_spy"] = df["close_spy"].pct_change()
    df[f"logret_{ticker.lower()}"] = np.log(df[f"close_{ticker.lower()}"]).diff()
    df["logret_spy"] = np.log(df["close_spy"]).diff()
    df = df.dropna()

    df.to_parquet(cache)
    return df


if __name__ == "__main__":
    import sys

    t = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    out = load_prices(t, "2010-01-01", "2025-12-31")
    print(out.head())
    print(out.tail())
    print("rows:", len(out))
