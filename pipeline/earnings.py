"""Earnings-date + standardized-earnings-surprise loader.

Pulls quarterly earnings dates with EPS estimate / actual from yfinance.
Output columns:

* ``is_earnings``  — bool, True on the announcement date (in NY local time)
* ``sue``          — standardized unexpected earnings proxy = (actual − est) / |est|
                     i.e., yfinance's ``Surprise(%)`` divided by 100. Zero off-event.

Coverage caveat: yfinance only exposes a few years of earnings history (~25
quarters for large names, ~5 years). Earlier dates are NaN. For full-sample
coverage upgrade to I/B/E/S via WRDS as the spec recommends.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def load_earnings(ticker: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"earnings_{ticker}_{start}_{end}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    raw = yf.Ticker(ticker).earnings_dates
    if raw is None or raw.empty:
        out = pd.DataFrame(columns=["is_earnings", "sue"])
        out.index.name = "date"
        out.to_parquet(cache)
        return out

    df = raw.copy()
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
    df.index.name = "date"
    df = df.rename(columns={
        "EPS Estimate": "eps_est",
        "Reported EPS": "eps_actual",
        "Surprise(%)": "surprise_pct",
    })

    # Reported earnings only (drop forward-dated rows with no actual).
    df = df[df["eps_actual"].notna()].copy()

    # Filter to date window.
    df = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]

    # SUE proxy = surprise_pct / 100. Fall back to (actual - est) / |est| when surprise_pct is missing.
    sue = df["surprise_pct"] / 100.0
    fallback = (df["eps_actual"] - df["eps_est"]) / df["eps_est"].abs()
    sue = sue.where(sue.notna(), fallback)

    out = pd.DataFrame({"is_earnings": True, "sue": sue})
    # Aggregate any duplicate dates.
    out = out.groupby(out.index).agg({"is_earnings": "any", "sue": "mean"}).sort_index()
    out.index.name = "date"
    out.to_parquet(cache)
    return out


if __name__ == "__main__":
    import sys

    t = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    out = load_earnings(t, "2010-01-01", "2025-12-31")
    print(out.head(20))
    print(out.tail(10))
    print("rows:", len(out))
