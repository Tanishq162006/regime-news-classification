"""Earnings-date + standardized-earnings-surprise loader.

Pulls quarterly earnings dates with EPS estimate / actual from yfinance.
Output columns:

* ``is_earnings``  — bool, True on the announcement date (in NY local time)
* ``sue``          — standardized unexpected earnings proxy = (actual − est) / |est|
                     i.e., yfinance's ``Surprise(%)`` divided by 100. Zero off-event.
* ``after_close``  — bool, announced at or after 16:00 New York time. The first
                     return that can react is the *next* trading day's; see
                     ``align_to_reaction_day``.

Coverage caveat: yfinance only exposes a few years of earnings history (~25
quarters for large names, ~5 years). Earlier dates are NaN. For full-sample
coverage upgrade to I/B/E/S via WRDS as the spec recommends.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def load_earnings(ticker: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"earnings_{ticker}_{start}_{end}.parquet"
    if use_cache and cache.exists():
        cached = pd.read_parquet(cache)
        if "after_close" in cached.columns:  # older caches lack the timing
            return cached

    raw = yf.Ticker(ticker).get_earnings_dates(limit=100)
    if raw is None or raw.empty:
        # Not cached: an empty reply is usually a failed request.
        out = pd.DataFrame(columns=["is_earnings", "sue", "after_close"])
        out.index = pd.DatetimeIndex([], name="date")
        return out

    df = raw.copy()
    local = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    df["after_close"] = local.hour >= 16
    df.index = local.normalize().tz_localize(None)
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

    out = pd.DataFrame({"is_earnings": True, "sue": sue, "after_close": df["after_close"]})
    # Aggregate any duplicate dates.
    out = out.groupby(out.index).agg({"is_earnings": "any", "sue": "mean", "after_close": "any"}).sort_index()
    out.index.name = "date"
    out.to_parquet(cache)
    return out


def align_to_reaction_day(earnings: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Re-date announcements to the first trading day whose return can react.

    After-close announcements move to the next trading day; announcements on a
    non-trading day move to the following one. Returns ``is_earnings`` and ``sue``.
    """
    cols = ["is_earnings", "sue"]
    if earnings.empty:
        return earnings[cols]
    days = trading_days.sort_values()
    after = earnings["after_close"].astype(bool).to_numpy()
    pos = np.where(after, days.searchsorted(earnings.index, side="right"),
                   days.searchsorted(earnings.index, side="left"))
    keep = (pos < len(days)) & (earnings.index >= days[0])
    out = earnings.loc[keep, cols].copy()
    out.index = pd.DatetimeIndex(days[pos[keep]], name="date")
    return out.groupby(level=0).agg({"is_earnings": "any", "sue": "mean"})


if __name__ == "__main__":
    import sys

    t = sys.argv[1] if len(sys.argv) > 1 else "AAPL"
    out = load_earnings(t, "2010-01-01", "2025-12-31")
    print(out.head(20))
    print(out.tail(10))
    print("rows:", len(out))
