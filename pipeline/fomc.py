"""FOMC dates + monetary-policy surprise proxy.

Two outputs joined onto the daily panel:

* ``is_fomc``     — boolean, True on FOMC statement-release dates
* ``mp_surprise`` — change in the federal funds target upper bound (DFEDTARU)
                    on FOMC dates, in decimal (e.g., a 25bp hike → +0.0025).
                    Zero on non-FOMC dates. **Positive = tightening**, so a
                    negative θ_FOMC means the stock falls when rates rise.

Caveat: a true Kuttner (2001) surprise requires Fed-funds futures intraday
quotes (paid). The DFEDTARU change is a free proxy — it captures the
*realized* change rather than the *unexpected* component, but is highly
correlated with it for scheduled meetings outside the ZLB.

FOMC dates are hardcoded scheduled-meeting statement-release dates from the
Federal Reserve calendar (https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm).
Emergency intermeeting actions in 2020 (Mar 3, Mar 15) are included.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
FRED_DFEDTARU = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFEDTARU"


# Scheduled FOMC statement-release dates 2010-2025 + key intermeeting actions.
FOMC_DATES: list[str] = [
    # 2010
    "2010-01-27", "2010-03-16", "2010-04-28", "2010-06-23",
    "2010-08-10", "2010-09-21", "2010-11-03", "2010-12-14",
    # 2011
    "2011-01-26", "2011-03-15", "2011-04-27", "2011-06-22",
    "2011-08-09", "2011-09-21", "2011-11-02", "2011-12-13",
    # 2012
    "2012-01-25", "2012-03-13", "2012-04-25", "2012-06-20",
    "2012-08-01", "2012-09-13", "2012-10-24", "2012-12-12",
    # 2013
    "2013-01-30", "2013-03-20", "2013-05-01", "2013-06-19",
    "2013-07-31", "2013-09-18", "2013-10-30", "2013-12-18",
    # 2014
    "2014-01-29", "2014-03-19", "2014-04-30", "2014-06-18",
    "2014-07-30", "2014-09-17", "2014-10-29", "2014-12-17",
    # 2015
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17",
    "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    # 2016
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15",
    "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    # 2017
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14",
    "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    # 2018
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13",
    "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    # 2019
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19",
    "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    # 2020 (incl. emergency actions Mar 3 and Mar 15)
    "2020-01-29", "2020-03-03", "2020-03-15", "2020-04-29",
    "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    # 2021
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16",
    "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15",
    "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14",
    "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
]


def _fetch_dfedtaru() -> pd.Series:
    """Daily federal funds target upper bound from FRED, decimal units."""
    r = requests.get(FRED_DFEDTARU, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(pd.io.common.StringIO(r.text))
    df.columns = [c.strip().lower() for c in df.columns]
    # FRED columns: observation_date, DFEDTARU
    date_col = "observation_date" if "observation_date" in df.columns else df.columns[0]
    val_col = "dfedtaru"
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    s = df.set_index(date_col)[val_col].sort_index() / 100.0
    s.index.name = "date"
    return s


def load_fomc(start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    """Return frame indexed by date with columns is_fomc (bool), mp_surprise (float)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"fomc_{start}_{end}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    fomc_idx = pd.DatetimeIndex(pd.to_datetime(FOMC_DATES)).normalize()
    fomc_idx = fomc_idx[(fomc_idx >= pd.Timestamp(start)) & (fomc_idx <= pd.Timestamp(end))]

    try:
        rate = _fetch_dfedtaru()
        # Build a calendar-day index spanning FOMC dates + buffer, ffilled.
        full_idx = pd.date_range(rate.index.min(), max(rate.index.max(), fomc_idx.max()) + pd.Timedelta(days=5))
        rate_full = rate.reindex(full_idx).ffill()
        # Diff a 2-day window centered on FOMC date; absorbs same-day vs next-day
        # accounting for when a target change becomes effective in DFEDTARU.
        before = rate_full.reindex(fomc_idx - pd.Timedelta(days=1)).values
        after = rate_full.reindex(fomc_idx + pd.Timedelta(days=2)).values
        surprise = pd.Series(after - before, index=fomc_idx)
        if surprise.isna().any() or fomc_idx.max() > rate.index.max():
            raise ValueError("target-rate series does not cover every meeting")
    except Exception as exc:  # pragma: no cover — diagnostic only
        # Zeros here would silently turn every meeting into a non-event.
        raise RuntimeError(f"FRED DFEDTARU fetch failed: {exc}") from exc

    out = pd.DataFrame(
        {
            "is_fomc": True,
            "mp_surprise": surprise.values,
        },
        index=fomc_idx,
    )
    out.index.name = "date"
    out.to_parquet(cache)
    return out


def align_to_trading_days(fomc: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Move weekend announcements (2020-03-15) to the next trading day."""
    days = trading_days.sort_values()
    f = fomc[(fomc.index >= days[0]) & (fomc.index <= days[-1])]
    key = pd.DatetimeIndex(days[days.searchsorted(f.index, side="left")], name="date")
    return f.groupby(key).agg({"is_fomc": "any", "mp_surprise": "sum"})


if __name__ == "__main__":
    df = load_fomc("2010-01-01", "2025-12-31")
    print(df.head(10))
    print(df.tail(10))
    print("FOMC dates:", len(df), "non-zero surprises:", int((df["mp_surprise"] != 0).sum()))
