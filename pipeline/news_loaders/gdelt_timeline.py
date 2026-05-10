"""GDELT 2.0 Timeline loader — fetches daily aggregated sentiment + volume.

Two API calls per ticker for an arbitrary window. Output is per-day already,
so the downstream pipeline (features.py) skips FinBERT scoring entirely:
GDELT pre-computes V2Tone over the global news graph.

Output schema (canonical, downstream-compatible):
    date         : datetime64 (NY-day-normalized, tz-naive)
    ticker       : str
    vol          : int    (article count for the query that day)
    sent         : float  (mean V2Tone normalized to [-1, 1])
    gdelt_total_vol  : int   (total articles GDELT crawled that day, denominator
                              for normalized share — diagnostic only)

Usage:
    loader = GdeltTimelineLoader()
    df = loader.load("AAPL", "2017-01-01", "2025-12-31")

Cost: 2 HTTP requests + ~1s per call. Trivial vs the per-article ArtList path.
Coverage: 2017-01-01 onwards (DOC 2.0 doesn't index pre-2017).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Tuple

import pandas as pd
import requests

BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
DEFAULT_TIMEOUT = 60
RETRY_ATTEMPTS = 5
BACKOFF_BASE = 15.0


def _aliases_default(ticker: str) -> list[str]:
    """Default name aliases for a few well-known tickers."""
    aliases = {
        "AAPL": ["Apple Inc"],
        "MSFT": ["Microsoft"],
        "GOOGL": ["Google", "Alphabet"],
        "AMZN": ["Amazon"],
        "META": ["Meta Platforms", "Facebook"],
        "TSLA": ["Tesla"],
        "NVDA": ["Nvidia"],
        "JPM": ["JPMorgan"],
        "JNJ": ["Johnson & Johnson"],
    }
    return aliases.get(ticker.upper(), [])


def _build_query(ticker: str, aliases: list[str]) -> str:
    parts = [f'"{a}"' if " " in a else a for a in aliases] + [ticker.upper()]
    return f"({' OR '.join(parts)}) sourcelang:eng"


def _fetch_with_retry(params: dict, attempts: int = RETRY_ATTEMPTS) -> dict | None:
    for k in range(attempts):
        if k > 0:
            wait = BACKOFF_BASE * (2 ** (k - 1))
            print(f"  retry {k+1}/{attempts} after {wait:.0f}s", flush=True)
            time.sleep(wait)
        try:
            r = requests.get(BASE_URL, params=params, timeout=DEFAULT_TIMEOUT)
        except requests.exceptions.RequestException as e:
            print(f"  network error: {e}", flush=True)
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except Exception as e:
                print(f"  parse error: {e}", flush=True)
                continue
        if r.status_code == 429:
            print(f"  HTTP 429 rate limit", flush=True)
            continue
        print(f"  HTTP {r.status_code}: {r.text[:200]}", flush=True)
        return None
    return None


def _gdelt_date_to_ts(s: str) -> pd.Timestamp:
    return pd.to_datetime(s, format="%Y%m%dT%H%M%SZ", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)


def _to_iso(s: str) -> str:
    """yyyy-mm-dd → yyyymmddhhmmss for GDELT API."""
    return datetime.fromisoformat(s).strftime("%Y%m%d000000")


def _to_iso_end(s: str) -> str:
    return datetime.fromisoformat(s).strftime("%Y%m%d235959")


@dataclass
class GdeltTimelineLoader:
    name: str = "gdelt_timeline"
    aliases_override: dict[str, list[str]] | None = None
    pace_seconds: float = 8.0  # gap between the two API calls

    def _aliases_for(self, ticker: str) -> list[str]:
        if self.aliases_override is not None:
            return self.aliases_override.get(ticker.upper(), [])
        return _aliases_default(ticker)

    def load(self, ticker: str, start: str, end: str, verbose: bool = True) -> pd.DataFrame:
        aliases = self._aliases_for(ticker)
        query = _build_query(ticker, aliases)
        start_iso = _to_iso(start)
        end_iso = _to_iso_end(end)

        if verbose:
            print(f"[gdelt-timeline] ticker={ticker} window={start}→{end}")
            print(f"[gdelt-timeline] query: {query}")

        # Call 1 — TimelineTone (daily mean V2Tone)
        if verbose:
            print(f"[gdelt-timeline] fetching TimelineTone …", flush=True)
        tone_json = _fetch_with_retry({
            "query": query,
            "mode": "TimelineTone",
            "format": "json",
            "startdatetime": start_iso,
            "enddatetime": end_iso,
            "timelinesmooth": 0,
        })
        if tone_json is None:
            raise RuntimeError("TimelineTone fetch failed")

        # Call 2 — TimelineVolRaw (daily article count for query + global denominator)
        time.sleep(self.pace_seconds)
        if verbose:
            print(f"[gdelt-timeline] fetching TimelineVolRaw …", flush=True)
        vol_json = _fetch_with_retry({
            "query": query,
            "mode": "TimelineVolRaw",
            "format": "json",
            "startdatetime": start_iso,
            "enddatetime": end_iso,
        })
        if vol_json is None:
            raise RuntimeError("TimelineVolRaw fetch failed")

        # Parse tone
        tone_data = tone_json.get("timeline", [{}])[0].get("data", [])
        tone_df = pd.DataFrame(tone_data)
        if tone_df.empty:
            return pd.DataFrame(columns=["date", "ticker", "vol", "sent", "gdelt_total_vol"])
        tone_df["date"] = tone_df["date"].apply(_gdelt_date_to_ts)
        # GDELT V2Tone is roughly [-100, +100] but in practice mostly [-10, +10].
        # Normalize to [-1, +1] by dividing by 10 and clipping.
        tone_df["sent"] = (tone_df["value"] / 10.0).clip(-1, 1)
        tone_df = tone_df[["date", "sent"]]

        # Parse volume
        vol_data = vol_json.get("timeline", [{}])[0].get("data", [])
        vol_df = pd.DataFrame(vol_data)
        if vol_df.empty:
            vol_df = pd.DataFrame(columns=["date", "value", "norm"])
        else:
            vol_df["date"] = vol_df["date"].apply(_gdelt_date_to_ts)
            vol_df = vol_df.rename(columns={"value": "vol", "norm": "gdelt_total_vol"})
            vol_df["vol"] = vol_df["vol"].astype(int)
            vol_df["gdelt_total_vol"] = vol_df["gdelt_total_vol"].astype(int)

        out = tone_df.merge(vol_df, on="date", how="outer")
        out["vol"] = out["vol"].fillna(0).astype(int)
        out["gdelt_total_vol"] = out["gdelt_total_vol"].fillna(0).astype(int)
        out["sent"] = out["sent"].fillna(0.0)
        out["ticker"] = ticker.upper()
        out = out[["date", "ticker", "vol", "sent", "gdelt_total_vol"]].sort_values("date").reset_index(drop=True)

        if verbose:
            n_days = len(out)
            n_with_news = (out["vol"] > 0).sum()
            print(f"[gdelt-timeline] {n_days} daily rows, {n_with_news} with news, "
                  f"sent range [{out['sent'].min():.3f}, {out['sent'].max():.3f}], "
                  f"vol mean={out['vol'].mean():.1f}, max={out['vol'].max()}", flush=True)
        return out


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--end", default="2025-12-31")
    args = ap.parse_args()

    loader = GdeltTimelineLoader()
    df = loader.load(args.ticker, args.start, args.end)

    out = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / f"news_{args.ticker.upper()}_timeline.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\n[fetch] wrote {out}")
    print(f"[fetch] rows: {len(df):,}, range: {df['date'].min()} → {df['date'].max()}")
    print(df.head())
    print(df.tail())
