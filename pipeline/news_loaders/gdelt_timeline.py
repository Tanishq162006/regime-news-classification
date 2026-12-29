"""GDELT 2.0 Timeline loader — fetches daily aggregated sentiment + volume.

Two API calls per ticker for an arbitrary window. Output is per-day already,
so the downstream pipeline (features.py) skips FinBERT scoring entirely:
GDELT pre-computes V2Tone over the global news graph.

Output schema (canonical, downstream-compatible):
    date         : datetime64 (GDELT's own UTC calendar day, tz-naive)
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

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Tuple

import pandas as pd
import requests

BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
DEFAULT_TIMEOUT = 120
RETRY_ATTEMPTS = 5
BACKOFF_BASE = 15.0
MIN_REQUEST_GAP = 12.0  # seconds from one reply to the next request, across all threads

RESPONSE_CACHE = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / "gdelt_responses"

_throttle_lock = threading.Lock()
_last_request = 0.0


def _throttled_get(params: dict) -> requests.Response:
    """One request at a time, spaced from the end of the previous reply.

    GDELT's limit is per IP, not per ticker, and replies can take longer than
    the gap itself, so timing from the start of a request is not enough.
    """
    global _last_request
    with _throttle_lock:
        wait = _last_request + MIN_REQUEST_GAP - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            return requests.get(BASE_URL, params=params, timeout=DEFAULT_TIMEOUT)
        finally:
            _last_request = time.monotonic()


# Tickers that are not words or common abbreviations, so they are safe to search
# bare. Anything else (JPM, T, M, LOW, COST ...) pulls in unrelated articles and
# is searched by company name only.
UNAMBIGUOUS_TICKERS = {"AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA"}


ALIASES_FILE = Path(__file__).with_name("aliases.json")


def _aliases_default(ticker: str) -> list[str]:
    """Search names from aliases.json; empty if the ticker is not listed."""
    return json.loads(ALIASES_FILE.read_text()).get(ticker.upper(), [])


def _build_query(ticker: str, aliases: list[str]) -> str:
    ticker = ticker.upper()
    if not aliases:
        raise ValueError(
            f"no company-name alias for {ticker}; searching the bare ticker is too "
            f"imprecise. Add it to aliases.json or pass aliases_override."
        )
    parts = [a if a.isalnum() else f'"{a}"' for a in aliases]
    if ticker in UNAMBIGUOUS_TICKERS:
        parts.append(ticker)
    # GDELT rejects parentheses around a single term.
    body = f"({' OR '.join(parts)})" if len(parts) > 1 else parts[0]
    return f"{body} sourcelang:eng"


def _fetch_cached(params: dict) -> dict | None:
    """Keep each reply on disk so a failed second call does not waste the first."""
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    path = RESPONSE_CACHE / f"{params['mode']}_{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    reply = _fetch_with_retry(params)
    if reply and reply.get("timeline"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(reply))
    return reply


def _fetch_with_retry(params: dict, attempts: int = RETRY_ATTEMPTS) -> dict | None:
    for k in range(attempts):
        if k > 0:
            wait = BACKOFF_BASE * (2 ** (k - 1))
            print(f"  retry {k+1}/{attempts} after {wait:.0f}s", flush=True)
            time.sleep(wait)
        try:
            r = _throttled_get(params)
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
    """Daily bins are stamped 00:00 UTC. Keep that calendar date.

    Converting to New York time would move every bin to the previous day and
    pair each return with the following day's news.
    """
    return pd.to_datetime(s, format="%Y%m%dT%H%M%SZ").normalize()


def _to_iso(s: str) -> str:
    """yyyy-mm-dd → yyyymmddhhmmss for GDELT API."""
    return datetime.fromisoformat(s).strftime("%Y%m%d000000")


def _to_iso_end(s: str) -> str:
    return datetime.fromisoformat(s).strftime("%Y%m%d235959")


@dataclass
class GdeltTimelineLoader:
    name: str = "gdelt_timeline"
    aliases_override: dict[str, list[str]] | None = None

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
        tone_json = _fetch_cached({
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
        if verbose:
            print(f"[gdelt-timeline] fetching TimelineVolRaw …", flush=True)
        vol_json = _fetch_cached({
            "query": query,
            "mode": "TimelineVolRaw",
            "format": "json",
            "startdatetime": start_iso,
            "enddatetime": end_iso,
        })
        if vol_json is None:
            raise RuntimeError("TimelineVolRaw fetch failed")

        # Parse tone
        tone_data = (tone_json.get("timeline") or [{}])[0].get("data", [])
        tone_df = pd.DataFrame(tone_data)
        if tone_df.empty:
            return pd.DataFrame(columns=["date", "ticker", "vol", "sent", "gdelt_total_vol"])
        tone_df["date"] = tone_df["date"].apply(_gdelt_date_to_ts)
        # GDELT V2Tone is roughly [-100, +100] but in practice mostly [-10, +10].
        # Normalize to [-1, +1] by dividing by 10 and clipping.
        tone_df["sent"] = (tone_df["value"] / 10.0).clip(-1, 1)
        tone_df = tone_df[["date", "sent"]]

        # Parse volume
        vol_data = (vol_json.get("timeline") or [{}])[0].get("data", [])
        vol_df = pd.DataFrame(vol_data)
        if vol_df.empty:
            vol_df = pd.DataFrame(columns=["date", "vol", "gdelt_total_vol"])
        else:
            vol_df["date"] = vol_df["date"].apply(_gdelt_date_to_ts)
            vol_df = vol_df.rename(columns={"value": "vol", "norm": "gdelt_total_vol"})
            vol_df["vol"] = vol_df["vol"].astype(int)
            vol_df["gdelt_total_vol"] = vol_df["gdelt_total_vol"].astype(int)

        out = tone_df.merge(vol_df, on="date", how="outer")
        out["vol"] = out["vol"].fillna(0).astype(int)
        out["gdelt_total_vol"] = out["gdelt_total_vol"].fillna(0).astype(int)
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
