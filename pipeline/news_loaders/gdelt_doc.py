"""GDELT 2.0 DOC API news loader (minimal v1).

Hits ``api.gdeltproject.org/api/v2/doc/doc`` per day in the requested
window, paces requests to 7s apart (GDELT's documented limit is 1/5s; we
add headroom), retries on 429/timeout up to 3 times with exponential
backoff. Caps each day's results at 250 (the API's per-query cap) — v2
will paginate sub-day on busy days.

Output schema (canonical):
    date, ticker, headline, body, source

GDELT-specific extras retained for diagnostics:
    gdelt_tone, language, country, url

API docs: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
Coverage: 2017-01-01 onwards (queries before this return "Invalid query start date").
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

import pandas as pd
import requests

BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
DEFAULT_PACE_SECONDS = 7.0
DEFAULT_TIMEOUT_SECONDS = 30
MAX_RECORDS_PER_QUERY = 250
RETRY_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 10.0

# Whitelist of recognized financial-news publishers. Filters out spam SEO
# farms, sketchy aggregators, and irrelevant tag pages while keeping the
# real signal sources. Subdomain prefixes match (e.g., "finance.yahoo.com"
# matches "yahoo.com").
DEFAULT_SOURCE_WHITELIST: frozenset[str] = frozenset({
    # Tier 1 — major financial press
    "reuters.com", "bloomberg.com", "wsj.com", "ft.com", "cnbc.com",
    "barrons.com", "marketwatch.com", "businessinsider.com",
    "fortune.com", "forbes.com", "economist.com", "bnnbloomberg.ca",
    # Tier 2 — investing-focused outlets
    "seekingalpha.com", "fool.com", "thestreet.com", "benzinga.com",
    "investors.com", "investorplace.com", "zacks.com", "morningstar.com",
    "kiplinger.com", "nasdaq.com", "rttnews.com", "streetinsider.com",
    "insidermonkey.com",
    # Tier 3 — major general newswires that cover finance
    "yahoo.com", "finance.yahoo.com", "ap.org", "apnews.com",
    "bbc.com", "bbc.co.uk", "cnn.com", "abcnews.go.com", "cbsnews.com",
    "nbcnews.com", "foxbusiness.com", "axios.com", "nytimes.com",
    "washingtonpost.com", "theguardian.com",
    # Tier 4 — credible aggregators / niche outlets
    "techcrunch.com", "theverge.com", "wired.com", "9to5mac.com",
    "macrumors.com", "appleinsider.com", "engadget.com", "arstechnica.com",
    "biztoc.com", "bgr.com", "siliconangle.com", "247wallst.com",
    "investopedia.com", "proactiveinvestors.com", "marketscreener.com",
    "theglobeandmail.com", "globenewswire.com", "prnewswire.com",
    "businesswire.com", "moneycontrol.com", "ndtv.com", "livemint.com",
    "indianexpress.com", "thehindubusinessline.com", "smartcompany.com.au",
    "hl.co.uk", "thestar.com.my", "finanznachrichten.de",
})

# Apple-specific terms that count as a "headline mention" in addition to
# AAPL / "Apple Inc". Lets us keep articles like "iPhone sales beat" or
# "Tim Cook signals AI investment" — clearly AAPL-relevant headlines that
# don't say "Apple" literally.
APPLE_HEADLINE_TERMS: frozenset[str] = frozenset({
    "apple",      # covers "Apple Inc", "Apple Watch", "Apple Music", etc.
    "aapl",
    "iphone", "ipad", "macbook", "imac", "ios", "macos", "ipados",
    "vision pro", "airpods", "apple watch", "apple tv",
    "tim cook", "cupertino",
})


def _build_query(ticker: str, aliases: list[str] | None = None) -> str:
    """Construct GDELT query: (alias1 OR alias2 OR ticker) sourcelang:eng"""
    parts = list(aliases or []) + [ticker.upper()]
    quoted = [f'"{p}"' if " " in p else p for p in parts]
    return f"({' OR '.join(quoted)}) sourcelang:eng"


def _query_window(query: str, start_iso: str, end_iso: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> tuple[list[dict] | None, str | None]:
    """One API call. Returns (articles, error_str)."""
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": MAX_RECORDS_PER_QUERY,
        "startdatetime": start_iso,  # YYYYMMDDHHMMSS
        "enddatetime": end_iso,
    }
    try:
        r = requests.get(BASE_URL, params=params, timeout=timeout)
    except requests.exceptions.RequestException as e:
        return None, f"network error: {e}"
    if r.status_code == 429:
        return None, "429 rate limit"
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}: {r.text[:200]}"
    try:
        return r.json().get("articles", []), None
    except Exception as e:
        return None, f"parse error: {e} body={r.text[:200]}"


def _fetch_with_retry(query: str, start_iso: str, end_iso: str,
                      attempts: int = RETRY_ATTEMPTS,
                      backoff_base: float = BACKOFF_BASE_SECONDS) -> tuple[list[dict] | None, str | None]:
    last_err = None
    for k in range(attempts):
        articles, err = _query_window(query, start_iso, end_iso)
        if articles is not None:
            return articles, None
        last_err = err
        if "429" in (err or "") or "timeout" in (err or "").lower() or "network" in (err or "").lower():
            wait = backoff_base * (2 ** k)
            print(f"  [retry {k+1}/{attempts}] {err} — sleeping {wait:.0f}s")
            time.sleep(wait)
            continue
        # non-retryable parse error / unexpected HTTP
        break
    return None, last_err


def _normalize_articles(raw: list[dict], ticker: str) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame(columns=["date", "ticker", "headline", "body", "source", "gdelt_tone", "language", "country", "url"])
    rows = []
    for a in raw:
        rows.append({
            "date": a.get("seendate"),
            "ticker": ticker.upper(),
            "headline": a.get("title", ""),
            "body": "",  # GDELT DOC API doesn't expose article body
            "source": a.get("domain", ""),
            "gdelt_tone": a.get("tone"),
            "language": a.get("language", ""),
            "country": a.get("sourcecountry", ""),
            "url": a.get("url", ""),
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%SZ", errors="coerce", utc=True)
    df = df.dropna(subset=["date"])
    df["headline"] = df["headline"].fillna("").astype(str).str.strip()
    df = df[df["headline"] != ""]
    return df


def _is_listing_url(url: str) -> bool:
    """Drop tag/category/topic/listing pages — they're not real articles."""
    if not url:
        return False
    bad = ["/tag/", "/tags/", "/topic/", "/topics/", "/category/", "/page/",
           "/author/", "/profile/", "?page=", "&page=", "/section/"]
    u = url.lower()
    return any(b in u for b in bad)


def _domain_in_whitelist(domain: str, whitelist: frozenset[str]) -> bool:
    """Match domain against whitelist with subdomain support."""
    if not domain:
        return False
    d = domain.lower().strip()
    # exact or suffix match (e.g., "finance.yahoo.com" matches "yahoo.com")
    if d in whitelist:
        return True
    parts = d.split(".")
    for i in range(len(parts) - 1):
        candidate = ".".join(parts[i:])
        if candidate in whitelist:
            return True
    return False


def _headline_mentions_target(
    headline: str,
    ticker: str,
    aliases: list[str],
    extra_terms: frozenset[str] | None = None,
) -> bool:
    """Require ticker symbol, an alias, or a per-ticker product/exec term to appear in the headline.

    Filters out articles where the company is only mentioned in passing in the
    body (a 13F filing listing it as a holding, etc.). Case-insensitive.

    For AAPL, ``extra_terms`` defaults to ``APPLE_HEADLINE_TERMS`` (iphone,
    ipad, tim cook, vision pro, etc.) so we keep clearly-Apple headlines
    that don't say "Apple" literally. Pass ``frozenset()`` to disable.
    """
    if not headline:
        return False
    h = headline.lower()
    if ticker.lower() in h:
        return True
    for alias in aliases:
        if alias.lower() in h:
            return True
    if extra_terms is None and ticker.upper() == "AAPL":
        extra_terms = APPLE_HEADLINE_TERMS
    if extra_terms:
        for term in extra_terms:
            if term.lower() in h:
                return True
    return False


@dataclass
class GdeltDocLoader:
    name: str = "gdelt_doc"
    pace_seconds: float = DEFAULT_PACE_SECONDS
    aliases: dict[str, list[str]] | None = None  # ticker → name aliases
    source_whitelist: frozenset[str] | None = None  # None = use DEFAULT_SOURCE_WHITELIST
    require_headline_mention: bool = True
    keep_unfiltered: bool = False  # if True, also retain pre-filter for debugging

    def _aliases_for(self, ticker: str) -> list[str]:
        if self.aliases is None:
            # default minimal: a few well-known names
            defaults = {
                "AAPL": ["Apple Inc"],
                "MSFT": ["Microsoft"],
                "GOOGL": ["Google", "Alphabet"],
                "AMZN": ["Amazon"],
                "META": ["Meta Platforms", "Facebook"],
                "TSLA": ["Tesla"],
                "NVDA": ["Nvidia"],
            }
            return defaults.get(ticker.upper(), [])
        return self.aliases.get(ticker.upper(), [])

    def load(self, ticker: str, start: str, end: str, verbose: bool = True) -> pd.DataFrame:
        aliases = self._aliases_for(ticker)
        query = _build_query(ticker, aliases=aliases)
        whitelist = self.source_whitelist if self.source_whitelist is not None else DEFAULT_SOURCE_WHITELIST
        if verbose:
            print(f"[gdelt] query: {query}")
            print(f"[gdelt] window: {start} → {end}, pace={self.pace_seconds}s/req")
            print(f"[gdelt] source whitelist: {len(whitelist)} domains")
            print(f"[gdelt] require headline mention: {self.require_headline_mention}")

        start_dt = datetime.fromisoformat(start)
        end_dt = datetime.fromisoformat(end)
        cur = start_dt
        all_dfs: list[pd.DataFrame] = []
        days_done = 0
        days_total = (end_dt - start_dt).days + 1
        t0 = time.time()
        for_count_capped = 0

        while cur <= end_dt:
            day_start_iso = cur.strftime("%Y%m%d000000")
            day_end_iso = cur.strftime("%Y%m%d235959")
            articles, err = _fetch_with_retry(query, day_start_iso, day_end_iso)
            if err:
                print(f"  {cur.date()}  ERROR: {err}")
            else:
                if len(articles) >= MAX_RECORDS_PER_QUERY:
                    for_count_capped += 1
                df = _normalize_articles(articles or [], ticker)
                pre_filter = len(df)
                # 1. drop tag/listing/spam URLs
                df = df[~df["url"].apply(_is_listing_url)]
                # 2. source whitelist
                df = df[df["source"].apply(lambda s: _domain_in_whitelist(s, whitelist))]
                # 3. require ticker or alias in headline
                if self.require_headline_mention:
                    df = df[df["headline"].apply(
                        lambda h: _headline_mentions_target(h, ticker, aliases))]
                all_dfs.append(df)
                if verbose:
                    elapsed = time.time() - t0
                    print(f"  {cur.date()}  articles={len(df):>3} (raw {pre_filter:>3})  "
                          f"({days_done+1}/{days_total} days, elapsed={elapsed:.0f}s)",
                          flush=True)
            cur += timedelta(days=1)
            days_done += 1
            time.sleep(self.pace_seconds)

        if not all_dfs:
            print("[gdelt] no data fetched")
            return pd.DataFrame(columns=["date", "ticker", "headline", "body", "source"])

        out = pd.concat(all_dfs, ignore_index=True)
        # canonical schema first, then extras
        canonical = ["date", "ticker", "headline", "body", "source"]
        extras = ["gdelt_tone", "language", "country", "url"]
        out = out[canonical + extras]
        elapsed = time.time() - t0
        if verbose:
            print(f"[gdelt] done. articles={len(out):,}  days_capped_at_250={for_count_capped}  "
                  f"elapsed={elapsed:.0f}s")
        return out


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--pace", type=float, default=DEFAULT_PACE_SECONDS)
    args = ap.parse_args()

    loader = GdeltDocLoader(pace_seconds=args.pace)
    df = loader.load(args.ticker, args.start, args.end)

    out = Path(__file__).resolve().parent.parent.parent / "data" / "raw" / f"news_{args.ticker.upper()}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"[gdelt] wrote {out}")
    if len(df):
        print(f"[gdelt] date range: {df['date'].min()} → {df['date'].max()}")
        print(f"[gdelt] top sources:")
        print(df["source"].value_counts().head(10).to_string())
