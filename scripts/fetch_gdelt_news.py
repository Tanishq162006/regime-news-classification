"""Per-ticker GDELT DOC API fetcher (CLI wrapper around GdeltDocLoader).

Usage:
    python scripts/fetch_gdelt_news.py --ticker AAPL --start 2024-01-01 --end 2025-12-31
    python scripts/fetch_gdelt_news.py --ticker AAPL --start 2024-01-01 --end 2024-01-31  # smoke

Writes to data/raw/news_<TICKER>.parquet. GDELT DOC 2.0 only supports
queries from 2017-01-01 onwards.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.news_loaders.gdelt_doc import GdeltDocLoader, DEFAULT_PACE_SECONDS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--start", default="2017-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--pace", type=float, default=DEFAULT_PACE_SECONDS,
                    help="seconds between requests (GDELT requires >=5)")
    args = ap.parse_args()

    if args.start < "2017-01-01":
        print(f"[warn] GDELT DOC API only supports queries from 2017-01-01; "
              f"clamping start from {args.start} to 2017-01-01")
        args.start = "2017-01-01"

    loader = GdeltDocLoader(pace_seconds=args.pace)
    df = loader.load(args.ticker, args.start, args.end)

    out = ROOT / "data" / "raw" / f"news_{args.ticker.upper()}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"\n[fetch] wrote {out}")
    if len(df):
        print(f"[fetch] articles    : {len(df):,}")
        print(f"[fetch] date range  : {df['date'].min()} → {df['date'].max()}")
        print(f"[fetch] unique days : {df['date'].dt.normalize().nunique():,}")
        print(f"[fetch] top sources :")
        print(df["source"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
