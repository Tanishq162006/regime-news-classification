"""Phase 1 panel assembler.

Joins prices, factors, FOMC events, earnings events, and news counts onto
a single daily date index — the trading calendar of the target ticker.

Output: ``data/processed/{ticker}_panel.parquet`` with columns

    close_<ticker>, close_spy, ret_<ticker>, ret_spy,
    logret_<ticker>, logret_spy, excess_ret_<ticker>,
    mkt_rf, smb, hml, rmw, cma, mom, rf,
    is_fomc, mp_surprise,
    is_earnings, sue,
    news_count

Usage:
    python -m pipeline.assemble AAPL --start 2010-01-01 --end 2025-12-31
    python -m pipeline.assemble AAPL --news-source csv --news-csv data/raw/news.csv
    python -m pipeline.assemble AAPL --news-source fnspid     # downloads ~20 GB
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pipeline import earnings as earnings_mod
from pipeline import factors as factors_mod
from pipeline import fomc as fomc_mod
from pipeline import news as news_mod
from pipeline import prices as prices_mod

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def assemble_panel(
    ticker: str,
    start: str,
    end: str,
    news_source: str = "empty",
    news_csv: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    ticker = ticker.upper()
    rcol = f"ret_{ticker.lower()}"

    print(f"[1/5] prices  {ticker} + SPY")
    px = prices_mod.load_prices(ticker, start, end, use_cache=use_cache)
    panel = px.copy()

    print(f"[2/5] factors FF5 + MOM + RF")
    ff = factors_mod.load_factors(start, end, use_cache=use_cache)
    panel = panel.join(ff, how="left")

    print(f"[3/5] FOMC    dates + DFEDTARU surprise proxy")
    fo = fomc_mod.load_fomc(start, end, use_cache=use_cache)
    fo = fomc_mod.align_to_trading_days(fo, panel.index)
    panel = panel.join(fo, how="left")
    panel["is_fomc"] = panel["is_fomc"].fillna(False).astype(bool)
    panel["mp_surprise"] = panel["mp_surprise"].fillna(0.0)

    print(f"[4/5] earnings {ticker} (yfinance)")
    er = earnings_mod.load_earnings(ticker, start, end, use_cache=use_cache)
    er = earnings_mod.align_to_reaction_day(er, panel.index)
    panel = panel.join(er, how="left")
    panel["is_earnings"] = panel["is_earnings"].fillna(False).astype(bool)

    print(f"[5/5] news    source={news_source}")
    loader = news_mod.get_loader(news_source, csv_path=news_csv)
    raw_news = loader.load(ticker, start, end)
    daily_news = news_mod.aggregate_daily(raw_news)
    panel = panel.join(daily_news, how="left")
    panel["news_count"] = panel["news_count"].fillna(0).astype(int)

    # Excess return for downstream regression.
    panel[f"excess_ret_{ticker.lower()}"] = panel[rcol] - panel["rf"]

    panel.index.name = "date"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{ticker}_panel.parquet"
    panel.to_parquet(out_path)
    print(f"[ok ] wrote {out_path}  ({len(panel)} rows × {len(panel.columns)} cols)")
    return panel


def _summary(panel: pd.DataFrame, ticker: str) -> str:
    lines = []
    lines.append(f"date range : {panel.index.min().date()} → {panel.index.max().date()}  ({len(panel)} trading days)")
    lines.append(f"FOMC days  : {int(panel['is_fomc'].sum())}  (non-zero MP surprises: {int((panel['mp_surprise'] != 0).sum())})")
    lines.append(f"earnings   : {int(panel['is_earnings'].sum())} announcements")
    lines.append(f"news count : total={int(panel['news_count'].sum())}  days w/news={int((panel['news_count'] > 0).sum())}")
    nan_pct = panel.isna().mean() * 100
    bad = nan_pct[nan_pct > 1].sort_values(ascending=False)
    if len(bad):
        lines.append("cols >1% NaN:")
        for c, p in bad.items():
            lines.append(f"  {c:<20} {p:5.1f}%")
    else:
        lines.append("cols >1% NaN: none")
    lines.append(f"sample rows:")
    cols = [f"ret_{ticker.lower()}", "mkt_rf", "is_fomc", "mp_surprise", "is_earnings", "sue", "news_count"]
    lines.append(panel[cols].head(3).to_string())
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Assemble Phase 1 daily panel for one ticker.")
    ap.add_argument("ticker", help="e.g., AAPL")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--news-source", default="empty", choices=["empty", "csv", "fnspid"])
    ap.add_argument("--news-csv", default=None, help="Path to news CSV/Parquet when --news-source=csv")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    panel = assemble_panel(
        args.ticker,
        args.start,
        args.end,
        news_source=args.news_source,
        news_csv=args.news_csv,
        use_cache=not args.no_cache,
    )
    print()
    print(_summary(panel, args.ticker))


if __name__ == "__main__":
    main()
