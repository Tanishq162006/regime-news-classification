"""End-to-end per-ticker pipeline: assemble → fetch → features → detectors → regression.

Foundation for Phase 4 universe scaling. Single ticker:

    python scripts/run_pipeline.py --ticker AAPL

Multiple tickers (sequential, simplest):

    python scripts/run_pipeline.py --tickers AAPL,MSFT,NVDA

Multiple tickers in parallel (Phase 4 path):

    python scripts/run_pipeline.py --tickers AAPL,MSFT,NVDA --parallel 3

Each ticker independently produces:
    data/processed/<TICKER>_panel.parquet
    data/raw/news_<TICKER>_timeline.parquet
    data/processed/<TICKER>_panel_with_news.parquet
    data/processed/<TICKER>_panel_full.parquet
    data/processed/<TICKER>_coefficients<S>.parquet
    data/processed/<TICKER>_wald_pairs<S>.parquet
    data/processed/<TICKER>_bucket_counts<S>.parquet

with one set per news state, <S> being:
    _vol    abnormal news volume on the previous day (main result)
    _same   abnormal news volume on the day itself (descriptive)
    (none)  detector ensemble, full sample (robustness, descriptive)
    _rt     detector ensemble, one-sided (robustness)

The main rule is fixed in docs/NEWS_STATE_RULE.md. H4 can be tested with ``_vol``
and ``_rt``. The full-sample detector state is chosen where the return-news slope
is significant, so it cannot test H4.

Cached panels and timelines are reused only if this script wrote them with the
current ``DATA_VERSION`` and they cover the requested dates. Files written by an
earlier version, or by another command, carry no stamp and are rebuilt.

GDELT requests go out one at a time across all workers (its limit is per IP), so
``--parallel`` overlaps the computation but does not speed up the fetching. For
larger universes consider GDELT BigQuery instead.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline.assemble import assemble_panel
from pipeline.regime import attach_regime
from pipeline.features import attach_news_features, build_features_from_timeline
from pipeline.attention import attach_volume_state
from pipeline.detectors import attach_news_states
from pipeline.regression import run_regression
from pipeline.news_loaders.gdelt_timeline import GdeltTimelineLoader

# Increase when a change in pipeline/ alters what a cached panel or timeline
# contains. Version 2 (2026-12-24): GDELT day alignment, company-name queries,
# after-close earnings dating. Version 3: weekend FOMC announcements moved to the
# next trading day. Unstamped files are version 1.
DATA_VERSION = 3

# Suffixes of the news-state columns and result files. "_vol" is the main rule
# (docs/NEWS_STATE_RULE.md); "_same" is its same-day version; "" and "_rt" are
# the detector ensemble, full-sample and one-sided, kept as robustness checks.
STATES = ("_vol", "_same", "", "_rt")
GDELT_START = "2017-01-01"  # GDELT DOC 2.0 minimum


def _read_cache(path: Path, start: str, end: str) -> pd.DataFrame | None:
    """Rows of a cached frame in [start, end], or None if it must be rebuilt."""
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    stamp, df.attrs = df.attrs, {}
    if stamp.get("data_version") != DATA_VERSION or stamp["start"] > start or stamp["end"] < end:
        return None
    dates = df["date"] if "date" in df.columns else df.index
    return df[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]


def _write_cache(df: pd.DataFrame, path: Path, start: str, end: str) -> None:
    """Write with a version stamp; pandas stores ``attrs`` in the parquet metadata."""
    stamped = df.copy()
    stamped.attrs = {"data_version": DATA_VERSION, "start": start, "end": end}
    stamped.to_parquet(path)


def load_panel(ticker: str, start: str, end: str, use_cache: bool = True) -> tuple[pd.DataFrame, bool]:
    """Phase 1 panel for [start, end]. Returns (panel, came from cache)."""
    path = ROOT / "data" / "processed" / f"{ticker}_panel.parquet"
    cached = _read_cache(path, start, end) if use_cache else None
    if cached is not None:
        return cached, True
    panel = assemble_panel(ticker, start, end, news_source="empty")
    if panel["is_earnings"].any():  # none usually means yfinance failed: retry next time
        _write_cache(panel, path, start, end)
    return panel, False


def load_timeline(ticker: str, start: str, end: str, use_cache: bool = True,
                  verbose: bool = True) -> tuple[pd.DataFrame, bool]:
    """GDELT daily timeline for [start, end]. Returns (timeline, came from cache)."""
    start = max(start, GDELT_START)
    path = ROOT / "data" / "raw" / f"news_{ticker}_timeline.parquet"
    cached = _read_cache(path, start, end) if use_cache else None
    if cached is not None:
        return cached, True
    timeline = GdeltTimelineLoader().load(ticker, start, end, verbose=verbose)
    if timeline.empty:
        raise RuntimeError(f"GDELT returned no data for {ticker} {start} → {end}")
    _write_cache(timeline, path, start, end)
    return timeline, False


def run_ticker(ticker: str, start: str, end: str,
               skip_existing: bool = True, verbose: bool = True) -> dict:
    """Run the full pipeline for one ticker. Returns a dict of artifact paths + summary stats."""
    ticker = ticker.upper()
    rcol = f"ret_{ticker.lower()}"

    feats_path = ROOT / "data" / "processed" / f"{ticker}_panel_with_news.parquet"
    full_path = ROOT / "data" / "processed" / f"{ticker}_panel_full.parquet"

    out: dict = {"ticker": ticker, "ok": False, "stages": {}}
    t_total = time.time()

    try:
        # Stage 1 — Phase 1 panel
        t0 = time.time()
        if verbose: print(f"[{ticker}] (1/5) panel", flush=True)
        panel, cached = load_panel(ticker, start, end, use_cache=skip_existing)
        if verbose and cached: print(f"[{ticker}]       cached", flush=True)
        out["stages"]["panel"] = round(time.time() - t0, 1)

        # Stage 2 — GDELT timeline fetch
        t0 = time.time()
        if verbose: print(f"[{ticker}] (2/5) GDELT timeline", flush=True)
        timeline, cached = load_timeline(ticker, start, end, use_cache=skip_existing, verbose=verbose)
        if verbose and cached: print(f"[{ticker}]       cached", flush=True)
        out["stages"]["timeline"] = round(time.time() - t0, 1)
        out["timeline_rows"] = len(timeline)

        # Stage 3 — daily features
        t0 = time.time()
        if verbose: print(f"[{ticker}] (3/5) computing features", flush=True)
        bundle = build_features_from_timeline(timeline)
        panel_w_news = attach_news_features(panel, bundle.daily)
        panel_w_news.to_parquet(feats_path)
        out["stages"]["features"] = round(time.time() - t0, 1)

        # Stage 4 — regime + detectors
        t0 = time.time()
        if verbose: print(f"[{ticker}] (4/5) regime + detectors", flush=True)
        panel_full = attach_volume_state(attach_news_states(attach_regime(panel_w_news), rcol))
        panel_full.to_parquet(full_path)
        out["stages"]["detectors"] = round(time.time() - t0, 1)
        out["kalman_active_days"] = int(panel_full["det_kalman"].sum())
        for suffix in STATES:
            out[f"news_active_days{suffix}"] = int(panel_full[f"news_state{suffix}"].sum())

        # Stage 5 — regression
        t0 = time.time()
        if verbose: print(f"[{ticker}] (5/5) regression", flush=True)
        for suffix in STATES:
            result = run_regression(panel_full, ticker, hac_lags=5, rw_bootstrap=1000,
                                    state_col=f"news_state{suffix}")
            for name, table in (("coefficients", result.coef_table),
                                ("wald_pairs", result.pairs),
                                ("bucket_counts", result.bucket_n)):
                table.to_parquet(ROOT / "data" / "processed" / f"{ticker}_{name}{suffix}.parquet")
            out[f"n_obs{suffix}"] = result.n_obs
            out[f"r2{suffix}"] = round(result.r2, 4)
            out[f"bucket_sizes{suffix}"] = result.bucket_n.set_index("bucket")["n"].to_dict()
        out["stages"]["regression"] = round(time.time() - t0, 1)

        out["ok"] = True
        out["total_seconds"] = round(time.time() - t_total, 1)
        if verbose:
            print(f"[{ticker}] ✓ done in {out['total_seconds']}s   "
                  f"news_active={out['news_active_days_vol']} "
                  f"(same-day {out['news_active_days_same']}, "
                  f"detectors {out['news_active_days']}, "
                  f"one-sided {out['news_active_days_rt']}) R²={out['r2_vol']}", flush=True)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        if verbose:
            print(f"[{ticker}] ✗ FAILED: {out['error']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default=None, help="single ticker (alternative to --tickers)")
    ap.add_argument("--tickers", default=None, help="comma-separated list, e.g., AAPL,MSFT,NVDA")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--parallel", type=int, default=1, help="parallel workers (GDELT requests are still one at a time)")
    ap.add_argument("--no-skip-existing", action="store_true", help="rebuild the panel and timeline (raw replies cached in data/raw are still used)")
    args = ap.parse_args()

    if args.ticker and args.tickers:
        ap.error("pass --ticker OR --tickers, not both")
    if not args.ticker and not args.tickers:
        ap.error("pass --ticker or --tickers")

    tickers = [t.strip().upper() for t in (args.tickers.split(",") if args.tickers else [args.ticker])]
    skip = not args.no_skip_existing

    if args.parallel > 1 and len(tickers) > 1:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=args.parallel, backend="threading")(
            delayed(run_ticker)(t, args.start, args.end, skip, True) for t in tickers
        )
    else:
        results = [run_ticker(t, args.start, args.end, skip, True) for t in tickers]

    print("\n=== summary ===")
    for r in results:
        if r["ok"]:
            print(f"  {r['ticker']:<6}  ok    n={r['n_obs_vol']:<5} R²={r['r2_vol']:<7} "
                  f"active={r['news_active_days_vol']:<5} "
                  f"detectors={r['news_active_days']:<5} "
                  f"detectors_rt={r['news_active_days_rt']:<5} time={r['total_seconds']}s")
        else:
            print(f"  {r['ticker']:<6}  FAIL  {r.get('error', '?')}")

    df = pd.DataFrame(results)
    out_path = ROOT / "results" / "universe_run.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"\nrun summary → {out_path}")


if __name__ == "__main__":
    main()
