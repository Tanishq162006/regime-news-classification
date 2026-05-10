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
    data/processed/<TICKER>_coefficients.parquet
    data/processed/<TICKER>_wald_pairs.parquet

GDELT rate limit (1 req per 5s) is shared across all parallel workers, so
parallel speedup is bounded by API throttling — typically 2-3 effective workers
before retries dominate. For larger universes consider GDELT BigQuery instead.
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
from pipeline.detectors import detector_kalman, detector_granger, detector_bai_perron, ensemble
from pipeline.regression import run_regression
from pipeline.news_loaders.gdelt_timeline import GdeltTimelineLoader


def run_ticker(ticker: str, start: str, end: str,
               skip_existing: bool = True, verbose: bool = True) -> dict:
    """Run the full pipeline for one ticker. Returns a dict of artifact paths + summary stats."""
    ticker = ticker.upper()
    rcol = f"ret_{ticker.lower()}"

    panel_path = ROOT / "data" / "processed" / f"{ticker}_panel.parquet"
    timeline_path = ROOT / "data" / "raw" / f"news_{ticker}_timeline.parquet"
    feats_path = ROOT / "data" / "processed" / f"{ticker}_panel_with_news.parquet"
    full_path = ROOT / "data" / "processed" / f"{ticker}_panel_full.parquet"
    coef_path = ROOT / "data" / "processed" / f"{ticker}_coefficients.parquet"
    pairs_path = ROOT / "data" / "processed" / f"{ticker}_wald_pairs.parquet"

    out: dict = {"ticker": ticker, "ok": False, "stages": {}}
    t_total = time.time()

    try:
        # Stage 1 — Phase 1 panel
        t0 = time.time()
        if skip_existing and panel_path.exists():
            if verbose: print(f"[{ticker}] (1/5) panel cached", flush=True)
        else:
            if verbose: print(f"[{ticker}] (1/5) assembling panel", flush=True)
            assemble_panel(ticker, start, end, news_source="empty")
        out["stages"]["panel"] = round(time.time() - t0, 1)

        panel = pd.read_parquet(panel_path)

        # Stage 2 — GDELT timeline fetch
        t0 = time.time()
        if skip_existing and timeline_path.exists():
            if verbose: print(f"[{ticker}] (2/5) timeline cached", flush=True)
            timeline = pd.read_parquet(timeline_path)
        else:
            if verbose: print(f"[{ticker}] (2/5) fetching GDELT timeline", flush=True)
            tl_start = max(start, "2017-01-01")  # GDELT DOC 2.0 minimum
            timeline = GdeltTimelineLoader().load(ticker, tl_start, end, verbose=verbose)
            timeline.to_parquet(timeline_path, index=False)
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
        panel_full = attach_regime(panel_w_news)
        A = detector_kalman(panel_full[rcol], panel_full["sent_innov"])
        B = detector_granger(panel_full[rcol], panel_full["sent_innov"])
        C = detector_bai_perron(panel_full[rcol], panel_full["sent_innov"])
        bundle_det = ensemble(A.active, B, C, smooth_window=5)
        panel_full = panel_full.join(bundle_det.news_state)
        panel_full["news_state"] = panel_full["news_state"].fillna(False).astype(bool)
        panel_full["det_kalman"] = bundle_det.a.astype(int)
        panel_full["det_granger"] = bundle_det.b.astype(int)
        panel_full["det_bai_perron"] = bundle_det.c.astype(int)
        panel_full.to_parquet(full_path)
        out["stages"]["detectors"] = round(time.time() - t0, 1)
        out["news_active_days"] = int(bundle_det.news_state.sum())
        out["kalman_active_days"] = int(bundle_det.a.sum())

        # Stage 5 — regression
        t0 = time.time()
        if verbose: print(f"[{ticker}] (5/5) regression", flush=True)
        result = run_regression(panel_full, ticker, hac_lags=5, rw_bootstrap=500)
        result.coef_table.to_parquet(coef_path)
        result.pairs.to_parquet(pairs_path)
        out["stages"]["regression"] = round(time.time() - t0, 1)
        out["n_obs"] = result.n_obs
        out["r2"] = round(result.r2, 4)
        out["bucket_sizes"] = result.bucket_n.set_index("bucket")["n"].to_dict()

        out["ok"] = True
        out["total_seconds"] = round(time.time() - t_total, 1)
        if verbose:
            print(f"[{ticker}] ✓ done in {out['total_seconds']}s   "
                  f"news_active={out['news_active_days']} R²={out['r2']}", flush=True)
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
    ap.add_argument("--parallel", type=int, default=1, help="parallel workers (bounded by GDELT rate limit)")
    ap.add_argument("--no-skip-existing", action="store_true", help="re-run even if outputs exist")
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
            print(f"  {r['ticker']:<6}  ok    n={r['n_obs']:<5} R²={r['r2']:<7} "
                  f"active={r['news_active_days']:<5} time={r['total_seconds']}s")
        else:
            print(f"  {r['ticker']:<6}  FAIL  {r.get('error', '?')}")

    df = pd.DataFrame(results)
    out_path = ROOT / "results" / "universe_run.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"\nrun summary → {out_path}")


if __name__ == "__main__":
    main()
