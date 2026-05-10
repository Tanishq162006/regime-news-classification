"""Validation battery (design doc §6 + Step 6 of the project prompt).

Four checks:

1. ``earnings_hit_rate`` — of earnings dates with |CAR_2d| > 5%, fraction
   flagged news-active within ±2 trading days. **Target ≥ 70%.**
2. ``fomc_overlap`` — fraction of FOMC dates falling in news-active windows.
   Sanity statistic, no target.
3. ``placebo_test`` — shuffle ``sent_innov`` labels uniformly, refit detectors,
   verify ensemble active drops to ~0.
4. ``oos_split`` — fit detectors on the first ``train_frac`` of the sample,
   apply parameters to the held-out tail, report stability of active fraction.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from pipeline.detectors import DetectorBundle, run_all


@dataclass
class ValidationReport:
    earnings_hit_rate: float
    earnings_hit_n: int
    earnings_total_n: int
    fomc_overlap: float
    placebo_active_frac: float
    train_active_frac: float
    test_active_frac: float
    detail: dict


def _car(ret: pd.Series, dates: pd.Index, window: int = 2) -> pd.Series:
    """Cumulative abnormal return |sum of ret_t over [d-window..d+window]| approx."""
    out = {}
    pos = {ts: i for i, ts in enumerate(ret.index)}
    arr = ret.to_numpy()
    for d in dates:
        i = pos.get(d)
        if i is None:
            continue
        lo = max(0, i - window)
        hi = min(len(arr), i + window + 1)
        out[d] = float(np.nansum(arr[lo:hi]))
    return pd.Series(out)


def earnings_hit_rate(panel: pd.DataFrame, news_state: pd.Series, ret_col: str,
                      window: int = 2, car_threshold: float = 0.05) -> tuple[float, int, int]:
    """Fraction of large-CAR earnings dates flagged active within ±window days."""
    earn = panel.index[panel["is_earnings"]]
    if len(earn) == 0:
        return float("nan"), 0, 0
    car = _car(panel[ret_col], earn, window=window)
    big = car[car.abs() >= car_threshold].index

    pos = {ts: i for i, ts in enumerate(panel.index)}
    state = news_state.astype(bool).to_numpy()
    hits = 0
    for d in big:
        i = pos.get(d)
        if i is None:
            continue
        lo, hi = max(0, i - window), min(len(state), i + window + 1)
        if state[lo:hi].any():
            hits += 1
    n = len(big)
    return (hits / n if n else float("nan"), hits, n)


def fomc_overlap(panel: pd.DataFrame, news_state: pd.Series, window: int = 0) -> float:
    fomc = panel.index[panel["is_fomc"]]
    if len(fomc) == 0:
        return float("nan")
    state = news_state.astype(bool)
    if window == 0:
        return float(state.reindex(fomc).fillna(False).mean())
    pos = {ts: i for i, ts in enumerate(panel.index)}
    arr = state.to_numpy()
    hits = 0
    for d in fomc:
        i = pos.get(d)
        if i is None:
            continue
        lo, hi = max(0, i - window), min(len(arr), i + window + 1)
        if arr[lo:hi].any():
            hits += 1
    return hits / len(fomc)


def placebo_test(returns: pd.Series, sent_innov: pd.Series, seed: int = 7) -> tuple[float, DetectorBundle]:
    """Shuffle sent_innov; rerun detectors; return ensemble active fraction (should ≈ 0)."""
    rng = np.random.default_rng(seed)
    shuffled = pd.Series(rng.permutation(sent_innov.to_numpy()), index=sent_innov.index)
    bundle = run_all(returns, shuffled)
    return float(bundle.news_state.mean()), bundle


def oos_split(returns: pd.Series, sent_innov: pd.Series, train_frac: float = 0.6) -> tuple[float, float]:
    """Detectors are not "trained" parametrically per se, but the spec asks us to
    confirm the active fraction is stable across a 60/40 split."""
    n = len(returns)
    cut = int(n * train_frac)
    train_ret = returns.iloc[:cut]
    train_x = sent_innov.iloc[:cut]
    test_ret = returns.iloc[cut:]
    test_x = sent_innov.iloc[cut:]

    print("[oos] train …")
    train_bundle = run_all(train_ret, train_x)
    print("[oos] test  …")
    test_bundle = run_all(test_ret, test_x)
    return float(train_bundle.news_state.mean()), float(test_bundle.news_state.mean())


def validate_all(panel: pd.DataFrame, news_state: pd.Series, ticker: str,
                 ret_col: str | None = None) -> ValidationReport:
    ret_col = ret_col or f"ret_{ticker.lower()}"

    print("[val] earnings hit rate …")
    hit_rate, hit, total = earnings_hit_rate(panel, news_state, ret_col)
    print(f"[val]   {hit}/{total} = {hit_rate:.2%} (target ≥ 70%)")

    print("[val] FOMC overlap …")
    overlap = fomc_overlap(panel, news_state, window=0)
    overlap_w2 = fomc_overlap(panel, news_state, window=2)
    print(f"[val]   on-date={overlap:.2%}  ±2d={overlap_w2:.2%}")

    print("[val] placebo …")
    placebo_frac, _ = placebo_test(panel[ret_col], panel["sent_innov"])
    print(f"[val]   placebo ensemble active fraction = {placebo_frac:.2%} (should be ≈ 0)")

    print("[val] OOS split …")
    train_frac, test_frac = oos_split(panel[ret_col], panel["sent_innov"])
    print(f"[val]   train active = {train_frac:.2%}  test active = {test_frac:.2%}")

    return ValidationReport(
        earnings_hit_rate=hit_rate,
        earnings_hit_n=hit,
        earnings_total_n=total,
        fomc_overlap=overlap,
        placebo_active_frac=placebo_frac,
        train_active_frac=train_frac,
        test_active_frac=test_frac,
        detail={"fomc_overlap_w2": overlap_w2},
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    ticker = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").upper()
    panel = pd.read_parquet(ROOT / "data" / "processed" / f"{ticker}_panel_full.parquet")
    rep = validate_all(panel, panel["news_state"], ticker)
    print()
    print("=== validation summary ===")
    for k, v in rep.__dict__.items():
        if k == "detail":
            continue
        print(f"  {k:25s} {v}")
    print(f"  detail: {rep.detail}")
