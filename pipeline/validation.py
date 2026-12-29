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

Checks 3 and 4 apply to the detector states only. The volume states
(``_vol``, ``_same``) fit no model, so both are reported as NaN for them.
"""
from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from pipeline.detectors import DetectorBundle, run_all, run_one_sided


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


def placebo_test(returns: pd.Series, sent_innov: pd.Series, seed: int = 7,
                 runner: Callable[..., DetectorBundle] = run_all,
                 n_shuffles: int = 20) -> np.ndarray:
    """Shuffle sent_innov, rerun the detectors, return the active fraction of each
    shuffle (should be ≈ 0). One shuffle is not enough: fractions vary widely
    between seeds for the one-sided state."""
    keep = returns.notna() & sent_innov.notna()
    returns, sent_innov = returns[keep], sent_innov[keep]
    rng = np.random.default_rng(seed)
    fracs = []
    with contextlib.redirect_stdout(io.StringIO()):  # run_all prints progress
        for _ in range(n_shuffles):
            bundle = runner(returns, pd.Series(rng.permutation(sent_innov.to_numpy()), index=returns.index))
            fracs.append(float(bundle.news_state[bundle.eligible].mean()))
    return np.array(fracs)


def oos_split(returns: pd.Series, sent_innov: pd.Series, train_frac: float = 0.6,
              runner: Callable[..., DetectorBundle] = run_all) -> tuple[float, float]:
    """Detectors are not "trained" parametrically per se, but the spec asks us to
    confirm the active fraction is stable across a 60/40 split."""
    keep = returns.notna() & sent_innov.notna()
    returns, sent_innov = returns[keep], sent_innov[keep]
    n = len(returns)
    cut = int(n * train_frac)
    train_ret = returns.iloc[:cut]
    train_x = sent_innov.iloc[:cut]
    test_ret = returns.iloc[cut:]
    test_x = sent_innov.iloc[cut:]

    print("[oos] train …")
    train_bundle = runner(train_ret, train_x)
    print("[oos] test  …")
    test_bundle = runner(test_ret, test_x)
    return (float(train_bundle.news_state[train_bundle.eligible].mean()),
            float(test_bundle.news_state[test_bundle.eligible].mean()))


def validate_all(panel: pd.DataFrame, news_state: pd.Series, ticker: str,
                 ret_col: str | None = None) -> ValidationReport:
    ret_col = ret_col or f"ret_{ticker.lower()}"
    name = str(news_state.name)
    rt = name.endswith("_rt")
    volume_state = name.endswith(("_vol", "_same"))
    runner, innov = (run_one_sided, "sent_innov_rt") if rt else (run_all, "sent_innov")
    # Events on days without a label can never be flagged.
    if volume_state:
        elig = panel[name.replace("news_state", "news_eligible")]
    else:
        elig = panel.get("news_eligible_rt" if rt else "news_eligible", panel[innov].notna())
    labelled = panel[elig.astype(bool)]
    news_state = news_state.reindex(labelled.index)

    print("[val] earnings hit rate …")
    hit_rate, hit, total = earnings_hit_rate(labelled, news_state, ret_col)
    print(f"[val]   {hit}/{total} = {hit_rate:.2%} (target ≥ 70%)")

    print("[val] FOMC overlap …")
    overlap = fomc_overlap(labelled, news_state, window=0)
    overlap_w2 = fomc_overlap(labelled, news_state, window=2)
    print(f"[val]   on-date={overlap:.2%}  ±2d={overlap_w2:.2%}")

    if volume_state:
        # A fixed cut on article counts: no model is fitted, so there is nothing
        # to refit on shuffled sentiment or on a training sample.
        placebo_frac = placebo_max = train_frac = test_frac = float("nan")
        print("[val] placebo and OOS split: not applicable (no model is fitted)")
    else:
        print("[val] placebo …")
        placebo = placebo_test(panel[ret_col], panel[innov], runner=runner)
        placebo_frac, placebo_max = float(placebo.mean()), float(placebo.max())
        print(f"[val]   placebo active fraction = {placebo_frac:.2%} over {len(placebo)} shuffles, "
              f"max {placebo_max:.2%} (should be ≈ 0)")

        print("[val] OOS split …")
        train_frac, test_frac = oos_split(panel[ret_col], panel[innov], runner=runner)
        print(f"[val]   train active = {train_frac:.2%}  test active = {test_frac:.2%}")

    return ValidationReport(
        earnings_hit_rate=hit_rate,
        earnings_hit_n=hit,
        earnings_total_n=total,
        fomc_overlap=overlap,
        placebo_active_frac=placebo_frac,
        train_active_frac=train_frac,
        test_active_frac=test_frac,
        detail={"fomc_overlap_w2": overlap_w2, "placebo_max": placebo_max},
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    ROOT = Path(__file__).resolve().parent.parent
    ticker = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").upper()
    panel = pd.read_parquet(ROOT / "data" / "processed" / f"{ticker}_panel_full.parquet")
    for state in ("news_state_vol", "news_state_same", "news_state", "news_state_rt"):
        print(f"\n=== {state} ===")
        rep = validate_all(panel, panel[state], ticker)
        for k, v in rep.__dict__.items():
            if k == "detail":
                continue
            print(f"  {k:25s} {v}")
        print(f"  detail: {rep.detail}")
