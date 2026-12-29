"""Bull/bear regime indicator (design doc §3, Step 3).

Backward-looking only — built from the SPY benchmark, never from the
target stock, and lagged one day: the regime for day *t* uses closes up to
*t*-1, so the crash that triggers a bear market does not pick its own bucket.
Two binary outputs ``is_bull``, ``is_bear`` (mutually exclusive on every trading day after the initial warm-up).

Rule (modified Lunde-Timmermann / 200-DMA + drawdown):

* Maintain a rolling running peak of the SPY adjusted close.
* If close < peak × (1 − drawdown_threshold) → switch to bear.
* In bear regime, accumulate a new local trough; switch back to bull
  when close > trough × (1 + recovery_threshold) **AND** close > 200-DMA.
* Otherwise hold the previous state.

Defaults: 200-day MA, 15% drawdown to enter bear, 20% rally + above MA to exit.
The numbers can be tuned; the doc says "200-day MA + 15% drawdown rule".
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeParams:
    ma_window: int = 200
    drawdown: float = 0.15      # enter bear at -15% from running peak
    recovery: float = 0.20      # exit bear at +20% from running trough
    require_above_ma: bool = True  # also require price > 200-DMA to exit bear


def regime_from_benchmark(close_spy: pd.Series, params: RegimeParams = RegimeParams()) -> pd.DataFrame:
    """Return a DataFrame indexed by date with columns is_bull, is_bear (booleans)."""
    s = close_spy.dropna().sort_index()
    ma = s.rolling(params.ma_window, min_periods=params.ma_window).mean()

    state = np.full(len(s), 0, dtype=np.int8)  # 1 = bull, -1 = bear, 0 = warm-up
    peak = -np.inf
    trough = np.inf
    cur = 1  # start in bull once warm-up clears

    values = s.to_numpy()
    ma_vals = ma.to_numpy()

    for i, px in enumerate(values):
        if np.isnan(ma_vals[i]):
            state[i] = 0
            peak = max(peak, px)
            continue

        if cur == 1:
            peak = max(peak, px)
            if px <= peak * (1.0 - params.drawdown):
                cur = -1
                trough = px
        else:  # bear
            trough = min(trough, px)
            up_ok = px >= trough * (1.0 + params.recovery)
            ma_ok = (not params.require_above_ma) or (px > ma_vals[i])
            if up_ok and ma_ok:
                cur = 1
                peak = px

        state[i] = cur

    out = pd.DataFrame(
        {
            "is_bull": state == 1,
            "is_bear": state == -1,
        },
        index=s.index,
    )
    out = out.shift(1, fill_value=False)
    out.index.name = "date"
    return out


def attach_regime(panel: pd.DataFrame, params: RegimeParams = RegimeParams()) -> pd.DataFrame:
    """Add is_bull / is_bear columns to an existing daily panel (in-place safe)."""
    if "close_spy" not in panel.columns:
        raise KeyError("panel must contain 'close_spy' to compute regime")
    reg = regime_from_benchmark(panel["close_spy"], params)
    out = panel.join(reg, how="left")
    out["is_bull"] = out["is_bull"].fillna(False).astype(bool)
    out["is_bear"] = out["is_bear"].fillna(False).astype(bool)
    return out


if __name__ == "__main__":
    import sys

    ROOT = Path(__file__).resolve().parent.parent
    ticker = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").upper()
    panel = pd.read_parquet(ROOT / "data" / "processed" / f"{ticker}_panel.parquet")
    panel = attach_regime(panel)
    print("regime distribution:")
    print(panel[["is_bull", "is_bear"]].sum())
    print("bear episodes (transitions into bear):")
    diff = panel["is_bear"].astype(int).diff()
    enter_bear = panel.index[diff == 1]
    exit_bear = panel.index[diff == -1]
    for s, e in zip(enter_bear, exit_bear):
        print(f"  {s.date()} → {e.date()}  ({(e - s).days} days)")
    if len(enter_bear) > len(exit_bear):
        print(f"  {enter_bear[-1].date()} → (open)")
