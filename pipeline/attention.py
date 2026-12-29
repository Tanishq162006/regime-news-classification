"""News state from abnormal news volume. The rule is fixed in docs/NEWS_STATE_RULE.md.

Adds four columns to a panel that has ``news_share`` (see ``features``):

* ``news_state_vol`` / ``news_eligible_vol``   — main rule: attention on the
  previous trading day was above the 80th percentile of the 60 days before it.
* ``news_state_same`` / ``news_eligible_same`` — same cut on day *t*'s own
  attention. Descriptive only: large returns create same-day news.
"""
from __future__ import annotations

import pandas as pd

WINDOW = 60
QUANTILE = 0.80
MIN_DAYS = 40


def abnormal_attention(share: pd.Series, window: int = WINDOW, quantile: float = QUANTILE,
                       min_days: int = MIN_DAYS) -> tuple[pd.Series, pd.Series]:
    """(abnormal, defined): is day s above the quantile of its own previous ``window`` days?"""
    cutoff = share.shift(1).rolling(window, min_periods=min_days).quantile(quantile)
    return share > cutoff, share.notna() & cutoff.notna()


def attach_volume_state(panel: pd.DataFrame, **kwargs) -> pd.DataFrame:
    if "news_share" not in panel.columns:
        raise KeyError("panel has no news_share; rebuild it with attach_news_features")
    abnormal, defined = abnormal_attention(panel["news_share"], **kwargs)
    out = panel.copy()
    out["news_state_same"], out["news_eligible_same"] = abnormal & defined, defined
    out["news_state_vol"] = (abnormal & defined).shift(1, fill_value=False)
    out["news_eligible_vol"] = defined.shift(1, fill_value=False)
    return out
