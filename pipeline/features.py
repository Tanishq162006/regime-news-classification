"""News-feature engineering (design doc §3.1).

Three-step pipeline:

1. ``score_articles(news_df, model)`` — FinBERT (yiyanghkust/finbert-tone)
   per-article sentiment in [-1, +1].
2. ``aggregate_daily(scored_df)`` — daily ``vol``, ``sent`` (volume-weighted),
   ``novelty`` (TF-IDF topic distance vs prior 30 days), ``dispersion``
   (cross-article sentiment std).
3. ``compute_sent_innov(daily_df)`` — AR(5) residual of ``sent`` with ``vol``
   controls. Spec is emphatic: never use raw ``sent`` in regression — only
   the innovation.

A weight-free "lexicon" fallback is provided so the pipeline still works on
machines without the FinBERT model downloaded.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# ----------------------------------------------------------------------
# Article-level sentiment scoring
# ----------------------------------------------------------------------

POS_WORDS = {
    "surge", "surges", "jump", "jumps", "gain", "gains", "beat", "beats",
    "rally", "rallies", "rise", "rises", "strong", "upbeat", "bullish",
    "raise", "raises", "raised", "growth", "outperform", "upgrade",
}
NEG_WORDS = {
    "slide", "slides", "drop", "drops", "fall", "falls", "miss", "misses",
    "selloff", "weak", "concern", "concerns", "downgrade", "downgraded",
    "loss", "losses", "headwind", "pressure", "decline", "bearish",
}


def _lexicon_score(text: str) -> float:
    """Crude polarity in [-1, +1] for the FinBERT-unavailable fallback."""
    if not text:
        return 0.0
    toks = [t.strip(".,!?;:'\"()[]") for t in text.lower().split()]
    pos = sum(1 for t in toks if t in POS_WORDS)
    neg = sum(1 for t in toks if t in NEG_WORDS)
    if pos == 0 and neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def _try_load_finbert():
    """Returns (tokenizer, model) or None on failure.

    We use BertTokenizer + AutoModelForSequenceClassification directly rather
    than AutoTokenizer / transformers.pipeline — both trigger torchvision
    imports that are broken in some local envs, and BertTokenizer is the
    correct concrete class for FinBERT-tone anyway.
    """
    try:
        import torch  # noqa: F401
        from transformers import BertForSequenceClassification, BertTokenizer
    except ImportError:
        return None
    try:
        name = "yiyanghkust/finbert-tone"
        tok = BertTokenizer.from_pretrained(name)
        mdl = BertForSequenceClassification.from_pretrained(name)
        mdl.eval()
        return tok, mdl
    except Exception as exc:
        print(f"[features] FinBERT load failed ({exc}); using lexicon fallback")
        return None


def _finbert_score(scorer, texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Run FinBERT-tone in batches and return per-text polarity in [-1, +1].

    FinBERT-tone label map: 0=Neutral, 1=Positive, 2=Negative (per the model's
    config.id2label). Polarity = P(positive) − P(negative).
    """
    import torch

    tok, mdl = scorer
    id2label = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
    pos_idx = next((i for i, lab in id2label.items() if lab.startswith("pos")), None)
    neg_idx = next((i for i, lab in id2label.items() if lab.startswith("neg")), None)
    if pos_idx is None or neg_idx is None:
        return np.zeros(len(texts), dtype=float)

    out = np.zeros(len(texts), dtype=float)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = [t[:1500] if t else "" for t in texts[start:start + batch_size]]
            enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            logits = mdl(**enc).logits
            probs = torch.softmax(logits, dim=-1).numpy()
            out[start:start + len(batch)] = probs[:, pos_idx] - probs[:, neg_idx]
    return out


def score_articles(news: pd.DataFrame, use_finbert: bool = True, batch_size: int = 64) -> pd.DataFrame:
    """Add a ``sentiment`` column in [-1, +1] to the article-level frame."""
    df = news.copy()
    if df.empty:
        df["sentiment"] = []
        return df

    texts = (df["headline"].fillna("") + ". " + df["body"].fillna("")).tolist()
    scorer = _try_load_finbert() if use_finbert else None
    if scorer is not None:
        df["sentiment"] = _finbert_score(scorer, texts, batch_size=batch_size)
        df.attrs["sentiment_method"] = "finbert"
    else:
        df["sentiment"] = [_lexicon_score(t) for t in texts]
        df.attrs["sentiment_method"] = "lexicon"
    return df


# ----------------------------------------------------------------------
# Daily aggregation
# ----------------------------------------------------------------------

def _daily_novelty(scored: pd.DataFrame, lookback: int = 30) -> pd.Series:
    """TF-IDF cosine distance between today's articles and prior 30-day topic distribution."""
    by_day = scored.groupby("date")["headline"].apply(lambda s: " ".join(s.dropna().astype(str)))
    if len(by_day) < 2:
        return pd.Series(0.0, index=by_day.index)
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), stop_words="english")
    try:
        X = vec.fit_transform(by_day.tolist())
    except ValueError:
        return pd.Series(0.0, index=by_day.index)

    novelty = np.zeros(len(by_day))
    for i in range(len(by_day)):
        if i == 0:
            novelty[i] = 1.0
            continue
        lo = max(0, i - lookback)
        prev = X[lo:i]
        if prev.shape[0] == 0:
            novelty[i] = 1.0
            continue
        prev_centroid = prev.mean(axis=0)
        sim = float(cosine_similarity(np.asarray(prev_centroid), X[i].toarray())[0, 0])
        novelty[i] = 1.0 - sim
    return pd.Series(novelty, index=by_day.index, name="novelty")


def aggregate_daily(scored: pd.DataFrame) -> pd.DataFrame:
    """Collapse article-level → daily features (vol, sent, novelty, dispersion)."""
    if scored.empty:
        return pd.DataFrame(columns=["vol", "sent", "novelty", "dispersion"])

    df = scored.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)

    daily = df.groupby("date").agg(
        vol=("sentiment", "size"),
        sent=("sentiment", "mean"),  # equal-weighted within day; volume weight = count weighting
        dispersion=("sentiment", "std"),
    )
    daily["dispersion"] = daily["dispersion"].fillna(0.0)
    daily = daily.join(_daily_novelty(df), how="left")
    daily["novelty"] = daily["novelty"].fillna(0.0)
    return daily


# ----------------------------------------------------------------------
# Sentiment innovation (AR(5) residual w/ volume controls)
# ----------------------------------------------------------------------

RT_BURN_IN = 252  # days of history before the first real-time innovation
RT_REFIT = 21     # re-estimate the real-time AR once a month


def _ar_design(daily: pd.DataFrame, lags: int) -> tuple[pd.Series, pd.DataFrame]:
    s = daily["sent"]
    v = daily["vol"] if "vol" in daily.columns else pd.Series(0.0, index=s.index)
    cols = {"const": pd.Series(1.0, index=s.index)}
    for k in range(1, lags + 1):
        cols[f"sent_lag{k}"] = s.shift(k)
        cols[f"vol_lag{k}"] = v.shift(k)
    X = pd.DataFrame(cols)
    ok = X.notna().all(axis=1) & s.notna()
    return s[ok], X[ok]


def compute_sent_innov(daily: pd.DataFrame, lags: int = 5) -> pd.Series:
    """Residual of ``sent`` from AR(``lags``) with ``vol`` controls, fitted on the full sample."""
    y, X = _ar_design(daily, lags)
    if len(y) < 3 * X.shape[1]:
        return pd.Series(np.nan, index=daily.index, name="sent_innov")
    beta, *_ = np.linalg.lstsq(X.to_numpy(), y.to_numpy(), rcond=None)
    return (y - X.to_numpy() @ beta).reindex(daily.index).rename("sent_innov")


def compute_sent_innov_rt(daily: pd.DataFrame, lags: int = 5, burn_in: int = RT_BURN_IN,
                          refit: int = RT_REFIT) -> pd.Series:
    """Same residual, with coefficients estimated only on earlier days."""
    y, X = _ar_design(daily, lags)
    yv, Xv = y.to_numpy(), X.to_numpy()
    resid = np.full(len(yv), np.nan)
    for lo in range(burn_in, len(yv), refit):
        beta, *_ = np.linalg.lstsq(Xv[:lo], yv[:lo], rcond=None)
        resid[lo:lo + refit] = yv[lo:lo + refit] - Xv[lo:lo + refit] @ beta
    return pd.Series(resid, index=y.index).reindex(daily.index).rename("sent_innov_rt")


def to_trading_days(daily: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Move weekend and holiday news to the next trading day, whose return reacts to it.

    ``vol`` is summed and ``sent`` is volume-weighted. A trading day with no
    observation at all stays NaN: a gap in the source is not neutral news.
    ``news_share`` is the stock's articles over all GDELT articles, summed over
    the same days on both sides; NaN if the source gives no total.
    """
    days = trading_days.sort_values()
    d = daily[daily["sent"].notna() & (daily.index >= days[0]) & (daily.index <= days[-1])]
    vol = d["vol"].fillna(0).astype(float)
    # +1 keeps days with a tone reading but no recorded volume in the average.
    w = vol + 1.0
    key = days[days.searchsorted(d.index, side="left")]
    total = d["total_vol"].astype(float) if "total_vol" in d.columns else pd.Series(0.0, index=d.index)
    counted = vol.where(total > 0, 0.0)  # both sides of the share use the same days
    g = pd.DataFrame({"vol": vol, "w": w, "ws": w * d["sent"],
                      "counted": counted, "total": total}).groupby(key).sum()
    return pd.DataFrame({"vol": g["vol"], "sent": g["ws"] / g["w"],
                         "news_share": g["counted"] / g["total"].where(g["total"] > 0)}).reindex(days)


# ----------------------------------------------------------------------
# Top-level convenience
# ----------------------------------------------------------------------

@dataclass
class FeatureBundle:
    daily: pd.DataFrame
    method: str


def build_news_features(news: pd.DataFrame, use_finbert: bool = True) -> FeatureBundle:
    scored = score_articles(news, use_finbert=use_finbert)
    method = scored.attrs.get("sentiment_method", "unknown")
    daily = aggregate_daily(scored)
    return FeatureBundle(daily=daily, method=method)


def build_features_from_timeline(timeline: pd.DataFrame) -> FeatureBundle:
    """Build daily features from a pre-aggregated timeline (e.g., GDELT TimelineTone).

    Skips FinBERT/aggregation since vol and sent are already computed.
    `dispersion` and `novelty` are set to NaN — they don't enter the
    regression spec, so this loses no methodological signal.

    Expected input columns: date, ticker, vol, sent (other columns ignored).
    """
    if timeline.empty:
        return FeatureBundle(daily=pd.DataFrame(columns=["vol", "sent", "dispersion", "novelty"]),
                             method="gdelt_timeline")

    df = timeline.copy()
    if "date" not in df.columns or "vol" not in df.columns or "sent" not in df.columns:
        raise KeyError(f"timeline frame missing required columns. Got {list(df.columns)}, need date+vol+sent")

    # Normalize date to NY-day, tz-naive (consistent with Phase 1 panel)
    if pd.api.types.is_datetime64_any_dtype(df["date"]) and df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    else:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    if "gdelt_total_vol" in df.columns:
        df["total_vol"] = df["gdelt_total_vol"]
    keep = [c for c in ("vol", "sent", "total_vol") if c in df.columns]
    daily = df.set_index("date").sort_index()[keep]
    daily["dispersion"] = float("nan")  # not derivable from pre-aggregated tone
    daily["novelty"] = float("nan")     # likewise — would need headlines
    return FeatureBundle(daily=daily, method="gdelt_timeline")


def attach_news_features(panel: pd.DataFrame, daily_features: pd.DataFrame, lags: int = 5) -> pd.DataFrame:
    """Put daily news on the trading-day panel and compute the sentiment innovations.

    Adds ``vol``, ``sent``, ``news_share``, ``has_news_data``, ``sent_innov`` (AR fitted on the
    full sample) and ``sent_innov_rt`` (AR fitted on earlier days only). Days
    without news data stay NaN, so the detectors and the regression drop them
    instead of calling them dormant.
    """
    out = panel.copy()
    extra = [c for c in ("dispersion", "novelty") if c in daily_features.columns]
    if len(daily_features):
        news = to_trading_days(daily_features, out.index)
    else:
        news = pd.DataFrame({"vol": np.nan, "sent": np.nan, "news_share": np.nan}, index=out.index)
    for c in ("vol", "sent", "news_share"):
        out[c] = news[c]
    out = out.join(daily_features[extra], how="left")
    out["has_news_data"] = out["sent"].notna()
    out["sent_innov"] = compute_sent_innov(news, lags=lags)
    out["sent_innov_rt"] = compute_sent_innov_rt(news, lags=lags)
    return out


if __name__ == "__main__":
    import sys

    ROOT = Path(__file__).resolve().parent.parent
    ticker = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").upper()
    panel = pd.read_parquet(ROOT / "data" / "processed" / f"{ticker}_panel.parquet")

    timeline_path = ROOT / "data" / "raw" / f"news_{ticker}_timeline.parquet"
    article_path = ROOT / "data" / "raw" / f"news_{ticker}.parquet"

    if timeline_path.exists():
        print(f"[features] reading timeline: {timeline_path}")
        timeline = pd.read_parquet(timeline_path)
        print(f"[features] timeline rows: {len(timeline):,}")
        bundle = build_features_from_timeline(timeline)
    elif article_path.exists():
        print(f"[features] reading article-level: {article_path}")
        news = pd.read_parquet(article_path)
        print(f"[features] news rows: {len(news):,}  finbert: trying…")
        bundle = build_news_features(news, use_finbert=True)
    else:
        raise SystemExit(
            f"Real news data required at one of:\n"
            f"  {timeline_path}  (preferred — GDELT TimelineTone)\n"
            f"  {article_path}  (article-level fallback)\n"
            "See README. Synthetic data is not allowed."
        )

    print(f"[features] sentiment method: {bundle.method}")
    print(bundle.daily.head())
    print(bundle.daily.describe())

    out = attach_news_features(panel, bundle.daily)
    out_path = ROOT / "data" / "processed" / f"{ticker}_panel_with_news.parquet"
    out.to_parquet(out_path)
    print(f"[features] wrote {out_path}  ({len(out)} rows)")
