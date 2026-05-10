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

def compute_sent_innov(daily: pd.DataFrame, lags: int = 5) -> pd.Series:
    """Residual of ``sent`` from AR(``lags``) with ``vol`` controls.

    Implemented as OLS via numpy.linalg.lstsq to avoid a statsmodels dependency
    here — keeps this module fast for repeat runs.
    """
    if daily.empty or "sent" not in daily.columns:
        return pd.Series(dtype=float)

    s = daily["sent"].copy()
    v = daily["vol"].copy() if "vol" in daily.columns else pd.Series(0.0, index=s.index)

    X_cols = []
    names = []
    for k in range(1, lags + 1):
        X_cols.append(s.shift(k))
        names.append(f"sent_lag{k}")
        X_cols.append(v.shift(k))
        names.append(f"vol_lag{k}")
    X = pd.concat(X_cols, axis=1)
    X.columns = names
    X.insert(0, "const", 1.0)

    y = s.copy()
    valid = X.dropna().index.intersection(y.dropna().index)
    if len(valid) < lags + 5:
        return pd.Series(np.nan, index=s.index, name="sent_innov")

    Xv = X.loc[valid].to_numpy()
    yv = y.loc[valid].to_numpy()
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    yhat = Xv @ beta
    resid = pd.Series(np.nan, index=s.index, name="sent_innov")
    resid.loc[valid] = yv - yhat
    return resid


# ----------------------------------------------------------------------
# Top-level convenience
# ----------------------------------------------------------------------

@dataclass
class FeatureBundle:
    daily: pd.DataFrame
    method: str


def build_news_features(news: pd.DataFrame, use_finbert: bool = True, lags: int = 5) -> FeatureBundle:
    scored = score_articles(news, use_finbert=use_finbert)
    method = scored.attrs.get("sentiment_method", "unknown")
    daily = aggregate_daily(scored)
    daily["sent_innov"] = compute_sent_innov(daily, lags=lags)
    return FeatureBundle(daily=daily, method=method)


def build_features_from_timeline(timeline: pd.DataFrame, lags: int = 5) -> FeatureBundle:
    """Build daily features from a pre-aggregated timeline (e.g., GDELT TimelineTone).

    Skips FinBERT/aggregation since vol and sent are already computed.
    `dispersion` and `novelty` are set to NaN — they don't enter the
    regression spec, so this loses no methodological signal.

    Expected input columns: date, ticker, vol, sent (other columns ignored).
    """
    if timeline.empty:
        return FeatureBundle(daily=pd.DataFrame(columns=["vol", "sent", "dispersion", "novelty", "sent_innov"]),
                             method="gdelt_timeline")

    df = timeline.copy()
    if "date" not in df.columns or "vol" not in df.columns or "sent" not in df.columns:
        raise KeyError(f"timeline frame missing required columns. Got {list(df.columns)}, need date+vol+sent")

    # Normalize date to NY-day, tz-naive (consistent with Phase 1 panel)
    if pd.api.types.is_datetime64_any_dtype(df["date"]) and df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    else:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

    daily = df.set_index("date").sort_index()[["vol", "sent"]]
    daily["dispersion"] = float("nan")  # not derivable from pre-aggregated tone
    daily["novelty"] = float("nan")     # likewise — would need headlines
    daily["sent_innov"] = compute_sent_innov(daily, lags=lags)
    return FeatureBundle(daily=daily, method="gdelt_timeline")


def attach_news_features(panel: pd.DataFrame, daily_features: pd.DataFrame) -> pd.DataFrame:
    """Join daily features onto the trading-day panel; fill no-news days with neutral defaults."""
    out = panel.join(daily_features, how="left")
    if "vol" in out.columns:
        out["vol"] = out["vol"].fillna(0).astype(int)
    if "sent" in out.columns:
        out["sent"] = out["sent"].fillna(0.0)
    if "dispersion" in out.columns:
        out["dispersion"] = out["dispersion"].fillna(0.0)
    if "novelty" in out.columns:
        out["novelty"] = out["novelty"].fillna(0.0)
    if "sent_innov" in out.columns:
        out["sent_innov"] = out["sent_innov"].fillna(0.0)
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
