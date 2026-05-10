"""News-corpus loaders.

Provides a small ``NewsLoader`` interface so the rest of the pipeline can
work the same way regardless of where the news corpus comes from
(FNSPID, NewsAPI, RavenPack, a local CSV).

Phase 1 ships:

* ``EmptyNewsLoader``  — returns an empty frame; lets the full panel
  assemble end-to-end before any news source is wired up.
* ``CsvNewsLoader``    — reads a local CSV/Parquet with columns
  ``[date, ticker, headline, body, source]``.
* ``FnspidNewsLoader`` — streams the FNSPID dataset
  (``Zihan1004/FNSPID`` on Hugging Face Hub, ~20 GB), filters by ticker.

Each loader returns a frame with columns:
    date (datetime, NY-day-normalized), ticker, headline, body, source
Rows are deduped by headline cosine-similarity > 0.95 within the same day
(to suppress wire-rebroadcasts of the same story).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


class NewsLoader(Protocol):
    name: str

    def load(self, ticker: str, start: str, end: str) -> pd.DataFrame: ...


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    required = ["date", "ticker", "headline", "body", "source"]
    for c in required:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[required].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_convert("America/New_York")
    df["date"] = df["date"].dt.normalize().dt.tz_localize(None)
    df["headline"] = df["headline"].fillna("").astype(str).str.strip()
    df["body"] = df["body"].fillna("").astype(str)
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["source"] = df["source"].fillna("unknown").astype(str)
    df = df[df["headline"] != ""].dropna(subset=["date"]).reset_index(drop=True)
    return df


def dedupe_by_headline(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Within each (ticker, date) drop rows whose headline cosine-similarity > threshold."""
    if df.empty:
        return df
    keep_mask = np.ones(len(df), dtype=bool)
    for (_, _), idx in df.groupby(["ticker", "date"], sort=False).groups.items():
        idx = list(idx)
        if len(idx) < 2:
            continue
        texts = df.loc[idx, "headline"].tolist()
        try:
            vec = TfidfVectorizer().fit_transform(texts)
        except ValueError:
            continue
        sim = cosine_similarity(vec)
        local_keep = np.ones(len(idx), dtype=bool)
        for i in range(len(idx)):
            if not local_keep[i]:
                continue
            for j in range(i + 1, len(idx)):
                if local_keep[j] and sim[i, j] > threshold:
                    local_keep[j] = False
        for i, k in zip(idx, local_keep):
            if not k:
                keep_mask[i] = False
    return df.loc[keep_mask].reset_index(drop=True)


@dataclass
class EmptyNewsLoader:
    name: str = "empty"

    def load(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        return pd.DataFrame(columns=["date", "ticker", "headline", "body", "source"])


@dataclass
class CsvNewsLoader:
    path: str | Path
    name: str = "csv"

    def load(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        p = Path(self.path)
        if not p.exists():
            raise FileNotFoundError(f"News corpus not found at {p}")
        if p.suffix.lower() in {".parquet", ".pq"}:
            df = pd.read_parquet(p)
        else:
            df = pd.read_csv(p)
        df = _normalize(df)
        df = df[df["ticker"] == ticker.upper()]
        df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
        return dedupe_by_headline(df)


@dataclass
class FnspidNewsLoader:
    """Stream the FNSPID stock-news dataset and filter by ticker.

    Requires ``pip install datasets`` and a Hugging Face cache dir with disk
    headroom. The first call downloads ~20 GB. Subsequent calls hit the
    local cache.
    """
    name: str = "fnspid"
    repo_id: str = "Zihan1004/FNSPID"

    def load(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        try:
            from datasets import load_dataset  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "FnspidNewsLoader requires `pip install datasets`. "
                "Or use --news-source empty / --news-csv <path>."
            ) from exc

        ds = load_dataset(self.repo_id, split="train", streaming=True)
        rows: list[dict] = []
        upper = ticker.upper()
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        for r in ds:
            sym = str(r.get("Stock_symbol") or r.get("ticker") or "").upper()
            if sym != upper:
                continue
            d = pd.to_datetime(r.get("Date") or r.get("date"), errors="coerce", utc=True)
            if pd.isna(d):
                continue
            if d.tz_convert("America/New_York").normalize().tz_localize(None) < start_ts:
                continue
            if d.tz_convert("America/New_York").normalize().tz_localize(None) > end_ts:
                continue
            rows.append({
                "date": d,
                "ticker": sym,
                "headline": r.get("Article_title") or r.get("title") or "",
                "body": r.get("Article") or r.get("body") or "",
                "source": r.get("Publisher") or r.get("source") or "fnspid",
            })
        df = pd.DataFrame(rows)
        df = _normalize(df)
        return dedupe_by_headline(df)


def get_loader(source: str, csv_path: str | None = None) -> NewsLoader:
    """Resolve a loader from a source name."""
    if source == "empty":
        return EmptyNewsLoader()
    if source == "csv":
        if not csv_path:
            raise ValueError("--news-csv is required when --news-source=csv")
        return CsvNewsLoader(path=csv_path)
    if source == "fnspid":
        return FnspidNewsLoader()
    raise ValueError(f"Unknown news source: {source!r}")


def aggregate_daily(news: pd.DataFrame) -> pd.DataFrame:
    """Collapse article-level news to daily counts; richer features come in Phase 2."""
    if news.empty:
        return pd.DataFrame(columns=["news_count"])
    out = news.groupby("date").size().rename("news_count").to_frame()
    return out


if __name__ == "__main__":
    loader = EmptyNewsLoader()
    df = loader.load("AAPL", "2010-01-01", "2025-12-31")
    print("empty loader rows:", len(df))
    print("daily aggregate:")
    print(aggregate_daily(df))
