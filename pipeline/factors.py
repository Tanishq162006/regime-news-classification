"""Fama-French 5 + momentum loader.

Fetches daily factor CSV ZIPs from Ken French's data library directly via
HTTPS. We bypass `pandas-datareader` because it's broken under pandas 3.0.

Output frame columns (decimals, not percent):
    mkt_rf, smb, hml, rmw, cma, mom, rf
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
FF5_URL = f"{BASE}/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
MOM_URL = f"{BASE}/F-F_Momentum_Factor_daily_CSV.zip"

_HEADERS = {"User-Agent": "Mozilla/5.0 (research; tanisshqajain@gmail.com)"}


def _fetch_zip_csv(url: str) -> bytes:
    r = requests.get(url, headers=_HEADERS, timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise RuntimeError(f"No CSV inside {url}")
        return z.read(names[0])


def _parse_french_csv(raw: bytes) -> pd.DataFrame:
    """Ken French CSVs have a header preamble and sometimes annual sections at the bottom.

    We locate the first row whose first cell is an 8-digit yyyymmdd, parse the
    contiguous block of such rows, and stop when the format breaks.
    """
    text = raw.decode("latin-1")
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        first = ln.split(",", 1)[0].strip()
        if len(first) == 8 and first.isdigit():
            start = i
            break
    if start is None:
        raise RuntimeError("Could not locate data block in Ken French CSV")

    end = start
    for j in range(start, len(lines)):
        first = lines[j].split(",", 1)[0].strip()
        if len(first) == 8 and first.isdigit():
            end = j + 1
        else:
            break

    header_line = lines[start - 1] if start > 0 else ""
    header_cols = [c.strip() for c in header_line.split(",") if c.strip()]
    block = "\n".join([",".join([""] + header_cols)] + lines[start:end])

    df = pd.read_csv(io.StringIO(block))
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df = df.set_index("date").sort_index()
    df = df.astype(float) / 100.0  # percent → decimal
    return df


def load_factors(start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    """Return daily FF5 + momentum + risk-free, indexed by date (decimals)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"factors_{start}_{end}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)

    ff5 = _parse_french_csv(_fetch_zip_csv(FF5_URL))
    mom = _parse_french_csv(_fetch_zip_csv(MOM_URL))

    ff5.columns = [c.strip().lower().replace("-", "_") for c in ff5.columns]
    mom.columns = [c.strip().lower() for c in mom.columns]
    mom = mom.rename(columns={mom.columns[0]: "mom"})

    df = ff5.join(mom, how="inner")
    df.index = df.index.tz_localize(None).normalize()
    df.index.name = "date"

    df = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    df.to_parquet(cache)
    return df


if __name__ == "__main__":
    out = load_factors("2010-01-01", "2025-12-31")
    print(out.head())
    print(out.tail())
    print("rows:", len(out), "cols:", list(out.columns))
