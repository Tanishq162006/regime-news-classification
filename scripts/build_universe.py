"""Select the pooled-test stocks by the rule in docs/POOLED_TEST_RULE.md.

Writes data/universe.csv: ticker, name, sector, dollar_volume_2016, rank.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
PER_SECTOR = 5
CACHE = ROOT / "data" / "raw" / "dollar_volume_2016.csv"


def members() -> pd.DataFrame:
    r = requests.get(WIKI, headers={"User-Agent": "academic-research-script/1.0"}, timeout=60)
    r.raise_for_status()
    t = pd.read_html(io.StringIO(r.text), attrs={"id": "constituents"})[0]
    t = t.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector", "Date added": "added"})
    t["ticker"] = t["ticker"].str.replace(".", "-", regex=False)
    t["added"] = pd.to_datetime(t["added"], errors="coerce")
    return t.loc[t["added"] < "2017-01-01", ["ticker", "name", "sector", "added"]]


def dollar_volume(tickers: list[str], tries: int = 5) -> pd.Series:
    """Mean daily dollar volume in 2016. Failed downloads are retried, because a
    timeout would otherwise drop a stock from the ranking unnoticed."""
    if CACHE.exists():
        done = pd.read_csv(CACHE, index_col=0)["dollar_volume"]
    else:
        done = pd.Series(dtype=float, name="dollar_volume")
    for _ in range(tries):
        todo = [t for t in tickers if t not in done.index]
        for i in range(0, len(todo), 50):
            px = yf.download(todo[i:i + 50], start="2016-01-01", end="2017-01-01",
                             auto_adjust=False, progress=False, threads=4)
            dv = (px["Close"] * px["Volume"]).mean()
            done = pd.concat([done, dv[dv > 0]])
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            done.rename("dollar_volume").to_csv(CACHE)
    return done


if __name__ == "__main__":
    m = members()
    volume = dollar_volume(m["ticker"].tolist())
    m["dollar_volume_2016"] = m["ticker"].map(volume)
    print(f"{len(m)} members added before 2017; no 2016 volume for "
          f"{m.loc[m['dollar_volume_2016'].isna(), 'ticker'].tolist()}")
    m["company"] = m["name"].str.replace(r"\s*\(.*\)", "", regex=True)
    m = m.sort_values("dollar_volume_2016", ascending=False).drop_duplicates("company")
    m["rank"] = m.groupby("sector")["dollar_volume_2016"].rank(ascending=False)
    out = m[m["rank"] <= PER_SECTOR].sort_values(["sector", "rank"])
    path = ROOT / "data" / "universe.csv"
    out.drop(columns="company").to_csv(path, index=False)
    for sector, g in out.groupby("sector"):
        print(f"{sector}: " + ", ".join(g["ticker"] + "=" + g["name"]))
    print(f"{len(out)} stocks → {path}")
