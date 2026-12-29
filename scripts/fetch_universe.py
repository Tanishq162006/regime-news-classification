"""Fetch panels and GDELT news for the pooled-test stocks. Safe to stop and rerun:
finished stocks are skipped and every GDELT reply is kept.

    python scripts/fetch_universe.py --hours 8
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_pipeline import load_panel, load_timeline

START, END = "2010-01-01", "2025-12-31"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--pause", type=float, default=60.0, help="seconds to wait after a failed stock")
    args = ap.parse_args()
    deadline = time.time() + args.hours * 3600
    # One stock per sector in turn, so a partial download still spans every industry.
    universe = pd.read_csv(ROOT / "data" / "universe.csv", keep_default_na=False)
    todo = universe.sort_values(["rank", "sector"])["ticker"].tolist()
    while todo and time.time() < deadline:
        for t in list(todo):
            if time.time() > deadline:
                break
            try:
                load_panel(t, START, END)
                load_timeline(t, START, END, verbose=False)
                todo.remove(t)
                print(f"{time.strftime('%H:%M')} {t} done, {len(todo)} left", flush=True)
            except Exception as e:  # keep going: the next pass retries it
                print(f"{time.strftime('%H:%M')} {t} FAILED {type(e).__name__}: {str(e)[:120]}", flush=True)
                time.sleep(args.pause)
    print("not fetched:", todo or "none")


if __name__ == "__main__":
    main()
