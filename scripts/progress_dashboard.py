"""Tiny HTTP server that serves a live-updating dashboard for the GDELT fetch.

Reads /tmp/gdelt_fetch_2024_2025.log on every poll, parses progress lines,
estimates ETA, and renders an auto-refreshing HTML page.

Usage:
    python scripts/progress_dashboard.py
    # then open http://localhost:8765/ in any browser

Stop with Ctrl-C.
"""
from __future__ import annotations

import json
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

LOG_PATH = Path("/tmp/gdelt_fetch_2024_2025.log")
PORT = 8765

DAY_LINE_RE = re.compile(
    r"\s*(\d{4}-\d{2}-\d{2})\s+articles=\s*(\d+)\s+\(raw\s+(\d+)\)\s+\((\d+)/(\d+)\s+days,\s+elapsed=(\d+)s\)"
)
ERROR_RE = re.compile(r"\s*(\d{4}-\d{2}-\d{2})\s+ERROR:\s+(.+)")
RETRY_RE = re.compile(r"\[retry (\d+)/(\d+)\]\s+(.+?)\s+— sleeping")
DONE_RE = re.compile(r"\[gdelt\] done\.\s+articles=([\d,]+)\s+days_capped_at_250=(\d+)\s+elapsed=(\d+)s")
WROTE_RE = re.compile(r"\[fetch\] wrote (\S+)")


def parse_log(path: Path) -> dict:
    if not path.exists():
        return {"status": "log_missing", "log_path": str(path)}

    text = path.read_text()
    days_completed = 0
    days_total = 0
    elapsed = 0
    last_date = None
    articles_per_day: list[int] = []
    raw_per_day: list[int] = []
    errors: list[tuple[str, str]] = []
    retries = 0
    done = None
    wrote_path = None

    for line in text.splitlines():
        m = DAY_LINE_RE.search(line)
        if m:
            last_date, art, raw, done_n, total, secs = m.groups()
            articles_per_day.append(int(art))
            raw_per_day.append(int(raw))
            days_completed = int(done_n)
            days_total = int(total)
            elapsed = int(secs)
            continue
        m = ERROR_RE.search(line)
        if m:
            errors.append(m.groups())
            continue
        if RETRY_RE.search(line):
            retries += 1
            continue
        m = DONE_RE.search(line)
        if m:
            done = {
                "articles": m.group(1),
                "days_capped": int(m.group(2)),
                "elapsed": int(m.group(3)),
            }
            continue
        m = WROTE_RE.search(line)
        if m:
            wrote_path = m.group(1)

    rate = elapsed / days_completed if days_completed else 0
    eta_remaining = (days_total - days_completed) * rate if days_total else 0
    pct = (days_completed / days_total * 100) if days_total else 0

    total_articles = sum(articles_per_day)
    total_raw = sum(raw_per_day)
    filter_rate = (total_articles / total_raw * 100) if total_raw else 0

    return {
        "status": "complete" if done else ("running" if days_completed else "starting"),
        "log_path": str(path),
        "days_completed": days_completed,
        "days_total": days_total,
        "pct": round(pct, 1),
        "elapsed_seconds": elapsed,
        "eta_seconds_remaining": int(eta_remaining),
        "rate_seconds_per_day": round(rate, 1),
        "last_date_processed": last_date,
        "articles_so_far": total_articles,
        "raw_articles_so_far": total_raw,
        "filter_pass_rate_pct": round(filter_rate, 1),
        "retries_seen": retries,
        "recent_errors": errors[-5:],
        "done": done,
        "wrote_path": wrote_path,
        "log_lines_total": len(text.splitlines()),
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AAPL GDELT Fetch Progress</title>
<meta http-equiv="refresh" content="10">
<style>
  body { font-family: -apple-system, system-ui, sans-serif; margin: 0; padding: 32px;
         background: #0d1117; color: #c9d1d9; }
  h1 { margin: 0 0 8px 0; font-size: 22px; }
  .sub { color: #8b949e; font-size: 13px; margin-bottom: 24px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; max-width: 1200px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
  .label { color: #8b949e; font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; }
  .value { font-size: 22px; font-weight: 600; color: #f0f6fc; }
  .small { font-size: 13px; color: #8b949e; margin-top: 4px; }
  .bar-wrap { background: #21262d; border-radius: 6px; height: 24px; margin: 12px 0 8px; overflow: hidden; max-width: 1200px; }
  .bar { background: linear-gradient(90deg, #2ea043, #56d364); height: 100%; transition: width 0.5s; }
  .status-running { color: #d29922; }
  .status-complete { color: #3fb950; }
  .status-starting { color: #58a6ff; }
  .status-log_missing { color: #f85149; }
  pre { background: #0d1117; border: 1px solid #30363d; padding: 12px; font-size: 12px;
        max-height: 200px; overflow: auto; border-radius: 6px; max-width: 1200px; }
</style>
</head>
<body>
<h1>AAPL — GDELT 2024-2025 Fetch Progress</h1>
<div class="sub">Status: <span class="status-__STATUS__">__STATUS_UPPER__</span> · auto-refresh every 10s · <span style="font-family: monospace">__LOG_PATH__</span></div>

<div class="bar-wrap"><div class="bar" style="width: __PCT__%"></div></div>
<div class="sub" style="margin-top:-8px;">__DAYS_DONE__/__DAYS_TOTAL__ days · __PCT__%</div>

<div class="grid">
  <div class="card">
    <div class="label">Days completed</div>
    <div class="value">__DAYS_DONE__ / __DAYS_TOTAL__</div>
    <div class="small">last processed: __LAST_DATE__</div>
  </div>
  <div class="card">
    <div class="label">Articles kept</div>
    <div class="value">__ARTICLES_FMT__</div>
    <div class="small">__FILTER_PCT__% pass rate of raw __RAW_FMT__</div>
  </div>
  <div class="card">
    <div class="label">Elapsed</div>
    <div class="value">__ELAPSED__</div>
    <div class="small">__RATE__ s/day average</div>
  </div>
  <div class="card">
    <div class="label">ETA remaining</div>
    <div class="value">__ETA__</div>
    <div class="small">at current pace</div>
  </div>
  <div class="card">
    <div class="label">Retries seen</div>
    <div class="value">__RETRIES__</div>
    <div class="small">429s + timeouts (auto-recovered)</div>
  </div>
  <div class="card">
    <div class="label">Recent errors</div>
    <div class="value" style="font-size:14px;">__ERR_COUNT__</div>
    <div class="small">__ERR_SUMMARY__</div>
  </div>
</div>

<h3 style="margin-top: 32px;">Tail of log</h3>
<pre>__TAIL__</pre>

<div class="sub" style="margin-top: 24px;">Generated at __NOW__ · refreshes every 10s</div>
</body></html>
"""


def fmt_time(s: int) -> str:
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s//60}m {s%60}s"
    return f"{s//3600}h {(s%3600)//60}m"


def render(state: dict) -> str:
    log_text = LOG_PATH.read_text() if LOG_PATH.exists() else "(log not yet written)"
    tail = "\n".join(log_text.splitlines()[-30:])
    err_lines = state.get("recent_errors", [])
    err_summary = "; ".join(f"{d}: {e[:60]}" for d, e in err_lines[-2:]) or "none"

    replacements = {
        "__STATUS__": state.get("status", "?"),
        "__STATUS_UPPER__": state.get("status", "?").upper(),
        "__LOG_PATH__": state.get("log_path", ""),
        "__PCT__": str(state.get("pct", 0)),
        "__DAYS_DONE__": str(state.get("days_completed", 0)),
        "__DAYS_TOTAL__": str(state.get("days_total", 0)),
        "__LAST_DATE__": state.get("last_date_processed") or "—",
        "__ARTICLES_FMT__": f"{state.get('articles_so_far', 0):,}",
        "__FILTER_PCT__": str(state.get("filter_pass_rate_pct", 0)),
        "__RAW_FMT__": f"{state.get('raw_articles_so_far', 0):,}",
        "__ELAPSED__": fmt_time(state.get("elapsed_seconds", 0)),
        "__RATE__": str(state.get("rate_seconds_per_day", 0)),
        "__ETA__": fmt_time(state.get("eta_seconds_remaining", 0)),
        "__RETRIES__": str(state.get("retries_seen", 0)),
        "__ERR_COUNT__": str(len(err_lines)),
        "__ERR_SUMMARY__": err_summary,
        "__TAIL__": tail.replace("<", "&lt;").replace(">", "&gt;"),
        "__NOW__": time.strftime("%H:%M:%S"),
    }
    out = HTML_TEMPLATE
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/status":
            state = parse_log(LOG_PATH)
            body = json.dumps(state, indent=2).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        state = parse_log(LOG_PATH)
        body = render(state).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass  # silence per-request logs


def main() -> None:
    httpd = HTTPServer(("127.0.0.1", PORT), Handler)
    print(f"\n  GDELT progress dashboard → http://localhost:{PORT}/")
    print(f"  log file:                    {LOG_PATH}")
    print(f"  Ctrl-C to stop\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
