# News Data Pipeline — Design Document

**Author**: TJ
**Status**: Draft for review (revised after Kaggle/FNSPID failed for AAPL)
**Scope**: How raw news articles become features in the 4-bucket conditional regression of §3.3 of the research design

---

## 1. Data source — GDELT 2.0 DOC API only

**Single source for v1**: `api.gdeltproject.org/api/v2/doc/doc` — GDELT's free public REST endpoint.

| Source | Coverage | Setup | What we get |
|---|---|---|---|
| **GDELT 2.0 DOC API** | **2017-01-01 → present** | None — public REST, no auth, no API key | Real news articles matching company queries. Returns title, URL, source, language, country, tone score per article. |

### Why GDELT-only after dropping Kaggle and FNSPID

Both the Kaggle Benzinga corpus (`miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests`) and FNSPID (`Zihan1004/FNSPID`) had the **same fatal mega-cap gap**:

| Ticker | Kaggle articles | FNSPID articles |
|---|---|---|
| MRK, NVDA, NFLX, JNJ etc. | 2,300–3,300 | similar |
| **AAPL** | **469** (all March-June 2020) | **473** (all March-June 2020) |
| **MSFT** | **0** | similar |

Mega-caps are systematically under-represented in those Benzinga-derived corpora — the scrapers were rate-limited or blocked on high-traffic ticker pages. Both datasets are unusable for AAPL.

GDELT, by contrast, scrapes news media broadly (Reuters, CNBC, Bloomberg coverage, Yahoo Finance, etc.) rather than analyst-rating feeds. Smoke-test results for AAPL (June 15 of each year):

| Date | GDELT articles |
|---|---|
| 2017-06-15 | **250** (capped — actual count higher) |
| 2018-06-15 | 240 |
| 2019-06-15 | 62 |
| 2020-06-15 | 123 |

Dense, real, multi-source coverage. Confirmed working.

### Coverage limitation

- **Pre-2017**: GDELT 2.0 DOC API does not support queries before 2017-01-01 (returns "Invalid query start date" for older dates). Pre-2017 backfill would require GDELT 1.0 via BigQuery (separate setup).
- **Post-2017**: continuous through present.

For v1 we accept the truncated panel (2017-2025 instead of 2010-2025). Phase 2/3 results are still meaningful — 8 years × ~252 trading days = ~2,000 observations per stock, plenty for the 4-bucket regression.

---

## 2. Schema (canonical news row)

Every loader produces a frame with these columns, regardless of source:

```
date      : datetime64 (NY-day-normalized, tz-naive)
ticker    : str (uppercase)
headline  : str (article title)
body      : str (article body, may be empty — GDELT returns title-only by default)
source    : str (publisher domain, e.g., "reuters.com", "cnbc.com")
```

GDELT-specific extras retained as optional columns for diagnostics:
- `gdelt_tone` (float, GDELT's pre-computed sentiment in [-100, +100])
- `language`, `country` (for geographic/lang filters)
- `url` (for dedup and source attribution)

The downstream pipeline (FinBERT scoring, daily aggregation, sent_innov) treats only the canonical columns; the GDELT extras are kept for source-mix diagnostics.

---

## 3. End-to-end flow (one trading day)

### 3.1 Day with news (e.g., AAPL 2024-05-02 — earnings day)

**Step 1 — Raw news lands** from GDELT DOC API:

```
date         ticker  headline                                            source
2024-05-02   AAPL   "Apple beats Q2 estimates, raises guidance"          reuters.com
2024-05-02   AAPL   "AAPL surges in after-hours on strong iPhone..."     cnbc.com
2024-05-02   AAPL   "Analyst: Apple's services revenue accelerates"      bloomberg.com
2024-05-02   AAPL   "Tim Cook signals AI investment push"                wsj.com
2024-05-02   AAPL   "Apple announces $110B buyback expansion"            yahoo.com
```

**Step 2 — FinBERT scores each article**
`pipeline/features.py::score_articles()` runs FinBERT-tone (`yiyanghkust/finbert-tone`) on `headline + body`, mapping logits to polarity ∈ [−1, +1] = P(positive) − P(negative).

```
                                                                          sentiment
"Apple beats Q2 estimates, raises guidance"                                +0.97
"AAPL surges in after-hours on strong iPhone..."                          +0.94
"Analyst: Apple's services revenue accelerates"                            +0.81
"Tim Cook signals AI investment push"                                     +0.45
"Apple announces $110B buyback expansion"                                  +0.92
```

**Step 3 — Daily aggregation**
`pipeline/features.py::aggregate_daily()` collapses article-level sentiment to one row per trading day:

| feature | def | value for 2024-05-02 |
|---|---|---|
| `vol` | article count | 5 |
| `sent` | volume-weighted mean sentiment | 0.818 |
| `dispersion` | cross-article std of sentiment | 0.21 |
| `novelty` | TF-IDF cosine distance vs prior 30 days | 0.73 |

**Step 4 — Sentiment innovation**
`pipeline/features.py::compute_sent_innov()` regresses `sent_t` on `sent_{t-1..t-5}, vol_{t-1..t-5}` (AR(5) with volume controls) and stores the residual:

```
sent_innov_{2024-05-02} = sent_t − E[sent_t | sent_{t-1..t-5}, vol_{t-1..t-5}]
                        ≈ +0.67  (a large positive surprise)
```

**This is the proper RHS variable for regression.** Raw `sent_t` is never used (per design doc §3.1) — it's autocorrelated and includes reactive content.

**Step 5 — Bucket assignment**
- Regime indicator (from SPY only, `pipeline/regime.py`): `is_bull = True`
- News-state ensemble (`pipeline/detectors.py`): all 3 detectors flag this day → `news_state = active`
- → **bucket = `bull_active`**

**Step 6 — Regression contribution**
The day's row enters the 4-bucket OLS spec, contributing to `α_{bull,active}`, `β_mkt_{bull,active}`, `θ_FOMC_{bull,active}`, `θ_SUE_{bull,active}`, and `θ_news_{bull,active}` via the interaction terms.

### 3.2 Day with no news (e.g., AAPL 2024-06-04)

If GDELT returns zero AAPL articles for that day:

| feature | value |
|---|---|
| `vol` | 0 |
| `sent` | 0 (zero-fill, neutral) |
| `dispersion` | 0 |
| `novelty` | 0 |
| `sent_innov` | 0 (no innovation when there's no signal) |

- Bucket: probably `bull_dormant`
- Contributes to baseline-state alpha and market beta

---

## 4. Detectors — how news_state is determined

(Unchanged from previous spec, already implemented.) Three independent detectors, 2-of-3 ensemble, 5-day median smoother.

| Detector | What it asks | Active rule |
|---|---|---|
| **A. Kalman TV-β** | Is the smoothed 95% CI on β_t excluding zero? | CI excludes 0 |
| **B. Rolling Granger** | Do lagged `sent_innov` terms add predictive power? | F-test p < 0.05 in 60-day window centered at t |
| **C. Bai-Perron** | Are we inside a regime segment with significant β? | `\|β_seg\| > 1.96 · SE(β_seg)` |

---

## 5. Regime indicator — bull/bear from SPY

(Unchanged, already implemented.) 200-DMA + 15% drawdown rule, 20% recovery + above-MA exit. Picks up all 5 historical bear episodes 2010-2025.

---

## 6. The four buckets

Cross of regime × news-state:

```
                   news_state
                active          dormant
       bull   bull_active     bull_dormant
regime
       bear   bear_active     bear_dormant
```

20 conditional coefficient estimates per stock plus 3 control loadings (SMB, HML, MOM). Pairwise Wald tests across buckets get FWER-controlled q-values via Romano-Wolf stepdown bootstrap.

---

## 7. Ingestion plan — small window first, then full backfill

**Phase 2a — Small window validation (~1 hour)**
Build minimal `GdeltDocLoader`, fetch AAPL 2024-01-01 → 2025-12-31, run full Phase 2/3 pipeline. Confirms the methodology produces sensible results on real news before investing in the full loader.

**Phase 2b — Full loader (~4-6 hours engineering)**
Once 2a validates, build the proper loader with:
1. Pagination by sub-day windows when result count = 250 (cap reached, fetch hour-by-hour for that day)
2. Rate limiting with exponential backoff on 429
3. Retry on connection timeout (10s base, 3 attempts)
4. Source filtering — drop URLs matching `tag/`, `topic/`, `page=N` patterns
5. Tighter query construction with publisher-quality whitelist option

**Phase 2c — Full fetch (~4-8 hours wall clock)**
Run the full loader against 2017-01-01 → 2025-12-31. Most time is just waiting on the rate limit (>5s between requests × ~3,000 day-windows for AAPL).

### Per-ticker workflow (after Phase 2b)

```bash
python scripts/fetch_gdelt_news.py --ticker AAPL --start 2017-01-01 --end 2025-12-31
# → data/raw/news_AAPL.parquet  (canonical schema)

python -m pipeline.features AAPL
python -m pipeline.detectors AAPL
python -m pipeline.regression AAPL
```

For S&P 500 scaling later, wrap in a per-ticker loop. Fetch can run in parallel up to GDELT's rate limit (1 req per 5s shared across all queries).

---

## 8. Filling / handling gaps

### Within a single ticker, single day
Already covered: zero-fill all news features when no articles exist. The methodology routes those rows to the `dormant` bucket.

### Pre-2017 panel rows
GDELT doesn't cover pre-2017. The pipeline still runs for 2010-2016 panel rows but `news_state = dormant` for all of them (no news input → all detectors inactive). Effectively the regression uses 2010-2016 only as `dormant`-bucket contributions, then 2017-2025 contributes to all four buckets.

This biases the dormant-bucket coefficients toward early-sample dynamics. If that's a concern we can either:
- Truncate the panel start to 2017-01-01 (cleaner, smaller sample)
- Or backfill pre-2017 with GDELT 1.0 via BigQuery (requires GCP setup)

For v1: truncate to 2017-2025 as default; the design doc's ICAIF target supports this — the methodology is novel regardless of window length.

### Year coverage check before regression
Before running regression, the assembler reports per-bucket sample sizes. Any bucket with `n < 100` is flagged as under-identified and its coefficients are reported with a warning. Already implemented in `pipeline/regression.py::bucket_counts()`.

---

## 9. What still needs to be built

| Component | Status | Estimated time |
|---|---|---|
| `pipeline/news_loaders/gdelt_doc.py` (minimal v1, small window) | not built | 1 hr |
| `pipeline/news_loaders/gdelt_doc.py` (full v2, pagination + retry) | not built | 4-6 hrs |
| `scripts/fetch_gdelt_news.py` CLI wrapper | not built | 30 min |
| Update `pipeline/news.py` to register `GdeltDocLoader` | not built | 15 min |

**v1 path (small window)**: ~1.5 hrs of engineering, ~5 min fetch.
**v2 path (full window)**: ~5 hrs of engineering, ~4-8 hrs wall-clock fetch.

The methodology code (Phases 1-3) is already done and tested; this is purely the data plumbing.

---

## 10. Citation / reproducibility

GDELT is open data under [GDELT's terms of use](https://www.gdeltproject.org/about.html#termsofuse) — free for any use including commercial.

> **News data**:
> - GDELT Project, GDELT 2.0 DOC API. https://www.gdeltproject.org/

The repo ships fetch scripts; data is gitignored under `data/raw/`. Reproducibility: anyone with internet access can rerun `fetch_gdelt_news.py` and get the same data.

---

## 11. Open questions for review

1. **Truncate panel to 2017-2025 or backfill pre-2017?** v1 default is truncate. Backfilling needs GDELT 1.0 via BigQuery (~10 min user setup, ~4 hrs additional engineering). We can defer that decision to v2.
2. **GDELT query construction**: `("Apple Inc" OR AAPL) sourcelang:eng` is the working baseline. Should we add `sourcecountry:US` to focus on US press? Trade-off: drops international coverage that might matter for AAPL's global supply chain stories.
3. **Source quality filter**: do we whitelist (reuters.com, bloomberg.com, cnbc.com, wsj.com, marketwatch.com, ft.com, yahoo.com, ...) or accept all sources GDELT returns? Whitelist gives cleaner sentiment but loses long-tail coverage that might be informative.
4. **Handle the 250-record cap**: when AAPL has >250 articles per day (common in 2017-2018), we paginate by sub-day windows. v1 will cap at 250 (lose density on the busiest days); v2 paginates fully.
5. **Rate-limit pacing**: I'll start at 7s between requests (safety margin over 5s minimum). If GDELT throttles harder, we back off. If they're lenient, we can speed up.

Open for your edits before we start coding the loader.
