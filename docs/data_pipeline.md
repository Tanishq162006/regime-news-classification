# How the news data is handled

This is the detailed method document, for anyone who wants to check or rebuild the pipeline. For the short version, start
with the [README](../README.md).

**Author**: TJ
**Status**: Revised 2026-12-24. The default source is now the GDELT daily timeline; the article-level route described in §3.1, §7 and §9 is an alternative. See §1.1.
**Scope**: How raw news articles become features in the 4-bucket conditional regression of §3.3 of the research design

---

## 1. Data source — GDELT 2.0 DOC API only

**Single source for v1**: `api.gdeltproject.org/api/v2/doc/doc` — GDELT's free public REST endpoint.

| Source | Coverage | Setup | What we get |
|---|---|---|---|
| **GDELT 2.0 DOC API** | **2017-01-01 → present** | None — public REST, no auth, no API key | Real news articles matching company queries. Returns title, URL, source, language, country, tone score per article. |

### 1.1 Default route — daily timeline

`pipeline/news_loaders/gdelt_timeline.py` makes two requests per ticker:
`TimelineTone` (daily mean tone) and `TimelineVolRaw` (daily article count). No
article-level scoring is needed, and `dispersion` and `novelty` are not available.

- **Query.** Company names, plus the bare ticker only where it is unambiguous. A
  ticker with no company name on file raises an error.
- **Dates.** Daily bins are stamped 00:00 UTC and keep that calendar date. Before
  2026-12-24 they were converted to New York time, which moved each bin to the
  previous day and paired returns with the next day's news. The UTC day ends at
  19:00 or 20:00 New York time, so day *t* includes some after-close news.
- **Non-trading days.** Weekend and holiday news moves to the next trading day,
  whose return can react to it. Volume is summed and tone is volume-weighted
  (`pipeline/features.py::to_trading_days`).
- **Rate limit.** One request at a time across all threads, 12 seconds apart.
  Replies are cached in `data/raw/gdelt_responses/`.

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

For v1 we accept the shorter regression sample (2017-2025 instead of 2010-2025): 2,261 trading days for AAPL, less the few lost to the AR(5) lags and to gaps in GDELT. The main news state needs 40 days of history, so its first label is 2017-03-03. The one-sided detector state needs about two years, so its sample is shorter. The number of days is not the binding limit: θ_SUE and θ_FOMC depend on how many earnings days and rate changes each bucket holds (§6).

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

Lags are trading days. There are two versions. `sent_innov` uses coefficients fitted on the full sample and is used with the volume states and the full-sample detector state. `sent_innov_rt` (`compute_sent_innov_rt()`) refits them every 21 days on earlier days only, starting after 252 days, and goes with the one-sided detector state.

**This is the proper RHS variable for regression.** Raw `sent_t` is never used (per design doc §3.1) — it's autocorrelated and includes reactive content.

Earnings follow the same logic. AAPL reports after the close, so the 2024-05-02 announcement is dated to 2024-05-03, the first return that can react to it (`pipeline/earnings.py::align_to_reaction_day`).

**Step 5 — Bucket assignment**
- Regime indicator (from SPY only, `pipeline/regime.py`): `is_bull = True`
- News state (`pipeline/attention.py`): news volume on the previous trading day, 2024-05-01, was not abnormal → `news_state_vol = False`
- → **bucket = `bull_dormant`**. The heavy coverage of 2024-05-02 makes the next day, 2024-05-03, `bull_active`

**Step 6 — Regression contribution**
The day's row enters the 4-bucket OLS spec, contributing to `α_{bull,dormant}`, `β_mkt_{bull,dormant}` and `θ_news_{bull,dormant}` via the interaction terms (and to `θ_FOMC` or `θ_SUE` on days with a rate change or an earnings surprise). In this example the earnings surprise enters on the 2024-05-03 row, in `bull_active`.

### 3.2 Day with no news (e.g., AAPL 2024-06-04)

If GDELT reports a day with zero AAPL articles (a day with no record at all is a gap in the source, see §8):

| feature | value |
|---|---|
| `vol` | 0 |
| `sent` | 0 (zero-fill, neutral) |
| `sent_innov` | 0 minus the tone predicted from the previous five days |

- Bucket: decided by the regime and the previous day's news volume, like any other day. A day with no news of its own can still be news-active

---

## 4. How news_state is determined

### 4.1 Main rule — abnormal news volume

Fixed in [`NEWS_STATE_RULE.md`](NEWS_STATE_RULE.md) before it was run; code in `pipeline/attention.py`.

1. Attention = articles about the stock / all articles GDELT monitored that day (`news_share`). Weekend and holiday articles count towards the next trading day in both.
2. Attention on day *s* is abnormal if it is above the 80th percentile of the stock's own previous 60 trading days (at least 40 observed).
3. Day *t* is news-active if attention on day *t*-1 was abnormal (`news_state_vol`). Days without enough history are left out (`news_eligible_vol`), not called dormant.

| Choice | Reason |
|---|---|
| Volume, not the detectors | the corrected detectors mark 89.1% of labelled days active for AAPL and 99.7% for JPM (full-sample), which leaves too few dormant days. They ask whether a return–news relationship exists, not whether there is more news than usual |
| Previous day | a large price move creates news the same day, so same-day volume partly selects days by the size of their return |
| Share of all articles | growth in GDELT's coverage cancels out |
| 80th percentile, 60 days | a top-fifth cut leaves enough days in both states; the window spans one earnings season |
| No returns, no sentiment, no smoothing | the state is not selected on the return–news slope, so H4 is a fair test |

The same cut on day *t*'s own attention is stored as `news_state_same`. It is descriptive only.

The placebo and train/test checks in `pipeline/validation.py` are n/a for both volume states, since no model is fitted. Earnings and FOMC overlap apply to all states.

Under this rule 21% to 24% of labelled days are active in the eight stocks run so far (AAPL, JPM, JNJ, GOOGL, NFLX, DIS, HD, NKE). No pre-stated test (H1–H4) is significant for any of them; H3 cannot be tested, and H2 and the bear half of H4 only for HD, because bear_active has fewer than 100 days elsewhere. Numbers are in [`CHANGELOG.md`](CHANGELOG.md) under 2026-12-24. The 55-stock pooled test is in [`POOLED_RESULTS.md`](POOLED_RESULTS.md).

### 4.2 Robustness check — the three detectors

Three detectors, 2-of-3 ensemble, 5-day median smoother. `attach_news_states` produces two versions of the label.

**Full-sample (`news_state`)** — the rules in the table below. The label for day *t* uses day *t* and later days.

| Detector | What it asks | Active rule |
|---|---|---|
| **A. Kalman TV-β** | Is the smoothed 95% CI on β_t excluding zero? | CI excludes 0 |
| **B. Rolling Granger** | Do lagged `sent_innov` terms add predictive power? | F-test p < 0.05 in 60-day window centered at t |
| **C. Bai-Perron** | Are we inside a segment of the return–news regression with significant β? | `\|β_seg\| > 1.96 · SE(β_seg)` |

Estimation: the Kalman variances come from a grid search on the concentrated likelihood. The Bai-Perron breaks are the exact least-squares segmentation of r = α + β·sent_innov, with a minimum segment of 60 days and a BIC penalty of 3 · log(n) · residual variance per segment.

**One-sided (`news_state_rt`)** — the same three questions on `sent_innov_rt`, using only days before *t*:

| Detector | One-sided version |
|---|---|
| **A. Kalman TV-β** | 95% interval of the one-step-ahead β; variances re-estimated yearly on past data |
| **B. Rolling Granger** | F-test on the 60 days ending the day before *t* |
| **C. Bai-Perron** | state of the latest segment in the past 756 days, re-estimated every 21 days |

The smoother is a trailing 5-day median. The detectors need 252 days of `sent_innov_rt`, which itself needs 252 days of news, so the first label comes about two years after the news data starts (January 2019 for AAPL). Cutting the real AAPL sample at an earlier date changes none of the labels before the cut.

**What they can show.** Full-sample labels mark days where the return–news slope is significant, so θ_news is larger on active days partly by construction. They are descriptive and cannot test H4. The one-sided label can, and serves as a check on the main rule.

---

## 5. Regime indicator — bull/bear from SPY

200-DMA + 15% drawdown rule, 20% recovery + above-MA exit. The label is lagged one day: day *t* uses SPY closes up to *t*-1, so the fall that starts a bear market is not itself in the bear bucket. The rule finds 5 bear episodes in 2010-2025.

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

20 conditional coefficient estimates per stock plus 3 control loadings (SMB, HML, MOM). Coefficients with no event in a bucket are left out.

Pairwise Wald tests across buckets get Romano-Wolf stepdown q-values. The null distribution comes from a studentized block wild bootstrap: regressors are held fixed, residuals are sign-flipped in blocks of 10 days, the model is refit, and each contrast is divided by its own HAC standard error. `rw_qvalue` controls the family-wise error rate within a coefficient family, `rw_qvalue_all` across all tested pairs of the stock.

**Reliability.** θ_SUE is identified only by earnings days and θ_FOMC only by FOMC days on which the target rate changed. A coefficient is flagged `reliable = False` if its bucket has fewer than 100 days or, for these two, fewer than 10 such events. Pairs that include one are not tested and have no p- or q-value.

**Sign of θ_FOMC.** `mp_surprise` is the change in the federal funds target, positive = tightening. A negative θ_FOMC means the stock falls when rates rise. Weekend announcements (2020-03-15) are dated to the next trading day.

**News regressor.** θ_news uses `sent_innov` with the volume states and the full-sample detector state, and `sent_innov_rt` with the one-sided detector state.

---

## 7. Ingestion plan (article-level route) — small window first, then full backfill

The default timeline route needs none of this: run `python scripts/run_pipeline.py --ticker AAPL`.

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

For S&P 500 scaling, use the timeline route. GDELT's rate limit is shared across all queries, so fetching does not speed up with more workers.

---

## 8. Filling / handling gaps

### Within a single ticker, single day
A trading day for which the source has no record, and no weekend news to carry forward, stays NaN and is left out: a gap in the source is not neutral news. Because of the five lags, the innovation is also missing for the next five trading days.

### Pre-2017 panel rows
GDELT doesn't cover pre-2017. No data is not the same as no news, so these rows are not dormant: `has_news_data` is False, `sent_innov` is NaN, and `news_eligible` is False. The detectors, the validation checks and the regression leave them out. The panel still starts in 2010 because the regime indicator needs a 200-day average and a running peak before 2017.

Before 2026-12-24 these rows were counted as dormant, which filled the dormant buckets with 2010-2016 data.

A pre-2017 backfill would need GDELT 1.0 via BigQuery (requires GCP setup).

### Year coverage check before regression
The regression reports per-bucket sample sizes. Any bucket with `n < 100` is flagged as under-identified, and its coefficients are marked unreliable and not tested. Earnings and rate-change counts are reported alongside. Already implemented in `pipeline/regression.py::bucket_counts()`.

---

## 9. What still needs to be built

| Component | Status | Estimated time |
|---|---|---|
| `pipeline/news_loaders/gdelt_timeline.py` (default route) | built | — |
| `pipeline/news_loaders/gdelt_doc.py` (v1, retry, 250 articles per day) | built | — |
| `scripts/fetch_gdelt_news.py` CLI wrapper | built | — |
| `pipeline/news_loaders/gdelt_doc.py` (v2, sub-day pagination) | not built | 4-6 hrs |
| Register `GdeltDocLoader` in `pipeline/news.py` | not built | 15 min |
| Company-name table for the S&P 500 | not built | ~1 hr |

---

## 10. Citation / reproducibility

GDELT is open data under [GDELT's terms of use](https://www.gdeltproject.org/about.html#termsofuse) — free for any use including commercial.

> **News data**:
> - GDELT Project, GDELT 2.0 DOC API. https://www.gdeltproject.org/

The repo ships fetch scripts; data is gitignored under `data/raw/`. Reproducibility: anyone with internet access can rerun `scripts/run_pipeline.py`. GDELT may revise its index, so small differences are possible.

---

## 11. Open questions for review

1. **Backfill pre-2017?** The v1 default is no: days before 2017 are left out of the regression. Backfilling needs GDELT 1.0 via BigQuery (~10 min user setup, ~4 hrs additional engineering). We can defer that decision to v2.
2. **GDELT query construction**: `("Apple Inc" OR AAPL) sourcelang:eng` is the working baseline. Should we add `sourcecountry:US` to focus on US press? Trade-off: drops international coverage that might matter for AAPL's global supply chain stories.
3. **Source quality filter**: do we whitelist (reuters.com, bloomberg.com, cnbc.com, wsj.com, marketwatch.com, ft.com, yahoo.com, ...) or accept all sources GDELT returns? Whitelist gives cleaner sentiment but loses long-tail coverage that might be informative.
4. **Handle the 250-record cap**: when AAPL has >250 articles per day (common in 2017-2018), we paginate by sub-day windows. v1 will cap at 250 (lose density on the busiest days); v2 paginates fully.
5. **Rate-limit pacing**: I'll start at 7s between requests (safety margin over 5s minimum). If GDELT throttles harder, we back off. If they're lenient, we can speed up.

Items 2-5 concern the article-level route.
