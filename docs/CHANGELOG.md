# What changed, and why

A running history of the project: what was built, what went wrong, and what we tried and dropped. Newest first.

---

## 2026-12-30: Does beta stay higher after earnings?

We tested the five trading days after each earnings report and found no lasting rise (-0.042, q 0.105). The earnings day itself points up but is too uncertain to call
(+0.093, q 0.342). See [`EARNINGS_RESULTS.md`](EARNINGS_RESULTS.md). New script: `scripts/after_earnings.py`.

---

## 2026-12-29: Eleven ways to define a bear market

The main news result holds under all of them. The low-beta pattern doesn't: it needs a deep fall, and it reverses in 2000-2016 when a 10% drop is enough to count.
See [`LOW_BETA_RESULTS.md`](LOW_BETA_RESULTS.md). New script: `scripts/bear_definitions.py`.

---

## 2026-12-28: Testing the low-beta pattern on older data

The pattern turned up by accident, so we tested it on 2000-2016. It passed (k1 -0.266, p 0.016), but only because of 2008-09, and it goes the other way in
2010-2016. In our main sample it depends on March-May 2020. New scripts: `scripts/low_beta_test.py` and `scripts/low_beta_checks.py`.

---

## 2026-12-27: The three detectors on all 55 stocks

- With two of the three detectors in agreement, H1 and H4 are not supported, as in the main result.
- Bai-Perron on its own gives a higher beta on active days (+0.092, q 0.009). We can't fully explain that yet.
- The bear-market rise in beta comes mostly from low-beta stocks, especially utilities (+0.48) and real estate (+0.28).

See [`POOLED_RESULTS.md`](POOLED_RESULTS.md). New scripts: `scripts/pooled_detectors.py` and `scripts/regime_by_sector.py`.

---

## 2026-12-25: The main test, on 55 stocks

Unusual news does not change beta the next day (H1 +0.002, 95% range -0.029 to +0.034, q 0.974). Beta is higher in bear markets, but just as much on quiet days, so news isn't
the cause. The full table is in [`POOLED_RESULTS.md`](POOLED_RESULTS.md).

New code: `pipeline/pooled.py`, `scripts/build_universe.py`, `scripts/fetch_universe.py`, `scripts/run_pooled.py` and `scripts/pooled_checks.py`. Bank of America has no article
counts for five weeks in 2020-21, which is a gap in GDELT. Leaving it out doesn't change the result.

---

## 2026-12-24: Fixing the May 2026 version

Two reviews of the code turned up a number of mistakes, listed below. The Apple results from May 2026 came from that version, so please don't cite them. They stay further
down this page as history.

After the fixes we ran eight stocks one at a time: AAPL, JPM, JNJ, GOOGL, NFLX, DIS, HD and NKE. Their results are at the end of this entry. All 55 stocks
came the next day.

### Data

| Problem | Effect on the May 2026 results | Correction |
|---|---|---|
| GDELT daily bins, stamped 00:00 UTC, were converted to New York time | Every bin moved to the previous day, so each return was paired with the next day's news | Bins keep their UTC calendar date |
| Days before GDELT coverage (2010-2016) had `sent_innov` filled with 0 | They were counted as dormant days, about 40% of the days with a regime label | `has_news_data` marks coverage; outside it `sent_innov` is NaN and the day is left out |
| Weekend and holiday news was dropped when joining to trading days | Monday's return was paired with Monday's news only | It moves to the next trading day: volume is summed, tone is volume-weighted |
| Trading days for which GDELT returned no record were filled with neutral values | A gap in the source counted as neutral news | They stay NaN and are left out |
| FOMC announcements on a weekend did not match a trading day | The emergency cut of Sunday 2020-03-15 was missing | They move to the next trading day |
| Earnings released after the close were dated to the release day | The surprise was matched with a return that came before it | They are dated to the next trading day (`align_to_reaction_day`) |
| Only a short earnings history was requested from yfinance | About 22 AAPL announcements, none before 2020 | `limit=100`; AAPL now has 64 for 2010-2025 |
| GDELT queries included the bare ticker for every stock | Not an issue for AAPL; for tickers that are words or abbreviations it matches unrelated articles | Company names, plus the ticker only where unambiguous; a ticker with no name on file raises an error |
| A failed FRED request cached zero rate changes; an empty earnings reply was cached too | None known; the May 2026 run had non-zero rate changes | FRED failures raise; empty earnings replies are not cached |
| GDELT requests were spaced per ticker | Parallel runs could exceed the per-IP limit | One request at a time across all threads; replies are cached |

### Method

- **Main news state: abnormal news volume.** It replaces the detector ensemble as the
  main definition. Reasons and rule are in the next section.
- **Two versions of the detector state.** The original label uses the whole sample, including day *t*
  and later days, and marks days active where the return–news slope is significant.
  A larger θ_news on active days is therefore partly built in, and the May 2026
  "H4 supported" was not a valid test. `attach_news_states` now also produces a
  one-sided label (`news_state_rt`) that uses only earlier days. Both are kept as
  robustness checks. The full-sample one cannot test H4.
- **Two sentiment innovations.** `sent_innov` comes from an AR(5) model fitted on
  the full sample, so it carries some later information. `sent_innov_rt` refits the
  model every 21 days on earlier days only. The one-sided state is built on it and
  the one-sided regression uses it as regressor. Check on real AAPL data: cutting
  the sample at an earlier date changes none of the one-sided labels before the cut.
- **Detector C (Bai-Perron).** The old version used a kernel cost from the
  `ruptures` library with a penalty that was effectively zero, so it cut the sample
  into pieces of about the minimum length rather than finding breaks. It is now an
  exact least-squares segmentation of the regression r = α + β·sent_innov, with a
  BIC penalty (3 · log n · residual variance) per segment. `ruptures` is no longer
  needed.
- **Detector A (Kalman).** The variance estimates depended on where the optimiser
  started, because the likelihood is often nearly flat. They now come from a grid
  search on the concentrated likelihood.
- **Regime.** The bull/bear label for day *t* now uses SPY closes up to the day
  before. Previously the fall that started a bear market also chose its own bucket.
- **Validation.** The placebo and train/test checks now rerun the detectors that
  belong to the state being checked, on days with news data only. The placebo is an
  average over 20 shuffles, with the maximum reported. For the volume states both
  checks are n/a, because no model is fitted; earnings and FOMC overlap still apply.
- **Romano-Wolf.** The old version drew from a normal distribution with the
  estimated covariance, so it relied on large-sample normality even where a
  coefficient rested on a few events. It is now a studentized block wild bootstrap
  (blocks of 10 days, HAC standard error recomputed in each draw). `rw_qvalue`
  controls the error rate within a coefficient family; `rw_qvalue_all` controls it
  across all tested pairs.
- **Event counts.** θ_SUE and θ_FOMC are identified only by earnings days and rate
  changes. The tables now report those counts. Coefficients from a bucket with
  fewer than 100 days, or fewer than 10 events for these two, are flagged
  `reliable = False` and not tested.

### Interpretation

- **Sign of θ_FOMC.** `mp_surprise` is the change in the target rate, positive =
  tightening. A negative θ_FOMC means the stock falls when rates rise, which is the
  usual direction. The earlier text read −6.66 as a negative reaction to
  expansionary surprises and called it counterintuitive. That was wrong.

### Tools

- `scripts/run_pipeline.py` runs the regression on all four states and writes
  `{T}_coefficients`, `{T}_wald_pairs` and `{T}_bucket_counts` with suffix `_vol`
  (main), `_same`, none (detectors, full-sample) or `_rt` (detectors, one-sided).
- It stamps cached panels and timelines with a data version and date range. Files
  without a current stamp, or that do not cover the requested dates, are rebuilt.
- `app.py` lets the user choose among the four news states (default: the main rule), shows event counts and greys out
  unreliable coefficients. Changing the ticker or dates now recomputes everything;
  before, the detector step could return the previous ticker's results from cache.
  Slider ranges exclude detector settings that cannot be estimated.
- The builders for notebooks 01-04 are updated. The committed notebooks still hold
  the May 2026 outputs until they are rebuilt and rerun: **rerun pending**.

### Main news state: abnormal news volume

With the detectors fixed, almost every day counted as active: 89.1% for AAPL and 99.7% for JPM (full-sample version). That makes sense, because they
ask whether news and returns are linked, and in these stocks they are linked most of the time. It just leaves almost no quiet days to compare with.

So the main rule now asks a simpler question: was there more news than usual? Day *t* is
active if the stock's share of all GDELT articles on day *t*-1 was above the 80th
percentile of its own previous 60 trading days. The full rule, the tests and what
counts as support are in [`NEWS_STATE_RULE.md`](NEWS_STATE_RULE.md). It was written
before the rule was coded or run; the detector results for AAPL and JPM were known.

- **Previous day**, because a large price move creates news the same day, and a state
  based on the day's own volume would partly select days by the size of their return.
- **Share of all articles**, so growth in GDELT's coverage cancels out.
- **80% and 60 days**: a top-fifth cut leaves enough days in both states, and the window
  spans one earnings season.
- **No returns or sentiment in the rule**, so it is not selected on the return–news slope
  and H4 is a fair test.

The same-day version is reported as a description. The Kalman, Granger and Bai-Perron
detectors stay in the code, app and notebooks as the robustness check. Code:
`pipeline/attention.py`.

### Bootstrap now imposes the null

The bootstrap behind the q-values used residuals from the unrestricted fit. Those are
close to zero on high-leverage days, so q-values came out far too small when one or two
events carry a coefficient. It showed up on a Disney earnings contrast outside H1–H4:
t = 1.9 with p = 0.002, against 0.2 once the null is imposed. Residuals now come from the
fit restricted to each null, in `pipeline/regression.py` and `pipeline/pooled.py`, and
match literal statsmodels refits. All q-values below use it.

### Extreme earnings surprises dropped

`sue` divides by expected EPS, so it explodes when that is near zero: −12.9 for NKE on
2020-06-26, against a median size of 0.2. Earnings days with |`sue`| above 1 are now left
out of every regression (`MAX_ABS_SUE` in `pipeline/regression.py`). Five days so far:
NFLX 2020-01-22; DIS 2020-08-05, 2021-02-12 and 2021-05-14; NKE 2020-06-26. No H1–H4
conclusion changed.

### Results: eight stocks

**No pre-stated test (H1–H4) is significant under the main rule**, for any stock.

| Stock | H1: bull active − dormant (β_mkt) | H4: bull active − dormant (θ_news) | bear_active days |
|---|---|---|---|
| AAPL | −0.007 (t −0.09, q 0.926, all 0.995) | +0.011 (t +0.98, q 0.528, all 0.874) | 87 |
| JPM | +0.066 (t +1.26, q 0.457, all 0.764) | +0.013 (t +1.17, q 0.318, all 0.770) | 99 |
| JNJ | +0.003 (t +0.03, q 0.976, all 0.992) | +0.018 (t +2.22, q 0.060, all 0.324) | 90 |
| GOOGL | +0.034 (t +0.46, q 0.654, all 0.965) | +0.016 (t +1.13, q 0.501, all 0.845) | 96 |
| NFLX | +0.171 (t +1.30, q 0.383, all 0.819) | −0.020 (t −1.17, q 0.467, all 0.819) | 93 |
| DIS | −0.043 (t −0.54, q 0.600, all 0.929) | +0.006 (t +0.78, q 0.718, all 0.929) | 83 |
| HD | +0.088 (t +0.91, q 0.584, all 0.952) | +0.002 (t +0.37, q 0.906, all 0.997) | 110 |
| NKE | −0.325 (t −1.76, q 0.131, all 0.491) | −0.016 (t −1.90, q 0.161, all 0.425) | 84 |

q is `rw_qvalue`, within the coefficient family; all is `rw_qvalue_all`, across the stock's
tested pairs.

H2 and the bear half of H4 are testable on HD only, the one stock with 100 bear_active days:
H2 +0.044 (t +0.33, q 0.767, all 0.997); H4 bear +0.022 (t +1.35, q 0.500, all 0.858).
H3 is not testable on any stock: fewer than 10 rate changes in the bear buckets. This does not
show that the effects are absent.

Bucket sizes for AAPL and JPM, as days / earnings days / rate changes:

| Stock | State | Active share | bull_active | bull_dormant | bear_active | bear_dormant |
|---|---|---|---|---|---|---|
| AAPL | Volume, previous day (main) | 21.0% | 375 / 22 / 7 | 1,401 / 6 / 13 | 87 / 6 / 2 | 324 / 1 / 7 |
| AAPL | Volume, same day | 21.0% | 375 / 27 / 3 | 1,402 / 1 / 17 | 87 / 7 / 3 | 324 / 0 / 6 |
| AAPL | Detectors, full-sample | 89.1% | 1,609 / 26 / 16 | 203 / 3 / 4 | 371 / 6 / 9 | 40 / 1 / 0 |
| AAPL | Detectors, one-sided | 69.4% | 832 / 14 / 6 | 495 / 7 / 7 | 361 / 6 / 9 | 31 / 1 / 0 |
| JPM | Volume, previous day (main) | 24.1% | 429 / 16 / 6 | 1,347 / 12 / 14 | 99 / 4 / 3 | 312 / 3 / 6 |
| JPM | Volume, same day | 24.1% | 431 / 28 / 4 | 1,346 / 0 / 16 | 97 / 7 / 3 | 314 / 0 / 6 |
| JPM | Detectors, full-sample | 99.7% | 1,805 / 29 / 20 | 7 / 0 / 0 | 411 / 7 / 9 | 0 / 0 / 0 |
| JPM | Detectors, one-sided | 46.2% | 697 / 12 / 5 | 630 / 9 / 8 | 98 / 1 / 2 | 294 / 5 / 7 |

The same tests under the other states (descriptive or robustness, not the test):

| Stock | State | H1 | H2 | H3 | H4, bull | H4, bear |
|---|---|---|---|---|---|---|
| AAPL | Volume, same day | +0.216 (q 0.066, all 0.168) | not testable | not testable | +0.013 (q 0.450, all 0.756) | not testable |
| AAPL | Detectors, full-sample | +0.172 (q 0.564, all 0.877) | −0.044 (q 0.647, all 0.932) | not testable | +0.008 (q 0.788, all 0.961) | not testable |
| AAPL | Detectors, one-sided | −0.268 (q 0.006, all 0.011) | +0.103 (q 0.138, all 0.494) | not testable | −0.004 (q 0.733, all 0.893) | not testable |
| JPM | Volume, same day | +0.089 (q 0.131, all 0.293) | not testable | not testable | +0.012 (q 0.111, all 0.401) | not testable |
| JPM | Detectors, full-sample | not testable | −0.023 (q 0.578, all 0.578) | not testable | not testable | not testable |
| JPM | Detectors, one-sided | −0.014 (q 0.975, all 0.981) | not testable | not testable | −0.005 (q 0.585, all 0.976) | not testable |
| JNJ | Volume, same day | +0.164 (q 0.370, all 0.551) | not testable | not testable | +0.015 (q 0.316, all 0.636) | not testable |
| JNJ | Detectors, full-sample | not testable | not testable | not testable | not testable | not testable |
| JNJ | Detectors, one-sided | not testable | not testable | not testable | not testable | not testable |
| GOOGL | Volume, same day | +0.095 (q 0.323, all 0.873) | not testable | not testable | +0.013 (q 0.613, all 0.873) | not testable |
| GOOGL | Detectors, full-sample | +0.028 (q 0.944, all 0.995) | −0.137 (q 0.681, all 0.935) | not testable | +0.019 (q 0.503, all 0.935) | +0.080 (q 0.385, all 0.856) |
| GOOGL | Detectors, one-sided | +0.251 (q 0.087, all 0.210) | not testable | not testable | −0.036 (q 0.470, all 0.760) | not testable |
| NFLX | Volume, same day | +0.069 (q 0.659, all 0.968) | not testable | not testable | +0.018 (q 0.712, all 0.941) | not testable |
| NFLX | Detectors, full-sample | not testable | not testable | not testable | not testable | not testable |
| NFLX | Detectors, one-sided | not testable | not testable | not testable | not testable | not testable |
| DIS | Volume, same day | −0.042 (q 0.684, all 0.951) | not testable | not testable | +0.014 (q 0.154, all 0.314) | not testable |
| DIS | Detectors, full-sample | not testable | +0.176 (q 0.007, all 0.031) | not testable | not testable | not testable |
| DIS | Detectors, one-sided | −0.177 (q 0.112, all 0.312) | +0.323 (q 0.016, all 0.032) | not testable | −0.005 (q 0.730, all 0.991) | −0.024 (q 0.396, all 0.733) |
| HD | Volume, same day | +0.165 (q 0.341, all 0.662) | +0.040 (q 0.923, all 0.993) | not testable | −0.001 (q 0.826, all 0.998) | −0.024 (q 0.281, all 0.581) |
| HD | Detectors, full-sample | not testable | not testable | not testable | not testable | not testable |
| HD | Detectors, one-sided | not testable | not testable | not testable | not testable | not testable |
| NKE | Volume, same day | −0.102 (q 0.362, all 0.826) | not testable | not testable | +0.006 (q 0.568, all 0.826) | not testable |
| NKE | Detectors, full-sample | −0.125 (q 0.135, all 0.683) | +0.315 (q 0.009, all 0.072) | not testable | +0.004 (q 0.806, all 0.976) | not testable |
| NKE | Detectors, one-sided | +0.047 (q 0.846, all 1.000) | not testable | not testable | −0.000 (q 0.986, all 1.000) | not testable |

Pairs outside H1–H4 with within-family q below 0.05, all states:

  - DIS, detectors, one-sided: beta_mkt, bull_active − bear_dormant = −0.339 (q 0.007, all 0.012)
  - DIS, main rule: beta_mkt, bull_active − bear_dormant = −0.258 (q 0.022, all 0.056)
  - DIS, main rule: beta_mkt, bull_dormant − bear_dormant = −0.214 (q 0.016, all 0.025)
  - GOOGL, detectors, one-sided: beta_mkt, bull_active − bear_dormant = +0.286 (q 0.048, all 0.109)
  - GOOGL, main rule: beta_mkt, bull_dormant − bear_dormant = +0.124 (q 0.031, all 0.147)
  - HD, detectors, full-sample: beta_mkt, bull_dormant − bear_dormant = −0.234 (q 0.035, all 0.035)
  - HD, detectors, one-sided: beta_mkt, bull_dormant − bear_dormant = −0.268 (q 0.014, all 0.015)
  - HD, main rule: beta_mkt, bull_dormant − bear_dormant = −0.295 (q 0.009, all 0.009)
  - HD, main rule: theta_sue, bull_active − bull_dormant = +0.324 (q 0.049, all 0.466)
  - JPM, detectors, full-sample: theta_news, bull_active − bear_active = +0.020 (q 0.005, all 0.008)
  - JPM, volume, same day: theta_news, bull_active − bear_dormant = +0.034 (q 0.002, all 0.003)
  - JPM, volume, same day: theta_news, bull_dormant − bear_dormant = +0.023 (q 0.026, all 0.081)
  - NKE, detectors, full-sample: beta_mkt, bull_dormant − bear_active = −0.190 (q 0.037, all 0.137)
  - NKE, main rule: beta_mkt, bull_active − bear_dormant = −0.432 (q 0.017, all 0.139)

Settings grid from the written rule (cut-offs 70/80/90%, windows 60/120/250), as settings with
a positive difference out of those testable. `scripts/robustness_grid.py`:

| Test | AAPL | JPM | JNJ | GOOGL | NFLX | DIS | HD | NKE |
|---|---|---|---|---|---|---|---|---|
| H1 | 6 of 9, lowest q 0.311 | 9 of 9, lowest q 0.127 | 7 of 9, lowest q 0.429 | 6 of 9, lowest q 0.371 | 9 of 9, lowest q 0.157 | 1 of 9, lowest q 0.190 | 9 of 9, lowest q 0.420 | 0 of 9, lowest q 0.131 |
| H2 | 3 of 3, lowest q 0.667 | 0 of 4, lowest q 0.412 | 0 of 2, lowest q 0.730 | 0 of 5, lowest q 0.459 | 0 of 5, lowest q 0.155 | 3 of 3, lowest q 0.340 | 6 of 6, lowest q 0.505 | 3 of 3, lowest q 0.323 |
| H3 | not testable | not testable | not testable | not testable | not testable | not testable | not testable | not testable |
| H4 bull | 4 of 9, lowest q 0.400 | 9 of 9, lowest q 0.318 | 9 of 9, lowest q 0.060 | 9 of 9, lowest q 0.234 | 6 of 9, lowest q 0.467 | 9 of 9, lowest q 0.500 | 8 of 9, lowest q 0.511 | 1 of 9, lowest q 0.161 |
| H4 bear | 0 of 3, lowest q 0.175 | 0 of 4, lowest q 0.048 | 0 of 2, lowest q 0.792 | 5 of 5, lowest q 0.099 | 0 of 5, lowest q 0.212 | 0 of 3, lowest q 0.455 | 6 of 6, lowest q 0.418 | 1 of 3, lowest q 0.865 |

### Known remaining limits

- GDELT's UTC day ends at 19:00 or 20:00 New York time, so day *t* includes some
  after-close news.
- `mp_surprise` is the realized rate change, not a surprise measured from futures.

---

## Phase 1 — Data Assembly *(complete, real data only)*

### Built
| Module | Purpose | Status |
|---|---|---|
| `pipeline/prices.py` | yfinance daily prices (ticker + SPY benchmark), simple/log returns | works |
| `pipeline/factors.py` | Fama-French 5 + momentum from Ken French ZIPs (direct fetch — `pandas-datareader` is broken under pandas 3.0) | works |
| `pipeline/fomc.py` | Hardcoded FOMC statement dates 2010-2025 + FRED `DFEDTARU` Δ as a Kuttner-surprise proxy | works |
| `pipeline/earnings.py` | yfinance earnings dates + EPS estimate/actual + SUE proxy | works |
| `pipeline/news.py` | Pluggable `NewsLoader` interface: `EmptyNewsLoader`, `CsvNewsLoader`, `FnspidNewsLoader` | works |
| `pipeline/assemble.py` | Orchestrator + CLI: joins all sources to trading-day calendar | works |
| `notebooks/01_phase1_data_panel.ipynb` | Coverage heatmap, price chart with FOMC/earnings markers, factor correlation, sanity tests | renders cleanly |

### Output
`data/processed/{ticker}_panel.parquet` — 4,022 rows × 19 cols for AAPL 2010-01-05 → 2025-12-30.

### Limitations documented
1. **MP surprises** are a Δ-rate proxy, not true high-frequency Kuttner (2001) surprises. Real surprises require Fed Funds futures intraday quotes (paid).
2. **Earnings** coverage depends on yfinance. It was ~5y with the original request (pre-2020 SUE was NaN); since 2026-12-24 AAPL has 64 announcements for 2010-2025. Upgrade path: I/B/E/S via UCSD WRDS.

---

## Phase 2 — Methodology Code *(complete; data-blocked)*

### Built
| Module | Purpose |
|---|---|
| `pipeline/regime.py` | Bull/bear from SPY only — 200-DMA + 15% drawdown rule + 20% recovery exit. Picks up 2011 EU crisis, 2018-Q4 selloff, 2020 COVID, 2022 bear, 2025 Q2 selloff. |
| `pipeline/features.py` | FinBERT-tone (`yiyanghkust/finbert-tone`) per-article scoring → daily aggregation (`vol`, `sent`, `novelty`, `dispersion`) → AR(5) `sent_innov` residual. |
| `pipeline/detectors.py` | Three detectors: Kalman TV-β with MLE for σ_η/σ_ε, rolling Granger 60d/lag-5 F-test, Bai-Perron via `ruptures.Pelt` (A and C replaced 2026-12-24). 2-of-3 ensemble + 5-day median smoother. |
| `pipeline/validation.py` | Earnings-CAR hit rate (target ≥70%), FOMC overlap, label-shuffle placebo, train/test 60/40 OOS stability. |

### Validation status
End-to-end wiring confirmed on the January 2024 GDELT smoke fetch (342 filtered articles): all modules ran without error, FinBERT scored cleanly, `sent_innov` showed AR(5)-residual structure (mean ≈ 0, std ≈ 0.16). Methodology results not yet meaningful at that data scale (4,022 panel days vs 31 days of news).

---

## Phase 3 — Regression + Streamlit *(complete; data-blocked)*

### Built
| Module | Purpose |
|---|---|
| `pipeline/regression.py` | 4-bucket × 5-coefficient interaction OLS with HAC SEs (Newey-West, lags=5). 30 pairwise Wald tests (C(4,2) × 5 families). Romano-Wolf stepdown bootstrap for FWER control (bootstrap replaced 2026-12-24). |
| `app.py` | Streamlit explorer with 6 sections (price chart, time-varying β, coefficient heatmap, Wald table, validation metrics, bucket sizes). |

### Validation status
`AppTest`-confirmed clean run end-to-end with the smoke-fetched data. Coefficients in active buckets are degenerate (only ~31 active days) — expected behavior pending the larger fetch.

---

## Data-Source Hunt — What Was Tried

We needed real per-ticker historical news for AAPL spanning 2010-2025. Here's what we evaluated and rejected.

### ❌ FNSPID (`Zihan1004/FNSPID` on Hugging Face)
**5.7 GB single CSV** scraped from Benzinga. Streamed via `datasets` library (sparse hits, slow), then downloaded the full file and chunk-scanned with pandas. **Found 473 AAPL articles, all confined to 2020-03-09 → 2020-06-10**. Comparable large caps (NVDA, NFLX, JNJ) had 3,000+ each over 2009-2020. Mega-caps systematically under-represented — likely scraper rate-limited on high-traffic ticker pages. **Unusable for AAPL.**

### ❌ Kaggle `miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests`
~880 MB across 3 CSVs (~4M articles total). Hosted on Kaggle as CC0 (curation only — underlying article texts retain Benzinga/publisher copyright). Pulled via `kagglehub.dataset_download()` to `~/.cache/kagglehub/`. **Same fatal AAPL gap as FNSPID** — 469 AAPL articles, all March-June 2020. MSFT had 0 entries. Confirmed the Kaggle data is the same Benzinga scrape as FNSPID. **Unusable for mega-caps.**

### ❌ Hugging Face `Brianferrell787/financial-news-multisource`
21.4 GB across 24 source-specific subsets including `yahoo_finance_articles` (2025), `yahoo_finance_felixdrinkall` (2017-2023), `bloomberg_reuters` (2006-2013). Would have been the best option (~2 GB selective subset pull, 2010-2025 coverage). **Gated repo** — requires manual access approval from the dataset owner (HF account + signed terms + wait). Marked as future async path; we have not requested approval.

### ❌ News APIs surveyed
- **NewsAPI.org / GNews / Marketaux / NewsCatcher / MediaStack**: free tiers limited to 30 days history. Useless for 2010-2025.
- **Polygon.io**: 2y back on free tier, 5 req/min. Marginal.
- **Finnhub**: ~1y back on free tier. Marginal.
- **Alpha Vantage `NEWS_SENTIMENT`**: back to ~2022, 25 req/day. Marginal.
- **Tiingo**: news API requires paid Power tier ($30/mo).
- **IEX Cloud**: shut down Aug 2024.
- **Bing News Search API**: retired Aug 2025.
- **RavenPack / Bloomberg / Refinitiv**: paid, requires institutional license.

### ❌ Other web/archive paths considered
- **Wayback Machine CDX**: free but URL-based only, fragile selectors, heavy engineering.
- **Common Crawl News (CC-NEWS)**: 100GB/month WARC files, free, requires NER pipeline. Heavy engineering, deferred.
- **GDELT 1.0 (BigQuery)**: free, 2010-2014 backfill, but requires Google Cloud setup. Deferred to v2.
- **SEC EDGAR 8-Ks**: ungated, free, 2010-2025. Sparse (~10-20/year for AAPL) — sufficient for event-study version but not the dense daily sentiment the methodology needs.
- **yfinance `Ticker.news`**: ~50 most recent articles only. Useless for backfill.

### ✅ GDELT 2.0 DOC API — chosen
Free public REST endpoint at `api.gdeltproject.org/api/v2/doc/doc`. **No auth, no API key, no signup.** Coverage: 2017-01-01 → present. Smoke-test results for AAPL on representative days:

| Date | Articles |
|---|---|
| 2017-06-15 | 250 (capped) |
| 2018-06-15 | 240 |
| 2019-06-15 | 62 |
| 2020-06-15 | 123 |

**Dense, real, multi-source coverage. Confirmed working.** Chosen as v1 source.

### Quality filters applied
After the smoke fetch (1,165 raw articles in January 2024), three filters:
1. **Listing/spam URL drop** — excludes `/tag/`, `/topic/`, `/category/`, `/page/N/` etc.
2. **Source whitelist** — 68 financial-press domains (Reuters, Bloomberg, WSJ, CNBC, MarketWatch, Seeking Alpha, Benzinga, BNN Bloomberg, Yahoo Finance, etc.). Excludes spam SEO farms and unrecognized aggregators.
3. **Headline-mention requirement** — article headline must contain the ticker, an alias (e.g., "Apple Inc"), or a per-ticker product/exec term (`iphone`, `ipad`, `tim cook`, `vision pro`, etc.).

Result: **~30% of raw articles survive**, 11 articles/day average for AAPL. All sample headlines manually verified as clearly AAPL-relevant.

---

## ❌ Synthetic Data — Used Briefly, Then Removed

**Mistake**: in an earlier iteration of Phase 2/3 development, before the data-source hunt converged, a deterministic synthetic news corpus (`scripts/build_synthetic_news.py`) was created to validate the pipeline's wiring. Generated ~5,300 fabricated headlines aligned to AAPL's actual event calendar.

**Why removed**: the user enforced a hard rule: no synthetic, fabricated, or placebo data anywhere in a research pipeline, ever, without explicit prior permission for the specific use. Synthetic data leaks into downstream analysis and notebooks even when caveated. Rule applies even to "for code validation" or "to keep moving while real data downloads."

**What was deleted**:
- `scripts/build_synthetic_news.py` (the fabricator)
- `data/raw/news_AAPL_synth.parquet` (5,290 fabricated articles)
- All derived parquets in `data/processed/` that were computed from synthetic features
- `notebooks/02_phase2_news_features.ipynb`, `03_phase2_detectors.ipynb`, `04_phase3_regression.ipynb` — embedded outputs were synthetic-derived
- The `synthetic` option in the Streamlit app sidebar

**What was kept**: a permanent rule file in user memory ensuring this doesn't recur in any future session.

This is documented openly because anyone reviewing the git history will see the synthetic code in early commits; the rule and the cleanup are part of the project's data-integrity story.

---

## Environment Gotchas (worth recording for collaborators)

1. **`pandas-datareader` is broken under pandas 3.0** — its `deprecate_kwarg` import fails at module load. We bypass it by hitting the Ken French ZIPs directly via `requests`.
2. **`transformers.AutoTokenizer` and `transformers.pipeline` import torchvision**, which has a torch 2.8 / torchvision 0.26 mismatch on this machine (`RuntimeError: operator torchvision::nms does not exist`). Workaround: use `BertTokenizer` + `BertForSequenceClassification` directly. **`torchvision` was uninstalled** to make FinBERT importable; it's not needed for text-only models.
3. **FinBERT-tone needs `sentencepiece`** for the slow-tokenizer path. Add to requirements.
4. **GDELT DOC API rate limit is harsh** — documented at 1 req/5s but real throttling is more aggressive. We pace at 7s and still see ~2 retries per day on the 429 path. May need to tune to 10s for unattended overnight runs.

---

## ✅ Pivot to GDELT Timeline (TimelineTone + TimelineVolRaw)

The original GDELT plan used `mode=ArtList` to fetch **per-article** results
day-by-day, score them with FinBERT, and aggregate. Even with quality filters
this was slow (~10 hours wall-clock for 730 days at GDELT's 1-req-per-5s limit)
and unnecessary — the regression spec only consumes daily `vol`, `sent`,
and `sent_innov`, not per-article data.

GDELT pre-computes daily mean V2Tone and daily article counts via two other
modes:

| Mode | Returns |
|---|---|
| `TimelineTone` | Daily aggregate sentiment for the entire window in one response |
| `TimelineVolRaw` | Daily article counts for the entire window in one response |

**Two API calls** total, regardless of window length. AAPL 2017-2025 fetched
in **~30 seconds** (vs the projected 10+ hours per-article path).

Built `pipeline/news_loaders/gdelt_timeline.py` with `GdeltTimelineLoader`.
Updated `pipeline/features.py` with `build_features_from_timeline()` that
skips FinBERT scoring entirely. Tradeoff: lose article-level `dispersion`
and TF-IDF `novelty` features, neither of which is in the regression spec.

---

## Superseded — Phase 2/3 Results, AAPL (May 2026)

> **Superseded on 2026-12-24.** These numbers were produced before the corrections
> listed at the top of this file and should not be cited. They are kept unchanged as
> a record. The replacement numbers are at the top of this file, under
> "Results: AAPL and JPM rerun".
>
> Statements below that were wrong, apart from the numbers themselves:
> - The θ_FOMC reading. Positive `mp_surprise` is tightening, so −6.66 means the
>   stock fell when rates rose.
> - "H4 supported". The full-sample label cannot test H4.
> - "H2 directionally supported", q ≈ 0.099. The committed output of notebook 04
>   gives q = 0.506 (t = 1.20) for bear_active vs bull_active.
> - "The only bear regime in 2017-2025". The regime rule also finds 2018-12 to
>   2019-03, 2020-03 to 2020-05 and 2022-05 to 2023-06.
> - "Train (2017-2022)". The 60/40 split ran on the whole panel from 2010, so the
>   training part was mostly days without news data.
> - "Replicable results". They do not carry over to the corrected data.
>
> Not mentioned at the time: the earnings hit rate was 3 of 10 (30%), below the
> 70% target.

Ran the full pipeline end-to-end on the timeline-derived data. Selected findings:

| Metric | Value |
|---|---|
| Panel | 4,022 trading days (2010-2025); news data 3,266 daily rows (2017-2025) |
| Detector ensemble (2-of-3 vote, 5d median smoothed) | **6.2% of days flagged news-active** (248 / 3,823) |
| Bucket sizes | bull_active: 186 · bull_dormant: 3,107 · bear_active: 62 (under-id'd) · bear_dormant: 468 |
| R² | 0.4815 |

### Hypothesis tests (FWER-controlled via Romano-Wolf stepdown)

- **H4 ✓ supported**: θ_news (bull_active) = 0.033 vs (bull_dormant) = 0.007 — 5× difference (RW q ≈ 0.058, marginal)
- **H2 ✓ directionally supported**: β_mkt (bear_active) = 1.42 > (bull_active) = 1.19 — bear regimes amplify market beta when news is active (RW q ≈ 0.099, borderline post-FWER)
- **H1 not significant**: β_mkt (bull_active) = 1.19 vs (bull_dormant) = 1.10 — small, post-FWER not significant

### Striking findings (top 10 by |t|, all RW q < 0.001)

- **θ_SUE (bull_active) = +0.15** vs (bull_dormant) = +0.002 — earnings surprises drive returns ~75× more on news-active bull days
- **θ_FOMC (bull_active) = -6.66** with t = -6.0 — Apple's returns react *negatively* to expansionary monetary surprises during news-active bull windows. Counterintuitive; possibly reflects that AAPL is treated as a duration / growth proxy, so "Fed cuts → growth premium → tech up" is mediated by other regime dynamics
- These are real, FWER-controlled, replicable results

### Validation battery (label-shuffle placebo)

Shuffling sent_innov labels collapses the ensemble active fraction from
6.2% to **0.35%** — confirms the detectors aren't trivially over-firing.

### Honest caveats

1. **bear_active n = 62** — the only bear regime in 2017-2025 was April-June 2025 (~60 trading days). That bucket is under-identified per design-doc §4 threshold. H3 (FOMC interaction in bear+active) is not testable on AAPL alone with this window.
2. **OOS train/test stability gap**: 2.5% active in train (2017-2022) vs 12.8% in test (2022-2025). Reflects the bear regime concentrating in the test window. Expected for a stock-specific cross-section, but worth flagging.
3. **GDELT V2Tone calibration**: GDELT's tone is computed across all news, not finance-specific. We accept this for v1; FinBERT re-scoring is available as a v2 fallback if calibration concerns arise.

---

## ✅ Phase 4 Foundation — Per-Ticker Pipeline Runner

Built `scripts/run_pipeline.py` which wraps the full per-ticker pipeline
into one CLI:

```bash
# single ticker
python scripts/run_pipeline.py --ticker AAPL

# multiple, sequential
python scripts/run_pipeline.py --tickers AAPL,MSFT,NVDA

# multiple, parallel (bounded by GDELT rate limit)
python scripts/run_pipeline.py --tickers AAPL,MSFT,NVDA --parallel 3
```

Runs all 5 stages (Phase 1 panel → GDELT timeline fetch → daily features →
regime + detectors → 4-bucket regression) and writes a per-ticker `results/`
artifact. Cached panels skip re-computation. AAPL re-run with all caches took 1.3s in May 2026; the one-sided detectors and the new bootstrap make it slower.

For the full S&P 500 (Phase 4 proper), GDELT BigQuery is the recommended path
since REST requests go out one at a time whatever the number of workers.

---

## Current Live State

As of 2026-12-24:

- **Phase 1, 2, 3**: code complete and corrected; eight stocks run 2026-12-24 (AAPL, JPM, JNJ, GOOGL, NFLX, DIS, HD, NKE); pooled test on 55 stocks run 2026-12-25
- **Streamlit app**: four news states, default previous-day news volume; runs without errors on real AAPL data for all four
- **Notebooks 01-04**: committed outputs are from May 2026 and superseded; rebuild and rerun pending
- **Pipeline runner**: `scripts/run_pipeline.py` works for the tickers with a company name on file

---

## Next Steps

1. **Rerun MSFT, NVDA and JNJ**, then rebuild and rerun notebooks 01-04
2. **Sample universe scaling test** — `run_pipeline.py --tickers AAPL,MSFT,NVDA,JNJ,JPM` (AAPL and JPM done) to validate the per-ticker path on real diverse stocks
3. **Phase 4 proper** — set up GDELT BigQuery + service account, build `GdeltBigQueryLoader`, run S&P 500 in parallel
4. **Optional v2 backfill** — GDELT 1.0 via BigQuery for 2010-2016 coverage to add bear_active days
5. **Phase 5/6** — cross-sectional sorts/clusters, ICAIF paper draft

---

## How to Reproduce

```bash
git clone https://github.com/<owner>/regime-news-classification.git
cd regime-news-classification
pip install -r requirements.txt

# Phase 1 — works out of the box
python -m pipeline.assemble AAPL

# Phase 2/3 — fetches the GDELT timeline, then runs all stages
python scripts/run_pipeline.py --ticker AAPL
streamlit run app.py
```

GDELT is open data, no auth required. The timeline takes two requests per ticker. The article-level route (`scripts/fetch_gdelt_news.py`) takes several hours per ticker because of the rate limit; its progress monitor is `python scripts/progress_dashboard.py`.

---

## Citations

- **Research design**: TJ. *Regime × News-State Conditional Asset Pricing.* Methodology spec v0.1, Dataism Laboratory for Quantitative Finance / UCSD, 2026.
- **News data**: GDELT Project, GDELT 2.0 DOC API. https://www.gdeltproject.org/
- **Sentiment model**: Yang, Y. (2020). *FinBERT-Tone* (yiyanghkust/finbert-tone). https://huggingface.co/yiyanghkust/finbert-tone
- **Factor data**: Kenneth R. French. *Data Library*. Dartmouth Tuck School of Business. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- **Macro data**: Federal Reserve Bank of St. Louis, FRED. https://fred.stlouisfed.org/
- **Methodology references** (per design doc §9):
  - Tetlock (2007), "Giving Content to Investor Sentiment"
  - Hamilton (1989), Markov-switching foundations
  - Bai & Perron (1998, 2003), multiple structural break detection
  - Kuttner (2001), monetary surprises from Fed funds futures
  - Loughran & McDonald (2011), finance-specific sentiment lexicon
  - Romano & Wolf (2005), stepwise multiple testing
