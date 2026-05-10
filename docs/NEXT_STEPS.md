# Forward Plan — Approach for Phases 4-6

A working document of what to do next, in what order, with decisions to make
along the way. Updated when phases progress.

---

## Where we are

| Phase | Done? | Output |
|---|---|---|
| 1 — Daily price + factor + event panel | ✅ | `data/processed/{ticker}_panel.parquet` |
| 2 — Detectors + ensemble + validation | ✅ AAPL 2017-2025 | `news_state` per day, 3 detector signals, label-shuffle placebo |
| 3 — 4-bucket regression + Streamlit | ✅ AAPL 2017-2025 | coefficient table, Wald pairs with RW q-values |
| **4 — Universe scaling (S&P 500)** | runner built, awaiting scale | per-ticker artifacts via `scripts/run_pipeline.py` |
| **5 — Cross-sectional sorts / clusters** | pending | sort tables, k-means clusters, sector heatmaps |
| **6 — ICAIF paper draft** | pending | LaTeX with §1-7 + results + tables + figures |

Real findings on AAPL so far:
- **H4 supported**: θ_news active 5× larger than dormant (RW q ≈ 0.058)
- **H2 directionally supported**: β_mkt(bear,active)=1.42 > β_mkt(bull,active)=1.19
- Striking **θ_SUE bull_active = 0.15** vs dormant 0.002 (RW q < 0.001)
- Striking **θ_FOMC bull_active = -6.66** (RW q < 0.001) — Apple's negative reaction to expansionary monetary surprises during news-active bull regimes
- `bear_active n = 62` (under-identified) — H3 not testable for AAPL alone

---

## Phase 4 — Universe Scaling (next up)

### Goal
Run the AAPL pipeline on the full S&P 500. Outputs: a tensor of
(stock × bucket × coefficient × SE × t × p × q-value) for cross-sectional
analysis in Phase 5.

### Decision: REST vs BigQuery

The bottleneck is **GDELT API throughput**. The public REST endpoint
(`api.gdeltproject.org/api/v2/doc/doc`) is rate-limited to ~1 request per 5
seconds **per source IP**, shared across all queries. With 2 calls per ticker
(TimelineTone + TimelineVolRaw):

| Path | Setup | 500 tickers wall-clock | Notes |
|---|---|---|---|
| **A. REST sequential** | none | ~85 min | Already implemented. Use `scripts/run_pipeline.py --tickers ... --parallel 1` |
| **B. REST parallel** | none | ~30-45 min | `--parallel 3-5`; bounded by shared rate limit, retries dominate above ~5 workers |
| **C. GDELT BigQuery** | ~15 min GCP setup | ~5-10 min | Single SQL query returns all 500 tickers; recommended for production |

**Recommendation: do A first to validate, then C for production.**

### Step-by-step plan

**Step 4.1 — Validate at small scale (15 min)**
```bash
python scripts/run_pipeline.py --tickers AAPL,MSFT,NVDA,JPM,JNJ --parallel 3
```
Confirms 5 diverse stocks run end-to-end with the existing code. Inspect
`results/universe_run.parquet`. Look for: did any tickers fail? Are bucket
sizes sensible? Does the coefficient table format match across tickers?

**Step 4.2 — Build a per-ticker name-alias table (~1 hour)**
The current `GdeltTimelineLoader` has hardcoded aliases for ~10 large caps.
For S&P 500 we need a lookup of `{ticker → [company name, alternate names]}`.
Sources:
- Wikipedia's S&P 500 article has the ticker → company-name table (scrape once)
- `yfinance.Ticker(t).info["longName"]` works for most tickers
- Manual review for ambiguous ones (M = Macy's vs M = MetLife? Use full names)

Save to `data/raw/sp500_aliases.json`. Wire into `GdeltTimelineLoader` via
the `aliases_override` parameter.

**Step 4.3 — Pull S&P 500 constituent list (~30 min)**
`pipeline/universe.py` — fetches the current S&P 500 list from Wikipedia
or the SPY ETF holdings. Save to `data/raw/sp500_tickers.csv`. Snapshot the
list with a date so we have a reproducible universe.

**Step 4.4 — Full universe run via REST (~85 min wall-clock)**
```bash
python scripts/run_pipeline.py --tickers $(cat data/raw/sp500_tickers.csv) --parallel 5
```
Run overnight or background. Some tickers will fail (delisted in window,
ambiguous names, low coverage). Log failures to `results/universe_failures.csv`
for triage.

**Step 4.5 — Build the coefficient tensor (~1 hour)**
`pipeline/universe.py::collect_tensor()` — reads every
`{ticker}_coefficients.parquet`, stacks into a tidy DataFrame:
```
ticker, bucket, coef_family, estimate, se, t, p, rw_q
```
Save to `data/processed/universe_coefficients.parquet`. This is the input
to Phase 5.

**Step 4.6 — Optional: GDELT BigQuery loader (~6 hours engineering)**
Only needed if rerunning frequently or scaling beyond S&P 500. Skip for v1.
Stub: `pipeline/news_loaders/gdelt_bigquery.py`, requires `google-cloud-bigquery`
and a service account JSON at `~/.gcp/key.json`.

### Phase 4 exit criteria

- `results/universe_run.parquet` exists with one row per attempted ticker (ok/fail + timings)
- `data/processed/universe_coefficients.parquet` has ≥ 400 successful tickers
- Streamlit app's ticker dropdown shows the universe and works on at least 10 random tickers from the universe

---

## Phase 5 — Cross-Sectional Sorts & Clusters

### Goal
Move from per-stock results to portfolio-level insights. The design doc §3.4
sketches three analyses:

1. **Sorts** — rank stocks by `Δ_β = β(bear,active) − β(bull,dormant)`,
   form quintiles, examine quintile-portfolio characteristics
2. **Clusters** — k-means on the standardized 20-coefficient loading
   signature per stock; interpret clusters by sector/size composition
3. **Sector heatmaps** — average coefficients by GICS sector, plot
   (sector × bucket) as a heatmap

### Step-by-step plan

**Step 5.1 — Sector + market-cap data (~1 hour)**
Pull GICS sector and market cap for each S&P 500 stock from yfinance:
```python
yf.Ticker(t).info["sector"]
yf.Ticker(t).info["marketCap"]
```
Cache to `data/raw/sp500_metadata.parquet`.

**Step 5.2 — Sort module (~2 hours)**
`pipeline/cross_section.py::sort_quintiles()`:
- Compute `Δ_β` per stock
- Form 5 quintile portfolios
- Report per-quintile mean coefficients + sector composition + market-cap distribution
- Save to `results/sorts_delta_beta.parquet`

Repeat for other sort variables: `Δ_θ_news`, `Δ_θ_FOMC`, etc. — generate
one sort table per coefficient family.

**Step 5.3 — Cluster module (~3 hours)**
`pipeline/cross_section.py::kmeans_clusters()`:
- Stack each stock's 20-coefficient vector (20 = 4 buckets × 5 coefs)
- Standardize each coefficient family separately (different units)
- Run k-means with k ∈ {3, 4, 5, 6}; pick by silhouette score
- Save cluster assignments + centroids to `results/clusters.parquet`
- Build a notebook showing cluster interpretations

**Step 5.4 — Sector heatmap module (~2 hours)**
`pipeline/cross_section.py::sector_heatmap()`:
- Aggregate coefficients within each sector × bucket cell
- Produce one heatmap per coefficient family (5 figures)
- Save figures to `results/figures/sector_heatmap_<coef>.png`

**Step 5.5 — Notebook 05 (~2 hours)**
`notebooks/05_phase5_cross_section.ipynb` with all three analyses, ready
for the paper.

### Phase 5 exit criteria

- 5 sort tables (one per coefficient family) in `results/`
- Cluster assignments + a 6-panel figure showing each cluster's loading signature
- 5 sector heatmaps as PNG + interactive Streamlit view
- Statistical tests on each cross-sectional claim (e.g., is the Q5-Q1 spread in `Δ_β` significant?)

---

## Phase 6 — ICAIF Paper Draft

### Goal
~8-page paper in ICAIF (ACM-style) two-column format. The design doc §9
already lists the references and the section structure mostly matches.

### Suggested structure

```
§1  Introduction         — motivation, the H1-H4 hypotheses
§2  Methodology          — 4-bucket framework, detectors, regression
§3  Data                 — sources (GDELT + Ken French + FRED + yfinance), limitations
§4  Results: single stock — AAPL findings, H1-H4 testing, robustness
§5  Results: cross-section — sorts, clusters, sector heatmaps from Phase 5
§6  Discussion           — interpretation of θ_FOMC negative reaction, etc.
§7  Limitations + future work
References
Appendix: replication instructions (links to this repo)
```

### Step-by-step plan

**Step 6.1 — Set up LaTeX scaffold (~1 hour)**
`paper/main.tex` using the ICAIF / ACM `acmart` class. Add bibliography
(`paper/references.bib`). Include placeholder section files
(`paper/sections/{intro,methods,data,results,discussion}.tex`).

**Step 6.2 — Write §2 Methodology (~4 hours)**
Most of this is already in `docs/data_pipeline.md` — translate to academic
prose with equations from the design doc §3.

**Step 6.3 — Write §3 Data (~2 hours)**
GDELT TimelineTone explanation, why we chose it (cite `docs/CHANGELOG.md`'s
data source audit). Sample sizes per bucket. Data limitations.

**Step 6.4 — Write §4 single-stock results (~4 hours)**
AAPL findings table (export from notebook 04). Coefficient heatmap as a
LaTeX figure. Wald test table. Discussion of the counterintuitive θ_FOMC
finding.

**Step 6.5 — Write §5 cross-sectional results (~4 hours, after Phase 5)**
Sort tables, cluster centroids figure, sector heatmaps.

**Step 6.6 — Write §1 Intro + §6 Discussion + §7 Limitations (~4 hours)**

**Step 6.7 — Robustness section / appendix (~4 hours)**
Per design doc §6:
- Continuous regime probability from Markov-switching as alternative
- Each detector alone vs ensemble
- Vary smoothing window {3, 5, 10}
- Drop FOMC days / drop earnings days
- HAC vs cluster-robust SEs
- Block bootstrap

**Step 6.8 — Polish, figures, submission (~6 hours)**

### Phase 6 exit criteria

- 8-page paper in `paper/main.pdf`
- All figures generated from notebooks/scripts deterministically
- Repository ready to share with reviewers (already on GitHub)

---

## Outstanding methodology questions surfaced by AAPL

Worth thinking about before Phase 5/6:

1. **bear_active under-identification for AAPL** — only 62 days in the 2017-2025 window. Cross-sectional pooling in Phase 5 should fix this (every stock has its own bear-active days), but worth confirming the methodology handles low-n cells gracefully. Options:
   - Hierarchical Bayesian shrinkage per design doc §6 (a robust ness check)
   - Pool across stocks via Fama-MacBeth two-stage as a sanity check
   - Backfill 2010-2016 via GDELT 1.0 BigQuery to add 2018-Q4 + 2020 COVID + 2022 bears to AAPL's history

2. **θ_FOMC negative interpretation** — Apple reacting *negatively* to expansionary monetary surprises is counterintuitive. Hypotheses to test in Phase 5:
   - Is this AAPL-specific, sector-specific (Tech), or universal? (Sector heatmap will answer)
   - Is it driven by the duration / growth-premium channel? Compare to other long-duration tech stocks
   - Is it the post-2020 regime specifically? Re-run on pre-2020 sample only

3. **Multiple-testing across stocks** — currently Romano-Wolf is applied within-stock (per coefficient family, 6 pair-tests). For Phase 5 cross-sectional claims (e.g., "Q5-Q1 spread in `Δ_β` is significant") we need a separate Romano-Wolf application across stocks. Add to `pipeline/cross_section.py`.

4. **Sentiment calibration** — GDELT V2Tone is general-news, not finance-specific. As a robustness check we could re-score a sample of stocks via FinBERT-tone and compare daily-tone correlations. If V2Tone and FinBERT agree, we're fine; if not, FinBERT is the production path despite the cost.

5. **Per-ticker query precision** — for ambiguous tickers (e.g., "M" = Macy's, "T" = AT&T), the current query `("Company Name" OR TICKER)` might pull in non-relevant articles. Spot-check a few suspect tickers in Phase 4.1 before the full universe run.

---

## Recommended near-term order

1. **Phase 4.1** — 5-ticker validation (`AAPL,MSFT,NVDA,JPM,JNJ --parallel 3`) — 15 minutes
2. **Phase 4.2 + 4.3** — alias table + S&P 500 ticker list — ~2 hours
3. **Phase 4.4** — full universe REST run — overnight (~90 min wall-clock)
4. **Phase 4.5** — coefficient tensor — 1 hour
5. **Phase 5.1-5.4** — sorts + clusters + sector heatmaps — ~8 hours of focused work
6. **Phase 5.5** — notebook 05 — 2 hours
7. **Phase 6** — paper draft, iteratively over ~3-4 weeks

Total time to first paper draft: ~3-4 working days for code + analysis,
~3-4 weeks for writing. Most of the "writing" is exposition; the analytics
are largely set.

---

## How to update this document

Edit this file when:
- A phase milestone is hit (move the row from "next" to "done")
- A decision listed here is resolved (record the choice)
- A methodology question is answered (cross-reference where in the code/paper)

Re-commit and push so the latest plan is on main. Future-you (or any
collaborator) reads `docs/NEXT_STEPS.md` first to know what to pick up.
