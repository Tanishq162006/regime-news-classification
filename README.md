# Regime × News-State Conditional Asset Pricing

A research-grade implementation of a **conditional factor model** that asks
whether a stock's market beta and macro-shock sensitivities reorganize when
news is a structurally meaningful information source for that stock.

The design partitions every trading day into one of four buckets:

```
                   news_state
                active          dormant
       bull   bull_active     bull_dormant
regime
       bear   bear_active     bear_dormant
```

— and estimates a separate (α, β_market, θ_FOMC, θ_SUE, θ_news) tuple per
bucket. **News is treated as a state variable that conditions all other
coefficients, not as an additive regressor.**

Methodology spec: see [`docs/data_pipeline.md`](docs/data_pipeline.md).
Engineering log + data-source audit: see [`docs/CHANGELOG.md`](docs/CHANGELOG.md).
Forward plan for Phases 4-6: see [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md).

---

## Status

| Phase | Deliverable | Status |
|---|---|---|
| 1 | Daily price + factor + event panel for one ticker | **complete (real data)** |
| 2 | Three news-active detectors (Kalman / Granger / Bai-Perron) + ensemble + validation | **complete (AAPL 2017-2025)** |
| 3 | Single-stock 4-bucket regression + Streamlit explorer | **complete (AAPL 2017-2025)** |
| 4 | Universe scaling — S&P 500 | **runner built, awaiting BigQuery for scale** |
| 5 | Cross-sectional sorts, clusters, sector breakdowns | pending |
| 6 | ICAIF paper draft | pending |

> **Hard project rule**: no synthetic, fabricated, or placebo data anywhere
> in the pipeline. All Phase 2/3 results are computed from real news only.
> See [`docs/CHANGELOG.md`](docs/CHANGELOG.md) §"Synthetic Data — Used Briefly,
> Then Removed" for the full story.

---

## Repository layout

```
pipeline/                        # importable, testable modules
├── prices.py                    # yfinance — ticker + SPY benchmark
├── factors.py                   # Ken French FF5 + momentum (direct ZIP fetch)
├── fomc.py                      # FOMC dates + DFEDTARU surprise proxy (FRED)
├── earnings.py                  # yfinance earnings dates + SUE proxy
├── regime.py                    # 200-DMA + 15% drawdown bull/bear from SPY
├── news.py                      # NewsLoader interface (CSV / Empty / FNSPID)
├── news_loaders/
│   └── gdelt_doc.py             # GdeltDocLoader — public REST, no auth
├── features.py                  # FinBERT scoring + daily aggregation + sent_innov
├── detectors.py                 # 3 detectors + 2-of-3 ensemble + smoother
├── regression.py                # 4-bucket interaction OLS + Wald + Romano-Wolf
├── validation.py                # earnings hit rate / FOMC overlap / placebo / OOS
└── assemble.py                  # CLI: assembles Phase 1 panel for one ticker

notebooks/                       # Jupyter exploration + per-phase write-ups
├── 01_phase1_data_panel.ipynb   # coverage, price, returns, factors, sanity
└── (02-04 regenerate from real news; see scripts/build_nb_*.py)

scripts/                         # one-shot helpers
├── fetch_gdelt_news.py          # per-ticker GDELT fetch CLI
├── progress_dashboard.py        # local HTTP dashboard for fetch progress
└── build_nb_0{1..4}.py          # deterministic notebook builders

docs/
├── data_pipeline.md             # methodology spec, source-period mapping
└── CHANGELOG.md                 # engineering journey + data-source audit

app.py                           # Streamlit single-stock explorer (Phase 3)
data/                            # gitignored — caches and processed parquets
results/                         # gitignored — model outputs and figures
```

Notebooks **call into** `pipeline/`; they don't contain long logic. Same code
runs in tests, CLI, and notebooks.

---

## Quick start

### Prerequisites
- Python 3.11+
- `pip install -r requirements.txt`
- Internet access for yfinance, Ken French ZIPs, FRED, GDELT
- ~3 GB disk for the FinBERT model + data caches

### Phase 1 — runs immediately

```bash
python -m pipeline.assemble AAPL --start 2010-01-01 --end 2025-12-31
# → data/processed/AAPL_panel.parquet  (4,022 trading days × 19 columns)

jupyter lab notebooks/01_phase1_data_panel.ipynb
```

### Phase 2/3 — needs news data (~30 seconds for AAPL)

GDELT 2.0 DOC API's `TimelineTone` + `TimelineVolRaw` modes return daily
sentiment + volume in **two HTTP calls**. No auth, no API key, no signup.
Coverage: 2017-01-01 onwards.

```bash
# all-in-one: fetch + features + detectors + regression
python scripts/run_pipeline.py --ticker AAPL

# multiple tickers (Phase 4 starter):
python scripts/run_pipeline.py --tickers AAPL,MSFT,NVDA --parallel 3

# interactive 6-panel dashboard:
streamlit run app.py
```

Or run the stages manually if you want intermediate inspection:

```bash
python -m pipeline.news_loaders.gdelt_timeline --ticker AAPL --start 2017-01-01 --end 2025-12-31
python -m pipeline.features AAPL
python -m pipeline.detectors AAPL
python -m pipeline.regression AAPL
```

---

## Phase 1 panel schema

`data/processed/{ticker}_panel.parquet` — 19 columns:

| Column | Source |
|---|---|
| `close_<ticker>`, `ret_<ticker>`, `logret_<ticker>` | yfinance |
| `close_spy`, `ret_spy`, `logret_spy` | yfinance |
| `mkt_rf`, `smb`, `hml`, `rmw`, `cma`, `mom`, `rf` | Ken French |
| `is_fomc`, `mp_surprise` | hardcoded FOMC dates + FRED `DFEDTARU` Δ proxy |
| `is_earnings`, `sue` | yfinance |
| `news_count` | configured news loader |
| `excess_ret_<ticker>` | derived: `ret − rf` |

Caches sit in `data/raw/`. Delete to force re-fetch.

---

## Streamlit explorer

`streamlit run app.py` launches a 6-section dashboard:

1. Price chart with bull/bear shading + news-active windows + FOMC/earnings markers
2. Kalman time-varying β (news → return) with 95% credible band
3. 4-bucket coefficient heatmap (5 panels: α, β_mkt, θ_FOMC, θ_SUE, θ_news)
4. Pairwise Wald test table with Romano-Wolf q-values + significance stars
5. Detector validation metrics (earnings hit rate, FOMC overlap, placebo, OOS stability)
6. Per-bucket sample sizes (warns if any < 100)

Sidebar controls regime params (DMA window, drawdown threshold, recovery),
detector params (Granger window/lags, BP min-segment, smoother), and news
source (`csv` real corpus / `empty` Phase 1 only).

---

## Known data limitations

1. **MP surprises** are a Δ-rate proxy from FRED DFEDTARU, not true high-frequency Kuttner (2001) surprises. The latter requires Fed Funds futures intraday quotes (paid).
2. **Earnings** coverage is shallow — yfinance returns ~5y; pre-2020 SUE is NaN. Upgrade path: I/B/E/S via WRDS for full-sample coverage.
3. **News corpus** truncates at 2017-01-01 (GDELT 2.0 DOC API limit). Pre-2017 backfill needs GDELT 1.0 via BigQuery (separate setup).
4. **News query precision** — we filter to articles whose headline mentions the ticker, an alias, or a per-ticker product/exec term. Reduces noise but may miss articles where the company is referenced obliquely. Documented in [`docs/data_pipeline.md`](docs/data_pipeline.md) §11.

See [`docs/CHANGELOG.md`](docs/CHANGELOG.md) for the full audit of data sources tried and abandoned (FNSPID, Kaggle Benzinga, Brianferrell787, news APIs, etc.).

---

## Environment gotchas

- **`pandas-datareader` is broken under pandas 3.0** — we hit Ken French ZIPs directly.
- **`transformers.AutoTokenizer` and `transformers.pipeline` import torchvision**, which has a torch 2.8 / torchvision 0.26 mismatch on macOS. Workaround: use `BertTokenizer` + `BertForSequenceClassification` directly. We uninstalled `torchvision` (not needed for text models).
- **FinBERT-tone** needs `sentencepiece` for the slow-tokenizer path.
- **GDELT rate limit** documented at 1 req/5s but real throttling is more aggressive. Pace at ≥7s; ≥10s for unattended overnight runs.

---

## Citations

If you use this code or methodology in academic work:

```bibtex
@misc{regime_news_classification_2026,
  author = {TJ},
  title = {Regime × News-State Conditional Asset Pricing},
  year = {2026},
  howpublished = {\url{https://github.com/<owner>/regime-news-classification}},
  note = {Dataism Laboratory for Quantitative Finance, UCSD}
}
```

**Data sources**:

- GDELT Project, GDELT 2.0 DOC API. https://www.gdeltproject.org/
- Yang Y. (2020), FinBERT-Tone. https://huggingface.co/yiyanghkust/finbert-tone
- Kenneth R. French Data Library. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Federal Reserve Bank of St. Louis, FRED. https://fred.stlouisfed.org/

**Methodology references** (per design doc §9):

- Tetlock (2007), "Giving Content to Investor Sentiment"
- Hamilton (1989), Markov-switching foundations
- Bai & Perron (1998, 2003), multiple structural break detection
- Kuttner (2001), monetary surprises from Fed funds futures
- Loughran & McDonald (2011), finance-specific sentiment lexicon
- Romano & Wolf (2005), stepwise multiple testing

---

## Contributing / contact

This is a single-author research project. Bug reports, methodology questions,
and reproduction issues welcome via GitHub issues. For the original research
design (problem statement, hypotheses, identification strategy), see the
methodology spec at the top of [`docs/data_pipeline.md`](docs/data_pipeline.md).
