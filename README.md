# Does news change how a stock moves with the market?

Some days a company is all over the news. Most days it isn't. This project asks whether a stock behaves
differently after a burst of coverage: does it follow the market more closely, and does it react more strongly to the tone
of its own news? And does the answer depend on whether the market is going up or down?

To find out, we sort every trading day for every stock into one of four groups:

| | Unusual news yesterday ("active") | Ordinary news yesterday ("dormant") |
|---|---|---|
| **Bull market** | bull, active | bull, dormant |
| **Bear market** | bear, active | bear, dormant |

Then we compare the groups. The main number is beta: how much a stock tends to move when the market moves 1%.

## What we found

We tested 55 large US stocks, five from each sector, from 2017 to 2025. **Unusual news does not change a stock's
beta the next day.** The difference is +0.002, and the 95% range (-0.029 to +0.034) leaves little room for a large
effect.

| | Question | Answer |
|---|---|---|
| H1 | In a bull market, is beta higher the day after unusual news? | No (+0.002, q = 0.974) |
| H2 | After unusual news, is beta higher in bear markets than in bull markets? | Yes (+0.097, q = 0.009), but it is just as high on quiet bear-market days, so news isn't the reason |
| H3 | In a bear market, does unusual news change the reaction to interest rate moves? | We can't say. There were only 9 rate changes in bear markets |
| H4 | Does the news tone matter more after unusual news? | Not shown. In bull markets it comes close (q = 0.060), but the hint goes away without earnings days |

q is a p-value adjusted for running several tests at once. We count anything below 0.05 as significant.

A few other things came out of the checks:

- **Timing matters.** On the day of the news itself, beta *is* higher (+0.051). That could be a real effect, or it could be that
  big price moves attract coverage. Daily data can't tell the two apart.
- **Nothing lingers after earnings.** Beta is not higher in the five days after an earnings report
  ([details](docs/EARNINGS_RESULTS.md)).
- **Low-beta stocks move closer to the market in crashes.** We noticed this after the main test, so we checked it on 2000-2016.
  It holds there too, but only because of 2008-09, and it depends on how a bear market is defined
  ([details](docs/LOW_BETA_RESULTS.md)).
- **One check disagrees.** If a structural-break test (Bai-Perron) decides which days are active, H1 comes out positive
  (+0.092, q = 0.009). We don't have a full explanation for that.

The full tables are in [`docs/POOLED_RESULTS.md`](docs/POOLED_RESULTS.md).

> The Apple results published here in May 2026 were wrong. Among other things, returns were matched with the wrong day's news.
> [`docs/CHANGELOG.md`](docs/CHANGELOG.md) lists what was fixed. Please don't cite the old numbers. The notebooks still show them.

## How it works

1. **Is the market up or down?** A bear market starts when SPY closes 15% below its peak. It ends once SPY is 20%
   above its low and back over its 200-day average.
2. **Was there unusual news?** We take the stock's share of all articles GDELT tracked that day. If it is in the top fifth of the
   stock's own last 60 trading days, the *next* day counts as active.
3. **Compare the four groups.** One regression covers all 55 stocks. Each keeps its own beta, and we measure how beta
   shifts between groups.
4. **Check the result.** The errors allow for all stocks sharing the same market days, and the q-values come from a bootstrap.

Why yesterday's news and not today's? Because a big price move creates headlines. If we used today's news, we would partly be
picking days *because* the stock moved.

We wrote the rules for the main tests down before running them. They are in the `docs/*_RULE.md` files, along with every later change
and what we already knew at the time. They were added to this repository together with the results, so the commit history
alone doesn't prove the order.

Three other methods (Kalman filter, rolling Granger test, Bai-Perron breaks) were the original way of choosing active days. They are
still here as a second opinion. They look at whether news and returns are linked, and in a single stock that is often the case nearly
all the time, which leaves few quiet days to compare with.

**Everything runs on real data.** No synthetic or made-up data is used anywhere.

## Run it yourself

You need Python 3.11 or newer and an internet connection. No API keys.

```bash
pip install -r requirements.txt
```

One stock, start to finish:

```bash
python scripts/run_pipeline.py --ticker AAPL
```

The interactive explorer:

```bash
streamlit run app.py
```

The full 55-stock test:

```bash
python scripts/fetch_universe.py --hours 8   # slow: GDELT limits requests. Safe to stop and restart
python scripts/run_pooled.py                 # the main result
```

And the checks around it:

| Script | What it answers |
|---|---|
| `pooled_checks.py` | Does the result survive other settings, or dropping a sector or a year? |
| `pooled_detectors.py` | What if the three detectors choose the active days? |
| `bear_definitions.py` | What if a bear market is defined differently? (11 versions) |
| `after_earnings.py` | Does beta stay higher after earnings? |
| `regime_by_sector.py` | Which stocks change in bear markets? |
| `low_beta_test.py`, `low_beta_checks.py` | Does the low-beta pattern show up in 2000-2016, and what drives it? |

## Where things are

```
pipeline/
  prices.py, factors.py, fomc.py, earnings.py   download prices, factors, rate changes and earnings
  news_loaders/gdelt_timeline.py                daily article counts and tone from GDELT
  assemble.py                                   puts it all in one daily table per stock
  regime.py                                     bull or bear
  attention.py                                  was there unusual news? (the main rule)
  features.py                                   the part of news tone that earlier days don't predict
  detectors.py                                  Kalman, Granger and Bai-Perron
  regression.py                                 the four-group regression for one stock
  pooled.py                                     the same idea for all stocks together
  validation.py                                 sanity checks
scripts/      command-line tools, including everything listed above
docs/         rules, results, method and history
notebooks/    step-by-step walkthroughs (still showing the May 2026 results)
app.py        the interactive explorer
data/         downloads are kept here and not committed, apart from the stock list
results/      output, not committed
```

More detail: [how the news data is handled](docs/data_pipeline.md), [what changed and why](docs/CHANGELOG.md),
[what's next](docs/NEXT_STEPS.md).

## What is in the daily panel

`data/processed/{ticker}_panel.parquet` — 19 columns:

| Column | Source |
|---|---|
| `close_<ticker>`, `ret_<ticker>`, `logret_<ticker>` | yfinance |
| `close_spy`, `ret_spy`, `logret_spy` | yfinance |
| `mkt_rf`, `smb`, `hml`, `rmw`, `cma`, `mom`, `rf` | Ken French |
| `is_fomc`, `mp_surprise` | hardcoded FOMC dates + FRED `DFEDTARU` Δ proxy (positive = tightening); weekend dates move to the next trading day |
| `is_earnings`, `sue` | yfinance; after-close announcements are dated to the next trading day; `sue` = (actual − expected) / \|expected\|, and days above 1 in size are left out of the regressions |
| `news_count` | configured news loader |
| `excess_ret_<ticker>` | derived: `ret − rf` |

Caches sit in `data/raw/`. Delete to force re-fetch.

## What to keep in mind about the data

1. **MP surprises** are a Δ-rate proxy from FRED DFEDTARU, not true high-frequency Kuttner (2001) surprises. The latter requires Fed Funds futures intraday quotes (paid). Positive values are tightening, so a negative θ_FOMC means the stock falls when rates rise. The emergency cut of Sunday 2020-03-15 is dated to Monday.
2. **Earnings** come from yfinance, which now returns 64 AAPL announcements for 2010-2025. SUE is a proxy, (actual − estimate) / |estimate|. Coverage for other tickers may be shorter. Upgrade path: I/B/E/S via WRDS.
3. **News data** starts at 2017-01-01 (GDELT 2.0 DOC API limit). Days before that are excluded, not treated as dormant. Pre-2017 backfill needs GDELT 1.0 via BigQuery (separate setup).
4. **Few events per bucket** — θ_SUE and θ_FOMC are identified only by earnings days and rate changes. Coefficients from a bucket with fewer than 100 days, or fewer than 10 such events, are flagged unreliable and not tested.
5. **News day** — GDELT's daily bins are UTC days, which end at 19:00 or 20:00 New York time, so day *t* includes some after-close news. Weekend and holiday news is moved to the next trading day.
6. **News query precision** — the timeline query matches company names anywhere in an article, so it includes passing mentions. The article-level loader (`gdelt_doc.py`) also filters on headline and publisher. See [`docs/data_pipeline.md`](docs/data_pipeline.md) §11.

See [`docs/CHANGELOG.md`](docs/CHANGELOG.md) for the full audit of data sources tried and abandoned (FNSPID, Kaggle Benzinga, Brianferrell787, news APIs, etc.).

## If something breaks

- **`pandas-datareader` is broken under pandas 3.0** — we hit Ken French ZIPs directly.
- **`transformers.AutoTokenizer` and `transformers.pipeline` import torchvision**, which has a torch 2.8 / torchvision 0.26 mismatch on macOS. Workaround: use `BertTokenizer` + `BertForSequenceClassification` directly. We uninstalled `torchvision` (not needed for text models).
- **FinBERT-tone** needs `sentencepiece` for the slow-tokenizer path.
- **GDELT rate limit** documented at 1 req/5s but real throttling is more aggressive. The timeline loader sends one request at a time across all threads and waits 12s between them; replies are cached in `data/raw/gdelt_responses/`.

## Citations

If you use this code or methodology in academic work:

```bibtex
@misc{regime_news_classification_2026,
  author = {TJ},
  title = {Regime × News-State Conditional Asset Pricing},
  year = {2026},
  howpublished = {\url{https://github.com/Tanishq162006/regime-news-classification}},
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

## Questions

Found a bug, or something that doesn't add up? Please open an issue.
