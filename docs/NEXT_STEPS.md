# What's next

The main question has an answer: across 55 stocks, unusual news does not change beta the next day
([results](POOLED_RESULTS.md)). This is what's left, roughly in order.

## 1. Refresh the notebooks

They still show the May 2026 Apple results, which were wrong. The scripts that build them are already
updated, so they need to be rebuilt and run:

```bash
for n in 1 2 3 4; do python scripts/build_nb_0$n.py; done
```

## 2. Find out why the same day looks different

Beta is higher on the day of heavy coverage and back to normal the next day. Either news really moves beta for a day, or big price
moves bring the headlines. Counting only the articles published before the market opens would help separate the two.
That needs hourly counts, and we haven't checked whether GDELT's free service goes back far enough.

## 3. Explain the Bai-Perron exception

When Bai-Perron alone picks the active days, beta looks higher in bull markets (+0.092, q = 0.009). Its active periods last around 200
trading days, so it is comparing long stretches of time, not days with news. Slow changes in beta explain only part of it.

## 4. Go beyond 55 stocks

More stocks would show whether smaller companies, with less regular coverage, behave the same way. It would not help with
bear markets or rate changes, because every stock shares the same dates.

- **Getting the news:** the free GDELT service is slow. The 55 stocks took several long runs. GDELT's data on Google
  BigQuery should be much faster, but it needs a Google Cloud account, and the two sources should be compared on a few stocks first.
- **Company names:** each stock needs a search name in `pipeline/news_loaders/aliases.json`. Names like Visa or Target need care,
  because they also match unrelated articles.

## 5. Smaller improvements

- **News tone:** GDELT's score is made for general news. Scoring a sample with FinBERT, which is trained on financial text, would show how
  much that matters.
- **Interest rates:** we use the actual rate change. What the market *didn't expect* would be better, but that needs futures
  prices.
- **Longer history:** GDELT's older data could add 2011-12, another bear market.

## Running everything again

```bash
python scripts/fetch_universe.py --hours 8   # picks up where it stopped
python scripts/run_pooled.py
python scripts/pooled_checks.py
python scripts/pooled_detectors.py
python scripts/regime_by_sector.py
python scripts/low_beta_test.py
python scripts/low_beta_checks.py
python scripts/bear_definitions.py
python scripts/after_earnings.py
```

Apart from the download, each step takes a couple of minutes at most.
