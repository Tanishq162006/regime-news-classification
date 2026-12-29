# Low-beta test rule

Written 2026-12-28 07:12 GMT, before any price from before 2010 was downloaded and before any regression
was run on days before 2017. Known when writing: all 2017-2025 results, including that the
bear-market rise in beta comes mostly from low-beta stocks. That pattern was found
after the fact, so it needs data that did not suggest it.

## Claim

In bear markets, the betas of low-beta stocks rise and those of high-beta stocks do not:
betas move towards one.

## Data

- The same 55 stocks, SPY and factors, daily, 1995-2016. No news is needed.
- Same market regime rule and settings as before, run on SPY from its first day (1993).
- Two test windows, each sorted on beta from the years **before** it, so that noise in the
  sorting beta cannot create the pattern:

| Test window | Sorting beta from |
|---|---|
| 2000-2009 | 1995-1999 |
| 2010-2016 | 2005-2009 |

- A stock enters a window with at least 500 daily returns in the sorting years and 750 in the
  window. The sorting beta comes from a regression on the market factor alone.

## Model

Each stock and window has its own intercept, beta, SMB, HML and MOM loadings. Common to all:

    bear x (a + k0 x market + k1 x (sorting beta - 1) x market)

k0 is the bear-market shift for a stock with a beta of one. Errors and bootstrap as in
POOLED_TEST_RULE.md (Driscoll-Kraay, 5 lags; block wild bootstrap, 1,000 draws).

## Test

One test: k1 in both windows together. **Confirmed** if k1 < 0 and p < 0.05. Not confirmed otherwise.

Also reported, descriptive: k0; the shift at sorting betas of 0.5 and 1.5; each window alone;
each bear market alone; the same model on 2017-2025 with sorting beta from 2012-2016.

Whatever this shows, the 2017-2025 finding stays labelled as found after the fact.

Known limit: the stocks are chosen on 2016 dollar volume among survivors, so the earlier
years describe firms that went on to be large.

## Changes

- 2026-12-29 14:01 GMT: bear-market definitions, a robustness check. Written before any low-beta or
  pooled estimate was computed under another definition. Known when writing: all results under the
  main definition, including that 2008-09 and March-May 2020 carry the pattern.

  **Settings (11).** All use SPY closes up to the day before.
  1. Nine combinations: a bear market starts at a fall of 10%, 15% or 20% from the peak and ends
     after a rise of 15%, 20% or 25% from the low, with SPY above its 200-day average. 15% and 20% is the
     main definition.
  2. The main definition without the 200-day average condition.
  3. No thresholds: bear when SPY is below its 200-day average.

  **Runs.** k1 for 2000-2016 and for 2017-2025, each with 1,000 draws; and both again without the calendar
  years 2008-2009 and 2020. The model, sorting betas and stocks do not change. H1 and H2 of
  the news test are rerun under every setting too.

  **Reading, for each period.**
  - Robust: k1 is negative in all 11 settings and p < 0.05 in at least 9.
  - Partly robust: negative in all 11, but p < 0.05 in fewer than 9.
  - Not robust: k1 is zero or positive in any setting.
  - The two crashes carry the pattern if, without them, p < 0.05 with k1 negative in at most 2 of 11 settings.
  - The news result holds if H1 has q >= 0.05 in all 11.

  All 11 are reported. The main definition does not change whatever this shows. A setting with
  under 100 bear dates in a period is reported as not testable there and does not count as negative.
