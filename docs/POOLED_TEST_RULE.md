# Pooled test rule

Written 2026-12-24 14:26 GMT, before any pooled estimate was computed and
before news data existed for any stock except AAPL and JPM. Known when writing:
all single-stock results for those two, including the robustness grid.

## Stocks

1. Current S&P 500 members that joined before 2017-01-01, one share class each.
2. Within each of the 11 GICS sectors, the 5 with the highest average daily
   dollar volume in 2016, the year before the sample.
3. MSFT, NVDA and JNJ are fetched for the single-stock tables anyway, but enter
   the pooled test only if rules 1-2 select them. The same goes for AAPL and JPM.
4. A stock is dropped only for data reasons (no GDELT data, or under 1,500
   usable days). Every drop is listed.

Known limit: using current members leaves out companies that failed or were
taken over (survivorship).

## Model

Daily returns of all stocks, 2017-2025, news state from NEWS_STATE_RULE.md.

- Separate for each stock: intercept, market beta, news slope, SMB, HML, MOM.
- Common to all stocks: how the intercept, market beta and news slope shift in
  bull-active, bear-active and bear-dormant relative to bull-dormant; and FOMC
  and earnings responses in each bucket.
- News innovation divided by its standard deviation in each stock.
- Errors: Driscoll-Kraay, 5 lags, since all stocks share the same market days.

## Tests

H1, H2 and H4 (bull and bear) with the contrasts and signs in NEWS_STATE_RULE.md.
One family of four, Romano-Wolf q-values from a block wild bootstrap that gives
all stocks the same draw on the same day (blocks of 10 days, 1,000 draws).
Supported: expected sign and q < 0.05.

H3 is not tested. It needs 10 different rate-move dates in both bear buckets, and
the bear regime has 9 in total since 2017. More stocks do not add dates.

At least 30 stocks are needed before the pooled result is read as evidence.

## Changes

- 2026-12-24 15:24 GMT: the bootstrap behind the q-values now imposes the null of each
  contrast. Without it, q-values were far too small when one or two days carry a
  coefficient. Found on a Disney earnings contrast that is not one of H1-H4
  (t = 1.9, p = 0.002; 0.2 with the null imposed). Decided before looking at its
  effect on H1-H4 and before any pooled estimate. The news-state rule, the contrasts and the
  thresholds are unchanged.
- 2026-12-24 16:00 GMT: earnings days with a surprise above 100% of expected EPS
  (|SUE| > 1) are left out of every regression, because the formula explodes when
  expected EPS is near zero (Nike 2020-06-26: -12.9). The day still counts when the
  news state is computed. In the first eight stocks this is five days: NFLX 2020-01-22;
  DIS 2020-08-05, 2021-02-12, 2021-05-14; NKE 2020-06-26. Decided
  before any pooled estimate, after seeing the eight single-stock results.
- 2026-12-25 18:38 GMT: interim run on the 35 stocks fetched so far, logged before any
  pooled estimate was seen. The fetch of the other stocks continues whatever this run
  shows. The final test uses every stock of the 55 that can be fetched, by the same rule,
  and is the one to read as the result. Both are reported.
- 2026-12-25 22:02 GMT: final run on all 55 stocks, none dropped. Logged before any
  estimate from it was seen, along with two side checks that do not replace it:
  (a) without BAC, whose GDELT counts are zero for five whole weeks in 2020-21, a gap in
  the source; (b) without stocks whose median daily article count is under 10, where one or
  two articles can switch the state.
- 2026-12-27 22:37 GMT: detector states in the pooled test, a robustness check. Written before any
  detector state was computed for the other 47 stocks and before any pooled estimate with
  one. Known when writing: the final pooled result with the news-volume state and its
  checks, and the single-stock detector results for eight stocks, where the share of active
  days runs from 0% to 69%.
  (a) State: the one-sided 2-of-3 vote of Kalman, Granger and Bai-Perron (`news_state_rt`),
  with the settings already in `pipeline/detectors.py`. Same model, contrasts, bootstrap and
  100-date minimum as above. All 55 stocks stay in, whatever their share of active days.
  (b) Sample: only days on which both the detector state and the news-volume state are
  defined. The news-volume state is run again on exactly these days, so that a difference
  comes from the state and not from the shorter sample.
  (c) Also reported: each detector alone (one-sided), and the full-sample vote. The
  full-sample vote is descriptive: it uses later days and picks days with a strong
  return-tone link, so it cannot test H4.
  (d) Reading: the check agrees with the main result if H1, H4 bull and H4 bear are not
  supported. H2 is read next to the active minus dormant difference within bear markets.
  A disagreement is reported as one. The main rule does not change either way.
