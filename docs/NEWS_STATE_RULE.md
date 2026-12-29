# News-state rule

Written 2026-12-24 14:20 GMT, before the rule was coded or run on any stock.
It replaces the detector ensemble as the main definition. Known when writing:
the detector-based results for AAPL and JPM. Not known: any result, active share
or bucket count under this rule.

## Main rule

1. **Attention.** For each trading day, the stock's share of all GDELT articles:
   articles about the stock / all articles monitored. Weekend and holiday
   articles count towards the next trading day, in both numerator and
   denominator, so Mondays are not high by construction and growth in GDELT's
   coverage cancels out.
2. **Abnormal.** Attention on day s is abnormal if it is above the 80th
   percentile of the stock's own previous 60 trading days (s-60 to s-1).
3. **State.** Day t is **news-active** if attention on day t-1 was abnormal, and
   **news-dormant** otherwise. The state is known before day t's return.
4. **Eligible days.** Attention observed on day t-1 and on at least 40 of the 60
   days before it. Other days are dropped, not called dormant.
5. No smoothing, and no use of returns or sentiment.

Why the previous day: a large price move creates news the same day. A state based
on day t's own volume would select days by the size of their return, which can
raise the estimated beta by itself.

Why 80% and 60 days: a round top-fifth cut that leaves enough days in both
states, and about one quarter, so each window spans one earnings season.

## Regression

Unchanged: four buckets (bull/bear x active/dormant), HAC errors with 5 lags,
Romano-Wolf q-values, at least 100 days per bucket and 10 events per event
coefficient. News regressor: `sent_innov`.

## Tests

| Hypothesis | Contrast | Expected |
|---|---|---|
| H1 | beta_mkt, bull-active minus bull-dormant | positive |
| H2 | beta_mkt, bear-active minus bull-active | positive |
| H3 | theta_FOMC, bear-active minus bear-dormant | tested only if both have 10 rate moves |
| H4 | theta_news, bull-active minus bull-dormant (and the same in bear) | positive |

Supported: expected sign and within-family q < 0.05. The q-value across all of
the stock's tests is reported next to it.

## Reported whatever the result

- **Same-day version:** as above, but day t's own attention. Descriptive only.
- **Robustness grid (for the paper):** cut-offs 70% and 90%; windows of 120 and
  250 days; the old detector states.

The main rule does not change because of what these show. Any later change is
added below with its date and reason.

## Changes

- 2026-12-24 15:24 GMT: the bootstrap behind the q-values now imposes the null of each
  contrast. Without it, q-values were far too small when one or two days carry a
  coefficient. Found on a Disney earnings contrast that is not one of H1-H4
  (t = 1.9, p = 0.002; 0.2 with the null imposed). Decided before looking at its
  effect on H1-H4, with results for six stocks already seen. The news-state rule, the contrasts and the
  thresholds are unchanged.
- 2026-12-24 16:00 GMT: earnings days with a surprise above 100% of expected EPS
  (|SUE| > 1) are left out of every regression, because the formula explodes when
  expected EPS is near zero (Nike 2020-06-26: -12.9). The day still counts when the
  news state is computed. In the first eight stocks this is five days: NFLX 2020-01-22;
  DIS 2020-08-05, 2021-02-12, 2021-05-14; NKE 2020-06-26. Decided after
  seeing H1-H4 for all eight stocks; for NKE, also after seeing that dropping the day
  leaves H1 and H4 not significant.
