# Does beta stay higher after earnings?

**Short answer: we found no sign of it.** In the five trading days after an earnings report, beta is slightly lower than usual, not higher.

| | Beta shift | 95% interval | q |
|---|---|---|---|
| E0: earnings day | +0.093 | -0.097 to +0.283 | 0.342 |
| **E1: days 1 to 5** | -0.042 | -0.083 to -0.002 | 0.105 |

We wrote the test down first ([`EARNINGS_RULE.md`](EARNINGS_RULE.md)) and ran it on all 55 stocks on 30 December 2026, with
`python scripts/after_earnings.py`.

## How to read it

The earnings day itself points to a higher beta, but the range is too wide to be sure. That limits what we can say: if we can't
pin down a rise on the day, we can't rule out that a little of it carries over. We agreed on that caveat before running the test.

We also wouldn't read much into the minus sign. Beta is lower two to five days *before* earnings too (-0.027 to -0.077), so it doesn't look like something
earnings cause.

## Other cuts of the data

These describe the result and are not tests of their own:

- Day 1 alone: -0.031 (-0.116 to +0.055). Days 2 to 5: -0.046 (-0.091 to -0.002).
- The day before earnings: +0.090 (t 2.0). That is one of 16 single days we looked at, and it isn't significant once we allow for that (q 0.62).
- Without 2020, days 1 to 5: -0.021. With extreme earnings surprises kept in: -0.042.
- With more years, leaving out the news terms, days 1 to 5: -0.045 for 2010-2016 and -0.048 for 2010-2025 (-0.087 to -0.009, q 0.054).
- The earnings day over 2010-2025: +0.120 (-0.035 to +0.274).

## Checks

Statsmodels, with the days counted separately, gives the same estimates and standard errors. In all 55 stocks the biggest average move
falls on the earnings day, about 4.4 times a normal day, so the dates line up.
