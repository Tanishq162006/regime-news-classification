# Does unusual news change beta? The 55-stock result

**Short answer: no, not the next day.** Beta is higher in bear markets, but that is true with or without news.

This is the final run, from 25 December 2026. It covers all 55 stocks, 2,187 trading days from 2017 to 2025 and 120,238
stock-days. The rules are in [`POOLED_TEST_RULE.md`](POOLED_TEST_RULE.md), and no stock was dropped along the way.

| Test | Difference | 95% interval | t | q | By the rule |
|---|---|---|---|---|---|
| H1: beta, bull active − bull dormant | +0.002 | −0.029 to +0.034 | 0.15 | 0.974 | not supported |
| H2: beta, bear active − bull active | +0.097 | +0.044 to +0.150 | 3.58 | 0.009 | **supported** |
| H4 bull: news slope, active − dormant | +0.031% | +0.006% to +0.057% | 2.39 | 0.060 | not supported |
| H4 bear: news slope, active − dormant | −0.008% | −0.073% to +0.058% | −0.23 | 0.974 | not supported |

"Active" means the stock had unusually many articles the day before, and "dormant" means it didn't. The news slope is the extra daily
return that goes with a one standard deviation surprise in news tone. H3, about interest rates, couldn't be tested because there were only
9 rate changes in bear markets.

## H2 passes, but not because of news

H2 compares active days in bear markets with active days in bull markets. Beta is higher in bear markets, so it passes. But if news were the reason,
quiet days shouldn't show the same rise, and they do:

| Beta relative to bull dormant | Shift | t |
|---|---|---|
| bull active | +0.002 | 0.15 |
| bear active | +0.100 | 4.38 |
| bear dormant | +0.115 | 3.94 |

Inside bear markets, active and quiet days are about the same: -0.015, with a 95% range of -0.070 to +0.040. We added this
comparison after seeing the result.

## The first 35 stocks

We also ran the test once while the last 20 stocks were still downloading, and said beforehand that we would report both runs. At that point H1 was +0.006
(q 0.863), H2 +0.075 (q 0.276), H4 bull +0.027% (q 0.276) and H4 bear -0.016% (q 0.863).

## Does it hold up?

Mostly. H1 and the bear-market half of H4 are not significant in any of these checks. H2 is always positive but not always significant. The first two
checks were planned before the final run and the rest came after. Run them with `python scripts/pooled_checks.py`.

| Check | H2 | H4 bull |
|---|---|---|
| Without BAC (gap in GDELT counts, 2020-21) | +0.102, q 0.004 | +0.03%, q 0.082 |
| Without the 14 stocks under 10 articles a day | +0.054, q 0.168 | +0.04%, q 0.072 |
| Without 15 Feb-30 Apr 2020 | +0.072, q 0.056 | +0.03%, q 0.066 |
| Without 2020 | +0.095, q 0.002 | +0.03%, q 0.088 |
| Without 2022 | +0.083, q 0.080 | +0.04%, q 0.032 |
| 9 settings (cut-off 70/80/90%, window 60/120/250) | positive in 9, q < 0.05 in 5 | positive in 9, q < 0.05 in 0 |
| Leaving out one sector at a time | positive in 11, q < 0.05 in 9 | positive in 11, q < 0.05 in 3 |

Two more things are worth knowing:

- **Earnings days explain the H4 hint.** Without them, H4 bull drops from +0.031% to +0.015% (q 0.50). H1 and H2 don't change.
- **Same-day news gives a different answer.** If "active" is based on today's news, H1, H2 and H4 bull all pass (q 0.034,
  0.034 and 0.002). We only describe that version, because a big move creates its own headlines.

Running the same regression in statsmodels gives the same estimates and standard errors to 11 digits.

## What if the detectors choose the active days?

Kalman, Granger and Bai-Perron offer another way to define "active". We wrote down how to read this check before running it on 27 December.
Every row uses the same 94,502 stock-days, starting on 22 January 2019. Run it with `python scripts/pooled_detectors.py`.

| News state | Days active | H1 | H2 | H4 bull | H4 bear |
|---|---|---|---|---|---|
| News volume (main rule) | 21% | −0.005, q 0.962 | +0.108, q 0.009 | +0.029%, q 0.190 | −0.007%, q 0.962 |
| 2-of-3 vote, one-sided | 12% | +0.066, q 0.126 | +0.013, q 0.948 | −0.011%, q 0.946 | −0.004%, q 0.948 |
| Kalman alone, one-sided | 17% | +0.101, q 0.083 | +0.023, q 0.845 | −0.016%, q 0.845 | +0.004%, q 0.930 |
| Granger alone, one-sided | 6% | +0.053, q 0.400 | +0.149, q 0.057 | +0.022%, q 0.495 | −0.042%, q 0.495 |
| Bai-Perron alone, one-sided | 21% | **+0.092, q 0.009** | −0.005, q 0.948 | −0.030%, q 0.206 | +0.011%, q 0.948 |
| 2-of-3 vote, full sample (descriptive) | 24% | +0.182, q 0.004 | +0.013, q 0.678 | +0.096%, q 0.024 | +0.152%, q 0.004 |

**The vote agrees with the main result:** H1 and H4 are not supported. It is less precise, though. The range for H1 is +0.011 to +0.121,
so it doesn't confirm that the effect is close to zero.

**Bai-Perron on its own disagrees.** We don't think it is picking up news. Its active periods last 202 trading days on
average, and unusual news is just as common outside the detectors' active periods as inside them (21% of days). Letting each stock's beta change every year only brings
the estimate down to +0.081 (q 0.024). We've left it as an open question.

The last row uses information from later days, so it can't be used to test H4. It shows how easy it would be to get
"significant" results that way.

## Which stocks change in bear markets?

Mostly the calm ones. We looked at this after seeing the main result, using `python scripts/regime_by_sector.py`.

- Of the 34 stocks with a beta below 1 on quiet bull-market days, 33 have a higher beta on quiet bear-market days. Of the other 21, only 7 do.
- The rise is largest in utilities (+0.48), real estate (+0.28) and consumer staples (+0.22). In the other eight sectors it is between -0.04 and
  +0.13.
- Without utilities and real estate, the average rise drops from +0.115 to +0.053 (t 2.5), and H2 to +0.041 (t 1.6).
- Without the crash of March-May 2020, only 54 days, the rise is +0.029 (t 1.5) and H2 is +0.055 (t 2.0). Without the whole of 2020 they are +0.067 (t 3.3)
  and +0.095 (t 3.8).
- News makes no difference here either. H1 is close to zero for low, middle and high-beta stocks (+0.027, -0.010, -0.011).

We then tested the pattern on earlier years: [`LOW_BETA_RESULTS.md`](LOW_BETA_RESULTS.md).
