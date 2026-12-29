# Do low-beta stocks move closer to the market in bear markets?

**Short answer: they did in two crashes, 2008-09 and spring 2020. It isn't a general rule.**

We noticed the pattern in the 2017-2025 data after running the main test. Data that suggests an idea can't also prove it, so we
wrote down one test ([`LOW_BETA_RULE.md`](LOW_BETA_RULE.md)) and ran it on 2000-2016, years we hadn't used.

The number to watch is k1. If it is negative, betas move towards 1 in bear markets: low ones rise and high ones fall.

## The test

**It passed.** On 2000-2016, k1 is -0.266 (standard error 0.078, p = 0.016). In a bear market, a stock with a beta of 0.5 gains about 0.19, and one with a
beta of 1.5 loses about 0.08.

But it leans heavily on two crashes:

| Sample | k1 | p |
|---|---|---|
| 2000-2016 (the test) | -0.266 | 0.016 |
| without the 2008-09 bear market | +0.001 | 0.988 |
| without Utilities and Real Estate | -0.290 | 0.020 |
| market factor only (no SMB, HML, MOM) | -0.093 | 0.349 |
| 2000-2009 alone | -0.388 | 0.007 |
| 2010-2016 alone | **+0.110** | 0.021 |
| 2017-2025 (where the pattern was found) | -0.386 | 0.039 |
| without the 2020 bear market | -0.066 | 0.487 |
| without Utilities and Real Estate | -0.241 | 0.076 |
| market factor only | -0.349 | 0.008 |

Looking at each bear market on its own, the pattern is clear in 2008-09 (-0.54) and March-May 2020 (-0.66), weak in 2002-03 (-0.18) and 2022-23 (-0.17), and
missing or reversed in the other five.

Run it with `python scripts/low_beta_test.py`. `python scripts/low_beta_checks.py` runs the extra rows, which we added afterwards. Statsmodels
gives the same estimate and standard error for the test.

## Does the definition of a bear market matter?

Yes, a lot. We tried 11 definitions, again writing them down first. "Fall" is the drop that starts a bear market and "rise" is the
recovery that ends it. The p-value is in brackets. Run it with `python scripts/bear_definitions.py`.

| Definition | 2000-2016: k1 (p) | without 2008-09 | 2017-2025: k1 (p) | without 2020 |
|---|---|---|---|---|
| fall 10%, rise 15% | +0.01 (0.897) | +0.17 (0.003) | -0.24 (0.152) | +0.06 (0.492) |
| fall 10%, rise 20% | +0.06 (0.436) | +0.19 (0.001) | -0.27 (0.105) | +0.01 (0.929) |
| fall 10%, rise 25% | +0.16 (0.042) | +0.28 (0.001) | -0.26 (0.112) | +0.01 (0.850) |
| fall 15%, rise 15% | -0.27 (0.018) | -0.01 (0.932) | -0.39 (0.069) | -0.05 (0.589) |
| **fall 15%, rise 20% (main)** | -0.27 (0.016) | -0.01 (0.905) | -0.39 (0.039) | -0.10 (0.248) |
| fall 15%, rise 25% | -0.23 (0.036) | +0.04 (0.550) | -0.38 (0.040) | -0.09 (0.260) |
| fall 20%, rise 15% | -0.39 (0.003) | -0.14 (0.152) | -0.52 (95 days, not tested) | not tested |
| fall 20%, rise 20% | -0.40 (0.002) | -0.15 (0.118) | -0.48 (0.002) | -0.26 (0.006) |
| fall 20%, rise 25% | -0.35 (0.008) | -0.07 (0.516) | -0.48 (0.002) | -0.26 (0.006) |
| main, no 200-day average condition | -0.18 (0.103) | +0.03 (0.704) | -0.36 (0.059) | -0.10 (0.248) |
| below the 200-day average | -0.09 (0.324) | +0.08 (0.093) | -0.31 (0.098) | +0.01 (0.948) |

What we take from this:

- **2000-2016 does not meet the standard we set.** The pattern is significant under 6 of the 11 definitions, and k1 is positive under all three
  that count a 10% fall as a bear market.
- **2017-2025 falls short too.** k1 is negative in all 10 definitions we could test, but significant in only 4. We hadn't decided how to label a period with
  an untestable definition, so we don't give it one.
- **It takes a deep fall.** The effect is strongest when a bear market needs a 20% drop.
- **The two crashes do most of the work.** Without them, none of the 11 definitions is significant in 2000-2016, and 2 of 10 are in 2017-2025. In those two, the
  2022-23 bear market shows the pattern as well.

**The main news result doesn't depend on any of this.** H1 is not significant under any of the 11 definitions (lowest q 0.206). H2 passes in 8 of the 10 where it can be
tested, but not when a bear market needs a 20% fall. The bull-market half of H4 passes in 7 of 11, and in none once earnings days are left out (lowest q 0.208, a check
added afterwards).
