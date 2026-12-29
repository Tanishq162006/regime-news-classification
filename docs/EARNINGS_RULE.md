# After-earnings test: rule

Written 2026-12-29 20:25 GMT, before any beta on or after earnings days was estimated. Known when writing: the pooled results,
including that beta is higher on days with unusual same-day news also when earnings days are left out, and what we
expected: a higher beta on earnings days that returns to normal two to five days later.

**Question.** Is a stock's beta still higher in the five trading days after an earnings announcement?

**Days.** Day 0 is the first trading day whose return can react (the next day for announcements at or after 16:00 New
York time), as in the pooled test. Days 1 to 5 are the next five trading days, counted on the market calendar.

**Sample.** The 55 stocks and the days of the pooled test, 2017-2025. Days with an earnings surprise above 100% stay out, as there;
the days after them stay in.

**Regression.** The pooled regression with four more common terms: an intercept and a beta shift on day 0, and an
intercept and a beta shift on days 1 to 5. All other days are the comparison. Same errors (Driscoll-Kraay, 5
lags) and same bootstrap (null imposed, 10-day blocks, 1,000 draws). q is adjusted over the two tests below.

**Tests.**
- E0: beta is higher on day 0.
- E1: beta is higher on days 1 to 5. **This is the question.**

**Reading of E1.**
- Positive with q < 0.05: beta stays higher after earnings, and the next-day result for news needs that qualification.
- Otherwise: no lasting rise detected. If the upper end of the 95% interval is above half of the day-0 estimate, or day 0 is
  itself not significant, the paper must also say that the test cannot rule out a partial rise.

**Described, not tested.** Each day from -5 to 10 separately; day 1 and days 2 to 5 separately; extreme surprises kept; without
2020; the same model without the news terms for 2017-2025, for 2010-2016 (years with earnings dates but no news data), and for both together.

All results are reported whatever they show.

## Changes

- 2026-12-30, after the run: reworded how the prior expectation is described. The test, the terms and the reading are unchanged.
