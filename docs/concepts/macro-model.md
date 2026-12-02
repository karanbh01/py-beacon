---
title: Macro model
description: "A name's and the fund's sensitivity to rates, the yield curve, inflation, credit, oil, the dollar and gold, beyond the market, on weekly returns."
---

# Macro model

The macro model describes a portfolio by how it moves with the economy's
market-traded prices: interest rates, the yield curve, inflation
expectations, credit spreads, oil, the dollar and gold, beyond the market.
It is a third model, beside the [factor risk model](risk-analysis.md#factors)
and the [thematic model](risk-analysis.md#the-thematic-model), and does not
add up with either.

A name's macro betas come from regressing its weekly return over the
risk-free rate on the market's weekly return and every macro factor's weekly
figure together, over a window before each rebalance, and are shrunk toward
its sector's. The fund's come from the same regression of its own weekly
returns over the whole run, and are never shrunk.

## The factors

Each factor is read from a market-traded series, not an economic release,
so it is daily, never revised and known on the day it is dated. The
defaults:

| Factor | Series | Measured as |
| --- | --- | --- |
| `rates` | `US10Y`, the 10-year Treasury yield | its change |
| `curve` | `US10Y` less `US2Y`, the 10-year yield less the 2-year | its change |
| `inflation` | `US10YBE`, the 10-year breakeven inflation rate | its change |
| `credit` | `USHYOAS`, the high-yield option-adjusted spread | its change |
| `oil` | `WTI`, West Texas Intermediate crude | its return |
| `dollar` | `USDTWI`, the trade-weighted dollar | its return |
| `gold` | `XAUUSD`, gold in dollars | its return |

A factor is measured in one of three ways:

- `change`: the daily change in its series' close, in the series' own
  units. Yields and spreads are given in percent, so a change is in
  percentage points: a yield going from 4.10 to 4.25 is a change of 0.15.
- `spread_change`: the daily change in the first series' close less the
  second's, on the days both have one.
- `return`: the series' daily return, its close over the close before,
  less 1.

**The data.** Each series is a market-data identifier in the run's data,
read as an FX pair is: its `CLOSE`, a row a day, in the same long-form
market data as the names' prices (`IDENTIFIER`, `DATE`, `CLOSE`). The
identifiers are a setting, so any series the data holds can stand in for a
default, such as Brent for WTI. A factor whose series the data does not
have is left out, with a warning in the log; a spread needs both of its
series. When the data has none of them, the macro statistics are
unavailable, with the reason `no_macro`.

## Weekly returns

The model is fitted on weekly returns, which allow for the series closing
at different times of day, and in different markets, from the names.

**A week** ends on a Friday, or on its last session of the run when the
Friday is not one, and is dated by that session.

**A weekly figure is the sum of the week's daily figures**, for every
series: the fund's return, each name's, each name's contribution to the
fund's return, the market's and each factor's. A weekly return is therefore
the week's daily returns added up, not compounded; a weekly change in a
yield or a spread is its daily changes added up, which is exactly its
change from the week before's close. Summing keeps every weekly figure a
straight sum of daily ones, so the names' weekly contributions add up to
the fund's weekly return exactly, which the
[beta attribution](attribution.md#beta-attribution) needs. A figure on a
day the run did not trade, such as a Saturday, counts in the week ending
after it.

**Point in time.** A week's figure reads only closes dated up to its last
day, so data that arrives later never changes it, and nothing after the
run's last day is read. A series is blank before the week of its first
figure and after the week of its last, and 0 in a week between with none.

**The market** is the thematic model's: each day, the return of the factor
model's universe (the index's names), each name weighted by its market cap
at the close before. The fund's and each name's returns are taken over the
risk-free rate, each day's less the daily rate, before they are summed.

## A name's macro betas

At each rebalance, a name's weekly returns over the risk-free rate are
regressed with an intercept on the market's and every factor's weekly
figure together, over the `weeks` weeks before it (104, two years, unless
set), the last week ending on or before the rebalance. A rebalance without
that many weeks of the name's returns before it is left out.

**Shrinkage.** A single name's betas are noisy, so each is shrunk toward
its sector's average, as the factor and theme betas are
([risk analysis](risk-analysis.md#a-names-betas-shrunk-toward-its-sectors)):
the market's included, each on its own, the intercept not. Its peers are
the names of the factor model's universe that day in its sector, each
regressed on the same weekly series over the same weeks. The `betas`
options' `shrinkage` turns it off.

**In a name's profile**, `macro_betas` has a row a rebalance:

| Column | What it is |
| --- | --- |
| `beta/<x>` | The beta to `market` or a factor, shrunk; the name's own with shrinkage off |
| `own/<x>` | The name's own beta |
| `sector/<x>` | The average it was shrunk toward |
| `shrink/<x>` | The weight on the average, from 0 to 1 |
| `t_stat/<x>` | The own beta's t-statistic |
| `r_squared` | The regression's R-squared |
| `observations` | The weeks it was fitted on |

They are labelled by the factor, as "Rates beta", "Rates beta (own)",
"Rates beta, sector average" and "Rates shrink weight". With shrinkage off
the `own/`, `sector/` and `shrink/` columns are not there. The part's
`attrs["window"]` is the window in weeks and `attrs["labels"]` each
factor's label.

**In the instrument table**, `macro_beta/<x>` gives each name's shrunk
betas at the last rebalance in the window, a column for the market and each
factor, labelled "Market beta", "Rates beta", and so on.
`instrument.table(columns=["macro_beta"])` gives them all,
`columns=["macro_beta/oil"]` one.

## The fund's macro betas

The `macro_betas` statistic regresses the fund's weekly returns over the
risk-free rate on the market's and every factor's weekly figure over the
whole run: a row for the intercept (`alpha`, weekly), the market and each
factor, each with its coefficient, standard error and t-statistic. Its
summary gives the R-squared, the weeks fitted on (`observations`) and each
factor's label (`labels`). The fund's betas are never shrunk. It needs 20
weeks of fund and factor returns, and does not roll: its rolling windows
would be in weeks, where every other rolling figure's are in days.

## Where the fund's macro betas came from

`macro_beta_attribution` splits the fund's macro betas by name and group,
as the other [beta attributions](attribution.md#beta-attribution) do, with
columns `fund/measured/<x>`, `fund/forecast/<x>` and, against the tracked
comparator, `active/measured/<x>` and `active/forecast/<x>`.

- **Measured.** Each name's daily contribution to the fund's return, its
  weight at the close before times its return, is summed into the same
  weeks and regressed on the same weekly series, over the same weeks and
  with the same intercept, as the fund's return. `other` is the fund's
  weekly return less its names'. The names and `other` add up to the fund's
  macro betas exactly. Over a window, the weeks are those ending from
  `start` to `end`.
- **Forecast.** At the last rebalance in the window, each name's weight
  times its macro betas, shrunk as its profile's are. This is the one beta
  attribution whose forecast comes from a regression of the names' own
  returns, so its `market` column is each name's shrunk beta to the market
  rather than blank.

Its summary gives the weeks (`weeks`) in place of the days, and each
factor's label.

## Settings

The `macro` options section (labelled Macro model) holds the factors and
the window:

- `factors`: each factor's name, the identifiers of its series and its
  measure. Give them as a mapping of name to `(identifiers, measure)`, or as
  a list of `[name, identifiers, measure]`; a single identifier can be given
  on its own. A name cannot be `market` or `alpha`, and a `spread_change`
  needs two identifiers.
- `weeks`: the weeks before each rebalance a name's betas are fitted over,
  at least 20; 104 by default.

<!-- not run: the sample dataset has no macro series -->
```python
from beacon.analysis.reports.options import AnalysisOptions
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk.macro_settings import MacroSettings

options = AnalysisOptions(macro=MacroSettings(
    factors={"rates": ("US10Y", "change"), "oil": ("BRENT", "return")},
    weeks=52))
result = backtest.run(definition, analysis=AnalysisRequest(options=options))

result.analytics.portfolio.risk.macro_betas()
result.analytics.portfolio.attribution.macro_beta_attribution(of="active")
result.analytics.instrument.profile("AAPL").macro_betas
```

In the API's analysis options:

```json
{"macro": {"factors": {"rates": [["US10Y"], "change"],
                       "oil": [["BRENT"], "return"]},
           "weeks": 52}}
```

`beacon.analysis.risk.macro_returns.MacroReturns` gives the weekly series
themselves: `macro_returns()` a row a week, the market's then each
factor's, `name_returns()` and `fund_returns()` the weekly returns over the
risk-free rate, and `weekly(daily)` any daily figures summed into the same
weeks.

## When it is unavailable

Each macro statistic and the profile part need the data store the run was
made from, which the series are read from (`no_data_store`), and the data
to have at least one factor's series (`no_macro`). The fund's betas and the
attribution need 20 weeks of returns, and a name's betas a rebalance with
the window's weeks before it (`too_short`).
