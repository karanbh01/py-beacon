---
title: Risk analysis
description: "A run's factor exposures, value at risk, expected risk at each rebalance, concentration and liquidity."
---

# Risk analysis

The [risk model](risk-model.md) page covers `beacon.risk`, the library that
estimates how assets move together from a returns panel. This page covers
`beacon.analysis.risk`, which applies it to a finished run: what the
portfolio was exposed to, how much it could lose, where its risk came from,
how concentrated and how liquid it was. A [backtest](backtest.md) result
gives its figures as statistics, a method each, on
`result.analytics.portfolio.risk`: `value_at_risk()`, `expected_risk()`,
`risk_contributions()`, `herfindahl()`, `days_to_sell()` and the rest. This
page builds the classes beneath them from the run's data, which shows each
part in full and takes other choices.

```python
import logging

from beacon.analysis.risk.analytics import RiskAnalytics
from beacon.backtest import Backtest
from beacon.index.constructor import IndexDefinition
from beacon.index.methodology import MarketCapWeighted
from beacon.testing import dataset

logging.getLogger("beacon").setLevel(logging.ERROR)  # keep the output short

definition = IndexDefinition(
    index_id="SAMPLE", index_name="Sample Market-Cap Index",
    base_date="2023-01-03", base_value=1000.0, currency="USD",
    eligibility_rules=[], weighting_scheme=MarketCapWeighted(),
    rebalancing_frequency="QUARTERLY", calendar="XNYS",
    universe_identifiers=["AAA", "BBB", "CCC", "DDD", "EEE"],
)
backtest = Backtest(initial_capital=1_000_000.0, transaction_cost_bps=5.0,
                    data_provider=dataset.data_fetcher())
result = backtest.run(definition, start="2023-01-03", end="2024-12-31")
risk = RiskAnalytics(result.analytics.run_data, dataset.data_fetcher())
```

`RiskAnalytics(run, source)` reads the run's data and the data source the run
read. It has five parts, each worked out the first time it is read and kept:

| Part | Class | Answers |
| --- | --- | --- |
| `risk.factors` | `FactorAnalytics` | What the portfolio was exposed to, and what the factors earned |
| `risk.loss` | `RiskOfLoss` | Value at risk, expected shortfall and stress windows |
| `risk.over_time` | `RiskOverTime` | Expected risk at each rebalance, and where it came from |
| `risk.concentration` | `ConcentrationAnalytics` | Concentration by weight, by risk and by outcome |
| `risk.liquidity` | `LiquidityAnalytics` | How fast the portfolio could be sold |

The factors and traded values are measured from that data source, so the
statistics on `result.analytics.portfolio.risk` that read them need a result
that kept the source it was run on.

## Factors

A factor is a standardised score for each name. Unless the run's analysis
names its own (`factors=` on `beacon.analysis.request.AnalysisRequest`,
passed as `analysis=` to `Backtest.run`), the factors are
`beacon.strategy.default_factors()`:

| Factor | Score | A higher score means |
| --- | --- | --- |
| `size` | The log of the market cap, negated | A smaller company |
| `value` | Book to price: one over the price-to-book ratio | A cheaper company |
| `momentum` | The return over the last 252 trading days, leaving out the last 21 | A stronger trend |
| `growth` | The growth over a year of earnings per share and of revenue, averaged | Faster growth |
| `quality` | Return on equity, and debt to equity, negated, averaged | A more profitable, less indebted company |

Momentum needs at least 115 days of returns in its window, or the name has no
score. Growth reads the `eps` and `revenue` fundamentals: each is the value
known on the day over the value known a year before, less 1, as the style box
measures growth (`Growth`), and none when the earlier value was zero or
negative. Quality's return on equity is the `roe` fundamental where a name
has one, else its P/B over its P/E, which is its earnings over its book value
(`ReturnOnEquity`); its debt to equity is the `debt_to_equity` fundamental. A
name missing one part is scored on the other. The sample dataset has none of
these fundamentals and no price-to-book ratios, so its `value`, `growth` and
`quality` exposures are all 0.

**Standardising.** At each rebalance, each factor's values are centred on the
universe's mean weighted by market cap, then divided by the standard
deviation of the centred values across the universe and capped at 3 either
side. The universe is the index's names that day. Centring on the
cap-weighted mean means a portfolio holding the universe by market cap has
no exposure to any factor, so an exposure reads as a tilt against the
market; the sample's market-cap fund has exposures of 0 throughout.
A name held outside the universe is scored on the universe's figures, a
name with no value scores 0, and with fewer than two values in the universe
every name scores 0.

A `Factor` can instead centre on the equally weighted mean
(`centre="equal"`), or within groups (`centre_by="sector"`). A group of
fewer than 5 names is centred on the group one level up, and so on to the
whole universe; `fallbacks(date)` lists which groups fell back and to what.

```python
factors = risk.factors
day = factors.dates[-1]          # the run's rebalances, a list

factors.exposures(day)           # names by factors, at that rebalance
factors.caps(day)                # the market caps the centring used
factors.holdings_exposures()     # the fund's exposure at each rebalance
factors.active_exposures()       # the fund's less the index's
```

**Holdings-based exposures** are the weights times the names' exposures,
from the weights at the close of each rebalance (or each day with
`daily=True`, on the last rebalance's exposures). Cash and names without
exposures add nothing. `holdings_exposures` takes `"fund"`, `"index"` or
`"benchmark"`; `active_exposures(against="index")` is the fund's less a
comparator's.

**Factor returns** are estimated each day from the day after the first
rebalance, by a cross-sectional regression of the universe's returns on
their exposures at the last rebalance before the day, with a market
intercept, each name weighted by its market cap:

    r_i = f_market + Σ_k z_ik f_k + e_i

So a factor's return is what one unit of exposure earned that day with the
other factors held fixed. A day with no more names priced than there are
unknowns (the market and each factor) is left out; a factor none of them is
exposed to, such as one the data has no values for, is not counted, and
earns 0. A factor naming its own series (`returns=` on
`Factor`, a vendor's factor index, say) takes that series' daily change
instead.

**Returns-based betas** regress a portfolio's daily returns on the factor
returns, the market's included, by ordinary least squares with an
intercept. The fund and the comparators are taken in excess of the
risk-free rate; `"active"` (the fund's return less the index's) is not. At
least 20 common days are needed.

```python
factors.factor_returns()           # a row a day, the market's first
fit = factors.regression()         # "fund", a comparator such as "index", or "active"
fit.betas, fit.r_squared, fit.alpha_a_year
factors.rolling_betas(window=126)  # each beta over the trailing 126 days
```

`regression` returns a `FactorRegression`: `coefficients` gives each
factor's (and the intercept's, `alpha`) coefficient, standard error and
t-statistic; `alpha_a_year` is the daily intercept times the days in a year.
`rolling_betas` defaults to a 252-day window, a row for each window's last
day.

## The thematic model

The thematic model describes a portfolio by its themes, such as AI or clean
energy. Its factors are the market and each theme; a name's exposure to a
theme is its score on it, from its holdings, and its betas come from
regressing its returns on the market's and the themes'. It sits beside the
factor risk model, never inside it: themes are not in the factor returns'
cross-section, the covariance, the factor list or what the factor work is
kept under. Its settings are the `theme` options section. Each name's score on a
theme, the share of its business in it from 0 to 1, comes from the `themes`
features dataset (see the theme box in [portfolio](portfolio.md)).

**Theme returns** (`beacon.analysis.risk.theme_returns.ThemeReturns`) are
measured each day as a basket's return less the market's:

- The basket holds the index's names by default, the universe the factor
  returns are estimated over. Each is weighted by its market cap at the close
  before times its score on the theme in force, so a name with no score
  weighs nothing. The `theme` options' `basket` setting widens it to every
  name the data scores on one of the themes (`scored`), whose returns are
  measured from the data as the run's are.
- The market's return is the cap-weighted return of the factor model's
  universe, on the same caps.

Every name is in its theme's basket, including one whose beta is being
fitted, so every name's beta is to the same theme return. A theme whose
basket has no weight on a day earns 0 that day. A day after a rebalance
takes the universe and the scores at the last rebalance before it, as the
factor returns take their exposures. A day before the run's first rebalance
takes the universe at the first rebalance and the scores in force the day
before, read point in time from the data, so a window of betas can reach
back before the run. A score counts for the run's `max_theme_score_age_days`
after its date (730 unless set), as in the theme box, and a name scores 0 on
the theme after that until a newer score. Theme returns need the data store, and a stored run
keeps them beside its factor work, keyed by the themes, the basket and the
universe.

```python
from beacon.analysis.performance.themes import ThemeSettings
from beacon.analysis.risk.theme_returns import ThemeReturns

themes = ThemeReturns(risk.factors, ThemeSettings())
themes.theme_returns()   # a row a day: the market, then each theme by code
```

The sample dataset scores no name on a theme, so its themes earn 0 each day.

**Theme exposures.** The `theme_exposures` statistic gives each portfolio's
weighted average score on each theme at each rebalance: its weights at the
close that day times its names' scores, a name with no score counting 0 and
cash adding nothing. It has a column for the fund, the index, the benchmark
and the active exposure (the fund's less the index's) of each theme,
`fund/ai`, `index/ai`, `benchmark/ai`, `active/ai` and so on, named by the
theme's code as a factor's columns are by its name, as fractions; its summary
gives each theme's label by its code (`labels`). The benchmark's are blank
for a run without one.
`factor_exposures` likewise gives the index's and the benchmark's exposures
beside the fund's and the active ones, and so does `macro_exposures`, the
[macro model's](macro-model.md#the-portfolios-macro-exposures), from each
name's macro betas.

**A name's theme betas.** A name's profile gives its scores at each
rebalance (`theme_exposures`) and its betas to the themes
(`theme_betas`): its daily returns over the risk-free rate regressed on the
market's return and every theme's return together, with no style factors,
over the same rolling window as its `factor_betas`, each beta with its
t-statistic, the R-squared and the days fitted on. Their columns are named by
the theme's code (`exposure/ai`, `beta/ai`, `t_stat/ai`) and labelled with
its label ("AI", "AI beta", "AI t-statistic"). Each beta is shrunk toward
its sector's, as the next section says. A pure play's beta to its
theme is near 1. An unthemed name's is near 0, a little below it when the
theme's names are a large share of the market's cap, since the market's
return holds some of the theme's.

**The fund's theme betas.** The `theme_betas` statistic fits the same
thematic model to the fund: its daily returns over the risk-free rate
regressed on the market's return and every theme's return together, with no
style factors, over the whole run. It has a row for the intercept (`alpha`),
the market and each theme by its code, each with its coefficient, standard
error and t-statistic, and its summary gives the R-squared, the days fitted
on and each theme's label by its code. Like `factor_betas` it rolls:
`result.analytics.portfolio.risk.theme_betas(rolling=126)` has a row a day,
the market's and each theme's beta over the 126 days to it. It is
unavailable, as the theme exposures are, when the run has no theme scores,
as with the sample dataset, and without the data store.

### The thematic model's risk forecast

The thematic model forecasts risk on its own, beside the factor risk
model's [expected risk](#expected-risk-over-time). The two are two views of
the same portfolio from different factors: their figures do not add up, and
neither is a part of the other. Read the factor model's for the styles,
countries and sectors, and this one for the market and the themes.

**Estimation.** At each rebalance, over the sessions of theme returns before
it, never including it:

- `F` is the covariance of the daily market and theme returns, annualised.
- `B` holds each name's betas to them: its daily returns regressed on the
  market's and every theme's with an intercept over the same sessions, shrunk
  toward its sector's as the next section describes (its peers the factor
  model's universe that day), or its own when the `betas` options turn
  shrinkage off.
- `D` is each name's specific variance: the variance of its daily return less
  its betas times the market's and the themes' returns, annualised. Its
  intercept changes nothing, since a variance is taken about the mean.

The window is the rolling options' `window` (252 days unless set), the one a
name's theme betas are fitted over, so the forecast and the profile's betas
agree. A rebalance with fewer sessions of theme returns before it has no
forecast. The names are every name a portfolio (the fund, the index, the
optimised index or the benchmark) held at the rebalance's close whose returns
cover every session of the window; the others are left out, and
`covered_weight` gives the share of the fund's weight the model covers. The
portfolio is held at its weights at that close.

**Half-life.** `F` and `D` come from the estimator the risk models share,
recent sessions weighted more: a session's weight halves every `half_life`
sessions back from the rebalance. The `theme` options' `half_life` sets it,
126 sessions by default, unlike the factor risk model's, which is unset by
default; set it empty (`None`) to weight every session in the window the
same, which gives the sample covariance over `n - 1` exactly.

**The split.** A portfolio's thematic exposures are `x = Bᵀ w`, and its
variance is `xᵀ F x + wᵀ D w`. The factor part splits exactly by factor:
the market's part is `x_m (F x)_m` and each theme's `x_k (F x)_k`, and they
add up to `xᵀ F x`. A part can be negative, when a factor hedges the others.
Each part divided by the volatility is its contribution to it, so the
market's, the themes' and the specific contributions add up to the
volatility. These are contributions, in the volatility's units, not the
square roots of the parts that `expected_risk` gives as `factor_volatility`.

The `thematic_risk` statistic has a row a rebalance:

| Column | Meaning |
| --- | --- |
| `volatility` | Expected annualised volatility from the thematic model |
| `market`, `themes`, `specific` | Their contributions, adding up to `volatility` |
| `theme_share` | The themes' part's share of the variance |
| `theme/<code>` | Each theme's contribution, adding up to `themes` |
| `tracking_error`, `tracking_market`, `tracking_themes`, `tracking_specific`, `tracking_theme/<code>` | The same on the active weights against the tracked comparator, when the run kept its weights |
| `covered_weight` | The share of the fund's weight in names the model covers |

**Contributions.** `thematic_risk_contributions` splits the thematic
volatility by name at the last rebalance, as `risk_contributions` splits the
factor model's: each name's `weight`, `marginal` (`(S w)_i / σ`),
`contribution` (adding up to the volatility) and `share` (adding up to 1),
on the active weights against the tracked comparator when there is one.
`by="sector"`, or any grouping field the run kept, adds them up by group. Its
summary gives the rebalance (`date`), the comparator (`against`), the
volatility or tracking error, and for the market and each theme its exposure,
contribution and share (`factors/<code>/contribution` and so on), with the
specific part's (`specific`), so the factors and the names each add up to
the same figure.

**Correlation and effective bets.** `theme_correlation` has a row a
rebalance: each pair of themes' correlation from `F` (`<code>/<code>`, 0 for
a theme that never moved), and the effective number of independent theme
bets of the fund's theme exposures (`effective_bets`) and, with a tracked
comparator, of its active ones (`active_effective_bets`). The effective
number of bets is Meucci's: the theme exposures are turned into exposures
`y = Eᵀ x` to the principal portfolios of the themes' covariance (its
eigenvectors `E`, with variances `λ`), each principal portfolio's share of
the theme variance is `p_k = λ_k y_k² / Σ λ_j y_j²`, and the number is
`exp(-Σ p_k log p_k)`. It is 1 when the theme risk is all one bet, and `n`
when it is spread evenly over `n` uncorrelated themes; blank with no theme
exposure.

**Forecast check and bias.** `thematic_forecast_check` and
`thematic_bias_test` check the thematic forecasts against what followed, as
`forecast_check` and `bias_test` check the factor model's (see
[expected risk over time](#expected-risk-over-time)): the same columns and
figures, from the thematic model's expected volatility and, against the
tracked comparator, its expected tracking error.

The five are unavailable as the theme statistics are: for a run kept before
its themes were, whose data had no scores for the themes, without the data
store, or when no rebalance has the window's sessions of theme returns
before it.
Each rebalance's model is estimated once, the first time it is asked for;
it is not kept with a stored run, since no name's profile reads it.

<!-- not run: the sample dataset scores no name on a theme -->
```python
from beacon.analysis.risk.thematic_risk import ThematicRisk

thematic = ThematicRisk(themes, window=252)     # half_life=126 by default
thematic.summary(against="index")               # a row a rebalance
day = thematic.dates()[-1]
thematic.contributions(day)                     # by name
thematic.factor_contributions(day)              # the market, each theme, specific
thematic.correlations()                         # the themes' correlations and bets
thematic.forecast_check(against="index")        # beside what followed
thematic.bias_statistics(against="index")
```

## The macro model

A third model, beside the factor risk model and the thematic model,
describes a portfolio by its sensitivity to rates, the yield curve,
inflation, credit, oil, the dollar and gold, beyond the market. Its factors
are market-traded series read from the run's data, and its betas come from
regressing weekly returns on the market's and every factor's weekly figure
together. A name's are its profile's `macro_betas` part and the instrument
table's `macro_beta/<factor>` columns, shrunk toward its sector's; the
fund's are the `macro_betas` statistic, never shrunk; and
`macro_beta_attribution` splits the fund's by name and group. It forecasts
risk too, as the thematic model does, on the same weekly series:
`macro_risk`, `macro_risk_contributions`, `macro_correlation`,
`macro_forecast_check` and `macro_bias_test`, in a Macro risk section after
the thematic model's (see [its risk forecast](macro-model.md#risk-forecast)).
See [the macro model](macro-model.md).

## A name's betas, shrunk toward its sector's

A name's betas from a regression on its own returns are noisy: over a
252-day window a single stock's beta to a style factor or a theme can be
far from its true value by chance alone. So each of them is shrunk toward
the average of its sector's (Vasicek shrinkage):

    b_shrunk = (1 - k) b_own + k b_sector
    k = se^2 / (se^2 + tau^2)

- `b_own` is the name's own beta and `se` its standard error.
- `b_sector` is the mean of the own betas of its sector's peers.
- `tau^2` is how much the peers' true betas differ: the variance of their
  own betas (over n - 1) less the mean of their squared standard errors,
  floored at 0.

A precise beta (small `se`) barely moves; a noisy one moves most of the way
to its sector's. When the peers' betas differ no more than their errors
explain, `tau^2` is 0, `k` is 1 and the beta is the sector's average. A beta
with no standard error, to a regressor that never moved, keeps its own.

This applies to every beta of a regression of a single name's returns: the
`factor_betas` part of a name's profile (on the market and the style
factors), its `theme_betas` part (on the market and the themes) and its
`macro_betas` part (on the market and the macro factors, weekly, over the
`macro` options' `weeks`; see [the macro model](macro-model.md)). Every
coefficient is shrunk, the market's included, each on its own; the
intercept is not. The fund's own betas are never shrunk: the `factor_betas`,
`theme_betas` and `macro_betas` statistics and its beta to a comparator. Nor are a name's
beta to a portfolio (its profile's `period_statistics`, the per-name
table's `beta`) or the beta attribution's measured figures, which use the
names' own betas so that they add up to the fund's.

**Peers.** At each rebalance a name's peers are the names of the factor
model's universe that day (the index's names) in the same sector, read
from the run's reference snapshot at that rebalance by the `exposures`
options' `sector_field` (`SECTOR` unless set). Each is regressed on the
same series over the same window as the name, its last `window` days with a
return up to the rebalance; a peer without that many among the last two
windows of days is left out. A name with no sector, or whose sector has
fewer than three peers with betas, is shrunk toward the average of every
name in the universe instead, with `tau^2` measured over them all. With
fewer than two names it keeps its own betas. The peers' fits are worked
out once a rebalance and sector, so opening another name's profile reuses
them.

**The setting.** Shrinkage is on unless the `betas` options section
(labelled Name betas) turns it off: `AnalysisOptions(betas=BetaOptions(shrinkage=False))`,
or `{"betas": {"shrinkage": false}}` in the API's analysis options.

**The profile's columns.** With shrinkage on, `beta/<x>` is the shrunk
beta, and each coefficient has three more columns: `own/<x>`, the name's
own beta; `sector/<x>`, the average it was shrunk toward; and `shrink/<x>`,
`k`, from 0 to 1. They are labelled, for a theme coded `ai`, "AI beta",
"AI beta (own)", "AI beta, sector average" and "AI shrink weight", the last
a fraction and the others ratios. `t_stat/<x>` stays the own beta's
t-statistic, beside `r_squared` and `observations`. With it off, `beta/<x>`
is the own beta and the three columns are not there.

**An example.** Three names in a sector have market betas of 1.0, 1.2 and
1.4, each with a standard error of 0.1. Their average is 1.2 and their
variance 0.04; less the mean squared error, 0.01, `tau^2` is 0.03. For the
name at 1.4, `k = 0.01 / (0.01 + 0.03) = 0.25`, so its beta is shrunk to
`0.75 x 1.4 + 0.25 x 1.2 = 1.35`. Had its standard error been 0.3, `k`
would be `0.09 / 0.12 = 0.75` and its beta 1.25.

<!-- not run: regressors, returns and sectors stand for the reader's own -->
```python
from beacon.analysis.risk.shrinkage import shrunk_betas

found = shrunk_betas(regressors, returns, sectors, window=252)
found.own, found.sector, found.shrink, found.shrunk   # names by coefficients
```

`shrunk_betas` fits every name of a panel of returns at once and shrinks
each toward its sector's by a mapping of name to sector, its peers the
panel's other names.

## Value at risk and expected shortfall

Both are losses, reported as positive numbers: a one-day 99% value at risk of
0.02 says the portfolio loses more than 2% on one day in a hundred. Expected
shortfall is the mean loss on the days worse than that.

```python
risk.loss.portfolios()      # ['fund', 'index', 'active']
risk.loss.table()           # the fund's, every method, level and horizon
risk.loss.table("active")   # the fund's return less the index's
```

The table has a row for each measure and method and a column for each level
and horizon:

    level                     0.95            0.99
    days                        1       10      1       10
    measure method
    var     historical      0.0132  0.0417  0.0186  0.0588
            normal          0.0126  0.0398  0.0181  0.0574
            cornish_fisher  0.0126  0.0399  0.0183  0.0578
    es      historical      0.0163  0.0515  0.0203  0.0641
            normal          0.0160  0.0506  0.0209  0.0661

| Method | Value at risk | Expected shortfall |
| --- | --- | --- |
| `historical` | Minus the returns' `1 - level` quantile, linearly interpolated | Minus the mean of the returns at or below that quantile |
| `normal` | `-(mean + z × sd)`, with `z` the normal's `1 - level` quantile | `-mean + sd × φ(z) / (1 - level)` |
| `cornish_fisher` | The normal's, with `z` adjusted for the returns' skew and excess kurtosis | Not given |

Cornish-Fisher lets fat tails and a lean to one side count. The expansion
holds for moderate tails (skew within about 1 either side, excess kurtosis up
to about 6); far beyond them it can fall below even the normal figure, and
the historical one is the better guide.

The ten-day figure is the one-day figure times √10, the Basel convention,
not a measurement on ten-day returns. Each figure is measured over the
analysis window (`start` and `end` in the analysis settings) and is `None`
with fewer than 20 returns. `table` takes other `levels` and `horizons`.

`stress_windows()` gives each crisis the run saw: its `crisis`, `start`,
`end` and whether it was `partial`, with each portfolio's return and
deepest fall over it (`fund_return`, `fund_drawdown`, `index_return`, ...).
Crises are the market's falls of 15% or more from a peak, the market being
the benchmark when the run has one and the index otherwise, or named
episodes passed as `named=`. The sample's market never fell 15%, so its
table is empty.

## The risk model at each rebalance

Expected risk comes from a factor model estimated once at each rebalance on
the returns before it, never including that day, for every name the fund,
its index or its benchmark held:

- **Styles.** The market and the factors above, fitted on the 252 sessions
  of daily returns before the rebalance, on the exposures that day.
- **Global.** At a rebalance whose names span more than one country, the
  styles with country, sector and currency factors beside them, fitted on
  the 104 weeks of weekly returns before it. See
  [a global factor model](risk-model.md#a-global-factor-model) for how it is
  estimated. A run whose reference data has no country field, like the
  sample's, always uses the styles model.

A name whose returns do not cover the whole window (one that listed during
it, say) is left out of that rebalance's model rather than shortening the
window for every name. `risk.over_time.models.uncovered(date)` lists them,
and `covered_weight` below says how much of the portfolio the model
describes.

**The first rebalances may have no expected risk.** A model needs its whole
window of returns before the rebalance, and the run's returns start with the
run, so the styles model starts a year in and the weekly global model two
years in. `risk.over_time.dates()` gives the rebalances that have one
(`models.has_history(date)` for any one); asking for another raises
`CalculationError`. The sample starts in January 2023, so its first is
2024-04-01.

`RiskModelSettings` (in `beacon.analysis.risk.model`) holds the choices, and
a [report](reports.md) takes the same ones as its options' `risk_model`
section:

| Setting | Default | What it sets |
| --- | --- | --- |
| `window` | 252 | Sessions of daily returns before each rebalance, when fitted on daily returns |
| `structure` | `"auto"` | `"global"`, `"styles"`, or `"auto"`: global when the names span more than one country |
| `country_field` | `"COUNTRY_DOMICILE"` | The reference field a name's country is read from (`COUNTRY_LISTING`, `REGION`, ...); none for no country factors |
| `minimum_names` | 10 | The fewest names a country needs for its own factor; one with fewer joins its region's |
| `sectors`, `currencies` | `True` | Whether the global model has sector and currency factors |
| `weekly` | `True` | Whether the global model is fitted on weekly returns, or on `window` sessions of daily ones |
| `weeks` | 104 | Weeks of returns before each rebalance, for the weekly model |
| `half_life` | `None` | Periods over which a period's weight halves: sessions, or weeks for the weekly model; every period the same when `None` |

By default every period in the window counts the same. A `half_life`
weights recent returns more: a period's weight in the factor covariance and
in each name's specific variance halves every `half_life` periods back from
the latest (sessions for a model on daily returns, weeks for the weekly
model). A shorter half-life follows a change in volatility sooner, at the cost
of a noisier estimate, since fewer periods carry most of the weight. The
window still bounds the returns used, so a half-life well beyond the window
changes little. Without one the figures are those of earlier releases, and a
run's kept expected risk is reused only for the same half-life.

`RiskAnalytics` uses the defaults unless given `risk_model=`, and
`result.analytics.portfolio.risk` uses the choices of the analysis the run
was asked for. For other choices, build a `RiskOverTime` on the run's
factors:

```python
from beacon.analysis.risk.contributions import RiskOverTime
from beacon.analysis.risk.model import RiskModelSettings

half_year = RiskOverTime(risk.factors, settings=RiskModelSettings(window=126))
half_year.dates()   # from 2023-10-02: half a year of returns is enough
```

## Expected risk over time

```python
over_time = risk.over_time
over_time.summary()             # a row a rebalance with a model
day = over_time.dates()[-1]
over_time.expected(day)         # the same figures for one rebalance
over_time.contributions(day)    # by name
over_time.group_contributions(day, "SECTOR")
over_time.measured()            # over the run, from its returns
over_time.measured(against="index")   # and the measured tracking error
```

`expected(date, of="fund", against="index")` holds the portfolio at its
weights at the close of the rebalance. The model's covariance is
`B F Bᵀ + D`, so the variance splits exactly into a factor part and a
specific part:

| Figure | Meaning |
| --- | --- |
| `volatility` | Expected annualised volatility |
| `factor_volatility`, `specific_volatility` | The square roots of its two variance parts: their squares add up to the volatility's square, not the figures themselves |
| `factor_share` | The factor part's share of the variance |
| `tracking_error`, `factor_tracking_error`, `specific_tracking_error` | The same on the active weights against `against` |
| `diversification_ratio` | `Σ w_i σ_i / σ`: the weighted names' own volatilities over the portfolio's; 1 means no diversification |
| `average_correlation` | The single correlation that, with these weights and volatilities, gives the portfolio's variance |
| `covered_weight` | The share of the portfolio's weight in names the model covers |

`summary()` is `expected` at every rebalance in `dates()`.

`forecast_check(of="fund", against="index")` sets each rebalance's
expected volatility and tracking error beside the ones measured over the days
after it, up to and including the next rebalance (or the run's last day):
`days`, `expected_volatility`, `realised_volatility`, `volatility_ratio`
(realised over expected, above 1 where the model under-forecast) and the same
three for the tracking error, left out when `against` is None.
`bias_statistics(of="fund", against="index")` pools the days: each day's
return (or active return) over the daily forecast in force at the close
before, and the standard deviation of those. It is 1 when the forecasts were
right on average; with `n` days its standard error is about `1/√(2n)`.

```python
over_time.forecast_check().round(4)
over_time.bias_statistics()     # {"volatility": ..., "tracking_error": ...}
```

`contributions(date, of="fund", against=None)` splits the expected
volatility by name (or, with `against`, the expected tracking error):
`weight`, `marginal` (the change in volatility per unit of weight),
`contribution` (weight times marginal, adding up to the volatility) and
`share` (adding up to 1), largest contribution first. A contribution can be
negative: a name that hedges the rest reduces risk. A tracking error below a
millionth of the portfolio's own volatility is rounding in the weights (a
fund that holds its index exactly, say), so its shares are given as 0 rather
than split as noise. `group_contributions`
adds them up by a reference field as it stood on the day, `"Unknown"` for a
name without one. See [risk contribution](attribution.md#risk-contribution)
for the decomposition itself.

`measured(group=None)` looks back instead. Each name's daily contribution to
the fund's return is its weight at the previous close times its return that
day, and `other` is whatever else moved the fund (cash, costs, futures). A
contribution's `share` of the fund's measured variance is its covariance
with the fund's return over that variance, and the shares add up to 1
exactly; `volatility` is the share times the fund's measured annualised
volatility. Set it beside the expected contributions to see whether the
names that were expected to carry the risk did.

`measured(group=None, against=None)` with `against` a comparator, such as
`"index"`, splits the measured tracking error the same way. Each name's daily
active contribution is its active weight at the previous close (the fund's
less the comparator's) times its return that day, so a name only the
comparator held is there too, with a negative active weight; `other` is the
rest of the active return, the fund's return less the comparator's. Its
`tracking_share` is the covariance of its active contributions with the
active return over the active variance, and the shares add up to 1 exactly;
`tracking_error` is the share times the measured annualised tracking error.
The `measured_contributions` statistic adds these two columns against the
tracked comparator when the run kept its weights.

## Concentration

```python
concentration = risk.concentration
concentration.by_weight()                    # at each rebalance's close
concentration.by_weight(field="SECTOR")      # across sectors
concentration.curve(day)                     # names largest first
concentration.by_risk()                      # from the expected risk
concentration.absorption_ratio(day)
concentration.by_outcome()                   # over the whole run
```

**By weight.** The weights above 0 are scaled to add up to 1, so cash is
left out:

| Figure | Meaning |
| --- | --- |
| `names` | Names held |
| `herfindahl` | `H = Σ w_i²` |
| `normalised_herfindahl` | `(H - 1/N) / (1 - 1/N)`: 0 equally weighted, 1 a single name |
| `effective_number` | `1 / H`, the equally weighted names that would be as concentrated |
| `largest`, `top_5` ... `top_25` | The largest weight, and the top 5, 10, 20 and 25 together |
| `names_for_50`, `names_for_80`, `names_for_90` | The fewest names making that share of the portfolio |
| `gini`, `entropy`, `entropy_effective_number` | With `optional=True`: the Gini coefficient, `-Σ w_i ln w_i` and its exponential |

`by_weight` takes `of` (`"fund"`, `"index"`, `"benchmark"`), `field` for
group weights and `daily=True` for every day; `against("index")` is the
fund's figures less the index's. `curve(date)` lists the names largest
first with each one's weight, the cumulative weight, and the Herfindahl and
effective number of the top k on their own, with the change the k-th name
made to each. `by_period("Y")` (or `"M"`) and `in_crises()` average the
daily figures over each year or month, and inside each crisis and on the
calm days outside them, within the analysis window, as the stress windows
are. `drift()` is each day's half sum of the absolute
gaps between the weights and the last rebalance's: the share of the
portfolio that would trade to put it back.

**By risk**, at each rebalance in `risk.over_time.dates()`, from each name's
share of the expected volatility: their Herfindahl (`risk_herfindahl`), the
effective number of risk sources (`1 / Σ p_i²`), the top names' share of the
risk, and the diversification ratio and average correlation.

**The absorption ratio** is the share of the total variance of the model's
names (all the fund, index and benchmark held) in the risk model's largest
eigenvalues, one per independent factor by default: the factor covariance's
rank, which is one fewer per constrained set in a global model, and leaves
out a factor whose exposures are all 0, as the sample's value is. It reads
how much of the risk the common drivers absorb. It depends on the names held,
not on their weights; pass `components=` to count a different number.

**By outcome**, over a window (`start`, `end`, the whole run by default):
`return`, the daily contributions added up (not compounded), the top 10
contributors' share of it (`top_10_share`), and `breadth`, the share of the
names with a contribution whose contribution was positive.

## Liquidity

At each rebalance and month end (`risk.liquidity.dates()`), a holding worth
`V` is sold at no more than a share of the name's average daily traded value
`ADV` a day:

    days = V / (participation × ADV)

and within `d` days the portfolio can sell `Σ min(V, d × participation × ADV)`.
The traded value is the close times the volume, in the run's currency, over
the name's last 20 days with a volume, as the run measured it from the data it
used and kept it. Over any other number of days, or for a run kept before
runs kept them, it is measured from the data store when it is loaded. A
holding's value is its weight times the fund's net assets, for the index and
benchmark as well, so all three read as if the fund held them. A name with no
traded value cannot be sold at all: its days are infinite and it is counted
apart.

```python
liquidity = risk.liquidity
liquidity.days_to_sell(day)   # each holding's value, traded value and days, slowest first
liquidity.profile()           # a row a date
liquidity.traded_values()     # dates by names
```

`profile()` gives `sellable_1d`, `sellable_5d` and `sellable_20d` (the
shares sellable within each horizon), `days_to_sell_all` (the slowest name
with a traded value), `mean_days` (weighted by value) and
`no_traded_value` (the share in names that cannot be sold). The defaults are
the liquidity options' (participation 20%, 20 days, horizons 1, 5 and 20);
for others, build one directly:

```python
from beacon.analysis.risk.liquidity import LiquidityAnalytics

cautious = LiquidityAnalytics(result.analytics.run_data, dataset.data_fetcher(),
                              participation=0.05)
cautious.profile(horizons=(1, 2))
```

## Where it sits

Downstream of the run: it reads a finished `BacktestResult` (its weights,
returns, reference snapshots and comparators) and the `DataFetcher` it read,
and calculates rather than re-simulates. The covariance and factor model
estimation is [`beacon.risk`](risk-model.md); return attribution and the
risk decomposition are in [attribution](attribution.md); the return,
drawdown and ratio figures are in [performance](performance.md), and what
the portfolio held and traded in [portfolio](portfolio.md). The analysis
options behind each choice above are shown and set in [reports](reports.md).

The full API is in the [analysis reference](../reference/analysis.md).
