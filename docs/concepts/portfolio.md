---
title: Portfolio
description: "What a run held, traded and paid: weights, groups, turnover, costs, characteristics, flows and the vehicle's own figures."
---

# Portfolio

[Performance](performance.md) says how a run did. `PortfolioAnalytics` says
what it held, how much it traded and why, and what that cost: its weights and
groups, its turnover, its costs, the characteristics of what it held, its
income and flows, and the figures particular to an ETF, a fund with share
classes or one holding index futures.

Build it from a run's data: `PortfolioAnalytics(result.analytics.run_data)`
for a finished backtest, `PortfolioAnalytics(RunData.from_record(folder))` for
a stored run. It reads the run's tables (`result.analytics.run_data.tables`),
which are built the first time any is asked for. A finished backtest also
gives these figures as statistics, a method each, in the `holdings`,
`trading`, `flows`, `income` and `vehicle` categories of
`result.analytics.portfolio` (see [performance](performance.md#a-runs-analytics)).

## Weights and groups

```python
import logging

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

from beacon.analysis.performance import PortfolioAnalytics

portfolio = PortfolioAnalytics(result.analytics.run_data)
print(portfolio.weights().tail(1))          # dates by name
print(portfolio.holdings_count().iloc[-1])  # 5
print(portfolio.group_weights("SECTOR").tail(1))
```

`weights(of)` is a portfolio's daily weights, dates by name, for `fund`,
`index` or `benchmark`. It is None for a portfolio the run kept no weights
for, such as a benchmark given as a level series. `holdings_count(of)` is
how many names it held each day.
`holdings_range()` gives the fewest and most names each portfolio held on
any day of the run, and how many it held on the last. `holdings_distribution()`
gives how many days the fund held each number of names, with each count's
share of the run's days. Both count every day, not only rebalances, so a name
that stops trading between rebalances lowers the count until the next one.

`group_weights(field, of)` adds the weights up by a grouping field of the
run's reference data: `SECTOR`, `CURRENCY` and `EXCHANGE` in the sample, and
whatever else the data gives. A name's group on a day is the one it had at
the latest rebalance on or before that day, and a name with no group recorded
is in `Unknown`. **The groups add up to the invested weight, not to 1**: the
fund's cash is in none of them. A field the run kept no reference data for
raises a `KeyError` naming the fields it has.

`active_group_weights(field, against)` is the fund's weight in each group
less the `index`'s or `benchmark`'s, on the fund's days. The sample tracks its
index, so its active weights are near zero.

```python
print(portfolio.active_group_weights("SECTOR").abs().max().max())   # about 2e-8
```

`group_exposures(fields)` gives each portfolio's weight in each group on the
fund's last day, for several groupings at once: `fields` maps a grouping's
name to the field it is read from, such as
`{"sector": "SECTOR", "country": "COUNTRY_DOMICILE"}`. It is a row a grouping
and group. **The fund's cash is a group of its own, `Cash`**, so here each
portfolio's weights sum to 1 in each grouping. The groups are in the order of
the index's weight, largest first, then those only the fund holds, then
`Unknown` and `Cash`. A grouping whose field the run did not keep is left out.
The `group_exposures` statistic reads its fields from the `exposures` options
section: `sector_field` (`SECTOR` by default) and `country_field`
(`COUNTRY_DOMICILE` by default, the field the risk model's country factors
use).

## Turnover and trading

A market-cap index's weights move with prices, so the sample does not trade
again after buying in. An equal-weighted index over the same names rebalances back
to equal weights each quarter, which gives turnover to look at.

```python
from beacon.index.methodology import EqualWeighted

equal = IndexDefinition(
    index_id="EQUAL", index_name="Sample Equal-Weighted Index",
    base_date="2023-01-03", base_value=1000.0, currency="USD",
    eligibility_rules=[], weighting_scheme=EqualWeighted(),
    rebalancing_frequency="QUARTERLY", calendar="XNYS",
    universe_identifiers=["AAA", "BBB", "CCC", "DDD", "EEE"],
)
rebalanced = backtest.run(equal, start="2023-01-03", end="2024-12-31")
trading = PortfolioAnalytics(rebalanced.analytics.run_data)

print(trading.turnover("rebalance")[["one_way", "two_way"]].round(4))
print(trading.turnover("year")[["one_way", "two_way"]].round(4))
print(trading.trading_by_reason())
```

`turnover(by)` gives the buys, sells, number of trades, mean trade, and
one-way and two-way turnover, by `day` (every trading day, with whether it
was a rebalance), `rebalance` (each rebalance's own trades) or `year`.

- **One-way turnover** is the lesser of what was bought and what was sold,
  over the fund's assets: the SEC's measure. Money arriving or leaving is
  bought or sold on one side only, so it does not inflate it.
- **Two-way turnover** is everything bought and sold over the same assets.

A day's and a rebalance's are over the NAV at the close before (the initial
capital on the first day); a year's over its mean daily NAV. So the opening
purchase is about 100% two-way turnover on the first day and in the first
year, and 0 one-way.

### Why each trade was made

Each trade has **one reason**, the event that triggered it, and **a set of
tags**: the reason, what it implies, and anything else that shaped it. The
run's trades table (`result.analytics.run_data.tables["trades"]`) has both, as
`REASON` and `TAGS` (joined by `"; "`).

| Reason | The trade was made |
| --- | --- |
| `rebalance` | At a rebalance, toward the new target |
| `subscription`, `redemption` | To invest money arriving, or raise money leaving |
| `cash raise`, `cash spend-down` | By the cash band, selling back up to the buffer or investing the excess |
| `fee funding` | By the cash band, selling back up to the buffer when the fees paid and owed since the cash was last at its target are at least half of what it raises |
| `dividend reinvestment` | To reinvest a dividend |
| `settlement` | To invest cash a derivative paid, or raise cash one is owed: a swap's value, futures margin |
| `fx hedge` | To invest what a currency hedge settled for, or raise what its settlement or cost needs (also tagged `settlement` for a settlement) |
| `corporate action` | To carry out a corporate action |
| `completion` | To work an order an execution limit left unfilled |

A rebalance trade is also tagged with any stage that changed the name's
target: `diversification` (the index's cap or the vehicle's limits),
`liquidity`, `exclusion` (a screen), `position limit` (the smallest position
allowed); and `model-driven` for an active strategy. Any trade whose reason
moves cash is tagged `cash raise` when it sells and `cash spend-down` when it
buys, whatever moved the cash. `beacon.portfolio.reasons` names a few more
(`index change`, `drift`, `discretionary`, `risk-driven` and
`distribution funding`) that no part of the engine records yet: a
distribution is paid from the income it distributes, so nothing is sold for
it.

The derivatives' own trades are recorded with them, each with a reason and a
`kind`: a futures trade is a `futures roll` (kind `roll`) or sets the
futures' exposure, `futures exposure` (kind `open` or `resize`); a hedged
class's forward trade is an `fx hedge` (kind `open`, `roll` or `band`).

**Figures by reason add up to the run's; figures by tag may count a trade
more than once.** `trading_by_reason()` gives each reason's trades, buys,
sells and share of all traded. `cash_trading()` gives every trade tagged a
cash raise or spend-down, by tag and reason.

## Costs

```python
print(trading.costs())          # over the run, with basis points a year
print(trading.cost_per_traded())
print(trading.costs_by_reason())
```

`costs(by)` gives the costs by kind, `fixed` (the fixed cost of each trade),
`impact` (its market impact), `futures_rolls` and `futures_trading`, then the
`creation_fees_received` and the `net`. **Creation fees are received by the
fund, so they are set against its costs**: the net is what was paid less
them.

- Over the `run`, each kind's `total` and `bps_a_year`: the total over the
  mean NAV times the years, the years being the NAV's days over
  `periods_per_year`.
- Each `year`, each kind's total and `net_bps`, the net over that year's mean
  NAV for its own days, not annualised.

`cost_per_traded()` is the fixed cost, the market impact and both in basis
points of the value traded. `costs_by_reason()` is each reason's cost, impact,
value traded and cost in basis points of it. Both cover the trades of shares
only, so they add up to the run's trading costs, without the futures' costs
or the creation fees.

## Characteristics

```python
print(portfolio.characteristics().iloc[-1])
```

`characteristics()` gives the weighted market cap, P/E, P/B, dividend yield
and earnings and sales growth of the fund, its index and its benchmark (when
it holds names) at each rebalance, from each portfolio's weights at the end of that day: a row a
rebalance, columns by portfolio and figure. Each is weighted over the names
with a value, the weights scaled to them. **Market cap, dividend yield and the
growth figures are weighted means; P/E and P/B are weighted harmonic means**, taken through the
earnings and book yields, so a loss or a tiny book does not blow them up. A
figure the data does not give is None: the sample has no P/E or P/B.

The values are the ones in force on each rebalance date, kept with the run: a
market cap is the close times shares outstanding in the portfolio's currency,
P/E and P/B the `pe_ratio` and `pb_ratio` features, and the dividend yield the
ordinary dividends over the trailing year over the close.

Earnings and sales growth are the growth over a year of the `eps` and
`revenue` features, which hold trailing twelve months' earnings per share and
revenue: the value in force on the rebalance date over the value in force a
year before it, less 1. Only values knowable on the date are read. Each name's
three-year yearly rate is kept with the run too, for the style box. Growth
from a value that was zero or negative is None, so a name coming out of a loss
has no earnings growth.

## Style box

The `style_positions`, `style_box` and `style_classification` statistics place
each name held on the fund's last day in a style box, by size (large, mid,
small) and style (value, blend, growth), from its characteristics at the
latest rebalance (`beacon.analysis.performance.style`).

**Size is by market cap in US dollars, in fixed bands**: large above $10bn,
mid from $2bn to $10bn, small below $2bn. A name's size position runs from 0
(the top of large) to 3 (the bottom of small) on a log scale within each band:
$1tn is 0, $10bn 1, $2bn 2 and $100m 3. The scale is not clipped, so a name
above $1tn sits below 0 and one below $100m above 3. A run in another currency
puts its caps in dollars at the rate it kept, or the data store's; with
neither, the statistics are unavailable (`no_dollar_rate`). Fixed bands drift
over a long run: $10bn in 2005 was a far larger company than in 2025.

**Style is growth less value.** Each name has a value score, the mean
cross-sectional z-score of its earnings yield, book yield and dividend yield,
and a growth score, the mean z-score of its earnings and sales growth. Each
z-score is over the index's names, clipped at three standard deviations. The
style position is the style score's cap-weighted percentile among the index's
names in the same size band, times 3, so each style holds a third of the
band's cap. A name with no value or growth figure is placed at blend (1.5). A
name with no market cap is left out, and `style_box` gives each portfolio's
coverage: the share of its weight placed.

A cell is the floor of a position. `style_box` gives each portfolio's weight
in the nine cells, over its placed names, and `style_classification` each
portfolio's centre, the weighted mean of its names' positions, with the cell
it falls in (for example large blend).

The `style` options section holds the band edges (`large_from`, `mid_from`),
the scale's ends (`top`, `bottom`) and the growth measure (`growth`: `year`,
or `three_years` for the yearly rate over three years).

## Theme box

The `theme_positions`, `theme_box` and `theme_classification` statistics
place each name held on the fund's last day in a theme box, by size (large,
mid, small) and theme (core, mixed, thematic), and `style_theme_positions`,
`style_theme_box` and `style_theme_classification` in a style and theme box,
by style (value, blend, growth) and theme, from its theme scores at the
latest rebalance (`beacon.analysis.performance.themes`). Themes sit beside
the risk model, never inside it, in the
[thematic model](risk-analysis.md#the-thematic-model).

**Theme scores are a features dataset of type `themes`**: a field a theme,
the value the share of the business in it, from 0 to 1, in force from its
date to the next and read point in time as the fundamentals are. A score
counts for at most the run's `max_theme_score_age_days` after its date, a
[modelling assumption](backtest.md#modelling-assumptions) of 730 days unless
set, so one with no newer score stops counting after two years by default. A
run keeps every name's scores on every theme the data has at each rebalance,
and a name with no score on a theme in force scores 0 on it, so a name with
none is core. A run whose data had no scores for the themes asked for has no
theme figures (`no_themes`), and one stored before themes were kept has none
either (`run_predates`).

**A name's theme place comes from the length of its scores**: the square
root of the sum of their squares, capped at 1. It runs from 0 to 3, linear
within each band: a length of 0 to 0.15 is 0 to 1 (core), 0.15 to 0.5 is 1 to
2 (mixed), and 0.5 to 1 is 2 to 3 (thematic), so a pure play is at 3. Its size
and style places are the style box's. A cell is the floor of a place, so a
name exactly on 0.15 is mixed.

**A portfolio's theme place comes from its own scores**, not from its names'
places: each theme's weighted average score over its names, then the length
and the bands. A portfolio of four pure plays, one on each of four themes,
scores a quarter on each, a length of 0.5 and a place of 2, thematic, though
each of its names is at 3. So does one holding half a pure play and half a
bank. Its size and style centres are the weighted means of its names'
places, as in the style box, and its weights are rescaled over the names
placed: `theme_box` and `style_theme_box` give each portfolio's coverage.
`theme_classification` and `style_theme_classification` give each
portfolio's centres and the cell they fall in (for example large mixed).

The `theme` options section holds the themes, each a code (its field in the
dataset) and a label, by default `ai` (AI), `clean_energy` (Clean energy),
`space` (Space) and `biotechnology` (Biotechnology), the cuts
(`mixed_from`, 0.15, and `thematic_from`, 0.5) and the names each theme's
daily return is measured on (`basket`: the index's names, `index`, by
default, or every name with a score, `scored`), and the half-life of the
thematic model's risk forecast (`half_life`, 126 sessions by default; see
[risk analysis](risk-analysis.md#the-thematic-models-risk-forecast)). A theme can be given as its
code alone, a `[code, label]` pair or `{"code": ..., "label": ...}`. The
theme box reads the style section's size bands, and the style and theme box
its growth measure too.

A name's place in both boxes at each rebalance is in its profile, as the
`theme` and `style_theme` parts (`instrument.profile(name)`), beside its
place in the style box (`style`): by position and by cell, and whether it
moved cell since the rebalance before.

Each portfolio's weighted average score on each theme at each rebalance is
the `theme_exposures` statistic, and each theme's daily return and a name's
betas to the themes are in [risk analysis](risk-analysis.md), beside the
factors.

## Income, AUM and flows

| Method | Gives |
| --- | --- |
| `income()` | Each day's distribution yield (paid out over the year to it, over that day's NAV) and trailing dividend yield (the gross dividends the fund became owed over the year, over its mean NAV over the year); blank for the run's first year |
| `dividend_growth()` | Each calendar year's gross dividends, and their growth on the year before |
| `aum()` | The fund's assets under management (its NAV) and units outstanding each day |
| `net_flows(frequency)` | Each month's (`M`) or year's (`Y`) net flows, money in less money out as dealt, and their share of the AUM at the close before it began |
| `flow_costs()` | For each day with flows: the flow, the trading it caused, the creation fees received and the net cost |

```python
print(portfolio.aum().tail(1))
print(portfolio.net_flows("Y"))   # no flows in the sample, so zeros
```

**A flow's trading cost** is every trading cost of its day when the day had
no rebalance. On a rebalance day, the flow caused only part of the trading,
so it is charged the share of the day's costs that its size is of the value
traded, at most all of them.

## Dealing, share classes and cash management

These describe flows, share classes and the cash band, which the sample has
none of, so its tables are empty.

`dealing_costs()` gives each day's subscription or redemption (an ETF's
creation or redemption): its kind and size, the trading it caused, what the
dealing investors paid into the fund toward it through the price or a levy,
the net cost to the fund and in basis points of the flow. For an ETF it adds
`ap_cost`, the flow times the quote's cost of creating or redeeming that day.
`dealing_summary(by)` adds them up by kind over the `run` or each `year`.

`class_costs(by)` gives each share class's costs in the portfolio's
currency: its `fees`; its `hedge_costs` less the `hedge_carry` its forwards
earned (each forward's locked-in carry for the share of its term it was
held); the `flow_trading` its own flows caused, less the `dealing_received`
from its dealing investors; and its `other_trading`, its share of the rest of
the fund's trading (rebalances, dividends, the cash band, futures) by its
share of the fund's assets at the close before. The classes' trading adds up
to the fund's. Over the `run` the net is also in basis points of the class's
mean assets a year, each `year` of that year's. A run without share classes
raises a `KeyError`.

`cash_band_events()` lists each time the cash left its band and was raised
or spent back to its target: the cash before and after, the target and band,
what was traded and its cost, the gap to the target before and after, the
share of the gap closed (1 is cash brought exactly to its target) and the
cost in basis points of the value traded. `cash_band_summary()` totals them
for raises, spend-downs and both, and `cash_band_calendar(frequency)` counts
them and their cost each month or year. See the cash band in
[backtest](backtest.md#flows-units-and-the-fee).

```python
print(portfolio.flow_costs().empty, portfolio.cash_band_events().empty)   # True True
print(portfolio.etf_premium())                                            # None
```

## ETFs and futures

`etf_premium()` is an [ETF](fund-vehicles.md#exchange-traded-funds)'s premium
to NAV on the exchange (its price over its NAV, less one): the mean, its
standard deviation, the widest premium and widest discount, and the mean
bid-ask spread. It is None for any other vehicle.

For a fund holding [index futures](strategies.md#futures-based-replication),
each method below raises a `KeyError` on a run that held none:

| Method | Gives |
| --- | --- |
| `futures_trading()` | A row for each kind of trade (`open`, `roll`, `resize`), one for `between_rolls` (all but rolls) and one for `all`: trades, contracts and notional traded, cost, cost per contract and in basis points of the notional, and turnover (the notional a year over the mean NAV) |
| `futures_basis(daily)` | The basis (the futures' price over their index's level, less one), split into the carry (fair value over the level) and the mispricing (the price over fair value): each day, or their mean, standard deviation, lowest and highest in basis points |
| `futures_basis_risk()` | The tracking error the futures bring, split into the pricing basis (the futures' daily return less their own index's) and the underlying mismatch (their index's less the fund's index's), each with its mean a year and the days measured |

The underlying mismatch brings tracking error even at fair value with no
costs. A day the position rolled is left out of the basis risk, since the
price moved to another contract.

## Where it sits

Downstream of the [backtest](backtest.md), beside
[performance](performance.md): both read the same run, finished or stored,
and compute rather than re-simulate. The risk of what the run held is in
[risk analysis](risk-analysis.md) and the [risk model](risk-model.md); where
its return came from is in [attribution](attribution.md). Which of these
figures a report shows is in [reports](reports.md).

The full API is in the [analysis reference](../reference/analysis.md).
