# src/beacon/analysis/analytics/profile/__init__.py
"""
One name over a run: `result.analytics.instrument.profile(name)`.

    profile = result.analytics.instrument.profile("AAPL")
    profile.rebalance_weights          # a row a rebalance
    profile.daily_weights              # a row a day
    profile.attribution                # a row a quarter, or as by= says
    profile.period_statistics                # a row a window, rebalance period, year, ...
    profile.risk                       # a row a rebalance
    profile.liquidity                  # a row a rebalance
    profile.factor_exposures           # a row a rebalance
    profile.factor_betas               # a row a rebalance
    profile.theme_exposures            # a row a rebalance
    profile.theme_betas                # a row a rebalance
    profile.style                      # a row a rebalance
    profile.key_data                   # a row a rebalance
    profile.corporate_actions          # a row an action
    profile.trades                     # a row a trade
    profile.events                     # a row an event
    profile.selection                  # a row a rebalance a rule a threshold

Each part is a dated table over the analysis window the profile was asked
for (``start``, ``end``), worked out the first time it is asked for.
``Profile.parts`` names them, in order.

``rebalance_weights`` has a row for each of the run's rebalances: the
strategy's weight in the name before any implementation stage (``target``),
after the screens and redistribution (``screened``) and what the trades aimed
at (``weight``), each 0 when that stage did not hold it; the weight a cap cut
it to (``capped``) and the screen that took it out (``removed``), blank when
none did; and each comparator's weight in it that day (``index``,
``optimised``, ``benchmark``, for those the run kept weights for).

``daily_weights`` has a row for each day: the fund's weight in the name as it
drifted between rebalances (the units held times the day's price, over the
NAV), each comparator's, each 0 on a day that portfolio did not hold it, and
the fund's active weight against the comparator (``active``): the one given
as ``against``, else the one the analysis tracks. Its ``attrs`` say which.

``attribution`` has a row for each month, quarter, year or rebalance period
(``by``), dated by its last day, a rebalance period as ``period_statistics``
cuts it: the name's contribution to the fund's return
(``contribution``), its contribution to the fund's return over the
comparator from its active weight (``active_contribution``), and each's
total from the window's start (``contribution_to_date``,
``active_contribution_to_date``), the active ones when the run kept the
comparator's weights. Each day's contribution is as the run's attribution
gives it; the analysis options' ``attribution.linking`` says how the days
are linked. By default (``window``) each period is its share of the whole
window's contribution, so the periods add up to the per-name table's figure
over the window and the last total is it. With ``period`` each period is
linked on its own, as the per-name table over the window from the last day
before the period to its last day gives it, and each total as the table over
the window to the period's end: then the periods do not add up to the
total. Its ``attrs`` say the comparator, the periods and the linking.

``period_statistics`` has the name's return and risk over a run of periods, told
apart by ``period``: the whole window (``run``), then each rebalance period
(``rebalance``), each year, each quarter and each month, each dated by its
last day in the window, with its first (``start``), so a part of a year,
quarter or month at either end of the window is a row of its own. A
rebalance period runs from the day after a rebalance to the next rebalance
inclusive, as the fund trades at a rebalance's close and that day's return
is earned on what it held before; the last runs to the window's end, and the
days before the window's first rebalance end at it. Each row has the name's
compounded return (``return``) and annualised volatility of daily returns
(``volatility``), as the per-name table measures them, and against each
portfolio the run kept daily weights for, the fund's first, then the
index's, the optimised index's and the benchmark's (``<figure>/fund``,
``<figure>/index``, ...): the name's return less the portfolio's
(``excess_return``), its contribution to the portfolio's return
(``contribution``), its beta to it and correlation with it on daily returns
(``beta``, ``correlation``) and its share of the portfolio's volatility
(``volatility_share``). A contribution is the portfolio's weight in the name
at each close times the name's return the next day, linked as the analysis
options' ``attribution.linking`` says, for every portfolio as for the fund:
with ``window`` each cut's periods add up to the whole window's, and the
fund's are the ``attribution`` part's; with ``period`` each period is linked
on its own. A share of volatility is the covariance of the name's daily
contributions with the portfolio's, every name's added up, over that sum's
variance, so the shares of every name add up to 1, and is 0 over a period
the portfolio did not hold it. The volatility, beta, correlation and share
of volatility over a period with fewer daily returns than the modelling
assumption ``min_risk_days`` (5 unless set) are null; ``attrs["unavailable"]``
says why for each column with a null, and ``attrs`` say the linking and
``min_risk_days``.

``risk`` has a row for each rebalance the risk model could be fitted for:
the name's contribution to the fund's expected volatility and its share of it
(``volatility_contribution``, ``volatility_share``), and to the fund's
expected tracking error against the comparator, from its active weight
(``tracking_error_contribution``, ``tracking_error_share``), each 0 when no
portfolio held it, from the model fitted that day
(`beacon.analysis.risk.contributions`). Its ``attrs`` say the comparator.

``liquidity`` has a row for each rebalance the run kept traded values on: the
fund's holding of the name (``value``), the name's average daily traded value
(``traded_value``) and the days the holding would take to sell
(``days_to_sell``) at the participation rate the liquidity options set, as
`instrument.days_to_sell()` gives them, 0 days when the fund did not hold it
and infinite when the name has no traded value.

``factor_exposures`` has a row for each rebalance the risk model could be
fitted for, what the name is: the model's exposure of it to each factor that
day, the market's first (``exposure/market``, ``exposure/value``, ...), and in
a global model the country, sector and currency it put the name in
(``country``, ``sector``, ``currency``, the currency blank for a name in the
portfolio's own), all blank where the model left the name out for want of
returns.

``factor_betas`` has a row for each rebalance with the rolling options'
window of days before it, how the name has behaved: its daily returns over
the risk-free rate regressed on the run's daily factor returns over that
window, each factor's beta and t-statistic (``beta/market``,
``t_stat/market``, ...), the regression's R-squared and the days fitted on.
A single name's betas are much noisier than a portfolio's; the t-statistics
say how much. Its ``attrs`` say the window.

``theme_exposures`` has a row for each rebalance: the name's score on each
theme that day, by the theme's code (``exposure/ai``, ...), 0 where it had
none. ``theme_betas`` has a row for each rebalance with that window before
it: its daily returns over the risk-free rate regressed on the market's and
each theme's return together, with no style factors (``beta/market``,
``beta/ai``, ..., their t-statistics, the R-squared and the days fitted on;
see `beacon.analysis.risk.theme_returns`); its ``attrs`` say the window.
Each part's ``attrs["labels"]`` gives each theme's label by its code.

``style`` has a row for each rebalance the run kept the names'
characteristics on: where the name sat in the style box
(`beacon.analysis.performance.style`), by position from 0 to 3 on each axis
(``size_position``, ``style_position``) and by cell (``size``: large, mid or
small; ``style``: value, blend or growth), as `instrument.style_positions()`
places the names held on the run's last day, and whether its cell differs
from the one before (``moved``); blank where no portfolio held it or it had
no market cap.

``key_data`` has a row for each rebalance: the reference fields the run kept
for the name (its currency and exchange, and the sector, country and others
it grouped by), its market cap (``market_cap``) and average daily traded
value (``traded_value``) in the portfolio's currency, and, with the data
store loaded, its name (``name``) and free-float factor (``free_float``).

``corporate_actions`` has a row for each corporate action on the name with
its ex-date in the window, as the run applied it: its ``type`` (a dividend,
a split, ...) and its ``amount``, a dividend per share in the name's own
currency or a split's ratio.

``trades`` has a row for each trade in the name over the window, in the
order made: its ``side``, ``quantity`` (shares), ``price``, ``notional``,
``cost`` and ``impact`` in the portfolio's currency, and why it was made
(``reason``: a rebalance, drift, a flow, a corporate action, ...) and its
``tags``.

``events`` has one dated list of what happened to the name: each day the
fund or the index began or stopped holding it (``added_to_fund``,
``removed_from_fund``, ``added_to_index``, ``removed_from_index``), each
rebalance that capped it (``capped``, ``amount`` the weight it was capped to)
or screened it out (``screened_out``, ``detail`` the screen), and each
corporate action on it (``corporate_action``, its type and amount), and each
rebalance it passed a rule with a margin under the selection options'
``near_miss`` (``near_miss``, ``detail`` the rule and what it measured,
``amount`` the margin), a day's in a fixed order. The column's labels name
each kind.

``selection`` has a row for each threshold each eligibility rule tested the
name against at each rebalance in the window: the rule's position and type
(``rule``, ``rule_name``), what it measured (``measure``), the name's value
(``measured``),
the comparison, the threshold, the value less the threshold in the measure's
own units (``difference``), the ``margin`` (`beacon.index.margins`: how
far it was from failing, as a share of the threshold, positive when it
passed) and whether it ``passed``. Its ``attrs`` say the selection options'
``near_miss``, the share of the threshold a pass is a near miss within. A
name has no rows for a rule it did not reach, having been removed before it,
and a run kept before its margins were gives the part as unavailable.

A stored run's risk and exposures are read from what its analysis kept for
the same factors and risk model (`beacon.analysis.risk.risk_store`);
otherwise the model is fitted at every rebalance, and the factor betas read
the factor returns, both of which need the data store. Its style is read
from what its analysis kept for the same style settings
(`beacon.analysis.performance.style_store`); otherwise every name held is
placed at every rebalance, once for all the names.
"""
# BN-468 (Karan, 2026-11-25): the first of the enhanced Drilldown's
# sections; BN-469..BN-474 add theirs to the same profile. A package since
# BN-471, a module for each section.
from functools import cached_property
from typing import Any

import pandas as pd

from ....exceptions import CalculationError
from ...panels import NAME_RETURNS, REFERENCE
from ...reports.catalogue.themes import kept_themes
from ...reports.statistics import TOO_SHORT, Unavailable
from ...risk.liquidity import PORTFOLIOS
from ..groupings import FREQUENCIES
from . import (
    characteristics,
    contribution,
    factors,
    period_statistics,
    risk,
    selection,
    themes,
    trading,
    weights,
)
from .columns import ACTIVE, LABELS, REBALANCE, columns_of
from .risk import liquidity_dates, liquidity_of

# BN-487: the periods ``attribution`` is given by.
BY = (*FREQUENCIES, REBALANCE)


class Profile:
    """One name over a run: a dated table a part, worked out when first
    asked for."""

    parts = ("rebalance_weights", "daily_weights", "attribution", "period_statistics", "risk",
             "liquidity", "factor_exposures", "factor_betas", "theme_exposures", "theme_betas",
             "style", "key_data", "corporate_actions", "trades", "events", "selection")

    def __init__(self,
                 name: str,
                 context: Any,
                 against: str | None = None,
                 by: str = "quarter",
                 whole: Any = None):
        """
        Raises:
            ValueError: If no portfolio of the run held *name*, or *by* is
                not ``month``, ``quarter``, ``year`` or ``rebalance``.
            Unavailable: If the run lacks the comparator given.

        *whole* is the analysis over the whole run, whose work over every
        rebalance (the risk model's) is done once; *context* when None.
        """
        if by not in BY:
            raise ValueError(f"by is {', '.join(BY)}; not {by!r}.")

        self.name = name
        self.by = by
        self._context = context
        self._whole = whole if whole is not None else context
        self._against = None if against is None else context.require(against)

        if not any(name in held.columns for held in self.portfolios().values()):
            raise ValueError(f"No portfolio of the run held {name}.")

    @cached_property
    def rebalance_weights(self) -> pd.DataFrame:
        """At each rebalance: the strategy's weight in the name at each
        implementation stage, any cap or screen applied to it, and each
        comparator's weight in it that day.

        Raises:
            Unavailable: If the run was kept before its rebalances were.
        """
        return weights.rebalance_weights(self.name, self._context.run.tables, self.days(),
                                         self.portfolios())

    @cached_property
    def daily_weights(self) -> pd.DataFrame:
        """Each day: the fund's and each comparator's weight in the name,
        and the fund's active weight against the comparator."""
        return weights.daily_weights(self.name, self.days(), self.portfolios(),
                                     self.comparator())

    @cached_property
    def attribution(self) -> pd.DataFrame:
        """Each period: the name's contribution to the fund's return and to
        its return over the comparator, and each's total to date.

        Raises:
            Unavailable: If the window attributes no day.
        """
        against = self.comparator()
        held = against if against in self.portfolios() else None

        return contribution.attribution(self.name, self._context, self.by, held,
                                        self.rebalances())

    @cached_property
    def period_statistics(self) -> pd.DataFrame:
        """Over the window, each rebalance period, year, quarter and month:
        the name's return and volatility, and against each portfolio its
        excess return, contribution, beta, correlation and share of
        volatility.

        Raises:
            Unavailable: If the run was kept before its names' returns
                were.
        """
        # BN-477.
        return period_statistics.period_statistics(self.name, self._context, self.days(),
                                                   self.rebalances(), list(self.portfolios()))

    @cached_property
    def risk(self) -> pd.DataFrame:
        """At each rebalance: the name's contribution to and share of the
        fund's expected volatility, and of its expected tracking error
        against the comparator.

        Raises:
            Unavailable: Without the data store for a run that kept no risk
                for this model, or when no rebalance has enough returns
                before it for its model.
        """
        return risk.risk(self.name, self._fitted("name_risk"), self.days(), self.comparator())

    @cached_property
    def liquidity(self) -> pd.DataFrame:
        """At each rebalance: the fund's holding of the name, the name's
        average daily traded value and the days to sell the holding.

        Raises:
            Unavailable: If the run kept no traded values, or none in the
                window.
        """
        return risk.liquidity(self.name, liquidity_of(self._whole), self.days(),
                              self.rebalances())

    @cached_property
    def factor_exposures(self) -> pd.DataFrame:
        """At each rebalance: the risk model's exposure of the name to each
        factor, and in a global model its country, sector and currency.

        Raises:
            Unavailable: As `risk` is.
        """
        return factors.factor_exposures(self.name, self._fitted("name_exposures"), self.days())

    @cached_property
    def factor_betas(self) -> pd.DataFrame:
        """At each rebalance: the name's returns' beta to each factor over
        the rolling window before it, with its t-statistic, and the
        regression's R-squared.

        Raises:
            Unavailable: Without the data store, or when no rebalance has the
                window's days before it.
        """
        context = self._whole

        try:
            factor_returns = context.factor_analytics.factor_returns()
        except CalculationError as error:
            raise Unavailable(TOO_SHORT, str(error)) from error

        return factors.factor_betas(self.name, self._returns(), factor_returns, self._within(),
                                    context.options.rolling.window, context.run.risk_free_rate,
                                    context.run.periods_per_year)

    @cached_property
    def theme_exposures(self) -> pd.DataFrame:
        """At each rebalance: the name's score on each theme, 0 where it had
        none.

        Raises:
            Unavailable: If the run was kept before its themes were, or its
                data had no scores for the themes asked for.
        """
        settings = self._context.options.theme
        kept = kept_themes(self._context.run.tables, settings)

        return themes.theme_exposures(self.name, kept, settings, self._within())

    @cached_property
    def theme_betas(self) -> pd.DataFrame:
        """At each rebalance: the name's returns' beta to the market and to
        each theme over the rolling window before it, with its t-statistic,
        and the regression's R-squared.

        Raises:
            Unavailable: As `theme_exposures` is, without the data store, or
                when no rebalance has the window's days before it.
        """
        context = self._whole
        settings = context.options.theme
        kept_themes(context.run.tables, settings)

        try:
            theme_returns = context.theme_returns.theme_returns()
        except CalculationError as error:
            raise Unavailable(TOO_SHORT, str(error)) from error

        return themes.theme_betas(self.name, self._returns(), theme_returns, settings,
                                  self._within(), context.options.rolling.window,
                                  context.run.risk_free_rate, context.run.periods_per_year)

    @cached_property
    def style(self) -> pd.DataFrame:
        """At each rebalance: where the name sat in the style box, and
        whether it moved cell.

        Raises:
            Unavailable: If the run was kept before its characteristics
                were.
        """
        # BN-472.
        return characteristics.style_positions(self.name, self._whole, self.days())

    @cached_property
    def key_data(self) -> pd.DataFrame:
        """At each rebalance: the name's reference fields, market cap and
        traded value, and with the data store its name and free float.

        Raises:
            Unavailable: If the run kept no reference.
        """
        return characteristics.key_data(self.name, self._whole, self.days())

    @cached_property
    def corporate_actions(self) -> pd.DataFrame:
        """Each corporate action on the name over the window, as the run
        applied it.

        Raises:
            Unavailable: If the run was kept before its actions were.
        """
        return characteristics.corporate_actions(self.name, self._context.run.tables,
                                                 self.days())

    @cached_property
    def trades(self) -> pd.DataFrame:
        """Every trade in the name over the window, and why it was made.

        Raises:
            Unavailable: If the run was kept before its trades were.
        """
        # BN-473.
        return trading.trades(self.name, self._context.run.tables, self.days())

    @cached_property
    def events(self) -> pd.DataFrame:
        """What happened to the name over the window, oldest first: added
        to and removed from the fund and the index, capped, screened out
        and its corporate actions."""
        return trading.events(self.name, self._context.run.tables, self.days(),
                              self.portfolios(), self._context.options.selection.near_miss)

    @cached_property
    def selection(self) -> pd.DataFrame:
        """At each rebalance: each threshold each eligibility rule tested
        the name against, its value, its margin and whether it passed.

        Raises:
            Unavailable: If the run was kept before its margins were.
        """
        # BN-474; BN-485 the near miss.
        return selection.selection(self.name, self._context.run.tables, self.days(),
                                   self._context.options.selection.near_miss)

    def comparator(self) -> str | None:
        """The comparator active figures are measured against: the one
        given, else the one the analysis tracks."""
        against: str | None = self._against or self._context.tracked

        return against

    def rebalances(self) -> list[pd.Timestamp]:
        """The run's rebalances."""
        reference = self._context.run.tables.get(REFERENCE)

        if reference is None or reference.empty:
            return []

        return sorted(pd.Timestamp(day) for day in reference.index.get_level_values(0).unique())

    def _within(self) -> list[pd.Timestamp]:
        """The run's rebalances in the analysis window."""
        days = self.days()

        return [day for day in self.rebalances() if days[0] <= day <= days[-1]]

    def _returns(self) -> pd.Series:
        """The name's daily returns the run kept; none when it kept none."""
        returns = self._whole.run.tables[NAME_RETURNS]
        returns = returns.set_axis(returns.columns.astype(str), axis=1)

        return returns[self.name] if self.name in returns.columns else pd.Series(dtype=float)

    def days(self) -> pd.DatetimeIndex:
        """The analysis window's days, or `Unavailable` when it has none."""
        found = pd.DatetimeIndex(self._context.performance.returns.index)

        if not len(found):
            raise Unavailable(TOO_SHORT)

        return found

    def portfolios(self) -> dict[str, pd.DataFrame]:
        """Each portfolio's daily weights the run kept, by portfolio."""
        tables = self._context.run.tables
        found = {book: tables.get(table_name) for book, table_name in PORTFOLIOS.items()}

        return {book: held for book, held in found.items()
                if held is not None and not held.empty}

    def _fitted(self,
                table: str) -> pd.DataFrame:
        """A table of the risk model's work at every rebalance
        (`Context.name_risk`, `Context.name_exposures`)."""
        try:
            found: pd.DataFrame = getattr(self._whole, table)
        except CalculationError as error:
            raise Unavailable(TOO_SHORT, str(error)) from error

        return found

    def __repr__(self) -> str:
        return f"Profile({self.name!r}: {', '.join(self.parts)})"


__all__ = ["ACTIVE", "BY", "LABELS", "Profile", "columns_of", "liquidity_dates", "liquidity_of"]
