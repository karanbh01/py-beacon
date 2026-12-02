# src/beacon/analysis/risk/macro_returns.py
"""
The macro model's weekly series: the market's return and each macro factor's
figure, the fund's and each name's return over the risk-free rate, and any
other daily figures, summed into the same weeks.

    macro = MacroReturns(run, source, MacroSettings(), market)
    macro.macro_returns()     # a row a week: the market's, then each factor's
    macro.name_returns()      # each name's weekly return over the risk-free rate
    macro.fund_returns()      # the fund's
    macro.weekly(daily)       # any daily figures summed into the same weeks

**Weeks.** A week ends on a Friday, or on its last session of the run when
the Friday is not one, and is dated by that session. Every series' figure
for a week is the sum of its daily figures dated after the week before's end
and up to its own: **a weekly return is the week's daily returns added up**,
not compounded, and a change in a yield or a spread is the week's daily
changes added up, the change from the last week's end. Summing keeps every
weekly figure linear in the days, so the names' weekly contributions add up
to the fund's weekly return exactly, as the beta attribution needs. The
figures dated on or before the run's first day are left out. A series is
blank before the week of its first figure and after the week of its last,
and 0 in a week between with none.

**The factors** are read from the run's data, each identifier's ``CLOSE``
as an FX pair's is, point in time: a week's figure reads only closes dated
up to its end. A ``change`` is the close less the close before; a
``spread_change`` the same of the first identifier's close less the
second's, on the days both have one; a ``return`` the close over the close
before, less 1. A factor with an identifier the data has no closes for is
left out, with a warning.

**The market** is the thematic model's: the daily return of the factor
model's universe, each name weighted by its market cap
(`beacon.analysis.risk.theme_returns`).
"""
# BN-499, agreed with Karan on 2026-12-01: market-traded series, weekly,
# summed so the beta attribution stays exact.
import logging
from collections.abc import Callable
from typing import cast

import numpy as np
import pandas as pd

from ...data.fetcher import DataFetcher
from ...data.prices import PRICE_COLUMN
from ...exceptions import CalculationError
from ...risk.model import MARKET_FACTOR
from ..data import RunData
from ..panels import NAME_RETURNS
from ..performance import formulas
from .macro_settings import CHANGE, SPREAD_CHANGE, MacroSettings

LOGGER = logging.getLogger(__name__)

# The calendar days before the run's first a factor's closes are read from,
# so its first daily figure in the run has a close before it.
LOOKBACK_DAYS = 31
# A week ends on a Friday.
WEEK = "W-FRI"


class MacroReturns:
    """The macro model's weekly series over a run.

    Args:
        run: The run, whose sessions the weeks are cut from.
        source: The data the run read, which the factors' series are read
            from.
        settings: The factors and the window.
        market: Gives the market's daily return; called when first needed.
    """

    def __init__(self,
                 run: RunData,
                 source: DataFetcher,
                 settings: MacroSettings,
                 market: Callable[[], pd.Series]):
        self.run = run
        self.source = source
        self.settings = settings
        self._market = market
        self._closes: dict[str, pd.Series] | None = None
        self._returns: pd.DataFrame | None = None
        self._names: pd.DataFrame | None = None

    def available(self) -> list[str]:
        """The factors the data has every series of, in order."""
        closes = self._read()

        return [name for name, (identifiers, _) in self.settings.series.items()
                if all(identifier in closes for identifier in identifiers)]

    @property
    def labels(self) -> dict[str, str]:
        """The market's and each available factor's label, by name."""
        labels = self.settings.labels

        return {MARKET_FACTOR: "Market", **{name: labels[name] for name in self.available()}}

    def days(self) -> pd.DatetimeIndex:
        """The run's sessions."""
        return pd.DatetimeIndex(self.run.returns.index).sort_values()

    def week_ends(self) -> pd.DatetimeIndex:
        """The last session of each of the run's weeks."""
        return week_ends(self.days())

    def weekly(self,
               daily: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        """*daily* figures summed into the run's weeks (`weekly_sums`)."""
        days = self.days()

        if not len(days):
            raise CalculationError("Macro returns", "the run has no sessions")

        return weekly_sums(daily, week_ends(days), days[0])

    def macro_returns(self) -> pd.DataFrame:
        """Each week's market return and each factor's figure, by name, the
        market first, dated by the week's last session.

        Raises:
            CalculationError: If the data has none of the factors' series,
                or the market cannot be measured.
        """
        if self._returns is None:
            self._returns = self._measured()

        return self._returns

    def name_returns(self) -> pd.DataFrame:
        """Each name's weekly return over the risk-free rate, from the
        run's daily name returns, a column a name."""
        if self._names is None:
            returns = self.run.tables[NAME_RETURNS].sort_index()
            returns = returns.set_axis(returns.columns.astype(str), axis=1)
            self._names = cast(pd.DataFrame, self._excess(returns))

        return self._names

    def fund_returns(self) -> pd.Series:
        """The fund's weekly return over the risk-free rate."""
        return cast(pd.Series, self._excess(self.run.returns.astype(float)))

    def _excess(self,
                daily: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        """*daily* returns less the daily risk-free rate, summed weekly."""
        rate = formulas.daily_rate(self.run.risk_free_rate, self.run.periods_per_year)

        return self.weekly(daily - rate)

    def _measured(self) -> pd.DataFrame:
        """The market's and every available factor's weekly figures."""
        names = self.available()

        if not names:
            raise CalculationError("Macro returns", "the data has none of the macro series")

        closes = self._read()
        series = self.settings.series
        daily = {MARKET_FACTOR: self._market()}

        for name in names:
            identifiers, measure = series[name]
            daily[name] = daily_figures([closes[identifier] for identifier in identifiers],
                                        measure)

        return cast(pd.DataFrame, self.weekly(pd.DataFrame(daily)))

    def _read(self) -> dict[str, pd.Series]:
        """Each factor identifier's closes the data has, read once, from a
        month before the run's first session to its last."""
        if self._closes is None:
            self._closes = self._closes_read()
            missing = [name for name, (identifiers, _) in self.settings.series.items()
                       if not all(identifier in self._closes for identifier in identifiers)]

            if missing:
                LOGGER.warning("The macro model leaves out %s: the data has no closes for "
                               "their series.", ", ".join(missing))

        return self._closes

    def _closes_read(self) -> dict[str, pd.Series]:
        days = self.days()

        if not len(days):
            return {}

        held = set(self.source.identifiers)
        start = str((days[0] - pd.Timedelta(days=LOOKBACK_DAYS)).date())
        end = str(days[-1].date())
        wanted = dict.fromkeys(identifier for identifiers, _ in self.settings.series.values()
                               for identifier in identifiers)
        found = {}

        for identifier in wanted:
            frame = (self.source.fetch_market_data(identifier, start, end)
                     if identifier in held else pd.DataFrame())

            if frame.empty or PRICE_COLUMN not in frame.columns:
                continue

            closes = frame[PRICE_COLUMN].astype(float).dropna()
            closes.index = pd.DatetimeIndex(closes.index)

            if not closes.empty:
                found[identifier] = closes.sort_index()

        return found


def daily_figures(closes: list[pd.Series],
                  measure: str) -> pd.Series:
    """A factor's daily figures from its series' *closes*, as *measure*
    says, each dated by its later close."""
    if measure == SPREAD_CHANGE:
        both = pd.concat(closes[:2], axis=1, join="inner").dropna()
        level = both.iloc[:, 0] - both.iloc[:, 1]

        return level.diff().iloc[1:]

    series = closes[0]

    if measure == CHANGE:
        return series.diff().iloc[1:]

    found = (series / series.shift(1) - 1.0).iloc[1:]

    return found.replace([np.inf, -np.inf], np.nan)


def week_ends(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last of *days* in each week to Friday, in order."""
    days = pd.DatetimeIndex(days).sort_values().unique()

    if not len(days):
        return days

    weeks = days.to_period(WEEK)
    last = np.append(weeks[1:] != weeks[:-1], True)

    return days[last]


def weekly_sums(daily: pd.DataFrame | pd.Series,
                ends: pd.DatetimeIndex,
                start: pd.Timestamp) -> pd.DataFrame | pd.Series:
    """*daily* figures dated after *start* summed into the weeks ending on
    *ends*: a figure counts in the first week ending on or after its date,
    and one after the last week is left out. A column is blank before the
    week of its first figure and after the week of its last, and 0 in a
    week between with none."""
    frame = daily.to_frame() if isinstance(daily, pd.Series) else daily
    frame = frame.sort_index()
    dates = pd.DatetimeIndex(frame.index)
    frame = frame.loc[(dates > start) & (dates <= ends[-1])]

    # The first week end on or after each day, never a week before it.
    weeks = ends[ends.searchsorted(pd.DatetimeIndex(frame.index), side="left")]
    sums = frame.groupby(weeks).sum(min_count=1).reindex(ends)
    inside = sums.ffill().notna() & sums.bfill().notna()
    found = sums.fillna(0.0).where(inside)
    found.index = pd.DatetimeIndex(ends)

    return found.iloc[:, 0].rename(daily.name) if isinstance(daily, pd.Series) else found


__all__ = ["MacroReturns", "daily_figures", "week_ends", "weekly_sums"]
