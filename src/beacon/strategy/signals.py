# src/beacon/strategy/signals.py
"""
Signals: what an active strategy believes about each name, as a score.

    FieldSignal(data.features.fundamentals.earnings_yield)
    Momentum(lookback_days=252, skip_days=21)
    Growth(data.features.fundamentals.revenue)
    ReturnOnEquity()
    FunctionSignal(my_function, higher_is_better=False)

A signal gives each candidate a value at a rebalance. The values are turned
into **scores**: standardised across the candidates (mean 0, standard
deviation 1), capped at 3 either side so one outlier cannot dominate, and
negated when lower is better. A name with no value scores 0, so it is held
neither over nor under on the signal's account.
"""
# BN-280, phase 7 of decisions/0006.
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

import numpy as np
import pandas as pd

from ..catalogue import SIGNAL, register
from ..data.fetcher import DataFetcher
from ..expressions.core import Field
from ..expressions.namespaces import data
from ..expressions.resolve import numbers_of
from .base import StrategyContext, trailing_returns

# How far either side of the mean a score may go, in standard deviations.
SCORE_LIMIT = 3.0


class Signal(ABC):
    """A value for each name at a rebalance.

    Args:
        higher_is_better: Whether a larger value is a stronger case to hold
            the name.
    """

    def __init__(self,
                 higher_is_better: bool = True):
        self.higher_is_better = higher_is_better

    @property
    def name(self) -> str:
        """How the run's record names this signal."""
        return type(self).__name__

    @abstractmethod
    def values(self,
               names: list[str],
               date: pd.Timestamp,
               context: StrategyContext) -> dict[str, float | None]:
        """Each name's value on *date*, None where it has none."""

    def scores(self,
               names: list[str],
               date: pd.Timestamp,
               context: StrategyContext) -> dict[str, float]:
        """Each name's standardised score on *date*."""
        scored = standardised(self.values(names, date, context))

        return scored if self.higher_is_better else {name: -score
                                                     for name, score in scored.items()}


@register(SIGNAL, "Field")
class FieldSignal(Signal):
    """A field's value: a market column, a reference value or a feature.

    Args:
        field: The field, such as ``data.features.fundamentals.earnings_yield``.
        higher_is_better: Whether a larger value is better.
    """

    # The shapes the editor renders these in (BN-330).
    PARAM_SCHEMAS: ClassVar[dict[str, str]] = {"field": "FieldNode"}

    def __init__(self,
                 field: Field,
                 higher_is_better: bool = True):
        super().__init__(higher_is_better)
        self.field = field

    def values(self,
               names: list[str],
               date: pd.Timestamp,
               context: StrategyContext) -> dict[str, float | None]:
        # BN-387: read for every name at once, the same answers as one by one.
        return numbers_of(self.field, list(names), date, context.fetcher,
                          currency=context.currency)

    @property
    def name(self) -> str:
        return f"FieldSignal({self.field.namespace}.{self.field.name})"


class FunctionSignal(Signal):
    """A value from a function of the name, the date and the data.

    Args:
        function: Called as ``function(name, date, fetcher)``; returns a
            number, or None when the name has no value.
        higher_is_better: Whether a larger value is better.
    """

    def __init__(self,
                 function: Callable[[str, pd.Timestamp, DataFetcher], float | None],
                 higher_is_better: bool = True):
        super().__init__(higher_is_better)
        self.function = function

    def values(self,
               names: list[str],
               date: pd.Timestamp,
               context: StrategyContext) -> dict[str, float | None]:
        return {name: _number(self.function(name, date, context.fetcher))
                for name in names}


@register(SIGNAL, "Momentum")
class Momentum(Signal):
    """Price momentum: the return over a lookback, leaving out the most
    recent days, where short-term reversal works against it.

    Args:
        lookback_days: Trading days the return is measured over.
        skip_days: The most recent trading days left out.

    Raises:
        ValueError: If *skip_days* is not below *lookback_days*.
    """

    def __init__(self,
                 lookback_days: int = 252,
                 skip_days: int = 21):
        if not 0 <= skip_days < lookback_days:
            raise ValueError("Momentum needs 0 <= skip_days < lookback_days.")

        super().__init__(higher_is_better=True)
        self.lookback_days = lookback_days
        self.skip_days = skip_days

    def values(self,
               names: list[str],
               date: pd.Timestamp,
               context: StrategyContext) -> dict[str, float | None]:
        returns = trailing_returns(names, date, context, self.lookback_days)
        window = returns.iloc[:len(returns) - self.skip_days] if self.skip_days else returns
        # Every name at once (BN-397), the same products as name by name: NaN
        # is skipped, which multiplies by one.
        counts = window.notna().sum() if not window.empty else pd.Series(dtype=int)
        growth = (1.0 + window).prod() if not window.empty else pd.Series(dtype=float)
        # Most of the window must be there for the return to mean anything.
        needed = (self.lookback_days - self.skip_days) // 2

        # Looked up in dicts (BN-416): in the Series it was most of momentum's
        # time at 6,000 names.
        counted, grown = counts.to_dict(), growth.to_dict()

        return {name: float(grown[name] - 1.0) if name in counted
                and counted[name] >= needed else None for name in names}


@register(SIGNAL, "Growth")
class Growth(Signal):
    """A field's growth: its value on the date over its value a year before,
    less 1, or over *years* years the yearly rate. Each is the value
    knowable on its own day. A name whose earlier value was zero or
    negative has none, as has one whose rate over several years would end
    below zero.

    Args:
        field: The field, such as ``data.features.fundamentals.eps``.
        years: The years the growth is measured over.
        higher_is_better: Whether faster growth is better.

    Raises:
        ValueError: If *years* is under 1.
    """

    PARAM_SCHEMAS: ClassVar[dict[str, str]] = {"field": "FieldNode"}

    def __init__(self,
                 field: Field,
                 years: int = 1,
                 higher_is_better: bool = True):
        if years < 1:
            raise ValueError(f"Growth is over a year or more, got {years}.")

        super().__init__(higher_is_better)
        self.field = field
        self.years = years

    def values(self,
               names: list[str],
               date: pd.Timestamp,
               context: StrategyContext) -> dict[str, float | None]:
        # BN-488: as the style box measures growth (`beacon.analysis.snapshots`).
        now = numbers_of(self.field, list(names), date, context.fetcher,
                         currency=context.currency)
        before = numbers_of(self.field, list(names), date - pd.DateOffset(years=self.years),
                            context.fetcher, currency=context.currency)

        return {name: _grown(now[name], before[name], self.years) for name in names}

    @property
    def name(self) -> str:
        return f"Growth({self.field.namespace}.{self.field.name}, {self.years})"


@register(SIGNAL, "ReturnOnEquity")
class ReturnOnEquity(Signal):
    """Return on equity: the ``roe`` fundamental where a name has one, else
    its earnings over its book value, which is its P/B over its P/E.

    Args:
        higher_is_better: Whether a higher return on equity is better.
    """

    # BN-488: the data need carry no return on equity of its own.
    ROE = data.features.fundamentals.roe
    PB_RATIO = data.features.fundamentals.pb_ratio
    PE_RATIO = data.features.fundamentals.pe_ratio

    def values(self,
               names: list[str],
               date: pd.Timestamp,
               context: StrategyContext) -> dict[str, float | None]:
        given, pb, pe = (numbers_of(field, list(names), date, context.fetcher,
                                    currency=context.currency)
                         for field in (self.ROE, self.PB_RATIO, self.PE_RATIO))

        return {name: given[name] if given[name] is not None else _over(pb[name], pe[name])
                for name in names}


def standardised(values: dict[str, float | None]) -> dict[str, float]:
    """Values as scores: standardised across the names that have one, capped
    at three standard deviations, and 0 for a name with none."""
    known = {name: value for name, value in values.items() if value is not None}
    numbers = np.array(list(known.values()), dtype=float)

    if len(numbers) < 2 or float(numbers.std()) == 0.0:
        return dict.fromkeys(values, 0.0)

    mean, spread = float(numbers.mean()), float(numbers.std())

    return {name: (float(np.clip((known[name] - mean) / spread, -SCORE_LIMIT, SCORE_LIMIT))
                   if name in known else 0.0)
            for name in values}


def _grown(now: float | None,
           before: float | None,
           years: int) -> float | None:
    """The growth from *before* to *now*, a yearly rate over *years*."""
    if now is None or before is None or before <= 0.0:
        return None

    ratio = now / before

    if years == 1:
        return ratio - 1.0

    return ratio ** (1.0 / years) - 1.0 if ratio > 0.0 else None


def _over(numerator: float | None,
          denominator: float | None) -> float | None:
    """*numerator* over *denominator*, or None."""
    if numerator is None or denominator is None or denominator == 0.0:
        return None

    return numerator / denominator


def _number(value: object) -> float | None:
    """A finite number, or None."""
    if isinstance(value, bool) or not isinstance(value, int | float | np.number):
        return None

    number = float(value)

    return number if math.isfinite(number) else None
