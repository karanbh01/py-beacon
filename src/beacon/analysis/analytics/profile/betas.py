# src/beacon/analysis/analytics/profile/betas.py
"""A name's profile's betas from regressions on its own returns: to the
factors, to the market and the themes, and to the market and the macro
factors, at each rebalance, each shrunk toward its sector's unless the
analysis options say not."""
# BN-499: moved out of the profile's own module, unchanged, to keep it to
# size as the macro model's betas join the factors' and the themes'.
from functools import cached_property

import pandas as pd

from ....exceptions import CalculationError
from ...reports.catalogue.macro import macro_of
from ...reports.catalogue.themes import kept_themes
from ...reports.statistics import TOO_SHORT, Unavailable
from . import factors, themes
from .window import RunWindow


class BetaParts(RunWindow):
    """The parts of a name's profile that are its regression betas."""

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
                                    context.run.periods_per_year,
                                    self._peers("factors", factor_returns))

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
                                  context.run.risk_free_rate, context.run.periods_per_year,
                                  self._peers("themes", theme_returns))

    @cached_property
    def macro_betas(self) -> pd.DataFrame:
        """At each rebalance: the name's weekly returns' beta to the market
        and to each macro factor over the macro options' weeks before it,
        with its t-statistic, and the regression's R-squared.

        Raises:
            Unavailable: Without the data store, when the data has none of
                the macro factors' series, or when no rebalance has the
                window's weeks before it.
        """
        context = self._whole
        macro = macro_of(context)
        weeks = context.options.macro.weeks

        try:
            regressors = macro.macro_returns()
            returns = macro.name_returns()
        except CalculationError as error:
            raise Unavailable(TOO_SHORT, str(error)) from error

        mine = returns[self.name] if self.name in returns.columns else pd.Series(dtype=float)

        return factors.macro_betas(self.name, mine, regressors, macro.labels, self._within(),
                                   weeks, self._peers("macro", regressors, returns, weeks))


__all__ = ["BetaParts"]
