# src/beacon/analysis/risk/macro_model.py
"""
The macro model's betas: the fund's weekly return over the risk-free rate,
and each name's, regressed with an intercept on the market's weekly return
and every macro factor's together (`beacon.analysis.risk.macro_returns`).

    regression(macro)                        # the fund's, over the whole run
    name_betas(macro, day, weeks=104)        # every name's, to a rebalance

The fund's betas are its own, never shrunk. A name's are fitted over the
*weeks* before a rebalance, the last week ending on or before it
(`weeks_to`), and shrunk toward its sector's
(`beacon.analysis.risk.shrinkage`) when its sectors are given, as a name's
profile shrinks its ``macro_betas``. The macro model's risk forecast
(`beacon.analysis.risk.macro_risk`) reads the same weeks.
"""
# BN-499, agreed with Karan on 2026-12-01.
from collections.abc import Sequence

import pandas as pd

from ...exceptions import CalculationError
from .factors import FactorRegression, regressed
from .macro_returns import MacroReturns
from .shrinkage import name_betas as fitted_betas

# The weeks in a year a weekly alpha is annualised by.
WEEKS_A_YEAR = 52
# The fewest weeks the fund's betas are fitted on.
MINIMUM_WEEKS = 20


def regression(macro: MacroReturns) -> FactorRegression:
    """The fund's weekly returns regressed on the market's and the macro
    factors' over the whole run: a row for the intercept (``alpha``), the
    market and each factor by name.

    Raises:
        CalculationError: If the fund and the factors share fewer than 20
            weeks of returns, or the data has none of the factors' series.
    """
    target, returns = paired(macro)

    return regressed(target, returns, WEEKS_A_YEAR)


def paired(macro: MacroReturns) -> tuple[pd.Series, pd.DataFrame]:
    """The fund's weekly returns over the risk-free rate and the macro
    returns, on the weeks both have.

    Raises:
        CalculationError: As `regression` does.
    """
    returns = macro.macro_returns().dropna()
    target = macro.fund_returns().dropna()
    weeks = target.index.intersection(returns.index)

    if len(weeks) < MINIMUM_WEEKS:
        raise CalculationError("Macro betas", f"{len(weeks)} weeks of fund and macro returns, "
                                              f"fewer than {MINIMUM_WEEKS}")

    return target.loc[weeks].astype(float), returns.loc[weeks]


def name_betas(macro: MacroReturns,
               day: pd.Timestamp,
               weeks: int,
               sectors: pd.Series | None = None,
               peers: Sequence[str] | None = None) -> pd.DataFrame:
    """Every name's betas to the market and each factor over the *weeks*
    weeks to *day*, a row a name, blank for one without them: shrunk toward
    its sector's by *sectors* (a name's sector, by name), its peers those of
    *peers*, when they are given; its own when *sectors* is None.

    Raises:
        CalculationError: If fewer than *weeks* weeks of macro returns end
            on or before *day*.
    """
    before = weeks_to(macro.macro_returns().dropna(), day)

    if len(before) < weeks:
        raise CalculationError("Macro betas", f"{len(before)} weeks of macro returns to "
                                              f"{day.date()}, fewer than {weeks}")

    returns = macro.name_returns()

    return fitted_betas(before, returns, list(returns.columns), weeks, sectors, peers)


def weeks_to(regressors: pd.DataFrame,
             day: pd.Timestamp) -> pd.DataFrame:
    """The weeks of *regressors* a rebalance on *day* reads: those ending on
    or before it. The rebalance's own week is in when it ends on the
    rebalance, a Friday or the week's last session, since the portfolio is
    held at that day's close; otherwise its week ends after it and is
    out."""
    # BN-501: one rule for a name's macro betas and the risk forecast, so
    # the forecast's B is the profile's betas.
    return regressors.loc[regressors.index <= day]


__all__ = ["MINIMUM_WEEKS", "WEEKS_A_YEAR", "name_betas", "paired", "regression", "weeks_to"]
