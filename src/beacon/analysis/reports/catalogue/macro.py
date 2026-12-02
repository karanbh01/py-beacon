# src/beacon/analysis/reports/catalogue/macro.py
"""
The macro model's statistics, and what a name's profile, the beta
attribution and the instrument table read it through: the fund's betas to
the market and the macro factors on weekly returns, and every name's shrunk
betas at a rebalance (`beacon.analysis.risk.macro_model`).

Each is unavailable without the data store, which the factors' series are
read from, or when the data has none of them.
"""
# BN-499.
import pandas as pd

from ....exceptions import CalculationError
from ...attribution.betas import rebalance_in
from ...panels import REFERENCE
from ...risk import macro_model
from ...risk.macro_returns import MacroReturns
from ...risk.shrinkage import sectors_by_rebalance
from ..context import Context
from ..statistics import NO_MACRO, TOO_SHORT, Summarised, Unavailable

SETTINGS = ("macro.factors",)
# What a name's betas also read: its window and its shrinkage.
NAME_SETTINGS = (*SETTINGS, "macro.weeks", "betas.shrinkage", "exposures.sector_field")


def macro_of(context: Context) -> MacroReturns:
    """The run's macro returns, or `Unavailable` without the data store or
    when its data has none of the factors' series."""
    found = context.macro_returns

    if not found.available():
        raise Unavailable(NO_MACRO)

    return found


def betas(context: Context) -> Summarised:
    """The fund's weekly returns over the risk-free rate regressed on the
    market's and every macro factor's together over the run: a row for the
    intercept (``alpha``), the market and each factor by name, each
    coefficient with its standard error and t-statistic; its summary gives
    the R-squared, the weeks fitted on (``observations``) and each factor's
    label by name (``labels``)."""
    macro = macro_of(context)
    found = macro_model.regression(macro)

    return Summarised(found.coefficients, {"r_squared": found.r_squared,
                                           "observations": found.observations,
                                           "labels": macro.labels})


def name_betas_on(context: Context,
                  day: pd.Timestamp) -> pd.DataFrame:
    """Every name's macro betas over the options' weeks to the rebalance on
    *day*, a row a name: shrunk toward its sector's, its peers the factor
    model's universe that day, as a name's profile gives them, unless the
    analysis options do not shrink them; worked out once a rebalance.

    Raises:
        Unavailable: As `macro_of` does.
        CalculationError: If fewer than the window's weeks end by *day*.
    """
    macro = macro_of(context)
    options = context.options
    weeks, field = options.macro.weeks, options.exposures.sector_field

    def build() -> pd.DataFrame:
        if not options.betas.shrinkage:
            return macro_model.name_betas(macro, day, weeks)

        sectors = sectors_by_rebalance(context.run.tables.get(REFERENCE), field)

        return macro_model.name_betas(macro, day, weeks,
                                      sectors.get(day, pd.Series(dtype=object)),
                                      context.factor_analytics.universe_on(day))

    found: pd.DataFrame = context.kept(("macro_name_betas", day, weeks, field,
                                        options.betas.shrinkage), build)

    return found


def last_name_betas(context: Context) -> pd.DataFrame:
    """Every name's macro betas at the last rebalance on or before the
    window's end, as `name_betas_on` gives them.

    Raises:
        Unavailable: As `macro_of` does, or when no rebalance has the
            window's weeks before it.
    """
    reference = context.run.tables.get(REFERENCE)
    dates = ([] if reference is None or reference.empty
             else sorted(pd.Timestamp(day) for day in reference.index.get_level_values(0).unique()))
    day = rebalance_in(dates, context.window()[1])

    if day is None:
        raise Unavailable(TOO_SHORT, "The run has no rebalance in the window.")

    try:
        return name_betas_on(context, day)
    except CalculationError as error:
        raise Unavailable(TOO_SHORT, str(error)) from error


__all__ = ["NAME_SETTINGS", "SETTINGS", "betas", "last_name_betas", "macro_of", "name_betas_on"]
