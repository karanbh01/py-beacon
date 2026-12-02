# src/beacon/analysis/reports/catalogue/macro_risk.py
"""
The macro model's risk statistics: its expected risk at each rebalance,
split into the market, the macro factors and specific; each name's and each
factor's contribution to it at the last rebalance; the factors'
correlations with the effective number of macro bets; and the forecast
check and bias statistic (`beacon.analysis.risk.macro_risk`). And each
portfolio's exposures at each rebalance, which the risk statistics give
beside the factor and theme exposures.

A forecast of its own, beside the factor risk model's and the thematic
model's, which it does not add up with. Unavailable as the macro statistics
are: without the data store, when the data has none of the factors' series,
or when no rebalance has the window's weeks to it.
"""
# BN-501; BN-502 the exposures.
from collections.abc import Callable

import numpy as np
import pandas as pd

from ...data import BENCHMARK, INDEX
from ...performance.portfolio import FUND
from ...risk.macro_risk import MacroRisk
from ..context import Context
from ..statistics import FIGURES, RUN_PREDATES, TABLE, StatisticSpec, Summarised, Unavailable
from .build import ACTIVE, frame
from .macro import NAME_SETTINGS, macro_of
from .model_risk import ModelRisk, against

MACRO_RISK = "macro_risk"

SETTINGS = ("macro.factors", "macro.weeks", "macro.half_life", "betas.shrinkage",
            "exposures.sector_field", "window.tracked")
# The exposures read the names' betas alone, never the half-life.
EXPOSURE_SETTINGS = (*NAME_SETTINGS, "window.tracked")


def macro(context: Context) -> MacroRisk:
    """The run's macro model, or `Unavailable` without the data store or
    when its data has none of the factors' series."""
    macro_of(context)

    return context.macro_risk


def _labels(context: Context) -> dict[str, str]:
    """The market's and each macro factor's label, by name."""
    return context.macro_returns.labels


def exposures(context: Context) -> Summarised:
    """Each portfolio's exposure to the market and each macro factor at each
    rebalance with the model's window of weeks to it, ``<portfolio>/<x>``:
    its weights at the close times its names' macro betas, the fund's, the
    index's and the benchmark's, blank for one the run kept no weights for,
    and against the tracked comparator, when its weights were kept, the
    active ones; its summary gives each factor's label by name
    (``labels``)."""
    # BN-502: built from betas, a name having no macro characteristic to
    # score it on, as the factor and theme exposures are from scores.
    found = macro(context)
    dates = MACRO.dates(found)
    parts = {portfolio: _exposures_of(found, dates, portfolio)
             for portfolio in (FUND, INDEX, BENCHMARK)}
    fund = parts[FUND]

    if fund is None:
        raise Unavailable(RUN_PREDATES)

    chosen = against(context)

    if chosen is not None:
        parts[ACTIVE] = _exposures_of(found, dates, FUND, chosen)

    blank = pd.DataFrame(np.nan, index=fund.index, columns=fund.columns)
    table = pd.concat({portfolio: blank if part is None else part
                       for portfolio, part in parts.items()}, axis=1)

    return Summarised(frame(table), {"labels": _labels(context)})


def _exposures_of(found: MacroRisk,
                  dates: list[pd.Timestamp],
                  of: str,
                  against: str | None = None) -> pd.DataFrame | None:
    """A portfolio's exposures at each of *dates*, or None when the run kept
    no weights for it."""
    try:
        rows = {day: found.exposures(day, of, against) for day in dates}
    except KeyError:
        return None

    return pd.DataFrame.from_dict(rows, orient="index")


MACRO = ModelRisk(macro, _labels, MACRO_RISK,
                  "The run has no rebalance with the macro model's window of weeks to it.")


def statistics(stat: Callable[..., StatisticSpec]) -> list[StatisticSpec]:
    """The macro model's risk statistics, in order, each made by *stat* (the
    risk statistics' maker: id, label, category, kind, description,
    calculation and details)."""
    return [
        stat("macro_risk", "Macro expected risk", MACRO_RISK, TABLE, "From the macro model at "
             "each rebalance, the volatility and tracking error, each split into the market, "
             "the macro factors and specific.", MACRO.risk, unit="fraction", settings=SETTINGS),
        stat("macro_risk_contributions", "Macro risk contributions", MACRO_RISK, TABLE, "Each "
             "name's marginal contribution, contribution and share of the macro model's "
             "expected risk at the last rebalance, with the market's and each macro factor's.",
             MACRO.contributions, settings=SETTINGS),
        stat("macro_correlation", "Macro correlation and bets", MACRO_RISK, TABLE, "The macro "
             "factors' correlations the macro model implies at each rebalance, and the "
             "effective number of independent macro bets.", MACRO.correlation, unit="ratio",
             settings=SETTINGS),
        # As the factor model's forecast_check and bias_test are.
        stat("macro_forecast_check", "Macro forecast against what followed", MACRO_RISK,
             TABLE, "Each rebalance's expected volatility and tracking error from the macro "
             "model beside those measured until the next rebalance, and the measured over the "
             "expected.", MACRO.forecast_check, settings=SETTINGS),
        stat("macro_bias_test", "Macro bias statistic", MACRO_RISK, FIGURES, "The spread of "
             "daily returns over the macro model's forecast in force: 1 when the forecasts "
             "were right on average, above 1 when they ran low, below 1 when they ran high.",
             MACRO.bias_test, unit="ratio", settings=SETTINGS, figure_names=("field",)),
    ]


__all__ = ["EXPOSURE_SETTINGS", "MACRO", "SETTINGS", "exposures", "macro", "statistics"]
