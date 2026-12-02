# src/beacon/analysis/reports/catalogue/macro_risk.py
"""
The macro model's risk statistics: its expected risk at each rebalance,
split into the market, the macro factors and specific; each name's and each
factor's contribution to it at the last rebalance; the factors'
correlations with the effective number of macro bets; and the forecast
check and bias statistic (`beacon.analysis.risk.macro_risk`).

A forecast of its own, beside the factor risk model's and the thematic
model's, which it does not add up with. Unavailable as the macro statistics
are: without the data store, when the data has none of the factors' series,
or when no rebalance has the window's weeks to it.
"""
# BN-501.
from collections.abc import Callable

from ...risk.macro_risk import MacroRisk
from ..context import Context
from ..statistics import FIGURES, TABLE, StatisticSpec
from .macro import macro_of
from .model_risk import ModelRisk

MACRO_RISK = "macro_risk"

SETTINGS = ("macro.factors", "macro.weeks", "macro.half_life", "betas.shrinkage",
            "exposures.sector_field", "window.tracked")


def macro(context: Context) -> MacroRisk:
    """The run's macro model, or `Unavailable` without the data store or
    when its data has none of the factors' series."""
    macro_of(context)

    return context.macro_risk


def _labels(context: Context) -> dict[str, str]:
    """The market's and each macro factor's label, by name."""
    return context.macro_returns.labels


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


__all__ = ["MACRO", "SETTINGS", "macro", "statistics"]
