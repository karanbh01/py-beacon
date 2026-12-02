# src/beacon/analysis/reports/catalogue/thematic.py
"""
The thematic model's risk statistics: its expected risk at each rebalance,
split into the market, the themes and specific; each name's and each
factor's contribution to it at the last rebalance; and the themes'
correlations with the effective number of theme bets
(`beacon.analysis.risk.thematic_risk`).

A forecast of its own, beside the factor risk model's, which does not add
up with it. Unavailable as the theme statistics are: for a run kept before
its themes were, whose data had no scores for the themes, without the data
store, or too short for the model's window.
"""
# BN-500. BN-501: the calculations moved to model_risk, shared with the
# macro model's.
from collections.abc import Callable

from ...risk.thematic_risk import ThematicRisk
from ..context import Context
from ..statistics import FIGURES, TABLE, StatisticSpec
from .model_risk import ModelRisk, against
from .themes import kept_themes

THEMATIC_RISK = "thematic_risk"

SETTINGS = ("rolling.window", "theme.themes", "theme.basket", "theme.half_life",
            "betas.shrinkage", "exposures.sector_field", "window.tracked")


def thematic(context: Context) -> ThematicRisk:
    """The run's thematic model, or `Unavailable` when it kept no scores for
    the themes, checked before the data store is read."""
    kept_themes(context.run.tables, context.options.theme)

    return context.thematic_risk


def _labels(context: Context) -> dict[str, str]:
    """Each theme's label, by code."""
    return context.options.theme.labels


THEMATIC = ModelRisk(thematic, _labels, "thematic",
                     "The run has no rebalance with the thematic model's window of theme "
                     "returns before it.")

risk = THEMATIC.risk
contributions = THEMATIC.contributions
group_contributions = THEMATIC.group_contributions
correlation = THEMATIC.correlation
forecast_check = THEMATIC.forecast_check
bias_test = THEMATIC.bias_test


def statistics(stat: Callable[..., StatisticSpec]) -> list[StatisticSpec]:
    """The thematic model's risk statistics, in order, each made by *stat*
    (the risk statistics' maker: id, label, category, kind, description,
    calculation and details)."""
    return [
        stat("thematic_risk", "Thematic expected risk", THEMATIC_RISK, TABLE, "From the "
             "thematic model at each rebalance, the volatility and tracking error, each split "
             "into the market, the themes and specific.", risk, unit="fraction",
             settings=SETTINGS),
        stat("thematic_risk_contributions", "Thematic risk contributions", THEMATIC_RISK,
             TABLE, "Each name's marginal contribution, contribution and share of the thematic "
             "model's expected risk at the last rebalance, with the market's and each "
             "theme's.", contributions, settings=SETTINGS),
        stat("theme_correlation", "Theme correlation and bets", THEMATIC_RISK, TABLE, "The "
             "themes' correlations the thematic model implies at each rebalance, and the "
             "effective number of independent theme bets.", correlation, unit="ratio",
             settings=SETTINGS),
        # As the factor model's forecast_check and bias_test are.
        stat("thematic_forecast_check", "Thematic forecast against what followed",
             THEMATIC_RISK, TABLE, "Each rebalance's expected volatility and tracking error "
             "from the thematic model beside those measured until the next rebalance, and the "
             "measured over the expected.", forecast_check, settings=SETTINGS),
        stat("thematic_bias_test", "Thematic bias statistic", THEMATIC_RISK, FIGURES, "The "
             "spread of daily returns over the thematic model's forecast in force: 1 when the "
             "forecasts were right on average, above 1 when they ran low, below 1 when they "
             "ran high.", bias_test, unit="ratio", settings=SETTINGS, figure_names=("field",)),
    ]


__all__ = ["SETTINGS", "THEMATIC", "against", "statistics", "thematic"]
