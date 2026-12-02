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
# BN-500.
from collections.abc import Callable
from typing import Any

import pandas as pd

from ...risk.contributions import PORTFOLIOS
from ...risk.thematic_risk import SPECIFIC, ThematicRisk
from ..context import Context
from ..statistics import FIGURES, TABLE, TOO_SHORT, StatisticSpec, Summarised, Unavailable
from .themes import kept_themes

THEMATIC_RISK = "thematic_risk"

SETTINGS = ("rolling.window", "theme.themes", "theme.basket", "theme.half_life",
            "betas.shrinkage", "exposures.sector_field", "window.tracked")


def thematic(context: Context) -> ThematicRisk:
    """The run's thematic model, or `Unavailable` when it kept no scores for
    the themes, checked before the data store is read."""
    kept_themes(context.run.tables, context.options.theme)

    return context.thematic_risk


def against(context: Context) -> str | None:
    """The tracked comparator, when the run kept its weights; else None."""
    tracked = context.tracked
    kept = tracked is not None and not context.run.tables.get(PORTFOLIOS[tracked],
                                                              pd.DataFrame()).empty

    return tracked if kept else None


def _dates(found: ThematicRisk) -> list[pd.Timestamp]:
    """The rebalances with a model, or `Unavailable` when there is none."""
    dates = found.dates()

    if not dates:
        raise Unavailable(TOO_SHORT, "The run has no rebalance with the thematic model's "
                                     "window of theme returns before it.")

    return dates


def risk(context: Context) -> Summarised:
    """The expected risk at each rebalance (`ThematicRisk.summary`), its
    summary giving each theme's label by its code."""
    found = thematic(context)
    _dates(found)
    chosen = against(context)
    table = context.kept(("thematic", chosen), lambda: found.summary(against=chosen))

    return Summarised(table, {"labels": context.options.theme.labels})


def contributions(context: Context) -> Summarised:
    """Each name's contribution at the last rebalance, against the tracked
    comparator when there is one; its summary gives the rebalance, the
    comparator, the volatility (or tracking error) and the market's, each
    theme's and the specific part's exposure, contribution and share."""
    found = thematic(context)
    day = _dates(found)[-1]
    chosen = against(context)
    factors = found.factor_contributions(day, against=chosen)
    total = float(factors["contribution"].sum())
    parts = factors.drop(SPECIFIC)
    summary: dict[str, Any] = {
        "date": day, "against": chosen,
        "tracking_error" if chosen else "volatility": total,
        "factors": {factor: row.to_dict() for factor, row in parts.iterrows()},
        "specific": factors.loc[SPECIFIC, ["contribution", "share"]].to_dict(),
        "labels": context.options.theme.labels}

    return Summarised(found.contributions(day, against=chosen), summary)


def group_contributions(context: Context,
                        field: str) -> pd.DataFrame:
    """The contributions at the last rebalance added up by *field*."""
    found = thematic(context)
    day = _dates(found)[-1]
    table = found.group_contributions(day, field, against=against(context))

    if table.index.isin(["Unknown"]).all():
        raise ValueError(f"The run's names were not kept with a {field} field.")

    return table


def correlation(context: Context) -> Summarised:
    """The themes' correlations and the effective number of theme bets at
    each rebalance, its summary giving each theme's label by its code."""
    found = thematic(context)
    _dates(found)

    return Summarised(found.correlations(against=against(context)),
                      {"labels": context.options.theme.labels})


def forecast_check(context: Context) -> pd.DataFrame:
    """Each rebalance's expected thematic volatility, and tracking error
    against the tracked comparator, beside those measured until the next
    rebalance (`ThematicRisk.forecast_check`)."""
    found = thematic(context)
    _dates(found)

    return found.forecast_check(against=against(context))


def bias_test(context: Context) -> dict[str, float | None]:
    """The bias statistic of the expected thematic volatility, and of the
    tracking error against the tracked comparator
    (`ThematicRisk.bias_statistics`)."""
    found = thematic(context)
    _dates(found)

    return found.bias_statistics(against=against(context))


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
