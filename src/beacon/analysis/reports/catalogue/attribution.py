# src/beacon/analysis/reports/catalogue/attribution.py
"""
The statistics of where the fund's return came from: by name and group,
against the tracked comparator, by Brinson-Fachler effect, by currency, by
factor, and the implementation breakdown of the tracking difference; and
where its betas came from, by name and group.
"""
# BN-398/BN-400; BN-495 the beta attribution; BN-499 the macro model's.
from collections.abc import Callable
from contextlib import suppress
from typing import Any

import pandas as pd

from ...attribution import betas
from ...attribution.betas import BETA, Regression
from ...attribution.contribution import AttributionResult
from ...attribution.effects import EffectsResult
from ...panels import REFERENCE
from ...performance import formulas
from ...performance.comparisons import aligned
from ...performance.themes import scores_on, theme_scores
from ...risk.contributions import PORTFOLIOS, RiskOverTime
from ...risk.factors import MINIMUM_DAYS
from ..context import Context
from ..statistics import (
    ATTRIBUTION,
    NO_GROUPING,
    TABLE,
    TOO_SHORT,
    StatisticSpec,
    Summarised,
    Unavailable,
)
from . import macro
from .risk import MODEL, long_enough
from .themes import kept_themes, rebalances

CATEGORY = "attribution"

NAME, GROUP = "name", "group"
GROUPING = ("attribution.grouping",)


def _contributions(read: Callable[[Context, str | None], AttributionResult]) -> Callable[
        [Context], Summarised]:
    """Contributions by name and, where the run kept the grouping field, by
    group, in one table with a ``level`` column."""
    def compute(context: Context) -> Summarised:
        by_name = read(context, None)
        tables = [by_name.to_frame().assign(level=NAME)]

        # Groups only for a run that kept the grouping field for its names.
        with suppress(KeyError):
            tables.append(read(context, context.options.attribution.grouping)
                          .to_frame().assign(level=GROUP))

        return Summarised(pd.concat(tables, ignore_index=True), _summary(by_name))

    return compute


def _summary(result: AttributionResult) -> dict[str, Any]:
    return {"start": result.start, "end": result.end, "total_return": result.total_return,
            "residual": result.residual, "cap_drag": result.cap_drag,
            "cost_drag": result.cost_drag}


def _effects(result: EffectsResult,
             prefix: str = "") -> dict[str, Any]:
    """An effects result's figures: its totals and each effect."""
    found = {"start": result.start, "end": result.end, "total_return": result.total_return,
             "explained": result.explained, "residual": result.residual,
             **{f"effect/{name}": value for name, value in result.effects.items()}}

    return {f"{prefix}{name}": value for name, value in found.items()}


def _brinson(context: Context) -> Summarised:
    start, end = context.window()

    try:
        found = context.attribution.brinson(context.options.attribution.grouping,
                                            context.require_tracked(), start, end)
    except KeyError as error:
        raise Unavailable(NO_GROUPING) from error

    # Each group's row, then its names' (BN-415), told apart by level.
    groups = found.groups.assign(level=GROUP, group=found.groups.index)
    names = found.names.reset_index(GROUP).assign(level=NAME)
    table = pd.concat([groups, names])

    return Summarised(table, {"start": found.start, "end": found.end,
                                     "fund_return": found.fund_return,
                                     "comparator_return": found.comparator_return,
                                     "active_return": found.active_return,
                                     "explained": found.explained, "residual": found.residual})


def _currency(context: Context) -> Summarised:
    start, end = context.window()
    found = context.attribution.currency(context.tracked, True, start, end)

    return Summarised(found.table, _effects(found))


def _factors(context: Context) -> Summarised:
    start, end = context.window()
    analytics = context.factor_analytics
    holdings = context.attribution.factors(analytics, context.tracked, "holdings", start, end)
    returns = context.attribution.factors(analytics, context.tracked, "returns", start, end)

    return Summarised(holdings.effects.rename("holdings").to_frame()
                      .join(returns.effects.rename("returns"), how="outer"),
                      {**_effects(holdings, "holdings/"), **_effects(returns, "returns/")})


def _implementation(context: Context) -> Summarised:
    start, end = context.window()
    found = context.attribution.implementation(context.require_tracked(), start, end)

    return Summarised(found.effects.rename("effect").to_frame(), _effects(found))


def _beta(context: Context) -> Summarised:
    """The fund's beta to the tracked comparator, as the relative ``beta``
    measures it over the window, split by name and group; the forecast from
    the risk model at the window's last rebalance, blank without one."""
    tracked = context.require_tracked()
    relative = context.relative()
    ours, theirs = relative.ours, relative.theirs

    if len(ours) < 3:
        raise Unavailable(TOO_SHORT, "The fund and the comparator share fewer than 3 days.")

    # A comparator that does not vary gives a beta of 0, as the relative
    # beta does, and so does each name's.
    varies = float(theirs.std()) > formulas.NEGLIGIBLE_SPREAD
    regressors = (theirs if varies else theirs * 0.0).rename(BETA).to_frame()
    active = (Regression(ours - theirs, regressors, tracked, theirs)
              if _kept(context, tracked) else None)
    over = _risk_model(context)
    figures = None if over is None else (
        lambda day: over.betas_to(day, tracked).rename(BETA).to_frame())
    day = betas.rebalance_in(_rebalances(context), context.window()[1])
    table, summary = betas.attribution(context.run, Regression(ours, regressors), active,
                                       figures, day, context.options.attribution.grouping)

    return Summarised(table, summary)


def _factor_betas(context: Context) -> Summarised:
    """The fund's betas to the market and every style factor, as
    ``factor_betas`` fits them, over the window, split by name and group; the
    forecast from the names' exposures at the window's last rebalance."""
    analytics = context.factor_analytics
    day = betas.rebalance_in(analytics.dates, context.window()[1])

    return _regressed(context, analytics.factor_returns(), analytics.exposures, day)


def _theme_betas(context: Context) -> Summarised:
    """The fund's betas to the market and every theme, as ``theme_betas``
    fits them, over the window, split by name and group; the forecast from
    the names' theme scores in force at the window's last rebalance."""
    settings = context.options.theme
    kept = kept_themes(context.run.tables, settings)
    returns = context.theme_returns.theme_returns()
    names = sorted({str(name) for table in PORTFOLIOS.values()
                    if (weights := context.run.tables.get(table)) is not None
                    for name in weights.columns})
    day = betas.rebalance_in(rebalances(context.run.tables, kept), context.window()[1])
    found = _regressed(context, returns,
                       lambda on: theme_scores(scores_on(kept, on), names, settings.codes), day)

    return Summarised(found.table, {**found.summary, "labels": settings.labels})


def _macro_betas(context: Context) -> Summarised:
    """The fund's betas to the market and every macro factor, as
    ``macro_betas`` fits them, on weekly returns over the weeks ending in the
    window, split by name and group; the forecast from the names' shrunk
    macro betas at the window's last rebalance."""
    found = macro.macro_of(context)
    day = betas.rebalance_in(_rebalances(context), context.window()[1])
    split = _regressed(context, found.macro_returns(),
                       lambda on: macro.name_betas_on(context, on), day, found.weekly)
    summary = {**split.summary, "labels": found.labels}
    summary["weeks"] = summary.pop("days")

    return Summarised(split.table, summary)


def _regressed(context: Context,
               regressors: pd.DataFrame,
               figures: betas.Figures,
               day: pd.Timestamp | None,
               summed: Callable[[Any], Any] | None = None) -> Summarised:
    """The fund's daily returns over the risk-free rate regressed on
    *regressors* over the window, split by name and group, and against the
    tracked comparator when the run kept its weights; each return summed
    into *regressors*' weeks first by *summed*, when given."""
    run = context.run
    start, end = context.window()
    rate = formulas.daily_rate(run.risk_free_rate, run.periods_per_year)
    per = summed or _as_given
    target, found = betas.window(per(run.returns - rate).dropna(), regressors, start, end)
    unit = "days" if summed is None else "weeks"

    if len(target) < MINIMUM_DAYS:
        raise Unavailable(TOO_SHORT, f"{len(target)} {unit} of fund and factor returns in "
                                     f"the window, fewer than {MINIMUM_DAYS}.")

    tracked = context.tracked
    active = None

    if tracked is not None and _kept(context, tracked):
        ours, theirs = aligned(run.returns, run.comparators[tracked])
        less, on = betas.window(per(ours - theirs).dropna(), regressors, start, end)
        active = Regression(less, on, tracked, per(theirs - rate).loc[less.index],
                            summed=summed)

    table, summary = betas.attribution(run, Regression(target, found, summed=summed), active,
                                       figures, day, context.options.attribution.grouping)

    return Summarised(table, summary)


def _as_given(returns: Any) -> Any:
    """*returns* as they are, daily."""
    return returns


def _kept(context: Context,
          comparator: str) -> bool:
    """Whether the run kept *comparator*'s weights."""
    table = context.run.tables.get(PORTFOLIOS.get(comparator, ""))

    return table is not None and not table.empty


def _risk_model(context: Context) -> RiskOverTime | None:
    """The run's risk model; None without the data store."""
    try:
        return context.risk_over_time
    except Unavailable:
        return None


def _rebalances(context: Context) -> list[pd.Timestamp]:
    """The run's rebalances: the days it kept its names' reference on."""
    reference = context.run.tables.get(REFERENCE)

    if reference is None or reference.empty:
        return []

    return sorted(pd.Timestamp(day) for day in reference.index.get_level_values(0).unique())


def statistics() -> list[StatisticSpec]:
    """The attribution statistics, in order."""
    def stat(id_: str,
             label: str,
             description: str,
             read: Callable[[Context], Any],
             settings: tuple[str, ...] = (),
             unit: str = "fraction") -> StatisticSpec:
        return StatisticSpec(id_, label, CATEGORY, TABLE, ATTRIBUTION, description, read,
                             unit=unit, settings=settings)

    return [
        stat("contribution", "Contribution by name and group", "Each name's and group's "
             "contribution to the return, Carino-linked.",
             _contributions(lambda context, field: context.attribution.contribution(
                 field=field, start=context.window()[0], end=context.window()[1])),
             settings=GROUPING),
        stat("active_attribution", "Active attribution", "Each name's and group's "
             "contribution to the return over the tracked comparator, from its active "
             "weight.", _contributions(lambda context, field: context.attribution.active(
                 context.require_tracked(), field, *context.window())),
             settings=(*GROUPING, "window.tracked")),
        stat("brinson", "Brinson-Fachler effects", "Allocation, selection and interaction "
             "by group, cash its own group, and each group's selection and interaction by "
             "name, linked over the run.", _brinson,
             settings=(*GROUPING, "window.tracked")),
        stat("beta_attribution", "Beta attribution", "The fund's beta to the tracked "
             "comparator by name and group: measured, adding up to the fund's beta, and "
             "forecast from the risk model at the last rebalance.", long_enough(_beta),
             settings=(*GROUPING, "window.tracked", *MODEL), unit="ratio"),
        stat("factor_beta_attribution", "Factor beta attribution", "The fund's betas to "
             "the market and the style factors by name and group: measured, adding up to "
             "its factor betas, and forecast from the names' exposures at the last "
             "rebalance.", long_enough(_factor_betas),
             settings=(*GROUPING, "window.tracked"), unit="ratio"),
        stat("theme_beta_attribution", "Theme beta attribution", "The fund's betas to the "
             "market and the themes by name and group: measured, adding up to its theme "
             "betas, and forecast from the names' theme scores at the last rebalance.",
             long_enough(_theme_betas),
             settings=(*GROUPING, "window.tracked", "theme.themes", "theme.basket"),
             unit="ratio"),
        stat("macro_beta_attribution", "Macro beta attribution", "The fund's betas to the "
             "market and the macro factors by name and group, on weekly returns: measured, "
             "adding up to its macro betas, and forecast from the names' shrunk macro betas "
             "at the last rebalance.", long_enough(_macro_betas),
             settings=(*GROUPING, "window.tracked", *macro.NAME_SETTINGS), unit="ratio"),
        stat("currency_attribution", "Currency attribution", "Local return, currency effect "
             "and cross term, by currency.", _currency, settings=("window.tracked",)),
        stat("factor_attribution", "Factor attribution", "The return explained by factor "
             "exposures, holdings-based and returns-based.", _factors,
             settings=("window.tracked",)),
        stat("implementation_breakdown", "Implementation breakdown", "The tracking difference "
             "split into cap and screens, drift, cash drag, equitisation, each cost, fees, "
             "withholding, creation fees and dividend treatment.", _implementation,
             settings=("window.tracked",)),
    ]
