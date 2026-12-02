# src/beacon/analysis/attribution/betas.py
"""
Where the fund's betas came from, by name and by group: its beta to the
tracked comparator, its betas to the market and the style factors, its betas
to the market and the themes, and its betas to the market and the macro
factors.

**Measured.** A regression's coefficients are linear in what it explains.
Each name's daily contribution to the fund's return (its weight at the close
before times its return that day) is regressed on the same series, over the
same days and with the same intercept, as the fund's own return is (each
week's contributions added up, where the fund's betas are fitted on weekly
returns summed from its daily ones); whatever else moved the fund (cash,
costs, futures, and the risk-free rate where the fund's return is taken over
it) is ``other``, the fund's return less the names'. The names'
coefficients and ``other``'s then add up to the fund's exactly. A group's is
the regression of its names' daily contributions, each day by the group the
name was in at the close before. On the active weights,
against the fund's return less the comparator's, they add up to the fund's
betas less the comparator's.

**Forecast.** At a rebalance, each name's weight at the close times its
figure: its beta to the comparator from the risk model, its exposure to each
style factor, its score on each theme, or its shrunk macro betas. On the
active weights they add up to the active figures. ``other`` has no forecast,
and is left blank.

    split(target, regressors, contributions)   # a measured split
    attribution(run, fund, active, figures, day, field)
"""
# BN-495. Agreed with Karan on 2026-12-01.
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ...data.base import as_of_position
from ...exceptions import CalculationError
from ..data import RunData
from ..risk.contributions import OTHER, daily_contributions, weights_on
from ..risk.factors import regressed
from .groups import UNKNOWN, by_group, memberships

FUND, ACTIVE = "fund", "active"
MEASURED, FORECAST = "measured", "forecast"
NAME, GROUP, LEVEL = "name", "group", "level"
BETA = "beta"

# Each name's figures at a rebalance, a row a name and a column a beta.
Figures = Callable[[pd.Timestamp], pd.DataFrame]

# A split by name, and by group when the run kept the field.
Part = tuple[pd.DataFrame, pd.DataFrame | None]


@dataclass(frozen=True)
class Regression:
    """One measured regression: what is explained, on the days it is.

    Attributes:
        target: The fund's daily return (over the risk-free rate where its
            betas take it so), or its return less the comparator's.
        regressors: The series it is regressed on, on the same days.
        against: None for the fund's own contributions; for the active ones,
            the comparator.
        comparator: For the active regression, the comparator's return
            regressed as the fund's is, on the same days; its betas are
            given in the summary.
        summed: For a target of weekly sums, what sums the names' daily
            contributions into the same weeks; None for a daily target.
    """
    target: pd.Series
    regressors: pd.DataFrame
    against: str | None = None
    comparator: pd.Series | None = None
    # BN-499: the macro model's weekly returns.
    summed: Callable[[pd.DataFrame], pd.DataFrame] | None = None


def split(target: pd.Series,
          regressors: pd.DataFrame,
          contributions: pd.DataFrame) -> pd.DataFrame:
    """Each column of *contributions* (daily, on *target*'s days, 0 where
    missing), and ``other``, *target* less their sum, regressed on
    *regressors* with an intercept by ordinary least squares: a row each,
    a column a regressor. The rows add up to *target*'s own coefficients."""
    parts = contributions.reindex(target.index).fillna(0.0)
    parts[OTHER] = target - parts.sum(axis=1)
    design = np.column_stack([np.ones(len(target)), regressors.to_numpy(dtype=float)])
    solved, *_ = np.linalg.lstsq(design, parts.to_numpy(dtype=float), rcond=None)

    return pd.DataFrame(solved[1:].T, index=parts.columns, columns=regressors.columns)


def window(target: pd.Series,
           regressors: pd.DataFrame,
           start: Any = None,
           end: Any = None) -> tuple[pd.Series, pd.DataFrame]:
    """*target* and *regressors* on the days from *start* to *end*, both
    included, that both have."""
    days = target.index.intersection(regressors.dropna().index)

    if start is not None:
        days = days[days >= pd.Timestamp(start)]

    if end is not None:
        days = days[days <= pd.Timestamp(end)]

    return target.loc[days].astype(float), regressors.loc[days]


def rebalance_in(dates: list[pd.Timestamp],
                 end: Any = None) -> pd.Timestamp | None:
    """The last of *dates* on or before *end*; None when there is none."""
    rebalances = pd.DatetimeIndex(sorted(dates))
    at = as_of_position(rebalances, pd.Timestamp(end)) if end is not None else (
        len(rebalances) - 1 if len(rebalances) else None)

    return None if at is None else pd.Timestamp(rebalances[at])


def attribution(run: RunData,
                fund: Regression,
                active: Regression | None,
                figures: Figures | None,
                day: pd.Timestamp | None,
                field: str | None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The fund's betas split by name and group, measured and forecast.

    Args:
        run: The run's data, with its weights and name returns.
        fund: The fund's regression.
        active: The active regression; None for no active columns.
        figures: Each name's figures at a rebalance; None, or one that
            fails, leaves the forecast blank.
        day: The rebalance the forecast is at; None leaves it blank.
        field: The reference field names are grouped by.

    Returns:
        tuple: The table, a row a name, then a group, then ``other``, told
        apart by ``level``, a column ``<fund|active>/<measured|forecast>/<beta>``;
        and its summary.
    """
    columns = list(fund.regressors.columns)
    held = _held(figures, day)
    parts: dict[tuple[str, str], Part | None] = {
        (FUND, MEASURED): _measured(run, fund, field),
        (FUND, FORECAST): _forecast(run, held, day, None, field, columns)}

    if active is not None:
        parts[(ACTIVE, MEASURED)] = _measured(run, active, field)
        parts[(ACTIVE, FORECAST)] = _forecast(run, held, day, active.against, field,
                                              columns)

    table = _table(parts, columns)
    fitted = regressed(fund.target, fund.regressors, run.periods_per_year)
    summary: dict[str, Any] = {
        "start": fund.target.index[0], "end": fund.target.index[-1],
        "days": fitted.observations, "r_squared": fitted.r_squared,
        "date": day if held is not None else None,
        "total": table[table[LEVEL] != GROUP].drop(columns=LEVEL).sum(min_count=1).to_dict()}

    if active is not None and active.comparator is not None:
        theirs = regressed(active.comparator, active.regressors, run.periods_per_year)
        summary["comparator"] = theirs.betas.to_dict()

    return table, summary


def _held(figures: Figures | None,
          day: pd.Timestamp | None) -> pd.DataFrame | None:
    """Each name's figures at *day*; None when there are none to give."""
    if figures is None or day is None:
        return None

    try:
        return figures(day)
    except (CalculationError, KeyError):
        return None


def _measured(run: RunData,
              regression: Regression,
              field: str | None) -> Part:
    """The measured split by name (with ``other``) and by group, each
    name's and group's daily contributions summed into the target's weeks
    when it is weekly."""
    target, regressors = regression.target, regression.regressors
    per = regression.summed or _daily
    daily = daily_contributions(run, regression.against).drop(columns=OTHER).fillna(0.0)
    names = per(daily).reindex(target.index).fillna(0.0)
    found = split(target, regressors, names)
    groups = _memberships(run, field)

    if groups is None:
        return found, None

    # Grouped a day at a time, by the groups at the close before, then summed.
    grouped = per(by_group(daily, groups)).reindex(target.index).fillna(0.0)

    return found, split(target, regressors, grouped).drop(OTHER)


def _daily(contributions: pd.DataFrame) -> pd.DataFrame:
    """*contributions* as they are, for a daily target."""
    return contributions


def _forecast(run: RunData,
              held: pd.DataFrame | None,
              day: pd.Timestamp | None,
              against: str | None,
              field: str | None,
              columns: list[str]) -> Part | None:
    """Each name's weight (less *against*'s) at *day*'s close times its
    figures, blank for a name held without them, and the same added up by
    group; None without figures."""
    # BN-498: exposures, scores and the risk model's betas are no regression
    # of a name's own returns, so none is shrunk; the macro model's forecast
    # (BN-499) is the names' shrunk betas (`beacon.analysis.risk.shrinkage`),
    # the one regression forecast. The measured split keeps the own betas, as
    # only they add up to the fund's.
    if held is None or day is None:
        return None

    weights = weights_on(run, day)

    if against is not None:
        weights = weights.sub(weights_on(run, day, against), fill_value=0.0)

    found = held.reindex(index=weights.index, columns=columns).mul(weights, axis=0)
    groups = _memberships(run, field)

    if groups is None:
        return found, None

    dates = pd.DatetimeIndex(sorted(groups))
    at = as_of_position(dates, day)
    membership = groups[dates[at]] if at is not None else pd.Series(dtype=str)
    labels = membership.reindex(found.index).fillna(UNKNOWN)

    return found, found.groupby(labels.to_numpy()).sum(min_count=1)


def _memberships(run: RunData,
                 field: str | None) -> dict[pd.Timestamp, pd.Series] | None:
    """Each rebalance's groups by *field*; None when the run kept no such
    field."""
    if field is None:
        return None

    try:
        return memberships(run, field)
    except KeyError:
        return None


def _table(parts: dict[tuple[str, str], Part | None],
           columns: list[str]) -> pd.DataFrame:
    """The parts side by side: a row a name, then a group, then ``other``,
    each 0 where a part has no row for it (a name that contributed nothing,
    or was not held), and blank in a part that is (a forecast without
    figures, ``other``'s forecast, groups for a run without the field)."""
    given = [part for part in parts.values() if part is not None]
    names = _rows([found.drop(OTHER, errors="ignore") for found, _ in given])
    groups = _rows([by for _, by in given if by is not None])
    blocks = []

    for (book, kind), part in parts.items():
        found, by = part if part is not None else (None, None)
        block = pd.concat([_filled(found, names, columns), _filled(by, groups, columns),
                           found.reindex([OTHER]) if found is not None and kind == MEASURED
                           else _filled(None, [OTHER], columns)])
        block.columns = [f"{book}/{kind}/{column}" for column in columns]
        blocks.append(block)

    table = pd.concat(blocks, axis=1)
    table.insert(0, LEVEL, [NAME] * len(names) + [GROUP] * len(groups) + [OTHER])

    return _ordered(table, f"{FUND}/{MEASURED}/{columns[0]}")


def _filled(found: pd.DataFrame | None,
            rows: list[str],
            columns: list[str]) -> pd.DataFrame:
    """*found* on *rows*, 0 on a row it does not have, but blank in a
    column it has no figure in (the market's forecast); blank when None."""
    if found is None:
        return pd.DataFrame(np.nan, index=rows, columns=columns)

    table = found.reindex(index=rows, columns=columns)
    given = [column for column in columns
             if column in found.columns and found[column].notna().any()]
    table.loc[~table.index.isin(found.index), given] = 0.0

    return table


def _rows(tables: list[pd.DataFrame]) -> list[str]:
    """Every row label of *tables*, in the order first met."""
    return list(dict.fromkeys(str(label) for table in tables for label in table.index))


def _ordered(table: pd.DataFrame,
             by: str) -> pd.DataFrame:
    """Names, then groups, each largest first by *by*, then ``other``."""
    pieces = [table[table[LEVEL] == level].sort_values(by, ascending=False, kind="stable")
              for level in (NAME, GROUP)]

    return pd.concat([*pieces, table[table[LEVEL] == OTHER]])


__all__ = ["Regression", "attribution", "rebalance_in", "split", "window"]
