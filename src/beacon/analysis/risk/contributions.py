# src/beacon/analysis/risk/contributions.py
"""
Where a run's risk came from: expected at each rebalance, from the factor
model, and measured over the run, from its returns.

**Expected.** At each rebalance the factor model (see
`beacon.analysis.risk.model`) is estimated on the year of daily returns
before it, on the factors' exposures that day, and the portfolio is held at its
weights at that day's close. Its covariance is ``B F B' + D``, so the
portfolio's variance splits exactly into a factor part, ``x' F x`` with
``x = B' w``, and a specific part, ``w' D w``; so does the active variance,
on the active weights. Each name's marginal contribution is ``(S w)_i / sigma``
and its contribution ``w_i`` times that, which add up to the volatility;
a group's is the sum of its names'.

The diversification ratio is the weighted sum of the names' volatilities
over the portfolio's, and the average correlation the one the weights and
volatilities imply:

    DR = sum w_i s_i / s,    rho = (s^2 - sum w_i^2 s_i^2) / ((sum w_i s_i)^2 - sum w_i^2 s_i^2)

**Measured.** Each name's daily contribution to the fund's return is its
weight at the close before times its return that day; whatever else moved the
fund (cash, costs, futures) is ``other``. Each one's share of the fund's
measured variance is the covariance of its contributions with the fund's
returns over their variance, and the shares add up to 1 exactly. Against a
comparator the same is done on the active weights, the fund's less the
comparator's, and the active returns, the fund's less the comparator's: each
name's share of the measured active variance, a name only the comparator held
among them, with ``other`` for the rest of the active return.
"""
# BN-389. Agreed with Karan on 2026-10-27.
from dataclasses import replace

import numpy as np
import pandas as pd

from ..._renamed import renamed_keyword, renamed_names
from ...data.base import as_of_position
from ...risk.model import FactorRiskModel
from ..data import RunData
from ..panels import (
    BENCHMARK_WEIGHTS,
    FUND_WEIGHTS,
    INDEX_WEIGHTS,
    NAME_RETURNS,
    OPTIMISED_WEIGHTS,
    REFERENCE,
)
from . import forecast
from .factors import FactorAnalytics
from .model import FACTOR, RebalanceRiskModels, RiskModelSettings

PORTFOLIOS = {"fund": FUND_WEIGHTS, "index": INDEX_WEIGHTS, "optimised": OPTIMISED_WEIGHTS,
         "benchmark": BENCHMARK_WEIGHTS}
OTHER = "other"

# An expected tracking error below this share of the book's own volatility
# is rounding in the weights (a fund that holds the index exactly, say), so
# its split into names is noise and the shares are given as 0.
NEGLIGIBLE_ACTIVE = 1e-6

# What each rebalance's summary gives.
SUMMARY = ("volatility", "factor_volatility", "specific_volatility", "factor_share",
           "tracking_error", "factor_tracking_error", "specific_tracking_error",
           "diversification_ratio", "average_correlation", "covered_weight")


class RiskOverTime:
    """A run's expected risk at each rebalance and its measured risk over
    the run.

    Args:
        factors: The run's factors, which the risk model is fitted on.
        window: The sessions of daily returns before each rebalance the
            model is estimated on.
        settings: How the factor model is estimated, its structure among
            them (see `beacon.analysis.risk.model`); its kind is always a
            factor model, and *window* is used when None.
    """

    def __init__(self,
                 factors: FactorAnalytics,
                 window: int = 252,
                 settings: RiskModelSettings | None = None):
        self.factors = factors
        self.run = factors.run
        chosen = replace(settings or RiskModelSettings(window=window), kind=FACTOR)
        self.models = RebalanceRiskModels(
            self.run, chosen,
            exposures=lambda day, names: factors.exposures(day).reindex(names),
            caps=lambda day, names: factors.caps(day).reindex(names).fillna(0.0))

    def dates(self) -> list[pd.Timestamp]:
        """The rebalances with enough returns before them for their model."""
        return [day for day in self.models.dates if self.models.has_history(day)]

    @renamed_keyword("book", "of")
    def weights(self,
                date: pd.Timestamp,
                of: str = "fund") -> pd.Series:
        """A portfolio's weights at the close of *date*, by name."""
        return weights_on(self.run, date, of)

    @renamed_keyword("book", "of")
    def contributions(self,
                      date: str | pd.Timestamp,
                      of: str = "fund",
                      against: str | None = None) -> pd.DataFrame:
        """Each name's weight, marginal contribution, contribution and share
        of the portfolio's expected volatility (or, *against* a comparator, of its
        expected tracking error) at the rebalance on *date*. A tracking error
        below a millionth of the portfolio's own volatility is rounding in the
        weights, and its shares are given as 0."""
        day = pd.Timestamp(date)
        model = self._model(day)
        weights = self._vector(model, day, of, against)
        moved = _covariance_times(model, weights)
        sigma = _volatility(weights, moved)
        marginal = moved / sigma if sigma > 0.0 else moved * 0.0
        contribution = weights * marginal
        shared = sigma > 0.0 and (against is None or sigma > NEGLIGIBLE_ACTIVE
                                  * self._book_volatility(model, day, of))
        table = pd.DataFrame({"weight": weights, "marginal": marginal,
                              "contribution": contribution,
                              "share": contribution / sigma if shared else 0.0},
                             index=model.asset_ids)

        return table[table["weight"] != 0.0].sort_values("contribution", ascending=False)

    @renamed_keyword("book", "of")
    def group_contributions(self,
                            date: str | pd.Timestamp,
                            field: str,
                            of: str = "fund",
                            against: str | None = None) -> pd.DataFrame:
        """The contributions added up by the group each name was in on the
        day, by the grouping field *field*."""
        day = pd.Timestamp(date)
        table = self.contributions(day, of, against)
        groups = self._groups(day, field).reindex(table.index).fillna("Unknown")

        return (table[["weight", "contribution", "share"]].groupby(groups).sum()
                .sort_values("contribution", ascending=False))

    def betas_to(self,
                 date: str | pd.Timestamp,
                 against: str) -> pd.Series:
        """Each of the model's names' beta to *against* at the rebalance on
        *date*: its covariance with the comparator over the comparator's
        variance, ``(S b)_i / (b' S b)``, so its weights times them add up
        to 1; blank when the comparator has no variance in the model."""
        # BN-495: a portfolio's forecast beta is its weights times these.
        day = pd.Timestamp(date)
        model = self._model(day)
        theirs = self._vector(model, day, against, None)
        moved = _covariance_times(model, theirs)
        variance = float(theirs @ moved)

        return moved / variance if variance > 0.0 else moved * np.nan

    @renamed_keyword("book", "of")
    def expected(self,
                 date: str | pd.Timestamp,
                 of: str = "fund",
                 against: str = "index") -> dict[str, float]:
        """The portfolio's expected risk at the rebalance on *date*: its
        volatility, split into factor and specific; its tracking error
        against *against*, split the same way; its diversification ratio and
        average correlation; and the share of its weight the model covers."""
        day = pd.Timestamp(date)
        model = self._model(day)
        weights = self._vector(model, day, of, None)
        held = self.weights(day, of)
        found = _split(model, weights, "")
        found.update(_split(model, self._vector(model, day, of, against), "tracking_"))
        found.update(_diversification(model, weights))
        found["covered_weight"] = float(weights.sum() / held.sum()) if held.sum() else 0.0

        return found

    @renamed_keyword("book", "of")
    def summary(self,
                of: str = "fund",
                against: str = "index") -> pd.DataFrame:
        """`expected` at every rebalance with a year of returns before it."""
        rows = {day: self.expected(day, of, against) for day in self.dates()}

        return pd.DataFrame.from_dict(rows, orient="index", columns=list(SUMMARY))

    @renamed_keyword("book", "of")
    def forecast_check(self,
                       of: str = "fund",
                       against: str | None = "index") -> pd.DataFrame:
        """Each rebalance's expected volatility, and tracking error against
        *against* (none when None), beside the ones measured over the days
        until the next rebalance, and the measured over the expected: see
        `beacon.analysis.risk.forecast`."""
        expected = self._forecasts(of, against)
        returns = forecast.portfolio_returns(self.run, of)
        active = forecast.active_returns(self.run, of, against) if against else None

        return forecast.forecast_check(expected, returns, active, self.run.periods_per_year)

    @renamed_keyword("book", "of")
    def bias_statistics(self,
                        of: str = "fund",
                        against: str | None = "index") -> dict[str, float | None]:
        """The bias statistic of the expected volatility, and of the
        expected tracking error against *against*: the standard deviation of
        the daily returns over the forecast in force, 1 when the forecasts
        were right on average. See `beacon.analysis.risk.forecast`."""
        expected = self._forecasts(of, against)
        year = self.run.periods_per_year
        figures = pd.DataFrame.from_dict(expected, orient="index")
        found = {"volatility": forecast.bias_statistic(
            figures.get("volatility", pd.Series(dtype=float)),
            forecast.portfolio_returns(self.run, of), year)}

        if against:
            found["tracking_error"] = forecast.bias_statistic(
                figures["tracking_error"], forecast.active_returns(self.run, of, against),
                year)

        return found

    def _forecasts(self,
                   of: str,
                   against: str | None) -> dict[pd.Timestamp, dict[str, float]]:
        """The expected volatility (and tracking error) at each rebalance."""
        found = {}

        for day in self.dates():
            model = self._model(day)
            figures = _split(model, self._vector(model, day, of, None), "")

            if against:
                figures.update(_split(model, self._vector(model, day, of, against),
                                      "tracking_"))

            found[day] = figures

        return found

    def measured(self,
                 group: str | None = None,
                 against: str | None = None) -> pd.DataFrame:
        """Each name's (or, with *group*, each group's) share of the fund's
        measured variance over the run, with ``other`` for the rest of its
        return, and its contribution to its measured volatility a year.

        *Against* a comparator, two more columns: ``tracking_share``, each
        one's share of the measured active variance (its active weight at
        the close before times its return, against the fund's return less
        the comparator's), and ``tracking_error``, its contribution to the
        measured tracking error a year. A name only the comparator held is
        there too, with no share of the fund's own variance. A tracking error
        below a millionth of the fund's volatility is rounding, and its
        shares are given as 0."""
        year = self.run.periods_per_year
        fund = self._split_by(daily_contributions(self.run), group)
        table, volatility = _measured_shares(fund, year, ("share", "volatility"))

        if against is not None:
            active = self._split_by(daily_contributions(self.run, against), group)
            tracking, _ = _measured_shares(active, year, ("tracking_share", "tracking_error"),
                                           floor=NEGLIGIBLE_ACTIVE * volatility)
            table = table.join(tracking, how="outer").fillna(0.0)

        return table.sort_values("share", ascending=False)

    def _book_volatility(self,
                         model: FactorRiskModel,
                         day: pd.Timestamp,
                         of: str) -> float:
        """The portfolio's own expected volatility on *day*."""
        weights = self._vector(model, day, of, None)

        return _volatility(weights, _covariance_times(model, weights))

    def _model(self,
               day: pd.Timestamp) -> FactorRiskModel:
        model = self.models.at(day)
        assert isinstance(model, FactorRiskModel)

        return model

    def _vector(self,
                model: FactorRiskModel,
                day: pd.Timestamp,
                of: str,
                against: str | None) -> pd.Series:
        """The portfolio's weights (less *against*'s) on the model's names."""
        weights = self.weights(day, of).reindex(model.asset_ids).fillna(0.0)

        if against is not None:
            weights = weights - self.weights(day, against).reindex(model.asset_ids).fillna(0.0)

        return weights

    def _groups(self,
                day: pd.Timestamp,
                field: str) -> pd.Series:
        """Each name's group on *day*, from the run's reference snapshots."""
        reference = self.run.tables[REFERENCE]
        dates = pd.DatetimeIndex(sorted(reference.index.get_level_values(0).unique()))
        at = as_of_position(dates, day)

        if at is None or field not in reference.columns:
            return pd.Series(dtype=object)

        rows = reference.loc[dates[at]]

        return rows.set_index("IDENTIFIER")[field].astype(str)

    def _split_by(self,
                  contributions: pd.DataFrame,
                  group: str | None) -> pd.DataFrame:
        """*contributions*, added up by *group* when one is given."""
        return contributions if group is None else self._grouped(contributions, group)

    def _grouped(self,
                 contributions: pd.DataFrame,
                 field: str) -> pd.DataFrame:
        """Daily contributions added up by each name's group as of each day."""
        names = [name for name in contributions.columns if name != OTHER]
        rebalances = pd.DatetimeIndex(self.models.dates)
        pieces = []

        for at, start in enumerate(rebalances):
            end = rebalances[at + 1] if at + 1 < len(rebalances) else None
            days = contributions.index[(contributions.index > start)
                                       & ((contributions.index <= end) if end is not None
                                          else True)]
            groups = self._groups(start, field).reindex(names).fillna("Unknown")
            pieces.append(contributions.loc[days, names].T.groupby(groups).sum().T)

        grouped = pd.concat(pieces).fillna(0.0)
        grouped[OTHER] = contributions[OTHER].reindex(grouped.index)

        return grouped


def weights_on(run: RunData,
               date: str | pd.Timestamp,
               of: str = "fund") -> pd.Series:
    """A portfolio's weights at the close of *date*, by name: those not 0.

    Raises:
        KeyError: If the run kept no weights for the portfolio.
    """
    table = run.tables.get(PORTFOLIOS[of])

    if table is None or table.empty:
        raise KeyError(f"The run kept no weights for its {of}.")

    at = as_of_position(table.index, pd.Timestamp(date))
    row = table.iloc[at].fillna(0.0) if at is not None else pd.Series(dtype=float)
    row.index = row.index.astype(str)

    return row[row != 0.0]


def daily_contributions(run: RunData,
                        against: str | None = None) -> pd.DataFrame:
    """Each name's daily contribution to the fund's return, its weight at
    the close before times its return that day, and the rest (``other``);
    *against* a comparator, its active weight's to the fund's return less
    the comparator's.

    Raises:
        KeyError: If the run kept no weights for the fund or the comparator.
    """
    weights = _weight_table(run, "fund")
    returns = run.tables[NAME_RETURNS].sort_index()
    returns.columns = returns.columns.astype(str)
    # Only the days the fund has a return after its first, each with the
    # weights at the close before; every column then covers the same days,
    # which is what makes the shares add up.
    total = run.returns.iloc[1:].astype(float).dropna()

    # BN-494: the active weights and the active return.
    if against is not None:
        total = (total - forecast.portfolio_returns(run, against)).dropna()
        weights = _less(weights, _weight_table(run, against))

    days = total.index.intersection(returns.index)
    before = weights.shift(1).reindex(days, method="ffill").fillna(0.0)
    names = [name for name in before.columns if name in returns.columns]
    found = (before[names] * returns.loc[days, names]).fillna(0.0)
    found = found.loc[:, (found != 0.0).any()]
    found[OTHER] = total.loc[days] - found.sum(axis=1)

    return found


def _weight_table(run: RunData,
                  of: str) -> pd.DataFrame:
    """A portfolio's weights each day the run kept them, by name."""
    table = run.tables.get(PORTFOLIOS[of])

    if table is None or table.empty:
        raise KeyError(f"The run kept no weights for its {of}.")

    table = table.sort_index().fillna(0.0)
    table.columns = table.columns.astype(str)

    return table


def _measured_shares(contributions: pd.DataFrame,
                     periods_per_year: int,
                     columns: tuple[str, str],
                     floor: float = 0.0) -> tuple[pd.DataFrame, float]:
    """Each column's share of the variance of the daily totals, and its
    contribution to their volatility a year, which is returned too; shares
    of 0 when that volatility is not above *floor*."""
    total = contributions.sum(axis=1)
    variance = float(total.var())
    volatility = float(np.sqrt(variance * periods_per_year))
    shares = (contributions.apply(lambda column: column.cov(total)) / variance
              if volatility > floor else contributions.sum() * 0.0)

    return pd.DataFrame({columns[0]: shares, columns[1]: shares * volatility}), volatility


def _less(ours: pd.DataFrame,
          theirs: pd.DataFrame) -> pd.DataFrame:
    """*ours* weights less *theirs*, each carried forward over the days only
    the other has."""
    days = ours.index.union(theirs.index)

    return ours.reindex(days).ffill().sub(theirs.reindex(days).ffill(), fill_value=0.0)


def _volatility(weights: pd.Series,
                moved: pd.Series) -> float:
    """The volatility of *weights*, from the covariance times them."""
    return float(np.sqrt(max(float(weights @ moved), 0.0)))


def _covariance_times(model: FactorRiskModel,
                      weights: pd.Series) -> pd.Series:
    """The model's covariance times *weights*, without forming it:
    ``B (F (B' w)) + D w``."""
    loadings = model.exposures.loc[weights.index].to_numpy(dtype=float)
    factor = model.factor_covariance.to_numpy(dtype=float)
    specific = model.specific_variance.reindex(weights.index).to_numpy(dtype=float)
    vector = weights.to_numpy(dtype=float)
    moved = loadings @ (factor @ (loadings.T @ vector)) + specific * vector

    return pd.Series(moved, index=weights.index)


def _split(model: FactorRiskModel,
           weights: pd.Series,
           prefix: str) -> dict[str, float]:
    """Volatility (or, with prefix ``tracking_``, tracking error) and its
    factor and specific parts."""
    loadings = model.exposures.loc[weights.index].to_numpy(dtype=float)
    vector = weights.to_numpy(dtype=float)
    exposure = loadings.T @ vector
    factor = float(exposure @ model.factor_covariance.to_numpy(dtype=float) @ exposure)
    specific = float((model.specific_variance.reindex(weights.index).to_numpy(dtype=float)
                      * vector * vector).sum())
    total = factor + specific
    name = "tracking_error" if prefix else "volatility"
    found = {name: float(np.sqrt(max(total, 0.0))),
             f"factor_{name}": float(np.sqrt(max(factor, 0.0))),
             f"specific_{name}": float(np.sqrt(max(specific, 0.0)))}

    if not prefix:
        found["factor_share"] = factor / total if total > 0.0 else 0.0

    return found


def _diversification(model: FactorRiskModel,
                     weights: pd.Series) -> dict[str, float]:
    """The diversification ratio and the implied average correlation."""
    loadings = model.exposures.loc[weights.index].to_numpy(dtype=float)
    factor = model.factor_covariance.to_numpy(dtype=float)
    own = (np.einsum("ij,jk,ik->i", loadings, factor, loadings)
           + model.specific_variance.reindex(weights.index).to_numpy(dtype=float))
    spread = np.sqrt(np.clip(own, 0.0, None))
    vector = weights.to_numpy(dtype=float)
    total = float(vector @ _covariance_times(model, weights).to_numpy())
    weighted = float(vector @ spread)
    alone = float(((vector * spread) ** 2).sum())
    sigma = float(np.sqrt(max(total, 0.0)))

    return {"diversification_ratio": weighted / sigma if sigma > 0.0 else 0.0,
            "average_correlation": ((total - alone) / (weighted ** 2 - alone)
                                    if weighted ** 2 - alone > 0.0 else 0.0)}

# BN-462: the name before 0.11.0.
__getattr__ = renamed_names(__name__, {"BOOKS": ("PORTFOLIOS", PORTFOLIOS)})
