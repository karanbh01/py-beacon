# src/beacon/analysis/risk/regression_risk.py
"""
A run's expected risk from a returns-based model at each rebalance: the
market and a model's own factors, the names' returns regressed on them. The
thematic model's (`beacon.analysis.risk.thematic_risk`, daily, the themes)
and the macro model's (`beacon.analysis.risk.macro_risk`, weekly, the macro
factors) are the two; each gives its regressors, its names' returns and its
window rule, and this does the rest. Each is its own forecast, beside the
factor risk model's (`beacon.analysis.risk.contributions`), and they do not
add up.

    model.summary(against="index")     # a row a rebalance
    model.contributions(day)           # by name
    model.factor_contributions(day)    # the market, each factor and specific
    model.correlations()               # the factors' correlations and bets

**Each rebalance's model** (`beacon.analysis.risk.regression_model`) is
estimated on the *window* periods of regressor returns its window rule
gives, for every name a portfolio held on it whose returns cover them. A
name's betas are shrunk toward its sector's, its peers the factor model's
universe that day, as a name's profile shrinks them, unless asked not to.
The portfolio is held at its weights at that day's close.

**The split.** The variance ``x' F x + w' D w`` splits into the market's,
each factor's and the specific part; each divided by the volatility is its
contribution to it, so the market's, the factors' and the specific
contributions add up to the volatility. On the active weights, the same
splits the tracking error. Each name's marginal contribution is
``(S w)_i / sigma`` and its contribution ``w_i`` times that, which add up to
the volatility too.
"""
# BN-501: the thematic model's risk (BN-500), made to take any regressors so
# the macro model's shares it; each model is a thin subclass.
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ...exceptions import CalculationError
from ...risk.covariance import correlation_from_covariance
from ...risk.model import MARKET_FACTOR
from ..attribution.groups import UNKNOWN, memberships
from ..panels import REFERENCE
from . import forecast
from .contributions import NEGLIGIBLE_ACTIVE, PORTFOLIOS, weights_on
from .factors import FactorAnalytics
from .regression_model import RegressionModel, effective_bets, estimate
from .shrinkage import sectors_by_rebalance

SPECIFIC = "specific"


class RegressionRisk(ABC):
    """A run's expected risk from a returns-based model at each rebalance.

    Args:
        factor_analytics: The run's factor model, which gives its rebalances
            and each one's universe, the peers a name's betas are shrunk
            toward.
        window: The periods of returns each rebalance's model is estimated
            on.
        periods_per_year: The periods in a year the regressors' returns are
            annualised by.
        half_life: The periods over which a period's weight halves; every
            period the same when None.
        shrinkage: Whether each name's betas are shrunk toward its sector's.
        sector_field: The reference field each name's sector is read from.
    """

    # The model's name, in an error.
    LABEL = "Regression model"
    # The key its factors' contributions add up under, the key of their
    # share of the variance, and the prefix of each one's contribution.
    GROUP, SHARE, PREFIX = "factors", "factor_share", "factor/"

    def __init__(self,
                 factor_analytics: FactorAnalytics,
                 window: int,
                 periods_per_year: int,
                 half_life: int | None = None,
                 shrinkage: bool = True,
                 sector_field: str = "SECTOR"):
        self.factor_analytics = factor_analytics
        self.run = factor_analytics.run
        self.window = window
        self.periods_per_year = periods_per_year
        self.half_life = half_life
        self.shrinkage = shrinkage
        self.sector_field = sector_field
        self._models: dict[pd.Timestamp, RegressionModel] = {}
        self._sectors: dict[pd.Timestamp, pd.Series] | None = None

    @property
    @abstractmethod
    def codes(self) -> list[str]:
        """The model's factors other than the market, in order."""

    @abstractmethod
    def regressors(self) -> pd.DataFrame:
        """The market's and each factor's returns, oldest first, the market
        first."""

    @abstractmethod
    def name_returns(self) -> pd.DataFrame:
        """Every name's returns over the same periods, a column a name."""

    def before(self,
               regressors: pd.DataFrame,
               day: pd.Timestamp) -> pd.DataFrame:
        """The periods of *regressors* the rebalance on *day* may be
        estimated on: those before it, never including it."""
        return regressors.loc[regressors.index < day]

    def dates(self) -> list[pd.Timestamp]:
        """The rebalances with the window's periods of returns to them."""
        regressors = self.regressors().dropna()

        return [day for day in self.factor_analytics.dates
                if len(self.before(regressors, day)) >= self.window]

    def model(self,
              date: str | pd.Timestamp) -> RegressionModel:
        """The model estimated for the rebalance on *date*.

        Raises:
            KeyError: If *date* is not a rebalance.
            CalculationError: If fewer than the window's periods come before
                it, or no name held has returns over them.
        """
        day = pd.Timestamp(date)

        if day not in self._models:
            if day not in self.factor_analytics.dates:
                raise KeyError(f"{day.date()} is not one of the run's rebalances.")

            self._models[day] = self._estimate(day)

        return self._models[day]

    def estimated(self) -> list[pd.Timestamp]:
        """The rebalances whose model has been estimated so far, in order."""
        return sorted(self._models)

    def weights(self,
                date: pd.Timestamp,
                of: str = "fund") -> pd.Series:
        """A portfolio's weights at the close of *date*, by name."""
        return weights_on(self.run, date, of)

    def held(self,
             date: pd.Timestamp) -> list[str]:
        """Every name a portfolio held at the close of *date*."""
        names: set[str] = set()

        for of in PORTFOLIOS:
            try:
                names.update(self.weights(date, of).index)
            except KeyError:
                continue

        return sorted(names)

    def expected(self,
                 date: str | pd.Timestamp,
                 of: str = "fund",
                 against: str | None = None) -> dict[str, float]:
        """The portfolio's expected risk at the rebalance on *date*: its
        volatility and the market's, the factors' and the specific
        contributions to it, the factors' share of its variance and each
        factor's contribution; *against* a comparator, its tracking error
        split the same way (``tracking_``); and the share of its weight the
        model covers."""
        day = pd.Timestamp(date)
        model = self.model(day)
        weights = self._vector(model, day, of, None)
        held = self.weights(day, of)
        found = self._split(model, weights, "")

        if against is not None:
            found.update(self._split(model, self._vector(model, day, of, against), "tracking_"))

        found["covered_weight"] = float(weights.sum() / held.sum()) if held.sum() else 0.0

        return found

    def exposures(self,
                  date: str | pd.Timestamp,
                  of: str = "fund",
                  against: str | None = None) -> pd.Series:
        """The portfolio's exposure to the market and each factor at the
        rebalance on *date*, ``x = B' w``: its weights at that day's close
        times its names' betas, a name the model does not cover counting 0;
        *against* a comparator, its active weights'.

        Raises:
            KeyError: If the run kept no weights for the portfolio or the
                comparator.
        """
        # BN-502: the exposures `expected` splits the variance with.
        day = pd.Timestamp(date)
        model = self.model(day)

        return model.exposures(self._vector(model, day, of, against))

    def summary(self,
                of: str = "fund",
                against: str | None = None) -> pd.DataFrame:
        """`expected` at every rebalance in `dates`."""
        rows = {day: self.expected(day, of, against) for day in self.dates()}

        return pd.DataFrame.from_dict(rows, orient="index")

    def contributions(self,
                      date: str | pd.Timestamp,
                      of: str = "fund",
                      against: str | None = None) -> pd.DataFrame:
        """Each name's weight, marginal contribution, contribution and share
        of the portfolio's expected volatility (or, *against* a comparator,
        of its expected tracking error) at the rebalance on *date*. A
        tracking error below a millionth of the portfolio's own volatility
        is rounding in the weights, and its shares are given as 0."""
        day = pd.Timestamp(date)
        model = self.model(day)
        weights = self._vector(model, day, of, against)
        moved = model.covariance_times(weights)
        sigma = _volatility(weights, moved)
        marginal = moved / sigma if sigma > 0.0 else moved * 0.0
        contribution = weights * marginal
        shared = sigma > 0.0 and (against is None or sigma > NEGLIGIBLE_ACTIVE
                                  * self._own_volatility(model, day, of))
        table = pd.DataFrame({"weight": weights, "marginal": marginal,
                              "contribution": contribution,
                              "share": contribution / sigma if shared else 0.0},
                             index=model.names)

        return table[table["weight"] != 0.0].sort_values("contribution", ascending=False)

    def group_contributions(self,
                            date: str | pd.Timestamp,
                            field: str,
                            of: str = "fund",
                            against: str | None = None) -> pd.DataFrame:
        """The contributions added up by the group each name was in on the
        day, by the grouping field *field*; ``Unknown`` for a name without
        one."""
        day = pd.Timestamp(date)
        table = self.contributions(day, of, against)

        try:
            groups = memberships(self.run, field).get(day, pd.Series(dtype=object))
        except KeyError:
            groups = pd.Series(dtype=object)

        labels = groups.reindex(table.index).fillna(UNKNOWN)

        return (table[["weight", "contribution", "share"]].groupby(labels).sum()
                .sort_values("contribution", ascending=False))

    def factor_contributions(self,
                             date: str | pd.Timestamp,
                             of: str = "fund",
                             against: str | None = None) -> pd.DataFrame:
        """The portfolio's (or, *against* a comparator, its active)
        exposure to the market and each factor at the rebalance on *date*,
        and each one's contribution to and share of its expected volatility
        (or tracking error), with the specific part's last; the
        contributions add up to the volatility. Shares of a tracking error
        below a millionth of the portfolio's own volatility are given as 0,
        as the names' are."""
        day = pd.Timestamp(date)
        model = self.model(day)
        weights = self._vector(model, day, of, against)
        parts, specific = model.variance_parts(weights)
        total = float(parts.sum()) + specific
        sigma = float(np.sqrt(max(total, 0.0)))
        contribution = pd.concat([parts, pd.Series({SPECIFIC: specific})])
        contribution = contribution / sigma if sigma > 0.0 else contribution * 0.0
        shared = sigma > 0.0 and (against is None or sigma > NEGLIGIBLE_ACTIVE
                                  * self._own_volatility(model, day, of))

        return pd.DataFrame({"exposure": model.exposures(weights).reindex(contribution.index),
                             "contribution": contribution,
                             "share": contribution / sigma if shared else 0.0})

    def factor_correlation(self,
                           date: str | pd.Timestamp) -> pd.DataFrame:
        """The factors' correlations the model implies at the rebalance on
        *date*, factors by factors; 0 with a factor that never moved."""
        covariance = self.model(date).covariance.loc[self.codes, self.codes]

        return pd.DataFrame(correlation_from_covariance(covariance.to_numpy(dtype=float)),
                            index=self.codes, columns=self.codes)

    def effective_bets(self,
                       date: str | pd.Timestamp,
                       of: str = "fund",
                       against: str | None = None) -> float:
        """The effective number of independent factor bets of the
        portfolio's (or, *against* a comparator, its active) exposures to
        the factors at the rebalance on *date*; blank when they carry no
        variance."""
        day = pd.Timestamp(date)
        model = self.model(day)
        exposures = model.exposures(self._vector(model, day, of, against))

        return effective_bets(model.covariance.loc[self.codes, self.codes], exposures)

    def correlations(self,
                     of: str = "fund",
                     against: str | None = None) -> pd.DataFrame:
        """At every rebalance in `dates`: each pair of factors' correlation
        (``<code>/<code>``), and the effective number of factor bets of the
        portfolio's exposures (``effective_bets``) and, *against* a
        comparator, of its active ones (``active_effective_bets``)."""
        pairs = [(first, second) for at, first in enumerate(self.codes)
                 for second in self.codes[at + 1:]]
        rows = {}

        for day in self.dates():
            matrix = self.factor_correlation(day)
            row = {f"{first}/{second}": float(matrix.loc[first, second])
                   for first, second in pairs}
            row["effective_bets"] = self.effective_bets(day, of)

            if against is not None:
                row["active_effective_bets"] = self.effective_bets(day, of, against)

            rows[day] = row

        return pd.DataFrame.from_dict(rows, orient="index")

    def forecast_check(self,
                       of: str = "fund",
                       against: str | None = None) -> pd.DataFrame:
        """Each rebalance's expected volatility, and tracking error against
        *against*, beside the ones measured on the run's daily returns until
        the next rebalance, as `beacon.analysis.risk.forecast` sets the
        factor model's."""
        expected = {day: self.expected(day, of, against) for day in self.dates()}
        returns = forecast.portfolio_returns(self.run, of)
        active = forecast.active_returns(self.run, of, against) if against else None

        return forecast.forecast_check(expected, returns, active, self.run.periods_per_year)

    def bias_statistics(self,
                        of: str = "fund",
                        against: str | None = None) -> dict[str, float | None]:
        """The bias statistic of the expected volatility, and of the
        expected tracking error against *against*, on the run's daily
        returns."""
        figures = self.summary(of, against)
        year = self.run.periods_per_year
        found = {"volatility": forecast.bias_statistic(
            figures.get("volatility", pd.Series(dtype=float)),
            forecast.portfolio_returns(self.run, of), year)}

        if against:
            found["tracking_error"] = forecast.bias_statistic(
                figures["tracking_error"], forecast.active_returns(self.run, of, against), year)

        return found

    def _estimate(self,
                  day: pd.Timestamp) -> RegressionModel:
        """The model for the rebalance on *day*, on the periods its window
        rule gives."""
        before = self.before(self.regressors().dropna(), day)
        names = self.held(day)

        if not names:
            raise CalculationError(self.LABEL, f"no portfolio held a name on {day.date()}")

        peers = self.factor_analytics.universe_on(day) if self.shrinkage else None
        sectors = self._sectors_on(day) if self.shrinkage else None

        return estimate(before, self.name_returns(), names, self.window, self.periods_per_year,
                        self.half_life, sectors, peers, self.LABEL)

    def _sectors_on(self,
                    day: pd.Timestamp) -> pd.Series:
        """Each name's sector at the rebalance on *day*; none without the
        field."""
        if self._sectors is None:
            self._sectors = sectors_by_rebalance(self.run.tables.get(REFERENCE),
                                                 self.sector_field)

        return self._sectors.get(day, pd.Series(dtype=object))

    def _own_volatility(self,
                        model: RegressionModel,
                        day: pd.Timestamp,
                        of: str) -> float:
        """The portfolio's own expected volatility on *day*."""
        weights = self._vector(model, day, of, None)

        return _volatility(weights, model.covariance_times(weights))

    def _vector(self,
                model: RegressionModel,
                day: pd.Timestamp,
                of: str,
                against: str | None) -> pd.Series:
        """The portfolio's weights (less *against*'s) on the model's names."""
        weights = self.weights(day, of).reindex(model.names).fillna(0.0)

        if against is not None:
            weights = weights - self.weights(day, against).reindex(model.names).fillna(0.0)

        return weights

    def _split(self,
               model: RegressionModel,
               weights: pd.Series,
               prefix: str) -> dict[str, float]:
        """The volatility (or, with prefix ``tracking_``, the tracking error)
        and the market's, the factors', each factor's and the specific
        contributions to it; for the volatility, the factors' share of the
        variance too."""
        parts, specific = model.variance_parts(weights)
        total = float(parts.sum()) + specific
        sigma = float(np.sqrt(max(total, 0.0)))
        scale = 1.0 / sigma if sigma > 0.0 else 0.0
        factors = float(parts.drop(MARKET_FACTOR).sum())
        found = {"tracking_error" if prefix else "volatility": sigma,
                 f"{prefix}market": float(parts[MARKET_FACTOR]) * scale,
                 f"{prefix}{self.GROUP}": factors * scale, f"{prefix}{SPECIFIC}": specific * scale}

        if not prefix:
            found[self.SHARE] = factors / total if total > 0.0 else 0.0

        found.update({f"{prefix}{self.PREFIX}{code}": float(value) * scale
                      for code, value in parts.drop(MARKET_FACTOR).items()})

        return found


def _volatility(weights: pd.Series,
                moved: pd.Series) -> float:
    """The volatility of *weights*, from the covariance times them."""
    return float(np.sqrt(max(float(weights @ moved), 0.0)))


__all__ = ["SPECIFIC", "RegressionRisk"]
