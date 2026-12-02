# src/beacon/analysis/risk/thematic_risk.py
"""
A run's expected risk from the thematic model, the market and the themes, at
each rebalance: its own forecast, beside the factor risk model's
(`beacon.analysis.risk.contributions`). The two are two views of the same
portfolio and do not add up.

    thematic = ThematicRisk(theme_returns, window=252, half_life=126)
    thematic.summary(against="index")     # a row a rebalance
    thematic.contributions(day)           # by name
    thematic.factor_contributions(day)    # the market, each theme and specific
    thematic.correlations()               # the themes' correlations and bets

**Each rebalance's model** (`beacon.analysis.risk.thematic_model`) is
estimated on the *window* sessions of theme returns before it, never
including it, for every name a portfolio held on it whose returns cover them.
A name's betas are shrunk toward its sector's, its peers the factor model's
universe that day, as a name's profile shrinks its theme betas, unless asked
not to. The portfolio is held at its weights at that day's close.

**The split.** The variance ``x' F x + w' D w`` splits into the market's,
each theme's and the specific part; each divided by the volatility is its
contribution to it, so the market's, the themes' and the specific
contributions add up to the volatility. On the active weights, the same
splits the tracking error. Each name's marginal contribution is
``(S w)_i / sigma`` and its contribution ``w_i`` times that, which add up to
the volatility too.
"""
# BN-500, agreed with Karan on 2026-12-01.
import numpy as np
import pandas as pd

from ...exceptions import CalculationError
from ...risk.covariance import correlation_from_covariance
from ...risk.model import MARKET_FACTOR
from ..attribution.groups import UNKNOWN, memberships
from ..panels import NAME_RETURNS, REFERENCE
from ..performance.themes import HALF_LIFE
from . import forecast
from .contributions import NEGLIGIBLE_ACTIVE, PORTFOLIOS, weights_on
from .shrinkage import sectors_by_rebalance
from .thematic_model import ThematicModel, effective_bets, estimate
from .theme_returns import ThemeReturns

SPECIFIC = "specific"
THEME = "theme/"


class ThematicRisk:
    """A run's expected risk from the thematic model at each rebalance.

    Args:
        themes: The run's theme returns, which the model is estimated on.
        window: The sessions of returns before each rebalance it is
            estimated on.
        half_life: The sessions over which a session's weight halves; every
            session the same when None.
        shrinkage: Whether each name's betas are shrunk toward its sector's.
        sector_field: The reference field each name's sector is read from.
    """

    def __init__(self,
                 themes: ThemeReturns,
                 window: int = 252,
                 half_life: int | None = HALF_LIFE,
                 shrinkage: bool = True,
                 sector_field: str = "SECTOR"):
        self.themes = themes
        self.run = themes.factors.run
        self.window = window
        self.half_life = half_life
        self.shrinkage = shrinkage
        self.sector_field = sector_field
        self._models: dict[pd.Timestamp, ThematicModel] = {}
        self._returns: pd.DataFrame | None = None
        self._sectors: dict[pd.Timestamp, pd.Series] | None = None

    @property
    def codes(self) -> list[str]:
        """The themes' codes, in order."""
        return self.themes.codes

    def dates(self) -> list[pd.Timestamp]:
        """The rebalances with the window's sessions of theme returns before
        them."""
        days = pd.DatetimeIndex(self.themes.theme_returns().dropna().index)

        return [day for day in self.themes.factors.dates
                if int((days < day).sum()) >= self.window]

    def model(self,
              date: str | pd.Timestamp) -> ThematicModel:
        """The model estimated for the rebalance on *date*.

        Raises:
            KeyError: If *date* is not a rebalance.
            CalculationError: If fewer than the window's sessions come before
                it, or no name held has returns over them.
        """
        day = pd.Timestamp(date)

        if day not in self._models:
            if day not in self.themes.factors.dates:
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
        volatility and the market's, the themes' and the specific
        contributions to it, the themes' share of its variance and each
        theme's contribution (``theme/<code>``); *against* a comparator, its
        tracking error split the same way (``tracking_``); and the share of
        its weight the model covers."""
        day = pd.Timestamp(date)
        model = self.model(day)
        weights = self._vector(model, day, of, None)
        held = self.weights(day, of)
        found = _split(model, weights, "")

        if against is not None:
            found.update(_split(model, self._vector(model, day, of, against), "tracking_"))

        found["covered_weight"] = float(weights.sum() / held.sum()) if held.sum() else 0.0

        return found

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
        of the portfolio's expected thematic volatility (or, *against* a
        comparator, of its expected tracking error) at the rebalance on
        *date*. A tracking error below a millionth of the portfolio's own
        volatility is rounding in the weights, and its shares are given as
        0."""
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
        exposure to the market and each theme at the rebalance on *date*,
        and each one's contribution to and share of its expected thematic
        volatility (or tracking error), with the specific part's last; the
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

    def theme_correlation(self,
                          date: str | pd.Timestamp) -> pd.DataFrame:
        """The themes' correlations the model implies at the rebalance on
        *date*, themes by themes; 0 with a theme that never moved."""
        covariance = self.model(date).covariance.loc[self.codes, self.codes]

        return pd.DataFrame(correlation_from_covariance(covariance.to_numpy(dtype=float)),
                            index=self.codes, columns=self.codes)

    def effective_bets(self,
                       date: str | pd.Timestamp,
                       of: str = "fund",
                       against: str | None = None) -> float:
        """The effective number of independent theme bets of the
        portfolio's (or, *against* a comparator, its active) theme exposures
        at the rebalance on *date*; blank when they carry no variance."""
        day = pd.Timestamp(date)
        model = self.model(day)
        exposures = model.exposures(self._vector(model, day, of, against))

        return effective_bets(model.covariance.loc[self.codes, self.codes], exposures)

    def correlations(self,
                     of: str = "fund",
                     against: str | None = None) -> pd.DataFrame:
        """At every rebalance in `dates`: each pair of themes' correlation
        (``<code>/<code>``), and the effective number of theme bets of the
        portfolio's exposures (``effective_bets``) and, *against* a
        comparator, of its active ones (``active_effective_bets``)."""
        pairs = [(first, second) for at, first in enumerate(self.codes)
                 for second in self.codes[at + 1:]]
        rows = {}

        for day in self.dates():
            matrix = self.theme_correlation(day)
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
        """Each rebalance's expected thematic volatility, and tracking error
        against *against*, beside the ones measured until the next
        rebalance, as `beacon.analysis.risk.forecast` sets the factor
        model's."""
        expected = {day: self.expected(day, of, against) for day in self.dates()}
        returns = forecast.portfolio_returns(self.run, of)
        active = forecast.active_returns(self.run, of, against) if against else None

        return forecast.forecast_check(expected, returns, active, self.run.periods_per_year)

    def bias_statistics(self,
                        of: str = "fund",
                        against: str | None = None) -> dict[str, float | None]:
        """The bias statistic of the expected thematic volatility, and of
        the expected tracking error against *against*."""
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
                  day: pd.Timestamp) -> ThematicModel:
        """The model for the rebalance on *day*, on the sessions before it."""
        regressors = self.themes.theme_returns().dropna()
        before = regressors.loc[regressors.index < day]
        names = self.held(day)

        if not names:
            raise CalculationError("Thematic model", f"no portfolio held a name on {day.date()}")

        peers = self.themes.factors.universe_on(day) if self.shrinkage else None
        sectors = self._sectors_on(day) if self.shrinkage else None

        return estimate(before, self._name_returns(), names, self.window,
                        self.run.periods_per_year, self.half_life, sectors, peers)

    def _name_returns(self) -> pd.DataFrame:
        """The run's daily name returns, by name."""
        if self._returns is None:
            returns = self.run.tables[NAME_RETURNS].sort_index()
            self._returns = returns.set_axis(returns.columns.astype(str), axis=1)

        return self._returns

    def _sectors_on(self,
                    day: pd.Timestamp) -> pd.Series:
        """Each name's sector at the rebalance on *day*; none without the
        field."""
        if self._sectors is None:
            self._sectors = sectors_by_rebalance(self.run.tables.get(REFERENCE),
                                                 self.sector_field)

        return self._sectors.get(day, pd.Series(dtype=object))

    def _own_volatility(self,
                        model: ThematicModel,
                        day: pd.Timestamp,
                        of: str) -> float:
        """The portfolio's own expected thematic volatility on *day*."""
        weights = self._vector(model, day, of, None)

        return _volatility(weights, model.covariance_times(weights))

    def _vector(self,
                model: ThematicModel,
                day: pd.Timestamp,
                of: str,
                against: str | None) -> pd.Series:
        """The portfolio's weights (less *against*'s) on the model's names."""
        weights = self.weights(day, of).reindex(model.names).fillna(0.0)

        if against is not None:
            weights = weights - self.weights(day, against).reindex(model.names).fillna(0.0)

        return weights


def _volatility(weights: pd.Series,
                moved: pd.Series) -> float:
    """The volatility of *weights*, from the covariance times them."""
    return float(np.sqrt(max(float(weights @ moved), 0.0)))


def _split(model: ThematicModel,
           weights: pd.Series,
           prefix: str) -> dict[str, float]:
    """The volatility (or, with prefix ``tracking_``, the tracking error) and
    the market's, the themes', each theme's and the specific contributions
    to it; for the volatility, the themes' share of the variance too."""
    parts, specific = model.variance_parts(weights)
    total = float(parts.sum()) + specific
    sigma = float(np.sqrt(max(total, 0.0)))
    scale = 1.0 / sigma if sigma > 0.0 else 0.0
    themes = float(parts.drop(MARKET_FACTOR).sum())
    found = {"tracking_error" if prefix else "volatility": sigma,
             f"{prefix}market": float(parts[MARKET_FACTOR]) * scale,
             f"{prefix}themes": themes * scale, f"{prefix}{SPECIFIC}": specific * scale}

    if not prefix:
        found["theme_share"] = themes / total if total > 0.0 else 0.0

    found.update({f"{prefix}{THEME}{code}": float(value) * scale
                  for code, value in parts.drop(MARKET_FACTOR).items()})

    return found


__all__ = ["ThematicRisk"]
