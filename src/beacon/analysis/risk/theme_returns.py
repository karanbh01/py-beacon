# src/beacon/analysis/risk/theme_returns.py
"""
Each theme's daily return: what a basket of the theme's names earned beyond
the market. Themes sit beside the risk model, never inside it: they are not
in its cross-section, its covariance or its factors.

    themes = ThemeReturns(factor_analytics, ThemeSettings())
    themes.theme_returns()     # a row a day: the market's, then each theme's
    themes.market_returns()    # the market's alone, which the macro model reads too

**The basket.** Each day, each name in it is weighted by its market cap at
the close before times its score on the theme in force (see
`beacon.analysis.performance.themes`), so a name with no score on a theme
weighs nothing in its basket. The basket is the index's names by default,
the universe the factor returns are estimated over, or every name the data
scores on one of the themes (``basket="scored"``). Every name is in it,
including one whose beta is being fitted, so every name's beta is to the
same theme return.

**Less the market.** A theme's return is its basket's return less the
market's, the return of the factor model's universe weighted by the same
caps. A theme whose basket has no weight on a day earns 0 that day, and a
day on which no name in the universe has both a return and a cap is left
out.

**What is in force.** A day after a rebalance takes the universe and the
scores at the last rebalance before it, as the factor returns take their
exposures. A day before the run's first rebalance, which a name's betas
reach back to, takes the universe at the first rebalance and the scores in
force on the day before, read point in time from the data. A score counts
for the run's ``max_theme_score_age_days`` after its date, 730 unless set,
and a name with none newer scores 0 after that. A name's cap is
its close in the portfolio's currency times its shares outstanding, as the
factor model's; its returns are the run's, or for a name the run did not
hold, measured the same way from the data.
"""
# BN-490, agreed with Karan on 2026-11-29/30: a basket return less the
# market's, cap times score weighted, no leave-one-out.
import numpy as np
import pandas as pd

from ...data.base import as_of_position
from ...data.prices import PRICE_COLUMN, converted, wide_columns
from ...data.returns import name_returns
from ...exceptions import CalculationError
from ...risk.model import MARKET_FACTOR
from ..panels import NAME_RETURNS, on_sessions
from ..performance.themes import SCORED_BASKET, ThemeSettings
from ..snapshots import SHARES_COLUMN, THEMES_TYPE
from .factors import FactorAnalytics

# How many sessions a close may be carried before a name's cap is unknown.
STALE_SESSIONS = 5

# The stretch of days before the run's first rebalance.
BEFORE = -1


class ThemeReturns:
    """Each theme's daily return, its basket's less the market's.

    Args:
        factors: The run's factor analytics, whose rebalances, universe and
            data the returns are measured with; the themes never enter them.
        settings: The themes and the basket.
    """

    def __init__(self,
                 factors: FactorAnalytics,
                 settings: ThemeSettings):
        self.factors = factors
        self.settings = settings
        self._returns: pd.DataFrame | None = None
        self._market: pd.Series | None = None

    @property
    def codes(self) -> list[str]:
        """The themes' codes, in order."""
        return list(self.settings.codes)

    def has_scores(self) -> bool:
        """Whether the data scores names on any of the themes."""
        fields = set(self.factors.source.features.fields(THEMES_TYPE))

        return bool(fields & set(self.codes))

    def theme_returns(self) -> pd.DataFrame:
        """Each day's return to the market and to each theme less the
        market, by code, from the run's second day.

        Raises:
            CalculationError: If the run kept no name returns or has no
                rebalance.
        """
        if self._returns is None:
            self._returns = self._estimated(self.codes)

        return self._returns

    def market_returns(self) -> pd.Series:
        """Each day's return to the market, from the run's second day: the
        theme returns' first column, worked out without the themes when
        they have not been.

        Raises:
            CalculationError: As `theme_returns` does.
        """
        # BN-499: the macro model's market, the same as the thematic model's.
        if self._returns is not None:
            return self._returns[MARKET_FACTOR]

        if self._market is None:
            self._market = self._estimated([])[MARKET_FACTOR]

        return self._market

    def _estimated(self,
                   codes: list[str]) -> pd.DataFrame:
        """The market's and *codes*' returns, worked out a stretch between
        rebalances at a time, on each of which the universe and the scores
        stay the same."""
        tables = self.factors.run.tables
        rebalances = pd.DatetimeIndex(self.factors.dates)

        if NAME_RETURNS not in tables or not len(rebalances):
            raise CalculationError("Theme returns", "the run kept no name returns or "
                                                    "rebalances")

        returns = tables[NAME_RETURNS].sort_index()
        returns = returns.set_axis(returns.columns.astype(str), axis=1)
        days = pd.DatetimeIndex(returns.index)
        stretches = _stretches(days, rebalances)
        universes = {at: self.factors.universe_on(rebalances[max(at, 0)]) for at in stretches}
        # Each stretch's basket: its universe, or every name scored.
        scored = (self._scored_names() if self.settings.basket == SCORED_BASKET and codes
                  else None)
        baskets = {at: universe if scored is None else scored
                   for at, universe in universes.items()}
        names = sorted({name for at in stretches for name in [*universes[at], *baskets[at]]})

        gains = self._name_returns(returns, names)
        caps = self._caps(names, days).shift(1)
        # The day each row's scores stand on: the day before, before the
        # first rebalance, else the last rebalance before it.
        stands = {at: ([days[row - 1] for row in rows] if at == BEFORE
                       else [rebalances[at]] * len(rows)) for at, rows in stretches.items()}
        scores = self._scores(names, sorted({day for found in stands.values() for day in found}),
                              codes)
        found: dict[pd.Timestamp, list[float]] = {}

        for at, rows in stretches.items():
            universe, basket = universes[at], baskets[at]
            columns = list(dict.fromkeys([*universe, *basket]))
            on = {code: table.reindex(index=stands[at], columns=columns).fillna(0.0)
                  for code, table in scores.items()}
            fitted = _stretch(gains.iloc[rows][columns].to_numpy(dtype=float),
                              caps.iloc[rows][columns].to_numpy(dtype=float),
                              np.isin(columns, universe), np.isin(columns, basket), on)
            found.update({days[rows[day]]: values for day, values in fitted.items()})

        table = pd.DataFrame.from_dict(dict(sorted(found.items())), orient="index",
                                       columns=[MARKET_FACTOR, *codes], dtype=float)
        table.index = pd.DatetimeIndex(table.index)

        return table

    def _scored_names(self) -> list[str]:
        """Every name the data scores on one of the themes."""
        features = self.factors.source.features.data

        if features.empty:
            return []

        rows = features[(features["TYPE"] == THEMES_TYPE) & features["FIELD"].isin(self.codes)]

        return sorted({str(name) for name in rows.index.get_level_values("IDENTIFIER")})

    def _name_returns(self,
                      returns: pd.DataFrame,
                      names: list[str]) -> pd.DataFrame:
        """The run's returns of *names*, and for those it did not hold, the
        same returns measured from the data on the run's days."""
        missing = [name for name in names if name not in returns.columns]

        if not missing:
            return returns.reindex(columns=names)

        days = returns.index
        start, end = str((days[0] - pd.Timedelta(days=10)).date()), str(days[-1].date())
        measured = name_returns(self.factors.source, missing, start, end,
                                self.factors.run.currency)
        extra = on_sessions(measured.rename(columns=str), pd.DatetimeIndex(days))

        return pd.concat([returns, extra], axis=1).reindex(columns=names)

    def _caps(self,
              names: list[str],
              days: pd.DatetimeIndex) -> pd.DataFrame:
        """Each name's market cap at each of *days*' closes, in the
        portfolio's currency; missing where unknown."""
        source = self.factors.source
        start = str((days[0] - pd.Timedelta(days=10)).date())
        market = wide_columns(source, names, start, str(days[-1].date()),
                              [PRICE_COLUMN, SHARES_COLUMN])
        local = market[PRICE_COLUMN]

        if local.empty:
            return pd.DataFrame(np.nan, index=days, columns=names)

        every = local.index.union(days)
        closes = converted(source, local, self.factors.run.currency).reindex(every)
        shares = market[SHARES_COLUMN].reindex(index=local.index, columns=local.columns)
        caps = closes.ffill(limit=STALE_SESSIONS) * shares.reindex(every).ffill()

        return caps.reindex(index=days, columns=names)

    def _scores(self,
                names: list[str],
                dates: list[pd.Timestamp],
                codes: list[str]) -> dict[str, pd.DataFrame]:
        """Each of *codes*' scores of *names* in force on each of *dates*, held
        between 0 and 1 and 0 where a name has none: a table a theme, dates
        by name. A score older than the run's limit is not in force."""
        features = self.factors.source.features
        # BN-492: the run's recorded limit, as its kept theme scores read.
        oldest = self.factors.run.max_theme_score_age_days

        return {code: features.table_as_of(names, code, dates, THEMES_TYPE,
                                           oldest).clip(0.0, 1.0)
                for code in codes}


def _stretches(days: pd.DatetimeIndex,
               rebalances: pd.DatetimeIndex) -> dict[int, list[int]]:
    """Each day's row from the second on, by the position of the last
    rebalance before it, or `BEFORE` the first."""
    found: dict[int, list[int]] = {}

    for row in range(1, len(days)):
        at = as_of_position(rebalances, days[row] - pd.Timedelta(days=1))
        found.setdefault(BEFORE if at is None else at, []).append(row)

    return found


def _stretch(block: np.ndarray,
             caps: np.ndarray,
             universe: np.ndarray,
             basket: np.ndarray,
             scores: dict[str, pd.DataFrame]) -> dict[int, list[float]]:
    """The market's and each theme's return over one stretch, by day: the
    names' returns (*block*, days by names) weighted by the caps the close
    before, over the *universe* for the market and over the *basket* times
    each theme's *scores* for the theme, less the market's. A day with no
    name in the universe priced is left out."""
    known = ~np.isnan(block) & (np.nan_to_num(caps) > 0.0)
    weights = np.where(known, np.nan_to_num(caps), 0.0)
    gains = np.where(known, block, 0.0)
    market_weights = weights * universe[None, :]
    total = market_weights.sum(axis=1)
    market = (market_weights * gains).sum(axis=1) / np.where(total > 0.0, total, 1.0)
    found = [market]

    for table in scores.values():
        held = weights * basket[None, :] * table.to_numpy(dtype=float)
        size = held.sum(axis=1)
        earned = (held * gains).sum(axis=1) / np.where(size > 0.0, size, 1.0)
        found.append(np.where(size > 0.0, earned - market, 0.0))

    return {int(day): [float(column[day]) for column in found]
            for day in np.flatnonzero(total > 0.0)}


__all__ = ["ThemeReturns"]
