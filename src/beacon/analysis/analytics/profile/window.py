# src/beacon/analysis/analytics/profile/window.py
"""What a name's profile reads of the run: the comparator, the analysis
window's days, the run's rebalances, each portfolio's weights, the name's
returns, the risk model's work and what its betas are shrunk toward."""
# BN-491: moved out of the profile's own module, unchanged, to keep it to
# size as its parts grow. BN-500: sectors_by_rebalance moved beside the
# shrinkage, which the thematic model reads too; still importable from here.
from typing import Any

import pandas as pd

from ....exceptions import CalculationError
from ...panels import NAME_RETURNS, REFERENCE
from ...reports.statistics import TOO_SHORT, Unavailable
from ...risk.liquidity import PORTFOLIOS
from ...risk.shrinkage import SectorTargets, sectors_by_rebalance


class RunWindow:
    """The run a profile is of, over its analysis window."""

    name: str
    _context: Any
    _whole: Any
    _against: str | None

    def comparator(self) -> str | None:
        """The comparator active figures are measured against: the one
        given, else the one the analysis tracks."""
        against: str | None = self._against or self._context.tracked

        return against

    def rebalances(self) -> list[pd.Timestamp]:
        """The run's rebalances."""
        reference = self._context.run.tables.get(REFERENCE)

        if reference is None or reference.empty:
            return []

        return sorted(pd.Timestamp(day) for day in reference.index.get_level_values(0).unique())

    def _within(self) -> list[pd.Timestamp]:
        """The run's rebalances in the analysis window."""
        days = self.days()

        return [day for day in self.rebalances() if days[0] <= day <= days[-1]]

    def _returns(self) -> pd.Series:
        """The name's daily returns the run kept; none when it kept none."""
        returns = self._whole.run.tables[NAME_RETURNS]
        returns = returns.set_axis(returns.columns.astype(str), axis=1)

        return returns[self.name] if self.name in returns.columns else pd.Series(dtype=float)

    def days(self) -> pd.DatetimeIndex:
        """The analysis window's days, or `Unavailable` when it has none."""
        found = pd.DatetimeIndex(self._context.performance.returns.index)

        if not len(found):
            raise Unavailable(TOO_SHORT)

        return found

    def portfolios(self) -> dict[str, pd.DataFrame]:
        """Each portfolio's daily weights the run kept, by portfolio."""
        tables = self._context.run.tables
        found = {book: tables.get(table_name) for book, table_name in PORTFOLIOS.items()}

        return {book: held for book, held in found.items()
                if held is not None and not held.empty}

    def _fitted(self,
                table: str) -> pd.DataFrame:
        """A table of the risk model's work at every rebalance
        (`Context.name_risk`, `Context.name_exposures`)."""
        try:
            found: pd.DataFrame = getattr(self._whole, table)
        except CalculationError as error:
            raise Unavailable(TOO_SHORT, str(error)) from error

        return found

    def _peers(self,
               model: str,
               regressors: pd.DataFrame,
               returns: pd.DataFrame | None = None,
               window: int | None = None) -> SectorTargets | None:
        """What the name's betas on *regressors* (the *model*'s: factors,
        themes or the macro factors) are shrunk toward, worked out once for
        the run's every name; None when the analysis options do not shrink
        them. The names' *returns* are the run's daily ones, over the rolling
        window's days, unless given with their *window*."""
        # BN-498: kept by the whole run's context, so a profile of another
        # name, in its sector or not, reads the same peers' fits. BN-499: the
        # macro model's on weekly returns, over its own window.
        context = self._whole
        options = context.options

        if not options.betas.shrinkage:
            return None

        window = window or options.rolling.window
        field = options.exposures.sector_field

        def build() -> SectorTargets:
            found = returns

            if found is None:
                found = context.run.tables[NAME_RETURNS]
                found = found.set_axis(found.columns.astype(str), axis=1)

            return SectorTargets(regressors, found, context.factor_analytics.universe_on,
                                 sectors_by_rebalance(context.run.tables.get(REFERENCE), field),
                                 window)

        found: SectorTargets = context.kept(("name_betas", model, window, field), build)

        return found
