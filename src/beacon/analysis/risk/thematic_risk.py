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
including it, for every name a portfolio held on it whose daily returns
cover them. The rest, the split of the volatility and the tracking error
into the market, the themes and specific, the contributions, the
correlations and the checks, is the returns-based models' shared
calculation (`beacon.analysis.risk.regression_risk`). The themes' figures
are ``themes``, ``theme_share`` and ``theme/<code>``.
"""
# BN-500, agreed with Karan on 2026-12-01. BN-501: the calculation moved to
# regression_risk, shared with the macro model.
import pandas as pd

from ..panels import NAME_RETURNS
from ..performance.themes import HALF_LIFE
from .regression_risk import SPECIFIC, RegressionRisk
from .thematic_model import LABEL
from .theme_returns import ThemeReturns

THEME = "theme/"


class ThematicRisk(RegressionRisk):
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

    LABEL = LABEL
    GROUP, SHARE, PREFIX = "themes", "theme_share", THEME

    def __init__(self,
                 themes: ThemeReturns,
                 window: int = 252,
                 half_life: int | None = HALF_LIFE,
                 shrinkage: bool = True,
                 sector_field: str = "SECTOR"):
        super().__init__(themes.factors, window, themes.factors.run.periods_per_year,
                         half_life, shrinkage, sector_field)
        self.themes = themes
        self._returns: pd.DataFrame | None = None

    @property
    def codes(self) -> list[str]:
        """The themes' codes, in order."""
        return self.themes.codes

    def regressors(self) -> pd.DataFrame:
        """The market's and each theme's daily returns."""
        return self.themes.theme_returns()

    def name_returns(self) -> pd.DataFrame:
        """The run's daily name returns, by name."""
        if self._returns is None:
            returns = self.run.tables[NAME_RETURNS].sort_index()
            self._returns = returns.set_axis(returns.columns.astype(str), axis=1)

        return self._returns


__all__ = ["SPECIFIC", "THEME", "ThematicRisk"]
