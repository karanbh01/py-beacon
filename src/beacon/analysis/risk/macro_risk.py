# src/beacon/analysis/risk/macro_risk.py
"""
A run's expected risk from the macro model, the market and the macro
factors, at each rebalance: its own forecast, beside the factor risk
model's and the thematic model's, which it does not add up with.

    macro = MacroRisk(macro_returns, factor_analytics, weeks=104)
    macro.summary(against="index")     # a row a rebalance
    macro.contributions(day)           # by name
    macro.factor_contributions(day)    # the market, each factor and specific
    macro.correlations()               # the factors' correlations and bets

**Each rebalance's model** (`beacon.analysis.risk.regression_model`) is
estimated on the *weeks* weeks of the market's and the factors' weekly
returns (`beacon.analysis.risk.macro_returns`) to it: those ending on or
before it, as a name's macro betas are fitted over
(`beacon.analysis.risk.macro_model.weeks_to`), so the rebalance's own week
is in when it ends on the rebalance. **F** is their covariance, **B** each
name's macro betas, its weekly return over the risk-free rate regressed on
them and shrunk toward its sector's, the same as its profile's
``macro_betas``, and **D** each name's weekly residual variance, ``F`` and
``D`` annualised by 52 weeks and weighted by the macro options' half-life
when set. The rest is the returns-based models' shared calculation
(`beacon.analysis.risk.regression_risk`); the factors' figures are
``macro``, ``macro_share`` and ``factor/<name>``.
"""
# BN-501, agreed with Karan on 2026-12-01: as the thematic model's (BN-500),
# on the macro model's weekly series, with no half-life by default.
import pandas as pd

from .factors import FactorAnalytics
from .macro_model import WEEKS_A_YEAR, weeks_to
from .macro_returns import MacroReturns
from .macro_settings import WEEKS
from .regression_risk import SPECIFIC, RegressionRisk

FACTOR = "factor/"


class MacroRisk(RegressionRisk):
    """A run's expected risk from the macro model at each rebalance.

    Args:
        macro: The run's weekly macro returns, which the model is estimated
            on.
        factor_analytics: The run's factor model, which gives its rebalances
            and the peers a name's betas are shrunk toward.
        weeks: The weeks of returns to each rebalance it is estimated on.
        half_life: The weeks over which a week's weight halves; every week
            the same when None.
        shrinkage: Whether each name's betas are shrunk toward its sector's.
        sector_field: The reference field each name's sector is read from.
    """

    LABEL = "Macro model"
    GROUP, SHARE, PREFIX = "macro", "macro_share", FACTOR

    def __init__(self,
                 macro: MacroReturns,
                 factor_analytics: FactorAnalytics,
                 weeks: int = WEEKS,
                 half_life: int | None = None,
                 shrinkage: bool = True,
                 sector_field: str = "SECTOR"):
        super().__init__(factor_analytics, weeks, WEEKS_A_YEAR, half_life, shrinkage,
                         sector_field)
        self.macro = macro

    @property
    def codes(self) -> list[str]:
        """The macro factors the data has, in order."""
        return self.macro.available()

    def regressors(self) -> pd.DataFrame:
        """The market's and each macro factor's weekly returns."""
        return self.macro.macro_returns()

    def name_returns(self) -> pd.DataFrame:
        """Each name's weekly return over the risk-free rate."""
        return self.macro.name_returns()

    def before(self,
               regressors: pd.DataFrame,
               day: pd.Timestamp) -> pd.DataFrame:
        """The weeks ending on or before *day*, as a name's macro betas
        read."""
        return weeks_to(regressors, day)


__all__ = ["FACTOR", "SPECIFIC", "MacroRisk"]
