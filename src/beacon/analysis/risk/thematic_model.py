# src/beacon/analysis/risk/thematic_model.py
"""
The thematic model's risk forecast at one rebalance: the covariance of the
market's and the themes' daily returns, each name's betas to them, and what
each name's betas leave over.

    model = estimate(regressors, returns, names, window=252, periods_per_year=252,
                     half_life=126)
    model.exposures(weights)          # x = B' w, the market's and each theme's
    model.variance_parts(weights)     # each factor's part, and the specific part
    model.covariance_times(weights)   # (B F B' + D) w

The estimator is the one the returns-based models share
(`beacon.analysis.risk.regression_model`), on the *window* sessions of the
market's and the themes' daily returns before a rebalance: **F** their
covariance, **B** each name's betas to them, shrunk toward its sector's
when sectors are given, and **D** each name's specific variance, all
annualised, ``F`` and ``D`` with recent sessions weighted more by a
half-life. `effective_bets` gives Meucci's effective number of theme bets.
"""
# BN-500, agreed with Karan on 2026-12-01: its own covariance forecast,
# separate from the factor risk model's, with a half-life by default.
# BN-501: the estimator moved to regression_model, shared with the macro
# model; this keeps the thematic model's names for it.
from collections.abc import Sequence

import pandas as pd

from .regression_model import RegressionModel, effective_bets
from .regression_model import estimate as estimated

LABEL = "Thematic model"

ThematicModel = RegressionModel


def estimate(regressors: pd.DataFrame,
             returns: pd.DataFrame,
             names: Sequence[str],
             window: int,
             periods_per_year: int,
             half_life: int | None = None,
             sectors: pd.Series | None = None,
             peers: Sequence[str] | None = None) -> RegressionModel:
    """The thematic model on the last *window* sessions of *regressors*, the
    market's and the themes' daily returns before the rebalance, as
    `beacon.analysis.risk.regression_model.estimate` sets out.

    Raises:
        CalculationError: If fewer than *window* sessions come before, or no
            name has a return on each of them.
    """
    return estimated(regressors, returns, names, window, periods_per_year, half_life, sectors,
                     peers, LABEL)


__all__ = ["LABEL", "ThematicModel", "effective_bets", "estimate"]
