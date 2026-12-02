# src/beacon/analysis/risk/regression_model.py
"""
A returns-based model's risk forecast at one rebalance: the covariance of
the series the names' returns are regressed on, each name's betas to them,
and what each name's betas leave over. The thematic model (the market and
the themes, daily) and the macro model (the market and the macro factors,
weekly) both forecast risk with it.

    model = estimate(regressors, returns, names, window=252, periods_per_year=252,
                     half_life=126)
    model.exposures(weights)          # x = B' w, to the market and each series
    model.variance_parts(weights)     # each series' part, and the specific part
    model.covariance_times(weights)   # (B F B' + D) w

**F** is the covariance of the regressors' returns over the last *window*
periods given, by the estimator the models share
(`beacon.risk.covariance.weighted_covariance`), recent periods weighted
more with a half-life. **B** holds each name's betas to them, its returns
regressed on them with an intercept over the same periods, shrunk toward
its sector's (`beacon.analysis.risk.shrinkage`) when sectors are given.
**D** is each name's specific variance: the weighted variance of its return
less its betas times the regressors' returns, with the same weights. Its
intercept changes nothing, since a variance is taken about the mean. All
three are annualised by the periods in a year.

A portfolio's exposures are ``x = B' w`` and its variance
``x' F x + w' D w``. The factor part splits exactly by series, each one's
``x_k (F x)_k``, which add up to ``x' F x``; a part can be negative, when a
series hedges the others.

The **effective number of bets** of a set of exposures is Meucci's: the
exposures are turned into exposures to the principal portfolios of the
series' covariance (its eigenvectors), each principal portfolio's share of
the variance is ``p_k = lambda_k y_k^2 / sum lambda_j y_j^2``, and the
number is ``exp(-sum p_k log p_k)``: 1 when the risk is all one bet, ``n``
when it is spread evenly over ``n`` uncorrelated ones.
"""
# BN-501: the thematic model's estimator (BN-500), made to take any
# regressors, daily or weekly, so the macro model forecasts with it too.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...exceptions import CalculationError
from ...risk.covariance import weighted_covariance, weighted_variance
from .shrinkage import name_betas


@dataclass(frozen=True)
class RegressionModel:
    """A returns-based model at one rebalance, annualised.

    Attributes:
        covariance: ``F``, the regressors' covariance, the market first.
        betas: ``B``, each name's beta to each, a row a name.
        specific_variance: ``D``, each name's specific variance.
        periods: The periods (sessions or weeks) it was estimated on.
    """
    covariance: pd.DataFrame
    betas: pd.DataFrame
    specific_variance: pd.Series
    periods: int

    @property
    def days(self) -> int:
        """The periods it was estimated on: sessions for a daily model."""
        return self.periods

    @property
    def names(self) -> list[str]:
        """The names the model covers."""
        return [str(name) for name in self.betas.index]

    @property
    def factors(self) -> list[str]:
        """The regressors, in order, the market first."""
        return [str(factor) for factor in self.covariance.columns]

    def exposures(self,
                  weights: pd.Series) -> pd.Series:
        """``x = B' w``: the exposure of *weights* (on the model's names) to
        each regressor."""
        loadings = self.betas.loc[weights.index].to_numpy(dtype=float)

        return pd.Series(loadings.T @ weights.to_numpy(dtype=float), index=self.factors)

    def variance_parts(self,
                       weights: pd.Series) -> tuple[pd.Series, float]:
        """Each regressor's part of the variance of *weights*,
        ``x_k (F x)_k``, and the specific part, ``w' D w``: together, the
        variance."""
        exposure = self.exposures(weights)
        moved = self.covariance.to_numpy(dtype=float) @ exposure.to_numpy()
        specific = self.specific_variance.reindex(weights.index).to_numpy(dtype=float)
        vector = weights.to_numpy(dtype=float)

        return exposure * moved, float((specific * vector * vector).sum())

    def covariance_times(self,
                         weights: pd.Series) -> pd.Series:
        """``(B F B' + D) w``, without forming the names' covariance."""
        loadings = self.betas.loc[weights.index].to_numpy(dtype=float)
        factor = self.covariance.to_numpy(dtype=float)
        specific = self.specific_variance.reindex(weights.index).to_numpy(dtype=float)
        vector = weights.to_numpy(dtype=float)
        moved = loadings @ (factor @ (loadings.T @ vector)) + specific * vector

        return pd.Series(moved, index=weights.index)


def estimate(regressors: pd.DataFrame,
             returns: pd.DataFrame,
             names: Sequence[str],
             window: int,
             periods_per_year: int,
             half_life: int | None = None,
             sectors: pd.Series | None = None,
             peers: Sequence[str] | None = None,
             label: str = "Regression model") -> RegressionModel:
    """The model on the last *window* periods of *regressors*.

    Args:
        regressors: The regressors' returns up to the rebalance, as far as
            its window allows, oldest first, the market first; periods with
            a value missing are left out.
        returns: Every name's returns over the same periods, periods by
            names.
        names: The names to cover; one without a return on every period of
            the window is left out.
        window: The periods it is estimated on.
        periods_per_year: The periods in a year it is annualised by.
        half_life: The periods over which a period's weight halves; every
            period the same when None.
        sectors: Each name's sector, by name, which its betas are shrunk
            toward; None for each name's own betas.
        peers: The names a name's betas are shrunk toward the average of,
            those in its sector; every name covered when None.
        label: The model's name, in an error.

    Raises:
        CalculationError: If fewer than *window* periods are given, or no
            name has a return on each of them.
    """
    regressors = regressors.dropna()

    if len(regressors) < window:
        raise CalculationError(label, f"{len(regressors)} periods of returns, fewer than the "
                                      f"{window} it is estimated on")

    block = regressors.iloc[-window:]
    panel = returns.reindex(index=block.index, columns=list(names))
    complete = panel.notna().all(axis=0).to_numpy()
    covered = [str(name) for name, whole in zip(names, complete, strict=True) if whole]

    if not covered:
        raise CalculationError(label, f"no name has a return on each of the {window} periods "
                                      f"it is estimated on")

    betas = name_betas(regressors, returns, covered, window, sectors, peers)
    values = block.to_numpy(dtype=float)
    residuals = panel[covered].to_numpy(dtype=float) - values @ betas.to_numpy(dtype=float).T
    factors = list(block.columns)
    covariance = weighted_covariance(values, half_life) * periods_per_year
    specific = weighted_variance(residuals, half_life) * periods_per_year

    return RegressionModel(pd.DataFrame(covariance, index=factors, columns=factors),
                           betas, pd.Series(specific, index=covered), len(block))


def effective_bets(covariance: pd.DataFrame,
                   exposures: pd.Series) -> float:
    """Meucci's effective number of bets of *exposures* to the series of
    *covariance*: ``exp(-sum p log p)`` over the principal portfolios' shares
    of the variance; blank when the exposures carry no variance."""
    values, vectors = np.linalg.eigh((covariance.to_numpy(dtype=float)
                                      + covariance.to_numpy(dtype=float).T) / 2.0)
    held = vectors.T @ exposures.reindex(covariance.columns).fillna(0.0).to_numpy(dtype=float)
    risk = np.clip(values, 0.0, None) * held ** 2
    total = float(risk.sum())

    if total <= 0.0:
        return float("nan")

    shares = risk[risk > 0.0] / total

    return float(np.exp(-(shares * np.log(shares)).sum()))


__all__ = ["RegressionModel", "effective_bets", "estimate"]
