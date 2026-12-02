# src/beacon/analysis/risk/thematic_model.py
"""
The thematic model's risk forecast at one rebalance: the covariance of the
market's and the themes' returns, each name's betas to them, and what each
name's betas leave over.

    model = estimate(regressors, returns, names, window=252, periods_per_year=252,
                     half_life=126)
    model.exposures(weights)          # x = B' w, the market's and each theme's
    model.variance_parts(weights)     # each factor's part, and the specific part
    model.covariance_times(weights)   # (B F B' + D) w

**F** is the covariance of the daily market and theme returns over the
*window* sessions before the rebalance, by the estimator the models share
(`beacon.risk.covariance.weighted_covariance`), recent sessions weighted more
with a half-life. **B** holds each name's betas to them, its daily returns
regressed on them with an intercept over the same sessions, shrunk toward
its sector's (`beacon.analysis.risk.shrinkage`) when sectors are given.
**D** is each name's specific variance: the weighted variance of its daily
return less its betas times the market's and the themes' returns, with the
same weights. Its intercept changes nothing, since a variance is taken about
the mean. All three are annualised.

A portfolio's thematic exposures are ``x = B' w`` and its variance
``x' F x + w' D w``. The factor part splits exactly by factor, the market's
and each theme's ``x_k (F x)_k``, which add up to ``x' F x``; a part can be
negative, when a factor hedges the others.

The **effective number of bets** of a set of theme exposures is Meucci's: the
exposures are turned into exposures to the principal portfolios of the
themes' covariance (its eigenvectors), each principal portfolio's share of
the variance is ``p_k = lambda_k y_k^2 / sum lambda_j y_j^2``, and the number
is ``exp(-sum p_k log p_k)``: 1 when the risk is all one bet, ``n`` when it
is spread evenly over ``n`` uncorrelated ones.
"""
# BN-500, agreed with Karan on 2026-12-01: its own covariance forecast,
# separate from the factor risk model's, with a half-life by default.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...exceptions import CalculationError
from ...risk.covariance import weighted_covariance, weighted_variance
from .shrinkage import LOOKBACK, fitted, shrunk_betas


@dataclass(frozen=True)
class ThematicModel:
    """The thematic model at one rebalance, annualised.

    Attributes:
        covariance: ``F``, the market's and the themes' covariance, the
            market first.
        betas: ``B``, each name's beta to each, a row a name.
        specific_variance: ``D``, each name's specific variance.
        days: The sessions it was estimated on.
    """
    covariance: pd.DataFrame
    betas: pd.DataFrame
    specific_variance: pd.Series
    days: int

    @property
    def names(self) -> list[str]:
        """The names the model covers."""
        return [str(name) for name in self.betas.index]

    @property
    def factors(self) -> list[str]:
        """The market and the themes, in order."""
        return [str(factor) for factor in self.covariance.columns]

    def exposures(self,
                  weights: pd.Series) -> pd.Series:
        """``x = B' w``: the exposure of *weights* (on the model's names) to
        the market and each theme."""
        loadings = self.betas.loc[weights.index].to_numpy(dtype=float)

        return pd.Series(loadings.T @ weights.to_numpy(dtype=float), index=self.factors)

    def variance_parts(self,
                       weights: pd.Series) -> tuple[pd.Series, float]:
        """Each factor's part of the variance of *weights*, ``x_k (F x)_k``,
        and the specific part, ``w' D w``: together, the variance."""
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
             peers: Sequence[str] | None = None) -> ThematicModel:
    """The thematic model on the last *window* sessions of *regressors*.

    Args:
        regressors: The market's and the themes' daily returns before the
            rebalance, oldest first, the market first; days with a value
            missing are left out.
        returns: Every name's daily returns, days by names.
        names: The names to cover; one without a return on every session of
            the window is left out.
        window: The sessions it is estimated on.
        periods_per_year: The sessions in a year it is annualised by.
        half_life: The sessions over which a session's weight halves; every
            session the same when None.
        sectors: Each name's sector, by name, which its betas are shrunk
            toward; None for each name's own betas.
        peers: The names a name's betas are shrunk toward the average of,
            those in its sector; every name covered when None.

    Raises:
        CalculationError: If fewer than *window* sessions come before, or no
            name has a return on each of them.
    """
    regressors = regressors.dropna()

    if len(regressors) < window:
        raise CalculationError("Thematic model", f"{len(regressors)} sessions of theme returns, "
                                                 f"fewer than the {window} it is estimated on")

    block = regressors.iloc[-window:]
    panel = returns.reindex(index=block.index, columns=list(names))
    complete = panel.notna().all(axis=0).to_numpy()
    covered = [str(name) for name, whole in zip(names, complete, strict=True) if whole]

    if not covered:
        raise CalculationError("Thematic model", f"no name has a return on each of the "
                                                 f"{window} sessions it is estimated on")

    betas = _betas(regressors, returns, covered, window, sectors, peers)
    values = block.to_numpy(dtype=float)
    residuals = panel[covered].to_numpy(dtype=float) - values @ betas.to_numpy(dtype=float).T
    factors = list(block.columns)
    covariance = weighted_covariance(values, half_life) * periods_per_year
    specific = weighted_variance(residuals, half_life) * periods_per_year

    return ThematicModel(pd.DataFrame(covariance, index=factors, columns=factors),
                         betas, pd.Series(specific, index=covered), len(block))


def _betas(regressors: pd.DataFrame,
           returns: pd.DataFrame,
           covered: list[str],
           window: int,
           sectors: pd.Series | None,
           peers: Sequence[str] | None) -> pd.DataFrame:
    """Each covered name's betas over the last *window* sessions, shrunk
    toward its sector's when *sectors* are given."""
    # Fitted as a profile's are, so a covered name's are its fit over the
    # window exactly; a peer may reach back over its last two windows.
    lookback = regressors.iloc[-LOOKBACK * window:]

    if sectors is None:
        rows = returns.reindex(index=lookback.index, columns=covered)

        return fitted(lookback, rows, window).betas.reindex(covered)

    known = {str(name) for name in returns.columns}
    drawn = [str(name) for name in peers if str(name) in known] if peers is not None else None
    columns = list(dict.fromkeys([*covered, *(drawn or [])]))
    rows = returns.reindex(index=lookback.index, columns=columns)
    found = shrunk_betas(lookback, rows, sectors, window, peers=drawn)

    return found.shrunk.reindex(covered)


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


__all__ = ["ThematicModel", "effective_bets", "estimate"]
