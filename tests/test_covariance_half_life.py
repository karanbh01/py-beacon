# tests/test_covariance_half_life.py
"""BN-497: one covariance estimator for the models, equal-weighted over the
model's window or, with a half-life, weighting recent periods more.

The estimator is checked on small random panels and on a panel whose
volatility triples halfway through. The risk model is checked on
test_global_risk_model's synthetic run of 60 names over three years of
sessions: the styles model on daily returns and the global model on weekly
ones.
"""
import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from beacon.analysis.reports.options import AnalysisOptions, RiskModelOptions, describe
from beacon.analysis.risk import risk_store
from beacon.analysis.risk.model import FACTOR, RebalanceRiskModels, RiskModelSettings
from beacon.exceptions import CalculationError
from beacon.risk.covariance import half_life_weights, weighted_covariance, weighted_variance
from beacon.strategy import default_factors
from test_global_risk_model import REBALANCES, styles, synthetic_run

PERIODS = 120
SERIES = 4

# A panel whose volatility triples halfway: 1% a period, then 3%.
CALM, STORMY = 0.01, 0.03


def panel(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 0.01, (PERIODS, SERIES))


def regime_change() -> np.ndarray:
    rng = np.random.default_rng(3)
    calm = rng.normal(0.0, CALM, (500, SERIES))
    stormy = rng.normal(0.0, STORMY, (500, SERIES))

    return np.vstack([calm, stormy])


class TestTheWeights:

    def test_without_a_half_life_every_period_counts_the_same(self):
        weights = half_life_weights(10)

        np.testing.assert_array_equal(weights, np.full(10, 0.1))

    @pytest.mark.parametrize("half_life", [1, 5, 21, 126])
    def test_they_add_up_to_one(self,
                                half_life):
        assert half_life_weights(PERIODS, half_life).sum() == pytest.approx(1.0, abs=1e-15)

    @pytest.mark.parametrize("half_life", [1, 5, 21])
    def test_they_halve_every_half_life(self,
                                        half_life):
        weights = half_life_weights(PERIODS, half_life)

        # The most recent period is last: one half-life older weighs half.
        ratios = weights[:-half_life] / weights[half_life:]

        np.testing.assert_allclose(ratios, 0.5, rtol=1e-12)
        assert weights[-1] == weights.max()

    @pytest.mark.parametrize("half_life", [0, -3, 0.0, float("nan"), float("inf")])
    def test_a_half_life_that_is_not_a_positive_number_is_refused(self,
                                                                   half_life):
        with pytest.raises(CalculationError, match="half_life"):
            half_life_weights(PERIODS, half_life)

        with pytest.raises(CalculationError, match="half_life"):
            weighted_covariance(panel(), half_life)

    def test_too_few_periods_are_refused(self):
        with pytest.raises(CalculationError, match="at least 2 periods"):
            weighted_covariance(panel()[:1], 5)

        with pytest.raises(CalculationError, match="2-D"):
            weighted_variance(panel()[:, 0], 5)


class TestTheEstimate:

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_without_a_half_life_it_is_the_sample_covariance_exactly(self,
                                                                    seed):
        values = panel(seed)

        np.testing.assert_array_equal(weighted_covariance(values),
                                      np.cov(values, rowvar=False, ddof=1))
        np.testing.assert_array_equal(weighted_variance(values), values.var(axis=0, ddof=1))

    def test_equal_weights_by_hand_give_the_sample_covariance(self):
        # The weighted formula with weights all 1/n is the same estimator:
        # its divisor, 1 - Σw², is (n - 1)/n.
        values = panel()
        weights = half_life_weights(PERIODS)
        deviations = values - weights @ values
        by_hand = (deviations * weights[:, None]).T @ deviations / (1.0 - weights @ weights)

        np.testing.assert_allclose(by_hand, np.cov(values, rowvar=False, ddof=1), rtol=1e-12)

    def test_a_very_long_half_life_is_nearly_the_sample_covariance(self):
        values = panel()

        np.testing.assert_allclose(weighted_covariance(values, 1e9),
                                   np.cov(values, rowvar=False, ddof=1), rtol=1e-6)

    def test_the_variances_are_the_covariance_s_diagonal(self):
        values = panel()

        np.testing.assert_allclose(weighted_variance(values, 10),
                                   np.diag(weighted_covariance(values, 10)), rtol=1e-12)

    def test_it_is_symmetric_and_positive_semi_definite(self):
        found = weighted_covariance(panel(), 10)

        np.testing.assert_array_equal(found, found.T)
        assert np.linalg.eigvalsh(found).min() > 0.0

    def test_recent_periods_count_more(self):
        values = regime_change()
        equal = np.sqrt(weighted_variance(values)).mean()
        recent = np.sqrt(weighted_variance(values, 50)).mean()

        # Equal weights land between the regimes; a 50-period half-life over
        # 500 recent periods is almost all the recent one.
        assert CALM < equal < STORMY
        assert recent == pytest.approx(STORMY, rel=0.1)
        assert abs(recent - STORMY) < abs(equal - STORMY)

    def test_a_shorter_half_life_moves_further_toward_the_recent(self):
        values = regime_change()
        found = [float(np.trace(weighted_covariance(values, half_life)))
                 for half_life in (1000, 300, 100)]

        assert found == sorted(found)


def models(half_life: int | None = None,
           **settings) -> RebalanceRiskModels:
    return RebalanceRiskModels(synthetic_run(),
                               RiskModelSettings(kind=FACTOR, half_life=half_life, **settings),
                               exposures=styles)


def tracking_error(found: RebalanceRiskModels) -> float:
    """The model's tracking error for an equal-weighted portfolio against
    one holding the first name alone."""
    model = found.at(REBALANCES[1])
    names = model.asset_ids
    weights = {name: 1.0 / len(names) for name in names}

    return model.decompose_active_risk(weights, {names[0]: 1.0}).tracking_error


class TestTheRiskModel:

    @pytest.mark.parametrize("structure", ["styles", "global"])
    def test_without_a_half_life_the_figures_are_as_before(self,
                                                           structure):
        model = models(structure=structure).at(REBALANCES[1])
        returns = model.factor_returns.to_numpy()
        per_year = model.periods_per_year

        # The sample covariance over n - 1, as the model was estimated before.
        np.testing.assert_array_equal(model.factor_covariance.to_numpy(),
                                      np.cov(returns, rowvar=False, ddof=1) * per_year)

    def test_without_a_half_life_the_specific_variance_is_the_residuals(self):
        found = models(structure="styles")
        model = found.at(REBALANCES[1])
        names = model.asset_ids
        panel = found._window(REBALANCES[1])[names].to_numpy()
        residuals = panel - model.factor_returns.to_numpy() @ model.exposures.to_numpy().T

        np.testing.assert_allclose(model.specific_variance.to_numpy(),
                                   residuals.var(axis=0, ddof=1) * model.periods_per_year,
                                   rtol=1e-10)

    @pytest.mark.parametrize("structure", ["styles", "global"])
    def test_a_half_life_weights_both_the_factors_and_the_specific_risk(self,
                                                                         structure):
        plain = models(structure=structure).at(REBALANCES[1])
        weighted = models(26, structure=structure).at(REBALANCES[1])
        per_year = weighted.periods_per_year
        returns = weighted.factor_returns.to_numpy()

        # The fitted factor returns are the same; only their weighting differs.
        np.testing.assert_array_equal(returns, plain.factor_returns.to_numpy())
        np.testing.assert_allclose(weighted.factor_covariance.to_numpy(),
                                   weighted_covariance(returns, 26) * per_year, rtol=1e-12)
        assert not np.allclose(weighted.factor_covariance, plain.factor_covariance)
        assert not np.allclose(weighted.specific_variance, plain.specific_variance)

    def test_a_half_life_changes_the_expected_risk(self):
        assert tracking_error(models(21, structure="styles")) != pytest.approx(
            tracking_error(models(structure="styles")), rel=1e-6)

    def test_none_is_the_default(self):
        assert RiskModelSettings().half_life is None
        assert tracking_error(models(structure="styles")) == tracking_error(
            RebalanceRiskModels(synthetic_run(), RiskModelSettings(kind=FACTOR,
                                                                   structure="styles"),
                                exposures=styles))


class TestTheSettings:

    @pytest.mark.parametrize("half_life", [0, -1, 2.5])
    def test_a_half_life_below_one_or_not_whole_is_refused(self,
                                                           half_life):
        with pytest.raises(ValueError, match="half_life is a whole number"):
            RiskModelSettings(half_life=half_life)

    def test_a_whole_float_is_kept_as_a_whole_number(self):
        found = RiskModelSettings(half_life=63.0)

        assert found.half_life == 63
        assert isinstance(found.half_life, int)

    def test_the_options_carry_it_to_the_settings(self):
        options = AnalysisOptions(risk_model=RiskModelOptions(half_life=126))

        assert options.risk_model.settings().half_life == 126
        assert AnalysisOptions().risk_model.settings().half_life is None

    def test_the_options_refuse_a_bad_one(self):
        with pytest.raises(ValueError, match="half_life"):
            RiskModelOptions(half_life=0).settings()

    def test_it_is_described_for_a_form(self):
        section = next(item for item in describe() if item["name"] == "risk_model")
        found = next(item for item in section["parameters"] if item["name"] == "half_life")

        assert found["type"] == "integer"
        assert found["default"] is None
        assert found["minimum"] == 1


class TestTheStoredModel:

    def test_a_different_half_life_is_a_different_key(self):
        factors = default_factors()
        plain = RiskModelSettings(kind=FACTOR)
        keys = {risk_store.fingerprint(factors, replace(plain, half_life=half_life))
                for half_life in (None, 63, 126)}

        assert None not in keys
        assert len(keys) == 3

    def test_without_a_half_life_the_key_is_as_before(self):
        # A model kept before the half-life existed still matches.
        factors = default_factors()
        settings = RiskModelSettings(kind=FACTOR)
        before = {name: value for name, value in asdict(settings).items()
                  if name != "half_life"}
        text = json.dumps({"version": risk_store.VERSION,
                           "factors": risk_store.factor_store.fingerprint(factors, None),
                           "settings": before}, sort_keys=True, default=str)

        assert risk_store.fingerprint(factors, settings) == hashlib.sha256(
            text.encode("utf-8")).hexdigest()

