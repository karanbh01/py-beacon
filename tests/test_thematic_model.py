# tests/test_thematic_model.py
"""BN-500: the thematic model's estimator at one rebalance: the covariance of
the market's and the themes' returns (F), each name's betas to them (B), each
name's specific variance (D), the half-life, shrinkage and the effective
number of bets.

Checked on panels built to a known F and D: the market and two themes drawn
with a set covariance, and each name an exact combination of them plus
independent noise of its own size.
"""

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.performance.themes import HALF_LIFE, ThemeSettings
from beacon.analysis.reports.options import (
    describe,
)
from beacon.analysis.risk.shrinkage import shrunk_betas
from beacon.analysis.risk.thematic_model import effective_bets, estimate
from beacon.risk.covariance import weighted_covariance, weighted_variance

# -- a panel with a known F and D ---------------------------------------------

YEAR = 252
SESSIONS = 300
FACTORS = ["market", "ai", "space"]
# Daily volatilities and correlations of the market and the two themes.
SPREADS = np.array([0.010, 0.006, 0.004])
LINKED = np.array([[1.0, 0.2, -0.1], [0.2, 1.0, 0.3], [-0.1, 0.3, 1.0]])
TRUE_F = LINKED * np.outer(SPREADS, SPREADS)
LOADINGS = np.array([[1.0, 1.0, 0.0], [1.1, 0.0, 1.0], [0.9, 0.5, 0.5], [1.0, 0.0, 0.0],
                     [1.2, -0.3, 0.2], [0.8, 0.2, 0.0]])
NOISE = np.array([0.002, 0.003, 0.001, 0.004, 0.002, 0.003])
PANEL_NAMES = [f"P{i}" for i in range(len(LOADINGS))]
PANEL_DAYS = pd.bdate_range("2022-01-03", periods=SESSIONS)


def panel(seed: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The factors' daily returns and the names' built from them."""
    random = np.random.default_rng(seed)
    drawn = random.standard_normal((SESSIONS, 3)) @ np.linalg.cholesky(TRUE_F).T
    noise = random.standard_normal((SESSIONS, len(NOISE))) * NOISE
    regressors = pd.DataFrame(drawn, index=PANEL_DAYS, columns=FACTORS)
    returns = pd.DataFrame(drawn @ LOADINGS.T + noise, index=PANEL_DAYS, columns=PANEL_NAMES)

    return regressors, returns


@pytest.fixture(scope="module")
def known():
    regressors, returns = panel()

    return regressors, returns, estimate(regressors, returns, PANEL_NAMES, SESSIONS, YEAR,
                                         half_life=None)


WEIGHTS = pd.Series([0.3, 0.2, 0.15, 0.15, 0.1, 0.1], index=PANEL_NAMES)
BENCHMARK = pd.Series(1.0 / len(PANEL_NAMES), index=PANEL_NAMES)


class TestTheEstimate:

    def test_f_is_the_shared_estimator_s_covariance_a_year(self,
                                                           known):
        regressors, _, model = known

        np.testing.assert_allclose(model.covariance.to_numpy(),
                                   weighted_covariance(regressors.to_numpy(), None) * YEAR,
                                   rtol=1e-12)
        np.testing.assert_allclose(model.covariance.to_numpy(), TRUE_F * YEAR,
                                   atol=0.15 * float(TRUE_F[0, 0]) * YEAR)
        assert model.factors == FACTORS and model.days == SESSIONS

    def test_b_gives_back_the_loadings(self,
                                       known):
        _, _, model = known
        # Four standard errors, about: a name's noise over a factor's spread
        # over the root of the sessions.
        bound = 4.0 * np.outer(NOISE, 1.0 / SPREADS) / np.sqrt(SESSIONS)

        assert (np.abs(model.betas.loc[PANEL_NAMES].to_numpy() - LOADINGS) < bound).all()

    def test_d_is_the_residuals_variance_a_year(self,
                                                known):
        regressors, returns, model = known
        residuals = returns.to_numpy() - regressors.to_numpy() @ model.betas.to_numpy().T

        np.testing.assert_allclose(model.specific_variance.to_numpy(),
                                   weighted_variance(residuals, None) * YEAR, rtol=1e-12)
        np.testing.assert_allclose(model.specific_variance.to_numpy(), NOISE ** 2 * YEAR,
                                   rtol=0.25)

    def test_the_variance_is_x_f_x_plus_w_d_w(self,
                                              known):
        _, _, model = known
        loadings = model.betas.to_numpy()
        full = (loadings @ model.covariance.to_numpy() @ loadings.T
                + np.diag(model.specific_variance.to_numpy()))
        exposure = model.exposures(WEIGHTS)
        parts, specific = model.variance_parts(WEIGHTS)

        assert float(parts.sum()) == pytest.approx(
            float(exposure @ model.covariance.to_numpy() @ exposure), rel=1e-12)
        assert float(parts.sum()) + specific == pytest.approx(
            float(WEIGHTS @ full @ WEIGHTS), rel=1e-12)
        np.testing.assert_allclose(model.covariance_times(WEIGHTS).to_numpy(), full @ WEIGHTS,
                                   rtol=1e-12)

    def test_a_name_without_every_session_is_left_out(self):
        regressors, returns = panel()
        returns.iloc[10, 0] = np.nan
        model = estimate(regressors, returns, PANEL_NAMES, SESSIONS, YEAR)

        assert model.names == PANEL_NAMES[1:]

    def test_too_few_sessions_or_no_name_is_refused(self):
        from beacon.exceptions import CalculationError

        regressors, returns = panel()

        with pytest.raises(CalculationError, match="fewer than"):
            estimate(regressors.iloc[:50], returns, PANEL_NAMES, 100, YEAR)

        with pytest.raises(CalculationError, match="no name"):
            estimate(regressors, returns * np.nan, PANEL_NAMES, 100, YEAR)


class TestTheHalfLife:

    def test_none_is_the_equal_weighted_estimate(self):
        regressors, returns = panel()
        model = estimate(regressors, returns, PANEL_NAMES, 200, YEAR, half_life=None)
        block = regressors.iloc[-200:].to_numpy()

        np.testing.assert_allclose(model.covariance.to_numpy(),
                                   np.cov(block, rowvar=False, ddof=1) * YEAR, rtol=1e-12)

    def test_126_differs_and_weights_recent_sessions_more(self):
        regressors, returns = panel()
        # A calm first half and a stormy second: recent sessions count more.
        regressors.iloc[SESSIONS // 2:] *= 3.0
        returns = returns.copy()
        returns.iloc[SESSIONS // 2:] *= 3.0
        equal = estimate(regressors, returns, PANEL_NAMES, SESSIONS, YEAR, half_life=None)
        weighted = estimate(regressors, returns, PANEL_NAMES, SESSIONS, YEAR, half_life=126)

        assert (np.diag(weighted.covariance) > np.diag(equal.covariance)).all()
        assert (weighted.specific_variance > equal.specific_variance).all()
        np.testing.assert_allclose(weighted.covariance.to_numpy(),
                                   weighted_covariance(regressors.to_numpy(), 126) * YEAR,
                                   rtol=1e-12)

    def test_the_default_is_126_and_a_bad_one_is_refused(self):
        assert HALF_LIFE == 126 and ThemeSettings().half_life == 126
        assert ThemeSettings(half_life=None).half_life is None
        assert ThemeSettings(half_life=63.0).half_life == 63

        for bad in (0, -5, 2.5):
            with pytest.raises(ValueError, match="half_life"):
                ThemeSettings(half_life=bad)

    def test_the_option_is_described(self):
        theme = next(section for section in describe() if section["name"] == "theme")
        found = next(item for item in theme["parameters"] if item["name"] == "half_life")

        assert theme["label"] == "Thematic model"
        assert (found["default"], found["type"], found["minimum"]) == (126, "integer", 1)


class TestShrinkage:

    def test_the_betas_are_shrunk_toward_the_sector_s(self):
        regressors, returns = panel()
        sectors = pd.Series(["A", "A", "A", "B", "B", "B"], index=PANEL_NAMES)
        model = estimate(regressors, returns, PANEL_NAMES[:4], 200, YEAR, sectors=sectors,
                         peers=PANEL_NAMES)
        expected = shrunk_betas(regressors, returns, sectors, 200, peers=PANEL_NAMES).shrunk

        pd.testing.assert_frame_equal(model.betas, expected.loc[PANEL_NAMES[:4]],
                                      check_names=False, check_index_type=False)

    def test_peers_limit_whom_a_name_is_shrunk_toward(self):
        regressors, returns = panel()
        sectors = pd.Series("A", index=PANEL_NAMES)
        every = shrunk_betas(regressors, returns, sectors, 200).shrunk
        fewer = shrunk_betas(regressors, returns, sectors, 200, peers=PANEL_NAMES[:3]).shrunk

        assert not np.allclose(every.to_numpy(), fewer.to_numpy())


class TestEffectiveBets:

    def test_one_when_exposed_to_one_theme_alone(self):
        covariance = pd.DataFrame(np.diag([0.04, 0.09, 0.01]), index=list("abc"),
                                  columns=list("abc"))

        assert effective_bets(covariance, pd.Series({"b": 0.7})) == pytest.approx(1.0)

    @pytest.mark.parametrize("themes", [2, 3, 5])
    def test_n_for_equal_risk_on_n_uncorrelated_themes(self,
                                                       themes):
        variances = np.linspace(0.01, 0.05, themes)
        codes = [f"t{i}" for i in range(themes)]
        covariance = pd.DataFrame(np.diag(variances), index=codes, columns=codes)
        exposures = pd.Series(1.0 / np.sqrt(variances), index=codes)

        assert effective_bets(covariance, exposures) == pytest.approx(themes, rel=1e-10)

    def test_correlated_themes_count_as_fewer_bets(self):
        codes = ["a", "b"]
        linked = pd.DataFrame([[1.0, 0.9], [0.9, 1.0]], index=codes, columns=codes)
        apart = pd.DataFrame(np.eye(2), index=codes, columns=codes)
        exposures = pd.Series([1.0, 0.2], index=codes)

        assert 1.0 <= effective_bets(linked, exposures) < effective_bets(apart, exposures)

    def test_blank_without_exposure(self):
        covariance = pd.DataFrame(np.eye(2), index=["a", "b"], columns=["a", "b"])

        assert np.isnan(effective_bets(covariance, pd.Series({"a": 0.0, "b": 0.0})))
