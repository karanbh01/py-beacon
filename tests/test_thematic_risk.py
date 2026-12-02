# tests/test_thematic_risk.py
"""BN-500: the thematic model's risk forecast on a run, and the statistics
built on it (the estimator itself is `test_thematic_model`'s).

The statistics run on `test_instrument_profile_themes`' thirty names, three
of them pure AI plays, with the fund tilted toward the AI names so it has a
tracking error against its equal-weighted index, and the names in three
sectors.
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.risk import RiskCategory
from beacon.analysis.data import RunData
from beacon.analysis.panels import FUND_WEIGHTS, NAME_RETURNS, REFERENCE, THEMES
from beacon.analysis.performance.themes import ThemeSettings
from beacon.analysis.placement import PART_OF
from beacon.analysis.reports import definitions
from beacon.analysis.reports.catalogue import CATALOGUE, CATEGORIES
from beacon.analysis.reports.context import Context
from beacon.analysis.reports.options import (
    AnalysisOptions,
    BetaOptions,
    RollingOptions,
)
from beacon.analysis.reports.statistics import (
    NO_DATA_STORE,
    NO_THEMES,
    RUN_PREDATES,
    TOO_SHORT,
    Summarised,
    Unavailable,
)
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk.factors import FactorAnalytics
from beacon.analysis.risk.thematic_risk import ThematicRisk
from beacon.analysis.risk.theme_returns import ThemeReturns
from beacon.analysis.statistic import Statistic
from test_instrument_profile_themes import NAMES, REBALANCES, SOURCE, THEMED, WINDOW, run

# -- a panel with a known F and D ---------------------------------------------



# -- the statistics on a run ----------------------------------------------------

YEAR = 252
AI = ThemeSettings(themes=("ai", "space"))
OPTIONS = AnalysisOptions(rolling=RollingOptions(window=WINDOW), theme=AI)
SECTORS = {name: f"S{i % 3}" for i, name in enumerate(NAMES)}
TILT = pd.Series([3.0 if name in THEMED else 1.0 for name in NAMES], index=NAMES)
TILT = TILT / TILT.sum()


def tilted(**tables: pd.DataFrame) -> RunData:
    """The run, its fund tilted toward the AI names and its names in three
    sectors."""
    base = run()
    days = base.tables[FUND_WEIGHTS].index
    reference = base.tables[REFERENCE].copy()
    reference["SECTOR"] = reference["IDENTIFIER"].map(SECTORS)
    held = {FUND_WEIGHTS: pd.DataFrame([TILT] * len(days), index=days), REFERENCE: reference}

    return run(**{**held, **tables})


def thematic(data: RunData | None = None,
             **settings) -> ThematicRisk:
    themes = ThemeReturns(FactorAnalytics(data or tilted(), SOURCE, factors=[]), AI)

    return ThematicRisk(themes, window=WINDOW, **settings)


@pytest.fixture(scope="module")
def model() -> ThematicRisk:
    return thematic()


def context(data: RunData | None = None,
            options: AnalysisOptions = OPTIONS,
            given=SOURCE) -> Context:
    return Context(data or tilted(), options, given, [])


def unavailable(statistic: str,
                data: RunData | None = None,
                options: AnalysisOptions = OPTIONS,
                given=SOURCE) -> str:
    with pytest.raises(Unavailable) as raised:
        CATALOGUE[statistic].compute(context(data, options, given))

    return raised.value.code


class TestTheExpectedRisk:

    def test_a_row_each_rebalance_with_the_window_before_it(self,
                                                            model):
        assert model.dates() == REBALANCES

    def test_the_parts_add_up_to_the_volatility(self,
                                                model):
        table = model.summary(against="index")

        np.testing.assert_allclose(table["market"] + table["themes"] + table["specific"],
                                   table["volatility"], rtol=1e-10)
        np.testing.assert_allclose(table["theme/ai"] + table["theme/space"], table["themes"],
                                   rtol=1e-10)
        np.testing.assert_allclose(table["themes"] / table["volatility"],
                                   table["theme_share"], rtol=1e-10)

    def test_the_active_parts_add_up_to_the_tracking_error(self,
                                                           model):
        table = model.summary(against="index")

        assert (table["tracking_error"] > 0.0).all()
        np.testing.assert_allclose(table["tracking_market"] + table["tracking_themes"]
                                   + table["tracking_specific"], table["tracking_error"],
                                   rtol=1e-10)
        # Tilted toward the AI names, its active risk is largely the theme's.
        assert (table["tracking_theme/ai"] > table["tracking_theme/space"]).all()

    def test_the_volatility_is_the_names_covariance_s(self,
                                                      model):
        day = REBALANCES[-1]
        found = model.model(day)
        loadings = found.betas.to_numpy()
        full = (loadings @ found.covariance.to_numpy() @ loadings.T
                + np.diag(found.specific_variance.to_numpy()))
        weights = TILT.reindex(found.names).fillna(0.0).to_numpy()
        active = weights - 1.0 / len(NAMES)
        expected = model.expected(day, against="index")

        assert expected["volatility"] == pytest.approx(np.sqrt(weights @ full @ weights))
        assert expected["tracking_error"] == pytest.approx(np.sqrt(active @ full @ active))
        assert expected["covered_weight"] == pytest.approx(1.0)

    def test_no_tracking_columns_without_a_comparator(self,
                                                      model):
        assert not any(column.startswith("tracking") for column in model.summary().columns)

    def test_the_half_life_changes_it_and_none_is_equal_weights(self):
        equal = thematic(half_life=None).model(REBALANCES[-1])
        weighted = thematic().model(REBALANCES[-1])
        themes = thematic(half_life=None).themes.theme_returns().dropna()
        block = themes.loc[themes.index < REBALANCES[-1]].iloc[-WINDOW:]

        np.testing.assert_allclose(equal.covariance.to_numpy(),
                                   np.cov(block.to_numpy(), rowvar=False) * YEAR, rtol=1e-10)
        assert not np.allclose(equal.covariance.to_numpy(), weighted.covariance.to_numpy())

    def test_without_shrinkage_the_betas_are_the_names_own(self):
        found = thematic(shrinkage=False).model(REBALANCES[-1])
        shrunk = thematic().model(REBALANCES[-1])

        assert not np.allclose(found.betas.to_numpy(), shrunk.betas.to_numpy())
        assert found.betas.loc["T00", "ai"] == pytest.approx(1.0, abs=0.05)


class TestNoLookAhead:

    def test_what_happens_on_and_after_a_rebalance_changes_nothing_at_it(self):
        day = REBALANCES[1]
        base = tilted()
        returns = base.tables[NAME_RETURNS].copy()
        returns.loc[returns.index >= day] *= -4.0
        changed = tilted(**{NAME_RETURNS: returns})
        before, after = thematic(base), thematic(changed)

        for field in ("covariance", "betas"):
            pd.testing.assert_frame_equal(getattr(before.model(day), field),
                                          getattr(after.model(day), field))

        pd.testing.assert_series_equal(before.model(day).specific_variance,
                                       after.model(day).specific_variance)
        assert not np.allclose(before.model(REBALANCES[2]).covariance.to_numpy(),
                               after.model(REBALANCES[2]).covariance.to_numpy())


class TestContributions:

    def test_names_add_up_to_the_volatility(self,
                                            model):
        day = REBALANCES[-1]
        table = model.contributions(day)

        assert table["contribution"].sum() == pytest.approx(model.expected(day)["volatility"])
        assert table["share"].sum() == pytest.approx(1.0)
        assert list(table.columns) == ["weight", "marginal", "contribution", "share"]

    def test_against_a_comparator_they_add_up_to_the_tracking_error(self,
                                                                    model):
        day = REBALANCES[-1]
        table = model.contributions(day, against="index")

        assert table["contribution"].sum() == pytest.approx(
            model.expected(day, against="index")["tracking_error"])
        assert table["weight"].sum() == pytest.approx(0.0, abs=1e-12)

    def test_the_market_the_themes_and_specific_add_up_too(self,
                                                           model):
        day = REBALANCES[-1]
        factors = model.factor_contributions(day, against="index")
        expected = model.expected(day, against="index")

        assert list(factors.index) == ["market", "ai", "space", "specific"]
        assert factors["contribution"].sum() == pytest.approx(expected["tracking_error"])
        assert factors.loc["ai", "contribution"] == pytest.approx(expected["tracking_theme/ai"])
        assert np.isnan(factors.loc["specific", "exposure"])

    def test_by_sector(self,
                       model):
        day = REBALANCES[-1]
        grouped = model.group_contributions(day, "SECTOR")

        assert sorted(grouped.index) == ["S0", "S1", "S2"]
        assert grouped["contribution"].sum() == pytest.approx(
            model.expected(day)["volatility"])


class TestCorrelation:

    def test_the_themes_correlation_and_bets(self,
                                             model):
        table = model.correlations(against="index")
        found = model.model(REBALANCES[0]).covariance
        implied = found.loc["ai", "space"] / np.sqrt(found.loc["ai", "ai"]
                                                     * found.loc["space", "space"])

        assert list(table.columns) == ["ai/space", "effective_bets", "active_effective_bets"]
        assert list(table.index) == REBALANCES
        # The space theme has no scored name, so never moves: no correlation.
        assert implied == 0.0 or np.isnan(implied)
        assert (table["ai/space"] == 0.0).all()
        np.testing.assert_allclose(table["effective_bets"], 1.0)


class TestTheStatistics:

    def test_thematic_risk_is_the_summary_against_the_tracked_comparator(self):
        found = CATALOGUE["thematic_risk"].compute(context())

        assert isinstance(found, Summarised)
        pd.testing.assert_frame_equal(found.table, thematic().summary(against="index"))
        assert found.summary["labels"] == {"ai": "AI", "space": "Space"}

    def test_the_contributions_and_their_summary(self):
        found = CATALOGUE["thematic_risk_contributions"].compute(context())

        # Its columns are the ones the catalogue lists (test_catalogue_columns
        # has no run with theme scores).
        assert list(found.table.columns) == [column.name for column in
                                             CATALOGUE["thematic_risk_contributions"].columns]
        summary = found.summary
        parts = [summary["factors"][factor]["contribution"] for factor in ("market", "ai",
                                                                            "space")]

        assert summary["date"] == REBALANCES[-1] and summary["against"] == "index"
        assert sum(parts) + summary["specific"]["contribution"] == pytest.approx(
            summary["tracking_error"])
        assert found.table["contribution"].sum() == pytest.approx(summary["tracking_error"])

    def test_on_the_risk_analytics(self):
        risk = Analytics(tilted(), AnalysisRequest(options=OPTIONS, factors=[]),
                         source=SOURCE).portfolio.risk
        row = risk.thematic_risk(as_of=REBALANCES[1] + pd.Timedelta(days=3))
        grouped = risk.thematic_risk_contributions(by="sector")

        assert row.name == REBALANCES[1]
        assert sorted(grouped.index) == ["S0", "S1", "S2"]
        assert risk.theme_correlation(as_of=REBALANCES[-1])["effective_bets"] == pytest.approx(1)

    def test_the_options_reach_it(self):
        equal = replace(OPTIONS, theme=replace(AI, half_life=None),
                        betas=BetaOptions(shrinkage=False))
        found = CATALOGUE["thematic_risk"].compute(context(options=equal)).table

        pd.testing.assert_frame_equal(found, thematic(half_life=None, shrinkage=False)
                                      .summary(against="index"))

    def test_the_forecast_check_and_bias_on_the_model(self,
                                                      model):
        check = model.forecast_check(against="index")
        bias = model.bias_statistics(against="index")

        np.testing.assert_allclose(check["expected_volatility"],
                                   model.summary()["volatility"])
        assert set(bias) == {"volatility", "tracking_error"}
        assert bias["volatility"] > 0.0


class TestTheChecks:

    def test_the_forecast_check_is_the_model_s_against_the_tracked_comparator(self):
        found = CATALOGUE["thematic_forecast_check"].compute(context())

        pd.testing.assert_frame_equal(found, thematic().forecast_check(against="index"))
        assert list(found.columns) == [column.name for column in
                                       CATALOGUE["forecast_check"].columns]
        assert list(found.index) == REBALANCES

    def test_the_bias_statistic_is_the_model_s(self):
        found = CATALOGUE["thematic_bias_test"].compute(context())

        assert found == pytest.approx(thematic().bias_statistics(against="index"))
        assert set(found) == {"volatility", "tracking_error"}

    def test_on_the_risk_analytics(self):
        risk = Analytics(tilted(), AnalysisRequest(options=OPTIONS, factors=[]),
                         source=SOURCE).portfolio.risk
        row = risk.thematic_forecast_check(as_of=REBALANCES[-1])

        assert row["expected_volatility"] == pytest.approx(
            thematic().expected(REBALANCES[-1])["volatility"])
        assert risk.thematic_bias_test()["volatility"] == pytest.approx(
            thematic().bias_statistics(against="index")["volatility"])


class TestUnavailable:

    @pytest.mark.parametrize("statistic", ["thematic_risk", "thematic_risk_contributions",
                                           "theme_correlation", "thematic_forecast_check",
                                           "thematic_bias_test"])
    def test_a_run_kept_before_themes_were(self,
                                           statistic):
        data = tilted()
        del data.tables[THEMES]

        assert unavailable(statistic, data) == RUN_PREDATES

    def test_themes_the_data_does_not_have(self):
        options = replace(OPTIONS, theme=ThemeSettings(themes=("robots",)))

        assert unavailable("thematic_risk", options=options) == NO_THEMES

    def test_without_the_data_store(self):
        assert unavailable("thematic_risk_contributions", given=None) == NO_DATA_STORE

    def test_too_short_for_the_window(self):
        options = replace(OPTIONS, rolling=RollingOptions(window=400))

        assert unavailable("theme_correlation", options=options) == TOO_SHORT
        assert unavailable("thematic_bias_test", options=options) == TOO_SHORT


THEMATIC_IDS = ["thematic_risk", "thematic_risk_contributions", "theme_correlation",
                "thematic_forecast_check", "thematic_bias_test"]


class TestListed:

    def test_in_a_section_of_its_own_after_the_risk_model_s(self):
        categories = list(CATEGORIES)

        assert categories.index("thematic_risk") == categories.index("risk_contributions") + 1

        for statistic in THEMATIC_IDS:
            spec = CATALOGUE[statistic]

            assert (spec.category, spec.part, PART_OF[statistic]) == ("thematic_risk", "risk",
                                                                      "risk")
            assert "theme.half_life" in spec.settings

    def test_its_forms(self):
        assert CATALOGUE["thematic_risk"].forms == ("as_of",)
        assert CATALOGUE["theme_correlation"].forms == ("as_of",)
        assert CATALOGUE["thematic_risk_contributions"].forms == ("by",)
        assert [column.name for column in CATALOGUE["thematic_risk_contributions"].columns] == [
            "weight", "marginal", "contribution", "share"]

    @pytest.mark.parametrize(("ours", "theirs"), [("thematic_forecast_check", "forecast_check"),
                                                  ("thematic_bias_test", "bias_test")])
    def test_the_checks_are_laid_out_as_the_factor_model_s(self,
                                                           ours,
                                                           theirs):
        mine, factor = CATALOGUE[ours], CATALOGUE[theirs]

        assert (mine.kind, mine.unit, mine.forms, mine.figure_names, mine.columns) == (
            factor.kind, factor.unit, factor.forms, factor.figure_names, factor.columns)
        assert mine.settings == CATALOGUE["thematic_risk"].settings

    def test_named_and_a_risk_analytic(self):
        assert [Statistic.THEMATIC_RISK, Statistic.THEMATIC_RISK_CONTRIBUTIONS,
                Statistic.THEME_CORRELATION, Statistic.THEMATIC_FORECAST_CHECK,
                Statistic.THEMATIC_BIAS_TEST] == THEMATIC_IDS
        statistics = list(RiskCategory.statistics)
        at = statistics.index("average_correlation")

        assert statistics[at + 1:at + 6] == THEMATIC_IDS

    def test_in_the_risk_report_s_extended_level_after_theme_betas(self):
        reports = json.loads(definitions._FILE.read_text())
        risk = reports["risk"]
        extended = risk["extended"]["included"]
        at = extended.index("theme_betas")

        assert extended[at + 1:at + 6] == THEMATIC_IDS
        assert set(THEMATIC_IDS) <= set(risk["core"]["optional"])
        assert not set(THEMATIC_IDS) & set(risk["core"]["included"])
