# tests/test_macro_risk.py
"""BN-501: the macro model's risk forecast on a run, and the statistics built
on it (the estimator is the one the thematic model's tests check, in
test_thematic_model).

The statistics run on `test_macro_returns`' thirty names in three sectors
with the seven default series, the fund tilted toward the Energy names so it
has a tracking error against its equal-weighted index. Every rebalance there
is a Monday, so a rebalance's own week ends after it and is never read.
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.risk import RiskCategory
from beacon.analysis.data import RunData
from beacon.analysis.panels import FUND_WEIGHTS, NAME_RETURNS
from beacon.analysis.placement import PART_OF
from beacon.analysis.reports import definitions
from beacon.analysis.reports.catalogue import CATALOGUE, CATEGORIES
from beacon.analysis.reports.catalogue import macro as macro_catalogue
from beacon.analysis.reports.catalogue.macro_risk import SETTINGS
from beacon.analysis.reports.options import AnalysisOptions, BetaOptions, describe
from beacon.analysis.reports.statistics import (
    NO_DATA_STORE,
    NO_MACRO,
    TOO_SHORT,
    Summarised,
    Unavailable,
)
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk.macro_model import weeks_to
from beacon.analysis.risk.macro_risk import MacroRisk
from beacon.analysis.risk.macro_settings import MacroSettings
from beacon.analysis.statistic import Statistic
from beacon.risk.covariance import weighted_covariance
from test_macro_returns import (
    DAYS,
    FACTORS,
    NAMES,
    OPTIONS,
    REBALANCES,
    SECTORS,
    SOURCE,
    WEEKS,
    context,
    name_returns,
    run,
)

YEAR = 52
TILT = pd.Series([3.0 if SECTORS[name] == "Energy" else 1.0 for name in NAMES], index=NAMES)
TILT = TILT / TILT.sum()
NONE_THERE = MacroSettings(factors={"copper": ("HG", "return")}, weeks=WEEKS)
IDS = ["macro_risk", "macro_risk_contributions", "macro_correlation", "macro_forecast_check",
       "macro_bias_test"]


def tilted(returns: pd.DataFrame | None = None) -> RunData:
    """The run, its fund tilted toward the Energy names, its returns those
    of its weights."""
    returns = name_returns() if returns is None else returns
    weights = pd.DataFrame([TILT] * len(DAYS), index=DAYS)

    return run(fund=returns.fillna(0.0) @ TILT,
               **{FUND_WEIGHTS: weights, NAME_RETURNS: returns})


def macro(data: RunData | None = None,
          options: AnalysisOptions = OPTIONS) -> MacroRisk:
    return context(data or tilted(), options).macro_risk


@pytest.fixture(scope="module")
def model() -> MacroRisk:
    return macro()


def compute(statistic: str,
            options: AnalysisOptions = OPTIONS):
    return CATALOGUE[statistic].compute(context(tilted(), options))


def unavailable(statistic: str,
                options: AnalysisOptions = OPTIONS,
                given=SOURCE) -> str:
    with pytest.raises(Unavailable) as raised:
        CATALOGUE[statistic].compute(context(tilted(), options, given))

    return raised.value.code


class TestTheExpectedRisk:

    def test_a_row_each_rebalance_with_the_window_before_it(self,
                                                            model):
        assert model.dates() == REBALANCES
        assert model.model(REBALANCES[0]).periods == WEEKS

    def test_the_volatility_is_x_f_x_plus_w_d_w(self,
                                                model):
        day = REBALANCES[-1]
        found = model.model(day)
        weights = TILT.reindex(found.names).fillna(0.0)
        exposure = found.exposures(weights).to_numpy()
        factor = found.covariance.to_numpy()
        specific = found.specific_variance.to_numpy()
        active = weights.to_numpy() - 1.0 / len(NAMES)
        loadings = found.betas.to_numpy()
        expected = model.expected(day, against="index")

        assert expected["volatility"] ** 2 == pytest.approx(
            exposure @ factor @ exposure + weights.to_numpy() ** 2 @ specific, rel=1e-10)
        assert expected["tracking_error"] ** 2 == pytest.approx(
            active @ loadings @ factor @ loadings.T @ active + active ** 2 @ specific, rel=1e-10)
        assert expected["covered_weight"] == pytest.approx(1.0)

    def test_the_parts_add_up_to_the_volatility(self,
                                                model):
        table = model.summary(against="index")
        each = table[[f"factor/{factor}" for factor in FACTORS]].sum(axis=1)

        np.testing.assert_allclose(table["market"] + table["macro"] + table["specific"],
                                   table["volatility"], rtol=1e-10)
        np.testing.assert_allclose(each, table["macro"], rtol=1e-10)
        np.testing.assert_allclose(table["macro"] / table["volatility"], table["macro_share"],
                                   rtol=1e-10)

    def test_the_active_parts_add_up_to_the_tracking_error(self,
                                                           model):
        table = model.summary(against="index")
        each = table[[f"tracking_factor/{factor}" for factor in FACTORS]].sum(axis=1)

        assert (table["tracking_error"] > 0.0).all()
        np.testing.assert_allclose(table["tracking_market"] + table["tracking_macro"]
                                   + table["tracking_specific"], table["tracking_error"],
                                   rtol=1e-10)
        np.testing.assert_allclose(each, table["tracking_macro"], rtol=1e-10)

    def test_its_columns(self,
                         model):
        assert list(model.summary(against="index").columns) == [
            "volatility", "market", "macro", "specific", "macro_share",
            *[f"factor/{factor}" for factor in FACTORS], "tracking_error", "tracking_market",
            "tracking_macro", "tracking_specific",
            *[f"tracking_factor/{factor}" for factor in FACTORS], "covered_weight"]

    def test_f_is_the_weeks_covariance_and_the_half_life_weights_them(self,
                                                                      model):
        day = REBALANCES[-1]
        weekly = model.macro.macro_returns().dropna()
        block = weeks_to(weekly, day).iloc[-WEEKS:]
        weighted = macro(options=replace(OPTIONS, macro=replace(OPTIONS.macro, half_life=10)))

        assert OPTIONS.macro.half_life is None
        np.testing.assert_allclose(model.model(day).covariance.to_numpy(),
                                   np.cov(block.to_numpy(), rowvar=False) * YEAR, rtol=1e-10)
        np.testing.assert_allclose(weighted.model(day).covariance.to_numpy(),
                                   weighted_covariance(block.to_numpy(), 10) * YEAR, rtol=1e-10)
        assert not np.allclose(weighted.model(day).specific_variance,
                               model.model(day).specific_variance)


class TestTheBetas:

    def test_b_is_the_profile_s_macro_betas(self,
                                            model):
        day = REBALANCES[2]
        analytics = Analytics(tilted(), AnalysisRequest(options=OPTIONS, factors=[]),
                              source=SOURCE)
        profile = analytics.instrument.profile("M04").macro_betas
        coded = ["market", *FACTORS]

        np.testing.assert_allclose(model.model(day).betas.loc["M04", coded].to_numpy(),
                                   profile.loc[day, [f"beta/{code}" for code in coded]]
                                   .to_numpy(dtype=float), rtol=1e-9)
        pd.testing.assert_frame_equal(
            model.model(day).betas,
            macro_catalogue.name_betas_on(analytics._context, day).loc[model.model(day).names],
            check_names=False, rtol=1e-12)

    def test_without_shrinkage_they_are_each_name_s_own(self,
                                                        model):
        own = macro(options=replace(OPTIONS, betas=BetaOptions(shrinkage=False)))
        day = REBALANCES[-1]

        assert not np.allclose(own.model(day).betas, model.model(day).betas)

    def test_a_rebalance_s_own_week_is_read_when_it_ends_on_it(self):
        weekly = pd.DataFrame({"market": [0.1, 0.2, 0.3]},
                              index=pd.DatetimeIndex(["2024-01-05", "2024-01-12", "2024-01-19"]))

        assert len(weeks_to(weekly, pd.Timestamp("2024-01-12"))) == 2   # a Friday
        assert len(weeks_to(weekly, pd.Timestamp("2024-01-15"))) == 2   # a Monday
        assert len(weeks_to(weekly, pd.Timestamp("2024-01-11"))) == 1


class TestNoLookAhead:

    def test_what_happens_on_and_after_a_rebalance_changes_nothing_at_it(self):
        day = REBALANCES[1]
        returns = name_returns()
        changed = returns.copy()
        changed.loc[changed.index >= day] *= -4.0
        before, after = macro(tilted(returns)), macro(tilted(changed))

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

    def test_against_a_comparator_they_add_up_to_the_tracking_error(self,
                                                                    model):
        day = REBALANCES[-1]
        table = model.contributions(day, against="index")

        assert table["contribution"].sum() == pytest.approx(
            model.expected(day, against="index")["tracking_error"])
        assert table["weight"].sum() == pytest.approx(0.0, abs=1e-12)

    def test_the_market_the_factors_and_specific_add_up_too(self,
                                                            model):
        day = REBALANCES[-1]
        factors = model.factor_contributions(day, against="index")
        expected = model.expected(day, against="index")

        assert list(factors.index) == ["market", *FACTORS, "specific"]
        assert factors["contribution"].sum() == pytest.approx(expected["tracking_error"])
        assert factors.loc["oil", "contribution"] == pytest.approx(
            expected["tracking_factor/oil"])

    def test_by_sector(self,
                       model):
        day = REBALANCES[-1]
        grouped = model.group_contributions(day, "SECTOR")

        assert sorted(grouped.index) == ["Energy", "Health", "Tech"]
        assert grouped["contribution"].sum() == pytest.approx(
            model.expected(day)["volatility"])


class TestTheStatistics:

    def test_macro_risk_is_the_summary_against_the_tracked_comparator(self,
                                                                      model):
        found = compute("macro_risk")

        assert isinstance(found, Summarised)
        pd.testing.assert_frame_equal(found.table, model.summary(against="index"))
        assert found.summary["labels"]["market"] == "Market"
        assert found.summary["labels"]["oil"] == "Oil"

    def test_the_contributions_their_columns_and_summary(self):
        found = compute("macro_risk_contributions")
        summary = found.summary
        parts = [summary["factors"][factor]["contribution"] for factor in ["market", *FACTORS]]

        # Its columns are the catalogue's (test_catalogue_columns has no
        # macro series).
        assert list(found.table.columns) == [column.name for column in
                                             CATALOGUE["macro_risk_contributions"].columns]
        assert summary["date"] == REBALANCES[-1] and summary["against"] == "index"
        assert sum(parts) + summary["specific"]["contribution"] == pytest.approx(
            summary["tracking_error"])

    def test_the_correlation_and_bets(self,
                                      model):
        found = compute("macro_correlation").table
        day = REBALANCES[0]
        covariance = model.model(day).covariance
        implied = covariance.loc["oil", "gold"] / np.sqrt(covariance.loc["oil", "oil"]
                                                          * covariance.loc["gold", "gold"])
        pairs = [f"{first}/{second}" for at, first in enumerate(FACTORS)
                 for second in FACTORS[at + 1:]]

        assert list(found.columns) == [*pairs, "effective_bets", "active_effective_bets"]
        assert found.loc[day, "oil/gold"] == pytest.approx(implied)
        assert ((found["effective_bets"] >= 1.0) & (found["effective_bets"] <= 7.0)).all()

    def test_the_forecast_check_and_its_columns(self,
                                                model):
        found = compute("macro_forecast_check")

        pd.testing.assert_frame_equal(found, model.forecast_check(against="index"))
        assert list(found.columns) == [column.name for column in
                                       CATALOGUE["macro_forecast_check"].columns]
        assert list(found.index) == REBALANCES
        np.testing.assert_allclose(found["expected_volatility"], model.summary()["volatility"])

    def test_the_bias_statistic(self,
                                model):
        found = compute("macro_bias_test")

        assert found == pytest.approx(model.bias_statistics(against="index"))
        assert set(found) == {"volatility", "tracking_error"}

    def test_the_options_reach_it(self):
        chosen = replace(OPTIONS, macro=replace(OPTIONS.macro, half_life=8),
                         betas=BetaOptions(shrinkage=False))
        found = macro(options=chosen)

        assert (found.half_life, found.shrinkage, found.window) == (8, False, WEEKS)
        pd.testing.assert_frame_equal(compute("macro_risk", chosen).table,
                                      found.summary(against="index"))

    def test_on_the_risk_analytics(self,
                                   model):
        risk = Analytics(tilted(), AnalysisRequest(options=OPTIONS, factors=[]),
                         source=SOURCE).portfolio.risk
        row = risk.macro_risk(as_of=REBALANCES[1] + pd.Timedelta(days=3))

        assert row.name == REBALANCES[1]
        assert row["volatility"] == pytest.approx(model.expected(REBALANCES[1])["volatility"])
        assert sorted(risk.macro_risk_contributions(by="sector").index) == [
            "Energy", "Health", "Tech"]
        assert "oil/gold" in risk.macro_correlation(as_of=REBALANCES[-1])
        assert risk.macro_forecast_check(as_of=REBALANCES[-1])["expected_volatility"] == (
            pytest.approx(model.expected(REBALANCES[-1])["volatility"]))
        assert risk.macro_bias_test()["volatility"] == pytest.approx(
            model.bias_statistics(against="index")["volatility"])


class TestUnavailable:

    @pytest.mark.parametrize("statistic", IDS)
    def test_without_the_data_store(self,
                                    statistic):
        assert unavailable(statistic, given=None) == NO_DATA_STORE

    @pytest.mark.parametrize("statistic", IDS)
    def test_without_the_series(self,
                                statistic):
        assert unavailable(statistic, replace(OPTIONS, macro=NONE_THERE)) == NO_MACRO

    @pytest.mark.parametrize("statistic", IDS)
    def test_too_few_weeks(self,
                           statistic):
        options = replace(OPTIONS, macro=MacroSettings(weeks=500))

        assert unavailable(statistic, options) == TOO_SHORT


class TestTheHalfLifeSetting:

    def test_none_by_default_and_a_whole_number_of_weeks(self):
        assert MacroSettings().half_life is None
        assert MacroSettings(half_life=26.0).half_life == 26

        for bad in (0, -5, 2.5):
            with pytest.raises(ValueError, match="half_life"):
                MacroSettings(half_life=bad)

    def test_described(self):
        section = next(found for found in describe() if found["name"] == "macro")
        found = next(item for item in section["parameters"] if item["name"] == "half_life")

        assert (found["default"], found["type"], found["unit"], found["minimum"]) == (
            None, "integer", "weeks", 1)


class TestListed:

    def test_in_a_section_of_its_own_after_the_thematic_model_s(self):
        categories = list(CATEGORIES)

        assert categories.index("macro_risk") == categories.index("thematic_risk") + 1
        assert CATEGORIES["macro_risk"] == "Macro risk"

        for statistic in IDS:
            spec = CATALOGUE[statistic]

            assert (spec.category, spec.part, PART_OF[statistic]) == ("macro_risk", "risk",
                                                                      "risk")
            assert spec.settings == SETTINGS == (
                "macro.factors", "macro.weeks", "macro.half_life", "betas.shrinkage",
                "exposures.sector_field", "window.tracked")

    def test_its_forms(self):
        assert CATALOGUE["macro_risk"].forms == ("as_of",)
        assert CATALOGUE["macro_correlation"].forms == ("as_of",)
        assert CATALOGUE["macro_risk_contributions"].forms == ("by",)
        assert (CATALOGUE["macro_risk_contributions"].columns
                == CATALOGUE["thematic_risk_contributions"].columns)

    @pytest.mark.parametrize(("ours", "theirs"), [("macro_forecast_check", "forecast_check"),
                                                  ("macro_bias_test", "bias_test")])
    def test_the_checks_are_laid_out_as_the_factor_model_s(self,
                                                           ours,
                                                           theirs):
        mine, factor = CATALOGUE[ours], CATALOGUE[theirs]

        assert (mine.kind, mine.unit, mine.forms, mine.figure_names, mine.columns) == (
            factor.kind, factor.unit, factor.forms, factor.figure_names, factor.columns)

    def test_named_and_a_risk_analytic_after_the_thematic_model_s(self):
        assert [Statistic.MACRO_RISK, Statistic.MACRO_RISK_CONTRIBUTIONS,
                Statistic.MACRO_CORRELATION, Statistic.MACRO_FORECAST_CHECK,
                Statistic.MACRO_BIAS_TEST] == IDS
        statistics = list(RiskCategory.statistics)
        at = statistics.index("thematic_bias_test")

        assert statistics[at + 1:at + 6] == IDS

    def test_in_the_risk_report_s_extended_level_after_macro_betas(self):
        reports = json.loads(definitions._FILE.read_text())
        risk = reports["risk"]
        extended = risk["extended"]["included"]
        at = extended.index("macro_betas")

        assert extended[at + 1:at + 6] == IDS
        assert set(IDS) <= set(risk["core"]["optional"])
        assert not set(IDS) & set(risk["core"]["included"])
