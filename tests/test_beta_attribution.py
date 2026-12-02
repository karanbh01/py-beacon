# tests/test_beta_attribution.py
"""BN-495: where the fund's betas came from, by name and group.

The beta and factor runs are test_measured_tracking's: thirty names over
300 sessions in three sectors, the fund leaving out the last name, which only
its equally weighted index holds, and a risk model fitted on the 100 sessions
before each rebalance. The theme run is test_instrument_profile_themes's
thirty names, three of them pure AI plays, with the fund leaning towards them.

Each name's daily contribution is regressed on the same series, over the same
days, as the fund's return is, so the names' betas and ``other``'s add up to
the fund's own exactly; that is checked against the fund's statistics, which
are worked out without them. The forecasts are checked against the risk
model's covariance written out in full, the fund's holdings exposures and
its theme exposures.
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import test_instrument_profile_themes as themed
from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.attribution import AttributionCategory
from beacon.analysis.data import RunData
from beacon.analysis.panels import FUND_WEIGHTS, INDEX_WEIGHTS, NAME_RETURNS, REFERENCE, THEMES
from beacon.analysis.performance import formulas
from beacon.analysis.performance.settings import AnalysisSettings
from beacon.analysis.performance.themes import ThemeSettings
from beacon.analysis.reports import definitions
from beacon.analysis.reports.catalogue import CATALOGUE
from beacon.analysis.reports.context import Context
from beacon.analysis.reports.options import AnalysisOptions, RiskModelOptions
from beacon.analysis.reports.statistics import (
    NO_DATA_STORE,
    NO_INDEX,
    NO_THEMES,
    RUN_PREDATES,
    TOO_SHORT,
    Summarised,
    Unavailable,
)
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk.factors import regressed
from beacon.analysis.statistic import Statistic
from test_factor_analytics import DAYS, NAMES, REBALANCES, SOURCE, factors
from test_measured_tracking import tracked_run
from test_risk_contributions_over_time import SECTORS

OPTIONS = AnalysisOptions(risk_model=RiskModelOptions(window=100))
THEME_OPTIONS = AnalysisOptions(theme=ThemeSettings())
TILT = pd.Series([3.0 if name in themed.THEMED else 1.0 for name in themed.NAMES],
                 index=themed.NAMES)
TILT = TILT / TILT.sum()
ONLY = NAMES[-1]
LAST = REBALANCES[-1]


def context(data: RunData | None = None,
            options: AnalysisOptions = OPTIONS,
            given=SOURCE) -> Context:
    return Context(data if data is not None else tracked_run(), options, given, factors())


def compute(statistic: str,
            found: Context) -> Summarised:
    value = CATALOGUE[statistic].compute(found)
    assert isinstance(value, Summarised)

    return value


def theme_run() -> RunData:
    """The theme run, the fund leaning towards the AI names and the names
    in three sectors."""
    data = themed.run()
    returns = data.tables[NAME_RETURNS].fillna(0.0)
    fund = returns @ TILT
    reference = data.tables[REFERENCE]
    sectors = pd.Series(["Tech", "Energy", "Health"] * 10, index=themed.NAMES)
    tables = {**data.tables, FUND_WEIGHTS: pd.DataFrame([TILT] * len(themed.DAYS),
                                                        index=themed.DAYS),
              REFERENCE: reference.assign(
                  SECTOR=sectors.reindex(reference["IDENTIFIER"]).to_numpy())}

    return replace(data, returns=fund, nav=1e6 * (1.0 + fund).cumprod(), tables=tables)


def theme_context(data: RunData | None = None,
                  given=themed.SOURCE) -> Context:
    return Context(data if data is not None else theme_run(), THEME_OPTIONS, given, [])


def totals(table: pd.DataFrame,
           column: str) -> float:
    """A column added up over the names and ``other``."""
    return float(table.loc[table["level"] != "group", column].sum())


def unavailable(statistic: str,
                found: Context) -> str:
    with pytest.raises(Unavailable) as raised:
        compute(statistic, found)

    return raised.value.code


@pytest.fixture(scope="module")
def beta_context() -> Context:
    return context()


@pytest.fixture(scope="module")
def beta(beta_context) -> Summarised:
    return compute("beta_attribution", beta_context)


@pytest.fixture(scope="module")
def factor_context() -> Context:
    return context()


@pytest.fixture(scope="module")
def factor(factor_context) -> Summarised:
    return compute("factor_beta_attribution", factor_context)


@pytest.fixture(scope="module")
def theme_context_() -> Context:
    return theme_context()


@pytest.fixture(scope="module")
def theme(theme_context_) -> Summarised:
    return compute("theme_beta_attribution", theme_context_)


class TestBetaMeasured:

    def test_names_and_other_add_up_to_the_fund_s_beta(self,
                                                      beta,
                                                      beta_context):
        relative = beta_context.relative()
        fund = formulas.beta(relative.ours, relative.theirs)

        assert totals(beta.table, "fund/measured/beta") == pytest.approx(fund, rel=1e-9)
        assert beta.summary["total"]["fund/measured/beta"] == pytest.approx(fund, rel=1e-9)

    def test_the_active_ones_add_up_to_the_beta_less_one(self,
                                                         beta,
                                                         beta_context):
        relative = beta_context.relative()
        fund = formulas.beta(relative.ours, relative.theirs)

        assert totals(beta.table, "active/measured/beta") == pytest.approx(fund - 1.0,
                                                                           rel=1e-9)
        assert beta.summary["comparator"] == {"beta": pytest.approx(1.0)}

    def test_a_name_s_is_its_contribution_s_beta(self,
                                                 beta,
                                                 beta_context):
        relative = beta_context.relative()
        data = beta_context.run
        weight = data.tables[FUND_WEIGHTS].iloc[0][NAMES[3]]
        contribution = (weight * data.tables[NAME_RETURNS][NAMES[3]]).reindex(
            relative.ours.index).fillna(0.0)
        contribution.iloc[0] = 0.0

        assert beta.table.loc[NAMES[3], "fund/measured/beta"] == pytest.approx(
            formulas.beta(contribution, relative.theirs), rel=1e-9)

    def test_a_name_only_the_index_held(self,
                                        beta):
        row = beta.table.loc[ONLY]

        assert row["fund/measured/beta"] == 0.0 and row["fund/forecast/beta"] == 0.0
        assert row["active/measured/beta"] < 0.0 and row["active/forecast/beta"] < 0.0

    def test_its_summary(self,
                         beta,
                         beta_context):
        regression = beta_context.relative().regression()

        assert beta.summary["days"] == len(DAYS)
        assert beta.summary["r_squared"] == pytest.approx(regression.r_squared)
        assert (beta.summary["start"], beta.summary["end"]) == (DAYS[0], DAYS[-1])
        assert beta.summary["date"] == LAST


class TestBetaForecast:

    def test_it_adds_up_to_the_fund_s_forecast_beta(self,
                                                    beta,
                                                    beta_context):
        model = beta_context.risk_over_time.models.at(LAST)
        covariance = model.covariance()
        data = beta_context.run
        fund = data.tables[FUND_WEIGHTS].loc[LAST].reindex(covariance.index).fillna(0.0)
        index = data.tables[INDEX_WEIGHTS].loc[LAST].reindex(covariance.index).fillna(0.0)
        expected = float(fund @ covariance @ index) / float(index @ covariance @ index)

        assert totals(beta.table, "fund/forecast/beta") == pytest.approx(expected, rel=1e-9)
        assert totals(beta.table, "active/forecast/beta") == pytest.approx(expected - 1.0,
                                                                           rel=1e-9)

    def test_a_name_s_is_its_weight_times_its_beta_to_the_index(self,
                                                                beta,
                                                                beta_context):
        covariance = beta_context.risk_over_time.models.at(LAST).covariance()
        index = beta_context.run.tables[INDEX_WEIGHTS].loc[LAST].reindex(covariance.index)
        name = NAMES[5]
        weight = beta_context.run.tables[FUND_WEIGHTS].loc[LAST, name]
        expected = weight * float(covariance.loc[name] @ index) / float(
            index @ covariance @ index)

        assert beta.table.loc[name, "fund/forecast/beta"] == pytest.approx(expected, rel=1e-9)

    def test_other_has_none(self,
                            beta):
        assert np.isnan(beta.table.loc["other", "fund/forecast/beta"])
        assert beta.table.loc["other", "level"] == "other"

    def test_without_the_data_store_only_the_measured(self,
                                                      beta):
        found = compute("beta_attribution", context(given=None))

        assert found.table["fund/forecast/beta"].isna().all()
        assert found.summary["date"] is None
        pd.testing.assert_series_equal(found.table["fund/measured/beta"],
                                       beta.table["fund/measured/beta"])

    def test_a_run_too_short_for_the_model_only_the_measured(self):
        found = compute("beta_attribution", context(options=AnalysisOptions(
            risk_model=RiskModelOptions(window=400))))

        assert found.table["fund/forecast/beta"].isna().all()
        assert found.table["fund/measured/beta"].notna().all()


class TestGroups:

    @pytest.mark.parametrize("statistic", ["beta_attribution", "factor_beta_attribution"])
    def test_a_group_is_its_names(self,
                                  statistic,
                                  beta,
                                  factor):
        table = (beta if statistic == "beta_attribution" else factor).table
        names = table[table["level"] == "name"].drop(columns="level")
        groups = table[table["level"] == "group"].drop(columns="level")
        expected = names.groupby(SECTORS.reindex(names.index).to_numpy()).sum(min_count=1)

        assert sorted(groups.index) == ["Energy", "Health", "Tech"]
        pd.testing.assert_frame_equal(groups.sort_index(), expected.sort_index(), rtol=1e-9)

    def test_names_then_groups_then_other(self,
                                          beta):
        levels = beta.table["level"].tolist()

        assert levels == ["name"] * len(NAMES) + ["group"] * 3 + ["other"]

    def test_none_for_a_run_without_the_field(self):
        data = tracked_run()
        data.tables[REFERENCE] = data.tables[REFERENCE].drop(columns="SECTOR")
        found = compute("beta_attribution", context(data, given=None))

        assert set(found.table["level"]) == {"name", "other"}


class TestFactorBetas:

    def test_names_and_other_add_up_to_the_factor_betas(self,
                                                        factor,
                                                        factor_context):
        fund = factor_context.factor_analytics.regression().betas

        assert list(fund.index) == ["market", "first", "second"]

        for column, value in fund.items():
            assert totals(factor.table, f"fund/measured/{column}") == pytest.approx(
                value, rel=1e-9)

    def test_the_active_ones_add_up_to_the_fund_s_less_the_index_s(self,
                                                                   factor,
                                                                   factor_context):
        analytics = factor_context.factor_analytics
        fund, index = analytics.regression().betas, analytics.regression("index").betas

        for column in fund.index:
            assert totals(factor.table, f"active/measured/{column}") == pytest.approx(
                fund[column] - index[column], rel=1e-9)
            assert factor.summary["comparator"][column] == pytest.approx(index[column])

    def test_the_forecast_adds_up_to_the_holdings_exposures(self,
                                                            factor,
                                                            factor_context):
        analytics = factor_context.factor_analytics
        fund = analytics.holdings_exposures().loc[LAST]
        active = analytics.active_exposures("index").loc[LAST]

        for column in ("first", "second"):
            assert totals(factor.table, f"fund/forecast/{column}") == pytest.approx(
                fund[column], rel=1e-9)
            assert totals(factor.table, f"active/forecast/{column}") == pytest.approx(
                active[column], rel=1e-9)

    def test_the_market_has_no_forecast(self,
                                        factor):
        assert factor.table["fund/forecast/market"].isna().all()
        assert factor.table["active/forecast/market"].isna().all()

    def test_the_columns(self,
                         factor):
        assert list(factor.table.columns) == [
            "level", *(f"{book}/{kind}/{column}" for book in ("fund", "active")
                       for kind in ("measured", "forecast")
                       for column in ("market", "first", "second"))]


class TestThemeBetas:

    def test_names_and_other_add_up_to_the_theme_betas(self,
                                                       theme,
                                                       theme_context_):
        fund = compute("theme_betas", theme_context_).table["coefficient"].drop("alpha")

        assert list(fund.index) == ["market", *themed.CODES]

        for column, value in fund.items():
            assert totals(theme.table, f"fund/measured/{column}") == pytest.approx(
                value, rel=1e-9, abs=1e-15)

    def test_the_active_ones_add_up_to_the_fund_s_less_the_index_s(self,
                                                                   theme,
                                                                   theme_context_):
        returns = theme_context_.theme_returns.theme_returns()
        data = theme_context_.run
        index = data.comparators["index"].pct_change().loc[returns.index]
        theirs = regressed(index, returns, 252).betas
        fund = compute("theme_betas", theme_context_).table["coefficient"].drop("alpha")

        for column in fund.index:
            assert totals(theme.table, f"active/measured/{column}") == pytest.approx(
                fund[column] - theirs[column], rel=1e-9, abs=1e-12)

    def test_the_forecast_adds_up_to_the_theme_exposures(self,
                                                         theme,
                                                         theme_context_):
        exposures = compute("theme_exposures", theme_context_).table
        day = themed.REBALANCES[-1]

        assert theme.summary["date"] == day

        for code in themed.CODES:
            for book in ("fund", "active"):
                assert totals(theme.table, f"{book}/forecast/{code}") == pytest.approx(
                    exposures.loc[day, f"{book}/{code}"], rel=1e-9, abs=1e-15)

    def test_a_pure_play_s_forecast_is_its_weight(self,
                                                  theme):
        assert theme.table.loc[themed.PURE, "fund/forecast/ai"] == pytest.approx(
            TILT[themed.PURE])
        assert theme.table["fund/forecast/market"].isna().all()

    def test_its_labels(self,
                        theme):
        assert theme.summary["labels"] == ThemeSettings().labels


class TestTheWindow:

    def test_start_and_end_trim_the_days(self,
                                         factor_context):
        start, end = DAYS[40], DAYS[230]
        windowed = replace(OPTIONS, window=AnalysisSettings(start=start, end=end))
        found = compute("factor_beta_attribution", context(options=windowed))
        analytics = factor_context.factor_analytics
        returns = analytics.factor_returns().loc[start:end]
        expected = regressed(factor_context.run.returns.loc[returns.index], returns, 252)

        assert (found.summary["start"], found.summary["end"]) == (start, end)
        assert found.summary["days"] == len(returns) == 191
        assert found.summary["date"] == REBALANCES[3]

        for column, value in expected.betas.items():
            assert totals(found.table, f"fund/measured/{column}") == pytest.approx(
                value, rel=1e-9)

    def test_the_beta_over_the_window(self):
        start, end = DAYS[40], DAYS[230]
        windowed = replace(OPTIONS, window=AnalysisSettings(start=start, end=end))
        found_context = context(options=windowed)
        found = compute("beta_attribution", found_context)
        relative = found_context.relative()

        assert found.summary["days"] == 191
        assert totals(found.table, "fund/measured/beta") == pytest.approx(
            formulas.beta(relative.ours, relative.theirs), rel=1e-9)

    def test_too_few_days_in_it(self):
        windowed = replace(OPTIONS, window=AnalysisSettings(start=DAYS[40], end=DAYS[50]))

        assert unavailable("factor_beta_attribution", context(options=windowed)) == TOO_SHORT


class TestUnavailable:

    def test_beta_needs_a_tracked_comparator(self):
        assert unavailable("beta_attribution",
                           context(replace(tracked_run(), comparators={}))) == NO_INDEX

    def test_no_active_columns_without_the_index_s_weights(self):
        found = compute("beta_attribution", context(tracked_run(index_weights=False)))

        assert list(found.table.columns) == ["level", "fund/measured/beta",
                                             "fund/forecast/beta"]
        assert "comparator" not in found.summary

    def test_factor_betas_need_the_data_store(self):
        assert unavailable("factor_beta_attribution", context(given=None)) == NO_DATA_STORE

    def test_theme_betas_need_the_data_store(self):
        assert unavailable("theme_beta_attribution",
                           theme_context(given=None)) == NO_DATA_STORE

    def test_a_run_kept_before_themes_were(self):
        data = theme_run()
        del data.tables[THEMES]

        assert unavailable("theme_beta_attribution", theme_context(data)) == RUN_PREDATES

    def test_themes_the_data_does_not_have(self):
        found = Context(theme_run(), AnalysisOptions(theme=ThemeSettings(themes=("robots",))),
                        themed.SOURCE, [])

        assert unavailable("theme_beta_attribution", found) == NO_THEMES


@pytest.fixture(scope="module")
def attribution():
    request = AnalysisRequest(options=OPTIONS, factors=factors())

    return Analytics(tracked_run(), request, source=SOURCE).portfolio.attribution


class TestTheAnalytics:

    def test_the_fund_s_columns_by_default(self,
                                           attribution,
                                           beta):
        found = attribution.beta_attribution()

        assert list(found.columns) == ["level", "measured/beta", "forecast/beta"]
        assert found.attrs["summary"]["date"] == LAST
        np.testing.assert_allclose(found["measured/beta"].to_numpy(),
                                   beta.table["fund/measured/beta"].to_numpy(), rtol=1e-12)

    def test_of_active_picks_the_active_columns(self,
                                                attribution,
                                                beta):
        found = attribution.beta_attribution(of="active")

        assert list(found.columns) == ["level", "measured/beta", "forecast/beta"]
        np.testing.assert_allclose(found["measured/beta"].to_numpy(),
                                   beta.table["active/measured/beta"].to_numpy(), rtol=1e-12)

    def test_of_all_gives_both(self,
                               attribution,
                               beta):
        assert list(attribution.beta_attribution(of="all").columns) == list(
            beta.table.columns)

    def test_start_and_end_change_the_days(self,
                                           attribution):
        found = attribution.factor_beta_attribution(start=DAYS[40], end=DAYS[230])
        whole = attribution.factor_beta_attribution()

        assert found.attrs["summary"]["days"] == 191
        assert whole.attrs["summary"]["days"] == len(DAYS) - 1


class TestListed:

    @pytest.mark.parametrize("statistic", ["beta_attribution", "factor_beta_attribution",
                                           "theme_beta_attribution"])
    def test_in_the_catalogue(self,
                              statistic):
        spec = CATALOGUE[statistic]

        assert (spec.unit, spec.part, spec.category) == ("ratio", "attribution",
                                                         "attribution")
        assert spec.forms == ("of", "start", "end")
        assert Statistic(statistic) == statistic

    def test_after_brinson(self):
        statistics = AttributionCategory.statistics
        at = statistics.index("brinson")

        assert statistics[at + 1:at + 4] == ("beta_attribution", "factor_beta_attribution",
                                             "theme_beta_attribution")

    def test_in_the_attribution_report_after_brinson(self):
        report = json.loads(definitions._FILE.read_text())["attribution"]
        extended = report["extended"]["included"]
        at = extended.index("brinson")

        assert extended[at + 1:at + 4] == ["beta_attribution", "factor_beta_attribution",
                                           "theme_beta_attribution"]
        assert "beta_attribution" in report["core"]["optional"]
