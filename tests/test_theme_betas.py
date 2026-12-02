# tests/test_theme_betas.py
"""BN-493: the fund's theme betas, its daily return over the risk-free rate
regressed on the market's return and every theme's together, with no style
factors, as a name's theme betas are.

The run is `test_instrument_profile_themes`'s: thirty names over 300
sessions, three of them pure AI plays. Its theme returns are measured as
the analysis measures them, and the fund's returns are then set to a known
mix of them, plus a little noise:

    r_fund = 0.0002 + 0.8 market + 0.3 ai + e

so the regression should give back 0.0002, 0.8 and 0.3.
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.profile.themes import theme_betas as name_theme_betas
from beacon.analysis.analytics.risk import RiskCategory
from beacon.analysis.data import RunData
from beacon.analysis.panels import THEMES
from beacon.analysis.performance import formulas
from beacon.analysis.performance.themes import ThemeSettings
from beacon.analysis.reports import definitions
from beacon.analysis.reports.catalogue import CATALOGUE
from beacon.analysis.reports.catalogue import themes as theme_statistics
from beacon.analysis.reports.context import Context
from beacon.analysis.reports.options import AnalysisOptions, RollingOptions
from beacon.analysis.reports.rolling import rolling
from beacon.analysis.reports.statistics import (
    MODERATE,
    NO_DATA_STORE,
    NO_THEMES,
    RUN_PREDATES,
    TOO_SHORT,
    Summarised,
    Unavailable,
)
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk import theme_betas
from beacon.analysis.risk.factors import FactorAnalytics, regressed
from beacon.analysis.risk.theme_returns import ThemeReturns
from beacon.analysis.statistic import Statistic
from test_instrument_profile_themes import CODES, DAYS, REBALANCES, SOURCE, WINDOW, run

AI = ThemeSettings(themes=("ai",))
OPTIONS = AnalysisOptions(rolling=RollingOptions(window=WINDOW), theme=AI)
ALPHA, MARKET_BETA, AI_BETA = 0.0002, 0.8, 0.3
NOISE = np.random.default_rng(31).normal(0.0, 1e-5, len(DAYS))


def theme_returns(settings: ThemeSettings = AI) -> pd.DataFrame:
    return ThemeReturns(FactorAnalytics(run(), SOURCE, factors=[]), settings).theme_returns()


def mixed(risk_free_rate: float = 0.0) -> RunData:
    """The run, its fund's returns the known mix of the theme returns."""
    found = theme_returns()
    fund = (ALPHA + MARKET_BETA * found["market"] + AI_BETA * found["ai"]).reindex(DAYS)
    fund = (fund + NOISE).fillna(0.0)

    return replace(run(), returns=fund, nav=1e6 * (1.0 + fund).cumprod(),
                   risk_free_rate=risk_free_rate)


def context(data: RunData | None = None,
            options: AnalysisOptions = OPTIONS,
            given=SOURCE) -> Context:
    return Context(data if data is not None else mixed(), options, given, [])


def compute(data: RunData | None = None,
            options: AnalysisOptions = OPTIONS,
            given=SOURCE) -> Summarised:
    found = CATALOGUE["theme_betas"].compute(context(data, options, given))
    assert isinstance(found, Summarised)

    return found


@pytest.fixture(scope="module")
def found() -> Summarised:
    return compute()


def unavailable(data: RunData | None = None,
                options: AnalysisOptions = OPTIONS,
                given=SOURCE) -> str:
    with pytest.raises(Unavailable) as raised:
        compute(data, options, given)

    return raised.value.code


class TestTheFit:

    def test_it_gives_back_the_mix(self,
                                   found):
        coefficients = found.table["coefficient"]

        assert coefficients["market"] == pytest.approx(MARKET_BETA, abs=1e-3)
        assert coefficients["ai"] == pytest.approx(AI_BETA, abs=1e-3)
        assert coefficients["alpha"] == pytest.approx(ALPHA, abs=1e-5)

    def test_a_row_for_the_intercept_the_market_and_each_theme(self,
                                                               found):
        assert list(found.table.index) == ["alpha", "market", "ai"]
        assert list(found.table.columns) == ["coefficient", "std_error", "t_stat"]
        assert (found.table.loc[["market", "ai"], "t_stat"] > 100.0).all()

    def test_its_summary(self,
                         found):
        assert found.summary["r_squared"] == pytest.approx(1.0, abs=1e-3)
        assert found.summary["observations"] == len(DAYS) - 1
        assert found.summary["labels"] == {"ai": "AI"}

    def test_it_is_a_name_s_regression_on_the_fund_s_returns(self):
        """The fund's returns, regressed as a name's are, over every theme."""
        data = mixed()
        settings = ThemeSettings()
        table = compute(data, replace(OPTIONS, theme=settings)).table
        returns = theme_returns(settings)
        target = data.returns.loc[returns.index]
        expected = regressed(target, returns, 252).coefficients

        assert list(table.index) == ["alpha", "market", *CODES]
        pd.testing.assert_frame_equal(table, expected, rtol=1e-12)

    def test_over_the_risk_free_rate(self):
        """A rate lowers the intercept by its daily rate; the betas stay."""
        rate = 0.05
        table = compute(mixed(risk_free_rate=rate)).table
        before = compute().table["coefficient"]
        daily = formulas.daily_rate(rate, 252)

        assert table.loc["alpha", "coefficient"] == pytest.approx(before["alpha"] - daily,
                                                                  abs=1e-12)
        assert table.loc["ai", "coefficient"] == pytest.approx(before["ai"], abs=1e-12)

    def test_the_risk_module_gives_the_same(self,
                                            found):
        themes = context().theme_returns

        pd.testing.assert_frame_equal(theme_betas.regression(themes).coefficients, found.table)


@pytest.fixture(scope="module")
def rolled() -> pd.DataFrame:
    return rolling(CATALOGUE["theme_betas"], context())


class TestRolling:

    def test_a_row_a_day_with_the_window_before_it(self,
                                                   rolled):
        assert list(rolled.columns) == ["market", "ai"]
        assert list(rolled.index) == list(DAYS[WINDOW:])

    def test_each_window_gives_back_the_mix(self,
                                            rolled):
        assert rolled["market"].tolist() == pytest.approx([MARKET_BETA] * len(rolled),
                                                          abs=1e-2)
        assert rolled["ai"].tolist() == pytest.approx([AI_BETA] * len(rolled), abs=1e-2)

    def test_each_rebalance_is_a_name_s_betas_on_the_fund_s_returns(self,
                                                                    rolled):
        data = mixed()
        found = name_theme_betas("fund", data.returns, theme_returns(), AI, REBALANCES,
                                 WINDOW, 0.0, 252)

        for column in ("market", "ai"):
            np.testing.assert_allclose(rolled.loc[REBALANCES, column].to_numpy(),
                                       found[f"beta/{column}"].to_numpy(), rtol=1e-8)

    def test_on_the_risk_analytics(self,
                                   rolled):
        risk = Analytics(mixed(), AnalysisRequest(options=OPTIONS, factors=[]),
                         source=SOURCE).portfolio.risk

        pd.testing.assert_frame_equal(risk.theme_betas(rolling=WINDOW), rolled,
                                      check_freq=False)
        assert risk.theme_betas().loc["ai", "coefficient"] == pytest.approx(AI_BETA, abs=1e-3)


class TestUnavailable:

    def test_a_run_kept_before_themes_were(self):
        data = mixed()
        del data.tables[THEMES]

        assert unavailable(data) == RUN_PREDATES

    def test_themes_the_data_does_not_have(self):
        assert unavailable(options=replace(OPTIONS, theme=ThemeSettings(
            themes=("robots",)))) == NO_THEMES

    def test_without_the_data_store(self):
        assert unavailable(given=None) == NO_DATA_STORE

    def test_too_few_days(self):
        short = mixed()
        short = replace(short, returns=short.returns.iloc[:15])

        assert unavailable(short) == TOO_SHORT

    def test_nor_does_it_roll(self):
        data = mixed()
        del data.tables[THEMES]

        with pytest.raises(Unavailable) as raised:
            theme_statistics.rolling_betas(context(data))

        assert raised.value.code == RUN_PREDATES


class TestListed:

    def test_beside_the_factor_betas(self):
        spec, factors = CATALOGUE["theme_betas"], CATALOGUE["factor_betas"]

        assert (spec.unit, spec.part, spec.category) == ("ratio", "risk", "factors")
        assert spec.rolling == MODERATE and spec.roll is not None
        assert spec.forms == factors.forms
        assert Statistic.THEME_BETAS == "theme_betas"

    def test_a_risk_analytic_after_factor_betas(self):
        statistics = RiskCategory.statistics

        assert statistics[statistics.index("factor_betas") + 1] == "theme_betas"

    def test_in_the_reports_after_each_factor_betas(self):
        reports = json.loads(definitions._FILE.read_text())

        for report in reports.values():
            for level in report.values():
                if not isinstance(level, dict):
                    continue

                for key in ("included", "optional"):
                    ids = level.get(key, [])

                    if "factor_betas" in ids:
                        assert ids[ids.index("factor_betas") + 1] == "theme_betas"

                views = level.get("views", {})
                assert views.get("theme_betas") == views.get("factor_betas")
