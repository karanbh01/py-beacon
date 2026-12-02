# tests/test_macro_betas.py
"""BN-499: a name's macro betas (its profile's ``macro_betas``, shrunk toward
its sector's) and the fund's (the risk statistic ``macro_betas``, never
shrunk), on weekly returns regressed on the market and the seven macro
factors together.

The run is test_macro_returns's: each name's return is a known mix of the
market and the factors, so its betas give the mix back. The fund's returns
are set to a known mix too:

    r_fund = 0.0001 + 0.9 m + 0.01 rates + 0.2 oil + 0.3 gold + e
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.profile import Profile, columns_of
from beacon.analysis.analytics.risk import RiskCategory
from beacon.analysis.data import RunData
from beacon.analysis.reports import definitions
from beacon.analysis.reports.catalogue import CATALOGUE
from beacon.analysis.reports.options import AnalysisOptions, BetaOptions
from beacon.analysis.reports.statistics import (
    NO_DATA_STORE,
    NO_MACRO,
    TOO_SHORT,
    Summarised,
    Unavailable,
)
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk import macro_model
from beacon.analysis.risk.factors import regressed
from beacon.analysis.risk.macro_settings import MacroSettings
from beacon.analysis.statistic import Statistic
from test_macro_returns import (
    DAYS,
    FACTORS,
    LOADINGS,
    MARKET_BETAS,
    OPTIONS,
    REBALANCES,
    SOURCE,
    WEEKS,
    context,
    figures,
    run,
)

NAME = "M04"
OWN = replace(OPTIONS, betas=BetaOptions(shrinkage=False))
MIX = {"alpha": 0.0001, "market": 0.9, "rates": 0.01, "oil": 0.2, "gold": 0.3}
NOISE = np.random.default_rng(41).normal(0.0, 1e-5, len(DAYS))
NONE_THERE = MacroSettings(factors={"copper": ("HG", "return")}, weeks=WEEKS)


def mixed() -> RunData:
    """The run, its fund's returns the known mix of the market and the
    factors."""
    market = context().theme_returns.market_returns().reindex(DAYS).fillna(0.0)
    daily = figures()
    fund = (MIX["alpha"] + MIX["market"] * market + MIX["rates"] * daily["rates"]
            + MIX["oil"] * daily["oil"] + MIX["gold"] * daily["gold"] + NOISE)
    fund.iloc[0] = 0.0

    return run(fund=fund)


def analytics_of(data: RunData | None = None,
                 options: AnalysisOptions = OPTIONS,
                 given=SOURCE) -> Analytics:
    return Analytics(data or run(), AnalysisRequest(options=options, factors=[]), source=given)


@pytest.fixture(scope="module")
def analytics() -> Analytics:
    return analytics_of()


@pytest.fixture(scope="module")
def own() -> Analytics:
    return analytics_of(options=OWN)


def unavailable(read) -> str:
    with pytest.raises(Unavailable) as raised:
        read()

    return raised.value.code


class TestANameS:

    def test_its_own_betas_give_back_its_mix(self,
                                             own):
        found = own.instrument.profile(NAME).macro_betas

        assert list(found.index) == REBALANCES
        assert found["beta/market"].tolist() == pytest.approx(
            [MARKET_BETAS[NAME]] * len(found), abs=0.02)

        for factor in FACTORS:
            assert found[f"beta/{factor}"].tolist() == pytest.approx(
                [LOADINGS.loc[NAME, factor]] * len(found), abs=0.02), factor

    def test_each_rebalance_s_regression_on_the_weeks_to_it(self,
                                                            analytics):
        found = analytics.instrument.profile(NAME).macro_betas
        macro = analytics._context.macro_returns
        paired = macro.macro_returns().join(macro.name_returns()[NAME].rename("y")).dropna()
        day = found.index[2]
        before = paired.loc[paired.index <= day].iloc[-WEEKS:]
        fitted = regressed(before["y"], before.drop(columns="y"), 52)

        assert before.index[-1] <= day
        assert found.attrs["window"] == WEEKS
        assert found.loc[day, "own/oil"] == pytest.approx(
            fitted.coefficients.loc["oil", "coefficient"], rel=1e-9)
        assert found.loc[day, "t_stat/rates"] == pytest.approx(
            fitted.coefficients.loc["rates", "t_stat"], rel=1e-9)
        assert found.loc[day, "r_squared"] == pytest.approx(fitted.r_squared, rel=1e-9)
        assert found.loc[day, "observations"] == WEEKS

    def test_shrunk_toward_its_sector_s(self,
                                        analytics):
        found = analytics.instrument.profile(NAME).macro_betas
        weight, own, sector = found["shrink/oil"], found["own/oil"], found["sector/oil"]

        assert ((weight >= 0.0) & (weight <= 1.0)).all()
        np.testing.assert_allclose(found["beta/oil"], (1.0 - weight) * own + weight * sector,
                                   rtol=1e-10)

    def test_its_columns_and_labels(self,
                                    analytics):
        found = analytics.instrument.profile(NAME).macro_betas
        coded = ["market", *FACTORS]
        labels = {column.name: (column.label, column.unit) for column in columns_of(found)}

        assert list(found.columns) == [f"{prefix}/{code}"
                                       for prefix in ("beta", "own", "sector", "shrink")
                                       for code in coded] + [
                                       *[f"t_stat/{code}" for code in coded],
                                       "r_squared", "observations"]
        assert labels["beta/rates"] == ("Rates beta", "ratio")
        assert labels["beta/market"] == ("Market beta", "ratio")
        assert labels["shrink/gold"] == ("Gold shrink weight", "fraction")
        assert found.attrs["labels"]["dollar"] == "Dollar"

    def test_the_old_layout_without_shrinkage(self,
                                              own):
        found = own.instrument.profile(NAME).macro_betas

        assert not any(str(column).startswith(("own/", "sector/", "shrink/"))
                       for column in found.columns)
        assert "beta/curve" in found.columns

    def test_a_part_after_the_theme_betas(self):
        parts = Profile.parts

        assert parts[parts.index("theme_betas") + 1] == "macro_betas"


class TestANameSUnavailable:

    def test_without_the_data_store(self):
        profile = analytics_of(given=None).instrument.profile(NAME)

        assert unavailable(lambda: profile.macro_betas) == NO_DATA_STORE

    def test_without_the_series(self):
        profile = analytics_of(options=replace(OPTIONS, macro=NONE_THERE)).instrument.profile(
            NAME)

        assert unavailable(lambda: profile.macro_betas) == NO_MACRO

    def test_too_few_weeks(self):
        profile = analytics_of(options=replace(
            OPTIONS, macro=MacroSettings(weeks=500))).instrument.profile(NAME)

        assert unavailable(lambda: profile.macro_betas) == TOO_SHORT


def compute(data: RunData | None = None,
            options: AnalysisOptions = OPTIONS,
            given=SOURCE) -> Summarised:
    found = CATALOGUE["macro_betas"].compute(context(data, options, given))
    assert isinstance(found, Summarised)

    return found


@pytest.fixture(scope="module")
def fund() -> Summarised:
    return compute(mixed())


class TestTheFundS:

    def test_it_gives_back_the_mix(self,
                                   fund):
        coefficients = fund.table["coefficient"]

        for factor in ("market", "rates", "oil", "gold"):
            assert coefficients[factor] == pytest.approx(MIX[factor], abs=2e-3), factor

        for factor in ("curve", "inflation", "credit", "dollar"):
            assert coefficients[factor] == pytest.approx(0.0, abs=2e-3), factor

    def test_a_row_for_the_intercept_the_market_and_each_factor(self,
                                                                fund):
        assert list(fund.table.index) == ["alpha", "market", *FACTORS]
        assert list(fund.table.columns) == ["coefficient", "std_error", "t_stat"]

    def test_its_summary(self,
                         fund):
        assert fund.summary["r_squared"] == pytest.approx(1.0, abs=1e-3)
        # The run starts on a Monday, so its first week has four days' returns.
        assert fund.summary["observations"] == len(context().macro_returns.week_ends())
        assert fund.summary["labels"] == {"market": "Market",
                                          **{factor: factor.capitalize()
                                             for factor in FACTORS}}

    def test_the_weekly_regression_of_the_fund_s_returns(self,
                                                         fund):
        macro = context(mixed()).macro_returns
        target, regressors = macro_model.paired(macro)
        expected = regressed(target, regressors, 52).coefficients

        pd.testing.assert_frame_equal(fund.table, expected, rtol=1e-12)

    def test_never_shrunk(self,
                          fund):
        pd.testing.assert_frame_equal(compute(mixed(), OWN).table, fund.table)

    def test_on_the_risk_analytics(self,
                                   fund):
        found = analytics_of(mixed()).portfolio.risk.macro_betas()

        pd.testing.assert_frame_equal(found, fund.table)


class TestTheFundSUnavailable:

    def test_without_the_data_store(self):
        with pytest.raises(Unavailable) as raised:
            compute(given=None)

        assert raised.value.code == NO_DATA_STORE

    def test_without_the_series(self):
        with pytest.raises(Unavailable) as raised:
            compute(options=replace(OPTIONS, macro=NONE_THERE))

        assert raised.value.code == NO_MACRO

    def test_too_few_weeks(self):
        short = run()
        short = replace(short, returns=short.returns.iloc[:60])

        with pytest.raises(Unavailable) as raised:
            compute(short)

        assert raised.value.code == TOO_SHORT


class TestListed:

    def test_beside_the_theme_betas(self):
        spec, themes = CATALOGUE["macro_betas"], CATALOGUE["theme_betas"]

        assert (spec.unit, spec.part, spec.category) == ("ratio", "risk", themes.category)
        assert spec.rolling is None
        assert spec.forms == ("start", "end")
        assert Statistic.MACRO_BETAS == "macro_betas"
        assert spec.settings == ("macro.factors",)

    def test_a_risk_analytic_after_theme_betas(self):
        statistics = RiskCategory.statistics

        assert statistics[statistics.index("theme_betas") + 1] == "macro_betas"

    def test_in_the_risk_report_s_extended_level_alone(self):
        """Included in the extended level, and so optional in the core."""
        reports = json.loads(definitions._FILE.read_text())
        risk = reports["risk"]
        extended = risk["extended"]["included"]

        assert extended[extended.index("thematic_bias_test") + 1] == "macro_betas"
        assert "macro_betas" not in risk["core"]["included"]
        assert "macro_betas" in risk["core"]["optional"]
        assert [name for name, report in reports.items()
                if "macro_betas" in json.dumps(report)] == ["risk"]
