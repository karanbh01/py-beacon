# tests/test_macro_exposures.py
"""BN-502: each portfolio's exposures to the market and the macro factors at
each rebalance, its weights times its names' macro betas, the macro model's
counterpart to the factor and theme exposures.

They run on `test_macro_risk`'s run: `test_macro_returns`' thirty names in
three sectors, the fund tilted toward the Energy names, against an
equal-weighted index.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.panels import BENCHMARK_WEIGHTS, INDEX_WEIGHTS
from beacon.analysis.reports.catalogue import CATALOGUE
from beacon.analysis.reports.catalogue import macro as macro_catalogue
from beacon.analysis.reports.options import BetaOptions
from beacon.analysis.reports.statistics import (
    NO_DATA_STORE,
    NO_MACRO,
    TOO_SHORT,
    Summarised,
)
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk.macro_settings import MacroSettings
from test_macro_returns import DAYS, FACTORS, OPTIONS, REBALANCES, SOURCE, context
from test_macro_risk import NONE_THERE, TILT, compute, macro, tilted, unavailable

REGRESSORS = ["market", *FACTORS]


def column(table: pd.DataFrame,
           portfolio: str) -> pd.DataFrame:
    """*portfolio*'s columns of *table*, by factor."""
    found = table[[f"{portfolio}/{factor}" for factor in REGRESSORS]]

    return found.set_axis(REGRESSORS, axis=1)


@pytest.fixture(scope="module")
def found() -> Summarised:
    return compute("macro_exposures")


class TestTheExposures:

    def test_a_row_each_rebalance_and_its_columns(self,
                                                  found):
        assert list(found.table.index) == REBALANCES
        assert list(found.table.columns) == [f"{portfolio}/{factor}" for portfolio in
                                             ("fund", "index", "benchmark", "active")
                                             for factor in REGRESSORS]
        assert found.summary["labels"]["oil"] == "Oil"

    def test_the_weights_times_the_profile_s_betas(self,
                                                   found):
        built = context(tilted(), OPTIONS)

        for day in REBALANCES:
            betas = macro_catalogue.name_betas_on(built, day)[REGRESSORS]
            expected = betas.T @ TILT.reindex(betas.index).fillna(0.0)

            np.testing.assert_allclose(column(found.table, "fund").loc[day], expected)

    def test_the_index_s_and_the_active_ones(self,
                                             found):
        model = macro()
        day = REBALANCES[-1]
        fund, index = column(found.table, "fund"), column(found.table, "index")

        np.testing.assert_allclose(index.loc[day], model.exposures(day, "index"))
        np.testing.assert_allclose(column(found.table, "active"), fund - index, atol=1e-12)

    def test_the_benchmark_s_blank_without_its_weights_and_given_with_them(self,
                                                                           found):
        assert column(found.table, "benchmark").isna().all().all()

        data = tilted()
        weighted = replace(data, tables={**data.tables,
                                         BENCHMARK_WEIGHTS: data.tables[INDEX_WEIGHTS]})
        given = CATALOGUE["macro_exposures"].compute(context(weighted, OPTIONS)).table

        pd.testing.assert_frame_equal(column(given, "benchmark"), column(given, "index"))

    def test_they_are_what_the_risk_forecast_splits_the_variance_with(self):
        model = macro()
        day = REBALANCES[1]
        exposure = model.exposures(day)
        covariance = model.model(day).covariance
        expected = model.expected(day)
        parts = exposure * (covariance @ exposure)

        assert expected["factor/oil"] * expected["volatility"] == pytest.approx(parts["oil"])
        assert expected["market"] * expected["volatility"] == pytest.approx(parts["market"])

    def test_without_shrinkage_they_are_the_own_betas(self):
        chosen = replace(OPTIONS, betas=BetaOptions(shrinkage=False))
        built = context(tilted(), chosen)
        day = REBALANCES[-1]
        betas = macro_catalogue.name_betas_on(built, day)[REGRESSORS]
        table = CATALOGUE["macro_exposures"].compute(built).table

        np.testing.assert_allclose(column(table, "fund").loc[day],
                                   betas.T @ TILT.reindex(betas.index).fillna(0.0))

    def test_on_the_risk_analytics(self,
                                   found):
        risk = Analytics(tilted(), AnalysisRequest(options=OPTIONS, factors=[]),
                         source=SOURCE).portfolio.risk
        row = risk.macro_exposures(as_of=REBALANCES[1] + pd.Timedelta(days=3))

        assert row.name == REBALANCES[1]
        assert row["oil"] == pytest.approx(found.table.loc[REBALANCES[1], "fund/oil"])
        assert risk.macro_exposures(of="index", as_of=DAYS[-1])["market"] == pytest.approx(
            found.table.loc[REBALANCES[-1], "index/market"])


class TestUnavailable:

    def test_without_the_data_store(self):
        assert unavailable("macro_exposures", given=None) == NO_DATA_STORE

    def test_without_the_series(self):
        assert unavailable("macro_exposures", replace(OPTIONS, macro=NONE_THERE)) == NO_MACRO

    def test_too_few_weeks(self):
        options = replace(OPTIONS, macro=MacroSettings(weeks=500))

        assert unavailable("macro_exposures", options) == TOO_SHORT
