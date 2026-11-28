# tests/test_growth_quality_factors.py
"""BN-488: growth and quality join the default factors.

Growth is a year's growth in earnings per share and in revenue, as the style
box measures it; quality is return on equity (the ``roe`` fundamental, else
P/B over P/E) and debt to equity, lower better. Five names on one day, their
fundamentals published at set dates so each value can be worked out by hand.
"""
import numpy as np
import pandas as pd
import pytest

from beacon.analysis.risk.factor_store import fingerprint
from beacon.data.base import MarketData, ReferenceData
from beacon.data.features import FeatureData
from beacon.data.fetcher import DataFetcher
from beacon.expressions import data
from beacon.strategy import Factor, Growth, ReturnOnEquity, default_factors
from beacon.strategy.base import StrategyContext

DAY = pd.Timestamp("2024-06-03")
NAMES = ["A", "B", "C", "D", "E"]

# (name, published, field, value)
FUNDAMENTALS = [
    ("A", "2021-05-01", "eps", 1.0), ("A", "2023-05-01", "eps", 2.0),
    ("A", "2024-05-01", "eps", 3.0),
    # Published the day after: not yet known.
    ("A", "2024-06-04", "eps", 99.0),
    ("B", "2023-05-01", "eps", 0.0), ("B", "2024-05-01", "eps", 1.0),
    ("C", "2023-05-01", "eps", 4.0), ("C", "2024-05-01", "eps", 3.0),
    ("D", "2024-05-01", "eps", 2.0),
    ("E", "2021-05-01", "eps", 2.0), ("E", "2023-05-01", "eps", 1.0),
    ("E", "2024-05-01", "eps", -1.0),
    ("A", "2024-05-01", "roe", 0.2), ("A", "2024-05-01", "pb_ratio", 5.0),
    ("A", "2024-05-01", "pe_ratio", 10.0),
    ("B", "2024-05-01", "pb_ratio", 3.0), ("B", "2024-05-01", "pe_ratio", 12.0),
    ("C", "2024-05-01", "pb_ratio", 2.0),
]


def context() -> StrategyContext:
    days = pd.bdate_range("2024-05-27", DAY)
    market = pd.DataFrame([{"IDENTIFIER": name, "DATE": day, "CLOSE": 10.0,
                            "SHARES_OUTSTANDING": 1e6}
                           for name in NAMES for day in days])
    reference = pd.DataFrame([{"IDENTIFIER": name, "NAME": name, "DATE_FROM": "2020-01-01",
                               "CURRENCY": "USD", "EXCHANGE": "XNYS"} for name in NAMES])
    features = pd.DataFrame([{"IDENTIFIER": name, "DATE": published, "TYPE": "fundamentals",
                              "FIELD": field, "VALUE": value, "DETAIL": ""}
                             for name, published, field, value in FUNDAMENTALS])
    fetcher = DataFetcher(MarketData.from_dataframe(market),
                          ReferenceData.from_dataframe(reference),
                          features=FeatureData.from_dataframe(features))

    return StrategyContext(fetcher, "USD")


CONTEXT = context()
EPS = data.features.fundamentals.eps


class TestGrowth:

    def test_a_year_s_growth_as_known_on_the_day(self):
        found = Growth(EPS).values(NAMES, DAY, CONTEXT)

        assert found["A"] == pytest.approx(0.5)
        assert found["C"] == pytest.approx(-0.25)
        assert found["E"] == pytest.approx(-2.0)

    def test_none_from_nothing_or_from_zero(self):
        found = Growth(EPS).values(NAMES, DAY, CONTEXT)

        # B grew from 0, D has no value a year before.
        assert found["B"] is None and found["D"] is None

    def test_the_yearly_rate_over_three(self):
        found = Growth(EPS, years=3).values(NAMES, DAY, CONTEXT)

        assert found["A"] == pytest.approx(3.0 ** (1 / 3) - 1.0)
        # From 2 to -1 has no real yearly rate.
        assert found["E"] is None

    def test_under_a_year_is_refused(self):
        with pytest.raises(ValueError, match="a year or more"):
            Growth(EPS, years=0)


class TestReturnOnEquity:

    def test_the_roe_given_else_p_b_over_p_e(self):
        found = ReturnOnEquity().values(NAMES, DAY, CONTEXT)

        # A's own, not 5 / 10.
        assert found["A"] == pytest.approx(0.2)
        assert found["B"] == pytest.approx(0.25)
        assert found["C"] is None and found["D"] is None


class TestTheDefaults:

    def test_size_value_momentum_growth_and_quality(self):
        found = {factor.name: factor for factor in default_factors()}

        assert list(found) == ["size", "value", "momentum", "growth", "quality"]
        assert [signal.field.name for signal in found["growth"].signals] == ["eps", "revenue"]
        assert isinstance(found["quality"].signals[0], ReturnOnEquity)
        assert not found["quality"].signals[1].higher_is_better

    def test_scored_on_the_day(self):
        found = {factor.name: factor.exposures(NAMES, DAY, CONTEXT)
                 for factor in default_factors()[3:]}

        # A, C and E have both years' EPS, in that order of growth.
        assert found["growth"]["A"] > found["growth"]["C"] > found["growth"]["E"]
        assert found["quality"]["B"] > found["quality"]["A"]

    def test_their_work_can_be_kept(self):
        key = fingerprint(default_factors(), None)
        slower = [*default_factors()[:3], Factor("growth", Growth(EPS, years=3))]

        assert key is not None
        assert fingerprint(slower, None) not in (None, key)

    def test_the_server_builds_them_from_json(self):
        from beacon import catalogue
        from beacon.server.backtest_settings import _built, typed_payload

        for factor in default_factors()[3:]:
            payload = typed_payload(catalogue.SIGNAL, factor)

            assert typed_payload(catalogue.SIGNAL, _built(catalogue.SIGNAL, payload)) == payload


class TestAFactorNoNameIsExposedTo:

    def test_is_no_unknown_and_earns_0(self):
        from beacon.analysis.risk.factors import _cross_sections

        rng = np.random.default_rng(3)
        exposures = rng.normal(size=(5, 2))
        caps = rng.uniform(1.0, 5.0, size=5)
        returns = rng.normal(0.0, 0.01, size=(3, 5))
        blank = np.column_stack([exposures, np.zeros((5, 3))])

        found = _cross_sections(returns, blank, caps)
        alone = _cross_sections(returns, exposures, caps)

        # Five names and six unknowns, three of them no name is exposed to.
        assert sorted(found) == [0, 1, 2]
        for day in found:
            assert found[day][:3] == pytest.approx(alone[day], rel=1e-10)
            assert found[day][3:] == [0.0, 0.0, 0.0]

    def test_too_few_names_for_the_rest_still_have_none(self):
        from beacon.analysis.risk.factors import _cross_sections

        rng = np.random.default_rng(4)

        assert _cross_sections(rng.normal(size=(2, 3)), rng.normal(size=(3, 2)),
                               np.ones(3)) == {}
