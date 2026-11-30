# tests/test_theme_returns.py
"""BN-490: each theme's daily return, and a portfolio's theme exposures.

Four names over six sessions, the one rebalance on the third. The index
holds A, B and C equally; D is outside it. A and B are AI names and C is a
space pure play; D is a pure AI play the index does not hold. B's AI score
rises from 0.5 to 1 on the second day, so a day before the rebalance takes
whichever was in force the day before; A's falls to 0.2 after the
rebalance, which the days after it do not see until the next one. Every
return and cap is worked out by hand below.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.data import RunData
from beacon.analysis.panels import (
    BENCHMARK_WEIGHTS,
    FUND_WEIGHTS,
    INDEX_WEIGHTS,
    NAME_RETURNS,
    REFERENCE,
    THEMES,
)
from beacon.analysis.performance.themes import ThemeSettings, portfolio_scores
from beacon.analysis.reports.catalogue import CATALOGUE
from beacon.analysis.reports.context import Context
from beacon.analysis.reports.options import AnalysisOptions
from beacon.analysis.reports.statistics import NO_THEMES, RUN_PREDATES, Unavailable
from beacon.analysis.risk import theme_store
from beacon.analysis.risk.factors import FactorAnalytics
from beacon.analysis.risk.theme_returns import ThemeReturns
from beacon.analysis.snapshots import theme_snapshots
from beacon.data.base import MarketData, ReferenceData
from beacon.data.features import FeatureData
from beacon.data.fetcher import DataFetcher

DAYS = pd.bdate_range("2024-01-01", periods=6)
REBALANCE = DAYS[2]
NAMES = ["A", "B", "C", "D"]
CLOSES = pd.DataFrame({"A": [10, 11, 12, 12, 13, 13], "B": [20, 20, 22, 22, 22, 24],
                       "C": [5, 5, 5, 6, 6, 6], "D": [8, 8, 9, 9, 10, 10]},
                      index=DAYS, dtype=float)
SHARES = {"A": 100.0, "B": 50.0, "C": 400.0, "D": 100.0}
SCORES = [("A", "2023-12-01", "ai", 1.0), ("B", "2023-12-01", "ai", 0.5),
          ("B", str(DAYS[1].date()), "ai", 1.0), ("A", str(DAYS[4].date()), "ai", 0.2),
          ("C", "2023-12-01", "space", 1.0), ("D", "2023-12-01", "ai", 1.0)]
SETTINGS = ThemeSettings(themes=("ai", "space", "clean_energy"))

INDEX = pd.Series(1 / 3, index=["A", "B", "C"])
FUND = pd.Series({"A": 0.5, "B": 0.4})
BENCHMARK = pd.Series({"A": 1.0})


def source() -> DataFetcher:
    rows = [{"IDENTIFIER": name, "DATE": day, "CLOSE": CLOSES.loc[day, name],
             "SHARES_OUTSTANDING": SHARES[name]} for name in NAMES for day in DAYS]
    reference = pd.DataFrame([{"IDENTIFIER": name, "NAME": name, "DATE_FROM": "2020-01-01",
                               "CURRENCY": "USD", "EXCHANGE": "XNYS"} for name in NAMES])
    features = pd.DataFrame(SCORES, columns=["IDENTIFIER", "DATE", "FIELD", "VALUE"])
    features.insert(2, "TYPE", "themes")

    return DataFetcher(MarketData.from_dataframe(pd.DataFrame(rows)),
                       ReferenceData.from_dataframe(reference),
                       features=FeatureData.from_dataframe(features))


SOURCE = source()


def run(benchmark: bool = True,
        **tables: pd.DataFrame) -> RunData:
    returns = CLOSES[["A", "B", "C"]].pct_change()
    fund = (returns.fillna(0.0) @ FUND.reindex(returns.columns).fillna(0.0))
    held = {NAME_RETURNS: returns,
            REFERENCE: pd.DataFrame({"IDENTIFIER": ["A", "B", "C"]},
                                    index=pd.DatetimeIndex([REBALANCE] * 3)),
            FUND_WEIGHTS: pd.DataFrame([FUND] * len(DAYS), index=DAYS),
            INDEX_WEIGHTS: pd.DataFrame([INDEX] * len(DAYS), index=DAYS),
            THEMES: theme_snapshots(SOURCE, NAMES, [REBALANCE])}

    if benchmark:
        held[BENCHMARK_WEIGHTS] = pd.DataFrame([BENCHMARK] * len(DAYS), index=DAYS)

    return RunData(currency="USD", returns=fund, nav=1e6 * (1.0 + fund).cumprod(),
                   units=fund * 0 + 1, initial_capital=1e6, periods_per_year=252,
                   risk_free_rate=0.0, tables={**held, **tables})


def themes(settings: ThemeSettings = SETTINGS) -> ThemeReturns:
    return ThemeReturns(FactorAnalytics(run(), SOURCE, factors=[]), settings)


@pytest.fixture(scope="module")
def found() -> pd.DataFrame:
    return themes().theme_returns()


def cap(name: str,
        day: int) -> float:
    return CLOSES.iloc[day][name] * SHARES[name]


class TestABasket:
    """Each name weighted by its cap at the close before times its score."""

    def test_its_columns(self,
                         found):
        assert list(found.columns) == ["market", "ai", "space", "clean_energy"]
        assert list(found.index) == list(DAYS[1:])

    def test_the_market_is_cap_weighted_on_the_close_before(self,
                                                            found):
        """The second day: A rose 10%, B and C did not, on caps of 1,000,
        1,000 and 2,000."""
        assert found.loc[DAYS[1], "market"] == pytest.approx(100 / 4000)

    def test_a_theme_is_its_basket_less_the_market(self,
                                                   found):
        """A's 10% on 1,000 times 1 and B's 0 on 1,000 times 0.5 (its score
        the day before), less the market's 2.5%."""
        assert found.loc[DAYS[1], "ai"] == pytest.approx(100 / 1500 - 100 / 4000)
        assert found.loc[DAYS[1], "space"] == pytest.approx(-100 / 4000)

    def test_before_the_rebalance_the_score_in_force_the_day_before(self,
                                                                    found):
        """B scores 1 from the second day, so the third weighs it fully: A's
        1/11 on 1,100 and B's 10% on 1,000."""
        market = (cap("A", 1) * (12 / 11 - 1) + cap("B", 1) * 0.1) / 4100

        assert found.loc[DAYS[2], "market"] == pytest.approx(market)
        assert found.loc[DAYS[2], "ai"] == pytest.approx(200 / 2100 - market)

    def test_after_it_the_rebalance_s_scores(self,
                                             found):
        """A's score fell to 0.2 on the fifth day, but the sixth still weighs
        it at the rebalance's 1: B's 1/11 on 1,100 over 1,300 and 1,100."""
        market = cap("B", 4) * (24 / 22 - 1) / (cap("A", 4) + cap("B", 4) + cap("C", 4))

        assert found.loc[DAYS[5], "market"] == pytest.approx(market)
        assert found.loc[DAYS[5], "ai"] == pytest.approx(100 / 2400 - market)

    def test_a_theme_no_name_scores_on_earns_0(self,
                                               found):
        assert (found["clean_energy"] == 0.0).all()


class TestTheBasketSetting:

    def test_every_name_with_a_score(self):
        """D joins the AI basket, priced from the data, at 1,000 the close
        before; the market stays the index's names."""
        found = themes(ThemeSettings(themes=SETTINGS.themes, basket="scored")).theme_returns()
        market = 100 / 4800

        assert found.loc[DAYS[5], "market"] == pytest.approx(market)
        assert found.loc[DAYS[5], "ai"] == pytest.approx(100 / 3400 - market)

    def test_a_basket_it_does_not_know_is_refused(self):
        with pytest.raises(ValueError, match="basket"):
            ThemeSettings(basket="world")

    def test_the_themes_never_enter_the_factor_model(self):
        """Measuring them fits no cross-section and scores no factor."""
        returns = themes()
        returns.theme_returns()

        assert returns.factors._returns is None and not returns.factors._exposures


class TestHowLongAScoreCounts:
    """BN-492: a score counts for the run's ``max_theme_score_age_days``
    after its date. Every score but B's and A's later AI ones is dated
    2023-12-01, a month before the first session."""

    @staticmethod
    def within(days: int) -> pd.DataFrame:
        held = replace(run(), max_theme_score_age_days=days)

        return ThemeReturns(FactorAnalytics(held, SOURCE, factors=[]), SETTINGS).theme_returns()

    def test_two_years_unless_set(self,
                                  found):
        assert run().max_theme_score_age_days == 730
        pd.testing.assert_frame_equal(self.within(730), found)

    def test_an_older_score_scores_0(self,
                                     found):
        """The second day stands on the first, when every score in force is
        a month old; the third on the second, when only B's new AI score
        is, so the AI basket is B alone, up 10%."""
        shorter = self.within(10)
        market = (cap("A", 1) * (12 / 11 - 1) + cap("B", 1) * 0.1) / 4100

        assert shorter.loc[DAYS[1], "ai"] == 0.0
        assert (shorter["space"] == 0.0).all()
        assert shorter.loc[DAYS[2], "ai"] == pytest.approx(0.1 - market)
        assert shorter.loc[DAYS[2], "ai"] != pytest.approx(found.loc[DAYS[2], "ai"])
        pd.testing.assert_series_equal(shorter["market"], found["market"])

    def test_the_kept_scores_too(self):
        """At the rebalance only B's AI score is a day old; the rest are a
        month old, so with a ten-day limit only B is kept."""
        kept = theme_snapshots(SOURCE, NAMES, [REBALANCE])
        within = theme_snapshots(SOURCE, NAMES, [REBALANCE], max_age_days=10)

        assert set(kept["IDENTIFIER"]) == {"A", "B", "C", "D"}
        assert within["IDENTIFIER"].tolist() == ["B"]
        assert within["ai"].tolist() == [1.0]


class TestKeptWithTheRun:

    def test_kept_and_read_back(self,
                                tmp_path,
                                found):
        worked = themes()
        worked.theme_returns()

        assert theme_store.keep(worked, tmp_path)

        again = themes()

        assert theme_store.restore(again, tmp_path)
        pd.testing.assert_frame_equal(again.theme_returns(), found, check_freq=False)

    def test_other_themes_or_basket_work_them_out_again(self,
                                                        tmp_path):
        worked = themes()
        worked.theme_returns()
        theme_store.keep(worked, tmp_path)

        for settings in (ThemeSettings(themes=("ai",)),
                         ThemeSettings(themes=SETTINGS.themes, basket="scored")):
            assert not theme_store.restore(themes(settings), tmp_path)

    def test_nothing_worked_out_keeps_nothing(self,
                                              tmp_path):
        assert not theme_store.keep(themes(), tmp_path)

    def test_an_analysis_keeps_them_beside_the_factor_work(self,
                                                           tmp_path):
        context = Context(run(), AnalysisOptions(theme=SETTINGS), SOURCE, [])
        context.factor_analytics.holdings_exposures()

        assert context.keep_work(tmp_path)

        stored = Context(run(), AnalysisOptions(theme=SETTINGS), SOURCE, [], tmp_path)

        assert stored.theme_returns._returns is not None


def compute(statistic_id: str,
            data: RunData,
            options: AnalysisOptions | None = None,
            **given):
    found = CATALOGUE[statistic_id].compute(Context(data, options or AnalysisOptions(
        theme=SETTINGS), **given))

    return getattr(found, "table", found)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return compute("theme_exposures", run())


class TestThemeExposures:
    """The fund holds half A and 0.4 B, the index a third of A, B and C, the
    benchmark all A; at the rebalance A and B score 1 on AI and C 1 on
    space."""

    def test_each_portfolio_s_weighted_average_score(self,
                                                     table):
        row = table.loc[REBALANCE]

        assert row["fund/ai"] == pytest.approx(0.9)
        assert row["fund/space"] == 0.0
        assert row["index/ai"] == pytest.approx(2 / 3)
        assert row["index/space"] == pytest.approx(1 / 3)
        assert row["benchmark/ai"] == pytest.approx(1.0)

    def test_active_is_the_fund_s_less_the_index_s(self,
                                                   table):
        row = table.loc[REBALANCE]

        assert row["active/ai"] == pytest.approx(0.9 - 2 / 3)
        assert row["active/space"] == pytest.approx(-1 / 3)

    def test_a_row_a_rebalance_a_column_a_portfolio_and_theme(self,
                                                              table):
        assert list(table.index) == [REBALANCE]
        assert list(table.columns) == [f"{portfolio}/{theme}"
                                       for portfolio in ("fund", "index", "benchmark", "active")
                                       for theme in ("ai", "space", "clean_energy")]

    def test_named_by_code_and_labelled_in_the_summary(self):
        found = CATALOGUE["theme_exposures"].compute(Context(run(), AnalysisOptions(
            theme=SETTINGS)))

        assert found.summary["labels"] == {"ai": "AI", "space": "Space",
                                           "clean_energy": "Clean energy"}

    def test_the_benchmark_is_blank_without_one(self):
        table = compute("theme_exposures", run(benchmark=False))

        assert table["benchmark/ai"].isna().all()
        assert table.loc[REBALANCE, "fund/ai"] == pytest.approx(0.9)

    def test_a_name_with_no_row_scores_0(self):
        """With no rows the run kept, every portfolio scores 0."""
        empty = run()
        empty.tables[THEMES] = empty.tables[THEMES].iloc[:0]

        assert (compute("theme_exposures", empty).fillna(0.0) == 0.0).all().all()

    def test_as_portfolio_scores_gives_them(self):
        kept = run().tables[THEMES]
        found = portfolio_scores(kept, pd.DataFrame([FUND], index=[REBALANCE]), [REBALANCE],
                                 ["ai"])

        assert found.loc[REBALANCE, "ai"] == pytest.approx(0.9)

    def test_on_the_risk_analytics(self):
        from beacon.analysis.analytics import Analytics
        from beacon.analysis.request import AnalysisRequest

        risk = Analytics(run(), AnalysisRequest(options=AnalysisOptions(
            theme=SETTINGS))).portfolio.risk
        index = risk.theme_exposures(of="index")

        assert list(index.columns) == ["ai", "space", "clean_energy"]
        assert index.loc[REBALANCE, "space"] == pytest.approx(1 / 3)
        assert risk.theme_exposures(of="active", as_of=REBALANCE)["ai"] == pytest.approx(
            0.9 - 2 / 3)

    def test_its_unit_and_place(self):
        spec = CATALOGUE["theme_exposures"]

        assert (spec.unit, spec.part, spec.category) == ("fraction", "risk", "factors")

    def test_unavailable_before_themes_were_kept(self):
        data = run()
        del data.tables[THEMES]

        with pytest.raises(Unavailable) as raised:
            compute("theme_exposures", data)

        assert raised.value.code == RUN_PREDATES

    def test_unavailable_for_themes_the_data_does_not_have(self):
        with pytest.raises(Unavailable) as raised:
            compute("theme_exposures", run(), AnalysisOptions(theme=ThemeSettings(
                themes=("robots",))))

        assert raised.value.code == NO_THEMES

    @pytest.mark.parametrize("shared", [False, True])
    def test_a_stored_run_gives_the_same(self,
                                         tmp_path,
                                         shared):
        from beacon.analysis.shared_inputs import SharedInputs

        data = run()
        data.write(tmp_path / "run", SharedInputs(tmp_path / "shared") if shared else None)
        again = RunData.from_record(tmp_path / "run")

        pd.testing.assert_frame_equal(compute("theme_exposures", again),
                                      compute("theme_exposures", data), check_freq=False)


class TestFactorExposures:
    """The index's and the benchmark's beside the fund's and the active."""

    def test_the_index_s_and_a_blank_benchmark(self):
        from test_factor_analytics import SOURCE as FACTOR_SOURCE
        from test_factor_analytics import factors, run_data

        data = run_data()
        table = compute("factor_exposures", data, source=FACTOR_SOURCE, factors=factors())
        expected = FactorAnalytics(data, FACTOR_SOURCE, factors=factors()).holdings_exposures(
            "index")

        assert [column.split("/")[0] for column in table.columns[::2]] == [
            "fund", "index", "benchmark", "active"]
        np.testing.assert_allclose(table["index/first"].to_numpy(),
                                   expected["first"].to_numpy(), rtol=1e-12)
        assert table["benchmark/first"].isna().all()
        np.testing.assert_allclose(table["active/first"].to_numpy(),
                                   (table["fund/first"] - table["index/first"]).to_numpy(),
                                   atol=1e-12)
