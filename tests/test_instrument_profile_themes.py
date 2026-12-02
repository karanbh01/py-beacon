# tests/test_instrument_profile_themes.py
"""BN-490: a name's themes at each rebalance, `instrument.profile(name)`'s
`theme_exposures` (its scores) and `theme_betas` (its returns' betas to the
market and the themes), and both through the server.

Thirty names over 300 sessions, rebalanced every 60 from the 121st, so the
betas' 100-day window before the first rebalance reaches back before it.
Three small names are pure AI plays, the rest have no theme, and each
name's return is the market's, plus the AI return for a pure play, plus a
little noise of its own:

    r_i = m + s_i theta + e_i

A pure play's beta to the AI theme (its basket less the market) is then 1,
and an unthemed name's is the pure plays' share of the market's cap over
the rest's, near 0.
"""
import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.profile import columns_of
from beacon.analysis.data import RunData
from beacon.analysis.panels import FUND_WEIGHTS, INDEX_WEIGHTS, NAME_RETURNS, REFERENCE, THEMES
from beacon.analysis.performance.themes import ThemeSettings
from beacon.analysis.reports.options import AnalysisOptions, RollingOptions
from beacon.analysis.reports.statistics import (
    NO_DATA_STORE,
    NO_THEMES,
    RUN_PREDATES,
    TOO_SHORT,
    Unavailable,
)
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk.factors import regressed
from beacon.analysis.snapshots import theme_snapshots
from beacon.data.base import MarketData, ReferenceData
from beacon.data.features import FeatureData
from beacon.data.fetcher import DataFetcher
from beacon.testing import dataset

RANDOM = np.random.default_rng(29)
DAYS = pd.bdate_range("2023-01-02", periods=300)
REBALANCES = list(DAYS[120::60])
NAMES = [f"T{i:02d}" for i in range(30)]
PURE, PLAIN = "T00", "T05"
THEMED = ["T00", "T01", "T02"]
CAPS = {name: 1.0 if name in THEMED else 50.0 for name in NAMES}
MARKET = RANDOM.normal(0.0003, 0.01, len(DAYS))
THETA = RANDOM.normal(0.0, 0.006, len(DAYS))
NOISE = RANDOM.normal(0.0, 0.001, (len(DAYS), len(NAMES)))
WINDOW = 100
OPTIONS = AnalysisOptions(rolling=RollingOptions(window=WINDOW))
EQUAL = pd.Series(1.0 / len(NAMES), index=NAMES)
CODES = ["ai", "clean_energy", "space", "biotechnology"]


def source() -> DataFetcher:
    rows = [{"IDENTIFIER": name, "DATE": day, "CLOSE": 10.0,
             "SHARES_OUTSTANDING": CAPS[name] * 1e5} for name in NAMES for day in DAYS]
    reference = pd.DataFrame([{"IDENTIFIER": name, "NAME": name, "DATE_FROM": "2020-01-01",
                               "CURRENCY": "USD", "EXCHANGE": "XNYS"} for name in NAMES])
    features = pd.DataFrame([(name, "2022-12-01", "themes", "ai", 1.0) for name in THEMED],
                            columns=["IDENTIFIER", "DATE", "TYPE", "FIELD", "VALUE"])

    return DataFetcher(MarketData.from_dataframe(pd.DataFrame(rows)),
                       ReferenceData.from_dataframe(reference),
                       features=FeatureData.from_dataframe(features))


SOURCE = source()


def run(**tables: pd.DataFrame) -> RunData:
    scores = np.array([1.0 if name in THEMED else 0.0 for name in NAMES])
    returns = pd.DataFrame(MARKET[:, None] + np.outer(THETA, scores) + NOISE, index=DAYS,
                           columns=NAMES)
    returns.iloc[0] = np.nan
    fund = (returns.fillna(0.0) @ EQUAL)
    reference = pd.DataFrame({"IDENTIFIER": [name for _ in REBALANCES for name in NAMES]},
                             index=pd.DatetimeIndex([day for day in REBALANCES for _ in NAMES]))
    held = {NAME_RETURNS: returns, REFERENCE: reference,
            FUND_WEIGHTS: pd.DataFrame([EQUAL] * len(DAYS), index=DAYS),
            INDEX_WEIGHTS: pd.DataFrame([EQUAL] * len(DAYS), index=DAYS),
            THEMES: theme_snapshots(SOURCE, NAMES, REBALANCES)}

    return RunData(currency="USD", returns=fund, nav=1e6 * (1.0 + fund).cumprod(),
                   units=fund * 0 + 1, initial_capital=1e6, periods_per_year=252,
                   risk_free_rate=0.0, tables={**held, **tables},
                   comparators={"index": 100.0 * (1.0 + fund).cumprod()})


def analytics_of(data: RunData | None = None,
                 options: AnalysisOptions = OPTIONS,
                 given: DataFetcher | None = SOURCE,
                 folder=None) -> Analytics:
    return Analytics(data or run(), AnalysisRequest(options=options, factors=[]), source=given,
                     folder=folder)


@pytest.fixture(scope="module")
def analytics() -> Analytics:
    return analytics_of()


def unavailable(part: str,
                found: Analytics) -> str:
    with pytest.raises(Unavailable) as raised:
        getattr(found.instrument.profile(PURE), part)

    return raised.value.code


class TestItsExposures:

    def test_its_score_at_each_rebalance(self,
                                         analytics):
        found = analytics.instrument.profile(PURE).theme_exposures

        assert list(found.index) == REBALANCES
        assert list(found.columns) == [f"exposure/{code}" for code in CODES]
        assert (found["exposure/ai"] == 1.0).all()
        assert (found.drop(columns="exposure/ai") == 0.0).all().all()

    def test_0_where_it_had_no_row(self,
                                   analytics):
        assert (analytics.instrument.profile(PLAIN).theme_exposures == 0.0).all().all()

    def test_labelled_by_the_theme_as_fractions(self,
                                                analytics):
        columns = columns_of(analytics.instrument.profile(PURE).theme_exposures)

        assert (columns[0].label, columns[0].unit) == ("AI", "fraction")

    def test_without_the_data_store(self):
        found = analytics_of(given=None).instrument.profile(PURE).theme_exposures

        assert (found["exposure/ai"] == 1.0).all()


class TestItsBetas:

    def test_a_pure_play_s_is_near_1(self,
                                     analytics):
        found = analytics.instrument.profile(PURE).theme_betas

        assert found["beta/ai"].tolist() == pytest.approx([1.0] * len(found), abs=0.05)
        assert found["beta/market"].tolist() == pytest.approx([1.0] * len(found), abs=0.05)

    def test_an_unthemed_name_s_is_near_0(self,
                                          analytics):
        found = analytics.instrument.profile(PLAIN).theme_betas

        assert found["beta/ai"].abs().max() < 0.05
        assert found["beta/market"].tolist() == pytest.approx([1.0] * len(found), abs=0.05)

    def test_each_rebalance_s_regression(self,
                                         analytics):
        found = analytics.instrument.profile(PURE).theme_betas
        themes = analytics._context.theme_returns.theme_returns()
        mine = analytics._context.run.tables[NAME_RETURNS][PURE].rename("target")
        paired = themes.join(mine, how="inner").dropna()
        day = found.index[-1]
        before = paired.loc[paired.index <= day].iloc[-WINDOW:]
        fitted = regressed(before["target"], before.drop(columns="target"), 252)

        assert found.attrs["window"] == WINDOW
        assert found.loc[day, "own/ai"] == pytest.approx(
            fitted.coefficients.loc["ai", "coefficient"], rel=1e-10)
        assert found.loc[day, "t_stat/market"] == pytest.approx(
            fitted.coefficients.loc["market", "t_stat"], rel=1e-10)
        assert found.loc[day, "r_squared"] == pytest.approx(fitted.r_squared, rel=1e-10)
        assert found.loc[day, "observations"] == WINDOW

    def test_the_window_reaches_back_before_the_first_rebalance(self,
                                                                analytics):
        """Every rebalance has its window, the first's all before the run's
        rebalances began."""
        found = analytics.instrument.profile(PURE).theme_betas

        assert list(found.index) == REBALANCES
        assert np.isfinite(found.to_numpy(dtype=float)).all()

    def test_its_columns_and_labels(self,
                                    analytics):
        found = analytics.instrument.profile(PURE).theme_betas
        labels = {column.name: (column.label, column.unit) for column in columns_of(found)}

        coded = ["market", *CODES]

        assert list(found.columns) == [f"{prefix}/{code}"
                                       for prefix in ("beta", "own", "sector", "shrink")
                                       for code in coded] + [
                                       "t_stat/market",
                                       *[f"t_stat/{code}" for code in CODES],
                                       "r_squared", "observations"]
        assert labels["beta/ai"] == ("AI beta", "ratio")
        assert labels["t_stat/space"] == ("Space t-statistic", "ratio")
        assert labels["own/ai"] == ("AI beta (own)", "ratio")
        assert labels["sector/ai"] == ("AI beta, sector average", "ratio")
        assert labels["shrink/ai"] == ("AI shrink weight", "fraction")

    def test_after_factor_betas_in_the_parts(self,
                                             analytics):
        parts = analytics.instrument.profile(PURE).parts

        assert parts[parts.index("factor_betas") + 1:][:2] == ("theme_exposures", "theme_betas")

    def test_kept_with_a_stored_run(self,
                                    analytics,
                                    tmp_path):
        # The fixture is shared, so do the theme work here rather than rely
        # on an earlier test having done it: under xdist the order varies.
        theme_betas = analytics.instrument.profile(PURE).theme_betas

        assert analytics._context.keep_work(tmp_path)

        stored = analytics_of(folder=tmp_path)

        assert stored._context.theme_returns._returns is not None
        pd.testing.assert_frame_equal(stored.instrument.profile(PURE).theme_betas,
                                      theme_betas)


class TestUnavailable:

    def test_a_run_kept_before_themes_were(self):
        data = run()
        del data.tables[THEMES]
        found = analytics_of(data)

        assert unavailable("theme_exposures", found) == RUN_PREDATES
        assert unavailable("theme_betas", found) == RUN_PREDATES

    def test_themes_the_data_does_not_have(self):
        found = analytics_of(options=AnalysisOptions(
            rolling=RollingOptions(window=WINDOW), theme=ThemeSettings(themes=("robots",))))

        assert unavailable("theme_exposures", found) == NO_THEMES
        assert unavailable("theme_betas", found) == NO_THEMES

    def test_betas_without_the_data_store(self):
        assert unavailable("theme_betas", analytics_of(given=None)) == NO_DATA_STORE

    def test_betas_with_no_rebalance_with_a_full_window(self):
        found = analytics_of(options=AnalysisOptions(rolling=RollingOptions(window=400)))

        assert unavailable("theme_betas", found) == TOO_SHORT


# AAA a pure AI play, BBB a third clean energy.
SERVED_ROWS = (("AAA", "2021-12-01", "ai", 1.0), ("BBB", "2021-12-01", "clean_energy", 0.3))


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    from fastapi.testclient import TestClient

    from beacon.server import ServerConfig, create_app
    from test_server_strategy_runs import (
        END,
        START,
        TOKEN,
        auth,
        finished,
        index_document,
        strategy_document,
    )

    frame = pd.DataFrame(list(SERVED_ROWS), columns=["IDENTIFIER", "DATE", "FIELD", "VALUE"])
    frame.insert(2, "TYPE", "themes")
    source = DataFetcher(market_data=dataset.market_data(),
                         reference_data=dataset.reference_data(),
                         features=FeatureData.from_dataframe(frame))
    config = ServerConfig(auth_token=TOKEN, data_fetcher=source,
                          storage_root=tmp_path_factory.mktemp("themes"))
    analysis = {"reports": {}, "statistics": ["theme_exposures", "factor_exposures"],
                "options": {"rolling": {"window": 40}}}

    with TestClient(create_app(config), raise_server_exceptions=False) as client:
        assert client.put("/indices/canon", json=index_document(),
                          headers=auth()).status_code == 200
        assert client.post("/strategies", json=strategy_document("themed"),
                           headers=auth()).status_code == 200
        job = finished(client, client.post("/strategies/themed/backtest", headers=auth(),
                                           json={"start": START, "end": END,
                                                 "analysis": analysis}))
        profile = client.get("/strategies/themed/instrument/AAA", headers=auth()).json()
        folder = client.app.state.backtest_record_store.panels_directory("themed")

        yield job["result"]["analytics"], profile, RunData.from_record(folder), folder


class TestThroughTheServer:
    """A strategy backtested on data with themes: the server serves the
    engine's theme exposures, the factor exposures' new columns and the
    profile's parts."""

    def test_the_theme_exposures_are_the_engine_s(self,
                                                  served):
        from beacon.analysis.reports.catalogue import CATALOGUE
        from beacon.analysis.reports.context import Context
        from beacon.analysis.reports.wire import payload

        block, _, data, _ = served
        value = CATALOGUE["theme_exposures"].compute(Context(data))
        point = block["statistics"]["theme_exposures"]["point"]

        assert point == payload("table", value)["point"]
        assert block["statistics"]["theme_exposures"]["summary"]["labels/ai"] == "AI"
        assert {"fund/ai", "index/ai", "benchmark/ai", "active/ai"} <= set(point["columns"])

    def test_the_factor_exposures_have_the_index_s_and_benchmark_s(self,
                                                                   served):
        columns = served[0]["statistics"]["factor_exposures"]["point"]["columns"]

        assert {column.split("/")[0] for column in columns} >= {"fund", "index", "benchmark"}

    def test_the_profile_gives_the_parts(self,
                                         served):
        _, profile, data, _ = served
        kept = Analytics(data).instrument.profile("AAA").theme_exposures
        part = profile["parts"]["theme_exposures"]

        assert [row[0] for row in part["data"]] == kept["exposure/ai"].tolist()
        assert part["columns"][0] == {"name": "exposure/ai", "label": "AI", "unit": "fraction",
                                      "labels": None}
        betas = profile["parts"]["theme_betas"]

        assert [column["name"] for column in betas["columns"][:2]] == ["beta/market", "beta/ai"]
        assert betas["dates"]

    def test_the_run_keeps_its_theme_returns(self,
                                             served):
        from beacon.analysis.risk import theme_store

        assert (served[3] / theme_store.FOLDER / theme_store.KEY_FILE).exists()
