# tests/test_theme_box.py
"""BN-489: the theme box, on a hand-made set of names.

Six names of known size and style: four pure plays, one on each default
theme, a name exactly on the mixed cut and a bank with no theme rows. The
fund holds the four pure plays equally, the benchmark half the AI pure play
and half the bank, and the index all six equally. Each place is worked out by
hand below.
"""
import numpy as np
import pandas as pd
import pytest

from beacon.analysis.data import RunData
from beacon.analysis.panels import THEMES
from beacon.analysis.performance.themes import (
    ThemeSettings,
    place_themes,
    portfolio_places,
    style_theme_box,
    style_theme_classification,
    theme_box,
    theme_classification,
    theme_lengths,
    theme_places,
    theme_scores,
)
from beacon.analysis.reports.catalogue import CATALOGUE
from beacon.analysis.reports.context import Context
from beacon.analysis.reports.options import AnalysisOptions
from beacon.analysis.reports.statistics import NO_THEMES, RUN_PREDATES, Unavailable
from beacon.analysis.snapshots import theme_snapshots
from beacon.data.features import FeatureData
from beacon.data.fetcher import DataFetcher
from beacon.testing import dataset

SETTINGS = ThemeSettings()
PORTFOLIOS = ("fund", "index", "benchmark")
NAMES = ["AI1", "CE1", "SP1", "BIO1", "EDGE", "BANK"]

# Each name's scores; the bank has none. EDGE's length is exactly 0.15.
SCORES = {"AI1": {"ai": 1.0}, "CE1": {"clean_energy": 1.0}, "SP1": {"space": 1.0},
          "BIO1": {"biotechnology": 1.0}, "EDGE": {"ai": 0.15}}

FUND = pd.Series(0.25, index=["AI1", "CE1", "SP1", "BIO1"])
BENCHMARK = pd.Series(0.5, index=["AI1", "BANK"])
INDEX = pd.Series(1 / 6, index=NAMES)

THEME_STATISTICS = ("theme_positions", "theme_box", "theme_classification",
                    "style_theme_positions", "style_theme_box", "style_theme_classification")


def lengths(*values: float) -> pd.Series:
    return pd.Series(values, index=[f"N{position}" for position in range(len(values))])


def snapshot() -> pd.DataFrame:
    """The scores as a run keeps them on one day: a row a name with any."""
    return pd.DataFrame.from_dict(SCORES, orient="index")


def positions() -> pd.DataFrame:
    """The names as the style box places them: all large blend but the bank,
    which is mid value."""
    frame = pd.DataFrame({"name": NAMES, "size": [0.5] * 5 + [1.5],
                          "style": [1.5] * 5 + [0.5]})

    for portfolio, weights in (("fund", FUND), ("index", INDEX), ("benchmark", BENCHMARK)):
        frame[portfolio] = weights.reindex(NAMES).fillna(0.0).to_numpy()

    return frame


@pytest.fixture(scope="module")
def placed() -> tuple[pd.DataFrame, pd.DataFrame]:
    return place_themes(positions(), snapshot(), SETTINGS)


class TestThePlace:

    def test_the_bands_are_linear_within(self):
        found = theme_places(lengths(0.0, 0.075, 0.15, 0.325, 0.5, 0.75, 1.0), SETTINGS)

        assert found.tolist() == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

    def test_a_name_on_a_cut_is_in_the_band_above(self):
        """A cell is the floor of a place: 0.15 is mixed, 0.5 thematic."""
        found = theme_places(lengths(0.1499, 0.15, 0.4999, 0.5), SETTINGS)

        assert np.floor(found).tolist() == [0.0, 1.0, 1.0, 2.0]
        assert found.iloc[1] == 1.0 and found.iloc[3] == 2.0

    def test_the_length_is_capped_at_1(self):
        """Pure plays on two themes are a length of the square root of 2,
        held at 1, so at 3 as one pure play is."""
        found = theme_lengths(pd.DataFrame({"ai": [1.0, 0.6], "space": [1.0, 0.8]}))

        assert found.tolist() == pytest.approx([1.0, 1.0])

    def test_a_score_is_held_between_0_and_1(self):
        scores = theme_scores(pd.DataFrame({"ai": [1.5, -0.2]}, index=["A", "B"]),
                              ["A", "B"], ["ai"])

        assert scores["ai"].tolist() == [1.0, 0.0]

    def test_the_cuts_are_settings(self):
        found = theme_places(lengths(0.2, 0.6), ThemeSettings(mixed_from=0.2,
                                                              thematic_from=0.6))

        assert found.tolist() == pytest.approx([1.0, 2.0])


class TestTheSettings:

    def test_the_default_themes(self):
        assert SETTINGS.themes == (("ai", "AI"), ("clean_energy", "Clean energy"),
                                   ("space", "Space"), ("biotechnology", "Biotechnology"))

    def test_themes_given_as_codes_mappings_or_lists(self):
        found = ThemeSettings(themes=("ai", {"code": "robots", "label": "Robots"},
                                      ["water", "Water"]))

        assert found.themes == (("ai", "AI"), ("robots", "Robots"), ("water", "Water"))
        assert found.codes == ("ai", "robots", "water")

    @pytest.mark.parametrize("given", [{"themes": ()}, {"themes": ("ai", "ai")},
                                       {"themes": ("",)}, {"mixed_from": 0.6},
                                       {"thematic_from": 1.0}])
    def test_what_it_refuses(self,
                             given):
        with pytest.raises(ValueError):
            ThemeSettings(**given)


class TestPlacing:

    def test_each_name_s_place(self,
                               placed):
        found = placed[0].set_index("name")["theme"]

        assert found[["AI1", "CE1", "SP1", "BIO1"]].tolist() == [3.0] * 4
        assert found["EDGE"] == pytest.approx(1.0)

    def test_a_name_with_no_rows_is_core(self,
                                         placed):
        assert placed[0].set_index("name").loc["BANK", "theme"] == 0.0
        assert (placed[1].loc["BANK"] == 0.0).all()

    def test_the_theme_follows_the_style(self,
                                         placed):
        assert list(placed[0].columns[:4]) == ["name", "size", "style", "theme"]


class TestAPortfolio_sPlace:
    """From its own scores, not the average of its names' places."""

    @pytest.fixture(scope="class")
    def places(self,
               placed) -> dict[str, float]:
        return portfolio_places(*placed, PORTFOLIOS, SETTINGS)

    def test_four_pure_plays_are_thematic_at_2(self,
                                               places):
        """A quarter on each of four themes: a length of 0.5, so a place of 2,
        though each name is at 3."""
        assert places["fund"] == pytest.approx(2.0)

    def test_half_a_pure_play_and_half_a_bank_is_at_2(self,
                                                      places):
        assert places["benchmark"] == pytest.approx(2.0)

    def test_the_index_from_its_own_scores(self,
                                           places):
        """A sixth on each pure play and 0.15 / 6 more on AI: the length
        squared is 3 / 36 + (1.15 / 6) squared."""
        length = np.sqrt(3 / 36 + (1.15 / 6) ** 2)

        assert places["index"] == pytest.approx(1.0 + (length - 0.15) / 0.35)

    def test_its_classification(self,
                                placed,
                                places):
        found = theme_classification(placed[0], places, PORTFOLIOS).set_index("portfolio")

        assert found.loc["fund", "theme"] == "thematic"
        assert found.loc["fund", "theme_centre"] == pytest.approx(2.0)
        assert found.loc["benchmark", "size_centre"] == pytest.approx(1.0)
        assert found.loc["benchmark", "size"] == "mid"
        assert found.loc["index", "theme"] == "mixed"

    def test_its_style_classification(self,
                                      placed,
                                      places):
        found = style_theme_classification(placed[0], places, PORTFOLIOS).set_index("portfolio")

        assert list(found.columns) == ["style", "theme", "style_centre", "theme_centre"]
        assert found.loc["benchmark", "style_centre"] == pytest.approx(1.0)
        assert found.loc["benchmark", "style"] == "blend"

    def test_a_portfolio_holding_nothing_placed_has_none(self,
                                                         placed):
        frame = placed[0].assign(benchmark=np.nan)
        places = portfolio_places(frame, placed[1], PORTFOLIOS, SETTINGS)

        assert "benchmark" not in places
        assert "benchmark" not in set(theme_classification(frame, places, PORTFOLIOS)
                                      ["portfolio"])


class TestTheBoxes:

    def test_each_portfolio_sums_to_one(self,
                                        placed):
        for box in (theme_box(placed[0], PORTFOLIOS), style_theme_box(placed[0], PORTFOLIOS)):
            assert box[list(PORTFOLIOS)].sum().tolist() == pytest.approx([1.0] * 3)
            assert len(box) == 9

    def test_the_cells(self,
                       placed):
        box = theme_box(placed[0], PORTFOLIOS).set_index(["size", "theme"])

        assert box.loc[("large", "thematic"), "fund"] == 1.0
        assert box.loc[("mid", "core"), "benchmark"] == 0.5
        assert box.loc[("large", "mixed"), "index"] == pytest.approx(1 / 6)

    def test_style_down(self,
                        placed):
        box = style_theme_box(placed[0], PORTFOLIOS).set_index(["style", "theme"])

        assert box.loc[("blend", "thematic"), "benchmark"] == 0.5
        assert box.loc[("value", "core"), "benchmark"] == 0.5


DAYS = pd.bdate_range("2024-06-03", periods=3)


def kept_themes(frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """The scores as a run keeps them, on its first day."""
    frame = snapshot() if frame is None else frame
    found = frame.rename_axis("IDENTIFIER").reset_index()
    found.index = pd.DatetimeIndex([DAYS[0]] * len(found))

    return found


def run(**tables) -> RunData:
    """A dollar run holding the names, all large but the bank, at $500bn and
    $5bn."""
    returns = pd.Series(0.0, index=DAYS)
    caps = pd.DataFrame({"MARKET_CAP": [5e11] * 5 + [5e9]}, index=NAMES)
    characteristics = caps.rename_axis("IDENTIFIER").reset_index()
    characteristics.index = pd.DatetimeIndex([DAYS[0]] * len(characteristics))
    held = {"fund_weights": pd.DataFrame([FUND] * 3, index=DAYS),
            "index_weights": pd.DataFrame([INDEX] * 3, index=DAYS),
            "benchmark_weights": pd.DataFrame([BENCHMARK] * 3, index=DAYS),
            "characteristics": characteristics, **tables}

    return RunData(currency="USD", returns=returns, nav=returns + 1, units=returns + 1,
                   initial_capital=1.0, periods_per_year=252, risk_free_rate=0.0,
                   tables=held)


def compute(statistic_id: str,
            data: RunData,
            options: AnalysisOptions | None = None):
    found = CATALOGUE[statistic_id].compute(Context(data, options))

    return getattr(found, "table", found)


class TestTheStatistics:

    def test_the_columns_listed_are_the_table_s(self):
        data = run(themes=kept_themes())

        for statistic_id in THEME_STATISTICS:
            assert list(compute(statistic_id, data).columns) == [
                column.name for column in CATALOGUE[statistic_id].columns], statistic_id

    def test_on_the_run_s_last_day(self):
        found = compute("theme_classification", run(themes=kept_themes())).set_index(
            "portfolio")

        assert found.loc["fund", "theme_centre"] == pytest.approx(2.0)
        assert found.loc["fund", "size"] == "large"
        assert found.loc["benchmark", "theme_centre"] == pytest.approx(2.0)

    def test_the_box_gives_each_portfolio_s_coverage(self):
        found = CATALOGUE["theme_box"].compute(Context(run(themes=kept_themes())))

        assert found.summary["coverage"]["fund"] == pytest.approx(1.0)

    def test_labelled_cells(self):
        box = {column.name: column for column in CATALOGUE["style_theme_box"].columns}

        assert box["theme"].labels == {"core": "Core", "mixed": "Mixed",
                                       "thematic": "Thematic"}
        assert box["style"].labels["growth"] == "Growth"

    def test_the_classification_says_how_the_centre_is_placed(self):
        for statistic_id in ("theme_classification", "style_theme_classification"):
            assert "its own scores" in CATALOGUE[statistic_id].description

    def test_a_name_with_no_rows_is_core(self):
        """No name has a row: every portfolio is core."""
        found = compute("theme_box", run(themes=kept_themes(snapshot().iloc[:0])))
        core = found[found["theme"] == "core"]

        assert core[list(PORTFOLIOS)].sum().tolist() == pytest.approx([1.0] * 3)


class TestUnavailable:

    def test_a_run_kept_before_themes_were(self):
        for statistic_id in THEME_STATISTICS:
            with pytest.raises(Unavailable) as raised:
                compute(statistic_id, run())

            assert raised.value.code == RUN_PREDATES

    def test_a_run_with_no_themes_data(self):
        empty = pd.DataFrame({"IDENTIFIER": pd.Series(dtype=object)},
                             index=pd.DatetimeIndex([]))

        with pytest.raises(Unavailable) as raised:
            compute("theme_box", run(themes=empty))

        assert raised.value.code == NO_THEMES

    def test_themes_the_data_does_not_have(self):
        options = AnalysisOptions(theme=ThemeSettings(themes=("robots",)))

        with pytest.raises(Unavailable) as raised:
            compute("theme_box", run(themes=kept_themes()), options)

        assert raised.value.code == NO_THEMES

    def test_other_themes_are_a_setting(self):
        """Only AI counted: the fund is a quarter AI, a length of 0.25."""
        options = AnalysisOptions(theme=ThemeSettings(themes=("ai",)))
        found = compute("theme_classification", run(themes=kept_themes()), options)

        assert found.set_index("portfolio").loc["fund", "theme_centre"] == pytest.approx(
            1.0 + 0.1 / 0.35)


def features(rows: list[tuple[str, str, str, float]]) -> DataFetcher:
    frame = pd.DataFrame(rows, columns=["IDENTIFIER", "DATE", "FIELD", "VALUE"])
    frame.insert(2, "TYPE", "themes")

    return DataFetcher(market_data=dataset.market_data(),
                       features=FeatureData.from_dataframe(frame))


class TestRecording:
    """A run keeps each name's scores at each rebalance, as they stood."""

    DATES = (pd.Timestamp("2024-03-01"), pd.Timestamp("2024-06-03"))

    def test_point_in_time(self):
        source = features([("AAA", "2024-01-15", "ai", 0.4), ("AAA", "2024-04-01", "ai", 0.6),
                           ("BBB", "2024-05-01", "space", 1.0)])
        found = theme_snapshots(source, ["AAA", "BBB", "CCC"], list(self.DATES))

        assert found.loc[[self.DATES[0]]].set_index("IDENTIFIER")["ai"].to_dict() == {"AAA": 0.4}
        later = found.loc[[self.DATES[1]]].set_index("IDENTIFIER")

        assert later.loc["AAA", "ai"] == 0.6 and later.loc["BBB", "space"] == 1.0
        assert "CCC" not in set(found["IDENTIFIER"])

    def test_with_no_themes_data_there_are_no_theme_columns(self):
        source = DataFetcher(market_data=dataset.market_data())

        assert list(theme_snapshots(source, ["AAA"], list(self.DATES)).columns) == ["IDENTIFIER"]

    def test_every_theme_the_data_has_is_kept(self):
        source = features([("AAA", "2024-01-15", "robots", 0.4)])

        assert list(theme_snapshots(source, ["AAA"], list(self.DATES)).columns) == [
            "IDENTIFIER", "robots"]


class TestAStoredRun:

    @pytest.mark.parametrize("shared", [False, True])
    def test_the_scores_survive_the_store(self,
                                          tmp_path,
                                          shared):
        from beacon.analysis.shared_inputs import SharedInputs

        data = run(themes=kept_themes())
        data.write(tmp_path / "run", SharedInputs(tmp_path / "shared") if shared else None)
        again = RunData.from_record(tmp_path / "run")

        # The names and the theme codes read back as text, of whichever
        # dtype the store gives.
        as_text = {"IDENTIFIER": str}

        pd.testing.assert_frame_equal(again.tables[THEMES].astype(as_text),
                                      data.tables[THEMES].astype(as_text), check_freq=False,
                                      check_column_type=False)
        pd.testing.assert_frame_equal(compute("theme_classification", again),
                                      compute("theme_classification", data))


# The themes as a client sends them; biotechnology left out.
SENT = {"theme": {"themes": [["ai", "AI"], {"code": "clean_energy"}, "space"]}}


class TestThroughTheServer:
    """A strategy backtested on data with themes: the run keeps the scores
    and the server serves the statistics the engine works out from them."""

    # AAA a pure play, BBB a third clean energy, CCC exactly on the mixed cut.
    ROWS = (("AAA", "2022-12-01", "ai", 1.0), ("BBB", "2022-12-01", "clean_energy", 0.3),
            ("CCC", "2022-12-01", "space", 0.15))

    @pytest.fixture(scope="class")
    def served(self,
               tmp_path_factory):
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

        frame = pd.DataFrame(list(self.ROWS), columns=["IDENTIFIER", "DATE", "FIELD", "VALUE"])
        frame.insert(2, "TYPE", "themes")
        source = DataFetcher(market_data=dataset.market_data(),
                             reference_data=dataset.reference_data(),
                             features=FeatureData.from_dataframe(frame))
        config = ServerConfig(auth_token=TOKEN, data_fetcher=source,
                              storage_root=tmp_path_factory.mktemp("themes"))
        analysis = {"reports": {}, "statistics": list(THEME_STATISTICS), "options": SENT}

        with TestClient(create_app(config), raise_server_exceptions=False) as client:
            assert client.put("/indices/canon", json=index_document(),
                              headers=auth()).status_code == 200
            assert client.post("/strategies", json=strategy_document("themed"),
                               headers=auth()).status_code == 200
            job = finished(client, client.post("/strategies/themed/backtest", headers=auth(),
                                               json={"start": START, "end": END,
                                                     "analysis": analysis}))
            listed = client.get("/analysis/options", headers=auth()).json()
            folder = client.app.state.backtest_record_store.panels_directory("themed")

            yield job, listed, RunData.from_record(folder)

    def test_the_catalogue_lists_them(self,
                                      served):
        listed = served[1]
        statistics = {statistic["id"]: statistic for statistic in listed["statistics"]}
        theme = next(section for section in listed["settings"] if section["name"] == "theme")

        assert set(THEME_STATISTICS) <= set(statistics)
        assert statistics["theme_box"]["columns"][1]["labels"]["thematic"] == "Thematic"
        assert [parameter["name"] for parameter in theme["parameters"]] == [
            "themes", "mixed_from", "thematic_from", "basket", "half_life"]
        assert "no_themes" in {reason["code"] for reason in listed["unavailable"]}

    def test_the_run_keeps_the_scores(self,
                                      served):
        kept = served[2].tables[THEMES]

        assert {"ai", "clean_energy", "space"} <= set(kept.columns)
        assert set(kept["IDENTIFIER"].astype(str)) == {"AAA", "BBB", "CCC"}

    def test_each_name_s_place(self,
                               served):
        from beacon.analysis.reports.wire import table_payload

        point = served[0]["result"]["analytics"]["statistics"]["theme_positions"]["point"]
        found = pd.DataFrame(point["data"], columns=point["columns"]).set_index("name")

        assert point == table_payload(compute("theme_positions", served[2],
                                              self.options()))
        assert found.loc["AAA", "theme"] == 3.0
        assert found.loc["CCC", "theme"] == pytest.approx(1.0)
        assert found.loc["DDD", "theme"] == 0.0

    def test_the_server_serves_what_the_engine_works_out(self,
                                                         served):
        from beacon.analysis.reports.wire import payload

        block = served[0]["result"]["analytics"]

        assert not block["unavailable"]

        for statistic_id in THEME_STATISTICS:
            value = CATALOGUE[statistic_id].compute(Context(served[2], self.options()))

            assert block["statistics"][statistic_id]["point"] == payload(
                "table", value)["point"], statistic_id

    @staticmethod
    def options() -> AnalysisOptions:
        return AnalysisOptions(theme=ThemeSettings(themes=("ai", "clean_energy", "space")))
