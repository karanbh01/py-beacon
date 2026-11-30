# tests/test_instrument_profile_theme_place.py
"""BN-491: a name's place in the theme boxes at each rebalance,
`instrument.profile(name)`'s `theme` (by size and theme) and `style_theme`
(by style and theme), and both through the server.

The run is test_strategy_futures' eight-name market-cap index held through
2024, rebalanced each quarter, with a hand-made `themes` table in place of
the one it kept. N0's scores change each quarter: none, then exactly on the
mixed cut, exactly on the thematic cut, and pure plays on two themes (a
length past 1, held at 1). N2 sits just under the mixed cut, N3 just under
the thematic cut, and N1 has no rows. Each place is worked out by hand
below.
"""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from beacon.analysis import RunData
from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.profile import Profile, columns_of
from beacon.analysis.panels import CHARACTERISTICS, THEMES
from beacon.analysis.performance import style_store
from beacon.analysis.performance.themes import ThemeSettings
from beacon.analysis.reports.options import AnalysisOptions
from beacon.analysis.reports.statistics import NO_THEMES, RUN_PREDATES, Unavailable
from beacon.analysis.request import AnalysisRequest
from beacon.data.features import FeatureData
from beacon.data.fetcher import DataFetcher
from beacon.testing import dataset

REBALANCES = pd.DatetimeIndex(["2024-01-02", "2024-04-01", "2024-07-01", "2024-10-01"])
FIRST, SECOND, THIRD, FOURTH = REBALANCES

# Each name's scores at each rebalance; a name with none that day has no row.
ROWS = [(SECOND, "N0", {"ai": 0.15}), (THIRD, "N0", {"clean_energy": 0.5}),
        (FOURTH, "N0", {"ai": 0.6, "space": 0.8}),
        *[(day, "N2", {"ai": 0.1499}) for day in REBALANCES],
        *[(day, "N3", {"space": 0.4999}) for day in REBALANCES]]

THEME_COLUMNS = ["size_position", "theme_position", "size", "theme", "moved"]
STYLE_THEME_COLUMNS = ["style_position", "theme_position", "style", "theme", "moved"]


def themes_table() -> pd.DataFrame:
    """The scores as a run keeps them: a row a name a day it had any."""
    frame = pd.DataFrame([{"IDENTIFIER": name, **scores} for _, name, scores in ROWS],
                         index=pd.DatetimeIndex([day for day, _, _ in ROWS]))

    return frame.sort_index(kind="stable")


@pytest.fixture(scope="module")
def result():
    from test_strategy_futures import index, run

    return run(index(), transaction_cost_bps=5.0)


def replaced(result,
             options: AnalysisOptions | None = None,
             **tables) -> Analytics:
    """The run's analytics with the hand-made themes, some tables replaced,
    or left out where given None."""
    data = result.analytics.run_data
    given = {**data.tables, THEMES: themes_table(), **tables}
    kept = {name: table for name, table in given.items() if table is not None}
    request = None if options is None else AnalysisRequest(options=options)

    return Analytics(dataclasses.replace(data, tables=kept), request)


@pytest.fixture(scope="module")
def analytics(result) -> Analytics:
    return replaced(result)


def unavailable(found: Analytics,
                part: str) -> str:
    with pytest.raises(Unavailable) as raised:
        getattr(found.instrument.profile("N0"), part)

    return raised.value.code


class TestThePlaces:

    def test_a_row_each_rebalance_the_style_part_has(self,
                                                     analytics):
        profile = analytics.instrument.profile("N0")

        assert list(profile.theme.index) == list(REBALANCES)
        assert list(profile.theme.index) == list(profile.style.index)
        assert list(profile.theme.columns) == THEME_COLUMNS
        assert list(profile.style_theme.columns) == STYLE_THEME_COLUMNS

    def test_each_theme_place_by_hand(self,
                                      analytics):
        """None is 0; a length of 0.15 is 1, of 0.5 is 2; pure plays on two
        themes are a length of 1, past which is 3."""
        found = analytics.instrument.profile("N0").theme

        assert found["theme_position"].tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0])
        assert found["theme"].tolist() == ["core", "mixed", "thematic", "thematic"]

    def test_the_size_and_style_are_the_style_part_s(self,
                                                     analytics):
        profile = analytics.instrument.profile("N0")

        pd.testing.assert_series_equal(profile.theme["size_position"],
                                       profile.style["size_position"])
        pd.testing.assert_series_equal(profile.theme["size"], profile.style["size"])
        pd.testing.assert_series_equal(profile.style_theme["style_position"],
                                       profile.style["style_position"])
        pd.testing.assert_series_equal(profile.style_theme["style"], profile.style["style"])
        pd.testing.assert_series_equal(profile.style_theme["theme_position"],
                                       profile.theme["theme_position"])

    def test_a_name_with_no_rows_is_core(self,
                                         analytics):
        found = analytics.instrument.profile("N1").theme

        assert (found["theme_position"] == 0.0).all()
        assert (found["theme"] == "core").all()

    def test_just_under_each_cut(self,
                                 analytics):
        """A cell is the floor of a place: just under 0.15 is core and just
        under 0.5 mixed, where N0 on each cut is mixed and thematic."""
        under_mixed = analytics.instrument.profile("N2").theme
        under_thematic = analytics.instrument.profile("N3").style_theme

        assert under_mixed["theme_position"].tolist() == pytest.approx([0.1499 / 0.15] * 4)
        assert (under_mixed["theme"] == "core").all()
        assert under_thematic["theme_position"].tolist() == pytest.approx(
            [1.0 + (0.4999 - 0.15) / 0.35] * 4)
        assert (under_thematic["theme"] == "mixed").all()

    def test_the_cuts_are_the_theme_options(self,
                                            result):
        settings = ThemeSettings(mixed_from=0.2, thematic_from=0.6)
        found = replaced(result, AnalysisOptions(theme=settings)).instrument.profile("N0").theme

        # 0.15 is three quarters of the way to 0.2; 0.5 three quarters of the
        # way from 0.2 to 0.6.
        assert found["theme_position"].tolist() == pytest.approx([0.0, 0.75, 1.75, 3.0])
        assert found["theme"].tolist() == ["core", "core", "mixed", "thematic"]


class TestMoved:

    def test_moved_says_when_its_cell_changed(self,
                                              analytics):
        profile = analytics.instrument.profile("N0")

        # Large throughout, so only its theme moves it.
        assert set(profile.style["size"]) == {"large"}
        assert profile.theme["moved"].tolist() == [False, True, True, False]
        assert profile.style_theme["moved"].tolist() == [False, True, True, False]

    def test_never_for_a_name_that_stays(self,
                                         analytics):
        profile = analytics.instrument.profile("N1")

        assert set(profile.style["style"]) == {"value"}
        assert not profile.theme["moved"].any()
        assert not profile.style_theme["moved"].any()

    def test_blank_where_the_style_box_did_not_place_it(self,
                                                        result):
        """With no characteristics for N0 at the second rebalance it has no
        place that day, and the third is measured against the first."""
        characteristics = result.analytics.run_data.tables[CHARACTERISTICS]
        dropped = characteristics[~((characteristics.index == SECOND)
                                    & (characteristics["IDENTIFIER"].astype(str) == "N0"))]
        found = replaced(result, **{CHARACTERISTICS: dropped}).instrument.profile("N0").theme

        assert np.isnan(found.loc[SECOND, "theme_position"])
        assert found.loc[SECOND, "size"] is None and found.loc[SECOND, "theme"] is None
        assert found["theme"].tolist() == ["core", None, "thematic", "thematic"]
        assert found["moved"].tolist() == [False, False, True, False]


class TestItsColumns:

    def test_labels_and_units(self,
                              analytics):
        found = {column.name: column
                 for column in columns_of(analytics.instrument.profile("N0").theme)}

        assert (found["theme_position"].label, found["theme_position"].unit) == (
            "Theme position", None)
        assert (found["size_position"].label, found["size_position"].unit) == (
            "Size position", None)
        assert found["theme"].label == "Theme"
        assert found["theme"].labels == {"core": "Core", "mixed": "Mixed",
                                         "thematic": "Thematic"}
        assert found["moved"].label == "Moved box"

    def test_after_style_in_the_parts(self):
        after = Profile.parts[Profile.parts.index("style") + 1:]

        assert after[:2] == ("theme", "style_theme")


class TestUnavailable:

    def test_a_run_kept_before_themes_were(self,
                                           result):
        found = replaced(result, **{THEMES: None})

        assert unavailable(found, "theme") == RUN_PREDATES
        assert unavailable(found, "style_theme") == RUN_PREDATES

    def test_themes_the_data_does_not_have(self,
                                           result):
        found = replaced(result, AnalysisOptions(theme=ThemeSettings(themes=("robots",))))

        assert unavailable(found, "theme") == NO_THEMES
        assert unavailable(found, "style_theme") == NO_THEMES

    def test_a_run_kept_before_its_characteristics_were(self,
                                                        result):
        found = replaced(result, **{CHARACTERISTICS: None})

        assert unavailable(found, "theme") == RUN_PREDATES
        assert unavailable(found, "style_theme") == RUN_PREDATES


class TestAStoredRun:

    def test_gives_the_same_rows(self,
                                 analytics,
                                 tmp_path,
                                 monkeypatch):
        analytics.run_data.write(tmp_path)

        assert analytics._context.keep_work(tmp_path)

        def refused(*args):
            raise AssertionError("placed again")

        # Its style is read from what its analysis kept, as the style part's.
        monkeypatch.setattr(style_store, "style_positions", refused)
        stored = Analytics(RunData.from_record(tmp_path), None, None, tmp_path)

        for name in ("N0", "N1"):
            for part in ("theme", "style_theme"):
                pd.testing.assert_frame_equal(getattr(stored.instrument.profile(name), part),
                                              getattr(analytics.instrument.profile(name), part),
                                              check_freq=False)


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
                          storage_root=tmp_path_factory.mktemp("theme_place"))

    with TestClient(create_app(config), raise_server_exceptions=False) as client:
        assert client.put("/indices/canon", json=index_document(),
                          headers=auth()).status_code == 200
        assert client.post("/strategies", json=strategy_document("placed"),
                           headers=auth()).status_code == 200
        finished(client, client.post("/strategies/placed/backtest", headers=auth(),
                                     json={"start": START, "end": END}))
        found = {name: client.get(f"/strategies/placed/instrument/{name}?by=quarter",
                                  headers=auth()).json() for name in ("AAA", "BBB")}
        folder = client.app.state.backtest_record_store.panels_directory("placed")

        yield found, RunData.from_record(folder)


class TestThroughTheServer:

    def test_the_profile_gives_both_parts(self,
                                          served):
        found, data = served
        kept = Analytics(data).instrument.profile("AAA", by="quarter")

        for part, columns in (("theme", THEME_COLUMNS), ("style_theme", STYLE_THEME_COLUMNS)):
            given = found["AAA"]["parts"][part]
            table = getattr(kept, part)

            assert [column["name"] for column in given["columns"]] == columns
            assert given["dates"] == [day.strftime("%Y-%m-%d") for day in table.index]
            assert [row[3] for row in given["data"]] == table["theme"].tolist()
            assert [row[1] for row in given["data"]] == pytest.approx(
                table["theme_position"].tolist(), rel=1e-12)
            assert given["columns"][3]["labels"] == {"core": "Core", "mixed": "Mixed",
                                                     "thematic": "Thematic"}

        assert set(found["AAA"]["unavailable"]).isdisjoint({"theme", "style_theme"})

    def test_each_name_s_place(self,
                               served):
        """A pure play is at 3, thematic; a third on one theme is mixed."""
        found, _ = served
        pure = found["AAA"]["parts"]["theme"]["data"]
        third = found["BBB"]["parts"]["style_theme"]["data"]

        assert {(row[1], row[3]) for row in pure} == {(3.0, "thematic")}
        assert {row[3] for row in third} == {"mixed"}
        assert [row[1] for row in third] == pytest.approx(
            [1.0 + (0.3 - 0.15) / 0.35] * len(third))
