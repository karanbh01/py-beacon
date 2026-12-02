# tests/test_server_analysis.py
"""BN-398/BN-400: a run's analysis through the API.

The catalogue of what an analysis can be asked for; a strategy backtested
with an analysis, whose block the job answers with and the strategy serves
later; its trades whole, by column and as Arrow; its per-name table and a
name's profile; requests refused; and large responses compressed only for a
client on another machine.
"""
import gzip
import io

import pyarrow.ipc as ipc
import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from beacon.analysis import RunData
from beacon.analysis.reports.catalogue import CATALOGUE
from beacon.analysis.reports.definitions import REPORTS
from beacon.server import ServerConfig, create_app
from beacon.server.analysis import ARROW
from beacon.server.compression import RemoteGZip
from beacon.server.jobs import SUCCEEDED
from test_server_strategy_runs import (
    END,
    START,
    TOKEN,
    auth,
    finished,
    index_document,
    strategy_document,
)

ANALYSIS = {"reports": {"factsheet": "core", "risk": "extended"},
            "add": {"factsheet": ["sortino_ratio"]},
            "time_views": {"factsheet": {"sharpe_ratio": "both"}},
            "options": {"rolling": {"window": 63}, "value_at_risk": {"levels": [0.95]}}}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """A strategy backtested with an analysis, one without, and one never
    backtested."""
    from beacon.testing import dataset

    config = ServerConfig(auth_token=TOKEN, data_fetcher=dataset.data_fetcher(),
                          storage_root=tmp_path_factory.mktemp("analysis"))

    with TestClient(create_app(config), raise_server_exceptions=False) as started:
        assert started.put("/indices/canon", json=index_document(),
                           headers=auth()).status_code == 200

        for strategy_id in ("analysed", "plain", "unrun"):
            assert started.post("/strategies", json=strategy_document(strategy_id),
                                headers=auth()).status_code == 200

        for strategy_id, analysis in (("analysed", ANALYSIS), ("plain", None)):
            body = {"start": START, "end": END, **({"analysis": analysis} if analysis else {})}
            job = finished(started, started.post(f"/strategies/{strategy_id}/backtest",
                                                 json=body, headers=auth()))
            assert job["status"] == SUCCEEDED, job
            started.app.state.__dict__.setdefault("jobs_by_strategy", {})[strategy_id] = job

        yield started


def job_of(client,
           strategy_id: str) -> dict:
    return client.app.state.jobs_by_strategy[strategy_id]


class TestTheCatalogue:

    @pytest.fixture(scope="class")
    def listed(self,
               client):
        response = client.get("/analysis/options", headers=auth())
        assert response.status_code == 200, response.text

        return response.json()

    def test_it_lists_every_statistic_and_report(self,
                                                 listed):
        assert [statistic["id"] for statistic in listed["statistics"]] == list(
            CATALOGUE.statistics)
        assert [report["id"] for report in listed["reports"]] == list(REPORTS)

    def test_each_level_lists_its_sections_in_full(self,
                                                   listed):
        factsheet = listed["reports"][0]
        core = [entry["id"] for section in factsheet["levels"]["core"]["sections"]
                for entry in section["statistics"] if entry["state"] == "included"]

        assert core == REPORTS["factsheet"].level("core").included
        assert {"core", "extended"} == set(factsheet["levels"])

    def test_settings_are_drawn_as_the_backtest_options_are(self,
                                                            listed):
        rolling = next(section for section in listed["settings"]
                       if section["name"] == "rolling")
        window = next(parameter for parameter in rolling["parameters"]
                      if parameter["name"] == "window")

        assert window["type"] == "integer" and window["suggestions"]
        assert {"label", "order", "help", "unit"} <= set(window)

    def test_figure_names_and_codes_are_labelled(self,
                                                 listed):
        assert listed["names"]["method"]["cornish_fisher"] == "Cornish-Fisher"
        assert {reason["code"] for reason in listed["unavailable"]} >= {"no_index",
                                                                         "no_futures"}
        trades = next(table for table in listed["tables"] if table["name"] == "trades")
        columns = {column["name"]: column for column in trades["columns"]}
        assert [column["name"] for column in trades["columns"]][:3] == ["date", "name", "side"]
        assert columns["reason"]["labels"]["dividend reinvestment"] == "Dividend reinvestment"

    def test_a_statistic_s_coded_columns_are_labelled(self,
                                                      listed):
        """BN-425: a table statistic's columns carry their units, and coded
        text the label of each value."""
        statistics = {statistic["id"]: statistic for statistic in listed["statistics"]}
        characteristics = {column["name"]: column
                           for column in statistics["characteristics"]["columns"]}

        assert characteristics["fund/MARKET_CAP"]["unit"] == "money"
        assert characteristics["index/PE_RATIO"]["unit"] == "ratio"
        assert characteristics["benchmark/DIVIDEND_YIELD"]["unit"] == "fraction"


class TestTheBlock:

    def test_the_job_answers_with_it(self,
                                     client):
        block = job_of(client, "analysed")["result"]["analytics"]

        assert set(block["reports"]) == {"factsheet", "risk"}
        assert "sortino_ratio" in block["statistics"]
        assert block["statistics"]["sharpe_ratio"]["rolling"]["window"] == 63
        assert block["tables"]["trades"]["path"] == "/strategies/analysed/tables/trades"

    def test_the_strategy_serves_it_later(self,
                                          client):
        response = client.get("/strategies/analysed/analytics", headers=auth())

        assert response.status_code == 200
        assert response.json()["status"] == "computed"
        assert response.json()["analytics"] == job_of(client, "analysed")["result"]["analytics"]

    def test_a_run_without_one_says_so(self,
                                       client):
        response = client.get("/strategies/plain/analytics", headers=auth())

        assert response.json()["status"] == "not_computed"
        assert response.json()["analytics"] is None and response.json()["reason"]
        assert job_of(client, "plain")["result"]["analytics"] is None

    def test_a_strategy_never_backtested_is_not_found(self,
                                                      client):
        assert client.get("/strategies/unrun/analytics", headers=auth()).status_code == 404
        assert client.get("/strategies/nobody/analytics", headers=auth()).status_code == 404


class TestTheTrades:

    @pytest.fixture(scope="class")
    def kept(self,
             client):
        folder = client.app.state.backtest_record_store.panels_directory("analysed")

        return RunData.from_record(folder).tables["trades"]

    def test_by_column_every_trade_comes(self,
                                         client,
                                         kept):
        table = client.get("/strategies/analysed/tables/trades", headers=auth()).json()
        names = table["columns"]["name"]

        assert table["length"] == len(kept)
        assert [names["values"][code] for code in names["codes"]] == kept["IDENTIFIER"].tolist()
        assert table["columns"]["units"] == kept["QUANTITY"].round(6).tolist()
        assert table["decimals"]["cost"] == 4

    def test_as_arrow_every_trade_comes(self,
                                        client,
                                        kept):
        response = client.get("/strategies/analysed/tables/trades",
                              headers={**auth(), "Accept": ARROW})
        table = ipc.open_stream(io.BytesIO(response.content)).read_all()

        assert response.headers["content-type"].startswith(ARROW)
        assert table.num_rows == len(kept)
        assert table.column("name").to_pylist() == kept["IDENTIFIER"].tolist()
        assert table.column("price").to_pylist() == kept["PRICE"].round(4).tolist()

    def test_an_unknown_table_is_not_found(self,
                                           client):
        assert client.get("/strategies/analysed/tables/secrets",
                          headers=auth()).status_code == 404


class TestThePerNameTable:
    """BN-454: `result.analytics.instrument.table()` of the stored run."""

    @pytest.fixture(scope="class")
    def analytics(self,
                  client):
        from beacon.analysis.analytics import Analytics

        folder = client.app.state.backtest_record_store.panels_directory("analysed")

        return Analytics(RunData.from_record(folder))

    def test_each_column_with_its_label_and_unit(self,
                                                 client,
                                                 analytics):
        table = client.get("/strategies/analysed/instrument", headers=auth()).json()
        units = {column["name"]: column["unit"] for column in table["columns"]}
        kept = analytics.instrument.table()

        assert table["names"] == list(kept.index)
        assert units["first_held"] == "date" and units["beta"] == "ratio"
        assert units["weight/fund"] == "fraction" and units["observations"] == "count"
        assert (table["basis"], table["against"], table["currency"]) == ("daily", "index",
                                                                         "USD")
        assert table["start"] == kept.attrs["start"].strftime("%Y-%m-%d")

    def test_its_values_are_the_analytics(self,
                                          client,
                                          analytics):
        table = client.get("/strategies/analysed/instrument", headers=auth(),
                           params={"columns": ["annualised_return", "weight"],
                                   "frequency": "weekly"}).json()
        kept = analytics.instrument.table(columns=["annualised_return", "weight"],
                                          frequency="weekly")
        found = dict(zip(table["names"], (row[0] for row in table["data"]), strict=True))

        assert [column["name"] for column in table["columns"]] == list(kept.columns)
        assert found == pytest.approx(kept["annualised_return"].to_dict(), rel=1e-12)

    def test_what_it_refuses(self,
                             client):
        assert client.get("/strategies/analysed/instrument", headers=auth(),
                          params={"columns": ["alpha"]}).status_code == 422
        assert client.get("/strategies/analysed/instrument", headers=auth(),
                          params={"frequency": "hourly"}).status_code == 422
        assert client.get("/strategies/unrun/instrument", headers=auth()).status_code == 404


class TestAName_sProfile:
    """BN-468: `result.analytics.instrument.profile()` of the stored run."""

    @pytest.fixture(scope="class")
    def analytics(self,
                  client):
        from beacon.analysis.analytics import Analytics

        folder = client.app.state.backtest_record_store.panels_directory("analysed")

        return Analytics(RunData.from_record(folder))

    def test_each_part_as_the_library_gives_it(self,
                                               client,
                                               analytics):
        name = analytics.instrument.table().index[0]
        found = client.get(f"/strategies/analysed/instrument/{name}", headers=auth()).json()
        kept = analytics.instrument.profile(name)
        daily = found["parts"]["daily_weights"]
        fund = [row[0] for row in daily["data"]]

        # The run is too short for its risk model (BN-470, BN-471), its data
        # scores no name on a theme (BN-490, BN-491), and it is read without
        # the data store the macro series are in (BN-499).
        missing = {"risk", "factor_exposures", "theme_exposures", "theme_betas", "macro_betas",
                   "theme", "style_theme"}
        assert set(found["parts"]) == set(kept.parts) - missing
        assert set(found["unavailable"]) == missing
        assert found["unavailable"]["theme_betas"] == found["unavailable"]["theme_exposures"]
        assert found["unavailable"]["theme"] == found["unavailable"]["theme_exposures"]
        assert [column["name"] for column in daily["columns"]] == list(kept.daily_weights.columns)
        assert daily["dates"][0] == kept.daily_weights.index[0].strftime("%Y-%m-%d")
        assert fund == pytest.approx(kept.daily_weights["fund"].tolist(), rel=1e-12)
        assert (found["identifier"], found["currency"], found["against"]) == (name, "USD",
                                                                              "index")
        assert found["parts"]["rebalance_weights"]["columns"][0] == {
            "name": "target", "label": "Target", "unit": "fraction", "labels": None}
        assert found["parts"]["liquidity"]["columns"][0] == {
            "name": "value", "label": "Holding", "unit": "money", "labels": None}
        # BN-473: a column of codes says what each means.
        assert found["parts"]["events"]["columns"][0]["labels"]["capped"] == "Capped"

    def test_its_contribution_by_period(self,
                                        client,
                                        analytics):
        # BN-469.
        name = analytics.instrument.table().index[0]
        found = client.get(f"/strategies/analysed/instrument/{name}?by=month",
                           headers=auth()).json()
        kept = analytics.instrument.profile(name, by="month").attribution
        part = found["parts"]["attribution"]

        assert (found["by"], found["linking"]) == ("month", "window")
        assert part["dates"] == [date.strftime("%Y-%m-%d") for date in kept.index]
        assert [row[0] for row in part["data"]] == pytest.approx(
            kept["contribution"].tolist(), rel=1e-12)
        assert part["columns"][0] == {"name": "contribution", "label": "Contribution",
                                      "unit": "fraction", "labels": None}

    def test_its_contribution_by_rebalance_period(self,
                                                  client,
                                                  analytics):
        # BN-487.
        name = analytics.instrument.table().index[0]
        found = client.get(f"/strategies/analysed/instrument/{name}?by=rebalance",
                           headers=auth()).json()
        kept = analytics.instrument.profile(name, by="rebalance").attribution
        part = found["parts"]["attribution"]

        assert found["by"] == "rebalance"
        assert part["dates"] == [date.strftime("%Y-%m-%d") for date in kept.index]
        assert [row[0] for row in part["data"]] == pytest.approx(
            kept["contribution"].tolist(), rel=1e-12)

    def test_the_near_miss_share_comes_with_it(self,
                                               client,
                                               analytics):
        # BN-485: the band Drilldown shades around each threshold.
        name = analytics.instrument.table().index[0]
        found = client.get(f"/strategies/analysed/instrument/{name}", headers=auth()).json()

        assert found["near_miss"] == 0.1

    def test_its_return_and_risk(self,
                                 client,
                                 analytics):
        # BN-477: every cut in one table, and why a column is null.
        name = analytics.instrument.table().index[0]
        found = client.get(f"/strategies/analysed/instrument/{name}", headers=auth()).json()
        kept = analytics.instrument.profile(name).period_statistics
        part = found["parts"]["period_statistics"]
        names = [column["name"] for column in part["columns"]]

        assert names == list(kept.columns)
        assert part["dates"] == [date.strftime("%Y-%m-%d") for date in kept.index]
        assert [row[names.index("period")] for row in part["data"]] == kept["period"].tolist()
        assert part["data"][0][names.index("start")] == kept["start"].iloc[0].strftime("%Y-%m-%d")
        assert part["unavailable"] == (kept.attrs["unavailable"] or None)
        assert found["parts"]["daily_weights"]["unavailable"] is None

    def test_what_it_refuses(self,
                             client):
        assert client.get("/strategies/analysed/instrument/NOPE",
                          headers=auth()).status_code == 422
        name = client.get("/strategies/analysed/instrument",
                          headers=auth()).json()["names"][0]
        assert client.get(f"/strategies/analysed/instrument/{name}?by=week",
                          headers=auth()).status_code == 422
        assert client.get("/strategies/unrun/instrument/NOPE", headers=auth()).status_code == 404


class TestRefusals:

    @pytest.mark.parametrize("analysis", [
        {"reports": {"nope": "core"}},
        {"reports": {"factsheet": "deep"}},
        {"options": {"nowhere": {}}},
        {"options": {"rolling": {"length": 5}}},
        {"time_views": {"factsheet": {"trailing_returns": "rolling"}}},
    ])
    def test_an_analysis_that_cannot_be_given_is_refused_before_the_run(self,
                                                                         client,
                                                                         analysis):
        response = client.post("/strategies/analysed/backtest",
                               json={"start": START, "end": END, "analysis": analysis},
                               headers=auth())

        assert response.status_code == 422, response.text


class TestCompression:

    @staticmethod
    def app():
        large = PlainTextResponse("x" * 2_000_000)
        return RemoteGZip(Starlette(routes=[Route("/", lambda request: large)]))

    def test_a_large_response_to_another_machine_is_gzipped(self):
        with TestClient(self.app(), client=("203.0.113.5", 50000)) as remote:
            response = remote.get("/", headers={"Accept-Encoding": "gzip"})

        assert response.headers.get("content-encoding") == "gzip"
        assert response.text == "x" * 2_000_000

    def test_one_to_the_same_machine_is_not(self):
        with TestClient(self.app(), client=("127.0.0.1", 50000)) as local:
            response = local.get("/", headers={"Accept-Encoding": "gzip"})

        assert "content-encoding" not in response.headers

    def test_a_small_one_is_never_gzipped(self):
        small = RemoteGZip(Starlette(routes=[Route("/", lambda request: PlainTextResponse(
            "small"))]))

        with TestClient(small, client=("203.0.113.5", 50000)) as remote:
            assert "content-encoding" not in remote.get(
                "/", headers={"Accept-Encoding": "gzip"}).headers


def test_gzip_is_what_a_client_reads_back():
    assert gzip.decompress(gzip.compress(b"ok")) == b"ok"


class TestReruns:
    """Kept last: they change what the strategies keep."""

    def test_the_backtest_kept_its_factor_work(self,
                                               client):
        from beacon.analysis.risk import factor_store

        folder = client.app.state.backtest_record_store.panels_directory("analysed")

        assert (folder / factor_store.FOLDER / factor_store.KEY_FILE).exists()

    def test_a_statistic_added_joins_the_run_s_analysis(self,
                                                        client):
        before = client.get("/strategies/analysed/analytics", headers=auth()).json()["analytics"]
        added = {**ANALYSIS, "add": {"factsheet": ["sortino_ratio", "calmar_ratio"]}}

        job = finished(client, client.post("/strategies/analysed/analytics",
                                           json={"analysis": added}, headers=auth()))
        after = client.get("/strategies/analysed/analytics", headers=auth()).json()["analytics"]

        assert job["status"] == SUCCEEDED, job
        assert job["result"]["statistics"].keys() == after["statistics"].keys()
        assert "calmar_ratio" in after["statistics"]
        assert set(before["statistics"]) < set(after["statistics"])
        assert after["statistics"]["volatility"] == before["statistics"]["volatility"]

    def test_other_choices_are_kept_only_under_a_name(self,
                                                      client):
        own = client.get("/strategies/analysed/analytics", headers=auth()).json()["analytics"]
        later = {"reports": {"performance": "core"}, "options": {"window": {"start": "2023-07-03"}}}

        job = finished(client, client.post("/strategies/analysed/analytics",
                                           json={"analysis": later, "save": "second-half"},
                                           headers=auth()))

        assert job["status"] == SUCCEEDED, job
        assert set(job["result"]["reports"]) == {"performance"}
        assert client.get("/strategies/analysed/analytics",
                          headers=auth()).json()["analytics"] == own

        listed = client.get("/strategies/analysed/analyses", headers=auth()).json()["analyses"]
        saved = client.get("/strategies/analysed/analyses/second-half", headers=auth())

        assert [entry["name"] for entry in listed] == ["second-half"]
        assert listed[0]["options"]["window"]["start"] == "2023-07-03"
        assert saved.status_code == 200 and saved.json()["analytics"] == job["result"]

        assert client.delete("/strategies/analysed/analyses/second-half",
                             headers=auth()).status_code == 204
        assert client.get("/strategies/analysed/analyses/second-half",
                          headers=auth()).status_code == 404

    def test_a_run_made_without_one_gains_it(self,
                                             client):
        job = finished(client, client.post("/strategies/plain/analytics", json={},
                                           headers=auth()))
        served = client.get("/strategies/plain/analytics", headers=auth()).json()

        assert job["status"] == SUCCEEDED, job
        assert served["status"] == "computed"
        assert set(served["analytics"]["reports"]) == {"factsheet"}

    def test_one_that_cannot_be_given_is_refused_before_the_job(self,
                                                                client):
        response = client.post("/strategies/analysed/analytics",
                               json={"analysis": {"reports": {"nope": "core"}}}, headers=auth())

        assert response.status_code == 422

    def test_a_strategy_never_backtested_has_none_to_rerun(self,
                                                           client):
        assert client.post("/strategies/unrun/analytics", json={},
                           headers=auth()).status_code == 404
        assert client.get("/strategies/unrun/analyses", headers=auth()).status_code == 404
