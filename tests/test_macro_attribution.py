# tests/test_macro_attribution.py
"""BN-499: where the fund's macro betas came from, by name and group
(``macro_beta_attribution``), and each name's macro betas in the instrument
table.

The run is test_macro_returns's, the fund leaning towards the first ten
names and paying a risk-free rate. Each name's daily contribution is summed
into the weeks the fund's weekly return is, and regressed on the same weekly
market and factors, so the names and ``other`` add up to the fund's macro
betas exactly; that is checked against the ``macro_betas`` statistic, which
is worked out without them. The forecast is each name's weight times its
shrunk betas at the last rebalance, as its profile gives them.
"""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.attribution import AttributionCategory
from beacon.analysis.analytics.instrument_table import columns_of
from beacon.analysis.data import RunData
from beacon.analysis.panels import FUND_WEIGHTS, NAME_RETURNS
from beacon.analysis.reports import definitions
from beacon.analysis.reports.catalogue import CATALOGUE
from beacon.analysis.reports.catalogue.forms import BY_BOOK_TABLES
from beacon.analysis.reports.context import Context
from beacon.analysis.reports.options import BetaOptions
from beacon.analysis.reports.statistics import NO_DATA_STORE, NO_MACRO, Summarised, Unavailable
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk.factors import regressed
from beacon.analysis.risk.macro_settings import MacroSettings
from beacon.analysis.statistic import Statistic
from test_macro_returns import (
    DAYS,
    FACTORS,
    NAMES,
    OPTIONS,
    REBALANCES,
    SECTORS,
    SOURCE,
    WEEKS,
    context,
    name_returns,
    run,
)

TILT = pd.Series([3.0 if position < 10 else 1.0 for position in range(len(NAMES))],
                 index=NAMES)
TILT = TILT / TILT.sum()
LAST = REBALANCES[-1]
COLUMNS = ["market", *FACTORS]


def tilted() -> RunData:
    """The run, the fund leaning towards the first ten names, over a 2%
    risk-free rate."""
    fund = name_returns().fillna(0.0) @ TILT
    weights = pd.DataFrame([TILT] * len(DAYS), index=DAYS)
    data = run(fund=fund, **{FUND_WEIGHTS: weights})

    return replace(data, risk_free_rate=0.02)


def compute(found: Context) -> Summarised:
    value = CATALOGUE["macro_beta_attribution"].compute(found)
    assert isinstance(value, Summarised)

    return value


def totals(table: pd.DataFrame,
           column: str) -> float:
    """A column added up over the names and ``other``."""
    return float(table.loc[table["level"] != "group", column].sum())


@pytest.fixture(scope="module")
def tilted_context() -> Context:
    return context(tilted())


@pytest.fixture(scope="module")
def split(tilted_context) -> Summarised:
    return compute(tilted_context)


@pytest.fixture(scope="module")
def fund(tilted_context) -> pd.DataFrame:
    found = CATALOGUE["macro_betas"].compute(tilted_context)
    assert isinstance(found, Summarised)

    return found.table


class TestMeasured:

    def test_names_and_other_add_up_to_the_fund_s_macro_betas(self,
                                                              split,
                                                              fund):
        for column in COLUMNS:
            assert totals(split.table, f"fund/measured/{column}") == pytest.approx(
                fund.loc[column, "coefficient"], rel=1e-9, abs=1e-12), column
            assert split.summary["total"][f"fund/measured/{column}"] == pytest.approx(
                fund.loc[column, "coefficient"], rel=1e-9, abs=1e-12)

    def test_the_active_ones_add_up_to_the_fund_s_less_the_index_s(self,
                                                                   split,
                                                                   fund):
        theirs = split.summary["comparator"]

        for column in COLUMNS:
            assert totals(split.table, f"active/measured/{column}") == pytest.approx(
                fund.loc[column, "coefficient"] - theirs[column], abs=1e-9), column

    def test_a_name_s_is_its_weekly_contribution_s_betas(self,
                                                         split,
                                                         tilted_context):
        macro = tilted_context.macro_returns
        name = NAMES[3]
        daily = (TILT[name] * tilted_context.run.tables[NAME_RETURNS][name]).fillna(0.0)
        daily.iloc[0] = 0.0
        regressors = macro.macro_returns().dropna()
        weekly = macro.weekly(daily).reindex(regressors.index).fillna(0.0)
        expected = regressed(weekly, regressors, 52).betas

        for column in COLUMNS:
            assert split.table.loc[name, f"fund/measured/{column}"] == pytest.approx(
                expected[column], rel=1e-8, abs=1e-12)

    def test_a_group_is_its_names(self,
                                  split):
        table = split.table
        names = table[table["level"] == "name"].drop(columns="level")
        groups = table[table["level"] == "group"].drop(columns="level")
        expected = names.groupby(SECTORS.reindex(names.index).to_numpy()).sum(min_count=1)

        assert sorted(groups.index) == ["Energy", "Health", "Tech"]
        measured = [column for column in groups.columns if "/measured/" in column]
        pd.testing.assert_frame_equal(groups[measured].sort_index(),
                                      expected[measured].sort_index(), rtol=1e-8)

    def test_its_summary(self,
                         split,
                         tilted_context):
        weeks = tilted_context.macro_returns.week_ends()

        assert split.summary["weeks"] == len(weeks) and "days" not in split.summary
        assert (split.summary["start"], split.summary["end"]) == (weeks[0], weeks[-1])
        assert split.summary["date"] == LAST
        assert split.summary["labels"]["rates"] == "Rates"

    def test_over_the_weeks_ending_in_a_window(self,
                                               tilted_context):
        start, end = DAYS[150], DAYS[400]
        windowed = Context(tilted_context.run, replace(
            OPTIONS, window=replace(OPTIONS.window, start=start, end=end)), SOURCE, [])
        found = compute(windowed)
        weeks = tilted_context.macro_returns.week_ends()
        inside = weeks[(weeks >= start) & (weeks <= end)]

        assert found.summary["weeks"] == len(inside)
        assert found.summary["start"] == inside[0] and found.summary["end"] == inside[-1]
        assert found.summary["date"] == max(day for day in REBALANCES if day <= end)


class TestForecast:

    def test_a_name_s_is_its_weight_times_its_shrunk_betas(self,
                                                           split,
                                                           tilted_context):
        analytics = Analytics(tilted_context.run, AnalysisRequest(options=OPTIONS, factors=[]),
                              source=SOURCE)
        name = NAMES[2]
        betas = analytics.instrument.profile(name).macro_betas.loc[LAST]

        for column in COLUMNS:
            assert split.table.loc[name, f"fund/forecast/{column}"] == pytest.approx(
                TILT[name] * betas[f"beta/{column}"], rel=1e-9), column
            assert split.table.loc[name, f"active/forecast/{column}"] == pytest.approx(
                (TILT[name] - 1.0 / len(NAMES)) * betas[f"beta/{column}"], rel=1e-9)

    def test_the_market_column_is_given(self,
                                        split):
        names = split.table[split.table["level"] == "name"]

        assert names["fund/forecast/market"].notna().all()
        assert np.isnan(split.table.loc["other", "fund/forecast/market"])

    def test_without_shrinkage_the_own_betas(self,
                                             tilted_context):
        own = replace(OPTIONS, betas=BetaOptions(shrinkage=False))
        found = compute(Context(tilted_context.run, own, SOURCE, []))
        analytics = Analytics(tilted_context.run, AnalysisRequest(options=own, factors=[]),
                              source=SOURCE)
        name = NAMES[7]
        betas = analytics.instrument.profile(name).macro_betas.loc[LAST]

        assert found.table.loc[name, "fund/forecast/oil"] == pytest.approx(
            TILT[name] * betas["beta/oil"], rel=1e-9)

    def test_blank_when_no_rebalance_has_the_window(self,
                                                    tilted_context):
        long = replace(OPTIONS, macro=MacroSettings(weeks=500))
        found = compute(Context(tilted_context.run, long, SOURCE, []))

        assert found.table["fund/forecast/oil"].isna().all()
        assert found.table["fund/measured/oil"].notna().all()
        assert found.summary["date"] is None


class TestUnavailable:

    def test_without_the_data_store(self):
        with pytest.raises(Unavailable) as raised:
            compute(context(tilted(), given=None))

        assert raised.value.code == NO_DATA_STORE

    def test_without_the_series(self):
        none = replace(OPTIONS, macro=MacroSettings(factors={"copper": ("HG", "return")},
                                                    weeks=WEEKS))

        with pytest.raises(Unavailable) as raised:
            compute(context(tilted(), none))

        assert raised.value.code == NO_MACRO


@pytest.fixture(scope="module")
def analytics() -> Analytics:
    return Analytics(tilted(), AnalysisRequest(options=OPTIONS, factors=[]), source=SOURCE)


class TestTheInstrumentTable:

    def test_each_name_s_betas_at_the_last_rebalance(self,
                                                     analytics):
        table = analytics.instrument.table(columns=["macro_beta"])
        betas = analytics.instrument.profile(NAMES[9]).macro_betas.loc[LAST]

        assert list(table.columns) == [f"macro_beta/{column}" for column in COLUMNS]

        for column in COLUMNS:
            assert table.loc[NAMES[9], f"macro_beta/{column}"] == pytest.approx(
                betas[f"beta/{column}"], rel=1e-9)

    def test_labelled_by_factor(self,
                                analytics):
        table = analytics.instrument.table(columns=["macro_beta/oil", "macro_beta/market"])
        labels = {column.name: (column.label, column.unit) for column in columns_of(table)}

        assert labels == {"macro_beta/oil": ("Oil beta", "ratio"),
                          "macro_beta/market": ("Market beta", "ratio")}

    def test_said_unavailable_without_the_series(self):
        none = replace(OPTIONS, macro=MacroSettings(factors={"copper": ("HG", "return")},
                                                    weeks=WEEKS))
        table = Analytics(tilted(), AnalysisRequest(options=none, factors=[]),
                          source=SOURCE).instrument.table(columns=["macro_beta", "weight"])

        assert "macro_beta" in table.attrs["unavailable"]
        assert not any(column.startswith("macro_beta") for column in table.columns)


class TestListed:

    def test_beside_the_other_beta_attributions(self):
        spec, themes = CATALOGUE["macro_beta_attribution"], CATALOGUE["theme_beta_attribution"]

        assert (spec.unit, spec.part, spec.category) == ("ratio", "attribution",
                                                         themes.category)
        assert spec.forms == themes.forms
        assert "macro_beta_attribution" in BY_BOOK_TABLES
        assert Statistic.MACRO_BETA_ATTRIBUTION == "macro_beta_attribution"

    def test_an_attribution_analytic_after_the_theme_one(self):
        statistics = AttributionCategory.statistics

        assert statistics[statistics.index("theme_beta_attribution") + 1] == (
            "macro_beta_attribution")

    def test_of_picks_the_fund_s_or_the_active_columns(self):
        found = Analytics(tilted(), AnalysisRequest(options=OPTIONS, factors=[]),
                          source=SOURCE).portfolio.attribution.macro_beta_attribution(
            of="active")

        assert set(found.columns) == {"level"} | {f"{kind}/{column}"
                                                  for kind in ("measured", "forecast")
                                                  for column in COLUMNS}

    def test_in_the_attribution_report_s_extended_level_alone(self):
        reports = json.loads(definitions._FILE.read_text())
        attribution = reports["attribution"]
        extended = attribution["extended"]["included"]

        assert extended[extended.index("theme_beta_attribution") + 1] == (
            "macro_beta_attribution")
        assert "macro_beta_attribution" not in attribution["core"]["included"]
        assert "macro_beta_attribution" in attribution["core"]["optional"]
        assert [name for name, report in reports.items()
                if "macro_beta_attribution" in json.dumps(report)] == ["attribution"]
