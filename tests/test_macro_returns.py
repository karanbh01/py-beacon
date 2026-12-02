# tests/test_macro_returns.py
"""BN-499: the macro model's weekly series, its settings, and the run its
tests share.

Thirty names in three sectors over 520 sessions, rebalanced every 60 from
the 201st, with the seven default series in the data: four yields and
spreads in percent, and oil, the dollar and gold as prices. Each name's
daily return is a market return, plus its loading on each factor's daily
figure, plus a little noise of its own:

    r_i = b_i m + sum_k L_ik f_k + e_i

The market betas and loadings average 1 and 0 over the names, which are
equally capped, so the cap-weighted market is m plus a little noise, and a
name's weekly return regressed on the weekly market and factors gives back
b_i and L_i.
"""
import logging
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.data import RunData
from beacon.analysis.panels import FUND_WEIGHTS, INDEX_WEIGHTS, NAME_RETURNS, REFERENCE
from beacon.analysis.reports.context import Context
from beacon.analysis.reports.options import AnalysisOptions, describe
from beacon.analysis.risk import macro_store
from beacon.analysis.risk.macro_returns import (
    MacroReturns,
    daily_figures,
    week_ends,
    weekly_sums,
)
from beacon.analysis.risk.macro_settings import DEFAULT_FACTORS, MacroSettings
from beacon.data.base import MarketData, ReferenceData
from beacon.data.fetcher import DataFetcher

RANDOM = np.random.default_rng(499)
DAYS = pd.bdate_range("2022-01-03", periods=520)
REBALANCES = list(DAYS[200::60])
NAMES = [f"M{i:02d}" for i in range(30)]
SECTORS = pd.Series(["Tech", "Energy", "Health"] * 10, index=NAMES)
FACTORS = ["rates", "curve", "inflation", "credit", "oil", "dollar", "gold"]
WEEKS = 30
OPTIONS = AnalysisOptions(macro=MacroSettings(weeks=WEEKS))
EQUAL = pd.Series(1.0 / len(NAMES), index=NAMES)

# The series' daily moves: changes in percentage points, and returns.
MOVES = {"US10Y": RANDOM.normal(0.0, 0.06, len(DAYS)), "US2Y": RANDOM.normal(0.0, 0.05, len(DAYS)),
         "US10YBE": RANDOM.normal(0.0, 0.03, len(DAYS)),
         "USHYOAS": RANDOM.normal(0.0, 0.08, len(DAYS)),
         "WTI": RANDOM.normal(0.0, 0.02, len(DAYS)), "USDTWI": RANDOM.normal(0.0, 0.004, len(DAYS)),
         "XAUUSD": RANDOM.normal(0.0, 0.01, len(DAYS))}
LEVELS = {"US10Y": 3.0, "US2Y": 2.5, "US10YBE": 2.2, "USHYOAS": 4.0}
MARKET = RANDOM.normal(0.0004, 0.01, len(DAYS))
NOISE = RANDOM.normal(0.0, 0.0002, (len(DAYS), len(NAMES)))


def centred(values: np.ndarray) -> np.ndarray:
    return values - values.mean()


# Each name's market beta and loading on each factor, a row a name.
MARKET_BETAS = pd.Series(1.0 + centred(RANDOM.uniform(-0.3, 0.3, len(NAMES))), index=NAMES)
LOADINGS = pd.DataFrame({factor: centred(RANDOM.uniform(-scale, scale, len(NAMES)))
                         for factor, scale in zip(FACTORS, (0.02, 0.02, 0.02, 0.02, 0.3, 0.5, 0.3),
                                                  strict=True)}, index=NAMES)


def closes() -> dict[str, pd.Series]:
    """Each series' closes: a yield's level in percent, a price's path."""
    found = {}

    for identifier, moves in MOVES.items():
        if identifier in LEVELS:
            found[identifier] = pd.Series(LEVELS[identifier] + np.cumsum(moves), index=DAYS)
        else:
            found[identifier] = pd.Series(100.0 * np.cumprod(1.0 + moves), index=DAYS)

    return found


def figures() -> pd.DataFrame:
    """Each factor's daily figure, as the macro model measures it."""
    found = closes()
    measured = {name: daily_figures([found[identifier] for identifier in identifiers], measure)
                for name, identifiers, measure in DEFAULT_FACTORS}

    return pd.DataFrame(measured).reindex(DAYS).fillna(0.0)


def source(series: dict[str, pd.Series] | None = None) -> DataFetcher:
    """The names' closes and shares, and each macro series' closes."""
    rows = [{"IDENTIFIER": name, "DATE": day, "CLOSE": 10.0, "SHARES_OUTSTANDING": 1e6}
            for name in NAMES for day in DAYS]
    given = closes() if series is None else series
    rows += [{"IDENTIFIER": identifier, "DATE": day, "CLOSE": value}
             for identifier, values in given.items() for day, value in values.items()]
    reference = pd.DataFrame([{"IDENTIFIER": name, "NAME": name, "DATE_FROM": "2020-01-01",
                               "CURRENCY": "USD", "EXCHANGE": "XNYS"} for name in NAMES])

    return DataFetcher(MarketData.from_dataframe(pd.DataFrame(rows)),
                       ReferenceData.from_dataframe(reference))


SOURCE = source()


def name_returns() -> pd.DataFrame:
    moves = figures()[FACTORS].to_numpy()
    returns = (np.outer(MARKET, MARKET_BETAS.to_numpy()) + moves @ LOADINGS.to_numpy().T
               + NOISE)
    found = pd.DataFrame(returns, index=DAYS, columns=NAMES)
    found.iloc[0] = np.nan

    return found


def run(fund: pd.Series | None = None,
        **tables: pd.DataFrame) -> RunData:
    returns = name_returns()
    weights = pd.DataFrame([EQUAL] * len(DAYS), index=DAYS)
    index = pd.DataFrame([EQUAL] * len(DAYS), index=DAYS)
    index_returns = returns.fillna(0.0) @ EQUAL
    fund = returns.fillna(0.0) @ EQUAL if fund is None else fund
    reference = pd.DataFrame({"IDENTIFIER": [name for _ in REBALANCES for name in NAMES],
                              "SECTOR": [SECTORS[name] for _ in REBALANCES for name in NAMES]},
                             index=pd.DatetimeIndex([day for day in REBALANCES for _ in NAMES]))
    held = {NAME_RETURNS: returns, REFERENCE: reference, FUND_WEIGHTS: weights,
            INDEX_WEIGHTS: index}

    return RunData(currency="USD", returns=fund, nav=1e6 * (1.0 + fund).cumprod(),
                   units=fund * 0 + 1, initial_capital=1e6, periods_per_year=252,
                   risk_free_rate=0.0, tables={**held, **tables},
                   comparators={"index": 100.0 * (1.0 + index_returns).cumprod()})


def context(data: RunData | None = None,
            options: AnalysisOptions = OPTIONS,
            given: DataFetcher | None = SOURCE,
            folder=None) -> Context:
    return Context(data if data is not None else run(), options, given, [], folder=folder)


@pytest.fixture(scope="module")
def macro() -> MacroReturns:
    return context().macro_returns


class TestTheWeeks:

    def test_a_week_ends_on_its_last_session(self):
        days = pd.DatetimeIndex(["2024-03-25", "2024-03-26", "2024-03-28",  # Good Friday off
                                 "2024-04-01", "2024-04-05", "2024-04-08"])

        assert list(week_ends(days)) == [pd.Timestamp("2024-03-28"), pd.Timestamp("2024-04-05"),
                                         pd.Timestamp("2024-04-08")]

    def test_a_week_s_figure_is_the_sum_of_its_days(self):
        days = pd.bdate_range("2024-01-01", periods=10)
        daily = pd.Series(np.arange(1.0, 11.0), index=days)
        found = weekly_sums(daily, week_ends(days), days[0])

        # The first day is the run's first, so it is left out.
        assert found.tolist() == [2.0 + 3.0 + 4.0 + 5.0, 6.0 + 7.0 + 8.0 + 9.0 + 10.0]

    def test_a_figure_on_a_day_off_counts_in_the_next_week(self):
        days = pd.bdate_range("2024-01-01", periods=10)
        daily = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2024-01-06", "2024-01-12"]))
        found = weekly_sums(daily, week_ends(days), days[0])

        assert found.tolist() == [pytest.approx(np.nan, nan_ok=True), 3.0]

    def test_blank_before_a_series_starts_and_0_in_a_quiet_week_after(self):
        days = pd.bdate_range("2024-01-01", periods=20)
        daily = pd.DataFrame({"a": [np.nan] * 6 + [1.0] + [np.nan] * 8 + [2.0] + [np.nan] * 4},
                             index=days)
        found = weekly_sums(daily, week_ends(days), days[0])["a"]

        assert np.isnan(found.iloc[0])
        assert found.iloc[1:].tolist() == [1.0, 0.0, 2.0]

    def test_every_macro_series_is_its_daily_figures_summed(self,
                                                          macro):
        found = macro.macro_returns()
        daily = figures()
        ends = week_ends(DAYS)

        assert list(found.columns) == ["market", *FACTORS]
        assert list(found.index) == list(ends)

        for factor in FACTORS:
            expected = weekly_sums(daily[factor], ends, DAYS[0])
            np.testing.assert_allclose(found[factor].to_numpy(), expected.to_numpy(),
                                       rtol=1e-10, atol=1e-12)

    def test_a_yield_s_weekly_change_is_its_change_over_the_week(self,
                                                                 macro):
        level = closes()["US10Y"]
        ends = week_ends(DAYS)
        found = macro.macro_returns()["rates"]

        assert found.iloc[5] == pytest.approx(level[ends[5]] - level[ends[4]], abs=1e-12)
        curve = closes()["US10Y"] - closes()["US2Y"]
        assert macro.macro_returns()["curve"].iloc[5] == pytest.approx(
            curve[ends[5]] - curve[ends[4]], abs=1e-12)

    def test_the_market_is_the_thematic_model_s_summed(self,
                                                       macro):
        found = context()
        market = found.theme_returns.market_returns()

        np.testing.assert_allclose(macro.macro_returns()["market"].to_numpy(),
                                   weekly_sums(market, week_ends(DAYS), DAYS[0]).to_numpy(),
                                   rtol=1e-12)

    def test_the_market_alone_is_the_theme_returns_market(self):
        import test_instrument_profile_themes as themed
        from beacon.analysis.performance.themes import ThemeSettings
        from beacon.analysis.risk.factors import FactorAnalytics
        from beacon.analysis.risk.theme_returns import ThemeReturns

        def themes() -> ThemeReturns:
            return ThemeReturns(FactorAnalytics(themed.run(), themed.SOURCE, factors=[]),
                                ThemeSettings(basket="scored"))

        alone, both = themes(), themes()

        pd.testing.assert_series_equal(alone.market_returns(),
                                       both.theme_returns()["market"], rtol=1e-12)
        assert alone._returns is None
        assert both.market_returns() is not None

    def test_names_and_the_fund_over_the_risk_free_rate(self):
        data = replace(run(), risk_free_rate=0.05)
        macro = context(data).macro_returns
        rate = (1.05 ** (1 / 252)) - 1.0
        ends = week_ends(DAYS)
        week = DAYS.to_series().between(ends[2], ends[3], inclusive="right").to_numpy()
        days = int(week.sum())

        assert macro.fund_returns().iloc[3] == pytest.approx(
            data.returns[week].sum() - days * rate, abs=1e-12)
        assert macro.name_returns()["M03"].iloc[3] == pytest.approx(
            name_returns()["M03"][week].sum() - days * rate, abs=1e-12)


class TestPointInTime:

    def test_a_later_close_changes_no_week_before_it(self,
                                                     macro):
        cut = DAYS[300]
        moved = {identifier: values.where(values.index <= cut, values * 1.5)
                 for identifier, values in closes().items()}
        later = context(given=source(moved)).macro_returns.macro_returns()
        before = macro.macro_returns()
        kept = before.index[before.index <= cut]

        pd.testing.assert_frame_equal(later.loc[kept], before.loc[kept])
        assert not np.allclose(later.loc[later.index > cut, "oil"].to_numpy(),
                               before.loc[before.index > cut, "oil"].to_numpy())

    def test_closes_after_the_run_are_never_read(self,
                                                 macro):
        extra = pd.bdate_range(DAYS[-1] + pd.Timedelta(days=1), periods=5)
        longer = {identifier: pd.concat([values, pd.Series(1e6, index=extra)])
                  for identifier, values in closes().items()}
        later = context(given=source(longer)).macro_returns.macro_returns()

        pd.testing.assert_frame_equal(later, macro.macro_returns())


class TestTheFactorsTheDataHas:

    def test_a_factor_without_data_is_left_out_with_a_warning(self,
                                                              caplog):
        settings = MacroSettings(factors=(*DEFAULT_FACTORS, ("copper", ("HG",), "return")),
                                 weeks=WEEKS)

        with caplog.at_level(logging.WARNING):
            macro = context(options=replace(OPTIONS, macro=settings)).macro_returns
            found = macro.macro_returns()
            macro.available()

        assert list(found.columns) == ["market", *FACTORS]
        assert "copper" not in macro.labels
        warnings = [record for record in caplog.records if "copper" in record.getMessage()]
        assert len(warnings) == 1 and warnings[0].levelno == logging.WARNING

    def test_a_spread_needs_both_series(self):
        series = closes()
        del series["US2Y"]
        macro = context(given=source(series)).macro_returns

        assert "curve" not in macro.available()
        assert "rates" in macro.available()

    def test_none_with_data(self):
        settings = MacroSettings(factors={"copper": ("HG", "return")}, weeks=WEEKS)
        macro = context(options=replace(OPTIONS, macro=settings)).macro_returns

        assert macro.available() == []


class TestTheSettings:

    def test_the_defaults(self):
        settings = MacroSettings()

        assert settings.names == tuple(FACTORS) and settings.weeks == 104
        assert settings.series["curve"] == (("US10Y", "US2Y"), "spread_change")
        assert settings.labels["rates"] == "Rates"

    def test_given_as_a_mapping_or_as_lists(self):
        mapped = MacroSettings(factors={"oil": ("WTI", "return"),
                                        "curve": {"identifiers": ["US10Y", "US2Y"],
                                                  "measure": "spread_change"}})
        listed = MacroSettings(factors=(["oil", ["WTI"], "return"],
                                        {"name": "curve", "identifiers": ("US10Y", "US2Y"),
                                         "measure": "spread_change"}))

        assert mapped == listed
        assert mapped.factors == (("oil", ("WTI",), "return"),
                                  ("curve", ("US10Y", "US2Y"), "spread_change"))

    @pytest.mark.parametrize("factors, weeks", [
        ({"oil": ("WTI", "price")}, 104),
        ({"curve": ("US10Y", "spread_change")}, 104),
        ({"rates": (("US10Y", "US2Y"), "change")}, 104),
        ({"market": ("SPX", "return")}, 104),
        ({"": ("WTI", "return")}, 104),
        ({}, 104),
        ({"oil": ("WTI", "return")}, 10),
        ({"oil": ("WTI", "return")}, 52.5),
    ])
    def test_refused(self,
                     factors,
                     weeks):
        with pytest.raises(ValueError):
            MacroSettings(factors=factors, weeks=weeks)

    def test_repeated_names_are_refused(self):
        with pytest.raises(ValueError, match="listed once"):
            MacroSettings(factors=(("oil", "WTI", "return"), ("oil", "BRENT", "return")))

    def test_its_fingerprint_follows_the_series(self):
        first = MacroSettings()

        assert first.fingerprint() == MacroSettings(weeks=52).fingerprint()
        assert first.fingerprint() != MacroSettings(factors={"oil": ("WTI", "return")}
                                                    ).fingerprint()

    def test_described_for_a_form(self):
        section = next(found for found in describe() if found["name"] == "macro")
        # The half-life after them is test_macro_risk's.
        factors, weeks = section["parameters"][:2]

        assert section["label"] == "Macro model"
        assert factors["type"] == "array" and factors["items"]["type"] == "macro_factor"
        assert factors["default"][1] == ("curve", ("US10Y", "US2Y"), "spread_change")
        assert (weeks["type"], weeks["default"], weeks["unit"]) == ("integer", 104, "weeks")


class TestKept:

    def test_a_stored_run_reads_them_back(self,
                                          tmp_path):
        first = context(folder=tmp_path)
        # The run's factor work is what keep_work keeps beside.
        assert first.factor_analytics is not None
        worked = first.macro_returns.macro_returns()

        assert first.keep_work(tmp_path)
        assert (tmp_path / macro_store.FOLDER / f"{macro_store.FOLDER}.json").exists()

        again = context(folder=tmp_path).macro_returns

        assert again._returns is not None
        pd.testing.assert_frame_equal(again.macro_returns(), worked, check_freq=False)

    def test_not_for_other_factors(self,
                                   tmp_path):
        first = context(folder=tmp_path)
        # The run's factor work is what keep_work keeps beside.
        assert first.factor_analytics is not None
        first.macro_returns.macro_returns()
        first.keep_work(tmp_path)
        other = MacroSettings(factors={"oil": ("WTI", "return")}, weeks=WEEKS)

        assert context(options=replace(OPTIONS, macro=other),
                       folder=tmp_path).macro_returns._returns is None
