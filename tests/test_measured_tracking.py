# tests/test_measured_tracking.py
"""BN-494: the measured tracking error split by name.

The run is test_risk_contributions_over_time's thirty names over 300
sessions, in three sectors, but the fund leaves out the last name, which only
its equally weighted index holds. The index's levels are its weights times the
names' returns, so nothing of the active return is left over for ``other``.
Each share is checked against the covariance written out from the active
weights, the names' returns and the fund's and the index's returns.
"""
import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.data import RunData
from beacon.analysis.panels import FUND_WEIGHTS, INDEX_WEIGHTS, NAME_RETURNS
from beacon.analysis.reports.options import AnalysisOptions, RiskModelOptions
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk.contributions import OTHER, RiskOverTime
from beacon.analysis.risk.factors import FactorAnalytics
from test_factor_analytics import DAYS, EQUAL, FUND, NAMES, SOURCE, factors
from test_risk_contributions_over_time import SECTORS, noisy

ONLY = NAMES[-1]
HELD = FUND.drop(ONLY) / FUND.drop(ONLY).sum()
TRACKING = ["share", "volatility", "tracking_share", "tracking_error"]


def tracked_run(index_weights: bool = True) -> RunData:
    """The run with the fund leaving out *ONLY*, and the index's levels
    from its weights; without its weights when *index_weights* is False."""
    data = noisy()
    returns = data.tables[NAME_RETURNS]
    fund = returns[HELD.index] @ HELD
    index = returns @ EQUAL
    tables = dict(data.tables)
    tables[FUND_WEIGHTS] = pd.DataFrame([HELD] * len(DAYS), index=DAYS)

    if not index_weights:
        del tables[INDEX_WEIGHTS]

    return RunData(currency="USD", returns=fund, nav=1e6 * (1.0 + fund).cumprod(),
                   units=fund * 0 + 1, initial_capital=1e6, periods_per_year=252,
                   risk_free_rate=0.0, tables=tables,
                   comparators={"index": 100.0 * (1.0 + index).cumprod()})


def over_time(data: RunData) -> RiskOverTime:
    return RiskOverTime(FactorAnalytics(data, SOURCE, factors=factors()), window=100)


@pytest.fixture(scope="module")
def risk():
    return over_time(tracked_run())


@pytest.fixture(scope="module")
def table(risk):
    return risk.measured(against="index")


def active_returns(risk) -> pd.Series:
    """The fund's daily returns less the index's after the first day."""
    returns = risk.run.tables[NAME_RETURNS]
    index = returns @ EQUAL

    return (risk.run.returns - index).iloc[1:]


def active_contribution(risk,
                        name: str) -> pd.Series:
    """A name's active weight, the same every day, times its returns."""
    weight = HELD.get(name, 0.0) - EQUAL[name]

    return weight * risk.run.tables[NAME_RETURNS][name].iloc[1:]


class TestTheSplit:

    def test_the_columns(self,
                         table):
        assert list(table.columns) == TRACKING

    def test_the_shares_add_up_to_one(self,
                                      table):
        assert table["tracking_share"].sum() == pytest.approx(1.0)
        assert table["share"].sum() == pytest.approx(1.0)

    def test_nothing_is_left_when_the_index_is_its_weights(self,
                                                           table):
        assert abs(table.loc[OTHER, "tracking_share"]) < 1e-9

    def test_the_contributions_add_up_to_the_tracking_error(self,
                                                            risk,
                                                            table):
        measured = float(active_returns(risk).std() * np.sqrt(252))

        assert table["tracking_error"].sum() == pytest.approx(measured)

    def test_each_share_is_its_covariance_with_the_active_return(self,
                                                                 risk,
                                                                 table):
        active = active_returns(risk)

        for name in (NAMES[0], NAMES[7], ONLY):
            expected = active_contribution(risk, name).cov(active) / active.var()

            assert table.loc[name, "tracking_share"] == pytest.approx(expected)

    def test_the_fund_s_own_split_is_as_it_was(self,
                                               risk,
                                               table):
        alone = risk.measured()

        pd.testing.assert_frame_equal(table.loc[alone.index, ["share", "volatility"]], alone)


class TestANameOnlyTheIndexHeld:

    def test_it_is_there_with_no_share_of_the_fund_s_risk(self,
                                                          table):
        assert ONLY in table.index
        assert table.loc[ONLY, "share"] == 0.0
        assert table.loc[ONLY, "volatility"] == 0.0

    def test_it_has_a_share_of_the_tracking_risk(self,
                                                 table):
        assert table.loc[ONLY, "tracking_share"] != 0.0
        assert table.loc[ONLY, "tracking_error"] == pytest.approx(
            table.loc[ONLY, "tracking_share"] * table["tracking_error"].sum())


class TestWithoutAComparator:

    def test_the_columns_are_as_before(self,
                                       risk):
        assert list(risk.measured().columns) == ["share", "volatility"]

    def test_a_comparator_without_weights_is_refused(self):
        with pytest.raises(KeyError, match="no weights"):
            over_time(tracked_run(index_weights=False)).measured(against="index")


class TestByGroup:

    def test_each_group_is_its_names_added_up(self,
                                              risk,
                                              table):
        grouped = risk.measured("SECTOR", against="index")
        names = table.drop(index=OTHER)
        expected = names.groupby(SECTORS.reindex(names.index)).sum()

        assert list(grouped.columns) == TRACKING
        pd.testing.assert_frame_equal(grouped.drop(index=OTHER).sort_index(),
                                      expected.sort_index(), check_names=False)
        assert grouped.loc[OTHER, "tracking_share"] == pytest.approx(
            table.loc[OTHER, "tracking_share"], abs=1e-9)

    def test_the_shares_add_up_to_one(self,
                                      risk):
        grouped = risk.measured("SECTOR", against="index")

        assert grouped["tracking_share"].sum() == pytest.approx(1.0)


class TestTheStatistic:

    def analytics(self,
                  data: RunData) -> Analytics:
        options = AnalysisOptions(risk_model=RiskModelOptions(window=100))

        return Analytics(data, AnalysisRequest(options=options, factors=factors()),
                         source=SOURCE)

    def test_it_splits_against_the_tracked_index(self,
                                                 table):
        found = self.analytics(tracked_run()).portfolio.risk.measured_contributions()

        assert list(found.columns) == TRACKING
        pd.testing.assert_frame_equal(found.sort_index(), table.sort_index(),
                                      check_names=False)

    def test_without_the_index_s_weights_it_is_as_before(self):
        found = self.analytics(tracked_run(index_weights=False)
                               ).portfolio.risk.measured_contributions()

        assert list(found.columns) == ["share", "volatility"]
