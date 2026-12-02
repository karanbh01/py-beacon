# src/beacon/analysis/analytics/model_risk.py
"""
The risk analytics of the returns-based models' own forecasts, the thematic
model's and the macro model's, which `RiskCategory` gives with the rest.

    risk = result.analytics.portfolio.risk
    risk.thematic_risk(as_of="2024-06-28")
    risk.macro_risk_contributions(by="sector")
"""
# BN-500 the thematic model's; BN-501 the macro model's, and moved out of the
# risk category's module to keep it to size.
from typing import Any

from .category import Category, Day


class ModelRiskMethods(Category):
    """The thematic model's and the macro model's risk statistics, each a
    method named by its id."""

    # -- thematic model -------------------------------------------------------

    def thematic_risk(self,
                      *,
                      as_of: Day = None) -> Any:
        """From the thematic model at each rebalance, the volatility and
        tracking error, each split into the market, the themes and
        specific."""
        return self._get("thematic_risk", as_of=as_of)

    def thematic_risk_contributions(self,
                                    *,
                                    by: str | None = None) -> Any:
        """Each name's marginal contribution, contribution and share of the
        thematic model's expected risk at the last rebalance, with the
        market's and each theme's.

        ``by`` a grouping field of the names, such as ``"sector"``, adds
        them up by the group each name was in that day."""
        return self._get("thematic_risk_contributions", by=by)

    def theme_correlation(self,
                          *,
                          as_of: Day = None) -> Any:
        """The themes' correlations the thematic model implies at each
        rebalance, and the effective number of independent theme bets."""
        return self._get("theme_correlation", as_of=as_of)

    def thematic_forecast_check(self,
                                *,
                                against: str | None = None,
                                as_of: Day = None) -> Any:
        """Each rebalance's expected volatility and tracking error from the
        thematic model beside those measured until the next rebalance, and
        the measured over the expected."""
        return self._get("thematic_forecast_check", against=against, as_of=as_of)

    def thematic_bias_test(self,
                           *,
                           against: str | None = None) -> Any:
        """The spread of daily returns over the thematic model's forecast
        in force: 1 when the forecasts were right on average, above 1 when
        they ran low, below 1 when they ran high."""
        return self._get("thematic_bias_test", against=against)

    def concentration_by_risk(self,
                              *,
                              as_of: Day = None) -> Any:
        """Herfindahl of risk shares and effective number of risk sources;
        top names' share of risk."""
        return self._get("concentration_by_risk", as_of=as_of)

    def absorption_ratio(self) -> Any:
        """Share of the held names' total variance in the risk model's
        largest eigenvalues, one per independent factor, at the last
        rebalance."""
        return self._get("absorption_ratio")


    # -- macro model ----------------------------------------------------------

    def macro_risk(self,
                   *,
                   as_of: Day = None) -> Any:
        """From the macro model at each rebalance, the volatility and
        tracking error, each split into the market, the macro factors and
        specific."""
        return self._get("macro_risk", as_of=as_of)

    def macro_risk_contributions(self,
                                 *,
                                 by: str | None = None) -> Any:
        """Each name's marginal contribution, contribution and share of the
        macro model's expected risk at the last rebalance, with the
        market's and each macro factor's.

        ``by`` a grouping field of the names, such as ``"sector"``, adds
        them up by the group each name was in that day."""
        return self._get("macro_risk_contributions", by=by)

    def macro_correlation(self,
                          *,
                          as_of: Day = None) -> Any:
        """The macro factors' correlations the macro model implies at each
        rebalance, and the effective number of independent macro bets."""
        return self._get("macro_correlation", as_of=as_of)

    def macro_forecast_check(self,
                             *,
                             against: str | None = None,
                             as_of: Day = None) -> Any:
        """Each rebalance's expected volatility and tracking error from the
        macro model beside those measured until the next rebalance, and the
        measured over the expected."""
        return self._get("macro_forecast_check", against=against, as_of=as_of)

    def macro_bias_test(self,
                        *,
                        against: str | None = None) -> Any:
        """The spread of daily returns over the macro model's forecast in
        force: 1 when the forecasts were right on average, above 1 when they
        ran low, below 1 when they ran high."""
        return self._get("macro_bias_test", against=against)


__all__ = ["ModelRiskMethods"]
