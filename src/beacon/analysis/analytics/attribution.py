# src/beacon/analysis/analytics/attribution.py
"""
A run's attribution analytics: what the return and the active return came
from: names, groups, currencies, factors and the implementation.

    attribution = result.analytics.portfolio.attribution
    attribution.contribution()
    attribution.active_attribution()
    attribution.beta_attribution(of="active")
"""
# BN-443 (Karan, 2026-11-24): each method is its catalogue statistic, worked
# out as the run's analysis works it out.
from typing import Any

from ..reports.context import FUND
from .category import Category, Day


class AttributionCategory(Category):
    """A run's attribution analytics: what the return and the active return
    came from: names, groups, currencies, factors and the implementation.
    Each method is a statistic, named by its id; its keywords pick the form
    it is given in (`beacon.analysis.analytics.forms`)."""

    name = "attribution"
    statistics = ("contribution", "active_attribution", "brinson", "beta_attribution",
                  "factor_beta_attribution", "theme_beta_attribution", "macro_beta_attribution",
                  "currency_attribution", "factor_attribution", "implementation_breakdown")

    # -- attribution ----------------------------------------------------------

    def contribution(self,
                     *,
                     start: Day = None,
                     end: Day = None) -> Any:
        """Each name's and group's contribution to the return, Carino-
        linked."""
        return self._get("contribution", start=start, end=end)

    def active_attribution(self,
                           *,
                           start: Day = None,
                           end: Day = None) -> Any:
        """Each name's and group's contribution to the return over the
        tracked comparator, from its active weight."""
        return self._get("active_attribution", start=start, end=end)

    def brinson(self,
                *,
                start: Day = None,
                end: Day = None,
                by: str | None = None) -> Any:
        """Allocation, selection and interaction by group, cash its own
        group, and each group's selection and interaction by name, linked
        over the run.

        ``by="month"``, ``"quarter"`` or ``"year"`` gives the effects over
        each period, linked within it, a row a period."""
        return self._get("brinson", start=start, end=end, by=by)

    def beta_attribution(self,
                         *,
                         of: str = FUND,
                         start: Day = None,
                         end: Day = None) -> Any:
        """The fund's beta to the tracked comparator by name and group:
        measured over the window, adding up to the fund's beta, and forecast
        from the risk model at the window's last rebalance.

        ``of="active"`` gives the active columns, which add up to the
        fund's beta less 1, and ``of="all"`` both."""
        return self._get("beta_attribution", of=of, start=start, end=end)

    def factor_beta_attribution(self,
                                *,
                                of: str = FUND,
                                start: Day = None,
                                end: Day = None) -> Any:
        """The fund's betas to the market and the style factors by name and
        group: measured over the window, adding up to its factor betas, and
        forecast from the names' exposures at the window's last rebalance.
        ``of="active"`` gives the active columns."""
        return self._get("factor_beta_attribution", of=of, start=start, end=end)

    def theme_beta_attribution(self,
                               *,
                               of: str = FUND,
                               start: Day = None,
                               end: Day = None) -> Any:
        """The fund's betas to the market and the themes by name and group:
        measured over the window, adding up to its theme betas, and forecast
        from the names' theme scores at the window's last rebalance.
        ``of="active"`` gives the active columns."""
        return self._get("theme_beta_attribution", of=of, start=start, end=end)

    def macro_beta_attribution(self,
                               *,
                               of: str = FUND,
                               start: Day = None,
                               end: Day = None) -> Any:
        """The fund's betas to the market and the macro factors by name and
        group, on weekly returns over the weeks ending in the window:
        measured, adding up to its macro betas, and forecast from the names'
        shrunk macro betas at the window's last rebalance. ``of="active"``
        gives the active columns."""
        return self._get("macro_beta_attribution", of=of, start=start, end=end)

    def currency_attribution(self,
                             *,
                             start: Day = None,
                             end: Day = None) -> Any:
        """Local return, currency effect and cross term, by currency."""
        return self._get("currency_attribution", start=start, end=end)

    def factor_attribution(self,
                           *,
                           start: Day = None,
                           end: Day = None) -> Any:
        """The return explained by factor exposures, holdings-based and
        returns-based."""
        return self._get("factor_attribution", start=start, end=end)

    def implementation_breakdown(self,
                                 *,
                                 start: Day = None,
                                 end: Day = None) -> Any:
        """The tracking difference split into cap and screens, drift, cash
        drag, equitisation, each cost, fees, withholding, creation fees and
        dividend treatment."""
        return self._get("implementation_breakdown", start=start, end=end)
