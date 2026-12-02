# src/beacon/analysis/reports/catalogue/model_risk.py
"""
What the returns-based models' risk statistics share, the thematic model's
(`thematic`) and the macro model's (`macro_risk`): the expected risk at each
rebalance, each name's and each factor's contribution at the last, the
factors' correlations with the effective number of bets, and the forecast
check and bias statistic (`beacon.analysis.risk.regression_risk`).
"""
# BN-501: the thematic statistics' calculations (BN-500), made to read any
# returns-based model.
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ...risk.contributions import PORTFOLIOS
from ...risk.regression_risk import SPECIFIC, RegressionRisk
from ..context import Context
from ..statistics import TOO_SHORT, Summarised, Unavailable


def against(context: Context) -> str | None:
    """The tracked comparator, when the run kept its weights; else None."""
    tracked = context.tracked
    kept = tracked is not None and not context.run.tables.get(PORTFOLIOS[tracked],
                                                              pd.DataFrame()).empty

    return tracked if kept else None


@dataclass(frozen=True)
class ModelRisk:
    """One returns-based model's risk statistics' calculations.

    Attributes:
        model: Gives the run's model, or raises `Unavailable` when it has
            none.
        labels: Gives each factor's label, by code, for the summaries.
        key: What the context keeps the expected risk under.
        too_short: Why the statistics are unavailable when no rebalance has
            the model's window before it.
    """
    model: Callable[[Context], RegressionRisk]
    labels: Callable[[Context], dict[str, str]]
    key: str
    too_short: str

    def dates(self,
              found: RegressionRisk) -> list[pd.Timestamp]:
        """The rebalances with a model, or `Unavailable` when there is
        none."""
        dates = found.dates()

        if not dates:
            raise Unavailable(TOO_SHORT, self.too_short)

        return dates

    def risk(self,
             context: Context) -> Summarised:
        """The expected risk at each rebalance (`RegressionRisk.summary`),
        its summary giving each factor's label by its code."""
        found = self.model(context)
        self.dates(found)
        chosen = against(context)
        table = context.kept((self.key, chosen), lambda: found.summary(against=chosen))

        return Summarised(table, {"labels": self.labels(context)})

    def contributions(self,
                      context: Context) -> Summarised:
        """Each name's contribution at the last rebalance, against the
        tracked comparator when there is one; its summary gives the
        rebalance, the comparator, the volatility (or tracking error) and
        the market's, each factor's and the specific part's exposure,
        contribution and share."""
        found = self.model(context)
        day = self.dates(found)[-1]
        chosen = against(context)
        factors = found.factor_contributions(day, against=chosen)
        total = float(factors["contribution"].sum())
        parts = factors.drop(SPECIFIC)
        summary: dict[str, Any] = {
            "date": day, "against": chosen,
            "tracking_error" if chosen else "volatility": total,
            "factors": {factor: row.to_dict() for factor, row in parts.iterrows()},
            "specific": factors.loc[SPECIFIC, ["contribution", "share"]].to_dict(),
            "labels": self.labels(context)}

        return Summarised(found.contributions(day, against=chosen), summary)

    def group_contributions(self,
                            context: Context,
                            field: str) -> pd.DataFrame:
        """The contributions at the last rebalance added up by *field*."""
        found = self.model(context)
        day = self.dates(found)[-1]
        table = found.group_contributions(day, field, against=against(context))

        if table.index.isin(["Unknown"]).all():
            raise ValueError(f"The run's names were not kept with a {field} field.")

        return table

    def correlation(self,
                    context: Context) -> Summarised:
        """The factors' correlations and the effective number of bets at
        each rebalance, its summary giving each factor's label by its
        code."""
        found = self.model(context)
        self.dates(found)

        return Summarised(found.correlations(against=against(context)),
                          {"labels": self.labels(context)})

    def forecast_check(self,
                       context: Context) -> pd.DataFrame:
        """Each rebalance's expected volatility, and tracking error against
        the tracked comparator, beside those measured until the next
        rebalance (`RegressionRisk.forecast_check`)."""
        found = self.model(context)
        self.dates(found)

        return found.forecast_check(against=against(context))

    def bias_test(self,
                  context: Context) -> dict[str, float | None]:
        """The bias statistic of the expected volatility, and of the
        tracking error against the tracked comparator
        (`RegressionRisk.bias_statistics`)."""
        found = self.model(context)
        self.dates(found)

        return found.bias_statistics(against=against(context))


__all__ = ["ModelRisk", "against"]
