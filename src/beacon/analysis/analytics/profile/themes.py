# src/beacon/analysis/analytics/profile/themes.py
"""A name's profile's themes: its score on each theme, and its returns' betas
to the market and the themes, at each rebalance."""
# BN-490 (Karan, 2026-11-29/30): beside its factor exposures and betas; the
# betas are fitted on the market and the themes alone, with no style factors.
import pandas as pd

from ....catalogue import FRACTION
from ...performance.themes import ThemeSettings, scores_on, theme_scores
from ...reports.statistics import TOO_SHORT, Unavailable
from .columns import LABELS_ATTR, UNITS_ATTR
from .factors import factor_betas

EXPOSURE = "exposure/"


def theme_exposures(name: str,
                    kept: pd.DataFrame,
                    settings: ThemeSettings,
                    rebalances: list[pd.Timestamp]) -> pd.DataFrame:
    """At each of *rebalances*: *name*'s score on each theme in *kept* (the
    run's ``themes`` table), ``exposure/<theme>`` by the theme's code, 0
    where it had none.

    Raises:
        Unavailable: If there is no rebalance.
    """
    if not rebalances:
        raise Unavailable(TOO_SHORT)

    rows = {day: theme_scores(scores_on(kept, day), [name], settings.codes).iloc[0]
            for day in rebalances}
    found = pd.DataFrame.from_dict(rows, orient="index", columns=list(settings.codes))
    found.columns = pd.Index([EXPOSURE + code for code in settings.codes], dtype=object)
    found.attrs = {UNITS_ATTR: dict.fromkeys(found.columns, FRACTION),
                   LABELS_ATTR: settings.labels}

    return found.rename_axis("DATE")


def theme_betas(name: str,
                name_returns: pd.Series,
                theme_returns: pd.DataFrame,
                settings: ThemeSettings,
                rebalances: list[pd.Timestamp],
                window: int,
                risk_free_rate: float,
                periods_per_year: int) -> pd.DataFrame:
    """At each of *rebalances*: *name*'s daily returns over the risk-free
    rate regressed on the market's return and each theme's (less the
    market's) over the *window* days to it, as `factor_betas` fits them, each
    theme by its code.

    Raises:
        Unavailable: If no rebalance has *window* days before it.
    """
    found = factor_betas(name, name_returns, theme_returns, rebalances, window,
                         risk_free_rate, periods_per_year)
    found.attrs[LABELS_ATTR] = settings.labels

    return found
