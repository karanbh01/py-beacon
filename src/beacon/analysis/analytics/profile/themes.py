# src/beacon/analysis/analytics/profile/themes.py
"""A name's profile's themes: its score on each theme, its returns' betas to
the market and the themes, and its place in the theme boxes, at each
rebalance."""
# BN-490 (Karan, 2026-11-29/30): beside its factor exposures and betas; the
# betas are fitted on the market and the themes alone, with no style factors.
# BN-491: its place in the theme box and the style and theme box, beside its
# place in the style box.
import numpy as np
import pandas as pd

from ....catalogue import FRACTION
from ...performance.style import cells
from ...performance.themes import (
    THEME,
    THEMES,
    ThemeSettings,
    scores_on,
    theme_lengths,
    theme_places,
    theme_scores,
)
from ...reports.statistics import TOO_SHORT, Unavailable
from ...risk.shrinkage import SectorTargets
from .characteristics import moved
from .columns import LABELS_ATTR, UNITS_ATTR
from .factors import factor_betas

EXPOSURE = "exposure/"
THEME_POSITION = "theme_position"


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
                periods_per_year: int,
                peers: SectorTargets | None = None) -> pd.DataFrame:
    """At each of *rebalances*: *name*'s daily returns over the risk-free
    rate regressed on the market's return and each theme's (less the
    market's) over the *window* days to it, as `factor_betas` fits them, each
    theme by its code, and with *peers* shrunk toward its sector's as it
    shrinks them.

    Raises:
        Unavailable: If no rebalance has *window* days before it.
    """
    found = factor_betas(name, name_returns, theme_returns, rebalances, window,
                         risk_free_rate, periods_per_year, peers)
    found.attrs[LABELS_ATTR] = settings.labels

    return found


def theme_positions(name: str,
                    style: pd.DataFrame,
                    kept: pd.DataFrame,
                    settings: ThemeSettings,
                    down: str) -> pd.DataFrame:
    """At each rebalance of *style* (*name*'s place in the style box, as the
    profile's ``style`` part gives it): where it sat in the box of *down*
    (``size`` or ``style``) by theme, by position from 0 to 3 on each axis
    (``<down>_position``, ``theme_position``) and by cell (*down*, and
    ``theme``: core, mixed or thematic), and whether its cell differs from
    the one before (``moved``); blank where the style box did not place it.

    Its theme place is the length of its scores that day in *kept* (the
    run's ``themes`` table), capped at 1, through the *settings*' cuts; a
    name with no row scores 0, so is core.
    """
    lengths = pd.Series([theme_lengths(theme_scores(scores_on(kept, day), [name],
                                                    settings.codes)).iloc[0]
                         for day in style.index], index=style.index, dtype=float)
    places = theme_places(lengths, settings).where(style[down].notna())
    known = places.dropna()
    cell = dict(zip(known.index, np.array(THEMES, dtype=object)[cells(known)], strict=True))
    theme = pd.Series([cell.get(day) for day in style.index], index=style.index, dtype=object)

    position = f"{down}_position"
    found = pd.DataFrame({position: style[position], THEME_POSITION: places,
                          down: style[down], THEME: theme}, index=style.index)
    found["moved"] = moved(found[down], found[THEME])

    return found.rename_axis("DATE")
