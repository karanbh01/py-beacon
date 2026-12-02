# src/beacon/analysis/performance/themes.py
"""
A theme box: where each name a run holds sits by size (large, mid, small)
and by theme (core, mixed, thematic), and where each portfolio sits; and a
style and theme box, by style (value, blend, growth) and theme.

    positions = style_positions(snapshot, weights, style_settings)
    placed, scores = place_themes(positions, themes, settings)
    places = portfolio_places(placed, scores, portfolios, settings)
    theme_box(placed, portfolios)                     # the weight in each of the nine cells
    theme_classification(placed, places, portfolios)  # each portfolio's centre: "Large mixed"

Themes sit beside the risk model, never inside it.

## Scores

Each name has a score on each theme, the share of its business in it, from
0 to 1, from the ``themes`` features dataset: a field a theme. A score
outside 0 to 1 is held at the nearer end. A name with no score on a theme
scores 0 on it, so a name with none at all is core.

## Places

A name's size place is the style box's (`beacon.analysis.performance.style`).
Its theme place comes from the length of its scores, the square root of the
sum of their squares, capped at 1, and runs from 0 to 3, linear within each
band: a length of 0 to 0.15 is 0 to 1 (core), 0.15 to 0.5 is 1 to 2 (mixed),
and 0.5 to 1 is 2 to 3 (thematic). A cell is the floor of a place, so a name
exactly on 0.15 is mixed. A pure play, a score of 1 on one theme, is at 3.

## A portfolio's place

**A portfolio's theme place comes from its own scores**: each theme's
weighted average score over its names, then the length of those and the
same bands. It is not the weighted average of its names' places: a
portfolio of four pure plays, one on each of four themes, scores a quarter on
each, a length of 0.5 and a place of 2, though each name is at 3. Its size
and style centres are the weighted means of its names' places, as in the
style box, and its weights are rescaled over the names placed.

## Exposures

A portfolio's exposure to a theme at a rebalance is its weighted average
score on it, its weights at the close that day times its names' scores, cash
adding nothing (`portfolio_scores`). Each theme's daily return, and so a
name's beta to it, is in `beacon.analysis.risk.theme_returns`.
"""
# BN-489, agreed with Karan on 2026-11-29/30 for beacon-ui's theme box
# (Drilldown and Summary). Theme returns, betas and a name's profile parts
# follow in BN-490 and BN-491.
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ...data.base import as_of_position
from .style import SIZES, STYLES, cells, placed_shares

THEMES = ("core", "mixed", "thematic")

# The themes names are placed by, by default: each code, the field of the
# themes dataset, and its label.
DEFAULT_THEMES = (("ai", "AI"), ("clean_energy", "Clean energy"), ("space", "Space"),
                  ("biotechnology", "Biotechnology"))

# The lengths mixed and thematic start at.
MIXED_FROM, THEMATIC_FROM = 0.15, 0.5

# The sessions over which a session's weight in the thematic model's risk
# forecast halves: half a year.
HALF_LIFE = 126

# The names a theme's daily return is measured on (BN-490): the index's, the
# factor model's universe, or every name the data scores on a theme.
INDEX_BASKET, SCORED_BASKET = "index", "scored"
BASKETS = (INDEX_BASKET, SCORED_BASKET)

IDENTIFIER = "IDENTIFIER"

# The places a box can run down: size or style.
SIZE, STYLE, THEME = "size", "style", "theme"
DOWN = {SIZE: SIZES, STYLE: STYLES}


@dataclass(frozen=True)
class ThemeSettings:
    """How names are placed in the theme box.

    Attributes:
        themes: Each theme, as its code (its field in the ``themes``
            features dataset) and its label. A theme may also be given as
            its code alone, or as a mapping with ``code`` and ``label``.
        mixed_from: The length of a name's scores mixed starts at.
        thematic_from: The length thematic starts at.
        basket: The names each theme's daily return is measured on:
            ``index``, the index's names, or ``scored``, every name the data
            scores on one of the themes.
        half_life: The sessions over which a session's weight in the
            thematic model's risk forecast halves, so recent returns count
            more (`beacon.analysis.risk.thematic_risk`); every session in
            its window the same when None.

    Raises:
        ValueError: If there are no themes, a theme has no code, two share
            one, the cuts are not 0 < *mixed_from* < *thematic_from* < 1,
            the basket is neither, or the half-life is not a whole number of
            at least 1.
    """
    themes: tuple[tuple[str, str], ...] = DEFAULT_THEMES
    mixed_from: float = MIXED_FROM
    thematic_from: float = THEMATIC_FROM
    basket: str = INDEX_BASKET
    # BN-500 (Karan, 2026-12-01): the thematic model weights recent returns
    # more by default, unlike the factor risk model.
    half_life: int | None = HALF_LIFE

    def __post_init__(self) -> None:
        listed = (self.themes,) if isinstance(self.themes, str) else self.themes
        themes = tuple(_theme(given) for given in listed)
        codes = [code for code, _ in themes]

        if not themes:
            raise ValueError("At least one theme is needed.")

        if len(set(codes)) < len(codes):
            raise ValueError(f"Each theme is listed once: {', '.join(codes)}.")

        if not 0.0 < self.mixed_from < self.thematic_from < 1.0:
            raise ValueError("The cuts must rise between 0 and 1: mixed from "
                             f"{self.mixed_from}, thematic from {self.thematic_from}.")

        if self.basket not in BASKETS:
            raise ValueError(f"The basket is {' or '.join(BASKETS)}, not {self.basket!r}.")

        if self.half_life is not None and (self.half_life != int(self.half_life)
                                           or self.half_life < 1):
            raise ValueError(f"half_life is a whole number of sessions, at least 1, "
                             f"got {self.half_life!r}.")

        if self.half_life is not None:
            object.__setattr__(self, "half_life", int(self.half_life))

        object.__setattr__(self, "themes", themes)

    @property
    def codes(self) -> tuple[str, ...]:
        """Each theme's code, in order."""
        return tuple(code for code, _ in self.themes)

    @property
    def labels(self) -> dict[str, str]:
        """Each theme's label, by its code."""
        return dict(self.themes)


def theme_places(lengths: pd.Series,
                 settings: ThemeSettings) -> pd.Series:
    """Each theme place, from 0 to 3, from the length of a set of scores:
    linear within each band, from 0 to *mixed_from*, to *thematic_from* and
    to 1, and 3 past 1."""
    edges = [0.0, settings.mixed_from, settings.thematic_from, 1.0]
    found = np.interp(lengths.to_numpy(dtype=float), edges, [0.0, 1.0, 2.0, 3.0])

    return pd.Series(found, index=lengths.index, dtype=float)


def theme_lengths(scores: pd.DataFrame) -> pd.Series:
    """The length of each row of *scores*, the square root of the sum of its
    squares, capped at 1."""
    return np.sqrt((scores.astype(float) ** 2).sum(axis=1)).clip(upper=1.0)


def theme_scores(snapshot: pd.DataFrame,
                 names: Sequence[str],
                 codes: Sequence[str]) -> pd.DataFrame:
    """Each name's score on each theme, a row a name and a column a theme,
    from *snapshot* (a row a name, by identifier, a column a theme): held
    between 0 and 1, and 0 where a name has none."""
    found = snapshot.reindex(index=list(names), columns=list(codes)).astype(float)

    return found.fillna(0.0).clip(0.0, 1.0)


def scores_on(kept: pd.DataFrame,
              day: pd.Timestamp) -> pd.DataFrame:
    """The scores a run kept (its ``themes`` table) for *day*, a row a name
    by identifier; none for a day it kept no name's."""
    rows = kept.loc[kept.index == day]
    snapshot = rows.set_index(IDENTIFIER)
    snapshot.index = snapshot.index.astype(str)

    return snapshot


def portfolio_scores(kept: pd.DataFrame,
                     weights: pd.DataFrame,
                     dates: Sequence[pd.Timestamp],
                     codes: Sequence[str]) -> pd.DataFrame:
    """A portfolio's weighted average score on each theme at each of
    *dates*: its weights at the close that day (*weights*, a row a day and a
    column a name) times its names' scores that day (*kept*, a run's
    ``themes`` table). A name with no row scores 0 and cash adds nothing.

    Returns:
        pd.DataFrame: A row a date the portfolio has weights on, a column a
        theme, by code.
    """
    # BN-490: as a portfolio's factor exposures are its weights times its
    # names' exposures.
    weights = weights.sort_index().fillna(0.0)
    rows = {}

    for day in dates:
        on = as_of_position(weights.index, day)

        if on is None:
            continue

        held = weights.iloc[on]
        held.index = held.index.astype(str)
        scores = theme_scores(scores_on(kept, day), held.index.tolist(), codes)
        rows[pd.Timestamp(day)] = scores.T @ held

    return pd.DataFrame.from_dict(rows, orient="index", columns=list(codes), dtype=float)


def place_themes(positions: pd.DataFrame,
                 snapshot: pd.DataFrame,
                 settings: ThemeSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The names of a style box, each given its theme place.

    Args:
        positions: The names placed in the style box, as
            `beacon.analysis.performance.style.style_positions` gives them.
        snapshot: Each name's theme scores on the day (a row a name, by
            identifier, a column a theme).
        settings: The themes and the cuts.

    Returns:
        tuple: *positions* with a ``theme`` column after ``style``, and each
        of its names' scores (a row a name, in the same order, a column a
        theme).
    """
    scores = theme_scores(snapshot, positions["name"].astype(str).tolist(), settings.codes)
    placed = positions.copy()
    placed.insert(placed.columns.get_loc(STYLE) + 1, THEME,
                  theme_places(theme_lengths(scores), settings).to_numpy())

    return placed, scores


def portfolio_places(placed: pd.DataFrame,
                     scores: pd.DataFrame,
                     portfolios: Sequence[str],
                     settings: ThemeSettings) -> dict[str, float]:
    """Each portfolio's theme place, from its own scores: each theme's
    average score over its placed names, by its weights rescaled over them,
    then the length and the bands. A portfolio that holds none of the names
    has none."""
    found = {}

    for portfolio in portfolios:
        shares = placed_shares(placed, portfolio)

        if shares is None:
            continue

        own = pd.DataFrame([shares @ scores.to_numpy(dtype=float)], columns=scores.columns)
        found[portfolio] = float(theme_places(theme_lengths(own), settings).iloc[0])

    return found


def theme_box(placed: pd.DataFrame,
              portfolios: tuple[str, ...]) -> pd.DataFrame:
    """Each portfolio's weight in each of the nine size and theme cells, over
    its placed names: a row a cell, ``size`` and ``theme``, then a column a
    portfolio, each summing to 1 (blank for a portfolio that holds none)."""
    return _box(placed, portfolios, SIZE)


def style_theme_box(placed: pd.DataFrame,
                    portfolios: tuple[str, ...]) -> pd.DataFrame:
    """Each portfolio's weight in each of the nine style and theme cells, as
    `theme_box` gives the size and theme cells: ``style`` and ``theme``, then
    a column a portfolio."""
    return _box(placed, portfolios, STYLE)


def theme_classification(placed: pd.DataFrame,
                         places: Mapping[str, float],
                         portfolios: tuple[str, ...]) -> pd.DataFrame:
    """Each portfolio's centre and the cell it is in: a row a portfolio that
    holds names, ``portfolio``, ``size``, ``theme``, ``size_centre`` (the
    weighted mean of its names' size places) and ``theme_centre`` (its theme
    place from its own scores, *places*)."""
    return _classification(placed, places, portfolios, SIZE)


def style_theme_classification(placed: pd.DataFrame,
                               places: Mapping[str, float],
                               portfolios: tuple[str, ...]) -> pd.DataFrame:
    """Each portfolio's style and theme centre, as `theme_classification`
    gives its size and theme centre: ``portfolio``, ``style``, ``theme``,
    ``style_centre`` and ``theme_centre``."""
    return _classification(placed, places, portfolios, STYLE)


def _box(placed: pd.DataFrame,
         portfolios: tuple[str, ...],
         down: str) -> pd.DataFrame:
    """Each portfolio's weight in each cell, *down* (size or style) by
    theme."""
    rows = DOWN[down]
    box = pd.DataFrame([(row, theme) for row in rows for theme in THEMES], columns=[down, THEME])
    row_cells = np.array(rows, dtype=object)[cells(placed[down])]
    theme_cells = np.array(THEMES, dtype=object)[cells(placed[THEME])]

    for portfolio in portfolios:
        shares = placed_shares(placed, portfolio)

        if shares is None:
            box[portfolio] = None
            continue

        found = pd.Series(shares).groupby([row_cells, theme_cells]).sum()
        box[portfolio] = [float(found.get((row, theme), 0.0))
                          for row, theme in zip(box[down], box[THEME], strict=True)]

    return box


def _classification(placed: pd.DataFrame,
                    places: Mapping[str, float],
                    portfolios: tuple[str, ...],
                    down: str) -> pd.DataFrame:
    """Each portfolio's *down* (size or style) and theme centres, and the
    cell they are in."""
    centre_of = f"{down}_centre"
    rows = []

    for portfolio in portfolios:
        shares = placed_shares(placed, portfolio)

        if shares is None or portfolio not in places:
            continue

        centre = float(np.dot(shares, placed[down].to_numpy(dtype=float)))
        theme = places[portfolio]
        rows.append({"portfolio": portfolio, down: DOWN[down][_cell(centre)],
                     THEME: THEMES[_cell(theme)], centre_of: centre, "theme_centre": theme})

    return pd.DataFrame(rows, columns=["portfolio", down, THEME, centre_of, "theme_centre"])


def _cell(place: float) -> int:
    """A place's cell, 0 to 2, as the style box takes it."""
    return int(cells(pd.Series([place]))[0])


def _theme(given: Any) -> tuple[str, str]:
    """A theme as its code and label, from its code alone, a mapping with
    ``code`` and ``label``, or a pair."""
    labels = dict(DEFAULT_THEMES)

    if isinstance(given, str):
        code, label = given, labels.get(given, given)
    elif isinstance(given, Mapping):
        code = str(given.get("code") or "")
        label = str(given.get("label") or labels.get(code, code))
    elif isinstance(given, Sequence) and len(given) == 2:
        code, label = str(given[0]), str(given[1])
    else:
        raise ValueError(f"A theme is a code and a label, not {given!r}.")

    if not code.strip():
        raise ValueError("Each theme needs a code.")

    return code, label


__all__ = ["BASKETS", "DEFAULT_THEMES", "THEMES", "ThemeSettings", "place_themes",
           "portfolio_places", "portfolio_scores", "scores_on", "style_theme_box",
           "style_theme_classification", "theme_box", "theme_classification", "theme_lengths",
           "theme_places", "theme_scores"]
