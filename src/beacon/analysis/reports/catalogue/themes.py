# src/beacon/analysis/reports/catalogue/themes.py
"""
The theme box statistics: where each name the run holds sits by size and
theme, and by style and theme, each portfolio's weight in the nine cells of
each box, and each portfolio's centre (`beacon.analysis.performance.themes`),
on the fund's last day.
"""
# BN-489.
from typing import Any

import pandas as pd

from ....data.base import as_of_position
from ...panels import THEMES
from ...performance import themes
from ...performance.portfolio import FUND, PORTFOLIOS
from ...snapshots import IDENTIFIER
from ..context import Context
from ..statistics import (
    NO_THEMES,
    PORTFOLIO,
    RUN_PREDATES,
    TABLE,
    Column,
    StatisticSpec,
    Summarised,
    Unavailable,
)
from .build import memo
from .style import (
    BOOK_COLUMNS,
    HOLDINGS,
    SIZE_LABELS,
    STYLE_LABELS,
    STYLE_SETTINGS,
    placed,
)

THEME_SETTINGS = ("theme.themes", "theme.mixed_from", "theme.thematic_from")
# The theme box reads the size bands alone; the style and theme box the
# style's settings too.
SIZE_SETTINGS = ("style.large_from", "style.mid_from", "style.top", "style.bottom")

THEME_LABELS = {"core": "Core", "mixed": "Mixed", "thematic": "Thematic"}
PORTFOLIO_LABELS = {FUND: "Fund", "index": "Index", "benchmark": "Benchmark"}
THEME_COLUMN = Column("theme", "Theme", labels=THEME_LABELS)


def _columns(down: str,
             label: str,
             labels: dict[str, str]) -> tuple[tuple[Column, ...], ...]:
    """A box's positions, cells and classification columns, *down* (size or
    style) by theme."""
    positions = (Column("name", "Name"), Column(down, f"{label} position"),
                 Column("theme", "Theme position"), *BOOK_COLUMNS)
    box = (Column(down, label, labels=labels), THEME_COLUMN, *BOOK_COLUMNS)
    classification = (Column("portfolio", "Portfolio", labels=PORTFOLIO_LABELS),
                      Column(down, label, labels=labels), THEME_COLUMN,
                      Column(f"{down}_centre", f"{label} centre"),
                      Column("theme_centre", "Theme centre"))

    return positions, box, classification


def _placed(context: Context) -> tuple[pd.DataFrame, dict[str, float], dict[str, float | None]]:
    """The names placed on the fund's last day, each portfolio's theme place
    and each portfolio's coverage, worked out once for the six statistics."""
    found: tuple[pd.DataFrame, dict[str, float], dict[str, float | None]] = memo(
        context, "theme_positions", lambda: _work_out(context))

    return found


def _work_out(context: Context) -> tuple[pd.DataFrame, dict[str, float],
                                         dict[str, float | None]]:
    kept = context.run.tables.get(THEMES)

    if kept is None:
        raise Unavailable(RUN_PREDATES)

    settings = context.options.theme

    if not set(settings.codes) & {str(column) for column in kept.columns}:
        raise Unavailable(NO_THEMES)

    positions, covered = placed(context)
    fund = context.portfolio.weights(FUND)

    if fund is None or fund.empty:
        raise Unavailable(RUN_PREDATES)

    snapshot = _snapshot(kept, fund.index[-1])
    found, scores = themes.place_themes(positions, snapshot, settings)
    places = themes.portfolio_places(found, scores, tuple(PORTFOLIOS), settings)

    return found, places, covered


def _snapshot(kept: pd.DataFrame,
              last: pd.Timestamp) -> pd.DataFrame:
    """Each name's theme scores in force on *last*, a row a name; none when
    the run kept no name's."""
    if kept.empty:
        return pd.DataFrame(index=pd.Index([], dtype=object))

    dates = pd.DatetimeIndex(kept.index.unique()).sort_values()
    taken = dates[as_of_position(dates, last) or 0]
    snapshot = kept.loc[[taken]].set_index(IDENTIFIER)
    snapshot.index = snapshot.index.astype(str)

    return snapshot


def _positions(down: str) -> Any:
    def read(context: Context) -> pd.DataFrame:
        found = _placed(context)[0]

        return found[["name", down, "theme", *PORTFOLIOS]].reset_index(drop=True)

    return read


def _box(down: str) -> Any:
    box = themes.theme_box if down == themes.SIZE else themes.style_theme_box

    def read(context: Context) -> Summarised:
        found, _, covered = _placed(context)

        return Summarised(box(found, tuple(PORTFOLIOS)), {"coverage": covered})

    return read


def _classification(down: str) -> Any:
    classify = (themes.theme_classification if down == themes.SIZE
                else themes.style_theme_classification)

    def read(context: Context) -> pd.DataFrame:
        found, places, _ = _placed(context)

        return classify(found, places, tuple(PORTFOLIOS))

    return read


def statistics() -> list[StatisticSpec]:
    """The theme box statistics, in order."""
    def table(id_: str,
              label: str,
              description: str,
              read: Any,
              settings: tuple[str, ...],
              columns: tuple[Column, ...]) -> StatisticSpec:
        return StatisticSpec(id_, label, HOLDINGS, TABLE, PORTFOLIO, description, read,
                             unit="fraction", settings=settings, columns=columns)

    size = _columns(themes.SIZE, "Size", SIZE_LABELS)
    style = _columns(themes.STYLE, "Style", STYLE_LABELS)
    by_size = SIZE_SETTINGS + THEME_SETTINGS
    by_style = STYLE_SETTINGS + THEME_SETTINGS
    centre = ("Its theme centre is its place from its own scores, each theme's weighted "
              "average score, not the average of its names' places.")

    return [
        table("theme_positions", "Theme positions", "Where each name held sits by size and "
              "theme, from 0 to 3 on each, with each portfolio's weight in it.",
              _positions(themes.SIZE), by_size, size[0]),
        table("theme_box", "Theme box", "Each portfolio's weight in each of the nine size "
              "and theme cells.", _box(themes.SIZE), by_size, size[1]),
        table("theme_classification", "Theme classification", "The size and theme each "
              f"portfolio is centred on, such as large mixed. {centre}",
              _classification(themes.SIZE), by_size, size[2]),
        table("style_theme_positions", "Style and theme positions", "Where each name held "
              "sits by style and theme, from 0 to 3 on each, with each portfolio's weight in "
              "it.", _positions(themes.STYLE), by_style, style[0]),
        table("style_theme_box", "Style and theme box", "Each portfolio's weight in each of "
              "the nine style and theme cells.", _box(themes.STYLE), by_style, style[1]),
        table("style_theme_classification", "Style and theme classification", "The style "
              f"and theme each portfolio is centred on, such as growth thematic. {centre}",
              _classification(themes.STYLE), by_style, style[2]),
    ]
