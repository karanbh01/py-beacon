# src/beacon/analysis/risk/macro_settings.py
"""
The macro model's settings: each macro factor, the market-data series it is
read from and how it is measured, the weeks a name's betas are fitted over,
and the half-life of the risk forecast's weights.

    settings = MacroSettings()                        # the seven factors
    settings = MacroSettings(factors={"oil": ("BRENT", "return")}, weeks=52)

A factor is measured as one of three:

- ``change``: the daily change in its series' close, in the series' own
  units, so a yield quoted in percent changes in percentage points;
- ``spread_change``: the daily change in its first series' close less its
  second's, such as the 10-year yield less the 2-year;
- ``return``: its series' daily return, the close over the close before.
"""
# BN-499, agreed with Karan on 2026-12-01: the factors, their series and
# measures, weekly returns over two years.
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

CHANGE, SPREAD_CHANGE, RETURN = "change", "spread_change", "return"
MEASURES = (CHANGE, SPREAD_CHANGE, RETURN)

# A factor: its name, the identifiers of the series it is read from, and how
# it is measured.
MacroFactor = tuple[str, tuple[str, ...], str]

DEFAULT_FACTORS: tuple[MacroFactor, ...] = (
    ("rates", ("US10Y",), CHANGE), ("curve", ("US10Y", "US2Y"), SPREAD_CHANGE),
    ("inflation", ("US10YBE",), CHANGE), ("credit", ("USHYOAS",), CHANGE),
    ("oil", ("WTI",), RETURN), ("dollar", ("USDTWI",), RETURN), ("gold", ("XAUUSD",), RETURN))

# Two years of weeks, as the weekly risk model's window.
WEEKS = 104
# The fewest weeks a name's betas may be fitted over.
FEWEST_WEEKS = 20

# Names a factor may not take: the market's and the intercept's.
RESERVED = ("market", "alpha")


@dataclass(frozen=True)
class MacroSettings:
    """The macro model's factors and window.

    Attributes:
        factors: Each factor, by name, as the identifiers of the market-data
            series it is read from and its measure: ``change``,
            ``spread_change`` (two identifiers, the first less the second)
            or ``return``. Given as a mapping of name to
            ``(identifiers, measure)`` or to a mapping with ``identifiers``
            and ``measure``, or as ``(name, identifiers, measure)``
            triples; an identifier alone stands for one.
        weeks: The weeks of returns before each rebalance a name's betas
            are fitted over, and the risk forecast estimated on.
        half_life: The weeks over which a week's weight in the risk
            forecast halves, so recent returns count more
            (`beacon.analysis.risk.macro_risk`); every week in its window
            the same when None.

    Raises:
        ValueError: If there are no factors, a name is empty, repeated, or
            ``market`` or ``alpha``, a measure is unknown, a factor has the
            wrong number of identifiers for its measure, *weeks* is not a
            whole number of at least 20, or the half-life is not a whole
            number of at least 1.
    """
    factors: tuple[MacroFactor, ...] = DEFAULT_FACTORS
    weeks: int = WEEKS
    # BN-501: equal weights unless set, as the factor risk model's.
    half_life: int | None = None

    def __post_init__(self) -> None:
        factors = tuple(_factors(self.factors))
        names = [name for name, _, _ in factors]

        if not factors:
            raise ValueError("At least one macro factor is needed.")

        if len(set(names)) < len(names):
            raise ValueError(f"Each macro factor is listed once: {', '.join(names)}.")

        if self.weeks != int(self.weeks) or self.weeks < FEWEST_WEEKS:
            raise ValueError(f"weeks is a whole number of weeks, at least {FEWEST_WEEKS}, "
                             f"got {self.weeks!r}.")

        if self.half_life is not None and (self.half_life != int(self.half_life)
                                           or self.half_life < 1):
            raise ValueError(f"half_life is a whole number of weeks, at least 1, "
                             f"got {self.half_life!r}.")

        if self.half_life is not None:
            object.__setattr__(self, "half_life", int(self.half_life))

        object.__setattr__(self, "factors", factors)
        object.__setattr__(self, "weeks", int(self.weeks))

    @property
    def names(self) -> tuple[str, ...]:
        """Each factor's name, in order."""
        return tuple(name for name, _, _ in self.factors)

    @property
    def labels(self) -> dict[str, str]:
        """Each factor's label, by name: ``rates`` as ``Rates``."""
        return {name: _titled(name) for name in self.names}

    @property
    def series(self) -> dict[str, tuple[tuple[str, ...], str]]:
        """Each factor's identifiers and measure, by name."""
        return {name: (identifiers, measure) for name, identifiers, measure in self.factors}

    def fingerprint(self) -> str:
        """A key for the series these settings measure: each factor's name,
        identifiers and measure, in order."""
        text = json.dumps([[name, list(identifiers), measure]
                           for name, identifiers, measure in self.factors])

        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _factors(given: Any) -> list[MacroFactor]:
    """The factors as triples, from a mapping of name to its series or a
    sequence of triples or mappings."""
    if isinstance(given, Mapping):
        return [_factor(name, *_parts(value)) for name, value in given.items()]

    found = []

    for item in given:
        if isinstance(item, Mapping):
            found.append(_factor(item.get("name"), item.get("identifiers"), item.get("measure")))
        elif isinstance(item, Sequence) and not isinstance(item, str) and len(item) == 3:
            found.append(_factor(*item))
        else:
            raise ValueError(f"A macro factor is a name, its identifiers and a measure, not "
                             f"{item!r}.")

    return found


def _parts(value: Any) -> tuple[Any, Any]:
    """A factor's identifiers and measure, from a pair or a mapping."""
    if isinstance(value, Mapping):
        return value.get("identifiers"), value.get("measure")

    if isinstance(value, Sequence) and not isinstance(value, str) and len(value) == 2:
        return value[0], value[1]

    raise ValueError(f"A macro factor's series are its identifiers and a measure, not "
                     f"{value!r}.")


def _factor(name: Any,
            identifiers: Any,
            measure: Any) -> MacroFactor:
    """One factor checked: a name, its identifiers and its measure."""
    name = str(name or "").strip()

    if not name or name in RESERVED:
        raise ValueError(f"A macro factor needs a name other than {' or '.join(RESERVED)}, "
                         f"got {name!r}.")

    if measure not in MEASURES:
        raise ValueError(f"{name}'s measure is {', '.join(MEASURES)}; not {measure!r}.")

    listed = (identifiers,) if isinstance(identifiers, str) else tuple(identifiers or ())
    listed = tuple(str(identifier).strip() for identifier in listed)
    wanted = 2 if measure == SPREAD_CHANGE else 1

    if len(listed) != wanted or not all(listed):
        raise ValueError(f"{name} ({measure}) is read from {wanted} "
                         f"identifier{'s' if wanted > 1 else ''}, got {identifiers!r}.")

    return name, listed, str(measure)


def _titled(name: str) -> str:
    """*name* as a label: ``high_yield`` as ``High yield``."""
    words = name.replace("_", " ")

    return words[:1].upper() + words[1:]


__all__ = ["CHANGE", "DEFAULT_FACTORS", "MEASURES", "RETURN", "SPREAD_CHANGE", "WEEKS",
           "MacroSettings"]
