# src/beacon/server/schemas.py
"""
Wire schemas for the Beacon API.

Library result objects are dataclasses holding pandas structures. They are
never exposed directly: their field names and types are internal and would
otherwise become an API contract by accident. Everything crossing the wire is
declared here, so OpenAPI describes it and a library refactor cannot silently
reshape a response.
"""
import math
from datetime import UTC, datetime
from typing import Annotated, Any, Generic, Literal, TypeVar

import pandas as pd
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    SerializerFunctionWrapHandler,
    WithJsonSchema,
    field_validator,
    model_serializer,
    model_validator,
)

from ..backtest.result import BacktestResult
from ..data.corporate_actions import (
    PAY_DATE_COLUMN,
    STATUS_COLUMN,
    kind_of,
    status_of,
)
from ..exceptions import CalculationError
from ..expressions.core import COMPARISONS
from ..index.derived import OBJECTIVES
from ..index.result import IndexResult
from ..index.schedule import CalendarCoverage
from ..optimise.config import MIN_TRACKING_ERROR
from ..report.blocks import BLOCK_TYPES
from ..universe import FROZEN, LIVE
from .analysis_schemas import AnalysisRequestSpec, AnalyticsBlock
from .documents import SkipCounts
from .serialisation import dataframe_to_payload, series_to_payload

# What every listing says about the documents it could not read (BN-174).
#
# A listing skips a document it cannot parse or validate rather than failing
# whole, so one bad file cannot blank a picker. The count is the other half of
# that: a listing silently short by three is indistinguishable from a correct
# one, and the server is the only side that knows. Same field name on every
# collection, so a client handles it once.
SKIPPED_DESCRIPTION = ("Stored documents the server could not read, and so "
                       "left out of this listing. Non-zero means the "
                       "collection is incomplete: the fault is logged "
                       "server-side, and each skipped document answers 404 "
                       "on its own route.")


# BN-201: `skipped` could only say *how many*, and the one sentence a client
# could write over it -- "could not be read" -- invites restoring a file that
# may be perfectly fine. Each cause has its own remedy, so each has its own
# count and a description that names it.
class SkippedCauses(BaseModel):
    """Why a listing left documents out, one count per cause.

    Each cause has its own remedy, so each has its own count and a
    description that names it.
    """
    unparseable: int = Field(
        default=0,
        description="Documents that are damaged: not valid JSON, or carrying "
                    "a schema version nothing can migrate. The file itself is "
                    "the problem -- restore it from a backup or remove it.")
    from_newer_build: int = Field(
        default=0,
        description="Documents written by a newer py-beacon than the one "
                    "serving this listing. Nothing is wrong with them: "
                    "upgrading the engine will read them. The state two "
                    "installs reach when the engine and the app are updated "
                    "on different machines.")
    unrecognised: int = Field(
        default=0,
        description="Documents that are valid JSON but that this engine's "
                    "model does not accept -- the document and the engine "
                    "disagree about its shape, usually a version gap the "
                    "schema migrations do not cover. The server log names "
                    "the field.")

    @classmethod
    def from_counts(cls,
                    counts: SkipCounts) -> "SkippedCauses":
        """Publish a listing's `SkipCounts`."""
        return cls(unparseable=counts.unparseable,
                   from_newer_build=counts.from_newer_build,
                   unrecognised=counts.unrecognised)


# BN-201: the two fields used to be written out seven times, identically, and
# adding a second one would have meant fourteen -- which is how a listing ends
# up publishing a count its neighbours do not.
class TolerantCollection(BaseModel):
    """A listing that leaves out what it cannot read, and says so.

    The base of every collection the server lists from the store.
    """
    skipped: int = Field(default=0, description=SKIPPED_DESCRIPTION)
    skipped_causes: SkippedCauses = Field(
        default_factory=SkippedCauses,
        description="The same documents as `skipped`, by cause, so the "
                    "listing can say what to do about them. Its three counts "
                    "sum to `skipped`.")

    @staticmethod
    def skips(counts: SkipCounts) -> dict[str, Any]:
        """Both fields from one `SkipCounts`, so they cannot disagree.

        Spread into a collection's constructor. Taking the total and the
        breakdown from the same object is what keeps `skipped` equal to the
        sum of its causes -- two arguments computed separately at seven call
        sites is seven places for them to drift.
        """
        return {"skipped": counts.total,
                "skipped_causes": SkippedCauses.from_counts(counts)}

# A rate or proportion expressed as a fraction: 0.0523 is 5.23%. Kept as a
# bare float rather than an object because it is arithmetic, not a quantity
# with a unit — clients format it for display.
Pct = Annotated[float, Field(description="Fraction, not percent: 0.0523 means 5.23%.")]

# A calendar date, constrained in the schema rather than left to the library.
#
# These were plain `str` until BN-131, which meant an empty string satisfied
# the model, reached a constructor several layers down, and came back as an
# unlabelled 500 -- the server appearing to break on input it should simply
# have refused. Declaring the shape here rejects it at the edge with a 422 and
# a field path, and puts the constraint in the OpenAPI document, so a client
# can see what a date is instead of discovering it.
#
# The pattern is the *shape*, which is what belongs in the OpenAPI document —
# a client can read it and know what to send. It was `^\d{4}-\d{2}-\d{2}$`,
# which the fuzz run kept satisfying with `0000-00-00`: shaped right, refused
# by the validator, and so reported as the server rejecting a request its own
# spec allowed. It now bounds what a regex can: months 01-12, days 01-31, and
# years 1700-2199, inside the range a pandas timestamp can hold (1677-2262)
# rather than the four digits a year could spell. `format: date` says the rest
# to a reader that honours it.
#
# `[0-9]`, never `\d`: both regex engines read `\d` as any Unicode digit, and
# pandas parses a year written in Kannada digits as happily as one in ASCII,
# so the fuzz run priced a swap ending in one.
#
# What neither the pattern nor the format can say is how long each month is,
# so `2024-02-31` still passes both and fails in the validator below -- a 422
# with the reason, because a request that cannot be parsed is still the
# client's error and answering 500 would be a lie about whose fault it was.
# What a stored document's identifier may contain.
#
# The server already refused anything else -- a document id becomes a
# filename, so `..` or a separator would let a request reach outside its
# collection directory. What was missing is that the *spec* said an id was
# any string at all, so a client had no way to know the rule existed until it
# broke one, and the fuzzer read every rejection as the server being wrong.
#
# Letters, digits, dash and underscore. No dots, which excludes `..` without
# a lookahead the generators handle badly, and nothing in this codebase has
# ever used one in an identifier.
IDENTIFIER_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"

ISO_DATE_PATTERN = r"^(1[7-9]|2[01])[0-9]{2}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$"
def _real_date(value: str) -> str:
    """Reject a well-shaped string that is not a date anyone could observe."""
    try:
        pd.Timestamp(value)
    except (ValueError, TypeError) as error:
        raise ValueError(f"{value!r} is not a real calendar date") from error

    return value


IsoDate = Annotated[str, Field(pattern=ISO_DATE_PATTERN,
                               json_schema_extra={"format": "date"},
                               description="Calendar date, YYYY-MM-DD."),
                    AfterValidator(_real_date)]
# A number that must arrive as a number. Lax mode reads JSON `false` as 0.0,
# and the fuzz run priced a future with `time_to_expiry: false` -- a 200 for a
# contract expiring now, from a request the spec says is malformed (BN-131). A
# pricer is where that matters most: the answer looks like an answer.
#
# Per field rather than `strict=True` on the model, because FastAPI validates
# a body in Python mode, where a strict model also refuses a JSON array for a
# tuple -- and `dividends` is a list of pairs. An integer is still a number.
Number = Annotated[float, Field(strict=True)]
# A whole number stays a lax `int` (BN-331). A validator that refuses `true`
# hides each field's bounds from the published schema, and strict mode
# refuses 96.0, which JSON Schema counts as an integer.


Identifier = Annotated[str, Field(pattern=IDENTIFIER_PATTERN,
                                  description="Letters, digits, dash and "
                                              "underscore; up to 64.")]
# A name in a path: an instrument's identifier, a dataset's or a table's. Any
# characters, as a data source names its instruments (BRK.B, ^GSPC, GC=F), but
# a bounded length: a request line far longer is refused by the HTTP server
# before the app sees it (BN-475, found by the fuzz run with 65,537).
PATH_NAME_LENGTH = 128
# Why an annualised figure is null (BN-466), as `beacon.analysis.annualising` has it.
RATE_BLANK = ("null over a window shorter than the run's "
              "min_annualised_rate_window, a year unless set")
RATIO_BLANK = ("null over a window shorter than the run's "
               "min_annualised_ratio_window, six months unless set")
PathName = Annotated[str, Field(min_length=1, max_length=PATH_NAME_LENGTH,
                                description=f"Up to {PATH_NAME_LENGTH} characters.")]


class Money(BaseModel):
    """An amount with its denomination.

    A bare float would leave the currency implicit, which breaks as soon as a
    response mixes denominations.
    """
    value: float = Field(description="Amount, in the units of `currency`.")
    currency: str = Field(description="ISO 4217 code, e.g. 'USD'.", min_length=3,
                          max_length=3)


class SeriesPayload(BaseModel):
    """A pandas Series on the wire."""
    index: list[Any] = Field(description="Row labels; timestamps are ISO 8601 strings.")
    name: str | None = Field(default=None, description="Series name, if it has one.")
    data: list[Any] = Field(description="Values, aligned to `index`. NaN becomes null.")

    @classmethod
    def from_series(cls,
                    series: pd.Series) -> "SeriesPayload":
        """Build from a pandas Series."""
        return cls(**series_to_payload(series))


class TableFrame(BaseModel):
    """A pandas DataFrame on the wire.

    Row-oriented so column order is preserved and the payload stays compact.
    """
    index: list[Any] = Field(description="Row labels; timestamps are ISO 8601 strings.")
    columns: list[str] = Field(description="Column names, in order.")
    data: list[list[Any]] = Field(
        description="Rows, each aligned to `columns`. NaN becomes null.")

    @classmethod
    def from_dataframe(cls,
                       frame: pd.DataFrame) -> "TableFrame":
        """Build from a pandas DataFrame."""
        return cls(**dataframe_to_payload(frame))


class DataSourceStatus(BaseModel):
    """Whether data is loaded, how much, and from where."""
    configured: bool = Field(description="True when data is loaded.")
    identifiers: int = Field(description="Distinct identifiers in market data.")
    store_id: str | None = Field(
        default=None,
        description="The registered data store being served. Null when "
                    "nothing is loaded, or when the data came from `--data` "
                    "or `BEACON_DATA_PATH` rather than a registered store.")
    store_name: str | None = Field(
        default=None,
        description="A name for what is being served: the store's name, or "
                    "where unregistered data came from. Null when nothing is "
                    "loaded.")
    loading: bool = Field(
        default=False,
        description="True while a data store is being loaded. The data "
                    "served until it finishes is the previous store's.")
    data_version: str = Field(
        default="",
        description="An opaque token that changes whenever the data being "
                    "served changes: at startup, on every store load (the "
                    "same store loaded again included), and when a refresh "
                    "of the served store (`POST /data/stores/{id}/refresh`) "
                    "finishes. "
                    "Compare it for equality only: if it differs from the "
                    "value a client cached against, the client's copy is "
                    "stale. Never reused, even across engine restarts. The "
                    "`data.loaded` and `data.freshness` events carry the new "
                    "value.")


class ChangelogSectionView(BaseModel):
    """One heading under a release and its items."""
    heading: str = Field(description="Added, Changed, Fixed, Removed, "
                                     "Deprecated or Security.")
    items: list[str] = Field(description="One change each, as markdown.")


class ChangelogEntryView(BaseModel):
    """One release of the engine."""
    version: str = Field(description="e.g. '0.1.0', or 'Unreleased'.")
    date: str | None = Field(description="Release date, YYYY-MM-DD. Null "
                                          "for Unreleased.")
    sections: list[ChangelogSectionView] = Field(
        description="What changed, grouped by kind of change. Empty for an "
                    "Unreleased entry with nothing in it yet.")
    summary: str | None = Field(
        default=None,
        description="The release's one-paragraph summary, as markdown: the "
                    "prose between its heading and its first section. Null "
                    "when it has none.")


class ChangelogResponse(BaseModel):
    """Response of `GET /changelog`."""
    version: str = Field(description="The running engine's version, the "
                                     "same value `/health` reports.")
    entries: list[ChangelogEntryView] = Field(
        description="Newest first, leaving out any with no changes listed. "
                    "With `since`, only the releases after that version.")


class HealthResponse(BaseModel):
    """Response of `GET /health`."""
    status: str = Field(description="'ok' when the process is serving.")
    version: str = Field(description="Installed py-beacon version.")
    data_source: DataSourceStatus
    cache_age: float | None = Field(
        default=None,
        description="Seconds since the market data being served was loaded. "
                    "Loading a store and refreshing the served one both reset "
                    "it. "
                    "Null only when no data source is configured, since there "
                    "is then nothing whose age could be reported.")
    fx_policy: str | None = Field(
        default=None,
        description="How this installation reads an exchange rate on a day "
                    "the pair printed none: CARRY_FORWARD uses the last rate "
                    "in force, EXACT_DAY refuses unless the rate is dated "
                    "that day. A modelling assumption rather than a "
                    "preference: the same holding converts to different "
                    "money under the two, and every conversion in the library "
                    "obeys whichever is set. Null when no data source is "
                    "configured, since nothing is being converted.")
    # Null (keep everything) is also what the library did before the setting
    # existed.
    max_price_staleness_days: int | None = Field(
        default=None,
        description="How long a name may go without trading before this "
                    "installation drops it from an index and from a "
                    "backtest's targets. Null means keep everything "
                    "regardless, which is the default. A modelling choice, not "
                    "a preference: it changes index membership, so two runs "
                    "either side of a change are different indices. Also null "
                    "when no data source is configured.")
    free_float_backfill_days: int | None = Field(
        default=None,
        description="How many days a free float carries forward over days "
                    "with no reported value. Beyond it a float-adjusted index "
                    "refuses rather than weight the name by its full market "
                    "cap. 0 uses only a value dated that day; the default is "
                    "90. A modelling choice: it decides which float a name "
                    "is weighted by. Null when no data source is configured.")


# BN-198.
class CalendarCoveragePayload(BaseModel):
    """The window asked for beside the one the calendar could offer.

    Present only when the calendar narrowed the run, so its presence is the
    signal. A window the calendar covers *nothing* of never reaches a result at
    all: that refuses, because an empty index is a failure wearing a success.
    """
    calendar: str = Field(
        description="MIC of the calendar that narrowed the range.")
    requested_start: str = Field(
        description="First date the run asked for, ISO 8601. Not the date it "
                    "produced; see covered_start.")
    requested_end: str = Field(
        description="Last date the run asked for, ISO 8601.")
    covered_start: str = Field(
        description="First date the calendar could speak for, ISO 8601. The "
                    "index has no level before this.")
    covered_end: str = Field(
        description="Last date the calendar could speak for, ISO 8601.")
    trimmed_start: bool = Field(
        description="Whether the calendar's history does not reach back to "
                    "requested_start. Published so a client never compares "
                    "dates to find out; the remedy is a different calendar or "
                    "a later base date.")
    trimmed_end: bool = Field(
        description="Whether the calendar's published sessions stop before "
                    "requested_end. A different remedy from trimmed_start: "
                    "the sessions do not exist yet rather than not at all.")

    @classmethod
    def from_coverage(cls,
                      coverage: CalendarCoverage) -> "CalendarCoveragePayload":
        """Build from the library's `CalendarCoverage`.

        Only ever called for a partial cover, where both covered ends are set.
        An empty one refuses before a result exists.
        """
        assert coverage.calendar is not None
        assert coverage.covered_start is not None
        assert coverage.covered_end is not None

        return cls(calendar=coverage.calendar,
                   requested_start=coverage.requested_start.date().isoformat(),
                   requested_end=coverage.requested_end.date().isoformat(),
                   covered_start=coverage.covered_start.date().isoformat(),
                   covered_end=coverage.covered_end.date().isoformat(),
                   trimmed_start=coverage.trimmed_start,
                   trimmed_end=coverage.trimmed_end)


class IndexResultSummary(BaseModel):
    """Serialised view of an `IndexResult`."""
    index_id: str
    index_levels: SeriesPayload
    divisor_history: SeriesPayload
    rebalance_dates: list[str] = Field(
        description="Dates carrying a constituent snapshot, ISO 8601.")
    constituent_snapshots: dict[str, list[str]] = Field(
        description="Rebalance date -> constituent identifiers.")
    weight_snapshots: dict[str, dict[str, float]] = Field(
        description="Rebalance date -> {identifier: weight}. Weights sum to 1.")
    calendar_coverage: CalendarCoveragePayload | None = Field(
        default=None,
        description="Set only when the calendar could not cover the whole "
                    "requested range, in which case the levels span "
                    "covered_start to covered_end rather than the dates "
                    "asked for. Null on an ordinary run.")

    @classmethod
    def from_result(cls,
                    result: IndexResult) -> "IndexResultSummary":
        """Build from a library `IndexResult`."""
        constituents = {
            date.isoformat(): members
            for date, members in result.constituent_snapshots.items()
        }
        weights = {
            date.isoformat(): dict(members)
            for date, members in result.weight_snapshots.items()
        }

        coverage = result.calendar_coverage

        return cls(index_id=result.index_id,
                   index_levels=SeriesPayload.from_series(result.index_levels),
                   divisor_history=SeriesPayload.from_series(result.divisor_history),
                   rebalance_dates=sorted(constituents),
                   constituent_snapshots=constituents,
                   weight_snapshots=weights,
                   calendar_coverage=(
                       CalendarCoveragePayload.from_coverage(coverage)
                       if coverage is not None else None))


class BacktestMetrics(BaseModel):
    """Headline metrics from a backtest run.

    Tracking figures are null when the run had no target index to compare to.
    """
    total_return: Pct
    # BN-466: null over a run too short to annualise, as statistics are.
    annualised_return: Pct | None = Field(
        description=f"The total return a year; {RATE_BLANK}.")
    volatility: Pct
    sharpe_ratio: float | None = Field(
        description="The annualised return in excess of the risk-free rate, over the "
                    f"volatility; {RATIO_BLANK}.")
    max_drawdown: Pct
    tracking_error: Pct | None = None
    tracking_difference: Pct | None = None
    # BN-272: figures a run has only with flows, an ETF or an active strategy.
    money_weighted_return: Pct | None = Field(
        default=None,
        description="The investors' annual internal rate of return, when "
                    "money flowed. Null otherwise.")
    market_return: Pct | None = Field(
        default=None,
        description="For an ETF, an exchange investor's return: bought at the "
                    "ask on the first day, sold at the bid on the last.")
    average_premium: Pct | None = Field(
        default=None, description="For an ETF, the mean premium to NAV.")
    average_spread: Pct | None = Field(
        default=None, description="For an ETF, the mean bid-ask spread.")
    days_at_premium: Pct | None = Field(
        default=None,
        description="For an ETF, the share of days its price was above NAV.")
    hit_rate_monthly: Pct | None = Field(
        default=None,
        description="The share of calendar months with a positive return.")
    information_ratio: float | None = Field(
        default=None,
        description="For an active strategy, annualised active return over "
                    "tracking error against its benchmark.")
    average_active_share: Pct | None = Field(
        default=None,
        description="For an active strategy, the mean active share at its "
                    "rebalances.")
    average_ex_ante_tracking_error: Pct | None = Field(
        default=None,
        description="For an active strategy, the mean ex-ante tracking error "
                    "at its rebalances.")


# BN-176: a missing headline metric raises. The previous 0.0 fallback was the
# one answer indistinguishable from a real measurement: a client renders,
# charts and compares a Sharpe ratio of zero without ever learning it was
# absent, whereas a 500 naming the key is discoverable. `TestTheMetricsMirror...`
# in `tests/test_api_contract.py` pins the two key sets against each other,
# which is what keeps this raise unreachable in practice.
def metrics_from(summary: dict[str, float | None]) -> BacktestMetrics:
    """The payload's metrics from `BacktestResult.summary()`: the headline
    five, which must be there, and whichever others the run has."""
    optional = {name: summary.get(name) for name in BacktestMetrics.model_fields
                if name not in HEADLINE_METRICS}

    return BacktestMetrics.model_validate(
        {**optional, **{name: headline_metric(summary, name) for name in HEADLINE_METRICS}})


# The five every run has; the rest are null unless the run produces them.
HEADLINE_METRICS = ("total_return", "annualised_return", "volatility",
                    "sharpe_ratio", "max_drawdown")
# Of them, those blank over a run too short to annualise (BN-466).
ANNUALISED_METRICS = ("annualised_return", "sharpe_ratio")


def headline_metric(summary: dict[str, float | None],
                    key: str) -> float | None:
    """Read a core metric, which `BacktestResult.summary()` always populates.

    The summary's value type is `float | None` because the tracking figures
    are optional; the five headline metrics are not. A missing one is a break
    in the mirror between `summary()` and `BacktestMetrics`, not a degraded
    run, so it raises `CalculationError` naming the key rather than reporting
    a value that was never measured.
    """
    value = summary.get(key)

    # Blank, not missing: the run was too short to annualise over.
    if value is None and key in ANNUALISED_METRICS and key in summary:
        return None

    if value is None:
        raise CalculationError(
            "BacktestResult.summary",
            f"missing the headline metric {key!r}; it provided "
            f"{sorted(summary)}")

    return float(value)


# Declared here, above the book payloads, because since BN-173 it is carried
# by both: the transient run payload publishes the snapshots as `rebalances[]`,
# and the durable record publishes the same rows on each index book. One shape
# for one fact -- a second model for the decided weights would be free to
# drift from this one.
class RebalanceSnapshot(BaseModel):
    """The index's composition at one rebalance.

    Both weight sets are carried. `weights` is what the index applied;
    `uncapped_weights` is what the weighting scheme produced before any cap.
    They are equal on an uncapped index, and the difference is the only way to
    answer what capping cost, a question that cannot be reconstructed from the
    applied weights alone.

    The run payload publishes these snapshots as `rebalances`, and the stored
    backtest record publishes the same rows on each index portfolio.
    """
    date: str = Field(
        description="Date these weights took effect, YYYY-MM-DD. Snapshots "
                    "are keyed by the effective date because that is when the "
                    "composition is in force.")
    announced: str | None = Field(
        default=None,
        description="When this composition was published, if earlier than "
                    "`date`. Null when the index has no effective-date lag "
                    "and the two coincide, so its presence is itself the "
                    "signal that a lag applies.")
    weights: dict[str, float] = Field(description="Applied weights, summing to 1.")
    uncapped_weights: dict[str, float] = Field(
        default_factory=dict,
        description="Weights before capping. Equal to `weights` when no cap "
                    "was applied.")
    capped: list[str] = Field(
        default_factory=list,
        description="Constituents held at the cap on this date.")
    cap: float | None = Field(default=None,
                              description="Maximum single weight, if one applies.")
    redistributed: float = Field(
        default=0.0,
        description="Weight moved off capped names onto the rest.")
    # BN-325.
    reference: dict[str, dict[str, Any] | None] | None = Field(
        default=None,
        description="By identifier, the reference columns asked for with "
                    "`reference_fields`, keyed in lower case, as they stood on "
                    "this date; null for a name with no reference row then. Null "
                    "when the response carries none.")


# Lives here rather than beside the job that first needed it (BN-173): the
# record's books are built in this module and publish the same rows, and a
# payload builder imported *from* the job module would have made the two
# directions circular.
def rebalance_snapshots(index_result: IndexResult,
                        cap: float | None = None) -> list[RebalanceSnapshot]:
    """Composition at each rebalance, in date order.

    Carries the uncapped weights alongside the applied ones. On an uncapped
    index the two are identical and the duplication costs a little space; on a
    capped one the difference is the only record of what the cap did, and it
    cannot be recovered from the applied weights afterwards.

    The *cap itself* comes from the definition rather than from the cap report,
    because the calculator only files a report on dates where the cap actually
    bound. "A 20% cap applies and nothing reached it" and "no cap applies" are
    different statements about a methodology, and a client asking what the
    rules are should get the same answer on both dates.

    Args:
        index_result: The calculated index.
        cap: The definition's maximum constituent weight, if it has one.
    """
    snapshots = []

    for date in sorted(index_result.weight_snapshots):
        weights = index_result.weight_snapshots[date]
        report = index_result.cap_reports.get(date)

        announced = index_result.announcement_dates.get(date)

        snapshots.append(RebalanceSnapshot(
            date=date.strftime("%Y-%m-%d"),
            announced=announced.strftime("%Y-%m-%d") if announced else None,
            weights=dict(weights),
            uncapped_weights=dict(report.uncapped_weights) if report and
            report.uncapped_weights else dict(weights),
            capped=sorted(report.capped) if report else [],
            cap=cap,
            redistributed=report.redistributed if report else 0.0))

    return snapshots


# The record payload is bounded, matching the table endpoint's stance: an
# unbounded panel is not something a client can render or an engine should
# assemble. When a panel exceeds the bound, the MOST RECENT rows are kept and
# the true total is published beside them, so a client can say "showing the
# last N of M" instead of guessing.
MAX_POSITION_ROWS = 50_000
MAX_WEIGHT_DATES = 1_000
# Its own bound, a quarter of the daily one, because rebalances are a different
# density of fact: a quarterly index decides four times a year and a monthly one
# twelve, so 250 snapshots is 20 years of monthly rebalances or 62 of quarterly
# — further back than any record here reaches. Each entry also carries two full
# weight vectors rather than one row of a panel, so the served slice costs about
# what the 1,000-date daily panel does. Reusing MAX_WEIGHT_DATES would have
# bounded nothing in practice while quadrupling the worst case.
MAX_REBALANCES = 250


# BN-173. Its own model rather than a shared base with `RecordPayload`, which is
# what keeps the omission of `rebalances` simple.
class ReferenceWindow(BaseModel):
    """A span over which a name's reference columns held."""
    date_from: str = Field(description="Its first day, YYYY-MM-DD.")
    date_to: str | None = Field(default=None, description="Its last day; null while open.")
    reference: dict[str, Any] = Field(description="The columns that held over it.")


class PortfolioRecordPayload(BaseModel):
    """The portfolio's record on the wire.

    No `rebalances` here, unlike the index records: a portfolio makes no
    rebalance decision of its own (it trades toward one), so decided weights
    would be a field with nothing honest to put in it.
    """
    portfolio_id: str
    initial_capital: float
    nav: SeriesPayload = Field(
        description="The full NAV record, day-zero row included: it opens with "
                    "initial capital on the eve of the first trading day. "
                    "Metrics derive from the series without that row, and a "
                    "client deriving its own period figures should do the "
                    "same. A period holding only the day-zero row measures "
                    "that row against itself and reads as a flat period "
                    "rather than one that never traded.")
    cash: SeriesPayload
    weights: TableFrame = Field(
        description="Stored daily weights, dates by asset; most recent "
                    "MAX_WEIGHT_DATES dates at most.")
    weights_dates_total: int = Field(
        description="Dates the weights panel actually covers; larger than "
                    "the rows served when the panel was truncated.")
    positions: TableFrame = Field(
        description="The positions panel, long-form; most recent "
                    "MAX_POSITION_ROWS rows at most.")
    positions_total: int = Field(
        description="Rows in the whole positions panel.")
    transactions: TableFrame
    # BN-325.
    reference_windows: dict[str, list[ReferenceWindow]] | None = Field(
        default=None,
        description="By identifier, the reference columns asked for with "
                    "`reference_fields` over the weights panel's span, as windows "
                    "with the dates they held, so any day of the panel reads the "
                    "classification of its time. Null when none were asked for.")


# BN-173.
class RecordPayload(BaseModel):
    """One comparator's record on the wire.

    Two different facts about weights, not two copies of one: `weights` is
    the daily panel (what the portfolio actually HELD each day, drift included)
    and `rebalances` is what each rebalance DECIDED. They agree only
    on a rebalance date; everywhere else prices have moved the held weights
    away from the decided ones. A client wanting decided weights reads
    `rebalances` rather than resampling the panel, which cannot answer what
    capping cost whatever it is resampled onto.
    """
    levels: SeriesPayload
    weights: TableFrame = Field(
        description="Daily weights, dates by identifier; most recent "
                    "MAX_WEIGHT_DATES dates at most. Empty for a comparator "
                    "supplied as a bare level series.")
    weights_dates_total: int = Field(
        description="Dates the portfolio's daily weights panel actually covers: a "
                    "count, not a date. Larger than the rows in `weights` "
                    "whenever the panel was truncated to its most recent "
                    "MAX_WEIGHT_DATES, and 0 for a comparator supplied as a "
                    "bare level series. `rebalances_total` says the same thing "
                    "for `rebalances`.")
    rebalances: list[RebalanceSnapshot] = Field(
        default_factory=list,
        description="What each rebalance decided (applied weights, their "
                    "uncapped counterparts and the announcement date), in date "
                    "order; most recent MAX_REBALANCES at most. The same rows "
                    "the run payload publishes, kept here because the record "
                    "is what survives the job result. Empty for a comparator "
                    "supplied as a bare level series, which decided nothing.")
    calendar_coverage: CalendarCoveragePayload | None = Field(
        default=None,
        description="Set only when the index's calendar could not cover the "
                    "whole requested range, in which case `levels` spans "
                    "covered_start to covered_end rather than the dates asked "
                    "for. Null on an ordinary run, and on a comparator "
                    "supplied as a bare level series, which has no calendar of "
                    "its own. A range the calendar could cover *none* of "
                    "refuses instead, so it never arrives here.")
    rebalances_total: int = Field(
        default=0,
        description="Rebalances the index actually had; larger than the rows "
                    "served when the list was truncated.")
    # BN-325.
    reference_windows: dict[str, list[ReferenceWindow]] | None = Field(
        default=None,
        description="By identifier, the reference columns asked for with "
                    "`reference_fields` over the weights panel's span, as windows "
                    "with the dates they held, so any day of the panel reads the "
                    "classification of its time. Null when none were asked for.")


# BN-164.
class IndexBooksPayload(BaseModel):
    """The run's calculated indices on the wire.

    Mirrors the library's `IndexRecords`: `target` is the index being aimed
    at, pre-optimisation; `optimised` is the solved index's own
    calculation, null until an optimised run fills it.
    """
    target: RecordPayload | None = None
    optimised: RecordPayload | None = None


class UnfilledOrderPayload(BaseModel):
    """An order the simulation could not execute in full."""
    date: str = Field(
        description="The rebalance date on which the buy fell short, "
                    "YYYY-MM-DD. A simulated trading day out of the backtest, "
                    "not a wall-clock stamp: re-running the same backtest "
                    "produces the same date. `BacktestResultSummary.run_at` is "
                    "the wall-clock one.")
    asset_id: str
    requested_quantity: float
    filled_quantity: float
    price: float | None = Field(
        description="The execution price used. Null when there was none: "
                    "a name that could not be priced, or an order an "
                    "execution limit left unfinished.")
    shortfall_value: float | None = Field(
        description="The value that went unfilled. For a name that could not "
                    "be priced, the value the rebalance aimed to hold. Null "
                    "for an order an execution limit left unfinished.")
    reason: str = Field(
        default="cash",
        description="Why: 'cash' (not enough to buy it all), 'no price' (the "
                    "name could not be priced on the day) or 'execution "
                    "limit' (still working when the next rebalance replaced "
                    "it or the run ended).")
    # BN-325.
    reference: dict[str, Any] | None = Field(
        default=None,
        description="The reference columns asked for with `reference_fields`, keyed "
                    "in lower case, as they stood on this row's date. Null when "
                    "the name had no reference row then.")


class PriceGapPayload(BaseModel):
    """A day a name had no bar on a session that should have had one."""
    date: str = Field(
        description="The simulated day whose bar was missing, YYYY-MM-DD. A "
                    "trading day out of the backtest, not a wall-clock stamp.")
    asset_id: str = Field(
        description="The name with no bar on that day.")
    priced_from: str = Field(
        description="The session the carried-forward price actually came "
                    "from, YYYY-MM-DD; always earlier than `date`.")
    # BN-325.
    reference: dict[str, Any] | None = Field(
        default=None,
        description="The reference columns asked for with `reference_fields`, keyed "
                    "in lower case, as they stood on this row's date. Null when "
                    "the name had no reference row then.")


class RebalancePricingPayload(BaseModel):
    """The session one rebalance's trades were priced from."""
    date: str = Field(
        description="The rebalance date from the weight schedule, YYYY-MM-DD.")
    priced_from: str = Field(
        description="The session its prices were read from, YYYY-MM-DD. Equal "
                    "to `date` for an ordinary rebalance; earlier when the "
                    "schedule landed on a day the market was shut, which is "
                    "the case worth reading.")


# One sentence, two payloads: the record and the run payload publish the same
# list, and a client reading both should meet the same words.
PRICE_GAPS_DESCRIPTION = (
    "Days a holding or a target name had no bar on a session its index's "
    "calendar says was open, and was therefore marked at a carried-forward "
    "price. Empty on a run with complete data: a market holiday is not a "
    "gap, since nothing is missing on a day nothing traded. A non-empty list "
    "is the signal that some marks are stale quotes rather than that day's "
    "market, which is otherwise invisible in the NAV.")

REBALANCE_PRICING_DESCRIPTION = (
    "What each rebalance priced from, in date order. `date` and `priced_from` "
    "differ only where the schedule landed on a day the market was shut, so "
    "the run states which session its trades were struck at rather than "
    "leaving it inferable from the weight snapshots.")


# The nested shape mirrors the library object (BN-155): one home per fact, and
# the new data -- positions, daily index weights -- has a natural place instead
# of being bolted flat beside old names. Since BN-164 `index` is a container of
# two books.
class BacktestResultSummary(BaseModel):
    """Serialised view of a `BacktestResult`, in the shape of its records.

    The nested shape mirrors the library object, one home per fact. Records the
    run did not have (no benchmark given, no index calculated) are null rather
    than empty, so a client can tell "not measured" from "measured and empty".
    `index` is a container of two records, `{target, optimised}`, matching the
    library's `IndexRecords`.
    """
    portfolio: PortfolioRecordPayload
    index: IndexBooksPayload = Field(default_factory=IndexBooksPayload)
    benchmark: RecordPayload | None = None
    unfilled: list[UnfilledOrderPayload] = Field(default_factory=list)
    price_gaps: list[PriceGapPayload] = Field(
        default_factory=list, description=PRICE_GAPS_DESCRIPTION)
    rebalance_pricing: list[RebalancePricingPayload] = Field(
        default_factory=list, description=REBALANCE_PRICING_DESCRIPTION)
    metrics: BacktestMetrics
    settings: dict[str, Any] | None = Field(
        default=None,
        description="What ran, fully resolved, as the run payload's `settings`. "
                    "Null on a record from before it was kept.")
    currency: str | None = Field(default=None, description="The portfolio's currency.")
    # None only on records written before BN-162 stamped them: a listing row
    # without a date is honest about predating the stamp.
    run_at: str | None = Field(
        default=None,
        description="When this record was captured, ISO-8601 UTC with an "
                    "offset: wall-clock at the moment the finished run was "
                    "serialised, within a second of the backtest completing. "
                    "**Not a market date, and not the period the backtest "
                    "covered**: that span is the index of `portfolio.nav`. "
                    "`BacktestRecordRow.run_at` on `GET /strategies/runs` is "
                    "the same stamp. Null only on records written by an older "
                    "engine that did not stamp them.")

    @classmethod
    def from_result(cls,
                    result: BacktestResult,
                    cap: float | None = None,
                    settings: dict[str, Any] | None = None,
                    weights: bool = True) -> "BacktestResultSummary":
        """Build from a library `BacktestResult`.

        Args:
            result: The finished run.
            cap: The maximum constituent weight declared by the definition
                whose rules produced the **target** portfolio: the document's own
                on a passive run, its parent's on an optimised one. Stamped on
                that portfolio's rebalance snapshots only: a solved index has no cap
                of its own, since its constraints are what shaped its weights.
            settings: What ran, resolved, to keep with the record.
            weights: Whether each portfolio's daily weights are filled in. Left
                empty, `weights_dates_total` still counts them, for a record
                whose weights are served from the run's own tables.
        """
        metrics = metrics_from(result.summary())

        return cls(portfolio=_portfolio_payload(result.portfolio, weights),
                   index=IndexBooksPayload(
                       target=_book_payload(result.index.target, cap, weights),
                       optimised=_book_payload(result.index.optimised, weights=weights)),
                   benchmark=_book_payload(result.benchmark, weights=weights),
                   unfilled=unfilled_payloads(result),
                   price_gaps=price_gap_payloads(result),
                   rebalance_pricing=rebalance_pricing_payloads(result),
                   metrics=metrics,
                   settings=settings,
                   currency=result.fund.currency,
                   run_at=datetime.now(UTC).isoformat())


def unfilled_payloads(result: BacktestResult) -> list[UnfilledOrderPayload]:
    """The run's unfilled orders, for whichever payload publishes them."""
    return [UnfilledOrderPayload(date=str(order.date.date()),
                                 asset_id=order.asset_id,
                                 requested_quantity=order.requested_quantity,
                                 filled_quantity=order.filled_quantity,
                                 price=_finite(order.price),
                                 shortfall_value=_finite(order.shortfall_value),
                                 reason=order.reason)
            for order in result.trading.unfilled]


def _finite(value: float) -> float | None:
    """*value*, or None for NaN, which JSON cannot carry."""
    return None if math.isnan(value) else value


def price_gap_payloads(result: BacktestResult) -> list[PriceGapPayload]:
    """The run's carried-forward marks, for whichever payload publishes them.

    Shared by the record and the run payload rather than written twice: the
    same fact crossing the wire in two shapes is how the two drift.
    """
    return [PriceGapPayload(date=str(gap.date.date()),
                            asset_id=gap.asset_id,
                            priced_from=str(gap.priced_from.date()))
            for gap in result.trading.price_gaps]


def rebalance_pricing_payloads(result: BacktestResult) -> list[RebalancePricingPayload]:
    """The session each rebalance priced from, for either payload."""
    return [RebalancePricingPayload(date=str(row.date.date()),
                                    priced_from=str(row.priced_from.date()))
            for row in result.trading.pricing]


def _portfolio_payload(portfolio: Any,
                       weights: bool = True) -> PortfolioRecordPayload:
    """The portfolio's record, bounded; its daily weights empty unless
    *weights*."""
    rows = [
        {
            "date": transaction.transaction_date,
            "asset_id": transaction.asset_id,
            "type": transaction.transaction_type,
            "quantity": transaction.quantity,
            "price": transaction.price,
            "cost": transaction.transaction_cost,
        }
        for transaction in portfolio.transactions
    ]
    frame = pd.DataFrame(
        rows,
        columns=["date", "asset_id", "type", "quantity", "price", "cost"])

    positions = portfolio.positions
    panel = portfolio.weights

    return PortfolioRecordPayload(
        portfolio_id=portfolio.portfolio_id,
        initial_capital=portfolio.initial_capital,
        nav=SeriesPayload.from_series(portfolio.nav),
        cash=SeriesPayload.from_series(portfolio.cash),
        weights=_weights_payload(panel, weights),
        weights_dates_total=len(panel),
        positions=TableFrame.from_dataframe(
            positions.tail(MAX_POSITION_ROWS)),
        positions_total=len(positions),
        transactions=TableFrame.from_dataframe(frame))


def _weights_payload(panel: pd.DataFrame,
                     shown: bool) -> TableFrame:
    """A portfolio's latest daily weights, or none when not *shown*."""
    return TableFrame.from_dataframe(panel.tail(MAX_WEIGHT_DATES) if shown else pd.DataFrame())


def _book_payload(book: Any,
                  cap: float | None = None,
                  weights: bool = True) -> RecordPayload | None:
    """One comparator's record, or None when the run had none.

    The decided weights come off the portfolio's `source` — the `IndexResult` a
    calculated portfolio keeps precisely because its snapshots are a different fact
    from the daily panel. A portfolio built from a bare level series has no source
    and so decides nothing.

    Args:
        book: The library `PortfolioRecord`, or None.
        cap: The maximum constituent weight the definition behind this portfolio
            declares, if it has one. Carried rather than read off the cap
            reports, which exist only on the dates a cap actually bound.
        weights: Whether its daily weights are filled in.
    """
    if book is None:
        return None

    snapshots = ([] if book.source is None
                 else rebalance_snapshots(book.source, cap))

    # Off the same `source` the snapshots come from, and for the same reason:
    # a narrowed range is a fact about the calculation that produced this book,
    # and a book assembled from a bare level series has no calculation behind
    # it to have narrowed anything (BN-200).
    coverage = None if book.source is None else book.source.calendar_coverage

    return RecordPayload(
        levels=SeriesPayload.from_series(book.levels),
        weights=_weights_payload(book.weights, weights),
        weights_dates_total=len(book.weights),
        rebalances=snapshots[-MAX_REBALANCES:],
        rebalances_total=len(snapshots),
        calendar_coverage=(CalendarCoveragePayload.from_coverage(coverage)
                           if coverage is not None else None))


# BN-162.
class BacktestRecordRow(BaseModel):
    """One stored backtest record, as a listing knows it.

    The row is deliberately thin: the strategy to fetch the record by, what
    it holds, and when it was captured. Everything else comes from
    `/strategies/{strategy_id}/record`.
    """
    # BN-313: records are kept per strategy, not per index.
    strategy_id: str = Field(description="The strategy the run was of.")
    strategy_name: str = Field(description="Its name when it ran.")
    index_id: str = Field(description="The index it held when it ran.")
    run_at: str | None = Field(
        default=None,
        description="ISO-8601 UTC capture time; null on records written "
                    "before they were stamped.")
    strategy: str | None = Field(
        default=None,
        description="The strategy's type: 'index', 'index_tracking' or "
                    "'active'.")
    vehicle: str | None = Field(
        default=None, description="The vehicle's name; null for a plain backtest.")
    vehicle_preset: str | None = Field(
        default=None,
        description="The preset's key, stable across renames; null for a plain "
                    "backtest or a generic vehicle.")
    currency: str | None = Field(default=None, description="The portfolio's currency.")


# An envelope rather than the bare array this used to return (BN-174). The
# rows could not carry the skip count, and a listing that leaves documents out
# without saying how many is making the same class of false statement as a
# listing that 500s: the client is told something complete that is not.
class BacktestRecordCollection(TolerantCollection):
    """Response of `GET /strategies/runs`.

    An envelope rather than a bare array, so the listing can say how many
    stored records it left out.
    """
    backtests: list[BacktestRecordRow]


class PricesResponse(BaseModel):
    """Response of `GET /data/prices/{identifier}`."""
    identifier: str
    interval: str = Field(
        description="Resolution actually served: 'native', 'weekly' or 'monthly'.")
    prices: TableFrame = Field(description="Date-indexed market data.")

    @classmethod
    def from_frame(cls,
                   identifier: str,
                   interval: str,
                   frame: pd.DataFrame) -> "PricesResponse":
        """Build from a date-indexed market-data frame."""
        return cls(identifier=identifier,
                   interval=interval,
                   prices=TableFrame.from_dataframe(frame))


class FeatureValue(BaseModel):
    """One field and what it was worth."""
    field: str
    value: float | None = Field(
        description="Null when nothing was knowable on the date: no coverage, "
                    "nothing published yet, or nothing recent enough.")
    type: str | None = Field(
        default=None, description="Which dataset it came from.")
    detail: str | None = Field(
        default=None, description="Free-form context the dataset carried.")
    date: str | None = Field(
        default=None, description="When the value became knowable: the "
                                  "announcement date, not the period it "
                                  "describes.")


class FeatureResponse(BaseModel):
    """Response of `GET /data/features/{identifier}`."""
    identifier: str
    as_of: str = Field(
        description="The cutoff the features were read at, YYYY-MM-DD: the "
                    "`date` query echoed back unchanged, or the last date the "
                    "loaded market data carries when none was given. Never "
                    "resolved back (a request for a weekend stays a weekend), "
                    "because each feature independently takes the latest row "
                    "published on or before it. What was actually read is each "
                    "`features[].date`, the announcement date of the row that "
                    "answered, which is usually earlier than this and differs "
                    "from feature to feature. `FeatureBatchResponse.as_of` is "
                    "the same field on the batch endpoint.")
    features: list[FeatureValue]


class FeatureBatchEntry(BaseModel):
    """One instrument in a batch feature response."""
    identifier: str
    features: list[FeatureValue]


class FeatureBatchResponse(BaseModel):
    """Response of `GET /data/features`."""
    as_of: str = Field(
        description="The cutoff the features were read at, YYYY-MM-DD: the "
                    "`date` query echoed back unchanged, or the last date the "
                    "loaded market data carries when none was given. Never "
                    "resolved back (a request for a weekend stays a weekend), "
                    "because each feature independently takes the latest row "
                    "published on or before it. What was actually read is each "
                    "`entries[].features[].date`, the announcement date of the "
                    "row that answered, which is usually earlier than this and "
                    "differs from feature to feature. `FeatureResponse.as_of` "
                    "is the same field on the single-instrument endpoint.")
    entries: list[FeatureBatchEntry]


class FeatureTypeCoverage(BaseModel):
    """One feature dataset, and how much of it is present."""
    type: str
    fields: list[str]
    identifiers: int = Field(description="Instruments this dataset covers.")
    rows: int


class FeatureCatalogue(BaseModel):
    """Response of `GET /data/features/catalogue`.

    What a client populates its controls from. Derived from the loaded data
    rather than a fixed vocabulary, so a dataset somebody loads tomorrow
    becomes a filter without a code change.
    """
    types: list[FeatureTypeCoverage]
    fields: list[str] = Field(
        description="Every field across every dataset. Names collide where "
                    "two datasets carry the same one, which is why the "
                    "per-type lists above exist.")


class FieldDescriptor(BaseModel):
    """One datapoint a client can offer as a filter."""
    path: str = Field(description="How it is written, e.g. 'reference.sector' "
                                  "or 'features.fundamentals.revenue'.")
    namespace: str = Field(description="market, reference, actions or features.")
    name: str
    label: str = Field(default="", description="What a column chooser shows for it.")
    dataset: str | None = Field(
        default=None, description="Feature TYPE, for feature fields only.")
    derived: bool = Field(
        default=False,
        description="Computed per request rather than stored. Screenable "
                    "either way; a client should not have to care.")


class FieldCatalogue(BaseModel):
    """Response of `GET /data/fields`.

    Every datapoint an expression can name, from one place, so a client builds
    one field picker rather than one per dataset. Derived from the loaded
    store, so a column or dataset nobody declared still appears.
    """
    fields: list[FieldDescriptor]
    namespaces: list[str]


class TablePage(BaseModel):
    """Response of `GET /data/tables/{dataset}`.

    The stored data as it is, before any view shapes it. Paged because the
    default synthetic store holds 11.8M market rows, and an unbounded dump is
    not something a client can render or an engine should assemble.
    """
    dataset: str
    offset: int
    limit: int
    total: int = Field(description="Rows in the whole dataset, so a client can "
                                   "size its scrollbar without paging to the "
                                   "end to find out.")
    rows: dict[str, Any] = Field(
        description="The {index, columns, data} frame shape used elsewhere.")


class FeatureRow(BaseModel):
    """One row of an import."""
    identifier: str = Field(min_length=1)
    date: IsoDate
    type: str = Field(min_length=1)
    field: str = Field(min_length=1)
    value: Number
    detail: str | None = None


class FeatureImport(BaseModel):
    """Body of `POST /data/features`."""
    rows: list[FeatureRow] = Field(
        description="Field-value rows. Merged into whatever is already "
                    "loaded; a row matching an existing identifier, date, "
                    "type and field replaces it.")


class FeatureImportResult(BaseModel):
    """What an import did."""
    accepted: int
    types: list[str] = Field(description="Datasets the import touched.")
    identifiers: int
    saved: bool = Field(
        default=False,
        description="Whether the rows were written into the served data "
                    "store, so they survive a restart and a reload. True for "
                    "a folder store. False for a Postgres store, which is "
                    "read-only, and for data not registered as a store: there "
                    "the rows are served until the engine stops or other data "
                    "is loaded.")
    data_version: str | None = Field(
        default=None,
        description="The engine's `data_version` after the import. It changes "
                    "on every import, and a `data.freshness` event for the "
                    "`features` dataset carries the same value.")


class UniverseMembership(BaseModel):
    """One universe an instrument belongs to."""
    id: str = Field(description="Universe identifier, as used in the URL.")
    name: str = Field(description="Display name.")
    source: str = Field(
        description="'seeded' for one the server wrote from the dataset, "
                    "'user' for one somebody made.")


class ReferenceResponse(BaseModel):
    """Response of `GET /data/reference/{identifier}`.

    Fields are whatever columns the loaded reference data carries (the
    library does not impose a schema on it), so they are returned as a
    mapping rather than as named attributes.
    """
    identifier: str
    fields: dict[str, Any] = Field(
        description="Reference columns for this identifier, e.g. NAME, "
                    "CURRENCY, EXCHANGE. Timestamps are ISO 8601 strings.")
    universes: list[UniverseMembership] = Field(
        default_factory=list,
        description="Universes containing this instrument, so a client can "
                    "answer 'where is this used?' without reading every "
                    "universe and searching it.")

    @classmethod
    def from_row(cls,
                 identifier: str,
                 row: pd.Series,
                 universes: list[UniverseMembership] | None = None
                 ) -> "ReferenceResponse":
        """Build from a single reference-data row."""
        payload = series_to_payload(row)
        fields = dict(zip(payload["index"], payload["data"], strict=True))

        return cls(identifier=identifier, fields=fields,
                   universes=universes or [])


class IdentifierMatch(BaseModel):
    """One identifier a search or enumeration returned."""
    identifier: str = Field(description="The symbol itself.")
    name: str | None = Field(
        default=None,
        description="Display name, or null when reference data carries none. "
                    "A row without a name is still a useful suggestion, so it "
                    "is returned rather than dropped.")
    datasets: list[str] = Field(
        default_factory=list,
        description="Which datasets actually cover this identifier: 'market', "
                    "'reference', 'corporate_actions'. This is what lets a "
                    "client offer a reference-only name in a reference view "
                    "and mark it unavailable for prices, rather than "
                    "suggesting something the engine cannot then serve.")
    exchange: str | None = Field(
        default=None, description="Listing venue, when reference data has one.")
    currency: str | None = Field(
        default=None, description="Denomination, when reference data has one.")


class IdentifierSearchResponse(BaseModel):
    """Response of `GET /data/identifiers`.

    Search when `q` is given, enumeration when it is not.

    Ranking is decided server-side and is part of the contract: exact
    identifier, identifier prefix, name prefix, identifier substring, name
    substring, alphabetical within each. Once `limit` is applied a client
    cannot re-rank what it was not sent.
    """
    identifiers: list[IdentifierMatch] = Field(default_factory=list)
    total: int = Field(
        default=0,
        description="Matches *before* `limit`, so a client can say "
                    "'showing 20 of 340'.")
    truncated: bool = Field(
        default=False,
        description="Whether the limit hid anything. Derivable from `total`, "
                    "but explicit beats arithmetic at a call site.")
    version: str = Field(
        default="",
        description="Fingerprint of the data this was built from, also served "
                    "as the ETag. Changes only when the served data changes "
                    "(a store load or refresh, or a feature import), so a "
                    "client can cache an enumeration and revalidate cheaply.")


class ReferenceEntry(BaseModel):
    """One identifier's row in a batch reference response."""
    identifier: str
    found: bool = Field(
        description="Whether the reference dataset holds this identifier. "
                    "False leaves `fields` empty rather than failing the "
                    "batch, so one unknown name does not lose the other 511.")
    fields: dict[str, Any] = Field(
        default_factory=dict,
        description="Requested reference columns and derived fields. A "
                    "column the dataset holds but this identifier has no "
                    "value for is present and null, which is a different "
                    "statement from the identifier being absent.")


class BatchReferenceResponse(BaseModel):
    """Response of `GET /data/reference`.

    Entries are in the order the request named them, one per identifier, so a
    table can render straight down the list without re-sorting against what it
    asked for.
    """
    entries: list[ReferenceEntry]
    as_of: str | None = Field(
        default=None,
        description="Point-in-time date applied, if one was requested.")


class CorporateAction(BaseModel):
    """One corporate action.

    `kind` is the authoritative answer to what `value` means, and the reason a
    client needs no list of type strings. Reading `type` and inferring cash or
    ratio from a hardcoded list works until a type the client has never seen
    arrives, at which point it renders as whichever the list defaults to:
    confidently, and wrongly.
    """
    ex_date: str = Field(description="Ex-date, ISO 8601.")
    type: str = Field(
        description="Action type, e.g. DIVIDEND or SPLIT. A closed set the "
                    "engine validates on load, but branch on `kind` rather "
                    "than on this: new types are added, and a client that "
                    "matches type strings breaks silently when one is.")
    kind: Literal["cash", "ratio", "structural"] = Field(
        description="What `value` means. 'cash' is an amount per share and "
                    "adds up; 'ratio' is a share-count multiplier and "
                    "compounds; 'structural' (rights issue, spin-off, merger) "
                    "carries no directly aggregable value and should not be "
                    "rendered as a quantity in either column.")
    value: float = Field(
        description="Cash amount per share for cash actions; a share-count "
                    "multiplier for ratio actions. What it means depends on "
                    "`kind`, so the two are never summed together.")
    pay_date: IsoDate | None = Field(
        default=None,
        description="Payment date, ISO 8601, where the source knows it. Null "
                    "means unknown: omit the field in the UI rather than "
                    "dashing it, since a dash reads as 'there is none'.")
    status: Literal["announced", "paid", "cancelled"] | None = Field(
        default=None,
        description="Lifecycle state, where the source knows it. Null means "
                    "unknown, not 'not yet announced'.")


def _optional(row: pd.Series,
              column: str) -> str | None:
    """A nullable column off an action row, as a string or None.

    Absent column and absent value are both None: a history reconstructed from
    prices carries neither a pay date nor a status, and a client should not
    have to distinguish "this dataset has no such column" from "this action has
    no such value" — in both cases it does not know.
    """
    if column not in row.index:
        return None

    value = row[column]
    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return str(value.date())

    return str(value)


def _action_from(row: pd.Series) -> CorporateAction:
    """One history row as its API shape."""
    action_type = str(row["TYPE"])

    return CorporateAction(
        ex_date=pd.Timestamp(row["EX_DATE"]).isoformat(),
        type=action_type,
        # Derived here rather than stored, so it cannot disagree with the type
        # it describes and an older store gains the field for free.
        kind=kind_of(action_type),
        value=float(row["VALUE"]),
        pay_date=_optional(row, PAY_DATE_COLUMN),
        status=status_of(_optional(row, STATUS_COLUMN)))


class CorporateActionsResponse(BaseModel):
    """Response of `GET /data/corporate-actions/{identifier}`.

    Carries the raw history and the two aggregates that need the whole series
    to compute, so a client asking "what did this pay" does not have to
    reimplement the trailing window and get its boundary subtly wrong.
    """
    identifier: str
    actions: list[CorporateAction] = Field(default_factory=list)
    trailing_dividend: float = Field(
        default=0.0,
        description="Ordinary dividends per share over the twelve calendar "
                    "months ending at the as-of date.")
    trailing_dividend_yield: float | None = Field(
        default=None,
        description="Trailing dividend over the close on the as-of date. Null "
                    "when no price is available, since a missing price is a reason "
                    "to say nothing rather than to guess.")
    cumulative_split_ratio: float = Field(
        default=1.0,
        description="Compounded share-count multiplier across the returned "
                    "window. 1.0 when there were no splits.")

    @classmethod
    def from_frame(cls,
                   identifier: str,
                   frame: pd.DataFrame,
                   trailing_dividend: float,
                   trailing_dividend_yield: float | None,
                   cumulative_split_ratio: float) -> "CorporateActionsResponse":
        """Build from a corporate-action history slice."""
        actions = [_action_from(row) for _, row in frame.iterrows()]

        return cls(identifier=identifier,
                   actions=actions,
                   trailing_dividend=trailing_dividend,
                   trailing_dividend_yield=trailing_dividend_yield,
                   cumulative_split_ratio=cumulative_split_ratio)


class SyncRequest(BaseModel):
    """Body of `POST /data/coverage/{dataset}/sync`.

    Deprecated with the endpoint. Its fields are accepted and ignored: a sync
    refreshes the whole active store from its own source, as
    `POST /data/stores/{id}/refresh` does.
    """
    # Until BN-240 these chose what to download from Yahoo Finance: which
    # identifiers (empty meaning everything loaded) over which dates.
    identifiers: list[str] = Field(
        default_factory=list,
        description="Ignored. Accepted so existing clients keep working.")
    start: str | None = Field(default=None,
                              description="Ignored. YYYY-MM-DD.")
    end: str | None = Field(default=None,
                            description="Ignored. YYYY-MM-DD.")


class Watchlist(BaseModel):
    """A named set of instrument identifiers."""
    id: str = Field(description="Stable identifier, used in the URL.",
                    min_length=1, max_length=64)
    name: str = Field(description="Display name.", min_length=1)
    identifiers: list[str] = Field(default_factory=list,
                                   description="Instrument identifiers, in user order.")


class WatchlistUpsert(BaseModel):
    """Body of `PUT /data/watchlists/{id}`.

    The id comes from the URL, so it is not repeated here: accepting it in
    both places invites the two to disagree.
    """
    name: str = Field(description="Display name.", min_length=1)
    identifiers: list[str] = Field(default_factory=list,
                                   description="Instrument identifiers, in user order.")


class WatchlistCollection(TolerantCollection):
    """Response of `GET /data/watchlists`."""
    watchlists: list[Watchlist]


class RuleSpec(BaseModel):
    """One rule in the pipeline, addressable by its id."""
    id: str = Field(description="Client-assigned id, unique within the pipeline.",
                    min_length=1)
    type: str = Field(description="Rule class name, e.g. 'MarketCapRule'.",
                      min_length=1)
    # The other place an expression tree crosses the wire: an `ExpressionRule`
    # carries its tree as `params["expression"]`. Left untyped on purpose
    # (BN-175) — `params` is the constructor arguments of whichever rule `type`
    # names, so a per-rule shape cannot be declared here without one field per
    # rule type. What describes it instead is the catalogue: `/indices/rule-types`
    # gives that parameter a `ref` naming `ExpressionNode`, which is the whole
    # reason `ParameterSpec.ref` exists rather than a `type: "expression"`.
    params: dict[str, Any] = Field(default_factory=dict,
                                   description="Constructor arguments for the rule.")


class WeightingSpec(BaseModel):
    """The weighting group of the pipeline."""
    id: str = Field(default="weighting", description="Id used to address findings.")
    scheme: str = Field(description="Scheme class name, e.g. 'EqualWeighted'.",
                        min_length=1)
    params: dict[str, Any] = Field(default_factory=dict,
                                   description="Constructor arguments for the scheme.")
    max_weight: Number | None = Field(
        default=None,
        description="Cap on any single constituent's weight, as a fraction "
                    "(0.1 is 10%). Applied after the scheme and iterated until "
                    "nothing breaches it. Null means uncapped.")


class TreatmentSpec(BaseModel):
    """The treatment group of the pipeline."""
    corporate_actions: str = Field(
        default="ADJUST_DIVISOR",
        description="How corporate actions affect the index. Only "
                    "ADJUST_DIVISOR is supported.")


class PipelineSpec(BaseModel):
    """The grouped rule pipeline: Selection, Weighting, Treatment."""
    selection: list[RuleSpec] = Field(default_factory=list)
    weighting: WeightingSpec
    treatment: TreatmentSpec = Field(default_factory=TreatmentSpec)


class UniverseRef(BaseModel):
    """Where an index's universe comes from.

    Either a reference to a stored universe or a literal list. `identifiers`
    is always populated on read, so consumers never have to resolve it.
    """
    universe_id: str | None = Field(
        default=None, description="Id of a stored universe, if referenced.")
    identifiers: list[str] = Field(default_factory=list,
                                   description="Resolved instrument identifiers.")


# Declared here rather than beside the rest of the optimiser schemas below,
# because `DerivationPayload` — and therefore `IndexDocument` — carries a list
# of these, and a model has to exist before another model refers to it.
class ConstraintRow(BaseModel):
    """One constraint, in the shape a client's editor holds it.

    Maps 1:1 to a class in `beacon.optimise.constraints`: the row a user edits,
    the JSON that is stored and the object the solver receives are the same
    thing in three representations, so a rule cannot change meaning in
    translation.
    """
    id: str = Field(default="", max_length=64,
                    description="Stable row id. Carried back on any binding "
                                "constraint so a client can highlight the row "
                                "that bound.")
    type: str = Field(description="Constraint class, e.g. 'PositionBounds'.")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Constructor arguments for that class, by name.")


# Published in the field description below, and read from the library rather
# than restated, so the accepted set on the wire cannot drift from the set the
# calculation actually solves (BN-168, agreed with beacon-ui: the objective has
# to be *discoverable*, not merely validated).
OBJECTIVE_VALUES = ", ".join(OBJECTIVES)


class DerivationPayload(BaseModel):
    """How an optimised index is derived from the index it was built on.

    The whole of an optimised index's methodology: the source it reallocates,
    what the solve minimises, and what the answer must satisfy. No weights
    (neither the parent's nor the solved ones), because definitions are rules
    and weights are calculated.
    """
    source_index_id: str = Field(
        min_length=1, max_length=64,
        description="Id of the index this one optimises. Immutable after "
                    "creation: re-pointing a derivation is a new index, not "
                    "an edit, so an update that changes it is refused.")
    objective: str = Field(
        default=MIN_TRACKING_ERROR,
        description=f"What the solve minimises. Accepted values: "
                    f"{OBJECTIVE_VALUES}. A plain string rather than an enum "
                    f"so a risk-model objective can be added without a wire "
                    f"break; an unknown value is refused with a finding "
                    f"naming the accepted set.")
    constraints: list[ConstraintRow] = Field(
        default_factory=list,
        description="What the solved weights must satisfy: exactly the rows "
                    "`/optimise/constraint-sets` stores, so one editor serves "
                    "both. Empty leaves the solver's own full-investment "
                    "default.")


# A synthesised pipeline for optimised documents was considered and rejected
# (design record, "Document schema"): it would be a methodology nobody wrote
# and nobody can meaningfully edit.
class IndexDocument(BaseModel):
    """A stored index definition, in one of its two faces.

    A document carries **either** a rule pipeline (`pipeline` and `universe`)
    **or** a `derivation`, never both and never neither. `derivation` is the
    discriminator: present, the index is optimiser-derived and its methodology
    is the derivation; absent, it is a rule pipeline over a universe.
    """
    id: str = Field(description="Stable identifier, used in the URL.",
                    min_length=1, max_length=64)
    name: str = Field(description="Display name.", min_length=1)
    base_date: str = Field(description="Base date, YYYY-MM-DD.")
    base_value: Number = Field(description="Index level on the base date.")
    currency: str = Field(description="Index currency.", min_length=3, max_length=3)
    # Deliberately `str` rather than a Literal of the four cadences, even
    # though that would put them in the OpenAPI document and stop the fuzz run
    # reporting a rejection here.
    #
    # `definitions.py` already refuses an unknown one, and refuses it *better*:
    # the response carries a coded finding, `UNSUPPORTED_FREQUENCY`, that
    # beacon-ui shows against the field while somebody is editing. Declaring
    # the enum moves the rejection to pydantic, which answers with a generic
    # validation blob and loses the code. Tightening the schema here would
    # make the spec more precise and the product worse.
    rebalancing_frequency: str = Field(
        description="MONTHLY, QUARTERLY, SEMI-ANNUAL or ANNUAL. The cadence; "
                    "`rebalance_day_rule` decides which day of the month.")
    # Optional since BN-168: an optimiser-derived index has neither, and a
    # rule-driven one has both. `_exactly_one_face` below is what keeps that
    # from meaning "either may be missing on any document".
    universe: UniverseRef | None = Field(
        default=None,
        description="The investable set. Present on a rule-driven index, null "
                    "on an optimiser-derived one, which reallocates exactly "
                    "the names its source published.")
    pipeline: PipelineSpec | None = Field(
        default=None,
        description="The rule pipeline. Present on a rule-driven index, null "
                    "on an optimiser-derived one.")
    derivation: DerivationPayload | None = Field(
        default=None,
        description="Present on an optimiser-derived index, null on a "
                    "rule-driven one. Its presence is the discriminator a "
                    "client branches on.")
    description: str | None = None

    # --- BN-121 metadata. Defaulted when they landed, so every stored document
    # stayed valid and no migration was needed. `calendar` stopped being one of
    # those in BN-180: its default was the defect, so it is required here and
    # backfilled in the store rather than defaulted in the model.
    #
    # PRICE is the default so an index defined before `return_type` existed
    # is unchanged.
    return_type: Literal["PRICE", "TOTAL_RETURN", "NET_TOTAL_RETURN"] = Field(
        default="PRICE",
        description="How returns accumulate. PRICE ignores distributions; "
                    "TOTAL_RETURN reinvests them across the index by shrinking "
                    "the divisor; NET_TOTAL_RETURN does the same after "
                    "withholding tax. PRICE is the default.")
    withholding_tax_rate: Number = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Fraction of each distribution withheld, for a net index. "
                    "A flat index-level rate rather than a per-country table: "
                    "a table is only as good as the country field behind it, "
                    "and an unpopulated one produces a number that looks "
                    "precise and is not. Ignored unless `return_type` is "
                    "NET_TOTAL_RETURN.")
    # Required since BN-180, and the one field on this model that changed from
    # optional to required. It used to default to null, meaning Monday to
    # Friday, which scheduled rebalances on 1 January, 4 July and 25 December,
    # days no exchange has a session for.
    calendar: str = Field(
        description="Exchange MIC backing trading-day arithmetic, e.g. "
                    "'XNYS'. Required: every index schedules against a real "
                    "exchange calendar, so rebalances never land on days no "
                    "exchange has a session for. Stored documents without one "
                    "are read as 'XNYS' (schema version 2 migrates them). "
                    "`GET /indices/calendars` publishes every value "
                    "this server accepts, read from the calendar package "
                    "itself, so a client renders a closed list instead of "
                    "guessing a MIC.")
    rebalance_day_rule: str = Field(
        default="FIRST_BUSINESS_DAY",
        description="Which day of a scheduled month the rebalance falls on: "
                    "FIRST_BUSINESS_DAY, LAST_BUSINESS_DAY or THIRD_FRIDAY. A "
                    "date landing on a holiday rolls back to the previous "
                    "session.")
    publication_time: str | None = Field(
        default=None,
        description="When the level is published, e.g. '18:00 America/"
                    "New_York'. Display metadata: it says when a figure is "
                    "released and changes no figure, so nothing in the "
                    "calculation reads it.")
    # Honoured by the calculator since BN-126; before that it was stored but
    # not applied, which is what the old description said.
    effective_lag_sessions: int = Field(
        default=0,
        ge=0,
        description="Sessions between a rebalance being announced and its "
                    "weights taking effect, counted on the index's calendar. "
                    "0, the default, means the weights take effect on the "
                    "announcement date.")

    @model_validator(mode="after")
    def _exactly_one_face(self) -> "IndexDocument":
        """Refuse a document that is neither face, or both.

        The rule the whole one-type schema rests on. A document with both would
        have two methodologies and no answer to which one calculates; a
        document with neither has none at all, and would only fail later with a
        message about whichever field was read first.
        """
        if self.derivation is not None:
            if self.pipeline is not None or self.universe is not None:
                carried = " and ".join(
                    name for name, value in (("pipeline", self.pipeline),
                                             ("universe", self.universe))
                    if value is not None)

                raise ValueError(
                    f"an index document carries either a rule pipeline "
                    f"(`pipeline` and `universe`) or a `derivation`, never "
                    f"both; this one carries a derivation and also {carried}")

            return self

        missing = [name for name, value in (("pipeline", self.pipeline),
                                            ("universe", self.universe))
                   if value is None]

        if missing:
            raise ValueError(
                f"an index document carries either a rule pipeline "
                f"(`pipeline` and `universe`) or a `derivation`, and this one "
                f"carries neither: {', '.join(missing)} "
                f"{'is' if len(missing) == 1 else 'are'} missing and there is "
                f"no `derivation` in its place")

        return self


class Finding(BaseModel):
    """One validation result, addressable to the rule that caused it."""
    path: str = Field(description="Dotted path to the offending field.")
    rule_id: str | None = Field(
        default=None, description="Id of the rule responsible, when there is one.")
    severity: str = Field(description="'error' blocks saving; 'warning' does not.")
    code: str = Field(description="Stable machine-readable code.")
    message: str = Field(description="Human-readable explanation.")


class ValidationReport(BaseModel):
    """Response of the validation endpoint, and of a rejected save."""
    valid: bool = Field(description="False when any finding has severity 'error'.")
    findings: list[Finding]


class IndexCollection(TolerantCollection):
    """Response of `GET /indices`."""
    indices: list[IndexDocument]


class OptimiseRequest(BaseModel):
    """Body of `POST /indices/{index_id}/optimise`.

    Everything the derived index needs that the parent cannot supply. The
    source is deliberately absent: provenance is server-truth, taken from the
    URL, so a client cannot assert a parentage the server did not create.
    """
    id: str = Field(description="Id for the new optimised index.",
                    min_length=1, max_length=64)
    name: str = Field(description="Display name for the new optimised index.",
                      min_length=1)
    objective: str = Field(
        default=MIN_TRACKING_ERROR,
        description=f"What the solve minimises. Accepted values: "
                    f"{OBJECTIVE_VALUES}.")
    constraints: list[ConstraintRow] = Field(
        default_factory=list,
        description="What the solved weights must satisfy. Validated through "
                    "the same catalogue `/optimise/constraint-sets` uses, so "
                    "a bad row is refused here naming the row.")
    description: str | None = Field(
        default=None,
        description="Optional description for the derived index. Null inherits "
                    "nothing: the parent's description describes the parent.")


class DeletedIndex(BaseModel):
    """One index a delete removed, and what went with it."""
    index_id: str = Field(description="The index that was removed.")
    derived_from: str | None = Field(
        default=None,
        description="The index this one was derived from, when it went as an "
                    "optimised child. Null for the index the request named.")


class IndexDeletion(BaseModel):
    """Response of `DELETE /indices/{index_id}`.

    Everything the delete removed, so a client reports the outcome from the
    response rather than from its own prediction of the blast radius. The
    named index comes first, then each optimised child in the order the
    cascade reached it.
    """
    index_id: str = Field(description="The index the request named.")
    deleted: list[DeletedIndex]


class ReportTemplateDocument(BaseModel):
    """A stored report template, as JSON.

    Blocks are kept as free-form mappings rather than a discriminated union so
    the wire shape stays exactly what `beacon.report.blocks` reads and writes.
    A second definition of the same thing here is a second definition to keep
    in step, and the block model already validates its own rows on the way in.
    """
    template_id: str = Field(min_length=1, max_length=64,
                             description="Stable identifier, used in the URL.")
    name: str = Field(min_length=1, description="Display name.")
    page: dict[str, Any] = Field(
        default_factory=dict,
        description="Page setup: size, orientation, margin.")
    # Each item published as "an object whose `kind` is one of these", and
    # nothing more: the same scope as the validator below, now readable from
    # the spec. `[{}]` used to satisfy the published schema and be refused
    # here, which the fuzz run reported as a compliant request rejected
    # (BN-131). The contents stay free-form for the reason given above.
    blocks: list[Annotated[dict[str, Any], WithJsonSchema({
        "type": "object",
        "required": ["kind"],
        "properties": {"kind": {"type": "string",
                                "enum": sorted(BLOCK_TYPES)}},
        "additionalProperties": True})]] = Field(
        default_factory=list,
        description="Content, drawn top to bottom. Each carries a `kind`, "
                    f"one of: {', '.join(sorted(BLOCK_TYPES))}.")

    @field_validator("blocks")
    @classmethod
    def _kinds_are_known(cls,
                         blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Check the one field that decides how a block is built.

        Only `kind`, deliberately. The docstring above explains why blocks
        stay free-form, and that reasoning holds: restating every block's
        contents here would be a second definition to keep in step. But
        `kind` is what dispatches, and an unknown one used to travel all the
        way to `block_from_dict` and come back as a 500 -- the server
        reporting itself as broken because a client sent `{}`.
        """
        for position, block in enumerate(blocks):
            kind = block.get("kind")

            # The type first: `{"kind": {}}` raised TypeError on the set
            # lookup below, and answered 500 (BN-131).
            if not isinstance(kind, str) or kind not in BLOCK_TYPES:
                raise ValueError(
                    f"block {position} has kind {kind!r}; expected one of "
                    f"{', '.join(sorted(BLOCK_TYPES))}")

        return blocks


class ReportTemplateCollection(TolerantCollection):
    """Response of `GET /reports/templates`."""
    templates: list[ReportTemplateDocument]
    built_in: list[str] = Field(
        default_factory=list,
        description="Templates generated from a run rather than stored. These "
                    "can be rendered but not edited: they are code, not "
                    "documents.")


class RenderRequest(BaseModel):
    """Body of `POST /reports/render`."""
    template_id: Identifier = Field(
        description="A stored template, or a built-in such as FACTSHEET-A4.")
    # BN-313: a run is a strategy's, so a factsheet names the strategy.
    strategy_id: Identifier | None = Field(
        default=None,
        description="Required for a built-in template, which is generated from "
                    "that stored strategy's latest completed backtest and named "
                    "after it. Ignored for a stored template, which is rendered "
                    "exactly as saved.")


class RenderResult(BaseModel):
    """Result payload of a completed render job."""
    render_id: str = Field(
        description="Fetch the PDF from GET /reports/renders/{render_id}.")
    template_id: str
    strategy_id: str | None = Field(
        default=None,
        description="The strategy a built-in template was generated from; null "
                    "for a stored template.")
    name: str
    blocks: int
    bytes: int = Field(description="Size of the rendered document.")
    rendered_at: str = Field(
        description="When the PDF was written, ISO-8601 UTC with an offset: "
                    "wall-clock at render time. **Not the as-of date of "
                    "anything printed inside it**: the figures come from the "
                    "index's latest completed backtest, whose own dates this "
                    "does not carry, so rendering the same template twice "
                    "gives two `rendered_at` values over identical content.")




class FuturesPriceRequest(BaseModel):
    """Body of `POST /derivatives/futures/price`.

    Stateless: every input the calculation needs is here, and nothing is read
    from or written to storage.
    """
    spot: Number = Field(gt=0.0, description="Spot price of the underlying.")
    risk_free_rate: Number = Field(
        default=0.0,
        description="Continuously compounded financing rate. Ignored when "
                    "`curve` is supplied.")
    curve: dict[str, Number] | None = Field(
        default=None,
        description="Zero-rate pillars as {tenor_in_years: rate}. A flat curve "
                    "and a scalar rate give identical answers, so supplying "
                    "one changes nothing unless the curve has shape.")
    dividend_yield: Number = Field(
        default=0.0, description="Continuous dividend yield.")
    borrow_cost: Number = Field(
        default=0.0, description="Continuous borrow or financing spread.")
    dividends: list[tuple[Number, Number]] | None = Field(
        default=None,
        description="Discrete cash dividends as (years_to_ex, amount). When "
                    "present these are used instead of the continuous yield: "
                    "the two are different models of the same thing and "
                    "applying both would double-count.")
    valuation_date: IsoDate | None = Field(default=None, description="YYYY-MM-DD.")
    expiry: IsoDate | None = Field(default=None, description="YYYY-MM-DD.")
    time_to_expiry: Number | None = Field(
        default=None,
        description="Years to expiry. Dates win when both are given, being the "
                    "less ambiguous statement.")
    contract_multiplier: Number = Field(
        default=1.0, description="Index points per contract.")
    contracts: Number = Field(default=1.0, description="Number of contracts.")
    market_price: Number | None = Field(
        default=None,
        description="Quoted price, for the basis and implied repo. Both are "
                    "null without one rather than computed against the "
                    "theoretical value, which would make them identically "
                    "zero.")
    grid_tenors: list[Number] | None = Field(
        default=None, description="Rows of the sensitivity grid, in years.")
    grid_rates: list[Number] | None = Field(
        default=None, description="Columns of the sensitivity grid.")


class CarryDecomposition(BaseModel):
    """Carry split into the pieces a person can reason about.

    Each part is the price effect of one rate acting alone. They do not sum to
    the total exactly, because carry compounds rather than adds; the residual
    is reported rather than spread across the parts, which would make each of
    them slightly wrong in order to hide that the split is approximate.
    """
    total: float = Field(description="Fair value minus spot.")
    financing: float
    dividend: float = Field(description="Negative: dividends reduce the forward.")
    borrow: float
    residual: float = Field(
        description="Total minus the three parts: the compounding the "
                    "decomposition cannot attribute.")


class FuturesPriceResponse(BaseModel):
    """Response of `POST /derivatives/futures/price`."""
    fair_value: float
    time_to_expiry: float = Field(
        description="Years the contract was priced over, ACT/365: what the "
                    "calculation used, which is not always what the request "
                    "sent. Computed from `valuation_date` to `expiry` when "
                    "both were given, dates being the less ambiguous "
                    "statement; the request's own `time_to_expiry` is echoed "
                    "back only when the dates were omitted. Nothing is "
                    "resolved against market data; this endpoint reads none.")
    financing_rate: float = Field(description="Rate used, read off the curve.")
    carry: CarryDecomposition
    contract_value: float = Field(
        description="Fair value times multiplier times contracts.")
    market_price: float | None = None
    basis: float | None = Field(
        default=None, description="Market minus theoretical, when quoted.")
    implied_repo: float | None = Field(
        default=None,
        description="Financing rate the quoted price implies, when quoted.")
    sensitivity: TableFrame = Field(
        description="Fair value across a tenor x rate grid, centred on this "
                    "contract.")


class TrsPriceRequest(BaseModel):
    """Body of `POST /derivatives/trs/price`."""
    trade_id: str = Field(default="TRS", description="Identifier for the trade.")
    underlying_id: str = Field(default="INDEX")
    currency: str = Field(default="USD")
    start_date: IsoDate
    end_date: IsoDate
    notional: Number = Field(gt=0.0)
    spread_bps: Number = Field(default=0.0)
    reference_rate: str = Field(default="SOFR", description="Name of the index.")
    reference_rate_value: Number = Field(
        default=0.0, description="Its current fixing, as a decimal.")
    payment_frequency: str = Field(default="QUARTERLY")
    reset_type: str = Field(
        default="UNFUNDED",
        description="UNFUNDED accrues reference + spread; FUNDED accrues only "
                    "the spread, and therefore has no rate sensitivity at all.")
    valuation_date: IsoDate
    last_reset_date: IsoDate | None = Field(
        default=None, description="Defaults to the start date.")
    spot: Number = Field(gt=0.0, description="Underlying level today.")
    initial_price: Number = Field(
        gt=0.0, description="Level at inception or last reset.")
    dividends: Number = Field(
        default=0.0, ge=0.0,
        description="What the underlying paid per unit since `initial_price`, in "
                    "its own points. They join the total-return leg: notional x "
                    "((spot + dividends) / initial_price - 1). Leave at 0 when "
                    "`spot` is a total return level, which already counts them.")
    dividend_yield: Number = Field(
        default=0.0,
        description="Continuous dividend yield on the underlying, used **only** "
                    "for the breakeven table, alongside `futures_prices` and "
                    "`time_to_expiry`, because a futures price embeds expected "
                    "dividends. `present_value`, both legs and `fair_spread_bps` "
                    "count the dividends actually paid, through `dividends`, "
                    "not an expected yield. Sending it without `futures_prices` "
                    "changes nothing in the response.")
    time_to_expiry: Number | None = Field(
        default=None, description="Needed for the breakeven table.")
    futures_prices: list[Number] | None = Field(
        default=None,
        description="Prices to compute breakeven spreads against.")
    curve: dict[str, Number] | None = Field(
        default=None,
        description="Zero-rate pillars for projecting future periods. The "
                    "current period always accrues at the rate already fixed "
                    "at its reset.")


class TrsAccrual(BaseModel):
    """One financing period."""
    start: str = Field(
        description="First day of this financing period, YYYY-MM-DD. Derived "
                    "from the request alone, never resolved against a calendar "
                    "or market data: the schedule begins at `last_reset_date` "
                    "(or `start_date` when no reset was given) and steps by "
                    "`payment_frequency`. Business days are not observed, so a "
                    "boundary can fall on a weekend. `end` is the other end.")
    end: str = Field(
        description="Day this financing period ends, YYYY-MM-DD: one "
                    "`payment_frequency` step after `start`, which is the "
                    "other end, except in the final period, which is truncated "
                    "to the trade's `end_date`. `days` counts calendar days "
                    "between the two.")
    days: int
    rate: float = Field(
        description="Reference rate for the period: the fixing for the current "
                    "one, the curve's forward for later ones.")
    accrual_fraction: float = Field(description="ACT/360 day-count fraction.")
    amount: float


class TrsPriceResponse(BaseModel):
    """Response of `POST /derivatives/trs/price`."""
    trade_id: str
    valuation_date: IsoDate
    accrual_days: int
    accrual_fraction: float = Field(description="ACT/360, from the last reset.")
    total_return_leg: float
    financing_leg: float
    present_value: float = Field(
        description="Total return leg minus accrued financing, from the "
                    "receiver's side.")
    dv01: float = Field(
        description="Value change per +1bp. Negative for a receiver, who pays "
                    "financing: the sign carries the information a magnitude "
                    "would lose. Exactly zero on a funded swap, where only the "
                    "spread accrues.")
    fair_spread_bps: float | None = Field(
        default=None,
        description="Spread at which the trade would be worth nothing today. "
                    "Null when no time has accrued, where no spread could "
                    "balance it.")
    schedule: list[TrsAccrual]
    breakeven: list[dict[str, float]] = Field(
        default_factory=list,
        description="Breakeven financing spread against each supplied futures "
                    "price: what makes a swap and a future agree.")


class TermStructureEntry(BaseModel):
    """One expiry in a term structure."""
    expiry: str
    time_to_expiry: float = Field(
        description="Years from the response's `as_of` to `expiry`, ACT/365. "
                    "Measured from the **resolved** session rather than the "
                    "date asked for, so a request landing on a weekend or a "
                    "holiday lengthens every tenor in the strip by however "
                    "many days `as_of` resolved back.")
    financing_rate: float
    theoretical: float


class TermStructureResponse(BaseModel):
    """Response of `GET /derivatives/{index_id}/term-structure`."""
    index_id: str
    as_of: str = Field(
        description="The session `spot` was read from, YYYY-MM-DD: the latest "
                    "date with a close on or before the `as_of` query, or the "
                    "last date the store carries when none was given. Resolved "
                    "rather than echoed (a request landing on a weekend or a "
                    "holiday answers from the session before it), and the date "
                    "asked for is not published anywhere. Every "
                    "`entries[].time_to_expiry` is measured from this date.")
    spot: float
    entries: list[TermStructureEntry]


class RollResponse(BaseModel):
    """Response of `GET /derivatives/{index_id}/roll`.

    Both legs are priced theoretically off the same spot and curve, so this is
    the *carry* roll rather than a market one.
    """
    index_id: str
    as_of: str = Field(
        description="The session both legs were priced from, YYYY-MM-DD: the "
                    "latest date with a close on or before the `as_of` query, "
                    "or the last date the store carries when none was given. "
                    "Resolved rather than echoed (a request landing on a "
                    "weekend or a holiday answers from the session before it), "
                    "and the date asked for is not published anywhere. Both "
                    "expiries are measured from this date, so it also sets "
                    "`annualised_roll`.")
    spot: float
    front_expiry: str
    back_expiry: str
    front_price: float
    back_price: float
    roll_cost: float = Field(description="Back minus front.")
    annualised_roll: float = Field(
        description="Positive in backwardation, negative in contango.")


class RiskModelRequest(BaseModel):
    """Body of `POST /risk-models/{model_id}/estimate`."""
    identifiers: list[str] = Field(
        default_factory=list,
        description="Names to estimate over. Empty takes them from `index_id` "
                    "or `strategy_id`.")
    index_id: Identifier | None = Field(
        default=None,
        description="Take the names from this index's latest rebalance, "
                    "calculated, instead of listing them.")
    # BN-313.
    strategy_id: Identifier | None = Field(
        default=None,
        description="Take the names from what this stored strategy held at "
                    "its latest run's last rebalance instead of listing them.")
    start: str | None = Field(default=None,
                              description="Start of the estimation window.")
    end: str | None = Field(default=None, description="End of that window.")
    target: str = Field(
        default="constant_correlation",
        description="Structured target to shrink toward: 'constant_correlation' "
                    "or 'scaled_identity'.")
    intensity: Number | None = Field(
        default=None,
        description="Weight on the target, in [0, 1]. Null uses the heuristic "
                    "from the panel's shape; 0 gives the raw sample covariance, "
                    "which on a short history across many names is mostly "
                    "noise.")
    repair: bool = Field(
        default=False,
        description="Clip negative eigenvalues if the result is not PSD. Off by "
                    "default because shrinkage should make it unnecessary and "
                    "clipping silently shifts the variances.")
    currency: str | None = Field(
        default=None, pattern=r"^[A-Za-z]{3}$",
        description="The currency returns are measured in: every name's prices "
                    "are converted into it first, so exchange-rate moves are "
                    "part of the risk. Null uses the index's currency when "
                    "`index_id` is given, otherwise USD.")

    @model_validator(mode="after")
    def _one_source(self) -> "RiskModelRequest":
        """At most one of `index_id` and `strategy_id`."""
        if self.index_id is not None and self.strategy_id is not None:
            raise ValueError("give at most one of index_id and strategy_id to take "
                             "the names from")

        return self


class RiskDiagnosticsPayload(BaseModel):
    """How an estimate was produced, and how far it can be trusted."""
    observations: int = Field(
        description="Periods used, after dropping incomplete rows.")
    assets: int
    target: str
    intensity: float = Field(
        description="Weight placed on the structured target. 0 means the "
                    "estimate is the raw sample covariance.")
    average_correlation: float = Field(
        description="Mean off-diagonal correlation. The sanity check a person "
                    "can actually do: a diversified equity universe sits "
                    "around 0.3-0.6, and a figure far outside that says the "
                    "window or the universe is not what someone thought.")
    condition_number: float = Field(
        description="Largest eigenvalue over smallest. An optimiser inverts "
                    "this matrix, and a large value means the inverse "
                    "amplifies estimation error rather than reflecting it.")
    smallest_eigenvalue: float
    positive_semi_definite: bool = Field(
        description="Computed from the eigenvalues, not asserted. A matrix "
                    "that fails this can produce a negative portfolio "
                    "variance, and a caller about to invert it needs to know.")
    repaired: bool


class RiskModelView(BaseModel):
    """Response of `GET /risk-models/{model_id}`."""
    model_id: str
    asset_ids: list[str]
    currency: str | None = Field(
        default=None,
        description="The currency the returns were measured in. Null on a "
                    "model estimated before this was recorded, whose returns "
                    "were in each name's own currency.")
    start: str | None = Field(
        default=None,
        description="The request's own `start`, echoed back unchanged: the "
                    "bound the price fetch was given, not the first date "
                    "prices were found on. Null when the request omitted it, "
                    "which estimates over the whole stored history. No field "
                    "here reports the dates the returns actually spanned; "
                    "`diagnostics.observations` is the only measure of what "
                    "survived. `end` is the other bound.")
    end: str | None = Field(
        default=None,
        description="The request's own `end`, echoed back unchanged on the "
                    "same terms as `start`, which is the other bound. Null "
                    "when the request omitted it.")
    correlation: TableFrame = Field(
        description="Symmetric with a unit diagonal, by construction.")
    covariance: TableFrame = Field(description="Annualised.")
    volatilities: dict[str, float] = Field(
        description="Annualised standard deviation per asset: the square root "
                    "of the covariance diagonal.")
    diagnostics: RiskDiagnosticsPayload


class RiskModelSummary(BaseModel):
    """One entry in `GET /risk-models`."""
    model_id: str
    assets: int
    observations: int
    average_correlation: float
    positive_semi_definite: bool


class RiskModelCollection(BaseModel):
    """Response of `GET /risk-models`."""
    risk_models: list[RiskModelSummary]


class ConstraintSet(BaseModel):
    """A named list of constraints."""
    id: str = Field(description="Stable identifier, used in the URL.",
                    min_length=1, max_length=64)
    name: str = Field(description="Display name.", min_length=1)
    constraints: list[ConstraintRow] = Field(default_factory=list)


class ConstraintSetCollection(TolerantCollection):
    """Response of `GET /optimise/constraint-sets`."""
    constraint_sets: list[ConstraintSet]


class SavedConstraintSet(BaseModel):
    """Response of a successful save: the set plus any warnings."""
    constraint_set: ConstraintSet
    findings: list[Finding] = Field(
        default_factory=list,
        description="Non-blocking warnings. Errors would have prevented the "
                    "save.")


class ParameterSpec(BaseModel):
    """One parameter of a configurable type, described well enough to render.

    Names, types, defaults and whether a parameter is required are read from
    the constructor, so they cannot drift from what the code accepts. Labels,
    ordering and choices are declared on the class, because a signature cannot
    carry them.
    """
    name: str = Field(description="Parameter name, as it must appear in `params`.")
    type: str = Field(
        description="Display type: number, integer, boolean, string or json. "
                    "What control to render, not the Python annotation.")
    required: bool = Field(
        description="Whether the constructor rejects the call without it.")
    default: Any = Field(
        default=None,
        description="Value used when omitted. Null both for 'no default' and "
                    "for a default of None; `required` distinguishes them.")
    label: str = Field(description="Human-readable field name.")
    order: int = Field(description="Position in the form, ascending.")
    choices: list[str] | None = Field(
        default=None,
        description="The accepted values, when this is a closed set. Null "
                    "means any value of `type` is allowed.")
    help: str | None = Field(default=None,
                             description="One line of guidance for the field.")
    unit: str | None = Field(
        default=None,
        description="What the value is measured in: 'fraction' (show 0.02 as "
                    "2%), 'bps', 'days', 'money' (in the portfolio's currency), "
                    "'count' or 'ratio'. Null for a value with no unit.")
    minimum: float | None = Field(
        default=None, description="The smallest value accepted, when bounded.")
    maximum: float | None = Field(
        default=None, description="The largest value accepted, when bounded.")
    applies_to: list[str] | None = Field(
        default=None,
        description="For a vehicle setting, the archetypes it belongs to, "
                    "such as 'exchange_traded'. Null means every vehicle, and "
                    "every type outside the vehicle settings.")
    # BN-175. `type` describes a scalar — number, integer, boolean, string, or
    # `json` for everything else — so the catalogue could not say that a
    # parameter takes an expression tree, and a client's only recourse was to
    # special-case the parameter NAME. That makes the catalogue stop being
    # self-describing at exactly the rule that needs it most.
    #
    # A `ref` rather than a new `type` value (`type: "expression"`) because a
    # client resolving a ref generically needs no change for the next
    # structured parameter, where one keying on a closed list of magic types
    # needs one every time. Declared on the class, never inferred from the
    # parameter's name: an inferred ref is the special-casing moved server-side.
    ref: str | None = Field(
        default=None,
        description="Component schema this parameter's value must conform to, "
                    "e.g. 'ExpressionNode'; resolve it under "
                    "`components.schemas` in this document. Null for a scalar "
                    "parameter. `type` stays the coarse render hint, so a "
                    "client that ignores this still renders a JSON editor.")
    # BN-330: what a structured parameter's values are drawn from.
    column: str | None = Field(
        default=None,
        description="For a list of reference values, the reference column they "
                    "are values of, such as 'SECTOR'; `GET /data/reference-values` "
                    "lists what it holds. Null otherwise.")
    options: str | None = Field(
        default=None,
        description="For a parameter whose entries are themselves configurable "
                    "types, the family in `GET /backtest/options` their types come "
                    "from, such as 'signals'. Null otherwise.")


class TypeSpec(BaseModel):
    """One configurable type a client can offer."""
    name: str = Field(description="Class name, as it must appear in `type`.")
    label: str = Field(description="Human-readable name for the type.")
    summary: str = Field(default="",
                         description="One line describing what it does.")
    parameters: list[ParameterSpec] = Field(default_factory=list)
    slack_unit: str | None = Field(
        default=None,
        description="For a constraint type, what its slack is measured in: "
                    "'fraction' or 'count'. Read off the constraint class, so "
                    "the same answer reaches the constraint editor here and "
                    "each row of a preview's `solve.constraints`. Null on a "
                    "selection rule or weighting scheme, which have no slack.")


class RuleTypes(BaseModel):
    """Response of `GET /indices/rule-types`.

    Everything a methodology editor needs to render a real form: which rules
    and schemes exist, what each takes, and how to label and order the fields.
    Without it `RuleSpec.type` is a free-text box and `params` a list of
    key/value pairs, so a misspelled parameter is only discovered on submit.
    """
    selection: list[TypeSpec] = Field(
        description="Eligibility rules available for the selection stage.")
    weighting: list[TypeSpec] = Field(
        description="Weighting schemes available for the weighting stage.")


class CalendarOption(BaseModel):
    """One selectable trading calendar, as `GET /indices/calendars` serves it.

    Every field is derived from `exchange_calendars` at request time except
    `name`, which is curated and falls back to the code. Nothing here is a
    hand-kept table of the calendar set itself, so the options a client offers
    cannot drift from the calendars the schedule accepts.
    """
    code: str = Field(
        description="The exchange MIC, e.g. 'XNYS'. This is the value to send "
                    "as `IndexDocument.calendar`; everything else on this row "
                    "is for display.")
    name: str = Field(
        description="Display name, e.g. 'New York Stock Exchange'. Curated for "
                    "the major venues only and **falls back to `code`** for "
                    "the rest. `exchange_calendars` carries no friendly "
                    "names, so a partial list that degrades to the MIC is the "
                    "honest option. A row where `name` equals `code` is an "
                    "uncurated calendar, not a broken one.")
    region: str = Field(
        description="Derived, not curated: the first segment of the "
                    "calendar's own IANA timezone, so 'Europe/Oslo' gives "
                    "'Europe'. A noun as the tz database spells it; group "
                    "headings are the client's wording, since 'Atlantic' and "
                    "'Pacific' have no distinct adjective and a mapping to one "
                    "would be the hand-kept table this field exists to avoid. "
                    "Two calendars sit on bare UTC and so report 'UTC', which "
                    "is not a region; that is deliberate rather than a gap, "
                    "and whether it becomes an 'Other' heading is the client's "
                    "call.")
    tz: str = Field(
        description="The calendar's full IANA timezone, e.g. "
                    "'America/New_York'. Carried because `region` throws away "
                    "the rest of it, and a client showing session times needs "
                    "the whole zone.")


# BN-180 made `IndexDocument.calendar` required, so a client that cannot see
# the accepted set has two bad options: hard-code a hundred-odd MICs, or ship a
# free-text box that fails a 422 on a mandatory field.
class CalendarList(BaseModel):
    """Response of `GET /indices/calendars`.

    `IndexDocument.calendar` is required, so this publishes the calendars the
    engine accepts, the way `/indices/rule-types` and
    `/optimise/constraint-types` publish theirs. It is read from
    `exchange_calendars` at request time, never a hand-kept copy, so the wire
    set cannot drift from the set the calculation schedules on.
    """
    calendars: list[CalendarOption] = Field(
        description="Every exchange MIC this server can schedule against, "
                    "sorted by code, each with what a picker needs to render "
                    "it. Around a hundred entries; served whole rather than "
                    "paged, because a picker wants all of them and the payload "
                    "is a few kilobytes.")
    default: str = Field(
        description="The calendar code to preselect. The same value stored "
                    "documents without a calendar were migrated to, so it is "
                    "a reasonable default for a new index rather than an "
                    "arbitrary one. It is a suggestion for the form, not "
                    "a server-side fallback: `IndexDocument.calendar` has no "
                    "default and omitting it is a 422.")


class ConstraintTypes(BaseModel):
    """Response of `GET /optimise/constraint-types`.

    Served so a client builds its editor from the same source the solver reads,
    rather than from a copy that drifts.
    """
    types: dict[str, list[str]] = Field(
        description="Constraint type -> the parameters it accepts. The compact "
                    "shape, kept for existing clients; `specs` carries the "
                    "same set with everything needed to render it.")
    specs: list[TypeSpec] = Field(
        default_factory=list,
        description="The same constraint types in the richer shape "
                    "`/indices/rule-types` uses, so one client component can "
                    "render both editors.")


class OptimisationRunRequest(BaseModel):
    """Body of `POST /optimise/runs`: the weights a target held on a date,
    solved for under a constraint set.

    The target is an index or a stored strategy, exactly one of the two. An
    index's weights are calculated, so no backtest is needed; a strategy's are
    what its latest run chose at that rebalance, so an active strategy's
    answers how close a portfolio can get to it under the constraints.
    """
    # BN-313: a strategy as target, now that runs are kept per strategy.
    index_id: Identifier | None = Field(
        default=None, description="An index whose weights are the target.")
    strategy_id: Identifier | None = Field(
        default=None,
        description="A stored strategy whose own weights, from its latest run, "
                    "are the target.")
    constraint_set_id: Identifier = Field(
        description="Constraint set to solve under.")
    as_of: str | None = Field(
        default=None,
        description="Which rebalance to target, YYYY-MM-DD. Defaults to the "
                    "latest.")
    start: str | None = Field(
        default=None,
        description="Start of the window the risk model is estimated over.")
    end: str | None = Field(default=None, description="End of that window.")
    risk_free_rate: Number = Field(
        default=0.0,
        description="Used for the frontier's tangency point.")

    @model_validator(mode="after")
    def _one_target(self) -> "OptimisationRunRequest":
        """Exactly one of `index_id` and `strategy_id`."""
        if (self.index_id is None) == (self.strategy_id is None):
            raise ValueError("give exactly one of index_id and strategy_id as the target")

        return self


class WeightRow(BaseModel):
    """One name's target, optimal and active weight."""
    asset_id: str
    target_weight: float = Field(description="The target's weight.")
    optimal_weight: float
    active_weight: float = Field(
        description="Optimal minus target. Sums to zero across the portfolio "
                    "whenever both sides are fully invested.")
    # BN-325.
    reference: dict[str, Any] | None = Field(
        default=None,
        description="The reference columns asked for with `reference_fields`, keyed "
                    "in lower case, as they stood on this row's date. Null when "
                    "the name had no reference row then.")


class OptimisationRunResult(BaseModel):
    """Result payload of a completed optimisation job."""
    run_id: str
    index_id: str = Field(
        description="The index targeted, or the index the targeted strategy holds.")
    strategy_id: str | None = Field(
        default=None, description="The strategy targeted; null for an index target.")
    target_date: str | None = Field(
        default=None,
        description="The rebalance whose weights were the target, YYYY-MM-DD; "
                    "for a strategy, from its latest run when the solve was asked for.")
    constraint_set_id: str
    currency: str | None = Field(
        default=None,
        description="The index's currency, which every name's prices were "
                    "converted into before the risk model was estimated. Null "
                    "on a run saved before this was recorded, whose prices "
                    "were in each name's own currency.")
    start: str = Field(
        description="First date the constituent price frame actually carries, "
                    "YYYY-MM-DD: the window the risk model behind this solve "
                    "was estimated over. Resolved rather than echoed: the "
                    "request's `start` is a bound on the fetch, and this is "
                    "later than it whenever the store does not reach back that "
                    "far. `end` is the other end.")
    end: str = Field(
        description="Last date the constituent price frame carries, "
                    "YYYY-MM-DD, resolved on the same terms as `start`, which "
                    "is the other end: earlier than the requested `end` "
                    "whenever the store stops short of it.")
    weights: list[WeightRow] = Field(
        description="Every name, largest active position first.")
    active_sum: float = Field(
        description="Sum of the active weights. Zero under full investment: "
                    "rearranging weight cannot create any.")
    tracking_error: float
    turnover: float = Field(description="One-way, against the index weights.")
    holdings: int
    binding: list[dict[str, str | None]] = Field(
        default_factory=list,
        description="Constraints the answer sits on, each traced back to the "
                    "row that produced it where one can be identified. These "
                    "are the rules that actually cost something.")
    heuristic: bool = Field(
        description="True when a non-convex constraint forced a restricted "
                    "re-solve, so the answer is feasible but not proven "
                    "optimal.")
    converged: bool
    iterations: int
    objective: float
    solver_message: str


class FrontierPoint(BaseModel):
    """One portfolio on the efficient frontier."""
    expected_return: float | None = None
    volatility: float
    sharpe_ratio: float | None = None
    weights: dict[str, float]
    binding: list[str] = Field(default_factory=list)
    heuristic: bool = False


class FrontierView(BaseModel):
    """Response of `GET /optimise/runs/{run_id}/frontier`."""
    run_id: str
    risk_free_rate: float
    expected_returns: dict[str, float] = Field(
        description="Annualised historical mean returns, per name. A poor "
                    "forecast, and the honest one: it is the only return "
                    "estimate derivable from the data the server holds. A "
                    "caller with a real view should supply it.")
    points: list[FrontierPoint]
    minimum_variance: FrontierPoint
    tangency: FrontierPoint
    monotonic: bool = Field(
        description="Whether risk rises with return across the grid. Always "
                    "true for a correct solve, so a false here means a point "
                    "did not reach optimality.")
    # BN-325.
    reference: dict[str, dict[str, Any] | None] | None = Field(
        default=None,
        description="By identifier, the reference columns asked for with "
                    "`reference_fields`, keyed in lower case, as they stood on "
                    "this date; null for a name with no reference row then. Null "
                    "when the response carries none.")


class FactorExposure(BaseModel):
    """One factor loading."""
    factor: str
    exposure: float


class RiskDecomposition(BaseModel):
    """Active risk split into factor and specific parts.

    The two sum to the total exactly, because the covariance is *defined* as
    ``B F Bᵀ + D``. Pair an arbitrary covariance with arbitrary loadings and
    there is a cross term; the identity belongs to this model and not to any
    pairing of a matrix with some exposures.
    """
    total_variance: float
    factor_variance: float
    specific_variance: float
    tracking_error: float
    factor_share: float
    residual: float = Field(
        description="Total minus the two parts. Zero up to float noise, by "
                    "construction.")
    reconciles: bool
    contributions: dict[str, float] = Field(
        description="Each factor's share of the factor variance. May be "
                    "negative: a factor position that hedges another genuinely "
                    "reduces risk.")


class ExposuresView(BaseModel):
    """Response of `GET /optimise/runs/{run_id}/exposures`.

    Factors are the ones derivable from price and share count (size, momentum,
    volatility), plus a market intercept. Value and quality are absent rather
    than approximated: a momentum factor built from prices is the real thing, a
    value factor faked without book values would not be.
    """
    run_id: str
    factors: list[str]
    r_squared: float = Field(
        description="Read against a floor of roughly k/n rather than against "
                    "zero: fitting k factors to an n-asset cross-section "
                    "explains about that much by construction.")
    index_exposures: list[FactorExposure]
    optimal_exposures: list[FactorExposure]
    active_exposures: list[FactorExposure]
    risk: RiskDecomposition



class SavedIndex(BaseModel):
    """Response of a successful save: the document plus any warnings."""
    index: IndexDocument
    findings: list[Finding] = Field(
        default_factory=list,
        description="Non-blocking warnings. Errors would have prevented the save.")


# How a universe came to exist. A client renders a seeded one read-only, so
# this has to be on the document rather than inferred from its id.
SOURCE_USER = "user"
SOURCE_SEEDED = "seeded"

# Whether a universe stores its membership or the question that produced it.
# Re-exported from the library so the document and the resolver cannot drift
# apart on the spelling.
MODE_FROZEN = FROZEN
MODE_LIVE = LIVE


# --- the expression grammar (BN-175) -----------------------------------------
#
# A filter used to cross the wire as `dict[str, Any]`, which a client reads as
# `object` with `additionalProperties: true`: the tree was there and its shape
# was not, so an editor had to guess the grammar from our source and would
# diverge silently the day the grammar moved.
#
# What follows is a *description* of the shape `expressions.core.to_dict`
# already writes and `from_dict` already reads. Nothing about the grammar
# changed to publish it — no node kind, no comparison, no evaluation — and a
# filter stored from the wire stays byte-identical to one stored from Python,
# which is what keeps a definition built in the editor and one built in a
# notebook the same document on disk.
#
# ## Why a real `discriminator` here, when `AnyJobStatus` deliberately emits
# ## none
#
# The two decisions turn on one fact about the discriminating value, and they
# are not inconsistent. A job `kind` carries its subject — `backtest:TECH10`,
# `refresh:my-data` — so no `mapping` can be written, and a bare `discriminator`
# would claim the value names a schema when it names an index. Here `node` is a
# plain closed literal, so every arm can pin it with `Literal`, pydantic can
# narrow on it, and the emitted `mapping` is complete and true. A generator
# that acts on it gets a correct narrowing rather than one that fails at
# runtime on the payloads it was meant to handle.
#
# ## `node` is required on every arm, with no default
#
# Deliberate and load-bearing, not an oversight: a default makes the field
# optional on input and required on output, which is one of the two ways these
# models split into an `-Input`/`-Output` pair and hand a client two parallel
# type trees. The other is the recursion itself; see
# `separate_input_output_schemas` on the app factory.


def _known_comparison(value: str) -> str:
    """Refuse a comparison the library does not implement."""
    if value not in COMPARISONS:
        raise ValueError(f"'{value}' is not a comparison; expected one of "
                         f"{', '.join(COMPARISONS)}")

    return value


# The operator set, read off the library tuple rather than restated — the same
# discipline as the objective values (BN-168) and the constraint units
# (BN-170). A comparison added to `COMPARISONS` is published by this line and
# by nothing else, and "in" versus "between" is exactly the distinction a
# client gets wrong once and then ships.
ComparisonOperator = Annotated[
    str,
    AfterValidator(_known_comparison),
    Field(json_schema_extra={"enum": list(COMPARISONS)},
          description="How the field is compared to the value, spelled as "
                      "the stored document spells it: "
                      f"{', '.join(COMPARISONS)}.")]


class FieldNode(BaseModel):
    """A named datapoint: `expressions.core.Field`.

    `namespace` is the surface the value comes from and `dataset` narrows a
    feature to one vendor's `TYPE`, so two sources can both ship a `revenue`
    without collision.
    """
    node: Literal["field"] = Field(
        description="Discriminator. Always 'field'.")
    namespace: str = Field(
        min_length=1,
        description="The surface the datapoint comes from: 'reference', "
                    "'market' or 'features'. `GET /data/fields` lists what "
                    "each one holds.")
    name: str = Field(min_length=1, description="The datapoint's name.")
    dataset: str | None = Field(
        default=None,
        description="Narrows a feature to one dataset. Null on a reference or "
                    "market field, which have no dataset to narrow.")

    @model_serializer(mode="wrap")
    def _omit_an_absent_dataset(self,
                                handler: SerializerFunctionWrapHandler
                                ) -> dict[str, Any]:
        """Serialise exactly as `Field.to_dict` does.

        `Field.to_dict` omits `dataset` when there is none, and a plain
        `model_dump` would write `null` instead. The difference is invisible to
        `from_dict` and very visible on disk: a filter saved through the API
        and the same filter saved from Python would stop being the same
        document, which is the one promise publishing this shape must not cost.
        """
        serialised: dict[str, Any] = handler(self)

        if serialised.get("dataset") is None:
            serialised.pop("dataset", None)

        return serialised


class ComparisonNode(BaseModel):
    """A field, an operator and a value: `expressions.core.Comparison`."""
    node: Literal["comparison"] = Field(
        description="Discriminator. Always 'comparison'.")
    field: FieldNode = Field(description="The datapoint being compared.")
    comparison: ComparisonOperator
    # Required, and the default is *omitted* rather than written as
    # `Field(...)`: pydantic already treats a bare `Any` as required, so there
    # is nothing to defend against. `Comparison.__init__` takes `value` with no
    # default, and a spike that gave this one let a generated client construct
    # a comparison that type-checked and then 422'd on submit.
    value: Any


class AllNode(BaseModel):
    """Every operand must pass: `expressions.core.All`."""
    node: Literal["all"] = Field(description="Discriminator. Always 'all'.")
    # At least one operand, because `_Group` refuses an empty group. Published
    # rather than left to be discovered: the refusal is a 422 either way, and a
    # client that can read the bound can stop the user before the round trip.
    operands: list["ExpressionNode"] = Field(
        min_length=1, description="The expressions that must all pass.")


class AnyNode(BaseModel):
    """At least one operand must pass: `expressions.core.Any_`."""
    node: Literal["any"] = Field(description="Discriminator. Always 'any'.")
    operands: list["ExpressionNode"] = Field(
        min_length=1, description="The expressions, any of which may pass.")


class NotNode(BaseModel):
    """The negation of an expression: `expressions.core.Not`."""
    node: Literal["not"] = Field(description="Discriminator. Always 'not'.")
    # No `description=` on this one, which looks like an omission and is not.
    # A description beside a `$ref` is emitted as a sibling of the reference,
    # and pydantic reuses that one object for every later reference to the same
    # schema — so "The expression to negate" turned up inside `Universe.filter`,
    # describing a universe's screen as a negation. A wrong description is worse
    # than none; `ExpressionNode`'s own docstring says what an operand is.
    operand: "ExpressionNode"


class ExpressionNode(RootModel[Annotated[FieldNode
                                         | ComparisonNode
                                         | AllNode
                                         | AnyNode
                                         | NotNode,
                                         Field(discriminator="node")]]):
    """One node of a serialised expression, discriminated on `node`.

    The grammar a screen is written in: a field, a comparison over one, or a
    boolean composition of either. Recursive (`all`, `any` and `not` carry
    nodes of this same union), so an arbitrarily nested screen is one type.

    A `RootModel` rather than a bare union so the union is a *named* schema in
    this document: a recursive `$ref` needs a name to point at, and so does
    `ParameterSpec.ref`.
    """


# The operand lists above name this union before it exists, which is the only
# way to write a recursive type. Rebuilt explicitly rather than left to
# pydantic's lazy retry, so an unresolvable reference fails at import instead
# of at the first request.
AllNode.model_rebuild()
AnyNode.model_rebuild()
NotNode.model_rebuild()


class Universe(BaseModel):
    """A named set of instrument identifiers."""
    id: str = Field(description="Stable identifier.", min_length=1, max_length=64)
    name: str = Field(description="Display name.", min_length=1)
    identifiers: list[str] = Field(default_factory=list)
    description: str | None = Field(
        default=None, description="Optional free text.")
    source: str = Field(
        default=SOURCE_USER,
        description=f"'{SOURCE_USER}' for one somebody created, "
                    f"'{SOURCE_SEEDED}' for one the generator wrote. A seeded "
                    f"universe cannot be edited or deleted.")
    filter: ExpressionNode | None = Field(
        default=None,
        description="The expression this universe was built from, when it was "
                    "built by filtering. Null for a curated list.")
    mode: str = Field(
        default=MODE_FROZEN,
        description=f"'{MODE_FROZEN}' means the stored identifiers are the "
                    f"membership; '{MODE_LIVE}' means the filter is "
                    f"re-evaluated on read, so the membership moves when the "
                    f"data does. A frozen universe records what it contained; "
                    f"a live one records how it was chosen. They are different "
                    f"objects and a caller needs to know which they have.")
    as_of: str | None = Field(
        default=None,
        description="The date a filter was last resolved at.")


class UniverseUpsert(BaseModel):
    """Body of `PUT /universes/{id}`."""
    name: str = Field(description="Display name.", min_length=1)
    identifiers: list[str] = Field(default_factory=list)
    description: str | None = Field(default=None)


class UniverseCreate(BaseModel):
    """Body of `POST /universes`.

    No id: the server derives one from the name, so a client cannot create two
    universes whose ids differ only in punctuation and expect them to be
    distinct documents.
    """
    name: str = Field(description="Display name.", min_length=1, max_length=64)
    identifiers: list[str] = Field(
        default_factory=list,
        description="Members. Every one must exist in the loaded reference "
                    "data. Required unless a filter is given.")
    description: str | None = Field(default=None)
    filter: ExpressionNode | None = Field(
        default=None,
        description="A serialised expression to build the membership from, "
                    "instead of naming it. Mutually exclusive with a "
                    "non-empty `identifiers`.")
    mode: str = Field(
        default=MODE_FROZEN,
        description=f"'{MODE_LIVE}' re-evaluates the filter on every read; "
                    f"'{MODE_FROZEN}' keeps the membership it resolved to. "
                    f"Only meaningful with a filter.")


class UniverseCollection(TolerantCollection):
    """Response of `GET /universes`."""
    universes: list[Universe]


class UniverseMembers(BaseModel):
    """Response of `GET /universes/{id}/members`."""
    universe_id: str
    identifiers: list[str]


class ScheduleView(BaseModel):
    """Response of `GET /indices/{index_id}/schedule`.

    Derived, not stored: the next rebalance is a function of the schedule, the
    calendar and today, and storing it would leave a date that silently expires.
    """
    index_id: str
    rebalancing_frequency: str
    rebalance_day_rule: str
    # Always present since BN-180 made the calendar required.
    calendar: str = Field(
        description="Exchange MIC the dates were computed on. Always present, "
                    "since every index has a calendar.")
    as_of: str = Field(description="Date the answer was computed from.")
    next_rebalance: str | None = Field(
        default=None,
        description="Next rebalance date, ISO 8601. Null when none falls "
                    "within the lookahead, which happens only for a schedule "
                    "this server cannot project, not for a normal index.")
    days_until: int | None = Field(
        default=None,
        description="Calendar days from `as_of` to `next_rebalance`. Calendar "
                    "days rather than sessions, because it is displayed as "
                    "'in 57 days' and a reader counts those on a wall "
                    "calendar.")
    recent: list[str] = Field(
        default_factory=list,
        description="Rebalances already passed, most recent last. Trimmed to "
                    "the `limit` most recent; `recent_total` says how many "
                    "there were.")
    recent_total: int = Field(
        default=0,
        description="Rebalances between the base date and `as_of`: the "
                    "length `recent` would have had before the `limit` trim, "
                    "so equal to it when nothing was trimmed. A client reads "
                    "these two together to tell 'these are all of them' from "
                    "'the last four of many'.")
    upcoming: list[str] = Field(
        default_factory=list,
        description="Scheduled rebalances after `as_of`, soonest first. "
                    "Trimmed to the `limit` soonest; `upcoming_total` says how "
                    "many were found.")
    upcoming_total: int = Field(
        default=0,
        description="Rebalances the lookahead projection found after `as_of`: "
                    "the length `upcoming` would have had before the `limit` "
                    "trim, not the number that will ever occur. The projection "
                    "runs a fixed few periods ahead and `limit` does not "
                    "extend it, so this is a bound on what was computed, not "
                    "on the schedule, which has no end.")


class PreviewRequest(BaseModel):
    """Body of `POST /indices/{id}/preview`, which previews the *saved* index."""
    as_of: str | None = Field(
        default=None,
        description="Date to evaluate the pipeline at, YYYY-MM-DD. Defaults "
                    "to the index's base date.")


class PreviewDocumentRequest(BaseModel):
    """Body of `POST /indices/preview`, which previews a document as supplied.

    The route for a draft. The by-id route reads what is stored, so while an
    editor holds unsaved changes its figures describe the old definition, with
    nothing on screen to say they are stale. This one previews exactly what was
    sent, so editing a rule updates the resolved figures without saving.
    """
    document: IndexDocument = Field(
        description="The definition to derive, saved or not.")
    as_of: str | None = Field(
        default=None,
        description="Date to evaluate the pipeline at, YYYY-MM-DD. Defaults "
                    "to the document's base date.")


class StageParam(BaseModel):
    """One setting of a stage, as a reader sees it."""
    label: str = Field(description="The setting's label, as its editor shows it.")
    value: str = Field(description="Its value, formatted with its unit.")


STAGE_TYPE_DESCRIPTION = "The stage's class, or its kind for a step that has none."
STAGE_SENTENCE_DESCRIPTION = ("One plain sentence of what the stage does with its "
                              "settings, to show as written.")


class PreviewStep(BaseModel):
    """One rung of the derivation waterfall.

    There is one of these per selection rule, in pipeline order, plus a first
    entry for the universe itself so the funnel starts from a stated total.
    """
    position: int = Field(description="0 is the universe; rules follow in order.")
    rule_id: str | None = Field(
        default=None, description="Rule responsible, or null for the universe row.")
    rule_type: str | None = Field(default=None, description="Rule class name.")
    remaining: int = Field(description="Constituents surviving after this step.")
    excluded: list[str] = Field(
        default_factory=list,
        description="Identifiers this step removed. Empty for the universe row.")
    # BN-328.
    type: str = Field(default="", description=STAGE_TYPE_DESCRIPTION)
    description: str = Field(default="", description=STAGE_SENTENCE_DESCRIPTION)
    params: list[StageParam] = Field(default_factory=list,
                                     description="Its settings, labelled and formatted.")


class PreviewAsset(BaseModel):
    """Per-asset outcome of the derivation.

    Two disjoint groups of fields, matching the two faces of a preview. The
    rule-provenance fields (`excluded_by`, `excluded_at`, `uncapped_weight`,
    `capped`) describe a walk down a pipeline and are null on a derived
    preview, which has no rules to attribute anything to. The derived fields
    (`source_weight`, `solved_weight`, `weight_delta`) describe a reallocation
    and are null on a rule-driven one. Neither group was overloaded to carry
    the other's meaning: a client reading `excluded_by` on a derived index
    would be reading an answer to a question nobody asked.
    """
    identifier: str
    included: bool = Field(description="Whether it reached the final index.")
    excluded_by: str | None = Field(
        default=None,
        description="Id of the first rule that excluded it. Null when included, "
                    "and always null on a derived preview.")
    excluded_at: int | None = Field(
        default=None, description="Waterfall position where it dropped out.")
    weight: float | None = Field(
        default=None,
        description="Final weight as a fraction: the capped pipeline weight on "
                    "a rule-driven preview, the solved weight on a derived "
                    "one. Null when the name is not held.")
    uncapped_weight: float | None = Field(
        default=None,
        description="Weight before capping, when the cap bound this name.")
    capped: bool = Field(default=False,
                         description="Whether this name sits at the cap.")
    source_weight: float | None = Field(
        default=None,
        description="Derived preview only: what the parent index published for "
                    "this name at the rebalance being previewed: the 'before'.")
    solved_weight: float | None = Field(
        default=None,
        description="Derived preview only: what the optimiser allocated it, "
                    "the 'after'. Equal to `weight`, and carried separately so "
                    "the before/after/delta triple reads as one row without a "
                    "client having to know which face it is on.")
    weight_delta: float | None = Field(
        default=None,
        description="Derived preview only: `solved_weight` minus "
                    "`source_weight`. What the constraints did to this name.")
    market_cap: float | None = Field(
        default=None,
        description="Price x shares outstanding at `resolved_date`, converted "
                    "into `market_cap_currency`, the index currency. Null when "
                    "the name has no price or share count, or no rate converts "
                    "it. Computed as `/data/reference` computes it.")
    free_float_market_cap: float | None = Field(
        default=None,
        description="`market_cap` x free float, in `market_cap_currency`. Null "
                    "when the free float is unknown or `market_cap` is null.")
    # BN-329.
    universe_weight: float | None = Field(
        default=None,
        description="Its share of the universe's total market cap on the preview "
                    "date. A universe has no weighting of its own, so this is its "
                    "free-float market cap over the universe's total where the index "
                    "weights by free-float market cap, its full market cap otherwise. "
                    "Null when it has no cap that day.")
    market_cap_local: float | None = Field(
        default=None,
        description="Price x shares outstanding, unconverted, in "
                    "`local_currency`.")
    free_float_market_cap_local: float | None = Field(
        default=None,
        description="`market_cap_local` x free float, in `local_currency`. "
                    "Null when the free float is unknown.")
    market_cap_currency: str | None = Field(
        default=None,
        description="ISO code the converted caps are in: the index currency.")
    local_currency: str | None = Field(
        default=None,
        description="ISO code the `_local` caps are in: the instrument's own "
                    "quote currency. Null when the name has no price.")
    priced_from: str | None = Field(
        default=None,
        description="The date of the close and share count behind the caps, "
                    "YYYY-MM-DD: the last print on or before `resolved_date`. "
                    "Null when the name has no price at all.")
    price_is_stale: bool | None = Field(
        default=None,
        description="Whether `priced_from` is more than 30 days before "
                    "`resolved_date`. Null when the name has no price at all.")
    # BN-325.
    reference: dict[str, Any] | None = Field(
        default=None,
        description="The reference columns asked for with `reference_fields`, keyed "
                    "in lower case, as they stood on this row's date. Null when "
                    "the name had no reference row then.")


class PreviewConstraint(BaseModel):
    """One constraint at the solved point: whether it bound, and its room.

    Every constraint appears, not only the binding ones. A binding constraint's
    slack is zero by definition, so a report of only those is a list of zeros;
    what a reader actually wants beside "this cap bound" is "and the turnover
    budget had four points of room left".
    """
    label: str = Field(
        description="The constraint's own description of itself, e.g. "
                    "'maximum weight 60.0000% on AAA'.")
    kind: str = Field(
        description="'eq' for an equality, 'ineq' for an inequality. An "
                    "equality is always binding.")
    slack: float = Field(
        description="Signed room at the solution: zero sits exactly on the "
                    "boundary, positive has room, negative would be a "
                    "violation and is never returned. Measured in `unit`, not "
                    "in a common currency: there is no shadow price here and "
                    "slacks of different constraints are not comparable.")
    unit: str = Field(
        description="What `slack` is measured in, declared by the constraint "
                    "class and also published by `/optimise/constraint-types`. "
                    "'fraction' means a proportion (of the portfolio for a "
                    "weight or turnover limit, of return for a return target) "
                    "and formats as a percentage; 'count' is a whole number of "
                    "names.")
    binding: bool = Field(
        description="Whether the solution sits on this constraint's boundary.")


class PreviewSolve(BaseModel):
    """What the optimiser did at one rebalance: the derived face of a preview.

    A derivation has no waterfall: the solve moves every weight at once rather
    than eliminating names in steps, so there are no rungs to show. This is the
    honest analogue: which parent snapshot was solved, under what, and which
    rules cost something.
    """
    source_index_id: str = Field(
        description="The parent index whose published weights were solved.")
    rebalance_date: str = Field(
        description="The parent snapshot this reports, YYYY-MM-DD: the latest "
                    "one on or before `as_of`. A derivation solves only at its "
                    "parent's rebalances, so an `as_of` between two of them "
                    "previews the composition actually in force on that day.")
    objective: str = Field(description="What the solve minimised.")
    binding: list[str] = Field(
        default_factory=list,
        description="Labels of the constraints the solution sits on: the "
                    "headline answer to 'what did my constraints do?'. Each "
                    "also appears in `constraints` with its slack.")
    constraints: list[PreviewConstraint] = Field(
        default_factory=list,
        description="Every constraint at the solution, binding or not.")


class PreviewResponse(BaseModel):
    """Response of `POST /indices/{id}/preview`, in one of its two faces.

    Exactly one of `steps` and `solve` is present, mirroring `pipeline` and
    `derivation` on the document the preview was built from: a rule-driven
    index answers with the waterfall, a derived one with the solve. `solve` is
    the discriminator, and it is the same discriminator the client already
    branches on one level up.

    Everything outside the pair is common to both: the resolved weights, their
    total, and one row per name.
    """
    index_id: str
    as_of: str = Field(
        description="The date the preview was asked for, YYYY-MM-DD, echoed "
                    "back unchanged. What the data was actually read from is "
                    "`resolved_date`, which is earlier whenever `as_of` fell "
                    "on a day the market was shut.")
    resolved_date: str | None = Field(
        default=None,
        description="The market session `as_of` resolved to, YYYY-MM-DD: the "
                    "latest one the data carries on or before it. A request "
                    "for a weekend or a holiday resolves back to the session "
                    "before it, which is the composition the index actually "
                    "held that day rather than an approximation of one. Equal "
                    "to `as_of` on a day the data has, and null only when "
                    "`as_of` falls outside the data's coverage altogether.")
    steps: list[PreviewStep] | None = Field(
        default=None,
        description="The derivation waterfall, one rung per selection rule. "
                    "Null on a derived index, which narrows nothing.")
    solve: PreviewSolve | None = Field(
        default=None,
        description="The optimisation at `as_of`. Null on a rule-driven index.")
    assets: list[PreviewAsset]
    weights: dict[str, float] = Field(
        description="Final weights as fractions, keyed by identifier.")
    total_weight: float = Field(
        description="Sum of the final weights; 1.0 for a non-empty index.")
    cap: float | None = Field(default=None,
                              description="Cap applied, as a fraction, if any. "
                                          "Always null on a derived preview, "
                                          "whose limits are constraints.")
    cap_redistributed: float = Field(
        default=0.0, description="Weight moved off capped names onto the rest.")

    @model_validator(mode="after")
    def _exactly_one_face(self) -> "PreviewResponse":
        """Refuse a response that is neither face, or both.

        The same discipline `IndexDocument` applies to `pipeline`/`derivation`,
        and for the same reason: a client discriminates on which one is
        present, so a response carrying both or neither is one it cannot read.
        Enforced on the response rather than trusted because the two faces are
        built by two different functions, and nothing else would notice a
        future third one that forgot to fill either in.
        """
        if (self.steps is None) == (self.solve is None):
            carried = "both" if self.steps is not None else "neither"

            raise ValueError(
                f"a preview carries either the rule waterfall (`steps`) or the "
                f"optimisation (`solve`), never both; this one carries "
                f"{carried}")

        return self


BENCHMARK_INDEX = "index"
BENCHMARK_IDENTIFIER = "identifier"


# What a benchmark can be: a stored index, or a series in the market data.
BENCHMARK_KINDS = ("index", "identifier")


class BenchmarkRef(BaseModel):
    """What to compare a backtest against.

    Distinct from the index being tracked. The tracked index measures
    replication accuracy; a benchmark measures relative performance against
    something the portfolio was never trying to replicate.
    """
    kind: Literal["index", "identifier"] = Field(
        description="'index' for a stored index definition, 'identifier' for a "
                    "market-data series.")
    id: str = Field(description="Index id, or market-data identifier.",
                    min_length=1)
    price_column: str = Field(
        default="CLOSE",
        description="Market-data column to read. Ignored when kind is 'index'.")


class RelativeMetricsPayload(BaseModel):
    """Performance against a benchmark, over their shared window."""
    reference: BenchmarkRef
    observations: int = Field(
        description="Aligned dates used, which may be fewer than either series "
                    "carried on its own.")
    start: str = Field(
        description="First date the portfolio and the benchmark **share**, as "
                    "a full ISO-8601 timestamp. Resolved: the two level series "
                    "are intersected before anything is measured, so this is "
                    "later than the backtest's own start whenever the "
                    "benchmark's history begins later. `observations` counts "
                    "the shared dates and `end` is the other end; the window "
                    "the backtest requested is not carried here.")
    end: str = Field(
        description="Last shared date, in the same full ISO-8601 form as "
                    "`start`, which is the other end. Resolved by the same "
                    "intersection: earlier than the backtest's own end "
                    "whenever the benchmark series stops first.")
    total_return: Pct
    benchmark_return: Pct
    excess_return: Pct = Field(
        description="Portfolio minus benchmark; also the tracking difference.")
    tracking_error: Pct = Field(
        description="Annualised standard deviation of return differences.")
    correlation: float
    beta: float
    level: SeriesPayload = Field(
        description="The benchmark, rebased to 100 on the shared window.")


class TypedSpec(BaseModel):
    """One configurable object: its type and its parameters.

    The types and what each accepts are listed by `GET /backtest/options`.
    """
    model_config = ConfigDict(extra="forbid")
    type: str = Field(description="The type's name, as `/backtest/options` lists it.")
    params: dict[str, Any] = Field(default_factory=dict,
                                   description="Its parameters, by name.")


class StrategySpec(BaseModel):
    """What the backtest holds.

    The path's index is the strategy's index: the one tracked, or the
    benchmark an active strategy is measured against.
    """
    model_config = ConfigDict(extra="forbid")
    type: str = Field(
        default="index",
        description="'index' (the index in full, the default), "
                    "'index_tracking' (through a `replication`) or 'active'.")
    replication: TypedSpec | None = Field(
        default=None, description="For index tracking: how the index is held.")
    signal: TypedSpec | None = Field(
        default=None, description="For an active strategy: what it believes.")
    construction: TypedSpec | None = Field(
        default=None,
        description="For an active strategy: how it builds its portfolio. "
                    "MaxAlpha with its default budget when null.")
    constraints: list[TypedSpec] = Field(
        default_factory=list,
        description="For an active strategy: what its portfolio must satisfy.")
    universe: list[Identifier] | None = Field(
        default=None,
        description="For an active strategy: the names it may hold. Null "
                    "means the benchmark's constituents.")
    screen: dict[str, Any] | None = Field(
        default=None,
        description="For an active strategy: a condition every holding must "
                    "pass, as an expression tree.")
    rebalancing: str = Field(
        default="MONTHLY",
        description="For an active strategy: WEEKLY, MONTHLY, QUARTERLY or "
                    "ANNUALLY.")
    lookback_days: int | None = Field(
        default=None, ge=2,
        description="For an active strategy: trading days its covariance is "
                    "estimated over; a year when null.")
    minimum_observations: int | None = Field(
        default=None, ge=2,
        description="For an active strategy: the fewest returns a name needs "
                    "to be measured; 126 when null.")


# The settings `equitise` takes, by type (BN-358). Published as a closed set
# of keys, so a client is told what is accepted rather than finding out.
EQUITISE_NUMBERS = ("roll_days", "roll_cost_bps", "dividend_yield", "multiplier", "band",
                    "cost_per_contract", "trading_cost_bps", "mispricing_bps",
                    "mispricing_half_life", "mispricing_seed")
EQUITISE_FLAGS = ("whole_contracts",)
# BN-409: identifiers of series in the data.
EQUITISE_TEXTS = ("underlying", "prices")
EquitiseSettings = Annotated[
    dict[str, Number | bool | str | None],
    WithJsonSchema({
        "type": "object",
        "properties": {
            **{name: {"anyOf": [{"type": "number"}, {"type": "null"}]}
               for name in EQUITISE_NUMBERS},
            **{name: {"type": "boolean"} for name in EQUITISE_FLAGS},
            **{name: {"anyOf": [{"type": "string"}, {"type": "null"}]}
               for name in EQUITISE_TEXTS},
        },
        "additionalProperties": False,
    }),
]


class CashBandSpec(BaseModel):
    """The shares of the portfolio the cash may move between before it is brought
    back to the cash buffer."""
    model_config = ConfigDict(extra="forbid")
    lower: Number = Field(ge=0.0, lt=1.0, description="The lowest share of the portfolio in "
                                                       "cash, a fraction.")
    upper: Number = Field(ge=0.0, lt=1.0, description="The highest share of the portfolio in "
                                                       "cash, a fraction.")


class ImplementationSpec(BaseModel):
    """How the strategy is carried out at the fund's size."""
    model_config = ConfigDict(extra="forbid")
    screens: list[TypedSpec] = Field(default_factory=list,
                                     description="Which names may be held.")
    caps: list[TypedSpec] = Field(default_factory=list,
                                  description="How much of each may be held.")
    minimum_position: dict[str, Number | None] | None = Field(
        default=None,
        description="Positions too small to keep: `value` (money, in the "
                    "portfolio's currency) and `weight` (a fraction).")
    impact: dict[str, Number] | None = Field(
        default=None,
        description="Market impact: `coefficient` and `lookback_days`. Null "
                    "for none.")
    execution: dict[str, Number | None] | None = Field(
        default=None,
        description="Execution limits: `participation` (a fraction of the "
                    "day's volume), `days` and `lookback_days`. Null to trade "
                    "every order on the rebalance day.")
    redistribution: str = Field(
        default="pro_rata",
        description="Where removed or capped weight goes: 'pro_rata' or 'cash'.")
    cash_buffer: Number = Field(
        default=0.0, ge=0.0, lt=1.0,
        description="The share of the portfolio kept in cash, a fraction.")
    invest_flows: str = Field(
        default="target",
        description="What money arriving between rebalances buys: 'target' "
                    "(the last rebalance's weights) or 'holdings'.")
    equitise: EquitiseSettings | None = Field(
        default=None,
        description="Index futures held on the uninvested cash, so the buffer "
                    "earns the index's return: `roll_days`, `roll_cost_bps`, "
                    "`dividend_yield` (null to estimate it), `multiplier` (the value "
                    "of an index point per contract, 50 by default), "
                    "`whole_contracts` (true by default), `band` (how far the "
                    "exposure may drift from the cash before the futures are resized, "
                    "as a share of the net assets; 0.0025 by default), "
                    "`cost_per_contract` (each contract traded, in the portfolio's currency), "
                    "`trading_cost_bps` (on the notional of each trade between rolls), "
                    "`underlying` (a market series the futures are on, when not the "
                    "fund's index), `prices` (a series of the held contract's prices) and "
                    "the assumed mispricing when there are none: `mispricing_bps` (its "
                    "standard deviation, 0 by default), `mispricing_half_life` (sessions, "
                    "10 by default) and `mispricing_seed`. "
                    "Null leaves the "
                    "cash as cash.")
    # BN-358.
    cash_band: CashBandSpec | None = Field(
        default=None,
        description="Checked every day between rebalances: cash above `upper` is "
                    "invested down to `cash_buffer`, and cash below `lower` raised back "
                    "up to it by selling pro rata. `lower` <= `cash_buffer` <= `upper`. "
                    "Null leaves the cash to the next rebalance.")

    @field_validator("equitise")
    @classmethod
    def _flags_only_where_they_belong(cls,
                                      value: dict[str, float | bool | str | None] | None
                                      ) -> dict[str, float | bool | str | None] | None:
        """The keys the published schema names, each of its own type."""
        # BN-358: the one flag among numbers, kept from loosening the rest.
        known = EQUITISE_NUMBERS + EQUITISE_FLAGS + EQUITISE_TEXTS

        for name, setting in (value or {}).items():
            if name not in known:
                raise ValueError(f"equitise takes {', '.join(known)}; not {name}.")

            if name in EQUITISE_TEXTS:
                if setting is not None and not isinstance(setting, str):
                    raise ValueError(f"equitise.{name} must be an identifier.")
                continue

            if isinstance(setting, str) or (name in EQUITISE_FLAGS) != isinstance(setting, bool):
                kind = "true or false" if name in EQUITISE_FLAGS else "a number"
                raise ValueError(f"equitise.{name} must be {kind}.")

        return value


class VehicleSpec(BaseModel):
    """How the money is held: a preset, with any settings laid over it.

    Settings merge over the preset's: a typed object (`pricing`) or a list
    (`limits`) replaces the preset's whole, a plain object (`market`) merges
    key by key, an omitted key keeps the preset's value, and null means none
    (refused on a setting that cannot be none). Money settings are in the
    portfolio's currency.
    """
    model_config = ConfigDict(extra="forbid")
    preset: str | None = Field(
        default=None,
        description="A preset's key from `/backtest/options`, or null for the "
                    "generic vehicle.")
    settings: dict[str, Any] = Field(
        default_factory=dict,
        description="The settings to change, by name. Only what differs from "
                    "the preset need be sent.")


class ModellingAssumptionsSpec(BaseModel):
    """What the run takes as given about markets and data. Every field is
    optional; an unset one takes the engine's default, which
    `/backtest/options` lists."""
    model_config = ConfigDict(extra="forbid")
    fx_policy: str | None = Field(
        default=None,
        description="The FX rate on a day a pair printed none: CARRY_FORWARD "
                    "or EXACT_DAY.")
    max_price_staleness_days: int | None = Field(
        default=None, ge=0,
        description="Calendar days a name may go without trading before it is "
                    "dropped as stale; 0 is no limit.")
    free_float_backfill_days: int | None = Field(
        default=None, ge=0,
        description="Calendar days a reported free float carries over blanks.")
    cash_rate: Number | None = Field(
        default=None, gt=-1.0, lt=1.0,
        description="The annual rate cash earns, a fraction, ACT/365.")
    risk_free_rate: Number | None = Field(
        default=None, gt=-1.0, lt=1.0,
        description="The annual rate the Sharpe ratio is measured against.")
    periods_per_year: int | None = Field(
        default=None, ge=1, description="How many periods make a year.")
    withholding_tax_rate: Number | None = Field(
        default=None, ge=0.0, lt=1.0,
        description="The share of each dividend withheld, a fraction.")
    volume_backfill_days: int | None = Field(
        default=None, ge=0,
        description="Calendar days a reported volume stands in for a blank one "
                    "under an execution limit.")
    min_annualised_rate_window: str | None = Field(
        default=None, pattern=r"^\d+[MYmy]$",
        description="The shortest window a rate compounded or scaled to a year, "
                    "such as the annualised return, is given over, as months or "
                    "years (6M, 1Y); 0M gives it over any.")
    min_annualised_ratio_window: str | None = Field(
        default=None, pattern=r"^\d+[MYmy]$",
        description="The same for a ratio scaled by the square root of a year, "
                    "such as the Sharpe ratio.")
    min_risk_days: int | None = Field(
        default=None, ge=2,
        description="The fewest daily returns a period's risk figures, such as a "
                    "name's volatility, beta, correlation and share of volatility "
                    "in its profile, are given over.")
    max_theme_score_age_days: int | None = Field(
        default=None, ge=0,
        description="The most calendar days a theme score is read for after its "
                    "date; past that, with no newer score, the name scores 0 on "
                    "the theme.")


class ShareClassSpec(BaseModel):
    """One share class of a backtest's fund: its own currency, fee and
    distribution policy, sharing the portfolio with the other classes."""
    # BN-314.
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, description="What the class is called, such as 'EUR H'.")
    currency: str | None = Field(
        default=None, pattern=r"^[A-Za-z]{3}$",
        description="The class's currency. Null is the portfolio's.")
    hedged: bool = Field(
        default=False,
        description="Whether it hedges its share of the assets into its currency with "
                    "a monthly forward. Needs a currency other than the portfolio's.")
    hedge_ratio: Number = Field(
        default=1.0, gt=0.0, le=2.0,
        description="The share of its net assets it hedges, as a fraction: 1 for all.")
    hedge_band: Number | None = Field(
        default=0.03, ge=0.0,
        description="How far the hedge ratio may drift between monthly rolls before "
                    "the forward is resized, as a fraction. Null resizes only at rolls.")
    hedge_cost_bps: Number = Field(
        default=0.0, ge=0.0,
        description="What trading its forwards costs, in basis points of the notional "
                    "each trade deals: all of it at a roll, the change at a resize.")
    management_fee_bps: Number | None = Field(
        default=None, ge=0.0,
        description="The class's annual management fee in basis points. Null is the "
                    "vehicle's.")
    distribution: str = Field(
        default="accumulating",
        description="'accumulating' keeps its income in the fund; 'distributing' pays "
                    "it out.")


class StrategyBacktestRequest(BaseModel):
    """Body of `POST /strategies/{strategy_id}/backtest`: everything a backtest
    needs that the stored strategy does not hold.

    Every field past the first five is optional, and a request without them
    runs exactly as one with only the dates, capital and cost does. The
    strategy and its implementation come from the stored strategy, so a body
    carrying either is refused.
    """
    # BN-313: the strategy and implementation moved to the stored strategy.
    model_config = ConfigDict(extra="forbid")
    start: str | None = Field(
        default=None,
        description="Start date, YYYY-MM-DD. Defaults to the index base date.")
    end: str | None = Field(default=None, description="End date, YYYY-MM-DD.")
    initial_capital: Number | dict[str, Number] = Field(
        default=1_000_000.0,
        description="The capital the fund starts with, in the portfolio's currency. With "
                    "share classes, by class name, each in its class's currency.")
    transaction_cost_bps: Number = Field(
        default=0.0, ge=0,
        description="Cost per trade in basis points of notional.")
    benchmark: BenchmarkRef | None = Field(
        default=None,
        description="Optional external benchmark. The tracked index is always "
                    "reported separately; this adds a second comparison.")
    currency: str | None = Field(
        default=None, pattern=r"^[A-Za-z]{3}$",
        description="The portfolio's currency. Null keeps it in the index's.")
    dividends: str = Field(
        default="reinvest",
        description="What happens to cash distributions: 'reinvest', 'cash' "
                    "or 'distribute'.")
    # BN-343.
    reinvest_into: str = Field(
        default="payer",
        description="Where reinvested dividends go: 'payer', the name that paid "
                    "each one, or 'holdings', the current holdings in proportion "
                    "to value.")
    modelling_assumptions: ModellingAssumptionsSpec | None = Field(
        default=None,
        description="What the run takes as given; each unset field takes the "
                    "engine's default.")
    flows: list[TypedSpec] | dict[str, list[TypedSpec]] = Field(
        default_factory=list,
        description="Money arriving and leaving, added together. Amounts are "
                    "in the portfolio's currency. With share classes, by class name, "
                    "each in its class's currency.")
    vehicle: VehicleSpec | None = Field(
        default=None, description="Null for a plain backtest, with no fee.")
    share_classes: list[ShareClassSpec] = Field(
        default_factory=list,
        description="The fund's share classes, sharing one portfolio. Empty runs one class "
                    "with the request's capital and flows, as without classes.")
    # BN-398.
    analysis: AnalysisRequestSpec | None = Field(
        default=None,
        description="What the run's analysis should give: reports, statistics and every "
                    "choice they make. Null for none; the run's analytics can be worked out "
                    "later.")


class BacktestRequest(StrategyBacktestRequest):
    """A backtest's settings with its strategy and implementation: what a
    stored strategy's run is built from. Not a request body of its own."""
    strategy: StrategySpec | None = Field(
        default=None, description="What is held; the index in full when null.")
    implementation: ImplementationSpec | None = Field(
        default=None,
        description="Screens, caps, costs and execution; none beyond stale "
                    "prices when null.")


class VehiclePreset(BaseModel):
    """One vehicle preset, with every setting resolved."""
    key: str = Field(description="What `vehicle.preset` takes.")
    name: str = Field(description="What the structure is called.")
    archetype: str = Field(
        description="'open_ended', 'exchange_traded' or 'generic'. A setting "
                    "whose `applies_to` names an archetype belongs only to it.")
    settings: dict[str, Any] = Field(
        description="Every setting as the preset fills it in, in the shape "
                    "`vehicle.settings` takes.")


class BacktestOptions(BaseModel):
    """Response of `GET /backtest/options`.

    Everything a backtest form needs, from the engine itself: each family's
    types with their fields (in the shape `/indices/rule-types` uses), the
    vehicle presets with their resolved settings, the settings' descriptors,
    the modelling assumptions with their defaults, and the closed choices.
    """
    screens: list[TypeSpec] = Field(description="For `implementation.screens`.")
    caps: list[TypeSpec] = Field(description="For `implementation.caps`.")
    flows: list[TypeSpec] = Field(description="For `flows`.")
    pricing: list[TypeSpec] = Field(description="For a vehicle's `pricing`.")
    limits: list[TypeSpec] = Field(description="For a vehicle's `limits`.")
    replications: list[TypeSpec] = Field(description="For `strategy.replication`.")
    signals: list[TypeSpec] = Field(description="For `strategy.signal`.")
    constructions: list[TypeSpec] = Field(description="For `strategy.construction`.")
    replication_constraints: list[TypeSpec] = Field(
        description="For `OptimisedReplication.constraints`: the optimiser's "
                    "constraints, the same catalogue `GET /optimise/constraint-types` "
                    "serves.")
    active_constraints: list[TypeSpec] = Field(
        description="For `strategy.constraints`.")
    presets: list[VehiclePreset] = Field(
        description="Every preset, `generic` first: the vehicle used when "
                    "`preset` is null.")
    vehicle_settings: list[ParameterSpec] = Field(
        description="What `vehicle.settings` accepts; `applies_to` marks the "
                    "exchange-traded ones.")
    market_settings: list[ParameterSpec] = Field(
        description="What an ETF's `market` setting accepts.")
    implementation_settings: list[ParameterSpec] = Field(
        description="The implementation's plain settings: `minimum_position`, "
                    "`impact` and `execution` fields, `redistribution`, "
                    "`cash_buffer` and `invest_flows`.")
    run_settings: list[ParameterSpec] = Field(
        description="The run's own settings: `start`, `end`, `initial_capital`, "
                    "`transaction_cost_bps`, `currency`, `dividends` and `benchmark`.")
    share_class_settings: list[ParameterSpec] = Field(
        description="What each of `share_classes` takes.")
    modelling_assumptions: list[ParameterSpec] = Field(
        description="Each modelling assumption, with the engine's default as "
                    "its `default`.")
    choices: dict[str, list[str]] = Field(
        description="Closed sets: 'dividends', 'strategy', 'rebalancing', "
                    "'redistribution', 'invest_flows' and 'fx_policy'.")


class BacktestValidation(BaseModel):
    """Response of `POST /strategies/{strategy_id}/backtest/validate`."""
    valid: bool = Field(description="False when any finding is an error.")
    settings: dict[str, Any] | None = Field(
        default=None,
        description="What would run, fully resolved, in the shape a run's "
                    "`settings` takes. Null when the request is not valid.")
    findings: list["Finding"] = Field(
        default_factory=list,
        description="Every problem, each at its field's dotted path, such as "
                    "'vehicle.settings.pricing.params.threshold'.")


class ConcentrationPayload(BaseModel):
    """How concentrated a weight vector is."""
    herfindahl: float = Field(description="Sum of squared weights.")
    effective_assets: float = Field(
        description="1/HHI: how many equally weighted names would be as "
                    "concentrated. Lower than the raw count whenever weights "
                    "are uneven.")
    top_weights: dict[str, float] = Field(
        description="Combined weight of the largest N, keyed by N.")
    largest: float = Field(description="Largest single weight.")
    constituents: int


class DriftPayload(BaseModel):
    """How far weights moved between two rebalances."""
    total_absolute: float = Field(description="Sum of absolute weight changes.")
    maximum: float = Field(description="Largest single move.")
    worst: str = Field(description="Constituent that moved most.")
    turnover: float = Field(
        description="Half the total: the one-way trading needed to return to "
                    "target, since every overweight funds an underweight.")
    since: str = Field(description="The rebalance drifted from.")


class OverviewView(BaseModel):
    """Response of `GET /strategies/{strategy_id}/overview`."""
    strategy_id: str = Field(description="The strategy whose latest run this reads.")
    index_id: str = Field(description="The index the strategy holds.")
    name: str
    start: str = Field(
        description="First date the stored run's level series covers, "
                    "YYYY-MM-DD, the same form `CompareView.start` uses. "
                    "Resolved from the data rather than requested: it is "
                    "**later than the index's `base_date`** whenever the price "
                    "store does not reach back that far, so labelling it as "
                    "the base date shows a different figure from the one the "
                    "definition carries. `end` is the other end of the same "
                    "series; the window the backtest was asked for is not "
                    "published here.")
    end: str = Field(
        description="Last date the stored run's level series covers, "
                    "YYYY-MM-DD, in the same form as `start`. Resolved from "
                    "the data: earlier than the end the backtest requested "
                    "whenever the price store stops short of it. `start` is "
                    "the other end.")
    observations: int
    rebalances: int
    last_rebalance: str
    metrics: BacktestMetrics
    concentration: ConcentrationPayload
    level: SeriesPayload


class ConstituentRow(BaseModel):
    """One constituent's row in the weights table.

    Everything a row needs is here, so the table renders from one response
    rather than joining three. The two weights are the point: `raw_weight` is
    what the weighting scheme produced, `weight` is what survived the cap, and
    the difference is what capping moved.
    """
    identifier: str
    weight: float = Field(description="Applied weight, after any cap.")
    raw_weight: float = Field(
        description="Weight before capping. Equal to `weight` on an uncapped "
                    "index, and the only way to see what the cap cost.")
    capped: bool = Field(
        default=False,
        description="Whether this name was held at the cap on this rebalance.")
    shares_outstanding: float | None = Field(
        default=None,
        description="The company's shares outstanding on this date, from "
                    "market data. Deliberately NOT the number of shares the "
                    "index holds: that is a different figure needing a "
                    "divisor and a notional, and naming this one `shares` "
                    "would let the two be confused silently.")
    delta_since_rebalance: float | None = Field(
        default=None,
        description="Held weight minus target weight, for this name, as of "
                    "`as_of`. Null when `as_of` is the rebalance date itself: "
                    "the weights were just set, so nothing has drifted and a "
                    "zero would claim a measurement rather than its absence.")
    risk_contribution: float | None = Field(
        default=None,
        description="This name's share of the index's annualised volatility, "
                    "in the same units. Populated only when `risk=true` was "
                    "requested; null also when the risk model has no estimate "
                    "for this constituent, which `risk.uncovered` lists.")
    active_weight: float | None = Field(
        default=None,
        description="Weight minus the benchmark's, when a `benchmark` was "
                    "given. Negative is an underweight.")
    active_risk_contribution: float | None = Field(
        default=None,
        description="This name's share of tracking error. **Can be negative**: "
                    "an underweight that hedges an overweight genuinely "
                    "reduces tracking error, and hiding that behind an "
                    "absolute value would misreport what the index is doing.")
    # BN-325.
    reference: dict[str, Any] | None = Field(
        default=None,
        description="The reference columns asked for with `reference_fields`, keyed "
                    "in lower case, as they stood on this row's date. Null when "
                    "the name had no reference row then.")


class RiskPayload(BaseModel):
    """How the index's volatility divides among its holdings.

    Contributions sum to `volatility` exactly rather than approximately: the
    decomposition is an identity, so a client can show the parts and the whole
    without them disagreeing.
    """
    volatility: float = Field(
        description="Annualised volatility of the covered holdings, at the "
                    "weights they are actually held.")
    covered_weight: float = Field(
        description="Fraction of the index the figure speaks for. Below 1.0 "
                    "when the model has no estimate for some constituent; the "
                    "covered names keep their real weights rather than being "
                    "renormalised, which would restate the portfolio.")
    uncovered: list[str] = Field(
        default_factory=list,
        description="Constituents with no estimate, usually for want of "
                    "history. Listed rather than only counted, so a reader "
                    "sees which names are missing.")
    window_start: str | None = Field(
        default=None,
        description="First date of the **run's own** level series, YYYY-MM-DD: "
                    "the span the price fetch behind this estimate was given, "
                    "not the dates prices came back on. It does not narrow: "
                    "when the store covers less, the covariance is estimated "
                    "from fewer observations and this still reports the run's "
                    "span, so it is a bound rather than a measurement. Null "
                    "when the run carries no level series. `window_end` is the "
                    "other end, and `active_risk.window_start` is this same "
                    "window; both come from the run, not from a query.")
    window_end: str | None = Field(
        default=None,
        description="Last date of the run's own level series, YYYY-MM-DD, on "
                    "the same terms as `window_start`, which is the other end: "
                    "a bound given to the price fetch, unchanged by what the "
                    "store actually held.")


class ActiveRiskPayload(BaseModel):
    """How tracking error against a benchmark divides among active positions.

    Contributions sum to `tracking_error` exactly, the same identity the total
    decomposition satisfies, on active weights rather than holdings.
    """
    benchmark: str = Field(description="Index the comparison is against.")
    tracking_error: float = Field(
        description="Annualised volatility of the active position.")
    covered_weight: float = Field(
        description="Share of *gross* active weight the model covers. Gross "
                    "because active weights sum to roughly zero, so a plain "
                    "sum would say nothing about coverage.")
    uncovered: list[str] = Field(
        default_factory=list,
        description="Names with no estimate, from either side.")
    contributions_not_held: dict[str, float] = Field(
        default_factory=dict,
        description="Contributions from benchmark constituents the index does "
                    "not hold. They have no row in the weights table but are "
                    "often the largest active positions there are, so omitting "
                    "them would hide the biggest sources of tracking error.")
    window_start: str | None = Field(
        default=None,
        description="First date of the **run's own** level series, YYYY-MM-DD: "
                    "the span the price fetch behind this estimate was given, "
                    "not the dates prices came back on. It does not narrow: "
                    "when the store covers less, the covariance is estimated "
                    "from fewer observations and this still reports the run's "
                    "span, so it is a bound rather than a measurement. Null "
                    "when the run carries no level series. `window_end` is the "
                    "other end.")
    window_end: str | None = Field(
        default=None,
        description="Last date of the run's own level series, YYYY-MM-DD, on "
                    "the same terms as `window_start`, which is the other end: "
                    "a bound given to the price fetch, unchanged by what the "
                    "store actually held.")


class WeightsView(BaseModel):
    """Response of `GET /strategies/{strategy_id}/weights`."""
    strategy_id: str = Field(description="The strategy whose latest run this reads.")
    index_id: str = Field(description="The index the strategy holds.")
    as_of: str = Field(description="Date asked about.")
    rebalance_date: str = Field(
        description="Rebalance in force on that date. An index holds the "
                    "weights set at its last rebalance until the next one, so "
                    "this is usually earlier than `as_of`.")
    announced_date: IsoDate | None = Field(
        default=None,
        description="When that composition was published, if earlier than "
                    "`rebalance_date`. Null when the index has no lag.")
    weights: dict[str, float]
    rows: list[ConstituentRow] = Field(
        default_factory=list,
        description="Per-constituent detail, heaviest first. Carries the same "
                    "applied weights as `weights`, which is kept because "
                    "charts and concentration maths want a mapping while a "
                    "table wants ordered rows.")
    concentration: ConcentrationPayload
    drift: DriftPayload | None = Field(
        default=None,
        description="Movement since the previous rebalance. Null at the first, "
                    "where there is nothing to have drifted from.")
    capped: list[str] = Field(default_factory=list)
    cap: float | None = None
    cap_redistributed: float = 0.0
    risk: RiskPayload | None = Field(
        default=None,
        description="The volatility decomposition, when `risk=true` was "
                    "requested. Null otherwise: estimating a covariance over "
                    "every constituent is the pane's whole cost, and nobody "
                    "should pay it without asking.")
    active_risk: ActiveRiskPayload | None = Field(
        default=None,
        description="The tracking-error decomposition, when a `benchmark` "
                    "index was named alongside `risk=true`.")


class ContributionPayload(BaseModel):
    """One constituent's share of the index return."""
    asset_id: str
    contribution: float
    average_weight: float
    total_return: float
    # BN-325.
    reference: dict[str, Any] | None = Field(
        default=None,
        description="The reference columns asked for with `reference_fields`, keyed "
                    "in lower case, as they stood on this row's date. Null when "
                    "the name had no reference row then.")


class AttributionView(BaseModel):
    """Response of `GET /strategies/{strategy_id}/attribution`.

    Contributions are Carino-linked, so they sum to the compounded total return
    rather than approximately to it. `residual` is reported regardless and
    should sit at machine epsilon; anything larger means an assumption broke
    upstream, which is worth surfacing rather than rounding away.
    """
    strategy_id: str = Field(description="The strategy whose latest run this reads.")
    index_id: str = Field(description="The index the strategy holds.")
    requested_start: str | None = Field(
        default=None,
        description="The window's first date **as asked for**, YYYY-MM-DD: the "
                    "`start` query echoed back unchanged, or the run's own "
                    "first date when the query was omitted, which is what the "
                    "window then defaulted to. It does not resolve (no data "
                    "moves it), so it is the field to label a range with. "
                    "`start` is the resolved counterpart and is a trading day "
                    "later. Null only when the query was omitted and the run "
                    "carries no level series to default from. `requested_end` "
                    "is the other end.")
    requested_end: str | None = Field(
        default=None,
        description="The window's last date as asked for, YYYY-MM-DD, on the "
                    "same terms as `requested_start`, which is the other end: "
                    "the `end` query echoed unchanged, or the run's own last "
                    "date when none was given. `end` is the resolved "
                    "counterpart.")
    start: str = Field(
        description="First date a contribution was computed for, as a full "
                    "ISO-8601 timestamp. Resolved, and **one trading day later "
                    "than the window's own first date**: a period's return is "
                    "earned by the weight held at its start, so the first date "
                    "in the window has no complete period behind it and is "
                    "dropped. `requested_start` carries the window that was "
                    "asked for, in YYYY-MM-DD; this is not that date. `end` is "
                    "the other end.")
    end: str = Field(
        description="Last date a contribution was computed for, in the same "
                    "full ISO-8601 form as `start`. Resolved: the latest date "
                    "the run covers at or before the requested `end`, which "
                    "`requested_end` echoes. `start` is the other end.")
    periods: int
    total_return: float
    contributions: list[ContributionPayload]
    residual: float
    reconciles: bool
    cap_drag: float | None = Field(
        default=None,
        description="Capped return minus uncapped. Null on an uncapped index: "
                    "reporting 0.0 would claim capping happened and made no "
                    "difference.")
    cost_drag: float | None = Field(
        default=None,
        description="Direct effect of transaction costs. Null at zero cost.")


class AssetView(BaseModel):
    """Response of `GET /strategies/{strategy_id}/assets/{identifier}`."""
    strategy_id: str = Field(description="The strategy whose latest run this reads.")
    index_id: str = Field(description="The index the strategy holds.")
    identifier: str
    weight_history: dict[str, float] = Field(
        description="Rebalance date -> this name's applied weight. Only the "
                    "rebalances it was actually in.")
    raw_weight_history: dict[str, float] = Field(
        default_factory=dict,
        description="The same dates -> the weight before capping, so the "
                    "drilldown can show what the cap did to this name over "
                    "time. Carried alongside `weight_history`, which stays the "
                    "applied series.")
    rebalances_held: int
    total_return: float | None = Field(
        default=None,
        description="The name's total return over the run's analysis window, "
                    "dividends and corporate actions included, in the "
                    "portfolio's currency, as `GET /strategies/{strategy_id}/"
                    "instrument` gives it. Null with `figures_unavailable` when "
                    "the run cannot give it.")
    index_return: float | None = Field(
        default=None,
        description="The comparator's total return over the same window.")
    excess_return: float | None = Field(
        default=None,
        description="`total_return` less the comparator's return over the days the name "
                    "has a return: `index_return` for a name held throughout.")
    tracking_error: float | None = Field(
        default=None,
        description="Against the comparator, on the returns `basis` names.")
    correlation: float | None = Field(default=None, description="With the comparator.")
    beta: float | None = Field(default=None, description="Against the comparator.")
    observations: int = Field(
        default=0,
        description="How many of the name's returns the figures are measured on.")
    against: str | None = Field(
        default=None,
        description="The comparator the figures are measured against: the one the run "
                    "tracks.")
    basis: str | None = Field(
        default=None,
        description="The returns the figures are measured on: 'daily'.")
    start: str | None = Field(default=None, description="The window's first day.")
    end: str | None = Field(default=None, description="The window's last day.")
    figures_unavailable: str | None = Field(
        default=None,
        description="Why a figure is null, when one is: the run predates the names' "
                    "returns being kept, say, or never held the name.")
    price: SeriesPayload = Field(
        description="The name's close, in its own currency.")
    currency: str | None = Field(
        default=None,
        description="The currency `total_return`, `index_return` and "
                    "`excess_return` are measured in: the portfolio's.")
    price_currency: str | None = Field(
        default=None,
        description="The currency `price` is in: the name's own, from its "
                    "latest reference record. Null when no currency is on "
                    "record for it, in which case its prices are taken to be "
                    "in the index's currency.")


class CompareEntry(BaseModel):
    """One strategy's latest run within a comparison, on the shared window."""
    strategy_id: str = Field(description="The strategy.")
    total_return: float
    level: SeriesPayload = Field(
        description="Rebased to 100 on the first shared date, so lines start "
                    "together and the comparison is of shape, not scale.")


class CompareView(BaseModel):
    """Response of `GET /strategies/compare`."""
    strategy_ids: list[str] = Field(description="The strategies compared, as asked.")
    start: str = Field(
        description="First date **every** run in `strategy_ids` covers, "
                    "YYYY-MM-DD: the intersection of their level series, not "
                    "the earliest start among them. Resolved: one index whose "
                    "history begins later moves this forward for all of them, "
                    "which is why each entry's level is rebased from here. "
                    "Nothing was requested (`GET /strategies/compare` takes only "
                    "`ids`), so there is no window to echo. `end` is the other "
                    "end of the same shared span.")
    end: str = Field(
        description="Last date every index covers, YYYY-MM-DD. Resolved by the "
                    "same intersection as `start`, which is the other end: one "
                    "index whose run stops early pulls this back for all of "
                    "them.")
    observations: int = Field(
        description="Dates every index covers. Fewer than any one of them "
                    "carries alone whenever their spans differ.")
    entries: list[CompareEntry]


class FlowPayload(BaseModel):
    """One day's flow, as the run dealt it."""
    date: str = Field(description="YYYY-MM-DD.")
    amount: float = Field(
        description="Paid in (positive) or out (negative), in the portfolio's "
                    "currency.")
    nav_per_unit: float = Field(description="The day's NAV per unit, before it.")
    units: float = Field(description="Units created (positive) or cancelled.")
    dealing_price: float = Field(
        description="The price per unit dealt at, after the vehicle's pricing.")
    adjustment: float = Field(
        description="What the dealing investors paid into the fund through "
                    "the price or a levy, in the portfolio's currency.")
    creation_units: float | None = Field(
        default=None, description="For an ETF, the creation units; null otherwise.")


class HedgePayload(BaseModel):
    """One trade of a hedged class's forward."""
    date: str = Field(description="YYYY-MM-DD.")
    reason: str = Field(description="Why it was made: 'fx hedge'.")
    kind: str = Field(description="What it did: 'open', 'roll' (a new month) or 'band' "
                                  "(the hedge ratio left its band).")
    notional: float = Field(description="The new forward's notional, in the portfolio's "
                                        "currency.")
    rate: float = Field(description="Its contracted rate, class currency per unit of "
                                    "the portfolio's.")
    settled: float = Field(description="What the old forward settled for, in the "
                                       "class's currency; 0 when one was opened.")


class ShareClassMetrics(BaseModel):
    """A class's figures against the index in its currency: converted for an
    unhedged class, hedged the same way for a hedged one."""
    total_return: Pct = Field(description="Per unit, with what it paid out added back.")
    tracking_difference: Pct | None = Field(
        default=None, description="Its total return less its benchmark's.")
    tracking_error: Pct | None = Field(
        default=None, description="Of its daily returns against its benchmark's, "
                                  "annualised.")


class ShareClassPayload(BaseModel):
    """One share class's record of a run. Its money is in its own currency, and
    its series share `level`'s dates."""
    name: str = Field(description="The class's name.")
    currency: str = Field(description="The currency its figures are in.")
    hedged: bool = Field(description="Whether it hedged into that currency.")
    distribution: str = Field(description="'accumulating' or 'distributing'.")
    management_fee_bps: float = Field(description="Its fee, in basis points a year.")
    net_assets: SeriesPayload = Field(description="Its net assets at each day's end.")
    # BN-479: book_net_assets before 0.11.0.
    base_net_assets: SeriesPayload = Field(
        description="The same in the fund's base currency, which add up to the fund's "
                    "across the classes.")
    units: SeriesPayload = Field(description="Its units outstanding.")
    nav_per_unit: SeriesPayload = Field(description="Its NAV per unit.")
    fees: SeriesPayload = Field(description="The fee it accrued each day.")
    fees_paid: float = Field(description="Its fees over the run.")
    distributions: SeriesPayload = Field(description="What it paid out each day.")
    distributions_paid: float = Field(description="What it paid out over the run.")
    flows: list[FlowPayload] = Field(description="Its own flows as dealt.")
    hedge_value: SeriesPayload | None = Field(
        default=None, description="Its forward's value each day, in its currency; null "
                                  "for an unhedged class.")
    hedges: list[HedgePayload] = Field(
        default_factory=list, description="Each trade of its hedge.")
    metrics: ShareClassMetrics


class MarketPayload(BaseModel):
    """An ETF's quotes on the exchange, on `level`'s dates."""
    market_price: SeriesPayload
    premium: SeriesPayload = Field(description="Over NAV, a fraction; negative "
                                               "for a discount.")
    spread: SeriesPayload = Field(description="Full bid-ask, a fraction of the price.")
    bid: SeriesPayload
    ask: SeriesPayload


class ComparatorFigures(BaseModel):
    """A comparator's own figures over a run's window, defined as a run's are."""
    total_return: Pct = Field(description="Over the window, from its first day's level.")
    annualised_return: Pct | None = Field(
        description=f"The total return a year; {RATE_BLANK}.")
    volatility: Pct = Field(description="Of its daily returns, annualised.")
    sharpe_ratio: float | None = Field(
        description="The annualised return in excess of the risk-free rate, over the "
                    f"volatility; {RATIO_BLANK}.")
    max_drawdown: Pct = Field(description="Its largest fall from a peak.")
    hit_rate_monthly: Pct | None = Field(
        default=None, description="The share of calendar months with a positive return.")


class RelativeFigures(BaseModel):
    """A run against a comparator over the same window."""
    relative_return: Pct = Field(description="The run's total return less the comparator's.")
    annualised_relative_return: Pct | None = Field(
        description=f"The run's annualised return less the comparator's; {RATE_BLANK}.")
    tracking_error: Pct | None = Field(
        default=None, description="Of the daily return differences, annualised.")
    information_ratio: float | None = Field(
        default=None, description="The annualised relative return over the tracking error.")
    correlation: float | None = Field(default=None, description="Of the daily returns.")
    beta: float | None = Field(default=None, description="Of the run's daily returns on the "
                                                         "comparator's.")
    hit_rate_monthly: Pct | None = Field(
        default=None, description="The share of calendar months the run beat the comparator.")


class ComparisonPayload(BaseModel):
    """A run against one comparator: the comparator's own figures and the
    run's relative to it, over the days both have."""
    id: str = Field(description="The index id, or the market-data identifier.")
    kind: str = Field(description="'index' or 'identifier'.")
    start: str = Field(description="The window's first day, YYYY-MM-DD.")
    end: str = Field(description="Its last day, YYYY-MM-DD.")
    observations: int = Field(description="Its days.")
    level: SeriesPayload = Field(description="The comparator rebased to 100 on the window's "
                                             "first day.")
    own: ComparatorFigures = Field(description="The comparator's own figures.")
    relative: RelativeFigures = Field(description="The run against it.")


class ComparisonsPayload(BaseModel):
    """A run against each of its comparators; null where it has none."""
    index: ComparisonPayload | None = Field(
        default=None,
        description="The index the run tracked, or an active strategy's benchmark "
                    "index. Its relative figures agree with the run's tracking error "
                    "and tracking difference.")
    benchmark: ComparisonPayload | None = Field(
        default=None, description="The request's external benchmark.")


class PeriodFigures(BaseModel):
    """A run's figures over one calendar period."""
    total_return: Pct = Field(description="From the previous period's close.")
    volatility: Pct = Field(description="Of its daily returns, annualised.")
    sharpe_ratio: float | None = Field(
        description="Its annualised return in excess of the risk-free rate, over the "
                    f"volatility; {RATIO_BLANK}, as each quarter and month is.")
    max_drawdown: Pct = Field(description="Its largest fall from a peak within the period.")
    positive_days: Pct = Field(description="The share of its days with a positive return.")


class PeriodComparison(BaseModel):
    """A comparator over one period: its own figures and the run's against it."""
    own: ComparatorFigures = Field(description="The comparator's own figures.")
    relative: RelativeFigures = Field(description="The run against it.")


class PeriodRow(BaseModel):
    """One calendar period of a run."""
    period: str = Field(description="'2025', '2025 Q3' or '2025-07'.")
    start: str = Field(description="Its first day in the run, YYYY-MM-DD.")
    end: str = Field(description="Its last day in the run, YYYY-MM-DD.")
    strategy: PeriodFigures = Field(description="The run's figures.")
    index: PeriodComparison | None = Field(
        default=None, description="Against its index; null when the run has none.")
    benchmark: PeriodComparison | None = Field(
        default=None, description="Against its benchmark; null when the run has none.")


class PeriodsView(BaseModel):
    """Response of `GET /strategies/{strategy_id}/periods`."""
    strategy_id: str = Field(description="The strategy whose latest run this reads.")
    index_id: str = Field(description="The index the strategy holds.")
    frequency: str = Field(description="'annual', 'quarterly' or 'monthly'.")
    periods: list[PeriodRow] = Field(
        description="Each calendar period in order, the first from the run's start and "
                    "each later one from the previous period's close, so they compound "
                    "to the whole run.")


class SwapResetPayload(BaseModel):
    """One reset of a synthetic fund's swap."""
    date: str = Field(description="YYYY-MM-DD.")
    settled: float = Field(
        description="The swap's value paid in cash, in the portfolio's currency: received "
                    "by the fund when positive, paid by it when negative; 0 when it "
                    "opened.")
    reason: str = Field(description="'limit' (its value owed to the fund reached the "
                                    "exposure limit), 'rebalance' or 'flows'.")
    notional: float = Field(description="The notional it was reset to, the fund's net "
                                        "assets, in the portfolio's currency.")


class FuturesRollPayload(BaseModel):
    """One roll of a fund's index futures to the next contract."""
    date: str = Field(description="YYYY-MM-DD.")
    expiry: str = Field(description="The new contract's expiry, YYYY-MM-DD.")
    contracts: float = Field(
        description="Contracts held of it, so the contracts times the price times the "
                    "multiplier is the notional. Whole unless the run holds fractional "
                    "contracts.")
    price: float = Field(description="The new contract's price, at fair value.")
    multiplier: float = Field(default=1.0, description="The value of one index point per "
                                                       "contract, in the portfolio's currency.")
    notional: float = Field(description="The exposure carried into it, in the portfolio's "
                                        "currency.")
    cost: float = Field(description="What the roll cost, paid from cash.")
    dividend_yield: Pct = Field(description="The dividend yield it was priced with.")


class ReplicationPayload(BaseModel):
    """What a replication did at one rebalance."""
    date: str = Field(description="YYYY-MM-DD.")
    holdings: int = Field(description="How many names the weights hold.")
    tracking_error: float | None = Field(
        default=None, description="Ex-ante, annualised; null when not estimated.")
    unmeasured: list[str] = Field(
        default_factory=list,
        description="Names held at their index weight for want of history.")
    weights: dict[str, float] = Field(description="The weights traded to.")


class ActiveStepPayload(BaseModel):
    """What an active strategy did at one rebalance."""
    date: str = Field(description="YYYY-MM-DD.")
    tracking_error: float = Field(description="Ex-ante, annualised.")
    active_share: float = Field(
        description="Half the summed absolute differences from the benchmark.")
    weights: dict[str, float] = Field(description="The weights traded to.")
    risk_contributions: dict[str, float] = Field(
        default_factory=dict,
        description="Each holding's share of the portfolio's variance, adding up "
                    "to one over the names the construction placed.")
    exposures: dict[str, float] = Field(
        default_factory=dict,
        description="What the construction reports, such as a factor tilt's "
                    "active exposure to each factor. Empty for most.")


class RebalanceStepPayload(BaseModel):
    """What the implementation's stages did at one rebalance."""
    date: str = Field(description="YYYY-MM-DD.")
    removed: dict[str, str] = Field(
        default_factory=dict, description="Name -> the screen that removed it.")
    capped: dict[str, float] = Field(
        default_factory=dict, description="Name -> the weight it was capped at.")
    cash_weight: float = Field(
        default=0.0, description="The share of the portfolio the weights leave in cash.")


class BacktestRunResult(BaseModel):
    """Result payload of a completed backtest job.

    Every series here derives from the same NAV, rebased to 100: `returns` is
    the level's percentage change, `drawdown` is the level against its running
    peak, and `annual_returns` compound back to the total. A client that
    recomputes any of them lands on these numbers exactly.
    """
    level: SeriesPayload = Field(description="Portfolio value, rebased to 100.")
    currency: str | None = Field(
        default=None,
        description="The portfolio's currency, which `total_costs` and "
                    "`initial_capital` are in: the index's. Null on a run "
                    "saved before this was recorded, whose portfolio was in USD.")
    returns: SeriesPayload = Field(description="Period returns of `level`.")
    drawdown: SeriesPayload = Field(
        description="Level against its running peak; 0 at a new high.")
    annual_returns: dict[str, float] = Field(
        description="Calendar year -> return. Compounds to total_return.")
    # Named `benchmark_level` before BN-155; renamed because the tracked index
    # and the benchmark of record are different comparators, and this series
    # is the former.
    index_level: SeriesPayload = Field(
        description="The tracked index, rebased to 100 on the same axis. Not "
                    "the external benchmark, which is `benchmark`.")
    metrics: BacktestMetrics
    benchmark: RelativeMetricsPayload | None = Field(
        default=None,
        description="Comparison against the requested external benchmark, if "
                    "one was given. Null otherwise; `metrics.tracking_error` "
                    "still reports replication accuracy against the tracked "
                    "index either way.")
    rebalances: list[RebalanceSnapshot] = Field(
        default_factory=list,
        description="Composition at each rebalance. Everything the view "
                    "endpoints say about weights, attribution and individual "
                    "names is derived from these, so a run is readable without "
                    "recalculating the index. Daily weights are deliberately "
                    "absent: they are reconstructed from these and the prices, "
                    "and storing one per name per day would multiply the "
                    "payload by the number of trading days to save an "
                    "inexpensive calculation.")
    total_costs: float = Field(
        default=0.0,
        description="Transaction costs paid across the run, for the cost drag.")
    initial_capital: float = Field(
        default=0.0, description="Capital the simulation started with.")
    price_gaps: list[PriceGapPayload] = Field(
        default_factory=list, description=PRICE_GAPS_DESCRIPTION)
    rebalance_pricing: list[RebalancePricingPayload] = Field(
        default_factory=list, description=REBALANCE_PRICING_DESCRIPTION)
    # BN-272: what ran, and what strategies, flows and vehicles produce.
    settings: dict[str, Any] | None = Field(
        default=None,
        description="What ran, fully resolved: the strategy and index, the "
                    "dates it ran over, capital, trading cost and benchmark, the "
                    "strategy's settings and implementation, flows, vehicle (preset "
                    "and every setting), share classes, modelling assumptions, "
                    "currency and dividend policy. Null on a run saved before it "
                    "was recorded.")
    nav_per_unit: SeriesPayload | None = Field(
        default=None,
        description="NAV per unit on `level`'s dates. With flows `level` is "
                    "this series rebased, so a flow is not drawn as a gain.")
    units: SeriesPayload | None = Field(
        default=None, description="Units outstanding on `level`'s dates.")
    flows: list[FlowPayload] = Field(
        default_factory=list, description="Each flow as dealt. Empty without flows.")
    fees_paid: float = Field(
        default=0.0,
        description="The vehicle's management fee paid, in the portfolio's currency.")
    market: MarketPayload | None = Field(
        default=None, description="An ETF's exchange quotes. Null otherwise.")
    replication: list[ReplicationPayload] = Field(
        default_factory=list,
        description="For index tracking, what the replication did at each "
                    "rebalance. Empty otherwise.")
    active: list[ActiveStepPayload] = Field(
        default_factory=list,
        description="For an active strategy, what it did at each rebalance. "
                    "Empty otherwise.")
    rebalance_steps: list[RebalanceStepPayload] = Field(
        default_factory=list,
        description="What the implementation's stages did at each rebalance.")
    unfilled: list[UnfilledOrderPayload] = Field(
        default_factory=list, description="Orders not filled in full.")
    # BN-314.
    share_classes: list[ShareClassPayload] = Field(
        default_factory=list,
        description="Each share class's record, in the request's order. Empty without "
                    "share classes.")
    hedge_value: SeriesPayload | None = Field(
        default=None,
        description="The hedged classes' forwards together, in the portfolio's currency; "
                    "null without a hedged class.")
    # BN-356.
    dividends_receivable: SeriesPayload | None = Field(
        default=None,
        description="The dividends the fund is owed at the end of each day, in the portfolio's "
                    "currency: gone ex, not yet paid, net of withholding tax. The NAV "
                    "includes them. Null for a run that is never owed one.")
    # BN-315.
    swap_value: SeriesPayload | None = Field(
        default=None,
        description="A synthetic fund's swap's value each day, in the portfolio's currency: "
                    "owed to the fund when positive. The NAV includes it. Null for any "
                    "other fund.")
    counterparty_exposure: SeriesPayload | None = Field(
        default=None,
        description="What a synthetic fund would lose if its swap counterparty failed, "
                    "as a fraction of NAV each day. Null for any other fund.")
    swap_resets: list[SwapResetPayload] = Field(
        default_factory=list, description="Each reset of a synthetic fund's swap.")
    futures_notional: SeriesPayload | None = Field(
        default=None,
        description="The exposure a fund's index futures carried each day, in the "
                    "portfolio's currency, 0 before they open: a futures-based fund's, or "
                    "one equitising its cash buffer. Null for any other fund.")
    futures_exposure: SeriesPayload | None = Field(
        default=None,
        description="The same as a fraction of NAV. Null for any other fund.")
    futures_rolls: list[FuturesRollPayload] = Field(
        default_factory=list, description="Each roll of the futures to the next contract.")
    # BN-323.
    # BN-398.
    analytics: AnalyticsBlock | None = Field(
        default=None,
        description="The run's analysis, when one was asked for: each statistic once, each "
                    "report as a list of statistic ids, and the run's large tables to read "
                    "on their own.")
    comparisons: ComparisonsPayload = Field(
        default_factory=ComparisonsPayload,
        description="The run against its index and its benchmark, each with the "
                    "comparator's own figures over the run's window.")


ResultT = TypeVar("ResultT")


# Generic since BN-172. Before this, `result` was `Any` and the whole backtest
# run payload crossed the wire undeclared: no client could generate a type for
# it and no spec refresh could tell them it had changed.
class JobStatusOf(BaseModel, Generic[ResultT]):
    """State of one background job, generic over its result payload.

    Generic so that every kind of job can publish the shape of the thing it
    returns.

    Not used as a response model directly: the parametrisations below are,
    and `JobStatus` is the untyped one.
    """
    job_id: str = Field(description="The job's id: poll GET /jobs/{job_id}, "
                                    "or watch it on the event socket.")
    kind: str = Field(description="What the job is, e.g. 'backtest'.")
    status: str = Field(
        description="pending, running, succeeded, failed or cancelled. The "
                    "last three are terminal.")
    progress: float = Field(description="Fraction complete, 0.0 to 1.0.")
    message: str = Field(default="", description="Latest progress message.")
    result: ResultT | None = Field(
        default=None,
        description="Present only once the job has succeeded; null otherwise.")
    # BN-199: `error` was a bare string until then, which left the job path
    # the one place a deliberate refusal and a crash looked alike. Jobs that
    # failed before it are migrated to UNCLASSIFIED_FAILURE.
    error: "ErrorDetail | None" = Field(
        default=None,
        description="Failure reason, when status is failed; null otherwise. "
                    "The same `{code, message, detail}` a non-2xx response "
                    "carries, and the same schema, so a failed job branches "
                    "on `error.code` exactly as an HTTP error does. A job "
                    "recorded by an older engine carries UNCLASSIFIED_FAILURE: "
                    "its message was recorded, its code was not, and the "
                    "migration does not guess one.")


# The name and the shape are unchanged from before BN-172, deliberately:
# `JobStatus` is already a published schema a client generates from, so the
# generic arrived as a new base rather than by renaming this to
# `JobStatus_Any_`.
class JobStatus(JobStatusOf[Any]):
    """State of one background job, with an untyped result.

    Used for a listing, which mixes kinds, and as the fallback arm of
    `AnyJobStatus` for a kind nothing models yet.
    """


class BacktestJobStatus(JobStatusOf[BacktestRunResult]):
    """A `backtest:{strategy_id}` job. `result` is the run payload."""


class OptimisationJobStatus(JobStatusOf[OptimisationRunResult]):
    """An `optimise:{run_id}` job. `result` is the solved portfolio."""


class RenderJobStatus(JobStatusOf[RenderResult]):
    """A `render:{render_id}` job. `result` describes the rendered document."""


class RiskModelJobStatus(JobStatusOf[RiskModelView]):
    """A `risk:{model_id}` job. `result` is the estimated model."""


# BN-399.
class AnalyticsJobStatus(JobStatusOf[AnalyticsBlock]):
    """An `analytics:{strategy_id}` job. `result` is the latest run's analysis,
    whole: what was kept with it and what was worked out now."""


# BN-236.
class LoadResult(BaseModel):
    """Result payload of a completed `load:{store_id}` job."""
    store_id: str = Field(description="The store now being served.")
    name: str = Field(description="Its display name.")
    identifiers: int = Field(description="Distinct identifiers in its market "
                                         "data.")
    start: str | None = Field(default=None,
                              description="Earliest date held, ISO 8601.")
    end: str | None = Field(default=None,
                            description="Latest date held, ISO 8601.")


class LoadJobStatus(JobStatusOf[LoadResult]):
    """A `load:{store_id}` job. `result` describes the store now served."""


# BN-237.
class GenerateResult(BaseModel):
    """Result payload of a completed `generate:{store_id}` job."""
    store_id: str = Field(description="The new store's id.")
    name: str = Field(description="Its display name.")
    path: str = Field(description="The folder the engine wrote it to.")
    activated: bool = Field(description="Whether the engine is now serving "
                                        "it.")


class GenerateJobStatus(JobStatusOf[GenerateResult]):
    """A `generate:{store_id}` job. `result` describes the new store."""


# BN-240.
class RefreshResult(BaseModel):
    """Result payload of a completed `refresh:{store_id}` job."""
    store_id: str = Field(description="The store refreshed.")
    name: str = Field(description="Its display name.")
    action: Literal["extend", "reread", "download"] = Field(
        description="What the refresh did: extended synthetic data, read a "
                    "folder or database again, or downloaded from Yahoo "
                    "Finance.")
    end: str | None = Field(
        default=None,
        description="The last date the store holds now, ISO 8601, when "
                    "known.")
    rows_added: int | None = Field(
        default=None,
        description="For a download, the market rows added. Null otherwise.")
    served: bool = Field(
        description="Whether the engine now serves the refreshed data. True "
                    "when the store was the one being served.")


class RefreshJobStatus(JobStatusOf[RefreshResult]):
    """A `refresh:{store_id}` job. `result` says what changed."""


# The response of `GET /jobs/{job_id}`: one arm per job kind, so a client reads
# a real type off `result` instead of casting against nothing.
#
# A plain union rather than a pydantic discriminated one, and that is forced
# rather than chosen: `Field(discriminator="kind")` needs each arm to pin the
# field to a `Literal`, but a kind carries its subject — `backtest:my-index`,
# `refresh:my-data` — so the discriminating value is the *prefix*, which pydantic
# cannot express. Reshaping the kind strings would break a public contract
# that clients already read, so the union discriminates by shape: the arms
# have disjoint required fields, every modelled payload is exactly its model's
# dump, and `JobStatus` last catches any kind not yet modelled with its result
# passed through verbatim.
#
# No OpenAPI `discriminator` keyword is emitted either, which is a separate
# decision from the one above and a deliberate one: a `discriminator` without a
# `mapping` means "the value names the schema", and `backtest:TECH10` names no
# schema. Generators that act on the keyword emit a narrowing that then fails
# at runtime on exactly the payloads it was meant to handle — a lie that costs
# a client more than the silence does. Do not add it without a `mapping`, and a
# `mapping` cannot be written while the value carries a subject.
AnyJobStatus = (BacktestJobStatus
                | OptimisationJobStatus
                | RenderJobStatus
                | RiskModelJobStatus
                | AnalyticsJobStatus
                | LoadJobStatus
                | GenerateJobStatus
                | RefreshJobStatus
                | JobStatus)


class JobCollection(TolerantCollection):
    """Response of `GET /jobs`.

    Untyped results on purpose: a listing spans every kind at once, so the
    per-kind arms buy a client nothing it can use without reading `kind`
    anyway. `GET /jobs/{job_id}` is where the typed result lives.
    """
    jobs: list[JobStatus]


class DatasetCoverage(BaseModel):
    """What the loaded data actually spans, for one dataset."""
    dataset: str = Field(description="'market' or 'reference'.")
    configured: bool = Field(description="Whether this dataset is loaded.")
    identifiers: int = Field(description="Distinct identifiers present.")
    start: str | None = Field(default=None,
                              description="Earliest date held, ISO 8601.")
    end: str | None = Field(default=None, description="Latest date held, ISO 8601.")
    cache_age: float | None = Field(
        default=None,
        description="Seconds since this dataset was last loaded or "
                    "refreshed. "
                    "Null when the dataset is not loaded at all, which is a "
                    "different statement from 'loaded and never refreshed'.")
    last_refreshed: str | None = Field(
        default=None,
        description="When this dataset was last loaded or refreshed, ISO "
                    "8601. "
                    "Carried alongside the age because an age is only "
                    "meaningful at the instant it was read, and a client "
                    "holding a response for a minute needs the timestamp.")
    frequency: str = Field(
        default="static",
        description="How often this dataset is expected to change: 'daily', "
                    "'static' or 'event'. The engine's definition of what "
                    "stale means, so a client renders staleness from this "
                    "rather than from thresholds of its own.")
    stale_after_seconds: float | None = Field(
        default=None,
        description="Age beyond which this dataset should read as stale. "
                    "Published so the mapping from frequency to a duration "
                    "lives in one place; null means the question does not "
                    "apply, as for static data.")
    source: str | None = Field(
        default=None,
        description="Where the data was loaded from, e.g. 'synthetic', "
                    "'yfinance', 'local'. Null when a fetcher was assembled "
                    "in-process and nothing recorded a provenance.")
    field_count: int = Field(
        default=0,
        description="Data columns this dataset holds, excluding the "
                    "identifier and date keys.")
    cache_size_bytes: int | None = Field(
        default=None,
        description="Bytes the backing store occupies on disk. Null when the "
                    "data did not come from a store, in which case it has no "
                    "size to report rather than a size of zero.")


class CoverageResponse(BaseModel):
    """Response of `GET /data/coverage`."""
    datasets: list[DatasetCoverage]
    identifiers_union: int = Field(
        default=0,
        description="Distinct identifiers across every dataset. Not the sum "
                    "of the per-dataset counts: a name present in both market "
                    "and reference data would otherwise be counted twice, and "
                    "'assets covered' would exceed the universe.")
    cache_size_bytes: int | None = Field(
        default=None,
        description="Total bytes on disk for the whole store. Null when no "
                    "store backs this process.")


class ErrorDetail(BaseModel):
    """The body of an error envelope."""
    code: str = Field(
        description="Stable machine-readable code; safe to branch on.")
    message: str = Field(description="Human-readable summary.")
    detail: dict[str, Any] | None = Field(
        default=None,
        description=("Structured context, e.g. the offending field or rule. An "
                     "UNEXPECTED_CALCULATION_FAILURE additionally carries "
                     "'original_type': the class name of the exception that "
                     "failed, so a crash can be told apart from a refusal "
                     "without reading a server log."))


class ErrorEnvelope(BaseModel):
    """Every non-2xx response uses this shape."""
    error: ErrorDetail
