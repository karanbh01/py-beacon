# src/beacon/analysis/reports/context.py
"""
What a run's statistics are worked out from: the run, the choices the
analysis makes, and each analysis of it, built the first time a statistic
asks for it.

    context = Context(run, options, source)
    context.performance_of("index").headline()
    context.relative("benchmark").regression()

A statistic asks the context for what it needs; one the run cannot give,
such as a comparator it does not have, raises `Unavailable` saying why.
"""
# BN-398.
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import Any

import pandas as pd

from ...data.base import as_of_position
from ...data.fetcher import DataFetcher
from ...exceptions import CalculationError, DataNotFoundError
from ...strategy.factors import Factor, default_factors
from ..attribution.analytics import Attribution
from ..class_panels import CLASS_DAYS
from ..data import RunData
from ..panels import CHARACTERISTICS, RATES
from ..performance import style_store
from ..performance.analytics import PerformanceAnalytics
from ..performance.comparisons import aligned
from ..performance.crises import NAMED_CRISES, CrisisAnalytics
from ..performance.portfolio import PORTFOLIOS, PortfolioAnalytics
from ..performance.regimes import RegimeAnalytics
from ..performance.relative_analytics import RelativeAnalytics
from ..risk import factor_store, macro_store, risk_store, theme_store
from ..risk.concentration import ConcentrationAnalytics
from ..risk.contributions import RiskOverTime
from ..risk.factors import FactorAnalytics
from ..risk.liquidity import LiquidityAnalytics
from ..risk.macro_returns import MacroReturns
from ..risk.macro_risk import MacroRisk
from ..risk.thematic_risk import ThematicRisk
from ..risk.theme_returns import ThemeReturns
from ..risk.var import RiskOfLoss
from .options import BENCHMARK, INDEX, NAMED, OPTIMISED, AnalysisOptions
from .statistics import (
    NO_BENCHMARK,
    NO_DATA_STORE,
    NO_DOLLAR_RATE,
    NO_INDEX,
    NO_SHARE_CLASSES,
    RUN_PREDATES,
    Unavailable,
)

FUND = "fund"
CLASS = "class/"
USD = "USD"

# The comparators, in the order their figures are given.
COMPARATORS = (INDEX, OPTIMISED, BENCHMARK)


class Context:
    """A run and every analysis of it a statistic can read.

    Args:
        run: The run.
        options: The choices the analysis makes.
        source: The data store the run was made from, which factor,
            liquidity and risk figures read; None when it is not loaded.
        factors: The factors risk and attribution use; the defaults when
            None.
        folder: Where a stored run is kept: its factor work is read from
            there when it was kept for these factors.
    """

    def __init__(self,
                 run: RunData,
                 options: AnalysisOptions | None = None,
                 source: DataFetcher | None = None,
                 factors: Sequence[Factor] | None = None,
                 folder: Path | None = None):
        self.run = run
        self.options = options or AnalysisOptions()
        self.source = source
        self.factors = list(factors) if factors is not None else None
        self.folder = folder
        self._kept: dict[tuple[Any, ...], Any] = {}

    def kept(self,
             key: tuple[Any, ...],
             build: Callable[[], Any]) -> Any:
        """What *build* gives, worked out once under *key*, so statistics
        read from the same call share it."""
        if key not in self._kept:
            self._kept[key] = build()

        return self._kept[key]

    # -- performance -------------------------------------------------------

    @cached_property
    def performance(self) -> PerformanceAnalytics:
        """The fund's performance."""
        return PerformanceAnalytics(self.run, self.options.window)

    @cached_property
    def comparators(self) -> list[str]:
        """The comparators the run has, in order."""
        return [name for name in COMPARATORS if name in self.run.comparators]

    @cached_property
    def tracked(self) -> str | None:
        """The comparator relative figures are measured against: the one
        asked for, else the optimised index when the run solved one, else
        the index; None when the run has none of them."""
        chosen = self.options.window.tracked or (OPTIMISED if OPTIMISED in self.comparators
                                                  else INDEX)

        return chosen if chosen in self.comparators else None

    def require(self,
                comparator: str) -> str:
        """*comparator*, or `Unavailable` when the run lacks it."""
        if comparator not in self.comparators:
            raise Unavailable(NO_BENCHMARK if comparator == BENCHMARK else NO_INDEX)

        return comparator

    def require_tracked(self) -> str:
        """The tracked comparator, or `Unavailable` when the run has none."""
        if self.tracked is None:
            raise Unavailable(NO_BENCHMARK if self.options.window.tracked == BENCHMARK
                              else NO_INDEX)

        return self.tracked

    @cached_property
    def classes(self) -> list[str]:
        """The run's share classes, by name; none for a run without them."""
        days = self.run.tables.get(CLASS_DAYS) if CLASS_DAYS in self.run.tables else None

        return [] if days is None or days.empty else list(pd.unique(days["CLASS"].astype(str)))

    def portfolios(self) -> list[str]:
        """Every portfolio a figure of returns is given for: the fund, each
        comparator and each share class."""
        return [FUND, *self.comparators, *(CLASS + name for name in self.classes)]

    def performance_of(self,
                       name: str) -> PerformanceAnalytics:
        """The performance of portfolio *name*: the fund, a comparator, or a
        share class (``class/<name>``)."""
        if name == FUND:
            return self.performance

        return self._performances[name] if name in self._performances else self._built(name)

    @cached_property
    def _performances(self) -> dict[str, PerformanceAnalytics]:
        return {}

    def _built(self,
               name: str) -> PerformanceAnalytics:
        if name.startswith(CLASS):
            returns = self._class_returns(name[len(CLASS):])
        else:
            levels = self.run.comparators[self.require(name)]
            returns = aligned(self.run.returns, levels)[1]

        run = RunData.of_returns(returns, self.run.periods_per_year, self.run.risk_free_rate,
                                 currency=self.run.currency)
        found = PerformanceAnalytics(run, replace(self.options.window, tracked=None))
        self._performances[name] = found

        return found

    def _class_returns(self,
                       name: str) -> pd.Series:
        """A share class's daily returns: its NAV per unit, with what it
        paid out added back."""
        if name not in self.classes:
            raise Unavailable(NO_SHARE_CLASSES)

        days = self.run.tables[CLASS_DAYS]
        own = days[days["CLASS"].astype(str) == name]
        nav = own["NAV_PER_UNIT"].astype(float)
        paid = (own["DISTRIBUTIONS"].astype(float) / own["UNITS"].astype(float)).fillna(0.0)
        returns = ((nav + paid) / nav.shift(1) - 1.0).fillna(0.0)
        returns.index = pd.DatetimeIndex(returns.index)

        return returns

    def relative(self,
                 comparator: str | None = None) -> RelativeAnalytics:
        """The fund against *comparator*: the tracked one when None."""
        name = self.require(comparator) if comparator is not None else self.require_tracked()

        if name not in self._relatives:
            self._relatives[name] = RelativeAnalytics(self.run, name, self.options.window)

        return self._relatives[name]

    @cached_property
    def _relatives(self) -> dict[str, RelativeAnalytics]:
        return {}

    def market(self) -> str:
        """The comparator crises and regimes are read from."""
        chosen = self.options.crises.market or (BENCHMARK if BENCHMARK in self.comparators
                                                else INDEX)

        return self.require(chosen)

    @cached_property
    def crises(self) -> CrisisAnalytics:
        """The run's crises, against the tracked comparator."""
        named = NAMED_CRISES if self.options.crises.episodes == NAMED else None

        return CrisisAnalytics(self.run, self.require_tracked(), self.market(),
                               threshold=self.options.crises.threshold, named=named,
                               settings=self.options.window)

    @cached_property
    def regimes(self) -> RegimeAnalytics:
        """The run's regimes, against the tracked comparator."""
        return RegimeAnalytics(self.run, self.require_tracked(), self.market(),
                               settings=self.options.window)

    # -- portfolio ---------------------------------------------------------

    @cached_property
    def portfolio(self) -> PortfolioAnalytics:
        """The run's portfolio figures."""
        return PortfolioAnalytics(self.run)

    # -- risk --------------------------------------------------------------

    def require_source(self) -> DataFetcher:
        """The data store, or `Unavailable` when it is not loaded."""
        if self.source is None:
            raise Unavailable(NO_DATA_STORE)

        return self.source

    @cached_property
    def factor_analytics(self) -> FactorAnalytics:
        """The run's factor exposures, returns and betas: as kept with a
        stored run for these factors, else worked out when first read."""
        found = FactorAnalytics(self.run, self.require_source(), self.factors)

        if self.folder is not None:
            factor_store.restore(found, self.folder)

        return found

    def keep_work(self,
                  folder: Path) -> bool:
        """Keep the factor work this context did with the run in *folder*,
        so a later analysis of it does not do it again, and, when it fitted
        the risk model, each name's expected risk at every rebalance
        (`name_risk`); False when it did none, or its factors cannot be
        kept."""
        # BN-481: the style box at each rebalance, worked out here so a
        # name's profile never places every name held again.
        kept = self._keep_style(folder)

        if "factor_analytics" not in self.__dict__:
            return kept

        kept = factor_store.keep(self.factor_analytics, folder) or kept
        kept = self._keep_themes(folder) or kept
        kept = self._keep_macro(folder) or kept

        # BN-470: when the analysis fitted the risk model, the rebalances it
        # did not fit are fitted here, so a name's profile never waits.
        if "risk_over_time" in self.__dict__ and self.risk_over_time.models.estimated():
            kept = risk_store.keep(self.rebalance_risk, self._factors(),
                                   self.options.risk_model.settings(), folder) or kept

        return kept

    @cached_property
    def theme_returns(self) -> ThemeReturns:
        """The run's theme returns, beside its factor returns: as kept with a
        stored run for these themes, else worked out when first read."""
        found = ThemeReturns(self.factor_analytics, self.options.theme)

        if self.folder is not None:
            theme_store.restore(found, self.folder)

        return found

    def _keep_themes(self,
                     folder: Path) -> bool:
        """Keep the theme returns with the run in *folder*, worked out here
        when the data scores names on the themes; False when it does not, or
        they cannot be measured."""
        # BN-490: as the risk model's rebalances are (BN-470), so a name's
        # profile never waits for them.
        themes = self.theme_returns

        try:
            if themes._returns is None and themes.has_scores():
                themes.theme_returns()
        except (CalculationError, DataNotFoundError):
            return False

        return theme_store.keep(themes, folder)

    @cached_property
    def macro_returns(self) -> MacroReturns:
        """The run's weekly macro returns, the market's and each macro
        factor's: as kept with a stored run for these factors, else worked
        out when first read."""
        # BN-499: the market is the thematic model's, read only when needed,
        # so a run whose data has no macro series never measures it.
        found = MacroReturns(self.run, self.require_source(), self.options.macro,
                             self._market_returns)

        if self.folder is not None:
            macro_store.restore(found, self.folder)

        return found

    def _market_returns(self) -> pd.Series:
        """The market's daily return, as the thematic model measures it."""
        return self.theme_returns.market_returns()

    def _keep_macro(self,
                    folder: Path) -> bool:
        """Keep the macro returns with the run in *folder*, worked out here
        when the data has a macro factor's series; False when it has none,
        or they cannot be measured."""
        macro = self.macro_returns

        try:
            if macro._returns is None and macro.available():
                macro.macro_returns()
        except (CalculationError, DataNotFoundError):
            return False

        return macro_store.keep(macro, folder)

    @cached_property
    def thematic_risk(self) -> ThematicRisk:
        """The run's expected risk from the thematic model, on its theme
        returns over the rolling window before each rebalance, the window a
        name's theme betas are fitted over."""
        # BN-500: its models are estimated when first asked for and kept
        # here, as the factor model's are; not kept with a stored run, as
        # no name's profile reads them.
        options = self.options

        return ThematicRisk(self.theme_returns, window=options.rolling.window,
                            half_life=options.theme.half_life,
                            shrinkage=options.betas.shrinkage,
                            sector_field=options.exposures.sector_field)

    @cached_property
    def macro_risk(self) -> MacroRisk:
        """The run's expected risk from the macro model, on its weekly macro
        returns over the macro options' weeks to each rebalance, the weeks a
        name's macro betas are fitted over."""
        # BN-501: as the thematic model's, estimated when first asked for
        # and not kept with a stored run.
        options = self.options

        return MacroRisk(self.macro_returns, self.factor_analytics, weeks=options.macro.weeks,
                         half_life=options.macro.half_life, shrinkage=options.betas.shrinkage,
                         sector_field=options.exposures.sector_field)

    @cached_property
    def loss(self) -> RiskOfLoss:
        """The run's value at risk, expected shortfall and stress windows."""
        return RiskOfLoss(self.run, self.options.window)

    @cached_property
    def risk_over_time(self) -> RiskOverTime:
        """The run's expected and measured risk."""
        return RiskOverTime(self.factor_analytics, settings=self.options.risk_model.settings())

    @cached_property
    def rebalance_risk(self) -> dict[str, pd.DataFrame]:
        """Each name's expected risk and its risk model's exposures at each
        rebalance (`beacon.analysis.risk.risk_store`): as kept with a stored
        run for this risk model, else worked out."""
        settings = self.options.risk_model.settings()

        if self.folder is not None:
            kept = risk_store.restore(self._factors(), settings, self.folder)

            if kept is not None:
                return kept

        return risk_store.rebalance_risk(self.risk_over_time)

    @cached_property
    def rebalance_style(self) -> dict[str, pd.DataFrame]:
        """Where each name held sat in the style box at each rebalance
        (`beacon.analysis.performance.style_store`): as kept with a stored
        run for these style settings, else worked out.

        Raises:
            Unavailable: If the run was kept before its characteristics
                were, or a rebalance has no dollar rate for its caps.
        """
        settings = self.options.style

        if self.folder is not None:
            kept = style_store.restore(settings, self.folder)

            if kept is not None:
                return kept

        snapshots = self.run.tables.get(CHARACTERISTICS)

        if snapshots is None:
            raise Unavailable(RUN_PREDATES)

        weights = {book: self.portfolio.weights(book) for book in PORTFOLIOS}

        return style_store.rebalance_positions(snapshots, weights, settings, self.usd_rate)

    def usd_rate(self,
                 day: pd.Timestamp) -> float:
        """A US dollar in the run's currency on *day*: 1 for a dollar run,
        else the rate the run kept, else the data store's.

        Raises:
            Unavailable: If neither has the rate.
        """
        if self.run.currency == USD:
            return 1.0

        rates = self.run.tables.get(RATES)

        if rates is not None and USD in rates.columns:
            kept = rates[USD].dropna()
            position = as_of_position(kept.index, day)

            if position is not None:
                return float(kept.iloc[position])

        if self.source is not None:
            found = self.source.fetch_fx_rates(USD, self.run.currency,
                                               end_date=str(day.date())).dropna()

            if not found.empty:
                return float(found.iloc[-1])

        raise Unavailable(NO_DOLLAR_RATE)

    def _keep_style(self,
                    folder: Path) -> bool:
        """Keep the style box at each rebalance with the run in *folder*;
        False when the run cannot place its names."""
        try:
            tables = self.rebalance_style
        except Unavailable:
            return False

        return style_store.keep(tables, self.options.style, folder)

    @property
    def name_risk(self) -> pd.DataFrame:
        """Each name's contribution to and share of the fund's expected
        volatility, and of its expected tracking error against each
        comparator, at each rebalance."""
        return self.rebalance_risk[risk_store.TABLE]

    @property
    def name_exposures(self) -> pd.DataFrame:
        """The risk model's exposures of each name at each rebalance."""
        return self.rebalance_risk[risk_store.EXPOSURES]

    def _factors(self) -> list[Factor]:
        """The factors the analysis measures, as its factor work is keyed."""
        return list(self.factors) if self.factors is not None else default_factors()

    @cached_property
    def concentration(self) -> ConcentrationAnalytics:
        """The run's concentration; by risk only when the data store is
        loaded."""
        return ConcentrationAnalytics(self.run, self.risk_over_time if self.source is not None
                                      else None, self.options.window)

    @cached_property
    def liquidity(self) -> LiquidityAnalytics:
        """How fast the run's portfolios could be sold."""
        options = self.options.liquidity

        return LiquidityAnalytics(self.run, self.require_source(),
                                  participation=options.participation,
                                  lookback_days=options.lookback_days)

    # -- attribution -------------------------------------------------------

    @cached_property
    def attribution(self) -> Attribution:
        """The run's attribution."""
        return Attribution(self.run)

    def window(self) -> tuple[Any, Any]:
        """The analysis window's start and end, None where open."""
        return self.options.window.start, self.options.window.end
