# src/beacon/strategy/__init__.py
"""
Strategies: what a backtest holds, whatever the vehicle that holds it.

A bare index definition passed to `Backtest.run` is tracked in full.
`IndexTracking` holds an index another way: through an optimised subset or a
stratified sample (see `beacon.strategy.tracking`), synthetically, through a
substitute basket and a total return swap (see `beacon.strategy.synthetic`),
or through cash and rolled index futures (see `beacon.strategy.futures`).
`ActiveStrategy` builds its own portfolio from a signal, against a benchmark
(see `beacon.strategy.active`).
"""
from .active import ActiveStep, ActiveStrategy
from .allocations import (
    BlackLitterman,
    MaximumDiversification,
    MaximumSharpe,
    MinimumVariance,
    RiskParity,
)
from .base import StrategyContext
from .constraints import (
    ActiveConstraint,
    ActiveProblem,
    ActiveShare,
    HoldingsLimit,
    RelativePositionBounds,
    RelativeSectorBounds,
    TrackingErrorBudget,
    TurnoverLimit,
)
from .constructions import Construction, FactorTilts, MaxAlpha, MeanVariance, TopN
from .factors import Factor, default_factors
from .futures import FuturesReplication, IndexFutures
from .signals import FieldSignal, FunctionSignal, Growth, Momentum, ReturnOnEquity, Signal
from .synthetic import UCITS_EXPOSURE_LIMIT, SwapTerms, SyntheticReplication
from .tracking import (
    FullReplication,
    IndexTracking,
    OptimisedReplication,
    Replication,
    ReplicationStep,
    SampledReplication,
)

__all__ = [
    "UCITS_EXPOSURE_LIMIT",
    "ActiveConstraint",
    "ActiveProblem",
    "ActiveShare",
    "ActiveStep",
    "ActiveStrategy",
    "BlackLitterman",
    "Construction",
    "Factor",
    "FactorTilts",
    "FieldSignal",
    "FullReplication",
    "FunctionSignal",
    "FuturesReplication",
    "Growth",
    "HoldingsLimit",
    "IndexFutures",
    "IndexTracking",
    "MaxAlpha",
    "MaximumDiversification",
    "MaximumSharpe",
    "MeanVariance",
    "MinimumVariance",
    "Momentum",
    "OptimisedReplication",
    "RelativePositionBounds",
    "RelativeSectorBounds",
    "Replication",
    "ReplicationStep",
    "ReturnOnEquity",
    "RiskParity",
    "SampledReplication",
    "Signal",
    "StrategyContext",
    "SwapTerms",
    "SyntheticReplication",
    "TopN",
    "TrackingErrorBudget",
    "TurnoverLimit",
    "default_factors",
]
