# src/beacon/analysis/risk/shrinkage.py
"""
A name's regression betas shrunk toward its sector's (Vasicek).

A single name's betas from a regression on its own returns are noisy. Each
is shrunk toward the average of the betas of the names in its sector:

    b_shrunk = (1 - k) b_own + k b_sector
    k = se^2 / (se^2 + tau^2)

``se`` is the standard error of the name's own beta, ``b_sector`` the mean
of its peers' own betas and ``tau^2`` how much true betas differ within the
sector: the variance of the peers' betas (over n - 1) less the mean of their
squared standard errors, floored at 0. A precise beta (small ``se``) barely
moves; a noisy one moves most of the way to the sector's. With ``tau^2`` 0
every beta is the sector's average, and a beta with no standard error (a
regressor that never moved) keeps its own.

Every coefficient is shrunk, the market's included, each on its own; the
intercept is not. A name's peers are the names of the universe in its sector
with enough returns to fit, each regressed on the same regressors over the
same window. A name with no sector, or whose sector has fewer than three
peers with betas, is shrunk toward every name of the universe, its ``tau^2``
measured over them all; with fewer than two, it keeps its own betas.

    shrunk_betas(regressors, returns, sectors, window)   # every name at once
    name_betas(regressors, returns, names, window, sectors)   # own, or shrunk
    SectorTargets(regressors, returns, universe, sectors, window).target(day, name)
"""
# BN-498. Agreed with Karan on 2026-12-01.
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

# The fewest peers with betas a sector needs to be shrunk toward.
FEWEST_PEERS = 3
# The regressors' days a peer's window is looked for in, as a multiple of
# the window: a name with fewer days of returns among them is no peer.
LOOKBACK = 2


@dataclass(frozen=True)
class NameFits:
    """Names' own regressions: names by coefficients, the intercept left
    out.

    Attributes:
        betas: Each name's own beta to each regressor.
        errors: Each beta's standard error.
    """
    betas: pd.DataFrame
    errors: pd.DataFrame

    def of(self,
           names: Sequence[str]) -> "NameFits":
        """These fits of *names*, those fitted."""
        kept = self.betas.index.intersection(pd.Index(names))

        return NameFits(self.betas.loc[kept], self.errors.loc[kept])


@dataclass(frozen=True)
class Target:
    """What a name's betas are shrunk toward.

    Attributes:
        average: The peers' mean own beta, by coefficient.
        spread: ``tau^2``, by coefficient: the variance of the peers' betas
            less the mean of their squared standard errors, at least 0.
        peers: How many names it was measured over.
        sector: Their sector; None for every name of the universe.
    """
    average: pd.Series
    spread: pd.Series
    peers: int
    sector: str | None


@dataclass(frozen=True)
class ShrunkBetas:
    """Names' betas shrunk toward their sectors': names by coefficients.

    Attributes:
        own: Each name's own beta.
        errors: Its standard error.
        sector: The average it was shrunk toward; blank when there was
            none.
        shrink: ``k``, the weight on the average, from 0 to 1; blank when
            there was no average.
        shrunk: The shrunk beta; the name's own when there was no average.
    """
    own: pd.DataFrame
    errors: pd.DataFrame
    sector: pd.DataFrame
    shrink: pd.DataFrame
    shrunk: pd.DataFrame


def fitted(regressors: pd.DataFrame,
           returns: pd.DataFrame,
           window: int) -> NameFits:
    """Every name of *returns* (days by names) regressed with an intercept on
    *regressors* by ordinary least squares, over the last *window* days to
    *regressors*' last on which it has a return and every regressor has a
    value, as `beacon.analysis.risk.factors.regressed` fits one. A name
    with fewer such days among the regressors' last ``LOOKBACK`` windows is
    left out.

    Every name is solved at once from its own normal equations.
    """
    block = regressors.dropna().iloc[-LOOKBACK * window:]
    values = returns.reindex(index=block.index).to_numpy(dtype=float)
    present = ~np.isnan(values)
    # Each name's last *window* days: those with at most *window* of its
    # days from them to the end.
    left = np.cumsum(present[::-1], axis=0)[::-1]
    used = present & (left <= window)
    enough = used.sum(axis=0) >= window
    columns = list(regressors.columns)

    if not enough.any():
        empty = pd.DataFrame(index=pd.Index([], dtype=object), columns=columns, dtype=float)

        return NameFits(empty, empty.copy())

    mask = used[:, enough].astype(float)
    target = np.where(mask > 0.0, values[:, enough], 0.0)
    design = np.column_stack([np.ones(len(block)), block.to_numpy(dtype=float)])
    width = design.shape[1]

    squares = (design[:, :, None] * design[:, None, :]).reshape(len(block), width * width)
    products = (mask.T @ squares).reshape(-1, width, width)
    inverse = np.linalg.pinv(products, hermitian=True)
    solved = np.einsum("nij,nj->ni", inverse, target.T @ design)

    residuals = (target - design @ solved.T) * mask
    variance = (residuals ** 2).sum(axis=0) / max(window - width, 1)
    diagonal = np.diagonal(inverse, axis1=1, axis2=2)
    errors = np.sqrt(np.clip(diagonal * variance[:, None], 0.0, None))

    names = pd.Index([str(name) for name in np.asarray(returns.columns)[enough]], dtype=object)

    return NameFits(pd.DataFrame(solved[:, 1:], index=names, columns=columns),
                    pd.DataFrame(errors[:, 1:], index=names, columns=columns))


def target_of(fits: NameFits,
              sector: str | None = None) -> Target | None:
    """The average and spread of *fits*' betas; None for fewer than two
    names."""
    if len(fits.betas) < 2:
        return None

    spread = fits.betas.var(ddof=1) - (fits.errors ** 2).mean()

    return Target(fits.betas.mean(), spread.clip(lower=0.0), len(fits.betas), sector)


def shrink(own: pd.Series,
           errors: pd.Series,
           target: Target | None) -> tuple[pd.Series, pd.Series, pd.Series]:
    """A name's *own* betas, with their standard *errors*, shrunk toward
    *target*: the average, ``k`` and the shrunk betas, by coefficient; the
    first two blank and the betas its own when *target* is None."""
    if target is None:
        blank = pd.Series(np.nan, index=own.index)

        return blank, blank.copy(), own.copy()

    average = target.average.reindex(own.index)
    weight = _weights(errors.reindex(own.index).to_numpy(dtype=float),
                      target.spread.reindex(own.index).to_numpy(dtype=float))

    return average, pd.Series(weight, index=own.index), (1.0 - weight) * own + weight * average


def _weights(errors: np.ndarray,
             spread: np.ndarray) -> np.ndarray:
    """``k`` for betas with standard *errors* toward a target with *spread*:
    1 with no spread, unless the beta has no error, when it is 0; blank
    where the spread is."""
    variance = errors ** 2
    total = variance + spread
    weight = np.divide(variance, total, out=np.zeros_like(variance), where=total > 0.0)

    return np.where(np.isnan(spread), np.nan, weight)


class SectorTargets:
    """What each name's betas are shrunk toward at each rebalance, every
    peer's regression worked out once a rebalance and sector, and every
    name's once a rebalance when a name falls back to them.

    Args:
        regressors: The regressors' daily values, days by regressors.
        returns: Every name's daily returns, days by names. The intercept
            takes any constant taken off them, such as the risk-free rate,
            so they need not be over it.
        universe: The names peers are drawn from at a rebalance.
        sectors: Each name's sector at each rebalance; a name not there, or
            a rebalance not there, has none.
        window: The days each name's regression is fitted over.
    """

    def __init__(self,
                 regressors: pd.DataFrame,
                 returns: pd.DataFrame,
                 universe: Callable[[pd.Timestamp], Sequence[str]],
                 sectors: Mapping[pd.Timestamp, pd.Series],
                 window: int):
        self.regressors = regressors.dropna()
        self.returns = returns
        self.window = window
        self._universe = universe
        self._sectors = sectors
        self._fits: dict[tuple[pd.Timestamp, str | None], NameFits] = {}
        self._targets: dict[tuple[pd.Timestamp, str | None], Target | None] = {}
        self._groups: dict[pd.Timestamp, tuple[pd.Series, np.ndarray, np.ndarray]] = {}
        self._known = {str(name) for name in returns.columns}

    def target(self,
               day: pd.Timestamp,
               name: str) -> Target | None:
        """What *name*'s betas fitted to *day* are shrunk toward: its
        sector's peers, or with too few of them or no sector every name of
        the universe; None when fewer than two names have betas."""
        sectors, names, keys = self._grouped(day)
        sector = sectors.get(name)

        # BN-500: the peers are listed only when a target is first worked
        # out; listed for every name, they took most of the time at 6,000.
        if sector is not None:
            found = self._target(day, sector, lambda: list(names[keys == sector]))

            if found is not None and found.peers >= FEWEST_PEERS:
                return found

        return self._target(day, None, lambda: list(names))

    def _grouped(self,
                 day: pd.Timestamp) -> tuple[pd.Series, np.ndarray, np.ndarray]:
        """Every name's sector at *day*, the universe's names with returns,
        and the sector of each, ``""`` for none."""
        if day not in self._groups:
            names = np.array([name for name in map(str, self._universe(day))
                              if name in self._known], dtype=object)
            sectors = _named(self._sectors.get(day))
            keys = sectors.reindex(names).fillna("").to_numpy(dtype=object)

            self._groups[day] = sectors, names, keys

        return self._groups[day]

    def _target(self,
                day: pd.Timestamp,
                sector: str | None,
                names: Callable[[], list[str]]) -> Target | None:
        key = (day, sector)

        if key not in self._targets:
            self._targets[key] = target_of(self._fitted(day, sector, names()), sector)

        return self._targets[key]

    def _fitted(self,
                day: pd.Timestamp,
                sector: str | None,
                names: list[str]) -> NameFits:
        """*names*' fits to *day*: read from every name's when fitted."""
        whole = self._fits.get((day, None))

        if whole is not None:
            return whole.of(names)

        before = self.regressors.loc[self.regressors.index <= day]
        rows = self.returns.reindex(index=before.index[-LOOKBACK * self.window:],
                                    columns=names)
        found = fitted(before, rows, self.window)
        self._fits[(day, sector)] = found

        return found


def shrunk_betas(regressors: pd.DataFrame,
                 returns: pd.DataFrame,
                 sectors: pd.Series,
                 window: int,
                 peers: Sequence[str] | None = None) -> ShrunkBetas:
    """Every name of *returns* (days by names) regressed with an intercept on
    *regressors* over the last *window* days to their last, as `fitted`
    fits them, and its betas shrunk toward its sector's by *sectors* (a
    name's sector, by name), its peers every other name of *returns*, or
    those of them in *peers*. A name without the window's days is left out.

    Raises:
        ValueError: If the regressors have no day with every value.
    """
    if regressors.dropna().empty:
        raise ValueError("The regressors have no day with every value.")

    day = regressors.dropna().index[-1]
    # BN-500: the thematic model's peers are the universe's names, as a
    # profile's are, though it fits every name held.
    drawn = [str(name) for name in (returns.columns if peers is None else peers)]
    targets = SectorTargets(regressors, returns, lambda _: drawn, {day: sectors}, window)
    fits = fitted(regressors, returns, window)
    # Every name's fits are those its sector's peers are read from.
    targets._fits[(day, None)] = fits
    names, columns = fits.betas.index, fits.betas.columns
    chosen = [targets.target(day, name) for name in names]
    blank = pd.Series(np.nan, index=columns)
    average = pd.DataFrame([blank if found is None else found.average for found in chosen],
                           index=names, columns=columns, dtype=float)
    spread = pd.DataFrame([blank if found is None else found.spread for found in chosen],
                          index=names, columns=columns, dtype=float)
    weight = pd.DataFrame(_weights(fits.errors.to_numpy(dtype=float),
                                   spread.to_numpy(dtype=float)), index=names, columns=columns)
    shrunk = ((1.0 - weight) * fits.betas + weight * average).fillna(fits.betas)

    return ShrunkBetas(own=fits.betas, errors=fits.errors, sector=average, shrink=weight,
                       shrunk=shrunk)


def name_betas(regressors: pd.DataFrame,
               returns: pd.DataFrame,
               names: Sequence[str],
               window: int,
               sectors: pd.Series | None = None,
               peers: Sequence[str] | None = None) -> pd.DataFrame:
    """Each of *names*' betas on *regressors* over their last *window* days,
    a row a name, blank for one without them: its own, or shrunk toward its
    sector's by *sectors* (a name's sector, by name) when they are given,
    its peers those of *peers* with returns, or every name of *returns*
    when None."""
    # BN-500, for the thematic model; BN-499 the macro model's forecast too.
    # Fitted as a profile's are, so a name's are its fit over the window
    # exactly; a peer may reach back over its last two windows.
    covered = [str(name) for name in names]
    lookback = regressors.dropna().iloc[-LOOKBACK * window:]

    if sectors is None:
        rows = returns.reindex(index=lookback.index, columns=covered)

        return fitted(lookback, rows, window).betas.reindex(covered)

    known = {str(name) for name in returns.columns}
    drawn = [str(name) for name in peers if str(name) in known] if peers is not None else None
    columns = list(dict.fromkeys([*covered, *(drawn or [])]))
    rows = returns.reindex(index=lookback.index, columns=columns)
    found = shrunk_betas(lookback, rows, sectors, window, peers=drawn)

    return found.shrunk.reindex(covered)


def sectors_by_rebalance(reference: pd.DataFrame | None,
                         field: str) -> dict[pd.Timestamp, pd.Series]:
    """Each name's *field* at each rebalance of the run's reference
    snapshots, by date; none where the run kept no such field."""
    if reference is None or reference.empty or field not in reference.columns:
        return {}

    return {pd.Timestamp(day): rows.set_index("IDENTIFIER")[field].dropna().rename(index=str)
            for day, rows in reference.groupby(level=0)}


def _named(sectors: pd.Series | None) -> pd.Series:
    """*sectors* as text by name, those with none left out."""
    if sectors is None:
        return pd.Series(dtype=object)

    found = sectors.dropna().astype(str)
    found.index = found.index.astype(str)

    return found[found != ""]


__all__ = ["FEWEST_PEERS", "NameFits", "SectorTargets", "ShrunkBetas", "Target", "fitted",
           "name_betas", "sectors_by_rebalance", "shrink", "shrunk_betas", "target_of"]
