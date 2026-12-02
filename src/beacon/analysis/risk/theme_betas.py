# src/beacon/analysis/risk/theme_betas.py
"""
The fund's theme betas: its daily return over the risk-free rate regressed on
the market's return and each theme's (less the market's) together, with an
intercept and no style factors, as a name's theme betas are fitted.

    regression(themes)                 # over the whole run
    rolling_betas(themes, window=252)  # over the window to each day

The theme returns are `beacon.analysis.risk.theme_returns`'s; the fit is the
factor betas' (`beacon.analysis.risk.factors`).
"""
# BN-493: the fund's, beside its factor betas, as BN-490 gave a name's.
import pandas as pd

from ...exceptions import CalculationError
from ..performance import formulas
from .factors import MINIMUM_DAYS, FactorRegression, regressed, rolling_fits
from .theme_returns import ThemeReturns


def regression(themes: ThemeReturns) -> FactorRegression:
    """The fund's returns regressed on the market's and the themes' over
    the whole run: a row for the intercept (``alpha``), the market and each
    theme by its code.

    Raises:
        CalculationError: If the fund and the themes share fewer than 20
            days of returns.
    """
    target, returns = _paired(themes)

    return regressed(target, returns, themes.factors.run.periods_per_year)


def rolling_betas(themes: ThemeReturns,
                  window: int = 252) -> pd.DataFrame:
    """The fund's beta to the market and to each theme over the *window*
    days to each day.

    Raises:
        CalculationError: As `regression` does.
    """
    target, returns = _paired(themes)

    return rolling_fits(target, returns, window)


def _paired(themes: ThemeReturns) -> tuple[pd.Series, pd.DataFrame]:
    """The fund's daily returns over the risk-free rate and the theme
    returns, on the days both have."""
    run = themes.factors.run
    returns = themes.theme_returns().dropna()
    target = run.returns - formulas.daily_rate(run.risk_free_rate, run.periods_per_year)
    days = target.index.intersection(returns.index)

    if len(days) < MINIMUM_DAYS:
        raise CalculationError("Theme betas", f"{len(days)} days of fund and theme returns, "
                                              f"fewer than {MINIMUM_DAYS}")

    return target.loc[days].astype(float), returns.loc[days]
