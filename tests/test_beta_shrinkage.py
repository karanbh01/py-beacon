# tests/test_beta_shrinkage.py
"""BN-498: a name's regression betas shrunk toward its sector's (Vasicek),
`beacon.analysis.risk.shrinkage`, and in a name's profile.

The formula is checked on hand-worked figures; the fits on a synthetic
panel, each name's returns its own beta times the market's plus noise of its
own, against `regressed` name by name; and the profile on
test_instrument_profile_factors' run, whose thirty names are in three
sectors of ten, and test_instrument_profile_themes', which keeps no sector.
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from beacon.analysis.analytics import Analytics
from beacon.analysis.analytics.profile import columns_of
from beacon.analysis.reports.options import BetaOptions, ExposuresOptions, describe
from beacon.analysis.request import AnalysisRequest
from beacon.analysis.risk import shrinkage
from beacon.analysis.risk.factors import ALPHA, regressed
from beacon.analysis.risk.shrinkage import (
    NameFits,
    Target,
    fitted,
    shrink,
    shrunk_betas,
    target_of,
)
from test_factor_analytics import SOURCE, factors
from test_instrument_profile_factors import NAME, OPTIONS, WINDOW
from test_risk_contributions_over_time import SECTORS, noisy

RANDOM = np.random.default_rng(498)
DAYS = pd.bdate_range("2024-01-01", periods=160)
MARKET = pd.Series(RANDOM.normal(0.0004, 0.01, len(DAYS)), index=DAYS, name="market")
SECOND = pd.Series(RANDOM.normal(0.0, 0.005, len(DAYS)), index=DAYS, name="second")
REGRESSORS = pd.concat([MARKET, SECOND], axis=1)
# Ten names in sector A with betas from 0.8 to 1.25, little noise but for
# A9's; three in B; two in C, too few to be a sector's peers; one with none.
TRUE = {**{f"A{i}": 0.8 + 0.05 * i for i in range(10)}, "B0": 0.5, "B1": 0.6, "B2": 0.7,
        "C0": 1.5, "C1": 1.6, "N0": 1.0}
NOISE = {name: 0.05 if name == "A9" else 0.0005 for name in TRUE}
SECTOR_OF = pd.Series({name: name[0] for name in TRUE if name != "N0"})
SHORT = 100


def panel() -> pd.DataFrame:
    return pd.DataFrame({name: beta * MARKET + RANDOM.normal(0.0, NOISE[name], len(DAYS))
                         for name, beta in TRUE.items()}, index=DAYS)


PANEL = panel()


def by_hand(target: pd.Series,
            window: int = SHORT) -> pd.DataFrame:
    """*target* regressed on the regressors over its last *window* days, as
    a name's profile fits it."""
    paired = REGRESSORS.join(target.rename(ALPHA), how="inner").dropna().iloc[-window:]

    return regressed(paired[ALPHA], paired.drop(columns=ALPHA), 252).coefficients.drop(ALPHA)


def analytics_of(**options) -> Analytics:
    return Analytics(noisy(), AnalysisRequest(options=replace(OPTIONS, **options),
                                              factors=factors()), source=SOURCE)


class TestTheFormula:

    def test_a_hand_worked_case(self):
        """Betas 1.0, 1.2 and 1.4, each with an error of 0.1: the average is
        1.2, their variance 0.04, less 0.01 the spread of true betas 0.03,
        so k = 0.01 / 0.04 = 0.25 and 1.4 shrinks to 1.35."""
        fits = NameFits(pd.DataFrame({"market": [1.0, 1.2, 1.4]}, index=["a", "b", "c"]),
                        pd.DataFrame({"market": [0.1, 0.1, 0.1]}, index=["a", "b", "c"]))
        target = target_of(fits, "Tech")
        average, weight, shrunk = shrink(fits.betas.loc["c"], fits.errors.loc["c"], target)

        assert target is not None and target.peers == 3 and target.sector == "Tech"
        assert target.average["market"] == pytest.approx(1.2)
        assert target.spread["market"] == pytest.approx(0.03)
        assert average["market"] == pytest.approx(1.2)
        assert weight["market"] == pytest.approx(0.25)
        assert shrunk["market"] == pytest.approx(1.35)

    def test_no_spread_gives_the_sector_s_average(self):
        """Betas that differ less than their errors say: the spread floors
        at 0, k is 1 and every beta is the average."""
        fits = NameFits(pd.DataFrame({"market": [1.0, 1.01, 0.99]}, index=["a", "b", "c"]),
                        pd.DataFrame({"market": [0.2, 0.2, 0.2]}, index=["a", "b", "c"]))
        target = target_of(fits)
        _, weight, shrunk = shrink(fits.betas.loc["b"], fits.errors.loc["b"], target)

        assert target is not None and target.spread["market"] == 0.0
        assert weight["market"] == 1.0
        assert shrunk["market"] == pytest.approx(1.0)

    def test_a_beta_with_no_error_keeps_its_own(self):
        own = pd.Series({"market": 1.3, "theme": 0.0})
        target = Target(pd.Series({"market": 1.0, "theme": 0.0}),
                        pd.Series({"market": 0.0, "theme": 0.0}), 5, "Tech")
        _, weight, shrunk = shrink(own, pd.Series({"market": 0.1, "theme": 0.0}), target)

        assert weight.tolist() == [1.0, 0.0]
        assert shrunk.tolist() == [1.0, 0.0]

    def test_without_a_target_the_own_betas(self):
        own = pd.Series({"market": 1.3})
        average, weight, shrunk = shrink(own, pd.Series({"market": 0.1}), None)

        assert average.isna().all() and weight.isna().all()
        assert shrunk.tolist() == [1.3]
        assert target_of(NameFits(own.to_frame().T, own.to_frame().T)) is None


class TestTheFits:

    def test_each_name_s_as_regressed_fits_it(self):
        fits = fitted(REGRESSORS, PANEL, SHORT)

        assert list(fits.betas.index) == list(TRUE)

        for name in ("A0", "A9", "N0"):
            expected = by_hand(PANEL[name])

            assert fits.betas.loc[name].tolist() == pytest.approx(
                expected["coefficient"].tolist(), rel=1e-9)
            assert fits.errors.loc[name].tolist() == pytest.approx(
                expected["std_error"].tolist(), rel=1e-9)

    def test_a_name_with_gaps_reaches_back_for_its_window(self):
        gapped = PANEL.copy()
        gapped.iloc[-30:-20, 0] = np.nan
        fits = fitted(REGRESSORS, gapped, SHORT)
        expected = by_hand(gapped["A0"])

        assert fits.betas.loc["A0"].tolist() == pytest.approx(
            expected["coefficient"].tolist(), rel=1e-9)

    def test_a_name_without_the_window_s_days_is_left_out(self):
        short = PANEL.copy()
        short.iloc[:-50, 0] = np.nan

        assert "A0" not in fitted(REGRESSORS, short, SHORT).betas.index


class TestShrunkBetas:

    @pytest.fixture(scope="class")
    def found(self):
        return shrunk_betas(REGRESSORS, PANEL, SECTOR_OF, SHORT)

    def test_a_precise_name_barely_moves(self,
                                         found):
        assert found.shrink.loc["A2", "market"] < 0.05
        assert found.shrunk.loc["A2", "market"] == pytest.approx(found.own.loc["A2", "market"],
                                                                 abs=0.01)

    def test_a_noisy_name_moves_toward_its_sector(self,
                                                  found):
        own, sector = found.own.loc["A9", "market"], found.sector.loc["A9", "market"]

        assert found.shrink.loc["A9", "market"] > 0.5
        assert abs(found.shrunk.loc["A9", "market"] - sector) < 0.5 * abs(own - sector)

    def test_the_sector_s_average_is_its_names_own(self,
                                                   found):
        sector_a = [f"A{i}" for i in range(10)]

        assert found.sector.loc["A0", "market"] == pytest.approx(
            found.own.loc[sector_a, "market"].mean())
        assert found.sector.loc["B1", "market"] == pytest.approx(
            found.own.loc[["B0", "B1", "B2"], "market"].mean())

    def test_too_few_peers_or_no_sector_fall_back_to_every_name(self,
                                                                found):
        everyone = found.own["market"].mean()

        assert found.sector.loc["C0", "market"] == pytest.approx(everyone)
        assert found.sector.loc["N0", "market"] == pytest.approx(everyone)

    def test_every_coefficient_is_shrunk(self,
                                         found):
        expected = (1.0 - found.shrink) * found.own + found.shrink * found.sector

        assert list(found.shrunk.columns) == ["market", "second"]
        pd.testing.assert_frame_equal(found.shrunk, expected)


class TestTheProfile:

    @pytest.fixture(scope="class")
    def analytics(self):
        return analytics_of()

    def test_its_sector_s_peers_each_regressed(self,
                                               analytics):
        found = analytics.instrument.profile(NAME).factor_betas
        context = analytics._context
        factor_returns = context.factor_analytics.factor_returns()
        returns = context.run.tables["name_returns"]
        peers = [name for name in SECTORS.index if SECTORS[name] == SECTORS[NAME]]
        day = found.index[-1]
        fits = {}

        for name in peers:
            paired = factor_returns.join(returns[name].rename(ALPHA), how="inner").dropna()
            before = paired.loc[paired.index <= day].iloc[-WINDOW:]
            fits[name] = regressed(before[ALPHA], before.drop(columns=ALPHA),
                                   252).coefficients.drop(ALPHA)

        betas = pd.DataFrame({name: fit["coefficient"] for name, fit in fits.items()}).T
        errors = pd.DataFrame({name: fit["std_error"] for name, fit in fits.items()}).T
        spread = (betas.var(ddof=1) - (errors ** 2).mean()).clip(lower=0.0)
        own, error = betas.loc[NAME], errors.loc[NAME]
        weight = error ** 2 / (error ** 2 + spread)

        for factor in betas.columns:
            assert found.loc[day, f"sector/{factor}"] == pytest.approx(betas[factor].mean(),
                                                                      rel=1e-8)
            assert found.loc[day, f"shrink/{factor}"] == pytest.approx(weight[factor],
                                                                      rel=1e-6)
            assert found.loc[day, f"beta/{factor}"] == pytest.approx(
                (1.0 - weight[factor]) * own[factor] + weight[factor] * betas[factor].mean(),
                rel=1e-8)
            assert found.loc[day, f"own/{factor}"] == pytest.approx(own[factor], rel=1e-10)

    def test_its_columns_units_and_labels(self,
                                          analytics):
        found = analytics.instrument.profile(NAME).factor_betas
        coded = ["market", "first", "second"]
        columns = {column.name: (column.label, column.unit) for column in columns_of(found)}

        assert list(found.columns) == [f"{prefix}/{code}"
                                       for prefix in ("beta", "own", "sector", "shrink",
                                                      "t_stat")
                                       for code in coded] + ["r_squared", "observations"]
        assert columns["beta/market"] == ("Market beta", "ratio")
        assert columns["own/market"] == ("Market beta (own)", "ratio")
        assert columns["sector/first"] == ("First beta, sector average", "ratio")
        assert columns["shrink/second"] == ("Second shrink weight", "fraction")
        assert ((found.filter(like="shrink/") >= 0.0) & (found.filter(like="shrink/") <= 1.0)
                ).all().all()

    def test_turned_off_the_own_betas_alone(self,
                                            analytics):
        shrunk = analytics.instrument.profile(NAME).factor_betas
        found = analytics_of(betas=BetaOptions(shrinkage=False)).instrument.profile(
            NAME).factor_betas

        assert not any(column.startswith(("own/", "sector/", "shrink/"))
                       for column in found.columns)
        assert found["beta/first"].tolist() == pytest.approx(shrunk["own/first"].tolist(),
                                                             rel=1e-12)
        pd.testing.assert_frame_equal(found.filter(like="t_stat/"),
                                      shrunk.filter(like="t_stat/"))

    def test_with_no_sector_every_name_s_average(self,
                                                 analytics):
        found = analytics_of(exposures=ExposuresOptions(sector_field="NONE")).instrument.profile(
            NAME).factor_betas
        own = pd.DataFrame({name: analytics.instrument.profile(name).factor_betas["own/market"]
                            for name in SECTORS.index})

        assert found["sector/market"].tolist() == pytest.approx(own.mean(axis=1).tolist(),
                                                                rel=1e-8)

    def test_the_fund_s_betas_are_never_shrunk(self,
                                               analytics):
        plain = analytics_of(betas=BetaOptions(shrinkage=False))
        ours = analytics.portfolio.risk.factor_betas()
        theirs = plain.portfolio.risk.factor_betas()

        pd.testing.assert_frame_equal(ours, theirs)

    def test_a_second_name_reads_the_peers_already_fitted(self,
                                                          monkeypatch):
        """Each rebalance's peers are fitted once: a second name in the same
        sector fits nothing more; one in another sector fits its own."""
        fits = []

        def counted(*arguments):
            fits.append(arguments[1].shape[1])

            return fitted(*arguments)

        monkeypatch.setattr(shrinkage, "fitted", counted)
        analytics = analytics_of()
        first = analytics.instrument.profile(NAME).factor_betas
        once = len(fits)
        same = next(name for name in SECTORS.index if SECTORS[name] == SECTORS[NAME]
                    and name != NAME)
        other = next(name for name in SECTORS.index if SECTORS[name] != SECTORS[NAME])
        second = analytics.instrument.profile(same).factor_betas

        assert once == len(first) and set(fits) == {10}
        assert len(fits) == once and len(second) == len(first)

        third = analytics.instrument.profile(other).factor_betas

        assert len(fits) == once + len(third)


class TestTheThemeBetas:

    def test_shrunk_with_every_name_when_the_run_kept_no_sector(self):
        from test_instrument_profile_themes import NAMES, PURE
        from test_instrument_profile_themes import analytics_of as themed

        analytics = themed()
        found = analytics.instrument.profile(PURE).theme_betas
        own = pd.DataFrame({name: analytics.instrument.profile(name).theme_betas["own/ai"]
                            for name in NAMES})

        assert found["sector/ai"].tolist() == pytest.approx(own.mean(axis=1).tolist(),
                                                            rel=1e-8)
        assert found["shrink/ai"].max() < 0.05

    def test_the_fund_s_theme_betas_are_never_shrunk(self):
        from test_instrument_profile_themes import OPTIONS as THEMED
        from test_instrument_profile_themes import analytics_of as themed

        ours = themed().portfolio.risk.theme_betas()
        theirs = themed(options=replace(THEMED, betas=BetaOptions(shrinkage=False))
                        ).portfolio.risk.theme_betas()

        pd.testing.assert_frame_equal(ours, theirs)


class TestTheSetting:

    def test_on_by_default_and_described(self):
        section = next(section for section in describe() if section["name"] == "betas")
        setting = section["parameters"][0]

        assert section["label"] == "Name betas"
        assert (setting["name"], setting["type"], setting["default"]) == ("shrinkage",
                                                                          "boolean", True)
        assert "Vasicek" in setting["help"]
