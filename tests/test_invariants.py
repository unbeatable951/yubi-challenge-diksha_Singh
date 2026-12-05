"""System invariants: causality, determinism, coherence of uncertainty, robustness."""
import copy
from dataclasses import replace

import numpy as np
import pytest
from conftest import replay

from yubival.baselines import run_baseline
from yubival.bond import RATINGS, Pricer
from yubival.calibration import LEVELS, Calibrator
from yubival.engine import MIN_SPREAD
from yubival.market import Trade, generate
from yubival.model import isotonic


def test_no_look_ahead(small_market):
    """Forecasts up to day 80 are identical whether or not later trades are corrupted."""
    cut = small_market.days[80]
    tampered = copy.copy(small_market)
    tampered.trades = [t if t.day <= cut else replace(t, price=t.price * 0.8) for t in small_market.trades]
    a = [p for p in replay(small_market, 100)[1] if p.day_index <= 80]
    b = [p for p in replay(tampered, 100)[1] if p.day_index <= 80]
    assert a == b


def test_same_day_trades_do_not_see_each_other(small_market):
    engine, _ = replay(small_market, 60)
    day = small_market.days[60]
    engine.advance(day, small_market.curves[day])
    bond = next(iter(small_market.bonds))
    price = Pricer(small_market.bonds[bond], day, small_market.curves[day]).clean(300)
    first, second = engine.process_day([Trade(day, bond, price, 5), Trade(day, bond, price, 5)])
    assert first.predicted == second.predicted


def test_order_of_same_day_rows_is_irrelevant(small_market):
    shuffled = copy.copy(small_market)
    order = np.random.default_rng(1).permutation(len(small_market.trades))
    shuffled.trades = [small_market.trades[i] for i in order]
    assert replay(small_market, 70)[1] == replay(shuffled, 70)[1]


def test_bit_for_bit_determinism(small_market):
    assert replay(small_market, 90)[1] == replay(small_market, 90)[1]


def test_covariance_stays_symmetric_positive_semidefinite(warm):
    p = warm.filter.P
    assert np.allclose(p, p.T, atol=1e-7)
    assert np.linalg.eigvalsh((p + p.T) / 2).min() > -1e-6


def test_valuations_are_coherent_for_every_bond(warm):
    for bond_id in warm.bonds:
        v = warm.value(bond_id)
        assert v.spread >= MIN_SPREAD and np.isfinite(v.price)
        previous = (v.price, v.price)
        for level in LEVELS:
            lo, hi = v.price_bands[level]
            assert lo <= previous[0] and hi >= previous[1]  # nested around the point
            previous = (lo, hi)
        if v.spread > MIN_SPREAD:
            assert sum(v.components.values()) == pytest.approx(v.spread, abs=1e-6)


@pytest.mark.parametrize("secured", [True, False])
def test_worse_rating_never_prices_richer(warm, secured):
    template = next(iter(warm.bonds.values()))
    spreads, prices = [], []
    for rating in RATINGS:
        v = warm.value(replace(template, bond_id="NEW", issuer="NEW", rating=rating, secured=secured))
        spreads.append(v.spread)
        prices.append(v.price)
    assert np.all(np.diff(spreads) >= -1e-9) and np.all(np.diff(prices) <= 1e-9)


def test_unknown_issuer_is_less_certain_than_known(warm):
    bond = next(iter(warm.bonds.values()))
    known = warm.value(bond)
    unknown = warm.value(replace(bond, bond_id="NEW", issuer="NEW"))
    assert unknown.fair_sd > known.fair_sd


def test_uncertainty_grows_during_silence(small_market, warm):
    ids = list(small_market.bonds)[:40]
    before = np.array([warm.value(i).fair_sd for i in ids])
    warm.filter.predict(30)
    assert np.all(np.array([warm.value(i).fair_sd for i in ids]) > before)


def test_a_trade_reduces_uncertainty(warm):
    bond = next(iter(warm.bonds.values()))
    mean, var = warm.filter.moments(bond, warm.today)
    warm.filter.update(bond, warm.today, mean, 25.0)
    assert warm.filter.moments(bond, warm.today)[1] < var


def test_larger_trades_carry_more_information(warm):
    bond = next(iter(warm.bonds.values()))
    moves = []
    for size in (0.2, 100.0):
        f = copy.deepcopy(warm.filter)
        mean = f.moments(bond, warm.today)[0]
        f.update(bond, warm.today, mean + 15, size)
        moves.append(f.moments(bond, warm.today)[0] - mean)
    assert 0 < moves[0] < moves[1] < 15


def test_fat_finger_has_bounded_influence(warm):
    bond = next(iter(warm.bonds.values()))

    def shift(error):
        f = copy.deepcopy(warm.filter)
        mean = f.moments(bond, warm.today)[0]
        f.update(bond, warm.today, mean + error, 5.0)
        return abs(f.moments(bond, warm.today)[0] - mean)

    assert shift(5000) < shift(60)  # redescending: absurd prints are nearly ignored
    assert max(shift(e) for e in (50, 100, 200, 500, 5000, 1e6)) < 40


def test_persistent_move_is_eventually_believed(warm):
    bond = next(iter(warm.bonds.values()))
    start = warm.filter.moments(bond, warm.today)[0]
    for _ in range(25):
        warm.filter.predict(1)
        warm.filter.update(bond, warm.today, start + 200, 10.0)
    assert warm.filter.moments(bond, warm.today)[0] - start > 150


def test_calibrator_nests_and_never_tightens_with_staleness():
    rng = np.random.default_rng(0)
    calib = Calibrator()
    for _ in range(100):
        calib.observe([(int(b), float(abs(rng.standard_t(3)) * (3 - b))) for b in rng.integers(0, 3, 20)])
    table = calib._table()
    assert np.all(np.diff(table, axis=0) >= 0) and np.all(np.diff(table, axis=1) >= 0)


def test_isotonic_projection():
    out = isotonic(np.array([3.0, 1.0, 2.0, 5.0, 4.0]), np.ones(5))
    assert np.allclose(out, [2, 2, 2, 4.5, 4.5])


def test_time_cannot_run_backwards(small_market, warm):
    with pytest.raises(ValueError):
        warm.advance(small_market.days[0], small_market.curves[small_market.days[0]])


@pytest.mark.parametrize("seed", [202, 303])
def test_out_of_sample_coverage_and_accuracy(seed):
    """Unseen markets under misspecification: coverage within tolerance and better than baselines."""
    market = generate(seed=seed, n_days=220, n_issuers=30, n_bonds=140)
    preds = [p for p in replay(market)[1] if p.day_index >= 110]
    err = np.array([abs(p.observed - p.predicted) for p in preds])
    half = np.array([p.half for p in preds])
    for k, level in enumerate(LEVELS):
        assert abs((err <= half[:, k]).mean() - level) < 0.05
    for kind in ("matrix", "last"):
        base = [p for p in run_baseline(market, kind) if p.day_index >= 110]
        assert err.mean() < np.mean([abs(p.observed - p.predicted) for p in base])
