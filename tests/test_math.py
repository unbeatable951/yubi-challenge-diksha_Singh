from datetime import date

import numpy as np
import pytest

from yubival.bond import Bond, Pricer, cashflows, schedule, yield_from_price
from yubival.curve import Curve
from yubival.daycount import CONVENTIONS, year_fraction

FLAT = Curve(0.07, 0.0, 0.0, 2.0)


def make(**kw):
    base = dict(bond_id="T", issuer="I", sector="NBFC", rating="AA", issue_date=date(2022, 3, 31),
                maturity=date(2031, 3, 31), coupon=0.09)
    return Bond(**{**base, **kw})


@pytest.mark.parametrize("start,end,conv,expected", [
    (date(2024, 1, 31), date(2024, 7, 31), "30/360", 0.5),
    (date(2024, 1, 1), date(2025, 1, 1), "ACT/365F", 366 / 365),
    (date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT", 1.0),
    (date(2023, 7, 1), date(2024, 7, 1), "ACT/ACT", 184 / 365 + 182 / 366),
])
def test_day_counts(start, end, conv, expected):
    assert year_fraction(start, end, conv) == pytest.approx(expected, abs=1e-14)
    assert year_fraction(end, start, conv) == pytest.approx(-expected, abs=1e-14)


def test_schedule_keeps_month_end_anchor_and_ends_at_maturity():
    dates = schedule(make())
    assert dates[-1] == date(2031, 3, 31) and date(2030, 9, 30) in dates and date(2030, 3, 31) in dates
    assert list(dates) == sorted(set(dates))


def test_accrued_resets_on_coupon_date():
    assert cashflows(make(), date(2025, 3, 31))[2] == 0.0
    assert cashflows(make(), date(2025, 6, 30))[2] == pytest.approx(2.25)


@pytest.mark.parametrize("convention", CONVENTIONS)
@pytest.mark.parametrize("frequency", [1, 2, 4, 12])
def test_price_spread_round_trip(convention, frequency):
    pricer = Pricer(make(day_count=convention, frequency=frequency), date(2025, 5, 14), FLAT)
    for spread in (-100.0, 0.0, 35.0, 450.0, 3000.0):
        assert pricer.spread(pricer.clean(spread)) == pytest.approx(spread, abs=1e-7)


def test_price_strictly_decreasing_in_spread():
    pricer = Pricer(make(), date(2025, 5, 14), FLAT)
    assert np.all(np.diff([pricer.clean(s) for s in np.linspace(-200, 5000, 200)]) < 0)


def test_zero_coupon_yield_closed_form():
    bond = make(coupon=0.0, frequency=1)
    settle = date(2026, 3, 31)
    t = (bond.maturity - settle).days / 365
    assert yield_from_price(bond, settle, 70.0) == pytest.approx(-np.log(0.7) / t, abs=1e-10)


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf"), 1e9])
def test_impossible_prices_rejected(bad):
    with pytest.raises(ValueError):
        Pricer(make(), date(2025, 5, 14), FLAT).spread(bad)


def test_bad_term_sheets_and_dates_rejected():
    for kw in ({"rating": "ZZ"}, {"day_count": "x"}, {"frequency": 3}, {"maturity": date(2000, 1, 1)}, {"coupon": 2.0}):
        with pytest.raises(ValueError):
            make(**kw)
    with pytest.raises(ValueError):
        cashflows(make(), date(2031, 3, 31))


def test_curve_recovers_nelson_siegel():
    true = Curve(0.071, -0.008, 0.012, 2.2)
    tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 30]
    fitted = Curve.fit(tenors, true.zero(tenors))
    assert np.max(np.abs(fitted.zero(tenors) - true.zero(tenors))) < 1e-5
