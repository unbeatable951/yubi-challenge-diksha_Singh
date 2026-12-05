"""Bond cash flows and price / spread / yield conversions."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np

from .curve import Curve
from .daycount import CONVENTIONS, add_months, year_fraction

RATINGS = ("AAA", "AA+", "AA", "A", "BBB", "BB", "B")


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issuer: str
    sector: str
    rating: str
    issue_date: date
    maturity: date
    coupon: float  # annual, decimal
    frequency: int = 2
    day_count: str = "30/360"
    secured: bool = True
    face: float = 100.0

    def __post_init__(self):
        if self.rating not in RATINGS:
            raise ValueError(f"{self.bond_id}: unknown rating {self.rating!r}")
        if self.day_count not in CONVENTIONS:
            raise ValueError(f"{self.bond_id}: unknown day count {self.day_count!r}")
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError(f"{self.bond_id}: frequency must be 1, 2, 4 or 12")
        if self.maturity <= self.issue_date:
            raise ValueError(f"{self.bond_id}: maturity must be after issue date")
        if not 0.0 <= self.coupon < 1.0 or not self.face > 0:
            raise ValueError(f"{self.bond_id}: coupon must be in [0,1) and face positive")

    def years_to_maturity(self, settle: date) -> float:
        return (self.maturity - settle).days / 365.0


@lru_cache(maxsize=4096)
def schedule(bond: Bond) -> tuple[date, ...]:
    """Coupon dates rolled back from maturity (short first stub), first element = accrual start."""
    step, dates, k = 12 // bond.frequency, [bond.maturity], 1
    while True:
        d = add_months(bond.maturity, -step * k, bond.maturity.day)
        if d <= bond.issue_date:
            break
        dates.append(d)
        k += 1
    dates.append(bond.issue_date)
    return tuple(reversed(dates))


def cashflows(bond: Bond, settle: date) -> tuple[np.ndarray, np.ndarray, float]:
    """(times in ACT/365F years, amounts, accrued interest) for flows after settlement."""
    if not bond.issue_date <= settle < bond.maturity:
        raise ValueError(f"{bond.bond_id}: settlement {settle} outside bond life")
    dates = schedule(bond)
    times, amounts, accrued = [], [], 0.0
    for start, end in zip(dates[:-1], dates[1:]):
        if end <= settle:
            continue
        amount = bond.face * bond.coupon * year_fraction(start, end, bond.day_count)
        if start <= settle:
            accrued = bond.face * bond.coupon * year_fraction(start, settle, bond.day_count)
        if end == bond.maturity:
            amount += bond.face
        times.append((end - settle).days / 365.0)
        amounts.append(amount)
    return np.array(times), np.array(amounts), accrued


class Pricer:
    """Cash flows discounted once on the curve, so spread solves are cheap."""

    def __init__(self, bond: Bond, settle: date, curve: Curve):
        self.times, amounts, self.accrued = cashflows(bond, settle)
        self.pv = amounts * np.exp(-curve.zero(self.times) * self.times)

    def clean(self, spread_bps: float) -> float:
        return float(self.pv @ np.exp(-spread_bps * 1e-4 * self.times)) - self.accrued

    def spread(self, clean_price: float, tol: float = 1e-11) -> float:
        """Continuously compounded Z-spread in bps. Safeguarded Newton (bisection fallback)."""
        if not np.isfinite(clean_price) or clean_price <= 0:
            raise ValueError(f"price must be positive and finite, got {clean_price}")
        lo, hi = -2_000.0, 20_000.0
        if not self.clean(hi) <= clean_price <= self.clean(lo):
            raise ValueError(f"price {clean_price} implies a spread outside [{lo}, {hi}] bps")
        s = 200.0
        for _ in range(100):
            disc = self.pv * np.exp(-s * 1e-4 * self.times)
            err = float(disc.sum()) - self.accrued - clean_price
            if abs(err) < tol:
                return s
            lo, hi = (s, hi) if err > 0 else (lo, s)
            step = s + err / (1e-4 * float(disc @ self.times))
            s = step if lo < step < hi else 0.5 * (lo + hi)
            if hi - lo < 1e-10:
                return s
        return s


def yield_from_price(bond: Bond, settle: date, clean_price: float) -> float:
    """Continuously compounded yield to maturity."""
    flat = Curve(0.0, 0.0, 0.0, 1.0)
    return Pricer(bond, settle, flat).spread(clean_price) * 1e-4
