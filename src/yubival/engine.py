"""Valuation engine: causal day loop over the filter and calibrator."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .bond import RATINGS, Bond, Pricer
from .calibration import LEVELS, Calibrator, bucket_of
from .curve import Curve
from .market import Trade
from .model import Params, SpreadFilter

MIN_SPREAD = 1.0  # bps: credit is never quoted through the sovereign curve


@dataclass(frozen=True)
class Valuation:
    bond_id: str
    as_of: date
    spread: float
    spread_bands: dict[float, tuple[float, float]]
    price: float
    price_bands: dict[float, tuple[float, float]]
    fair_sd: float
    days_since_trade: int | None
    grade: str
    components: dict[str, float]


@dataclass(frozen=True)
class Prediction:
    """Out-of-sample forecast of a trade, recorded before the trade was seen."""
    day_index: int
    bond_id: str
    observed: float
    predicted: float
    sd: float
    bucket: int
    half: tuple[float, ...]  # half-width per level in LEVELS


def trade_order(t: Trade) -> tuple:
    return (t.bond_id, t.size, t.price)


def grade_for(price_halfwidth_80: float) -> str:
    for limit, name in ((0.5, "A"), (1.25, "B"), (2.5, "C")):
        if price_halfwidth_80 <= limit:
            return name
    return "D"


class Engine:
    def __init__(self, bonds: dict[str, Bond], params: Params = Params(),
                 calibrator: Calibrator | None = None):
        self.bonds = bonds
        self.filter = SpreadFilter(bonds, params)
        self.calibrator = calibrator or Calibrator()
        self.last_trade: dict[str, int] = {}
        self.day_index = -1
        self.today: date | None = None
        self.curve: Curve | None = None
        self.rejected: list[str] = []

    def advance(self, day: date, curve: Curve) -> None:
        if self.today is not None:
            if day <= self.today:
                raise ValueError(f"days must be strictly increasing: {day} after {self.today}")
            self.filter.predict(1)  # one step per business day
        self.today, self.curve = day, curve
        self.day_index += 1

    def _since(self, bond_id: str) -> int | None:
        seen = self.last_trade.get(bond_id)
        return None if seen is None else self.day_index - seen

    def _spread_moments(self, bond: Bond) -> tuple[float, float]:
        mean, var = self.filter.moments(bond, self.today)
        r = RATINGS.index(bond.rating)
        mean += float(self.filter.rating_levels()[r] - self.filter.x[r])
        return mean, max(var, 0.0)

    def process_day(self, trades: list[Trade], ref_mean: bool = True) -> list[Prediction]:
        """Forecast every trade from information up to yesterday, then learn from them."""
        usable, preds, scores = [], [], []
        for t in sorted(trades, key=trade_order):  # no timestamps: result must not depend on file order
            if t.day != self.today:
                raise ValueError(f"trade dated {t.day} processed on {self.today}")
            bond = self.bonds[t.bond_id]
            try:
                spread = Pricer(bond, t.day, self.curve).spread(t.price)
            except ValueError as exc:
                self.rejected.append(f"{t.day} {t.bond_id}: {exc}")
                continue
            usable.append((t, bond, spread))
        for t, bond, spread in usable:
            mean, var = self._spread_moments(bond)
            sd = float(np.sqrt(var + self.filter.obs_var(t.size)))
            bucket = bucket_of(self._since(t.bond_id))
            mult = self.calibrator.multipliers(bucket)
            preds.append(Prediction(self.day_index, t.bond_id, spread, mean, sd, bucket,
                                    tuple(mult[lv] * sd for lv in LEVELS)))
            scores.append((bucket, abs(spread - mean) / sd))
        for t, bond, spread in usable:
            self.filter.update(bond, t.day, spread, t.size)
            self.last_trade[t.bond_id] = self.day_index
        self.calibrator.observe(scores)
        return preds

    def value(self, bond: Bond | str, size: float = 5.0) -> Valuation:
        """Price a bond (known or brand new). Bands cover the next trade of `size` INR crore."""
        if self.today is None:
            raise ValueError("engine has no market data yet")
        if isinstance(bond, str):
            if bond not in self.bonds:
                raise KeyError(f"unknown bond_id {bond!r}")
            bond = self.bonds[bond]
        if not size > 0:
            raise ValueError("size must be positive")
        pricer = Pricer(bond, self.today, self.curve)
        mean, var = self._spread_moments(bond)
        point = max(mean, MIN_SPREAD)
        sd = float(np.sqrt(var + self.filter.obs_var(size)))
        since = self._since(bond.bond_id)
        mult = self.calibrator.multipliers(bucket_of(since))
        bands = {lv: (max(point - m * sd, MIN_SPREAD), point + m * sd) for lv, m in mult.items()}
        prices = {lv: (pricer.clean(hi), pricer.clean(lo)) for lv, (lo, hi) in bands.items()}
        lo80, hi80 = prices[0.80]
        return Valuation(bond.bond_id, self.today, point, bands, pricer.clean(point), prices,
                         float(np.sqrt(var)), since, grade_for((hi80 - lo80) / 2),
                         self.filter.explain(bond, self.today))


def by_day(trades: list[Trade]) -> dict[date, list[Trade]]:
    out: dict[date, list[Trade]] = {}
    for t in sorted(trades, key=lambda t: (t.day, trade_order(t))):
        out.setdefault(t.day, []).append(t)
    return out
