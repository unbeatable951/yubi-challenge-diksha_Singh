"""Industry-style baselines, given the same conformal calibration for a fair comparison."""
from __future__ import annotations

from collections import deque

import numpy as np

from .bond import Pricer
from .calibration import LEVELS, Calibrator, bucket_of
from .engine import Prediction, by_day
from .market import Market


def run_baseline(market: Market, kind: str, window_days: int = 20) -> list[Prediction]:
    """kind = 'matrix' (rating x tenor median) or 'last' (own last print, else matrix)."""
    if kind not in ("matrix", "last"):
        raise ValueError(f"unknown baseline {kind!r}")
    grouped, calib = by_day(market.trades), Calibrator()
    recent: deque = deque()
    last: dict[str, tuple[int, float]] = {}
    out: list[Prediction] = []
    for i, day in enumerate(market.days):
        while recent and recent[0][0] < i - window_days:
            recent.popleft()
        cells: dict = {}
        for _, rating, tenor, s in recent:
            for key in ((rating, tenor), rating, None):
                cells.setdefault(key, []).append(s)
        medians = {k: float(np.median(v)) for k, v in cells.items()}
        seen, scores = [], []
        for t in grouped.get(day, []):
            bond = market.bonds[t.bond_id]
            spread = Pricer(bond, day, market.curves[day]).spread(t.price)
            tenor = int(np.searchsorted((2, 5, 8), bond.years_to_maturity(day)))
            guess = medians.get((bond.rating, tenor), medians.get(bond.rating, medians.get(None, 200.0)))
            prior = last.get(t.bond_id)
            if kind == "last" and prior:
                guess = prior[1]
            bucket = bucket_of(i - prior[0] if prior else None)
            mult = calib.multipliers(bucket)
            sd = 20.0  # constant scale: conformal multipliers learn the width
            out.append(Prediction(i, t.bond_id, spread, guess, sd, bucket,
                                  tuple(mult[lv] * sd for lv in LEVELS)))
            scores.append((bucket, abs(spread - guess) / sd))
            seen.append((t.bond_id, bond.rating, tenor, spread))
        for bond_id, rating, tenor, s in seen:
            recent.append((i, rating, tenor, s))
            last[bond_id] = (i, s)
        calib.observe(scores)
    return out
