"""Hyper-parameter estimation by one-step-ahead predictive likelihood on a training window."""
from __future__ import annotations

import numpy as np
from math import lgamma

from .engine import Engine, by_day
from .market import Market
from .model import Params

SEARCH = ("q_rating", "sd_issuer", "obs_impact", "obs_floor")


def log_likelihood(market: Market, params: Params, n_days: int, burn: int) -> float:
    engine, grouped = Engine(market.bonds, params), by_day(market.trades)
    nu, total, count = params.nu, 0.0, 0
    const = lgamma((nu + 1) / 2) - lgamma(nu / 2) - 0.5 * np.log(nu * np.pi)
    for i, day in enumerate(market.days[:n_days]):
        engine.advance(day, market.curves[day])
        for p in engine.process_day(grouped.get(day, [])):
            if i >= burn:
                scale = p.sd * np.sqrt((nu - 2) / nu)
                z = (p.observed - p.predicted) / scale
                total += const - np.log(scale) - (nu + 1) / 2 * np.log1p(z * z / nu)
                count += 1
    return total / max(count, 1)


def fit(market: Market, n_days: int, base: Params = Params(), rounds: int = 1,
        log=lambda msg: None) -> tuple[Params, float]:
    """Deterministic coordinate search over multiplicative moves. Uses only days < n_days."""
    burn = n_days // 4
    best, score = base, log_likelihood(market, base, n_days, burn)
    for _ in range(rounds):
        for name in SEARCH:
            for factor in (0.6, 1.6):
                trial = best.scaled(**{name: factor})
                s = log_likelihood(market, trial, n_days, burn)
                if s > score + 1e-4:
                    best, score = trial, s
                    log(f"  {name} -> {getattr(best, name):.2f}  loglik/trade {score:.4f}")
                    break
    return best, score
