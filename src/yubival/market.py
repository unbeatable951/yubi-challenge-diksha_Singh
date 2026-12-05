"""Synthetic sparse credit market with known ground truth.

The generator is deliberately richer than the valuation model (non-linear term
structure, jumps, a stress regime, Student-t noise, fat-finger prints), so the
benchmarks measure behaviour under model misspecification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from .bond import RATINGS, Bond, Pricer
from .curve import Curve

SECTORS = ("NBFC", "BANK", "INFRA", "MANUFACTURING", "HOUSING", "ENERGY")
GSEC_TENORS = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 30)


@dataclass(frozen=True)
class Trade:
    day: date
    bond_id: str
    price: float  # clean, per 100 face
    size: float   # INR crore


@dataclass
class Market:
    bonds: dict[str, Bond]
    days: list[date]
    curves: dict[date, Curve]
    trades: list[Trade]
    truth: dict[str, np.ndarray] = field(default_factory=dict)  # bond -> spread per day (bps)
    never_trades: frozenset = frozenset()
    stress_window: tuple[int, int] = (0, 0)


def business_days(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def generate(seed: int = 7, n_days: int = 420, n_issuers: int = 60, n_bonds: int = 300,
             stress: float = 1.0, outlier_rate: float = 0.015) -> Market:
    rng = np.random.default_rng(seed)
    days = business_days(date(2024, 1, 1), n_days)
    n_r, n_s = len(RATINGS), len(SECTORS)

    base = np.cumsum(np.r_[55.0, rng.uniform(1.25, 1.75, n_r - 1) * np.array([18, 22, 55, 90, 160, 200])])
    issuer_rating = rng.choice(n_r, n_issuers, p=[.18, .17, .2, .2, .13, .08, .04])
    issuer_sector = rng.integers(0, n_s, n_issuers)

    # latent paths
    start = int(n_days * 0.68)
    window = (start, min(n_days, start + 45))
    market = np.cumsum(rng.normal(0, 0.012, n_days))
    shock = np.zeros(n_days)
    for t in range(window[0], n_days):
        shock[t] = 0.30 * stress * (min(1.0, (t - window[0] + 1) / 8) if t < window[1]
                                    else np.exp(-(t - window[1]) / 40))
    sector = np.zeros((n_days, n_s))
    issuer = np.zeros((n_days, n_issuers))
    issuer[0] = rng.normal(0, 28, n_issuers)
    sector[0] = rng.normal(0, 12, n_s)
    for t in range(1, n_days):
        sector[t] = 0.99 * sector[t - 1] + rng.normal(0, 1.4, n_s)
        jumps = (rng.random(n_issuers) < 0.0012) * rng.normal(25, 45, n_issuers)
        issuer[t] = 0.992 * issuer[t - 1] + rng.normal(0, 2.4, n_issuers) + jumps

    bonds, bond_issuer = {}, []
    for i in range(n_bonds):
        j = i % n_issuers
        issued = date(2018, 1, 1) + timedelta(days=int(rng.integers(0, 2100)))
        life = float(rng.uniform((days[-1] - issued).days / 365 + 0.6, 17.0))
        b = Bond(
            bond_id=f"BOND{i:04d}", issuer=f"ISS{j:03d}", sector=SECTORS[issuer_sector[j]],
            rating=RATINGS[issuer_rating[j]], issue_date=issued,
            maturity=issued + timedelta(days=int(life * 365)),
            coupon=round(float(0.07 + base[issuer_rating[j]] * 1e-4 + rng.normal(0, 0.006)), 4),
            frequency=int(rng.choice([1, 2, 4], p=[.5, .4, .1])),
            day_count=str(rng.choice(["30/360", "ACT/365F", "ACT/ACT"])),
            secured=bool(rng.random() < 0.7))
        bonds[b.bond_id] = b
        bond_issuer.append(j)

    # government curve: random-walk factors, observed through noisy quotes
    curves, level, slope, hump = {}, 0.071, -0.006, 0.004
    for d in days:
        level += rng.normal(0, 0.00025)
        slope += rng.normal(0, 0.0003)
        hump += rng.normal(0, 0.0004)
        true = Curve(level, slope, hump, 2.2)
        curves[d] = Curve.fit(GSEC_TENORS, true.zero(GSEC_TENORS) + rng.normal(0, 0.00008, len(GSEC_TENORS)))

    intensity = np.minimum(rng.lognormal(np.log(0.045), 1.35, n_bonds), 1.5)
    silent = rng.random(n_bonds) < 0.15
    intensity[silent] = 0.0

    truth = {}
    for i, (bid, b) in enumerate(bonds.items()):
        j, r = bond_issuer[i], issuer_rating[bond_issuer[i]]
        tau = np.array([max((b.maturity - d).days / 365, 0.05) for d in days])
        term = (9 + 3.5 * r) * (np.sqrt(tau) - np.sqrt(5.0))  # concave, rating dependent
        s = (base[r] * np.exp(market + shock * (0.6 + 0.15 * r)) + sector[:, issuer_sector[j]]
             + term + issuer[:, j] + (0.0 if b.secured else 32.0) + rng.normal(0, 7))
        truth[bid] = np.maximum(s, 8.0)

    trades = []
    ids = list(bonds)
    for t, d in enumerate(days):
        activity = 1.6 if window[0] <= t < window[1] else 1.0
        counts = rng.poisson(intensity * activity)
        for i in np.nonzero(counts)[0]:
            pricer = Pricer(bonds[ids[i]], d, curves[d])
            for _ in range(counts[i]):
                size = float(np.clip(rng.lognormal(np.log(5), 1.1), 0.1, 200))
                noise_sd = 3.0 + 11.0 / np.sqrt(size)
                s = truth[ids[i]][t] + noise_sd * rng.standard_t(4) / np.sqrt(2) + rng.choice([-1, 1]) * 2.0
                if rng.random() < outlier_rate:
                    s += rng.choice([-1, 1]) * rng.uniform(120, 350)
                s = max(s, -50.0)
                trades.append(Trade(d, ids[i], round(pricer.clean(s), 4), round(size, 2)))
    never = frozenset(ids[i] for i in np.nonzero(silent)[0])
    return Market(bonds, days, curves, trades, truth, never, window)
