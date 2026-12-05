"""Robust hierarchical state-space model for credit spreads.

State x = [rating levels | sector effects | tenor slopes | unsecured premium |
           issuer effects | bond effects].  Each trade is a scalar observation
    y = h'x + e,   Var(e) = floor^2 + (impact^2) / size.
Information flows between bonds only through shared states, so an untraded bond
is priced from its peers, with a posterior variance that says how much we know.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

import numpy as np

from .bond import RATINGS, Bond


@dataclass(frozen=True)
class Params:
    obs_floor: float = 6.0       # bps, irreducible trade noise
    obs_impact: float = 12.0     # bps at size 1, decays with sqrt(size)
    q_rating: float = 3.0        # bps per sqrt(day), rating level walk
    q_corr: float = 0.85         # correlation of adjacent rating shocks
    q_sector: float = 1.0
    q_slope: float = 0.15
    sd_issuer: float = 35.0      # stationary sd
    hl_issuer: float = 80.0      # half-life, days
    sd_bond: float = 10.0
    hl_bond: float = 250.0
    nu: float = 4.0              # Student-t degrees of freedom for robust updates
    adapt_max: float = 12.0      # cap on process-noise inflation in stressed regimes
    adapt_rate: float = 0.04

    def scaled(self, **mult) -> "Params":
        return replace(self, **{k: getattr(self, k) * v for k, v in mult.items()})


def tenor_basis(years: float) -> np.ndarray:
    root = np.sqrt(max(years, 0.0))
    return np.array([root - np.sqrt(5.0), (years - 5.0) / 10.0])


def isotonic(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators: non-decreasing projection."""
    blocks: list[list[float]] = []
    for v, w in zip(values, weights):
        blocks.append([float(v), float(w), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([np.full(n, v) for v, _, n in blocks])


class SpreadFilter:
    def __init__(self, bonds: dict[str, Bond], params: Params = Params()):
        self.p = params
        self.sectors = sorted({b.sector for b in bonds.values()})
        self.issuers = sorted({b.issuer for b in bonds.values()})
        n_r, n_s = len(RATINGS), len(self.sectors)
        self.i_sector = n_r
        self.i_slope = n_r + n_s
        self.i_unsec = self.i_slope + 2
        self.i_issuer = {k: self.i_unsec + 1 + n for n, k in enumerate(self.issuers)}
        first_bond = self.i_unsec + 1 + len(self.issuers)
        self.i_bond = {k: first_bond + n for n, k in enumerate(sorted(bonds))}
        n = first_bond + len(bonds)

        self.x = np.zeros(n)
        P = np.zeros((n, n))
        # weak, data-dominated prior: spreads rise with rating, neighbouring levels correlated
        idx = np.arange(n_r)
        self.x[:n_r] = 80.0 * (1.0 + idx) ** 1.25
        P[:n_r, :n_r] = 200.0**2 * 0.9 ** np.abs(idx[:, None] - idx[None, :])
        diag = np.zeros(n)
        diag[n_r:self.i_slope] = 20.0**2
        diag[self.i_slope:self.i_unsec] = 30.0**2
        diag[self.i_unsec] = 40.0**2
        diag[self.i_unsec + 1:first_bond] = params.sd_issuer**2
        diag[first_bond:] = params.sd_bond**2
        P[np.arange(n_r, n), np.arange(n_r, n)] = diag[n_r:]
        self.P = P

        self.phi = np.ones(n)
        q = np.zeros(n)
        for lo, hi, sd, hl in ((self.i_unsec + 1, first_bond, params.sd_issuer, params.hl_issuer),
                               (first_bond, n, params.sd_bond, params.hl_bond)):
            phi = 0.5 ** (1.0 / hl)
            self.phi[lo:hi] = phi
            q[lo:hi] = sd**2 * (1 - phi**2)  # keeps the stationary variance fixed
        q[n_r:self.i_slope] = params.q_sector**2
        q[self.i_slope:self.i_unsec] = params.q_slope**2
        q[self.i_unsec] = 0.1**2
        self.q_diag = q
        self.q_rating = params.q_rating**2 * params.q_corr ** np.abs(idx[:, None] - idx[None, :])
        self.surprise = 1.0  # EWMA of squared standardised innovations

    # ---- dynamics -----------------------------------------------------------
    def inflation(self) -> float:
        return float(np.clip(1.0 + 6.0 * (self.surprise - 1.15), 1.0, self.p.adapt_max))

    def predict(self, days: int = 1) -> None:
        if days < 0:
            raise ValueError("time cannot run backwards")
        n_r, boost = len(RATINGS), self.inflation()
        for _ in range(days):
            self.x *= self.phi
            self.P *= self.phi[:, None]
            self.P *= self.phi[None, :]
            self.P[np.diag_indices_from(self.P)] += self.q_diag
            self.P[:n_r, :n_r] += boost * self.q_rating

    # ---- observation model ----------------------------------------------------
    def design(self, bond: Bond, as_of: date) -> tuple[np.ndarray, np.ndarray, float]:
        """Sparse loading vector (indices, values) plus prior variance for unknown entities."""
        tb = tenor_basis(bond.years_to_maturity(as_of))
        idx = [RATINGS.index(bond.rating), self.i_slope, self.i_slope + 1]
        val = [1.0, tb[0], tb[1]]
        extra = 0.0
        if bond.sector in self.sectors:
            idx.append(self.i_sector + self.sectors.index(bond.sector))
            val.append(1.0)
        else:
            extra += 20.0**2
        if not bond.secured:
            idx.append(self.i_unsec)
            val.append(1.0)
        for table, key, sd in ((self.i_issuer, bond.issuer, self.p.sd_issuer),
                               (self.i_bond, bond.bond_id, self.p.sd_bond)):
            if key in table:
                idx.append(table[key])
                val.append(1.0)
            else:
                extra += sd**2
        return np.array(idx), np.array(val), extra

    def obs_var(self, size: float) -> float:
        return self.p.obs_floor**2 + self.p.obs_impact**2 / max(size, 0.05)

    def moments(self, bond: Bond, as_of: date) -> tuple[float, float]:
        """Mean and variance of the latent fair spread (unprojected)."""
        idx, val, extra = self.design(bond, as_of)
        mean = float(self.x[idx] @ val)
        var = float(val @ self.P[np.ix_(idx, idx)] @ val) + extra
        return mean, var

    def update(self, bond: Bond, as_of: date, spread: float, size: float) -> float:
        """Assimilate one trade. Returns the standardised innovation.

        Student-t reweighting inflates the noise of surprising prints, so a
        single bad trade has bounded (redescending) influence.
        """
        if not np.isfinite(spread) or not np.isfinite(size) or size <= 0:
            raise ValueError("trade spread and size must be finite and size positive")
        idx, val, extra = self.design(bond, as_of)
        ph = self.P[:, idx] @ val
        state_var = float(val @ ph[idx]) + extra
        r = self.obs_var(size)
        innovation = spread - float(self.x[idx] @ val)
        z = innovation / np.sqrt(state_var + r)
        weight = min(1.0, (self.p.nu + 1.0) / (self.p.nu + z * z))
        s = state_var + r / weight
        self.x += ph * (innovation / s)
        self.P -= np.outer(ph, ph / s)
        a = self.p.adapt_rate
        self.surprise = (1 - a) * self.surprise + a * min(z * z, 6.0)  # capped: one print cannot flip regime
        return float(z)

    # ---- reporting ------------------------------------------------------------
    def rating_levels(self) -> np.ndarray:
        n_r = len(RATINGS)
        return isotonic(self.x[:n_r], 1.0 / np.diag(self.P)[:n_r])

    def explain(self, bond: Bond, as_of: date) -> dict[str, float]:
        """Additive decomposition of the point estimate in bps."""
        idx, val, _ = self.design(bond, as_of)
        parts = dict.fromkeys(("rating", "sector", "tenor", "security", "issuer", "bond"), 0.0)
        for i, v in zip(idx, val):
            if i < len(RATINGS):
                parts["rating"] += float(self.rating_levels()[i])
            elif i < self.i_slope:
                parts["sector"] += float(self.x[i])
            elif i < self.i_unsec:
                parts["tenor"] += float(self.x[i] * v)
            elif i == self.i_unsec:
                parts["security"] += float(self.x[i])
            elif i in self.i_issuer.values():
                parts["issuer"] += float(self.x[i])
            else:
                parts["bond"] += float(self.x[i])
        return parts
