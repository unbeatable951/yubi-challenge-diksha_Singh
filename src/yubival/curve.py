"""Nelson-Siegel government curve (continuously compounded zero rates)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _loadings(t: np.ndarray, tau: float) -> np.ndarray:
    x = np.maximum(t, 1e-6) / tau
    slope = -np.expm1(-x) / x
    return np.column_stack([np.ones_like(x), slope, slope - np.exp(-x)])


@dataclass(frozen=True)
class Curve:
    beta0: float
    beta1: float
    beta2: float
    tau: float

    def zero(self, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return _loadings(t, self.tau) @ np.array([self.beta0, self.beta1, self.beta2])

    @staticmethod
    def fit(tenors, rates) -> "Curve":
        """Grid over tau, closed-form least squares for the betas. Deterministic."""
        t = np.asarray(tenors, dtype=float)
        y = np.asarray(rates, dtype=float)
        if t.size < 4 or t.size != y.size or not np.isfinite(y).all() or (t <= 0).any():
            raise ValueError("curve fit needs at least 4 finite quotes at positive tenors")
        best = None
        for tau in np.linspace(0.5, 6.0, 56):
            x = _loadings(t, tau)
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
            sse = float(((x @ beta - y) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, beta, tau)
        _, b, tau = best
        return Curve(float(b[0]), float(b[1]), float(b[2]), float(tau))
