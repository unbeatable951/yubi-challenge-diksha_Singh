"""Online conformal calibration of the model's standardised errors.

The filter supplies the *shape* of uncertainty (which bonds are less certain);
this layer sets the *scale* from realised errors, per staleness bucket, with an
adaptive-conformal correction (Gibbs & Candes, 2021) for regime drift.
"""
from __future__ import annotations

from collections import deque

import numpy as np

LEVELS = (0.50, 0.80, 0.95)
GAUSS = {0.50: 0.6745, 0.80: 1.2816, 0.95: 1.9600}
BUCKET_EDGES = (5, 20, 60)  # days since the bond last traded; never traded = last bucket
BUCKET_NAMES = ("0-5d", "6-20d", "21-60d", ">60d / never")


def bucket_of(days_since: float | None) -> int:
    if days_since is None:
        return len(BUCKET_EDGES)
    return int(np.searchsorted(BUCKET_EDGES, days_since, side="left"))


class Calibrator:
    def __init__(self, window: int = 1200, min_samples: int = 100, gamma: float = 0.004,
                 adaptive: bool = True):
        self.scores = [deque(maxlen=window) for _ in BUCKET_NAMES]
        self.pooled = deque(maxlen=window)
        self.min_samples, self.gamma, self.adaptive = min_samples, gamma, adaptive
        self.alpha = {lv: 1.0 - lv for lv in LEVELS}
        self._cache: np.ndarray | None = None

    def _table(self) -> np.ndarray:
        if self._cache is None:
            table = np.zeros((len(BUCKET_NAMES), len(LEVELS)))
            for b, own in enumerate(self.scores):
                pool = own if len(own) >= self.min_samples else self.pooled
                for k, lv in enumerate(LEVELS):
                    if len(pool) < self.min_samples:
                        table[b, k] = GAUSS[lv]
                        continue
                    target = min(max(1.0 - self.alpha[lv], 0.01), 0.999)
                    n = len(pool)
                    rank = min(1.0, np.ceil((n + 1) * target) / n)  # finite-sample correction
                    table[b, k] = np.quantile(np.fromiter(pool, float, n), rank, method="higher")
            table = np.maximum.accumulate(table, axis=1)  # intervals nest
            table = np.maximum.accumulate(table, axis=0)  # staler is never tighter
            self._cache = table
        return self._cache

    def multipliers(self, bucket: int) -> dict[float, float]:
        return {lv: float(self._table()[bucket, k]) for k, lv in enumerate(LEVELS)}

    def observe(self, batch: list[tuple[int, float]]) -> None:
        """Feed one day of (bucket, |z|) scores, produced *before* those trades were assimilated."""
        if not batch:
            return
        issued = self._table().copy()
        for k, lv in enumerate(LEVELS):
            if self.adaptive:
                miss = np.mean([score > issued[b, k] for b, score in batch])
                a = 1.0 - lv
                self.alpha[lv] = float(np.clip(self.alpha[lv] + self.gamma * len(batch) ** 0.5 * (a - miss),
                                               0.001, 0.99))
        for b, score in batch:
            self.scores[b].append(score)
            self.pooled.append(score)
        self._cache = None
