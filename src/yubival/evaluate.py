"""Out-of-sample, ablation and stress benchmarks."""
from __future__ import annotations

import os
import platform
import time

import numpy as np

from .baselines import run_baseline
from .bond import Pricer
from .calibration import BUCKET_NAMES, LEVELS, Calibrator, bucket_of
from .engine import Engine, by_day
from .market import Market, generate
from .model import Params

SEEDS = (11, 23, 37)  # none of these were used while developing (seed 7)
ABLATION_SEEDS = SEEDS
BURN_IN = 210


def run_engine(market: Market, params: Params = Params(), calibrator: Calibrator | None = None,
               truth_every: int = 0):
    engine, grouped = Engine(market.bonds, params, calibrator), by_day(market.trades)
    preds, truth_rows = [], []
    for i, day in enumerate(market.days):
        engine.advance(day, market.curves[day])
        preds += engine.process_day(grouped.get(day, []))
        if truth_every and i >= BURN_IN and i % truth_every == 0:
            for bond_id, path in market.truth.items():
                v = engine.value(bond_id)
                pricer = Pricer(market.bonds[bond_id], day, market.curves[day])
                truth_rows.append((bucket_of(v.days_since_trade), bond_id in market.never_trades,
                                   abs(v.spread - path[i]), abs(v.price - pricer.clean(path[i])), v.fair_sd))
    return engine, preds, truth_rows


def score(preds, mask=lambda p: True) -> dict:
    rows = [p for p in preds if p.day_index >= BURN_IN and mask(p)]
    if not rows:
        return {"n": 0}
    y = np.array([p.observed for p in rows])
    m = np.array([p.predicted for p in rows])
    half = np.array([p.half for p in rows])
    err = np.abs(y - m)
    out = {"n": len(rows), "mae": float(err.mean()), "median_ae": float(np.median(err))}
    for k, lv in enumerate(LEVELS):
        a, h = 1 - lv, half[:, k]
        tag = int(lv * 100)
        out[f"cov{tag}"] = float((err <= h).mean())
        out[f"width{tag}"] = float(np.median(2 * h))
        out[f"winkler{tag}"] = float((2 * h + (2 / a) * np.maximum(err - h, 0)).mean())
    return out


def _average(dicts: list[dict]) -> dict:
    keys = dicts[0].keys()
    out = {k: float(np.mean([d[k] for d in dicts])) for k in keys}
    if "mae" in keys:
        out["mae_sd"] = float(np.std([d["mae"] for d in dicts], ddof=1)) if len(dicts) > 1 else 0.0
    return out


def bootstrap_gain(ours, theirs, draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Day-block bootstrap of the paired MAE reduction (bps), 95% interval."""
    days: dict = {}
    for a, b in zip(ours, theirs, strict=True):
        if (a.day_index, a.bond_id, a.observed) != (b.day_index, b.bond_id, b.observed):
            raise ValueError("predictions are not paired")
        if a.day_index >= BURN_IN:
            s = days.setdefault(a.day_index, [0.0, 0])
            s[0] += abs(b.observed - b.predicted) - abs(a.observed - a.predicted)
            s[1] += 1
    table = np.array(list(days.values()))
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(table), (draws, len(table)))
    sums = table[pick].sum(axis=1)
    lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return float(table[:, 0].sum() / table[:, 1].sum()), float(lo), float(hi)


def benchmark(seeds=SEEDS, ablation_seeds=ABLATION_SEEDS, log=print) -> dict:
    started = time.perf_counter()
    markets = {s: generate(seed=s) for s in seeds}
    methods = {"engine": [], "matrix": [], "last": []}
    buckets = [[] for _ in BUCKET_NAMES]
    stress_rows = {"calm": [], "stress": []}
    truth, gains, seconds, trades = [], [], 0.0, 0
    full = {}
    for seed, market in markets.items():
        t0 = time.perf_counter()
        _, preds, rows = run_engine(market, truth_every=10)
        seconds += time.perf_counter() - t0
        trades += len(market.trades)
        truth += rows
        full[seed] = preds
        methods["engine"].append(score(preds))
        base = {k: run_baseline(market, k) for k in ("matrix", "last")}
        for k, v in base.items():
            methods[k].append(score(v))
        gains.append(bootstrap_gain(preds, base["last"]))
        for b in range(len(BUCKET_NAMES)):
            buckets[b].append({"engine": score(preds, lambda p, b=b: p.bucket == b),
                               "last": score(base["last"], lambda p, b=b: p.bucket == b)})
        lo, hi = market.stress_window
        stress_rows["stress"].append(score(preds, lambda p: lo <= p.day_index < hi))
        stress_rows["calm"].append(score(preds, lambda p: not lo <= p.day_index < hi))
        log(f"  seed {seed}: MAE {methods['engine'][-1]['mae']:.2f} bps, "
            f"cov80 {methods['engine'][-1]['cov80']:.3f}")

    variants = {
        "full model": (Params(), True),
        "no robust update (Gaussian)": (Params(nu=1e9), True),
        "no regime inflation": (Params(adapt_max=1.0), True),
        "no conformal (raw Gaussian bands)": (Params(), False),
    }
    ablation = {}
    for name, (params, conformal) in variants.items():
        res = []
        for s in ablation_seeds:
            if name == "full model" and s in full:
                res.append(score(full[s]))
                continue
            calib = Calibrator() if conformal else Calibrator(min_samples=10**9, adaptive=False)
            res.append(score(run_engine(markets[s], params, calib)[1]))
        ablation[name] = _average(res)
        log(f"  ablation done: {name}")

    scenarios = {}
    for name, kw in (("no shock", {"stress": 0.0}), ("2.5x credit shock", {"stress": 2.5}),
                     ("8% bad prints", {"outlier_rate": 0.08})):
        res, base = [], []
        for s in ablation_seeds:
            m = generate(seed=s, **kw)
            res.append(score(run_engine(m)[1]))
            base.append(score(run_baseline(m, "last")))
        scenarios[name] = {"engine": _average(res), "last": _average(base)}
        log(f"  scenario done: {name}")

    # latency of a single valuation on a warm engine
    market = markets[seeds[0]]
    engine = run_engine(market)[0]
    ids = list(market.bonds)
    lat = []
    for k in range(2000):
        t0 = time.perf_counter()
        engine.value(ids[k % len(ids)])
        lat.append((time.perf_counter() - t0) * 1000)

    arr = np.array(truth, dtype=float)

    def truth_stats(mask):
        sel = arr[mask]
        return {"n": int(len(sel)), "spread_mae": float(sel[:, 2].mean()),
                "price_mae": float(sel[:, 3].mean()), "fair_sd": float(np.median(sel[:, 4]))}

    return {
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "machine": platform.machine(), "cpus": os.cpu_count(), "seeds": list(seeds),
                "bonds": len(market.bonds), "days": len(market.days), "burn_in": BURN_IN},
        "methods": {k: _average(v) for k, v in methods.items()},
        "gain_vs_last": [float(x) for x in np.mean(gains, axis=0)],
        "gain_min_lower": float(min(g[1] for g in gains)),
        "buckets": [{"name": BUCKET_NAMES[b],
                     "engine": _average([x["engine"] for x in rows]),
                     "last": _average([x["last"] for x in rows])} for b, rows in enumerate(buckets)],
        "regime": {k: _average(v) for k, v in stress_rows.items()},
        "truth": {"all": truth_stats(np.ones(len(arr), bool)),
                  "never traded": truth_stats(arr[:, 1] == 1),
                  **{f"last trade {n}": truth_stats((arr[:, 0] == b) & (arr[:, 1] == 0))
                     for b, n in enumerate(BUCKET_NAMES)}},
        "ablation": ablation,
        "scenarios": scenarios,
        "performance": {"trades_per_sec": trades / seconds,
                        "value_p50_ms": float(np.percentile(lat, 50)),
                        "value_p99_ms": float(np.percentile(lat, 99)),
                        "total_seconds": time.perf_counter() - started},
    }
