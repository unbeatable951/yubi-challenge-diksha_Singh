"""Command line: run | value | serve | export | fit."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .engine import Engine, by_day
from .evaluate import benchmark
from .fit import fit
from .io import load_market, save_market
from .market import generate
from .model import Params
from .report import build, markdown
from .server import make_server, parse_request, to_dict


def warm_engine(folder: str | None, seed: int) -> tuple[Engine, object]:
    if folder:
        market, rejected = load_market(folder)
        for message in rejected:
            print("rejected:", message, file=sys.stderr)
    else:
        market = generate(seed=seed)
    engine, grouped = Engine(market.bonds), by_day(market.trades)
    for day in market.days:
        engine.advance(day, market.curves[day])
        engine.process_day(grouped.get(day, []))
    return engine, market


def cmd_run(a) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("Running out-of-sample, ablation and stress benchmarks ...", flush=True)
    results = benchmark(log=lambda m: print(m, flush=True))
    market = generate(seed=results["env"]["seeds"][0])
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "BENCHMARKS.md").write_text(markdown(results))
    (out / "report.html").write_text(build(results, market))
    engine, _ = warm_engine(None, results["env"]["seeds"][0])
    sample = sorted(market.never_trades)[:5] + sorted(market.bonds)[:5]
    (out / "valuations.json").write_text(json.dumps([to_dict(engine.value(b)) for b in sample], indent=2))
    print("\n" + markdown(results))
    print(f"Wrote report.html, BENCHMARKS.md, results.json, valuations.json to {out}/")


def cmd_value(a) -> None:
    engine, _ = warm_engine(a.data, a.seed)
    query = {k: str(v) for k, v in (("bond_id", a.bond_id), ("size", a.size)) if v is not None}
    print(json.dumps(to_dict(engine.value(*parse_request(engine, query))), indent=2))


def cmd_serve(a) -> None:
    engine, _ = warm_engine(a.data, a.seed)
    print(f"Serving on http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    make_server(engine, a.host, a.port).serve_forever()


def cmd_export(a) -> None:
    save_market(generate(seed=a.seed), a.out)
    print(f"wrote bonds.csv, gsec.csv, trades.csv to {a.out}/")


def cmd_fit(a) -> None:
    market = load_market(a.data)[0] if a.data else generate(seed=a.seed)
    start = Params().scaled(q_rating=a.perturb, sd_issuer=a.perturb, obs_impact=a.perturb, obs_floor=a.perturb)
    params, score = fit(market, min(a.days, len(market.days)), start, rounds=a.rounds, log=print)
    print(params, f"\npredictive log-likelihood per trade: {score:.4f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="yubival", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, fn):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--seed", type=int, default=11)
        return p

    add("run", cmd_run).add_argument("--out", default="out")
    p = add("value", cmd_value)
    p.add_argument("bond_id")
    p.add_argument("--size", type=float)
    p.add_argument("--data")
    p = add("serve", cmd_serve)
    p.add_argument("--data")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    add("export", cmd_export).add_argument("--out", default="data/sample")
    p = add("fit", cmd_fit)
    p.add_argument("--data")
    p.add_argument("--days", type=int, default=150)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--perturb", type=float, default=1.0)
    args = parser.parse_args(argv)
    try:
        args.fn(args)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
