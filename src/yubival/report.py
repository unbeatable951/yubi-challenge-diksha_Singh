"""Self-contained HTML report (inline SVG, no external assets)."""
from __future__ import annotations

from html import escape

import numpy as np

from .bond import Pricer
from .engine import Engine, by_day
from .market import Market

CSS = """:root{--bg:#f7f8fa;--card:#fff;--ink:#17202e;--mut:#5d687a;--line:#dde2ea;--acc:#2457c5;--band:#2457c522;--band2:#2457c540;--bad:#c2452d}
@media(prefers-color-scheme:dark){:root{--bg:#10141b;--card:#181e28;--ink:#e8ecf3;--mut:#9aa6b9;--line:#2b3442;--acc:#7aa2ff;--band:#7aa2ff22;--band2:#7aa2ff45;--bad:#ff8a70}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}main{max-width:980px;margin:auto;padding:24px 16px}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:16px 0;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600}h1{margin:0 0 4px}h2{margin:0 0 10px;font-size:17px}p{color:var(--mut)}
svg{width:100%;height:auto;font:11px system-ui;fill:var(--mut)}input,select,button{font:inherit;padding:6px 8px;margin:3px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--ink)}a{color:var(--acc)}"""


def page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{escape(title)}</title><style>{CSS}</style><main>{body}</main></html>")


def table(head, rows) -> str:
    h = "".join(f"<th>{escape(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def result_tables(r: dict) -> list[tuple[str, list, list]]:
    """The benchmark as (title, header, rows); shared by the HTML and markdown writers."""
    def line(name, d):
        return [name, f"{d['mae']:.2f}", f"{d['median_ae']:.2f}", f"{d['cov50']:.1%}", f"{d['cov80']:.1%}",
                f"{d['cov95']:.1%}", f"{d['winkler80']:.1f}"]

    head = ["", "MAE bps", "median AE", "cover 50", "cover 80", "cover 95", "Winkler 80 (lower is better)"]
    names = {"engine": "this engine", "matrix": "matrix pricing", "last": "last trade carried"}
    out = [("Next-trade forecasts, out of sample", head, [line(names[k], v) for k, v in r["methods"].items()])]
    out.append(("By days since the bond last traded", ["bucket", "n", "engine MAE", "last-trade MAE", "engine cover 80",
                "engine width 80", "last-trade width 80"],
                [[b["name"], f"{b['engine']['n']:.0f}", f"{b['engine']['mae']:.1f}", f"{b['last']['mae']:.1f}",
                  f"{b['engine']['cov80']:.1%}", f"{b['engine']['width80']:.1f}", f"{b['last']['width80']:.1f}"]
                 for b in r["buckets"]]))
    out.append(("Against the hidden true fair value (all bonds, sampled every 10 days)",
                ["group", "n", "spread MAE bps", "price MAE per 100", "median model sd bps"],
                [[k, v["n"], f"{v['spread_mae']:.2f}", f"{v['price_mae']:.3f}", f"{v['fair_sd']:.1f}"]
                 for k, v in r["truth"].items()]))
    out.append(("Ablation", head, [line(k, v) for k, v in r["ablation"].items()]))
    out.append(("Calm and stress windows", head, [line(k, v) for k, v in r["regime"].items()]))
    out.append(("Stress scenarios", head, [line(f"{k}: {names[m]}", d) for k, v in r["scenarios"].items() for m, d in v.items()]))
    return out


def markdown(r: dict) -> str:
    e, p = r["env"], r["performance"]
    lines = ["# Benchmark results", "", f"Environment: Python {e['python']}, NumPy {e['numpy']}, {e['machine']}, {e['cpus']} CPUs. "
             f"Seeds {e['seeds']}, {e['bonds']} bonds, {e['days']} business days, first {e['burn_in']} days excluded from scoring. "
             "All data is synthetic.", "",
             f"Throughput {p['trades_per_sec']:.0f} trades/s; valuation latency p50 {p['value_p50_ms']:.3f} ms, "
             f"p99 {p['value_p99_ms']:.3f} ms; benchmark wall time {p['total_seconds']:.0f} s.", "",
             "MAE reduction vs last-trade baseline (day-block bootstrap, mean of per-seed estimate and 95% bounds): "
             "{:.2f} bps [{:.2f}, {:.2f}].".format(*r["gain_vs_last"]), ""]
    for title, head, rows in result_tables(r):
        lines += [f"## {title}", "", "| " + " | ".join(h or "method" for h in head) + " |", "|" + "---|" * len(head)]
        lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]
    return "\n".join(lines)


def series_chart(market: Market, bond_id: str) -> str:
    engine, grouped = Engine(market.bonds), by_day(market.trades)
    mean, lo, hi, dots = [], [], [], []
    for i, day in enumerate(market.days):
        engine.advance(day, market.curves[day])
        engine.process_day(grouped.get(day, []))
        v = engine.value(bond_id)
        mean.append(v.spread)
        lo.append(v.spread_bands[0.80][0])
        hi.append(v.spread_bands[0.80][1])
        for t in grouped.get(day, []):
            if t.bond_id == bond_id:
                dots.append((i, Pricer(market.bonds[bond_id], day, market.curves[day]).spread(t.price)))
    truth = market.truth.get(bond_id)
    n, start = len(market.days), 30
    top = float(np.percentile(hi[start:], 99.5)) * 1.1
    bottom = max(0.0, float(np.percentile(lo[start:], 0.5)) * 0.8)
    x = lambda i: 45 + (i - start) / (n - 1 - start) * 885
    y = lambda v: 270 - (min(max(v, bottom), top) - bottom) / (top - bottom) * 250
    path = lambda seq: " ".join(f"{x(i):.1f},{y(seq[i]):.1f}" for i in range(start, n))
    band = path(hi) + " " + " ".join(f"{x(i):.1f},{y(lo[i]):.1f}" for i in range(n - 1, start - 1, -1))
    svg = [f'<svg viewBox="0 0 940 292" role="img" aria-label="spread estimate over time for {escape(bond_id)}">']
    for v in np.linspace(bottom, top, 5):
        svg.append(f'<line x1="45" x2="930" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--line)"/><text x="2" y="{y(v) + 4:.1f}">{v:.0f}</text>')
    svg.append(f'<polygon points="{band}" fill="var(--band)"/><polyline points="{path(mean)}" fill="none" stroke="var(--acc)" stroke-width="2"/>')
    if truth is not None:
        svg.append(f'<polyline points="{path(truth)}" fill="none" stroke="var(--ink)" stroke-dasharray="4 3"/>')
    svg += [f'<circle cx="{x(i):.1f}" cy="{y(s):.1f}" r="3.5" fill="var(--bad)"/>' for i, s in dots if i >= start]
    svg.append(f'<text x="45" y="288">{market.days[start]}</text><text x="860" y="288">{market.days[-1]}</text></svg>')
    return "".join(svg)


def coverage_chart(r: dict) -> str:
    x = lambda v: 50 + (v - 0.4) / 0.6 * 380
    y = lambda v: 320 - (v - 0.4) / 0.6 * 300
    svg = ['<svg viewBox="0 0 460 345" style="max-width:520px" role="img" aria-label="calibration: nominal against empirical coverage">',
           f'<line x1="{x(.4)}" y1="{y(.4)}" x2="{x(1)}" y2="{y(1)}" stroke="var(--mut)" stroke-dasharray="4 3"/>']
    for v in (0.5, 0.8, 0.95):
        svg.append(f'<text x="{x(v) - 10}" y="340">{v:.0%}</text><text x="8" y="{y(v) + 4}">{v:.0%}</text>')
    for name, d, colour in (("conformal", r["ablation"]["full model"], "var(--acc)"),
                            ("raw Gaussian", r["ablation"]["no conformal (raw Gaussian bands)"], "var(--bad)")):
        pts = [(x(lv), y(d[f"cov{int(lv * 100)}"])) for lv in (0.5, 0.8, 0.95)]
        svg.append(f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
        svg += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{colour}"/>' for a, b in pts]
    svg.append('<text x="60" y="30" style="fill:var(--acc)">conformal</text><text x="60" y="46" style="fill:var(--bad)">raw Gaussian</text></svg>')
    return "".join(svg)


def build(r: dict, market: Market) -> str:
    traded: dict[str, int] = {}
    for t in market.trades:
        traded[t.bond_id] = traded.get(t.bond_id, 0) + 1
    thin = min((b for b in traded if traded[b] >= 6), key=lambda b: (traded[b], b))
    p = r["performance"]
    body = ("<h1>Illiquid bond valuation: evaluation report</h1><p>Synthetic data with known ground truth. "
            f"Throughput {p['trades_per_sec']:.0f} trades/s, valuation p99 {p['value_p99_ms']:.3f} ms.</p>"
            f"<section><h2>Thinly traded bond {escape(thin)} ({traded[thin]} trades)</h2>{series_chart(market, thin)}"
            "<p>Line: estimate. Band: 80% interval for the next trade. Dashed: hidden true spread. Dots: observed trades. Spread in bps.</p></section>"
            f"<section><h2>Calibration: nominal against empirical coverage</h2>{coverage_chart(r)}<p>Closer to the diagonal is better.</p></section>")
    body += "".join(f"<section><h2>{escape(t)}</h2>{table(h, rows)}</section>" for t, h, rows in result_tables(r))
    return page("Valuation report", body)
