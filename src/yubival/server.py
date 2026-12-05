"""Minimal analyst UI and JSON API on the standard library."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, timedelta
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .bond import RATINGS, Bond
from .daycount import CONVENTIONS
from .engine import Engine, Valuation
from .report import page, table


def to_dict(v: Valuation) -> dict:
    d = asdict(v)
    d["as_of"] = v.as_of.isoformat()
    for key in ("spread_bands", "price_bands"):
        d[key] = {f"{int(lv * 100)}": [round(a, 4), round(b, 4)] for lv, (a, b) in d[key].items()}
    return d


def parse_request(engine: Engine, q: dict[str, str]) -> tuple[Bond | str, float]:
    size = float(q.get("size", 5))
    if not 0 < size < 1e6:
        raise ValueError("size must be between 0 and 1,000,000")
    if q.get("bond_id"):
        return q["bond_id"], size
    years = float(q["years"])
    if not 0.1 <= years <= 40:
        raise ValueError("years must be between 0.1 and 40")
    today = engine.today
    return Bond("NEW", q.get("issuer") or "NEW-ISSUER", q["sector"], q["rating"], today - timedelta(days=1),
                today + timedelta(days=int(years * 365)), float(q["coupon"]) / 100, int(q.get("frequency", 2)),
                q.get("day_count", "30/360"), q.get("secured", "1") == "1"), size


def render(engine: Engine, v: Valuation) -> str:
    bands = [[f"{int(lv * 100)}%", f"{lo:.3f} to {hi:.3f}", f"{v.spread_bands[lv][0]:.0f} to {v.spread_bands[lv][1]:.0f}"]
             for lv, (lo, hi) in v.price_bands.items()]
    seen = "never" if v.days_since_trade is None else f"{v.days_since_trade} business days ago"
    return (f"<section><h2>{escape(v.bond_id)} as of {v.as_of}</h2><p>Clean price <b>{v.price:.3f}</b>, spread <b>{v.spread:.1f} bps</b>, "
            f"confidence grade <b>{v.grade}</b>, last traded: {seen}.</p>{table(['interval', 'price', 'spread bps'], bands)}"
            f"<h2>Where the spread comes from (bps)</h2>{table(list(v.components), [[f'{x:.1f}' for x in v.components.values()]])}</section>")


def form(engine: Engine) -> str:
    def options(values):
        return "".join(f"<option>{escape(v)}</option>" for v in values)

    return (f"<h1>Illiquid bond valuation</h1><p>Market data up to {engine.today}.</p>"
            f'<section><h2>Existing bond</h2><form><input name="bond_id" list="ids" placeholder="BOND0001" required>'
            f'<datalist id="ids">{options(sorted(engine.bonds))}</datalist> size (INR cr) <input name="size" value="5" size="5"><button>Value</button></form></section>'
            f'<section><h2>New, never-seen bond</h2><form>rating <select name="rating">{options(RATINGS)}</select>'
            f'sector <select name="sector">{options(engine.filter.sectors)}</select> years <input name="years" value="5" size="4">'
            f' coupon % <input name="coupon" value="9" size="4"> day count <select name="day_count">{options(CONVENTIONS)}</select>'
            ' secured <select name="secured"><option value="1">yes</option><option value="0">no</option></select>'
            ' issuer (optional) <input name="issuer" size="9"><button>Value</button></form></section>')


def make_server(engine: Engine, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: str, kind: str):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path not in ("/", "/api/value"):
                return self._send(404, "not found", "text/plain")
            api = url.path == "/api/value"
            try:
                result = engine.value(*parse_request(engine, q)) if (q or api) else None
            except (ValueError, KeyError) as exc:
                message = f"invalid request: {exc}"
                if api:
                    return self._send(400, json.dumps({"error": message}), "application/json")
                return self._send(400, page("Valuation", form(engine) + f"<section>{escape(message)}</section>"), "text/html")
            if api:
                return self._send(200, json.dumps(to_dict(result)), "application/json")
            self._send(200, page("Valuation", form(engine) + (render(engine, result) if result else "")), "text/html")

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)
