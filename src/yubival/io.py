"""CSV interchange so the engine can run on external (out-of-sample) data."""
from __future__ import annotations

import csv
import math
from datetime import date
from pathlib import Path

from .bond import Bond
from .curve import Curve
from .market import GSEC_TENORS, Market, Trade


def _rows(path: Path, required: set[str]):
    if not path.is_file():
        raise ValueError(f"missing input file: {path}")
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            yield line, row


def _flag(value: str) -> bool:
    v = value.strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    raise ValueError(f"not a boolean: {value!r}")


def load_market(folder: str | Path) -> tuple[Market, list[str]]:
    """Load bonds.csv, gsec.csv, trades.csv. Bad trade rows are rejected and reported."""
    folder = Path(folder)
    bonds: dict[str, Bond] = {}
    cols = {"bond_id", "issuer", "sector", "rating", "issue_date", "maturity", "coupon",
            "frequency", "day_count", "secured"}
    for line, r in _rows(folder / "bonds.csv", cols):
        if r["bond_id"] in bonds:
            raise ValueError(f"bonds.csv line {line}: duplicate bond_id {r['bond_id']}")
        bonds[r["bond_id"]] = Bond(
            r["bond_id"], r["issuer"], r["sector"], r["rating"],
            date.fromisoformat(r["issue_date"]), date.fromisoformat(r["maturity"]),
            float(r["coupon"]), int(r["frequency"]), r["day_count"], _flag(r["secured"]))
    quotes: dict[date, list[tuple[float, float]]] = {}
    for _, r in _rows(folder / "gsec.csv", {"date", "tenor", "zero_rate"}):
        quotes.setdefault(date.fromisoformat(r["date"]), []).append((float(r["tenor"]), float(r["zero_rate"])))
    if not bonds or not quotes:
        raise ValueError("bonds.csv and gsec.csv must not be empty")
    curves = {d: Curve.fit(*zip(*q)) for d, q in sorted(quotes.items())}
    trades, rejected = [], []
    for line, r in _rows(folder / "trades.csv", {"date", "bond_id", "price", "size"}):
        try:
            t = Trade(date.fromisoformat(r["date"]), r["bond_id"], float(r["price"]), float(r["size"]))
            if t.bond_id not in bonds:
                raise ValueError("unknown bond_id")
            if t.day not in curves:
                raise ValueError("no government curve for this date")
            if not (math.isfinite(t.price) and t.price > 0 and math.isfinite(t.size) and t.size > 0):
                raise ValueError("price and size must be positive and finite")
            if not bonds[t.bond_id].issue_date <= t.day < bonds[t.bond_id].maturity:
                raise ValueError("trade outside bond life")
            trades.append(t)
        except ValueError as exc:
            rejected.append(f"trades.csv line {line}: {exc}")
    trades.sort(key=lambda t: (t.day, t.bond_id, t.size, t.price))
    return Market(bonds, list(curves), curves, trades), rejected


def save_market(market: Market, folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, header, rows):
        with (folder / name).open("w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    write("bonds.csv", ["bond_id", "issuer", "sector", "rating", "issue_date", "maturity", "coupon",
                        "frequency", "day_count", "secured"],
          ([b.bond_id, b.issuer, b.sector, b.rating, b.issue_date, b.maturity, b.coupon, b.frequency,
            b.day_count, int(b.secured)] for b in market.bonds.values()))
    write("gsec.csv", ["date", "tenor", "zero_rate"],
          ([d, t, f"{float(market.curves[d].zero(t)[0]):.8f}"] for d in market.days for t in GSEC_TENORS))
    write("trades.csv", ["date", "bond_id", "price", "size"],
          ([t.day, t.bond_id, t.price, t.size] for t in market.trades))
