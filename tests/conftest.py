import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yubival.engine import Engine, by_day  # noqa: E402
from yubival.market import generate  # noqa: E402


def replay(market, upto=None, engine=None):
    engine = engine or Engine(market.bonds)
    grouped, preds = by_day(market.trades), []
    for day in market.days[:upto]:
        engine.advance(day, market.curves[day])
        preds += engine.process_day(grouped.get(day, []))
    return engine, preds


@pytest.fixture(scope="session")
def small_market():
    return generate(seed=101, n_days=140, n_issuers=25, n_bonds=100)


@pytest.fixture()
def warm(small_market):
    return replay(small_market)[0]
