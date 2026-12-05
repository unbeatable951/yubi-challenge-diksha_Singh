import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest
from conftest import replay

from yubival.io import load_market, save_market
from yubival.server import make_server


def test_csv_round_trip_gives_same_forecasts(tmp_path, small_market):
    save_market(small_market, tmp_path)
    loaded, rejected = load_market(tmp_path)
    assert not rejected and len(loaded.trades) == len(small_market.trades)
    a = replay(small_market, 40)[0]
    b = replay(loaded, 40)[0]
    ids = list(small_market.bonds)[:20]
    assert np.allclose([a.value(i).spread for i in ids], [b.value(i).spread for i in ids], atol=0.01)


def test_dirty_rows_are_rejected_with_line_numbers(tmp_path, small_market):
    save_market(small_market, tmp_path)
    day, bond = small_market.days[0], next(iter(small_market.bonds))
    with (tmp_path / "trades.csv").open("a") as fh:
        fh.write(f"{day},{bond},-1,5\n{day},NOPE,100,5\n{day},{bond},nan,5\n{day},{bond},100,0\nbad,{bond},100,1\n")
    loaded, rejected = load_market(tmp_path)
    assert len(rejected) == 5 and all("line" in r for r in rejected)
    assert len(loaded.trades) == len(small_market.trades)


def test_missing_column_is_a_clear_error(tmp_path, small_market):
    save_market(small_market, tmp_path)
    (tmp_path / "gsec.csv").write_text("date,tenor\n")
    with pytest.raises(ValueError, match="zero_rate"):
        load_market(tmp_path)


def test_http_api(warm):
    server = make_server(warm, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        body = json.load(urlopen(f"{base}/api/value?bond_id={next(iter(warm.bonds))}&size=10"))
        assert body["price_bands"]["95"][0] <= body["price"] <= body["price_bands"]["95"][1]
        new = json.load(urlopen(f"{base}/api/value?rating=A&sector=NBFC&years=5&coupon=9"))
        assert new["days_since_trade"] is None
        assert b"Illiquid bond valuation" in urlopen(base + "/").read()
        for bad in ("bond_id=NOPE", "bond_id=x&size=-1", "rating=A", "rating=Q&sector=NBFC&years=5&coupon=9"):
            with pytest.raises(HTTPError) as exc:
                urlopen(f"{base}/api/value?{bad}")
            assert exc.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
