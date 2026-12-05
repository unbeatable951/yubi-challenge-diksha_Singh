# Illiquid Bond Valuation with Calibrated Uncertainty

Yubi Engineering Campus Challenge, Problem 2: *Illiquid Asset Valuation & Uncertainty Calibration*.

For any fixed-coupon bond, including one that has never traded, the engine returns a clean price,
a Z-spread, 50/80/95% intervals for the next trade, a confidence grade and a spread decomposition.

## Run

```bash
make run          # build the Docker image and run the full evaluation; outputs in ./out
```

Without Docker (Python 3.12+; the image uses 3.13):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r requirements.lock
make local        # same evaluation (about 2 minutes on 2 CPUs)
make test         # 50 tests
make serve        # analyst UI at http://localhost:8000
```

Outputs: `out/report.html`, `out/BENCHMARKS.md`, `out/results.json`, `out/valuations.json`.
A copy of one run is in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**All bundled data is synthetic.** No API key or network access is needed at run time.

## Execution flow

```
term sheets ─┐
G-sec quotes ─┼─► Nelson-Siegel curve ─► cash flows ─► trade price → Z-spread
trades ──────┘                                              │
                       each business day:                   ▼
        predict (state drifts, variance grows) ─► forecast today's trades (recorded)
                 ─► robust Kalman update ─► conformal calibrator update
                                                            │
                             value(bond, size) ─► price, bands, grade, decomposition
```

| module (`src/yubival/`) | responsibility |
|---|---|
| `daycount`, `bond`, `curve` | conventions, cash flows, price/spread solver, government curve |
| `model` | hierarchical state-space filter, robust update, rating monotonicity |
| `calibration` | online conformal calibration by staleness |
| `engine` | causal day loop and `value()` |
| `fit` | noise-parameter search on predictive likelihood |
| `market` | synthetic market with hidden true spreads |
| `baselines`, `evaluate`, `report` | comparisons, ablations, stress tests |
| `io`, `server`, `cli` | CSV input, web UI and JSON API, commands |

## Your own data

Put three CSV files in a folder (`make sample` writes examples to `data/sample/`):

| file | columns |
|---|---|
| `bonds.csv` | bond_id, issuer, sector, rating (AAA, AA+, AA, A, BBB, BB, B), issue_date, maturity, coupon (decimal), frequency, day_count (30/360, ACT/365F, ACT/ACT), secured (0/1) |
| `gsec.csv` | date, tenor (years), zero_rate (decimal, continuous); at least 4 tenors per date |
| `trades.csv` | date, bond_id, price (clean, per 100), size (INR crore) |

```bash
PYTHONPATH=src python3 -m yubival serve --data data/sample
PYTHONPATH=src python3 -m yubival value BOND0001 --data data/sample --size 10
curl "http://localhost:8000/api/value?rating=A&sector=NBFC&years=5&coupon=9"
```

Each date in `gsec.csv` is treated as one business day. Invalid trade rows are rejected and listed with line numbers.

## Scope limits

Fixed-coupon bullet bonds only (no calls, puts, amortisation or floaters). Rating is static reference data.
Dense covariance suits hundreds to about a thousand bonds. Not validated on real market data.
