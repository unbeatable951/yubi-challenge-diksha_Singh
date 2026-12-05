# Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** [FULL NAME]
**Institution & Roll Identifier:** [COLLEGE | ROLL NUMBER]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Most corporate bonds trade rarely, so last prices are stale or absent. A desk needs a price **and** how far to trust it: an 80% interval should contain the next trade about 80% of the time, even under bad prints and stress.

## 2. Solution Approach and Use Case
1. Load term sheets, government-curve quotes and trades.
2. Convert each price to a Z-spread, removing coupon, day-count and rate effects.
3. Share information across bonds through rating, sector, tenor, security, issuer and bond factors.
4. An analyst picks a bond, or describes an unseen one, and a trade size.
5. The engine returns price, spread, 50/80/95% bands, grade A–D, days since last trade and a decomposition.

**Trade-off.** I chose a linear state-space model over trees or neural nets for sparse data, posterior variance, incremental updates and explainability, at the cost of nonlinearity. The filter gives *relative* uncertainty; conformal calibration sets its *scale*.

## 3. User Interface
A web page and JSON API (`make serve`), plus an HTML report with a thin bond's history, calibration plot and tables.

## 4. Architecture and Technical Approach
**Formulation.** Spread of trade k: y = h'x + e, with Var(e) = floor² + impact²/size. State x holds seven correlated rating levels (random walk), sector effects and tenor slopes (random walk), and issuer and bond effects (mean-reverting).

- **Update:** scalar Kalman, O(n²), no matrix inversion.
- **Robustness:** Student-t weight min(1,(ν+1)/(ν+z²)) inflates noise for surprising prints.
- **Regimes:** an EWMA of squared innovations inflates rating-level process noise.
- **Monotonicity:** weighted isotonic regression on rating levels at read time.
- **Calibration:** rolling conformal quantiles of |error|/sd per staleness bucket, with adaptive-conformal correction.
- **Pricing:** Nelson-Siegel curve; safeguarded Newton spread solver.
- **Runtime:** NumPy only; dense covariance is simple and fast at this size.

## 5. Invariants and Edge Conditions
Tested invariants:
- No look-ahead; same-day trades never see each other.
- Deterministic and independent of row order.
- Covariance symmetric positive semidefinite.
- Bands nested around the point; a staler bucket never gets a smaller multiplier.
- Otherwise identical new-issuer bonds: worse rating never prices higher.
- Fair-value variance grows during silence and falls after a trade.
- Price/spread round trip within 1e-7 bps.

Adversarial cases: absurd prints (bounded influence), persistent genuine moves (accepted), invalid prices, dirty CSV rows, bad API requests, backward time. **Limit:** coordinated repeated false prints look like a real move.

## 6. Empirical Benchmarks
Environment: Python 3.13, NumPy 2.5.3, x86_64, 2 CPUs. Synthetic markets: 300 bonds, 420 days, seeds 11/23/37, scored after day 210. Reproduce with `make run`.

| Next-trade forecast | MAE bps | Coverage 50/80/95 | Winkler-80 |
|---|---|---|---|
| This engine | 13.9 | 50.5 / 80.3 / 95.3% | 86 |
| Matrix pricing | 29.4 | 50.7 / 80.5 / 95.4% | 165 |
| Last trade | 21.0 | 50.2 / 80.2 / 95.1% | 135 |

- MAE gain over last trade: 7.0 bps (day-block bootstrap, averaged per-seed 95% bounds 6.1–8.0).
- Bonds silent over 60 days: 14.4 vs 47.0 bps.
- Never-traded bonds against hidden truth: 12.3 bps spread, 0.54 price points.
- Ablation: removing robust updates raises MAE to 16.3; removing regime inflation to 14.7. Without conformal, coverage is 58/84/93%; Winkler barely changes, so conformal buys calibration, not sharpness.
- 2.5× credit shock: MAE 29.2 vs 32.5, a much smaller edge.
- About 2,900 trades/s; valuation p99 about 0.13 ms.

**Caveat.** Data is synthetic. The generator has jumps and nonlinearities the model lacks, but both were written together, so expect worse on real data. Seed 7 was used for development. Shipped parameters are hand-set; `make fit` can re-estimate four.

## 7. Trade-offs and Scale Limits
Dense covariance buys exact cross-bond learning at O(n²) cost. A short 12-day test at 10× bonds (3,616 states, 105 MB) fell from about 3,500 to **33 trades/s**. Remedy: exploit the block structure (marginalise bond effects conditionally on shared factors, or use a sparse information filter), batch same-day updates into BLAS-3 operations, and partition issuers across workers with a shared factor service. Also missing: persisted state, optionality, rating migrations. Coverage is empirical and marginal, not guaranteed per bond or during abrupt shifts. Bands target next trades; fair-value standard deviation is not separately calibrated.

## 8. AI Assistance Audit Log
**Tool:** Claude (Anthropic), via Claude Code, used for design, code, tests and this draft.

**Flaw 1: order-dependent valuations.** The first AI-written engine processed same-day trades in file order. The robust update and regime statistic are order-sensitive, and trades carry no timestamps. A CSV round-trip test failed because the loader sorted rows differently from the generator. Fix: canonical same-day ordering, plus a shuffled-input test.

**Flaw 2: hung test command.** An AI-issued shell line contained `cat >` with no input, so it waited on stdin until timeout and resembled a slow engine. Timing small runs showed the engine was fast, which isolated the command.
