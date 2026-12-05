# Benchmark results

Environment: Python 3.13.18, NumPy 2.5.3, x86_64, 2 CPUs. Seeds [11, 23, 37], 300 bonds, 420 business days, first 210 days excluded from scoring. All data is synthetic.

Throughput 2939 trades/s; valuation latency p50 0.079 ms, p99 0.127 ms; benchmark wall time 95 s.

MAE reduction vs last-trade baseline (day-block bootstrap, mean of per-seed estimate and 95% bounds): 7.02 bps [6.11, 7.98].

## Next-trade forecasts, out of sample

| method | MAE bps | median AE | cover 50 | cover 80 | cover 95 | Winkler 80 (lower is better) |
|---|---|---|---|---|---|---|
| this engine | 13.93 | 7.58 | 50.5% | 80.3% | 95.3% | 86.4 |
| matrix pricing | 29.43 | 18.63 | 50.7% | 80.5% | 95.4% | 164.8 |
| last trade carried | 20.95 | 10.38 | 50.2% | 80.2% | 95.1% | 135.0 |

## By days since the bond last traded

| bucket | n | engine MAE | last-trade MAE | engine cover 80 | engine width 80 | last-trade width 80 |
|---|---|---|---|---|---|---|
| 0-5d | 4417 | 13.8 | 17.8 | 78.8% | 29.0 | 40.4 |
| 6-20d | 1305 | 13.9 | 23.3 | 84.0% | 35.7 | 54.4 |
| 21-60d | 423 | 15.4 | 37.9 | 83.6% | 38.1 | 73.3 |
| >60d / never | 141 | 14.4 | 47.0 | 84.3% | 41.1 | 122.9 |

## Against the hidden true fair value (all bonds, sampled every 10 days)

| group | n | spread MAE bps | price MAE per 100 | median model sd bps |
|---|---|---|---|---|
| all | 18900 | 8.41 | 0.384 | 12.3 |
| never traded | 3255 | 12.31 | 0.539 | 15.5 |
| last trade 0-5d | 5356 | 5.91 | 0.265 | 8.1 |
| last trade 6-20d | 4092 | 8.10 | 0.369 | 11.8 |
| last trade 21-60d | 3323 | 8.36 | 0.389 | 12.8 |
| last trade >60d / never | 2874 | 9.18 | 0.447 | 14.2 |

## Ablation

| method | MAE bps | median AE | cover 50 | cover 80 | cover 95 | Winkler 80 (lower is better) |
|---|---|---|---|---|---|---|
| full model | 13.93 | 7.58 | 50.5% | 80.3% | 95.3% | 86.4 |
| no robust update (Gaussian) | 16.34 | 9.06 | 50.2% | 80.2% | 95.0% | 100.7 |
| no regime inflation | 14.66 | 7.62 | 50.5% | 80.4% | 95.3% | 93.2 |
| no conformal (raw Gaussian bands) | 13.93 | 7.58 | 58.0% | 83.8% | 93.0% | 86.8 |

## Calm and stress windows

| method | MAE bps | median AE | cover 50 | cover 80 | cover 95 | Winkler 80 (lower is better) |
|---|---|---|---|---|---|---|
| calm | 12.67 | 7.43 | 50.9% | 80.6% | 95.5% | 75.1 |
| stress | 16.88 | 7.94 | 49.6% | 79.6% | 94.9% | 112.8 |

## Stress scenarios

| method | MAE bps | median AE | cover 50 | cover 80 | cover 95 | Winkler 80 (lower is better) |
|---|---|---|---|---|---|---|
| no shock: this engine | 12.15 | 7.17 | 50.4% | 80.0% | 95.2% | 71.6 |
| no shock: last trade carried | 18.29 | 9.73 | 50.2% | 80.3% | 95.1% | 115.0 |
| 2.5x credit shock: this engine | 29.24 | 8.36 | 50.8% | 80.7% | 95.7% | 230.9 |
| 2.5x credit shock: last trade carried | 32.45 | 11.54 | 50.1% | 80.2% | 95.1% | 234.8 |
| 8% bad prints: this engine | 27.32 | 8.60 | 50.2% | 80.4% | 95.1% | 211.9 |
| 8% bad prints: last trade carried | 44.85 | 12.23 | 50.3% | 80.2% | 95.2% | 355.5 |
