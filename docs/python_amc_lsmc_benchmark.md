# Python AMC LSMC versus full direct pathwise XVA

Benchmark case: `Examples/Generated/USD_AllRatesProductsSnapshot_20PerType/Input`
(340 trades: 200 swaps, 80 cap/floors, 40 swaptions, 20 cashflows; one netting
set). Both modes used the same simulated NumPy paths. Direct mode priced all
paths. LSMC mode priced 25% of paths for training, then applied its fitted
netting-set valuation and closeout surfaces to the remaining 75%. Each timing
includes one warm-up; repeated rows use the median of 2 or 3 warm runs.

| Total paths | Basis order | Train / value paths | Direct (s) | LSMC (s) | Time saved | Direct CVA | LSMC CVA | CVA difference |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 2 | 64 / 192 | 1.917 | 1.788 | 6.7% | 549,565 | 506,106 | -7.9% |
| 1,024 | 2 | 256 / 768 | 2.494 | 1.962 | 21.4% | 463,087 | 445,476 | -3.8% |
| 4,096 | 2 | 1,024 / 3,072 | 4.944 | 2.577 | 47.9% | 443,350 | 399,706 | -9.8% |
| 4,096 | 4 | 1,024 / 3,072 | 4.990 | 2.621 | 47.5% | 443,350 | 422,053 | -4.8% |
| 4,096 | 8 | 1,024 / 3,072 | 4.936 | 2.652 | 46.3% | 443,350 | 437,164 | -1.4% |

At 4,096 paths, direct PV was -95,260,715. LSMC PV from the 1,024-path training
sample was -95,546,260 (a 0.30% shift). The 4,096-path peak EPE was within 0.1%
of direct for all three basis orders. Order 2 CVA was about 9.8% below direct;
order 8 reduced the gap to about 1.4%, while preserving most of the runtime
reduction. The fit diagnostics in the JSON output include per-date training
RMSE and effective regression order.

Raw reports: [256 paths, order 2](benchmarks/python_amc_lsmc/paths_256_order_2.json),
[1,024 paths, order 2](benchmarks/python_amc_lsmc/paths_1024_order_2.json), and
[4,096 paths at orders 2](benchmarks/python_amc_lsmc/paths_4096_order_2.json),
[4](benchmarks/python_amc_lsmc/paths_4096_order_4.json), and
[8](benchmarks/python_amc_lsmc/paths_4096_order_8.json).

## Readout

The corrected implementation trains and predicts on disjoint paths, so the
result is a genuine held-out regression estimate. It reduces pathwise product
pricing and shows a speed advantage on this portfolio. Accuracy depends strongly
on basis order: the default quadratic fit is too biased for this case. The
8th-order 4,096-path result is promising but still needs validation across more
portfolios and RNG modes before treating it as a production default.

Here LSMC means out-of-sample regression of simulated netting-set values for
AMC exposure valuation. Bermudan exercise pricing remains a separate backward
Longstaff-Schwartz calculation inside its product pricer.

Reproduce the quadratic benchmark with:

```bash
PYTHONPATH=src python3 scripts/diagnostics/benchmark_python_amc_lsmc.py \
  --paths 4096 --rng numpy --warmups 1 --repeats 3 --order 2
```

Use `--order 4` or `--order 8` for the basis sensitivity rows. Training fraction
defaults to `0.25`; override it with `--train-fraction`. The script writes a JSON
report with `--output PATH` and refuses to overwrite an existing file.
