# Input-only GBP/USD FX forward

This example prices one GBP/USD FX forward from `ore.xml`, the portfolio, and raw market inputs. It does not need ORE-generated `npv.csv`, `flows.csv`, or `curves.csv` files. The Python CLI writes the requested ORE-schema NPV report to the configured `Setup/outputPath` and NPV `outputFileName`.

The supported configuration is deliberately narrow: one GBP/USD forward in either direction, USD NPV base currency, a future value date within five years, and NPV as the requested report. The active pricing configuration is `libor`, whose USD3M and GBP6M discount curves are bootstrapped through their configured USD1D and GBP1D dependencies. XVA, sensitivity, other products, other currency pairs, and unsupported curve IDs fail explicitly. An existing file under `Setup/outputPath` also fails before a report is written.

## Run

From the repository root:

```bash
python scripts/run_input_only_fx_example.py
```

The script makes a fresh temporary copy of only the example's `Input` and `SharedInput` directories, runs the ordinary Python CLI, and prints the generated USD NPV. Add an independent ORE baseline run when an ORE executable is available:

```bash
python scripts/run_input_only_fx_example.py \
  --compare-ore \
  --ore-exe "$ORE_EXE"
```

The Python run and ORE run use separate fresh directories. ORE outputs are created only after Python has finished pricing.

## Acceptance matrix

Run all six combinations of 3-month, 1-year, and 5-year maturity and GBP-buy/USD-buy direction against the checked-in fresh ORE reports:

```bash
python scripts/run_input_only_fx_acceptance.py
```

To regenerate each baseline in an independent ORE process instead:

```bash
python scripts/run_input_only_fx_acceptance.py \
  --fresh-ore "$ORE_EXE"
```

Acceptance checks the full 13-column NPV schema, currencies, notionals, trade identity, and maturity. It allows 10 units in the row's `NpvCurrency` for `NPV`, 10 units in the configured base currency for `NPV(Base)`, and 0.01 units in the corresponding currency for each notional column; maturity time uses a `1e-6` tolerance. The absolute NPV differences below are in the row's `NpvCurrency` (USD for GBP buys, GBP for USD buys):

| Value date | Bought currency | Python NPV | NPV currency | Fresh ORE NPV | Absolute difference |
| --- | --- | ---: | --- | ---: | ---: |
| 2016-05-05 | GBP | 1,098,714.362360 | USD | 1,098,714.362360 | 0.000000 |
| 2016-05-05 | USD | -787,829.013753 | GBP | -787,829.013753 | 0.000000 |
| 2017-02-06 | GBP | 1,086,457.474207 | USD | 1,086,457.474207 | 0.000000 |
| 2017-02-06 | USD | -779,040.258062 | GBP | -779,040.258062 | 0.000000 |
| 2021-02-05 | GBP | 1,186,092.353809 | USD | 1,186,091.579948 | 0.773861 |
| 2021-02-05 | USD | -850,483.074886 | GBP | -850,482.519991 | 0.554895 |

The checked-in reference CSVs are comparison fixtures only. They live outside the temporary runtime input tree and are never read by the Python CLI. The generated summary marks `parity_status` as `not_compared`; the independent acceptance script performs the comparison.

## Tests

```bash
python -m pytest tests/test_ore_snapshot_cli.py -q -k 'input_only'
```

These tests patch the ORE-reference loaders to fail if the input-only path tries to read an ORE report. They also check both directions, all three tenors, custom output names, unsupported analytics, and stale output rejection.
