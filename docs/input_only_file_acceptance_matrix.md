# Input-only file-level acceptance matrix

Updated 2026-12-04. This matrix records bounded acceptance evidence for PythonORE
invoked from `ore.xml`. A price marked accepted covers only the listed report
and product configurations; it does not imply general ORE file-level
compatibility. XVA remains diagnostic where indicated. Python runs use copied
input trees with no ORE output or expected-output tree; the ORE baseline is run
separately and compared after both programs finish.

## Matrix

| Case and raw inputs | Analytics checked | Fresh independent ORE comparison | Result | Scope / tolerance |
| --- | --- | --- | --- | --- |
| EUR vanilla swap, `Examples/MinimalSetup/Input` | `npv.csv`, `flows.csv` | Yes; fresh native process from a separate copy | **Accepted for these two reports** | NPV: 1 row, same schema, max numeric difference 0. Cashflows: 60 rows, same schema, max numeric difference `9.02e-10`; numeric tolerance `1e-6`. Curves, sensitivities and XVA are outside this result. |
| GBP/USD FX forward, `Examples/InputOnlyFx` | `npv.csv` for 3M, 1Y, 5Y, each currency direction | Yes; `scripts/run_input_only_fx_acceptance.py --fresh-ore ...` | **Accepted for NPV only** | Schema exact; configured tolerance `$10` in each trade currency and `1e-6` maturity-time. Five cases matched printed precision; two 5Y cases differ by `$0.77` and `$0.55`. No XVA, flows or exposure acceptance. |
| Cap, floor and collar portfolio, `Examples/Exposure/Input/ore_capfloor.xml` | Per-trade `npv.csv` rows; 128-path XVA and exposure diagnostics | Yes; a separate fresh native ORE run from raw inputs | **Pricing accepted narrowly; XVA diagnostic only** | Three unique rows (`cap_01`, `floor_01`, `collar_02`); each USD NPV residual is under `$150` (observed `$67.17`, `$68.66`, `$135.82`). For XVA, CVA/DVA/FBA/FCA signs agree, but numerical and exposure differences below remain; no overall file-level acceptance. |
| Three swaps plus GBP/USD forward, no active CSA, `Examples/ExposureWithCollateral` with `ActiveCSAFlag=false` | NPV, trade/netting EPE/ENE/PFE, CVA/DVA/FBA/FCA | Yes; separate fresh ORE baseline, 1,024 paths, seed 42, Sobol bridge | **Diagnostic only** | Portfolio NPV differs by `€3,769.79`; trade NPV differences range from `€0.10` to `€7,463.67`. CVA differs `€348.64` (0.23%), DVA `€2,925.21` (1.45%), FBA `€275.25` (0.29%), FCA `€78.01` (0.33%). Maximum trade EPE residuals range from `€16,954` to `€61,570`; max netting EPE residual after as-of is `€55,019`. These are not accepted as report parity. |
| Same mixed rates/FX portfolio with active CSA and 2W sticky-date MPOR | Process/report date mapping, paired closeout trade marks, exposure/XVA | Yes; separate fresh ORE run, paired 8-path diagnostic | **Diagnostic only; fail-closed** | Python process grid has 308 points (291 valuation dates plus closeout dates), consistent with ORE's grid construction. On the first future date, per-trade paired RMSE is `€30,363` (Swap_1), `€25,213` (Swap_2), `€85,155` (Swap_3), and `€12,105` (FX forward). Grid alignment is established; mark-level parity is not. Do not infer collateral/XVA acceptance. |

The cap/floor XVA comparator has matching top-level `xva.csv` columns, but
additional ORE funding decompositions (`FBAexOwnSP`, `FCAexOwnSP`, `FBAexAllSP`,
`FCAexAllSP`) are nonzero while the Python report currently emits zeros. Those
fields are an explicit report-level gap even where aggregate FBA/FCA are close.

## Cap/floor fresh-baseline values

The 128-path run used seed 42 and the same Sobol bridge configuration. Amounts
are as reported in each netting-set row:

| Netting set | Metric | ORE | Python | Python minus ORE |
| --- | --- | ---: | ---: | ---: |
| CPTY_A | CVA | 1,251.49 | 1,244.49 | -7.00 |
| CPTY_A | DVA | 1,044.84 | 1,035.82 | -9.02 |
| CPTY_A | FBA | 496.66 | 498.24 | +1.58 |
| CPTY_A | FCA | -194.36 | -193.46 | +0.90 |
| CPTY_B | CVA | 638.42 | 639.85 | +1.43 |
| CPTY_B | DVA | 2,047.26 | 2,013.67 | -33.59 |
| CPTY_B | FBA | 972.53 | 968.02 | -4.51 |
| CPTY_B | FCA | -99.26 | -99.57 | -0.31 |

The largest listed core-metric residual is CPTY_B DVA at `-1.64%`. Trade
exposure RMSEs in EUR are: cap ENE `71.64`, floor EPE `57.38`, collar EPE
`84.35` and ENE `45.11`. The small path count and nonzero trade exposure,
funding-decomposition and report-field differences keep this case diagnostic
only for XVA.

When an XML case requests CVA but not DVA/FVA/MVA, Python writes zero to those
unrequested metric columns. It no longer reports internal estimates as if
they had been requested by the case.

## Reproduction commands

Run from the repository root with the project Python environment and a built
native ORE executable:

```bash
PYTHONPATH=src python scripts/run_input_only_eur_swap_acceptance.py --ore-exe /path/to/ore
PYTHONPATH=src python scripts/run_input_only_fx_acceptance.py --fresh-ore /path/to/ore
PYTHONPATH=src:. pytest -q \
  tests/test_ore_snapshot_cli.py::TestOreSnapshotCli::test_clean_room_capfloor_cli_prices_all_trades_without_reference_outputs \
  tests/test_ore_snapshot_cli.py::TestOreSnapshotCli::test_portfolio_capfloor_price_dispatches_each_trade_and_writes_unique_npv_rows \
  tests/test_runtime_native_workflow.py::test_input_only_capfloor_loads_named_forward_curve_from_active_market_config
```

The cap/floor clean-room test checks absence of `Output` and `ExpectedOutput`
before Python starts, runs the ordinary CLI from `ore.xml`, and verifies unique
trade IDs, currencies and observed per-trade values. The independent native
baseline values above are comparator evidence only; Python runtime never reads
them.

## Test differential

Command on both detached worktrees, using Python 3.13 and the same environment:

```bash
PYTHONPATH=src:. python -m pytest -q --tb=line \
  tests/test_ore_snapshot_cli.py tests/test_runtime_native_workflow.py
```

Base `2643f9a42`: 67 failed, 202 passed, 1 skipped, 9 subtests passed. Feature
`0b2e336ef`: 66 failed, 205 passed, 1 skipped, 12 subtests passed. The only
base-only failing test is the stale `test_capfloor_price_only_surfaces_large_parity_break`, replaced by a
regression asserting the now-correct net portfolio NPV. All other failing test
IDs are shared; there are no feature-only failures in these modules. The
focused regressions listed above pass. The broad suite still has 66 existing
failures and therefore is not a clean-suite claim.

## Gate

Keep broad production/file-level acceptance closed. The bounded EUR swap
NPV/cashflow case and six FX forward NPV cases pass their stated report-level
tolerances. Cap/floor/collar price rows have a narrow observed price tolerance,
but XVA decomposition and exposure are not accepted. Mixed rates/FX XVA and
active-CSA MPOR are diagnostic only. Missing report analytics and the existing
shared test failures remain open work.
