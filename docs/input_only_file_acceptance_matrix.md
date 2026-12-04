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

The XVA comparator checks the netting-set aggregate by key and reports row
coverage. ORE writes an aggregate row and allocated trade rows; Python currently
writes only the netting-set row. The schemas match, but the missing trade rows
are an explicit report-level gap. Python now populates ORE's four funding
decomposition fields from configured funding curves and survival weights.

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

ORE can populate DVA when `dvaName` is configured and FBA/FCA when funding
curves are configured, even if corresponding XML metric switches are `N`.
Python follows those configured-name conditions. When neither an own default
name nor funding curves are present, those report amounts remain zero.

## Fresh paired XVA diagnostics (8 paths, seed 42)

These low-path runs are diagnostics, not acceptance thresholds. For the no-CSA
mixed rates/FX case, the aggregate XVA schema matches. Python versus ORE is:

| Metric | Python | ORE | Absolute difference |
| --- | ---: | ---: | ---: |
| CVA | 119,614.57 | 119,431.47 | 183.10 |
| DVA | 86,404.11 | 87,876.29 | 1,472.18 |
| FBA | 41,035.80 | 41,261.09 | 225.29 |
| FCA | -18,371.20 | -18,318.80 | 52.40 |
| FBAexOwnSP | 44,768.33 | 45,054.89 | 286.56 |
| FCAexOwnSP | -19,942.31 | -19,911.81 | 30.50 |
| FBAexAllSP | 47,208.22 | 47,505.61 | 297.39 |
| FCAexAllSP | -20,971.75 | -20,943.52 | 28.23 |

The active-CSA, NoLag, sticky-date 2W-MPOR pair was rerun from clean input-only
copies after removing a duplicate FX-forward row from the source fixture (the
diagnostic now avoids appending a second forward when one is already present).
Aggregate XVA differences were CVA `+€715.60` (6.86%), DVA `+€1,150.94`
(6.60%), FBA `+€632.71` (7.58%) and FCA `-€107.61` (6.53%). Funding
decomposition differences ranged from `€119.32` to `€776.97`. Netting exposure
maximum absolute residuals were EPE `€219,949`, ENE `€471,058`, PFE `€795,996`;
ExpectedCollateral's maximum residual was `€59,112`, tracking the existing t0
simulation-cube versus pricing-NPV wedge. Paired closeout trade-mark first-date
RMSEs remain `€12,196` (FX), `€30,127` (Swap_1), `€25,001` (Swap_2), and
`€84,902` (Swap_3). These differences are material for report parity, so no
tolerance was widened and active-CSA XVA remains diagnostic-only.

The comparator reports Python's one netting-set XVA row versus ORE's five rows
(aggregate plus four allocated trade rows). It compares the blank-TradeId ORE
aggregate row and lists the four missing Python trade keys explicitly.

## Reproduction commands

Run from the repository root with the project Python environment and a built
native ORE executable:

```bash
PYTHONPATH=src python scripts/run_input_only_eur_swap_acceptance.py --ore-exe /path/to/ore
PYTHONPATH=src python scripts/run_input_only_fx_acceptance.py --fresh-ore /path/to/ore
PYTHONPATH=src:. python scripts/run_mixed_rates_fx_xva_diagnostic.py \
  --ore-exe /path/to/ore --input-dir /path/to/clean/ORE/Input \
  --paths 8 --seed 42 --paired-paths --work-dir /tmp/mixed-rates-fx-check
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
