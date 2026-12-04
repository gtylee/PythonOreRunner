# PyTorch AAD and native ORE validation

## Coverage found at the feature tip

| Product path | PyTorch AAD available | Validation status |
| --- | --- | --- |
| Domestic vanilla IRS curve DV01 | Yes, through `portfolio_curve_dv01_torch` / `run_case_sensitivities(method="aad")` | Native ORE example ran; PyTorch comparison blocked because `torch` is not installed in the available Python 3.14 runtime. |
| Single FX forward PDE | Yes, through `price_lgm_fx_forward_pde_aad`; restricted to the documented one-trade/two-currency PDE scope | Native ORE example ran and emitted spot/curve sensitivity rows; the ORE case does not contain the reports required by the existing ORE-to-PDE adapter. |
| Cap/floor pricing | Torch pricing is used in the runtime; the current `capfloor_npv_torch` path runs under `torch.inference_mode()` and does not expose AAD gradients | Not an AAD product today. Native ORE cap/floor pricing/sensitivity can be run, but should be labelled native-only or fallback until an autograd path is added. |
| Other products or unsupported CSA/MPOR/model configurations | AAD is not generally exposed | `run_case_sensitivities(method="auto")` can select the Python quote-bump fallback for its supported Python products; report its returned `method` and `reason` instead of describing it as AAD. |

## Fresh native runs

The cases below were copied from `/Users/gordonlee/Documents/Engine/Examples` into separate directories under `/private/tmp`; the native executable was reused, and the source examples were not edited. Results were generated during this validation rather than read from checked-in `Output` folders.

The native command was `/Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore Input/<ore-file>` from each copied case directory. The run directories were `/private/tmp/pythonore-aad-validation-native-20261204`, `/private/tmp/pythonore-aad-validation-rates-20261204`, and `/private/tmp/pythonore-aad-validation-cap-20261204` respectively. Rates used a one-trade portfolio copy and a two-factor 1Y central-shift sensitivity configuration. Cap/floor used the Example 6 EUR-EURIBOR-6M CapFloor trade with simulation and XVA disabled for the native NPV run.

| Case | Native runtime | Native value / risk rows |
| --- | ---: | --- |
| Legacy Example 71, FXNDF (as-of 2016-02-05) | 0.38 s | FX spot central-difference report: `Delta=13,722.95` for a 1% relative spot bump (`ShiftSize=0.013946`). Sensitivity report base NPV: 227,458.84 USD. |
| Legacy Example 15, SWAP_EUR filtered to one vanilla swap | 7.24 s | Sensitivity report base NPV: -262,631.05 EUR; reported 1Y discount-curve delta +794.79 and 1Y EUR-EURIBOR-6M index-curve delta -18,984.25. The broader example configuration also runs stress analytics. |
| Legacy Example 6, portfolio 1 filtered to its EUR-EURIBOR-6M CapFloor trade | 0.36 s | Native NPV: -559,849.94 EUR. This confirms native rate cap/floor pricing only; the current Python torch pricer does not expose AAD. |

ORE report sensitivities are scoped to each example's configured factors and conventions. The sample AAD/ORE rows still need a direct numerical comparison on a PyTorch-enabled environment; native values above are not presented as that comparison.

## Comparison helper

`pythonore.benchmarks.aad_native_compare.compare_factor_rows` matches signed values by factor, supports an explicit factor-name map, fails on missing or duplicate factors, and reports absolute and relative errors plus sign agreement. Export AAD and native risk rows independently, normalize both to the same units (for example, signed currency change per +1 bp), then compare them. Do not compare a quote bump with a curve-node AAD row unless the chain rule and bucket convention are explicitly aligned.

The command-line harness has two steps. `scripts/compare/export_case_sensitivity.py` runs the Python case sensitivity API and writes `factor,value,method`, preserving `aad` versus `python-bump`; `scripts/compare/compare_aad_native_rows.py` compares AAD-only rows with ORE's standard `sensitivity.csv`. Use `--trade-id` to select one ORE trade and `--factor-map` when the factor labels differ. Example:

```bash
PYTHONPATH=src python3 scripts/compare/compare_aad_native_rows.py \
  --aad-csv aad_rows.csv --ore-csv /path/to/fresh/Output/sensitivity.csv \
  --trade-id SWAP_EUR --factor-map factor_map.json
```

Generate `aad_rows.csv` from the corresponding Python case with:

```bash
PYTHONPATH=src python3 scripts/compare/export_case_sensitivity.py \
  --ore-xml /path/to/fresh/Input/ore.xml --trade-id SWAP_EUR \
  --metric NPV --method aad --output aad_rows.csv
```

Focused tests: `PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_aad_native_compare.py' -v`.

## Blocker and next run

The available interpreter is `/opt/homebrew/opt/python@3.14/bin/python3.14`; importing `torch` raises `ModuleNotFoundError`. No PyTorch installation was attempted, to keep the requested temporary workstream small. On a PyTorch-enabled interpreter, rerun the AAD route and compare only identical factors, signs, units, market inputs, and bump sizes. Cap/floor must remain marked `fallback` or `native-only` unless an explicit differentiable sensitivity API is implemented.
