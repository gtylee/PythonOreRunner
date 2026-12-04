# PyTorch AAD and native ORE validation

## Coverage found at the feature tip

| Product path | PyTorch AAD available | Validation status |
| --- | --- | --- |
| Domestic vanilla IRS curve DV01 | Yes, through `portfolio_curve_dv01_torch` / `run_case_sensitivities(method="aad")` | Matched to native ORE's central 1Y discount and forward curve shocks; both risk signs agree. |
| Single FX forward PDE | Yes, through `price_lgm_fx_forward_pde_aad`; restricted to the documented one-trade/two-currency PDE scope | Spot risk matched to the native ORE 1% relative spot bump with the same market spot and discount curves. Curve buckets and base NPV remain outside this parity claim. |
| Cap/floor pricing | Torch pricing is used in the runtime; the current `capfloor_npv_torch` path runs under `torch.inference_mode()` and does not expose AAD gradients | No AAD path. Tested `method="auto"` selected `python-bump`; its risk was compared with a fresh native ORE central bump of the same raw market quote. |
| Other products or unsupported CSA/MPOR/model configurations | AAD is not generally exposed | `run_case_sensitivities(method="auto")` can select the Python quote-bump fallback for its supported Python products; report its returned `method` and `reason` instead of describing it as AAD. |

## Fresh native runs

The cases below were copied from `/Users/gordonlee/Documents/Engine/Examples` into separate directories under `/private/tmp`; the native executable was reused, and the source examples were not edited. Results were generated during this validation rather than read from checked-in `Output` folders.

The native executable was `/Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore`. Cases and all run outputs were copied to `/private/tmp`; the Engine examples were not edited. Rates used a one-trade portfolio and a two-factor 1Y central-shift configuration, with stress analytics disabled for the measured run. Cap/floor used Example 6's EUR-EURIBOR-6M CapFloor trade with its floor removed in the copied case, leaving a pure cap. Its quote bump used separate base/up/down ORE runs.

| Case | Native runtime | Native value / risk rows |
| --- | ---: | --- |
| Legacy Example 71, FXNDF (as-of 2016-02-05) | 0.42 s wall | Native ORE central spot P&L: +13,722.95 USD for a 1% relative spot bump (`ShiftSize=0.013946`). Sensitivity report base NPV: 227,458.84 USD. |
| Legacy Example 15, SWAP_EUR filtered to one vanilla swap | 4.39 s ORE runtime | ORE central 1Y discount-curve P&L: +794.79 EUR; 1Y EUR-EURIBOR-6M curve P&L: -18,984.25 EUR. |
| Legacy Example 6, copied portfolio 1 with pure EUR-EURIBOR-6M cap | 1.20 s for three ORE runs | Base NPV: 30,268.02 EUR. Central P&L for +1 bp in `IR_SWAP/RATE/EUR/2D/1D/1Y`: -0.110594 EUR. |

## Matched sensitivity results

All rows are signed currency P&L for the same positive bump on each side. `relative difference` is `abs(AAD or fallback - native) / max(abs(native), 1)`. The rates AAD routine returns node DV01s; because this native example selects one curve tenor, the harness sums those nodes to the matching parallel 1 bp curve move. ORE's `scenario.csv` up/down valuations reproduce its `sensitivity.csv` deltas to rounding.

| Product / factor | Python method | Python P&L | Native ORE P&L | Absolute difference | Relative difference | Sign | Python time | ORE time |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Vanilla swap / EUR discount curve | AAD | +799.6180 | +794.7900 | 4.8280 | 0.61% | same | 0.338 s | 4.39 s |
| Vanilla swap / EUR-EURIBOR-6M curve | AAD | -18,494.4377 | -18,984.2500 | 489.8123 | 2.58% | same | 0.338 s | 4.39 s |
| FX forward / GBPUSD spot (+1% relative) | AAD | +13,517.6790 | +13,722.9500 | 205.2710 | 1.50% | same | 3.938 s | 0.420 s |
| EUR cap / EUR 1Y OIS market quote (+1 bp) | Python quote-bump fallback | -0.0000003 | -0.1105940 | 0.1105937 | 0.1106* | same | 3.83 s | 1.20 s for base/up/down |

`*` The cap's native P&L is below 1 EUR, so the documented relative-error floor of 1 EUR is active; the raw relative difference against the native P&L is approximately 100%.

For the FX case, the AAD derivative was 969,280.11 USD per unit of spot; multiplying by the same 1% bump (0.0139461) gives +13,517.68 USD. The PDE NPV was 206,878.38 USD versus the ORE sensitivity base of 227,458.84 USD. Only spot risk is reported as a matched comparison; the price gap and model conventions mean the curve-risk rows are not claimed as validated.

The cap case explicitly reports `method=python-bump` and reason `input-quote sensitivities requested`. Its Python base PV was 30,050.39 EUR versus native ORE 30,268.02 EUR. The tiny Python bump response is nearly flat because the runtime anchors time-zero cap value to its market-volatility pricer; treat the fallback result as a diagnostic, not as AAD parity.

## Comparison helper

`pythonore.benchmarks.aad_native_compare.compare_factor_rows` matches signed values by factor, supports an explicit factor-name map, fails on missing or duplicate factors, and reports absolute and relative errors plus sign agreement. Export AAD and native risk rows independently, normalize both to the same units (for example, signed currency change per +1 bp), then compare them. Do not compare a quote bump with a curve-node AAD row unless the chain rule and bucket convention are explicitly aligned.

The harness has three entry points. `scripts/compare/export_case_sensitivity.py` writes `factor,value,method`, and can use `--sum-curve-nodes` for a single parallel curve bucket. `scripts/compare/run_native_ore_quote_bumps.py` runs isolated native base/up/down ORE valuations after changing one raw market quote by ± the requested shift. `scripts/compare/compare_aad_native_rows.py` compares those rows with native ORE sensitivity or quote-bump CSV output. It refuses fallback rows unless `--allow-fallback` is passed, and preserves the method label.

```bash
PYTHONPATH=src python3 scripts/compare/compare_aad_native_rows.py \
  --aad-csv aad_rows.csv --ore-csv /path/to/fresh/Output/sensitivity.csv \
  --trade-id SWAP_EUR --factor-map factor_map.json
```

Generate `aad_rows.csv` from the corresponding Python case with:

```bash
PYTHONPATH=src python3 scripts/compare/export_case_sensitivity.py \
  --ore-xml /path/to/fresh/Input/ore.xml --trade-id SWAP_EUR \
  --metric NPV --method aad --sum-curve-nodes --output aad_rows.csv
```

For a non-AAD cap/floor quote bump, export with `--method auto --quote-key <key>`, run the native quote-bump script with the same key and absolute shift, then compare using `--allow-fallback`.

Focused tests: `PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_aad_native_compare.py' -v`.

The runs used `/private/tmp/pythonore-aad-venv/bin/python` with the isolated checkout on `PYTHONPATH`; no dependencies were installed. Cap/floor remains outside AAD coverage.
