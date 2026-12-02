# XVA Regression Pack Summary

- Paths: `1024`
- Seed: `42`
- Cases run: `8`
- Passes: `2`
- Failures: `0`

## Thresholds

- CVA: `5.00%`
- DVA: `5.00%`
- FBA: `5.00%`
- FCA: `5.00%`
- NPV: `€5 + 0.10%`
- Exposure profile: `€1000 + 5.00%`
- XVA 95% band: `€10` currency floor

## Comparison method

- `ore_output` uses ORE-built market curves to isolate pricing and exposure differences.
- Both curve modes compare signed XVA sensitivities by factor and tenor; `raw_quotes` also exposes curve-build differences.
- EPE/ENE points are aligned by model time within three days; missing dates fail coverage.
- At t0, EPE/ENE use the Python netting-set NPV; later points use MPOR closeout exposures.
- Base-currency IR-only ORE cases use direct Sobol paths when supported; other books keep the bridge/FX generator.
- Exposure points include per-date pathwise uncertainty diagnostics; hard pass flags continue to use the configured currency tolerance.
- XVA uncertainty is labeled paired only when direct-path XVA contributions have at least 0.5 sample correlation; otherwise the report uses independent standard errors.
- XVA passes require pathwise estimates to reproduce their reports within their Monte Carlo bands, then compare the estimate difference using the labeled uncertainty method.

## Results

| Case | Curves | RNG | XVA uncertainty | Total NPV abs diff | Trade NPV pass / max diff | EPE/ENE tolerance; MC-consistent | Signed risk | CVA | DVA | FBA | FCA | Pass |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `one_swap` | `ore_output` | `ore_sobol_direct` | paired | €2.99 | 1/1; €2.99 max | 244/244; 242/242 MC-consistent | 16/28 | 0.16% ✗ | 1.09% ✗ | 0.04% ✗ | 0.31% ✗ | No |
| `one_swap` | `raw_quotes` | `ore_sobol_direct` | paired | €0.26 | 1/1; €0.26 max | 244/244; 242/242 MC-consistent | 16/28 | 0.16% ✗ | 1.09% ✗ | 0.05% ✗ | 0.21% ✗ | No |
| `offsetting_swaps` | `ore_output` | `ore_sobol_direct` | unpaired | €0.00 | 2/2; €2.99 max | 244/244; 242/242 MC-consistent | 28/28 | 0.00% ✓ | 0.00% ✓ | 0.00% ✓ | 0.00% ✓ | Yes |
| `offsetting_swaps` | `raw_quotes` | `ore_sobol_direct` | unpaired | €0.00 | 2/2; €0.26 max | 244/244; 242/242 MC-consistent | 28/28 | 0.00% ✓ | 0.00% ✓ | 0.00% ✓ | 0.00% ✓ | Yes |
| `swap_plus_fx_forward` | `ore_output` | `ore_sobol_bridge` | unpaired | €2.99 | 2/2; €2.99 max | 149/244; 242/242 MC-consistent | 16/28 | 4.59% ✓ | 5.57% ✓ | 4.60% ✓ | 4.57% ✓ | No |
| `swap_plus_fx_forward` | `raw_quotes` | `ore_sobol_bridge` | unpaired | €0.88 | 2/2; €0.62 max | 149/244; 242/242 MC-consistent | 16/28 | 4.59% ✓ | 5.57% ✓ | 4.59% ✓ | 4.67% ✓ | No |
| `collateral_mpor` | `ore_output` | `ore_sobol_direct` | paired | €2.99 | 1/1; €2.99 max | 217/244; 239/242 MC-consistent | 28/28 | 2.59% ✗ | 3.24% ✗ | 2.05% ✗ | 2.53% ✓ | No |
| `collateral_mpor` | `raw_quotes` | `ore_sobol_direct` | paired | €0.26 | 1/1; €0.26 max | 217/244; 239/242 MC-consistent | 28/28 | 2.59% ✗ | 3.24% ✗ | 2.06% ✗ | 2.58% ✓ | No |
