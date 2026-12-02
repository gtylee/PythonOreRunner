# XVA Regression Pack Summary

- Paths: `1024`
- Seed: `42`
- Cases run: `1`
- Passes: `0`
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
| `one_swap` | `ore_output` | `ore_sobol_direct` | paired | €0.00 | 1/1; €0.00 max | 244/244; 242/242 MC-consistent | 16/28 | 0.16% ✗ | 1.09% ✗ | 0.04% ✗ | 0.31% ✗ | No |
