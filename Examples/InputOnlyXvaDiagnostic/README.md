# Input-only mixed rates/FX XVA diagnostic

This diagnostic builds a four-trade book from the maintained `ExposureWithCollateral` inputs: its GBP, EUR, and USD swaps plus a GBP/USD FX forward in the same `CPTY_A` netting set. The copied swap break actions are removed because the Python XVA runtime does not model them; production input containing a break action now fails explicitly. It copies only `Input/` files and shared market inputs into two separate temporary case trees. PythonORE runs first with `--engine python`; fresh native ORE runs afterward in the other tree. The Python process cannot see ORE reports, and the CLI must leave the configured `Setup/outputPath` absent.

Run it with the native ORE executable:

```bash
python scripts/run_mixed_rates_fx_xva_diagnostic.py \
  --ore-exe /path/to/ore \
  --paths 128 \
  --seed 42
```

Pass `--work-dir /path/to/empty-directory` to retain both input trees and their reports. The script exits successfully when both engines run and emits JSON metrics; this is a diagnostic run, not an acceptance test. PythonORE's normal CLI returns `1` and records `pass_all: null` / `parity_status: not_compared` because no ORE baseline was available to that run.

## Current diagnostic

On the checked-out native ORE build, using 128 paths, seed 42, and the matched Sobol Brownian bridge configuration:

- NPV schemas match, but Python emits one portfolio row while ORE emits four trade rows. Python portfolio NPV is EUR 2,075,544.996893; the sum of fresh ORE trade NPVs is EUR 2,252,151.296791, a EUR 176,606.299898 difference. Per-trade comparison isolates the largest gap to `Swap_1` at EUR 266,206.34; the GBP/USD forward differs by EUR 37,488.64.
- XVA schemas match, but Python emits two rows while ORE emits five. Aggregate CVA is EUR 40,699.32 in Python and EUR 149,178.34 in ORE (72.72% difference); DVA is EUR 21,683.29 versus EUR 197,758.98 (89.04%). Python FBA/FCA are zero while ORE reports EUR 93,487.60 / EUR -23,226.75.
- Netting-set exposure schemas and row counts match (291 each), but only 277 dates align; each engine has 14 unmatched dates. At the valuation date, EPE is EUR 2,074,806.82 in Python and EUR 2,196,799.75 in ORE. Across common dates, the largest absolute EPE difference is EUR 3,057,446.54 and the largest PFE difference is EUR 13,466,686.77.
- Python's portfolio `pv_total` now sums the per-trade base-currency cube values. The CLI records the per-trade t0 values and asserts their sum matches the portfolio scalar; this avoids adding GBP and USD cashflow PVs as though they were EUR.

These gaps are too large for a pricing or XVA parity claim. Keep mixed FX XVA diagnostic-only and gated from deployment acceptance. The single GBP/USD FX-forward CLI support remains NPV-only; XVA, sensitivities, and broader portfolios are not covered by this example. The JSON output identifies report row-count and date mismatches so later fixes can target the affected layers.
