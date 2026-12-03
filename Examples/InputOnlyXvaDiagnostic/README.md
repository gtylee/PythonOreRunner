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

On the checked-out native ORE build, using 1,024 paths, seed 42, and the matched Sobol Brownian bridge configuration:

- NPV schemas match, but Python emits one portfolio row while ORE emits four trade rows. Python portfolio NPV is EUR 2,250,637.989039; the sum of fresh ORE trade NPVs is EUR 2,252,151.296791, a EUR 1,513.307752 difference. The per-trade differences are EUR 0.10 for the FX forward, EUR 307.61 for `Swap_1`, EUR 1,821.84 for `Swap_2`, and EUR 1.02 for `Swap_3`.
- XVA schemas match, but Python emits two rows while ORE emits five. Aggregate CVA is EUR 141,416.11 in Python and EUR 150,052.65 in ORE (5.76% difference); DVA is EUR 183,171.67 versus EUR 201,717.98 (9.19%). FBA is EUR 87,631.49 versus EUR 95,329.76 (8.08%); FCA is EUR -22,049.89 versus EUR -23,340.13 (5.53%).
- Netting-set exposure schemas and row counts match (291 each), and all 291 dates align. At t0, EPE is EUR 2,250,638.02 in Python and EUR 2,196,799.75 in ORE. Across dates, the largest absolute differences are EUR 257,427.94 for EPE, EUR 244,183.12 for ENE, and EUR 1,257,930.88 for PFE.
- Python's portfolio `pv_total` now sums the per-trade base-currency cube values. The CLI records the per-trade t0 values and asserts their sum matches the portfolio scalar; this avoids adding GBP and USD cashflow PVs as though they were EUR.

These gaps are too large for a pricing or XVA parity claim. Keep mixed FX XVA diagnostic-only and gated from deployment acceptance. The single GBP/USD FX-forward CLI support remains NPV-only; XVA, sensitivities, and broader portfolios are not covered by this example. The JSON output identifies report row-count and date mismatches so later fixes can target the affected layers.

## ORE standalone NPV versus exposure cube at time zero

The diagnostic now reports ORE's per-trade `rawcube.csv` value at `DateIndex=0`, `Depth=0` beside the standalone `npv.csv` value. These are different ORE calculations when `cubeNpvOverlay` is off (the default in this case); do not treat the simulation cube number as the standalone pricing target.

For the fresh 1,024-path run on 2026-12-03, `Swap_3` standalone pricing was EUR 1,682,932.839558, while the uncorrected simulation cube t0 was EUR 1,629,089.3750, a EUR -53,843.464558 difference. The pricing cashflow report decomposes the swap into EUR 7,264,631.3842 fixed-leg PV and EUR -5,581,698.5446 floating-leg PV. The first floating coupon uses the market fixing dated 2016-01-20 at 0.006213. PythonORE standalone NPV was EUR 1,682,933.86, within EUR 1.02 of ORE pricing. The `pricing` and `simulation` market labels both name `xois_eur` in this input.

ORE source shows the classic AMC computation graph is built with the simulation market configuration, while the optional `cubeNpvOverlay` obtains standalone pricing NPVs and adjusts only depth 0. This was verified with a second fresh native ORE run after adding `<Parameter name="cubeNpvOverlay">Y</Parameter>` under the `simulation` analytic in `ore.xml`: Swap_3 cube t0 became EUR 1,682,932.8396, within EUR 0.00005 of standalone NPV. This confirms a native ORE simulation-versus-pricing t0 convention difference, not a demonstrated Python curve, fixing, or currency mapping defect. No pricing code was changed.

The diagnostic command above remains runnable and its JSON now exposes this per-trade ORE pricing-versus-simulation t0 delta. The underlying exposure/XVA parity gap remains open; the overlay control only reconciles time-zero values and does not establish parity at future dates or for CVA/DVA/FVA.
