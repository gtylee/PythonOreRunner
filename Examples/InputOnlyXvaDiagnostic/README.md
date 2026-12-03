# Input-only mixed rates/FX XVA diagnostic

This diagnostic builds a four-trade book from the maintained `ExposureWithCollateral` inputs: its GBP, EUR, and USD swaps plus a GBP/USD FX forward in the same `CPTY_A` netting set. The copied swap break actions are removed because the Python XVA runtime does not model them; production input containing a break action now fails explicitly. It copies only `Input/` files and shared market inputs into two separate temporary case trees. PythonORE runs first with `--engine python`; fresh native ORE runs afterward in the other tree. The Python process cannot see ORE reports, and the CLI must leave the configured `Setup/outputPath` absent.

Run it with the native ORE executable:

```bash
python scripts/run_mixed_rates_fx_xva_diagnostic.py \
  --ore-exe /path/to/ore \
  --paths 128 \
  --seed 42
```

Pass `--work-dir /path/to/empty-directory` to retain both input trees and their reports. The script exits successfully when both engines run and emits JSON metrics; this is a diagnostic run, not an acceptance test. PythonORE's normal CLI returns `0` for a successful Python-only run and records `pass_all: null` / `parity_status: not_compared` because no ORE baseline is available to that run.

## Current diagnostic

On the checked-out native ORE build, using 1,024 paths, seed 42, and the matched Sobol Brownian bridge configuration:

- NPV schemas match, but Python emits one portfolio row while ORE emits four trade rows. Python portfolio NPV is EUR 2,250,637.989039; fresh ORE trade NPVs sum to EUR 2,252,151.296791, a EUR 1,513.31 difference. Per-trade differences are EUR 0.10 for the FX forward, EUR 307.61 for `Swap_1`, EUR 1,821.84 for `Swap_2`, and EUR 1.02 for `Swap_3`.
- XVA schemas match, but Python emits two rows while ORE emits five. With `cubeNpvOverlay` off (ORE's default), CVA is EUR 151,234.24 vs EUR 150,052.65 (0.79%); DVA EUR 198,878.60 vs EUR 201,717.98 (1.41%); FBA EUR 95,083.19 vs EUR 95,329.76 (0.26%); FCA EUR -23,547.24 vs EUR -23,340.13 (0.89%).
- Netting-set exposure schemas match, all 291 dates align, and each of the four Python per-trade exposure reports also matches the ORE schema and dates. With overlay off, t0 netting EPE is EUR 2,250,637.99 in Python vs EUR 2,196,799.75 in ORE. Maximum date-wise differences are EUR 395,086.72 EPE, EUR 256,849.79 ENE, and EUR 1,265,375.04 PFE. Per-trade maximum EPE differences are EUR 147,975 (FX forward), EUR 298,629 (`Swap_1`), EUR 163,764 (`Swap_2`) and EUR 145,000 (`Swap_3`).
- The Python pricing total is reported independently of the simulated cube t0 values. `cubeNpvOverlay` is read from the simulation analytic; when enabled, Python applies the ORE-style additive pricing-minus-cube correction to every date and path in the cube.

The close XVA totals do not imply exposure parity: date-wise profiles and Basel EPE/EEPE still differ materially. Keep this mixed rates/FX case diagnostic-only and gated from deployment acceptance. These results cover this four-trade book only; they do not establish parity for other products, portfolios, collateral terms, or sensitivities.

## ORE standalone NPV versus exposure cube at time zero

The diagnostic now reports ORE's per-trade `rawcube.csv` value at `DateIndex=0`, `Depth=0` beside the standalone `npv.csv` value. These are different ORE calculations when `cubeNpvOverlay` is off (the default in this case); do not treat the simulation cube number as the standalone pricing target.

For the fresh 1,024-path run on 2026-12-03, `Swap_3` standalone pricing was EUR 1,682,932.839558, while the uncorrected simulation cube t0 was EUR 1,629,089.3750, a EUR -53,843.464558 difference. The pricing cashflow report decomposes the swap into EUR 7,264,631.3842 fixed-leg PV and EUR -5,581,698.5446 floating-leg PV. The first floating coupon uses the market fixing dated 2016-01-20 at 0.006213. PythonORE standalone NPV was EUR 1,682,933.86, within EUR 1.02 of ORE pricing. The `pricing` and `simulation` market labels both name `xois_eur` in this input.

ORE source shows the classic AMC computation graph is built with the simulation market configuration. The optional `cubeNpvOverlay` obtains standalone pricing NPVs and adds the per-trade t0 correction to every date, path and depth in the raw cube. A fresh 1,024-path ORE rerun with `<Parameter name="cubeNpvOverlay">Y</Parameter>` confirmed this: the corrections were EUR -448.4528 (FX forward), +1,584.4744 (`Swap_1`), +372.0607 (`Swap_2`) and +53,843.4646 (`Swap_3`), constant across the full cube to within EUR 0.0001. `Swap_3` cube t0 then became EUR 1,682,932.8396, within EUR 0.00005 of standalone NPV.

The Python-only CLI now preserves standalone pricing while honoring the XML overlay choice for its own cube. Overlay-on Python and ORE XVA residuals are CVA 0.51%, DVA 0.17%, FBA 0.99%, FCA 0.38%; maximum netting EPE difference is still EUR 366,256.72, and the four ORE trade NPVs still differ from Python by EUR 1,513.31 in aggregate. Thus overlay-on improves some XVA totals but does not close valuation or exposure parity.

## FX LGM calibration and path reconciliation

The input-only runtime now follows ORE's `Bootstrap` + `Piecewise` CrossCcyLGM setup. ORE replaces the XML `Sigma/TimeGrid` with the option calibration expiry times (excluding the final expiry) and bootstraps each bucket by repricing an ATM FX option under both LGM rate factors. Python now reads `CalibrationOptions/Expiries`, uses the same effective Black variance terms (including both rate factors and configured correlations), and uses the configured initial sigma when the XML disables calibration. Unsupported strict input-only FX sigma configurations fail closed.

The cause was verified in ORE source (`FxBsBuilder` and `AnalyticCcLgmFxOptionEngine`) and in a fresh native ORE debug run: the EUR collateral case calibrated at 1.00274, 2.00274, 3.00274, 4.00274, 5.00548 and 10.00822 years, rather than using the extra 7-year input sigma knot. ORE's 1Y through 10Y FX helper market/model implied vols matched to printed precision (RMSE below 1.2e-13). A matched 1,024-path, seed-42 Sobol Brownian-bridge diagnostic then gave Python/Ore log-FX-increment correlations of 0.99913 (USD/EUR) and 0.99950 (GBP/EUR), with increment dispersion ratios 1.0345 and 1.0315. The old comparison had shown roughly 18–19% excess Python FX dispersion on 16 paths.

The clean-room XVA command was rerun after the fixes:

```bash
python scripts/run_mixed_rates_fx_xva_diagnostic.py \
  --ore-exe /path/to/ore \
  --paths 1024 \
  --seed 42 \
  --work-dir /path/to/empty-diagnostic-dir
```

It copies input files only, runs PythonORE before launching ORE in a separate tree, confirms the Python run created no ORE `Setup/outputPath` or consumed ORE artifacts, and keeps `parity_acceptance: false`. Fresh ORE calibration-helper prices match all 33 EUR/USD/GBP quotes within ORE's printed rounding; the GSR-to-Hagan alpha conversion matches the reported alpha values within 0.00005. Matched rate discount-factor path dispersion is within about 1.6% at 1Y and 0.5% by 20Y for EUR, and within 0.2% for USD/GBP. Across 1,024 matched FX paths, USD/EUR and GBP/EUR log-increment correlations are 0.99983 and 0.99999, with dispersion ratios 1.0022 and 0.9998. The path and calibration alignment improved XVA residuals substantially, but valuation, trade exposure and netting exposure differences remain; the ordinary CLI therefore remains diagnostic-only for this mixed rates/FX XVA scope.
