# Input-only rates/FX reconciliation

Status: diagnostic only. The no-collateral rates/FX case has close aggregate XVA
agreement, but exposure and valuation parity are not accepted. The active CSA
MPOR process grid is now aligned with ORE; path-level closeout marks still have
material valuation residuals, so active-CSA parity is not accepted.

## Clean-room case and command

The case is `Examples/ExposureWithCollateral`, with three vanilla swaps and a
GBP/USD forward in one netting set. The diagnostic makes separate copies of
inputs for Python and native ORE. It runs Python first with only its input copy
available; only after Python exits does it run ORE from its separate fresh copy.
The comparator reads generated reports after both runs. Python reports
`ore_output_artifacts_used_by_runtime: false`; its copied case has no
`Setup/outputPath` output tree.

```bash
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python \
  scripts/run_mixed_rates_fx_xva_diagnostic.py \
  --ore-exe /Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore \
  --paths 1024 --seed 42 \
  --work-dir /private/tmp/pythonore-fxconversion-fix-20261203
```

This run produced matching NPV, XVA and exposure schemas over 291 dates.
`parity_acceptance` remains false.

## Causal fixes in this pass

- **EUR OIS curve:** the selected `xois_eur` pricing/simulation configuration
  uses the configured raw-quote bootstrap for EUR1D. The old `ql_helper_eur_v1`
  route discarded initial negative-rate OIS nodes. The configured runtime
  discount factors match the independent configured-curve helper at 0.25Y, 1Y
  and 5Y.
- **Swap event clock and accrual:** simulation dates now use ORE's
  `Parameters/DayCounter`, defaulting to Actual/Actual (ISDA). The fixed coupon
  event clock had used A365F and left an already-paid EUR coupon alive on the
  next exposure date. The portfolio's `T360` fixed-leg accrual now follows
  QuantLib/ORE Thirty360::USA. In the paired-path check this reduced Swap_2's
  2024-09-06 EPE error from €162,408 to €678. After the fix, Python EPE is
  €451,829 versus ORE's €451,151 on that date.
- **FX-forward reporting currency:** the forward is valued in USD and reported
  in EUR. Python previously translated its simulated USD mark with today's
  EUR/USD spot. It now uses the simulated USD/EUR cross-rate path when the
  shared CAM simulation provides it. This reduced the FX trade's maximum EPE
  difference from €152,971 to €16,954 and the aggregate CVA difference from
  €798.43 to €348.64 in otherwise identical 1,024-path runs.

The ORE `scenariodata.csv` was used only after the run to check path alignment.
For the FX factors at selected dates the paired path correlations are near 1;
across all 290 simulated dates, per-date correlation ranges were 0.99999939–1
for GBP/EUR and 0.99984679–1 for USD/EUR. These residual scenario differences
are measurable and can still affect a large notional forward.

## Fresh 1,024-path results

All amounts are EUR. XVA relative differences are absolute differences divided
by the absolute ORE amount. NPV compares Python's input-only pricing report with
ORE's independent pricing report.

| Metric | Python | ORE | Absolute difference |
| --- | ---: | ---: | ---: |
| Portfolio NPV | 2,255,921.08 | 2,252,151.30 | 3,769.79 |
| CVA | 150,401.29 | 150,052.65 | 348.64 (0.23%) |
| DVA | 198,792.77 | 201,717.98 | 2,925.21 (1.45%) |
| FBA | 95,054.51 | 95,329.76 | 275.25 (0.29%) |
| FCA | -23,418.14 | -23,340.13 | 78.01 (0.33%) |

Trade NPV absolute differences are:

| Trade | Difference |
| --- | ---: |
| GBPUSD_FWD_1Y | €0.10 |
| Swap_1 | €7,463.67 |
| Swap_2 | €4,264.83 |
| Swap_3 | €6,968.73 |

The maximum trade EPE differences are €16,954 for the FX forward (2016-04-29),
€14,770 for Swap_1 (2016-03-18), €17,369 for Swap_2 (2017-06-09), and €61,570
for Swap_3 (2016-02-19). Netting-set EPE's maximum difference is €59,121 on the
valuation date; after the valuation date its maximum is €55,019. Netting-set ENE and PFE
maximum differences are €23,353 and €165,746 respectively.

ORE's simulation cube and its pricing report are separate valuation checks.
For Swap_3 their t0 NPVs differ by €53,843 in ORE itself (cube minus pricing
report). Python's standalone t0 NPV differs from the ORE pricing report by
€6,969. The default fixture has `cubeNpvOverlay` disabled, so the cube/pricing
wedge must be resolved as an ORE convention question, not hidden by changing
Python's standalone NPV.

## Collateral and MPOR coverage

The default `netting.xml` has `ActiveCSAFlag=false`. Thus the primary 1,024-path
result does not establish live collateral or MPOR parity. The exposure report
also has one report-field difference at t0: ORE's `ExpectedCollateral` equals
its €2,196,799.75 EPE while Python reports zero; both report zero on later
sampled dates. This needs a separate report-convention check.

For `netting_mpor.xml`, `ActiveCSAFlag=true` and MPOR is two weeks. Python now
uses ORE's calendar advance (`2W`, Following) for closeout dates. The process
grid contains the 291 valuation dates plus calendar closeout dates, for 308
points total. This matches ORE source: its sticky-date AMC path generator
builds its state path on the union of valuation and closeout dates, while the
cube reports 290 post-asof valuation dates. The previous 291-point count was
only the reporting grid; it omitted closeout dates.

An independent 8-path ORE baseline ran with the same seed, active CSA,
`CloseOutLag=2W`, `MporMode=StickyDate`, and `calculationType=NoLag` (ORE requires
NoLag when active CSA and a simulation closeout grid are configured). The
Python input-only CLI completed on 308 points. Comparing Python path marks at
mapped closeout indices to ORE rawcube depth 1 showed very high correlations
but material level differences. At 2016-02-19, correlations were 1.000 for
Swap_1, 1.000 for Swap_2, 1.000 for Swap_3 and 1.000 for the FX forward; mean
Python-minus-ORE residuals were respectively -€29,760, +€24,989, +€84,803 and
-€12,142. On 2017-01-20, residuals were -€33,928, +€38,753, -€60,503 and
-€8,865. These eight-path checks confirm path ordering and date mapping, not
closeout value parity. Active-CSA XVA remains diagnostic only.

## Verification

```bash
PYTHONPATH=src /private/tmp/pythonore-venv/bin/python -m pytest -q \
  tests/test_lgm_input_only_calibration_curve_parity.py \
  tests/test_runtime_native_workflow.py::test_native_observation_grid_uses_ore_calendar_dates \
  tests/test_runtime_native_workflow.py::test_native_observation_grid_honors_configured_day_counter \
  tests/test_runtime_native_workflow.py::test_native_observation_grid_matches_ore_joint_currency_calendar \
  tests/test_runtime_native_workflow.py::test_fx_forward_quote_npv_reports_base_currency_by_dividing_live_spot \
  tests/test_runtime_native_workflow.py::test_fx_forward_cross_reporting_converts_jpy_quote_npv_by_dividing_usdjpy \
  tests/test_runtime_native_workflow.py::test_fx_forward_cross_reporting_uses_simulated_quote_to_report_fx_path \
  tests/test_irs_xva_utils.py::TestIrsXvaUtils::test_ore_t360_uses_us_thirty_360_accrual
```

Result: 11 passed, 72 subtests passed. The two fresh 1,024-path CLI comparisons
used seed 42 and `ore_sobol_bridge`; one was the ordinary no-CSA diagnostic, and
the active-CSA follow-up used a separate 8-path ORE/Python pair. This is a
focused regression run, not the full repository test suite.

I also ran the full `test_runtime_native_workflow.py`,
`test_irs_xva_utils.py`, `test_lgm_input_only_calibration_curve_parity.py`, and the
input-only CLI regression together. The feature worktree had 116 passed, 10
failed, 19 skipped and 72 subtests passed. The same command at clean base
`534e8549c` had 109 passed, the same 10 failures, 19 skipped and 69 subtests
passed. This pass adds two MPOR grid tests; no failure was introduced. The existing failures cover
synthetic shared-FX test fixtures, unavailable model states / simulation XML in
tests, and Torch/runtime cases outside this reconciliation change.

## Remaining work

1. Reconcile Python and ORE active-CSA closeout marks before claiming collateral
   support; the process-date union now matches, but path mark levels still differ.
2. Reconcile the remaining swap pricing/cube differences, especially Swap_3's
   ORE t0 cube-versus-pricing wedge and its €61,570 maximum EPE residual.
3. Reduce the measurable USD/EUR scenario-path difference and quantify paired
   path uncertainty for aggregate XVA once active MPOR paths can be generated.

The current runtime remains input-only and does not read ORE output curves,
flows, cubes, or reports. The comparison artifacts are generated independently
and consumed only by the diagnostic after the Python process has exited.
