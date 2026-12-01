# FX LGM PDE domestic volatility Greek review

## Question

The default 21 x 21 x 61 grid reports a CVA sensitivity of about 387.26 to the
first domestic LGM volatility bucket. A central bump of that same discrete PDE
agrees at 387.263, but an independent discounted Black exposure calculation
for the model inputs gives 514.591. This note isolates which numerical setting
drives that difference.

The benchmark is `tests/fixtures/lgm_fx_pde_ore`, a GBP/USD forward with
USD domestic rates, a 1.06849 year model maturity, and a 1% first domestic
volatility bucket. The reported risk is `dCVA / d(alpha_domestic_values[0])`.
The model sensitivity was checked with a central bump of 0.0001 in that
volatility input.

## Dollar impact and provisional tolerance

A 1 bp absolute move in the alpha input is a parameter change of 0.0001. The
independent reference sensitivity implies a CVA change of $0.05146. The default
PDE implies $0.03873, an absolute difference of $0.01273 for that shock.

For this numerical review, a provisional 5% Greek tolerance corresponds to
$0.00257 per 1 bp move. This is an analysis threshold, not an approved trading
or model risk limit.

## Baseline grid results

These initial results use the original direct-alpha adapter mapping and
Actual/365 Fixed fallback. The corrected mapping is covered in the follow-up
section below.

Each row is a central bump of the first domestic volatility bucket. Unless
shown, settings use 21 domestic points, 21 foreign points, 61 FX points, 450
time steps, rate state width 0.07, and log FX width 0.70.

| Change | Setting | Sensitivity | CVA change for 1 bp |
|---|---:|---:|---:|
| Domestic rate points | 13 | 403.97 | $0.04040 |
| Domestic rate points | 21 | 387.26 | $0.03873 |
| Domestic rate points | 29 | 389.20 | $0.03892 |
| Foreign rate points | 13 | 384.91 | $0.03849 |
| Foreign rate points | 21 | 387.26 | $0.03873 |
| Foreign rate points | 29 | 392.50 | $0.03925 |
| FX points, 450 steps | 41 | 367.32 | $0.03673 |
| FX points, 450 steps | 61 | 387.26 | $0.03873 |
| FX points, 450 steps | 81 | 458.01 | $0.04580 |
| FX points, 450 steps | 101 | 524.93 | $0.05249 |
| FX points, 450 steps | 121 | 551.38 | $0.05514 |
| Time steps | 225 | 386.01 | $0.03860 |
| Time steps | 450 | 387.26 | $0.03873 |
| Time steps | 700 | 387.71 | $0.03877 |

Refining the FX grid with time steps increased to keep the reported stability
number near 0.073 gives similar results:

| FX points | Time steps | Stability number | Sensitivity | CVA change for 1 bp |
|---:|---:|---:|---:|---:|
| 81 | 900 | 0.0557 | 458.50 | $0.04585 |
| 101 | 1,100 | 0.0654 | 525.26 | $0.05253 |
| 121 | 1,350 | 0.0727 | 551.71 | $0.05517 |

Changing the FX log-domain width while keeping FX spacing close to 0.023 gave
sensitivities of 407.64 at width 0.50 with 45 points, 387.26 at width 0.70
with 61 points, and 394.78 at width 0.90 with 79 points. The FX domain matters,
but it does not explain the much larger change seen when point spacing is
reduced at width 0.70.

## Findings

- The AAD derivative and central bump agree on the default grid. The issue is
  the grid result relative to the independent exposure calculation.
- Domestic and foreign rate grid refinement changes the Greek by less than
  about $20 per unit volatility over the tested range. Increasing time steps
  from 225 to 700 changes it by less than 2.
- FX grid refinement has the largest effect. At width 0.70, sensitivity moves
  from 387 to 458, then 525 and 551 as FX points increase from 61 to 121.
- Holding the stability number near its baseline by increasing time steps does
  not remove the FX-grid movement. The values pass through the 5% dollar
  tolerance at 101 points, then move outside it again at 121 points. This is not
  convergence evidence.
- The reported stability number stays below the configured 0.45 bound. That
  bound does not guarantee convergence of the kinked positive exposure source.

## Follow-up: ORE mapping and Greek re-check

The fixture has no simulation `DayCounter` entry. ORE's scenario date grid uses
Actual/Actual ISDA, while the adapter previously fell back to Actual/365 Fixed.
The adapter now reads `Parameters/DayCounter` and uses ORE's default when it is
omitted. For this trade, that changes model maturity from 1.068493 to 1.066015
and the first exposure date from 0.246575 to 0.245902.

The ORE input declares Hagan LGM volatility. The adapter now keeps the raw
Hagan alpha buckets, and the PDE evaluates their equivalent Hull-White
short-rate volatility continuously as `sigma_HW(t) = H'(t) * alpha(t)`. Since
ORE's alpha is scaled by `1/scaling` and `H'(t) = scaling *
exp(-integral(kappa))`, scaling cancels. This preserves AAD derivatives with
respect to the original Hagan buckets. The adapter also rejects Hagan
reversion, which this PDE does not represent.

The explicit ReLU source was highly sensitive to FX-grid phase. Shifting the
log-FX grid by half a cell changed the first Hagan-alpha Greek as follows; both
positive and negative half-cell shifts gave the same result to the shown
precision:

| FX points | Grid centered at zero | Half-cell shift |
|---:|---:|---:|
| 61 | 378.56 | 699.54 |
| 81 | 447.81 | 538.75 |
| 101 | 514.73 | 477.79 |
| 121 | 541.38 | 473.95 |

The fixture's log strike-to-spot ratio is -0.08186. With the default uniform
grid, the zero crossing moves between different nodes as resolution changes.
This identifies the point-sampled positive-exposure kink as the main source of
the oscillation.

The PDE now averages each positive or negative exposure source over its
node-centered FX log-state cell, integrating the positive part of the
piecewise-linear value interpolation exactly. This is enabled by default; a
configuration flag retains nodewise ReLU for diagnostics. With the exact ORE
clock and Hagan mapping, central bumps produce:

| FX points | Time steps | Centered Greek | Half-cell Greek | Centered CVA change per 1 bp | Difference from analytic reference |
|---:|---:|---:|---:|---:|---:|
| 61 | 450 | 498.36 | 499.97 | $0.04984 | -3.2% |
| 81 | 450 | 496.17 | 505.19 | $0.04962 | -3.6% |
| 101 | 450 | 499.64 | 504.20 | $0.04996 | -2.9% |
| 121 | 450 | 501.95 | 502.62 | $0.05020 | -2.5% |

Further refinement remains stable: the Greek is 502.997 and 502.658 at 161 FX
points with 450 steps, 502.964 and 503.464 at 201 points with 700 steps, and
503.404 at 241 points with 1,000 steps. The 201- and 241-point stability
numbers are 0.3514 and 0.3461. These results are within 2.3% of the independent
analytic reference of 514.591, inside the provisional 5% tolerance. The
centered and half-cell results differ by less than 1.8% on 61-121 points and
less than 0.1% on 161-201 points.

On the ORE fixture's default grid, AAD gives 498.355254 versus 498.355301 from
a 0.0001 central bump for the first raw Hagan alpha (relative difference below
0.00001%). The cell-average source raises CVA from $7,033.81 to $7,040.10 and
DVA from $855.46 to $856.53; NPV is $1,087,150.90. ORE's 20,000-path run reports
CVA $7,032.91, DVA $846.85, and NPV $1,087,154.42. The resulting CVA difference
is $7.19 (0.10%); Monte Carlo sampling error remains part of that comparison.

## Recommended next work

The source average has now been checked against date-by-date analytic call and
put exposures for a second moneyness and both trade directions. Synthetic
schedule-based AAD-versus-bump checks also cover CVA, DVA, FCA, and FBA. The
fresh ORE cases check XVA, NPV, and date-matched EPE/ENE profiles for both
trade directions under the two-rate Hagan model. A 100,000-path run and five
independent Mersenne Twister seeds show that low-path CVA variation is material.
Next, repeat the 100,000-path pseudorandom run with independent seeds or use
randomized quasi-random replicates to estimate ORE sampling uncertainty. The
5% threshold remains provisional until model risk approves a production
tolerance.

The source and volatility fixes were committed as `3c8a932a5`; date-profile
reporting and validation are the follow-up. The targeted PDE test module passes
all 14 tests, and AAD-versus-bump is confirmed for the ORE and synthetic
schedule cases below.

## Second trade: analytic exposure profile

The `check_lgm_fx_pde_source_analytic.py` script isolates one default event at
each exposure date. Zero deterministic rates and zero rate volatility reduce
the date exposure to an undiscounted Black call or put expectation. It checks a
long-base forward with strike 1.40 and a short-base forward with strike 1.20,
both at spot 1.30, on a 151-point FX grid with 800 time steps.

| Position | Exposure date | Analytic EPE | PDE EPE | Relative error |
|---|---:|---:|---:|---:|
| Long base, call-like | 0.25 | $179,568 | $179,869 | 0.167% |
| Long base, call-like | 0.50 | $362,955 | $363,229 | 0.076% |
| Long base, call-like | 0.75 | $515,413 | $515,667 | 0.049% |
| Long base, call-like | 1.00 | $648,057 | $648,295 | 0.037% |
| Short base, put-like | 0.25 | $149,915 | $150,092 | 0.118% |
| Short base, put-like | 0.50 | $314,339 | $314,461 | 0.039% |
| Short base, put-like | 0.75 | $452,881 | $452,969 | 0.020% |
| Short base, put-like | 1.00 | $574,075 | $574,140 | 0.011% |

The largest absolute relative error is 0.167%, within the script's 1% check.
The direct `exposure_profile` EPE has a largest relative error of 0.0213% on the
same analytic cases. This supports both the source integration and profile
expectation for both signs in the deterministic-rate case. It does not test
stochastic rate factors. Reproduce it with:

```bash
PYTHONPATH=src python3 check_lgm_fx_pde_source_analytic.py \
  --output parity_artifacts/lgm_fx_pde_source_analytic.json
```

A fresh ORE run was also made for the short-base trade: buy USD 12 million,
sell GBP 10 million at 1.20, with spot 1.39461. ORE used 20,000 paths and
reported CVA $93.05. The adapter initially compared Python's USD NPV with ORE's
GBP `NPV` column, giving a false 39% gap. It now selects ORE's `NPV(Base)` when
that base is the domestic currency. Python and ORE NPV then differ by $3.70 on
the default PDE grid ($1.93 million magnitude).

The default-grid Python CVA is $97.83, 5.14% above ORE. Joint refinement of the
rate and FX grids reduces this difference:

| Rate x Rate x FX grid | Base steps | Python CVA | Difference vs ORE | Python NPV absolute difference |
|---|---:|---:|---:|---:|
| 21 x 21 x 61 | 450 | $97.83 | +$4.78 (+5.14%) | $3.70 |
| 33 x 33 x 121 | 450 | $94.94 | +$1.89 (+2.03%) | $1.30 |
| 37 x 37 x 161 | 600 | $94.59 | +$1.54 (+1.66%) | $0.82 |
| 39 x 39 x 201 | 900 | $94.49 | +$1.44 (+1.54%) | $0.54 |
| 43 x 43 x 241 | 1,300 | $94.43 | +$1.38 (+1.49%) | $0.37 |

At the default grid, AAD versus central bumps on this second ORE case agrees
within `2.3e-7` relative for the first domestic alpha and `8.7e-8` for the
first FX-volatility bucket. AAD took 27.55 seconds. Four no-AAD revaluations
took 12.74 seconds total; linearly projecting the measured 3.19 seconds per
revaluation over the 45 active CVA risk nodes estimates a 10.4x AAD speedup.
That speed figure is an extrapolation, not a full all-node bump benchmark.

At the default grid, isolated PDE CVA contributions at the five active ORE
exposure dates are $0.63, $9.32, $30.61, and $57.27 (the initial date has no
default event). Reconstructing date contributions from ORE's rounded EPE,
survival, and domestic discount factors gives $0.37, $7.95, $28.67, and $55.37.
Those contribution figures help locate the XVA gap. The PDE now also reports
date-matched EPE/ENE, allowing a direct profile comparison:

| Date | ORE EPE | Python EPE | ORE ENE | Python ENE |
|---|---:|---:|---:|---:|
| 2016-02-05 | $0 | $0 | $1,929,847 | $1,929,379 |
| 2016-05-05 | $252 | $232 | $1,933,374 | $1,934,132 |
| 2016-08-05 | $5,297 | $5,526 | $1,934,598 | $1,943,439 |
| 2016-11-07 | $18,790 | $19,264 | $1,947,679 | $1,961,617 |
| 2017-02-06 | $37,664 | $38,181 | $1,966,678 | $1,985,154 |

Across the four positive exposure dates, EPE differences are $20 to $517; ENE
differences range from 0.04% to 0.94%. The first EPE is small, so its relative
difference is sensitive to ORE's finite-path estimate. The 20,000-path run's
1.49% refined-grid CVA difference is within the observed variability across
independent Mersenne Twister runs below.

The same date-profile comparison on the original long-base trade also agrees
closely. Its strike is 1.285 with spot 1.39461; the PDE default-grid NPV is
within $3.52 of ORE and CVA differs by $14.56 (0.21%).

| Date | ORE EPE | Python EPE | ORE ENE | Python ENE |
|---|---:|---:|---:|---:|
| 2016-02-05 | $1,087,633 | $1,087,151 | $0 | $0 |
| 2016-05-05 | $1,103,091 | $1,103,886 | $12,008 | $13,901 |
| 2016-08-05 | $1,144,681 | $1,150,001 | $57,302 | $57,719 |
| 2016-11-07 | $1,193,297 | $1,203,090 | $104,929 | $108,257 |
| 2017-02-06 | $1,239,925 | $1,254,212 | $152,208 | $156,719 |

EPE differences range from $482 to $14,287 (at most 1.15%). ENE differences
are under 3.2% after the first exposure date; the 15.8% at the first date is
$1,893 on a small $12,008 ORE ENE.

## ORE sampling sensitivity

The short-base trade was run with 20,000 and 100,000 paths using
`SobolBrownianBridge`, then with five 20,000-path `MersenneTwister` seeds.
Changing the Sobol seed from 42 to 43 left its 100,000-path CVA and exposure
reports identical. The five pseudorandom seeds varied materially:

| Sequence | Paths | Seed | ORE CVA |
|---|---:|---:|---:|
| SobolBrownianBridge | 20,000 | 42 | $93.05 |
| SobolBrownianBridge | 100,000 | 42 | $93.38 |
| SobolBrownianBridge | 100,000 | 43 | $93.38 |
| MersenneTwister | 20,000 | 42 | $89.85 |
| MersenneTwister | 20,000 | 43 | $96.92 |
| MersenneTwister | 20,000 | 44 | $92.61 |
| MersenneTwister | 20,000 | 45 | $101.85 |
| MersenneTwister | 20,000 | 46 | $97.65 |

The five Mersenne Twister results have mean $95.78, sample standard deviation
$4.66, and observed range $89.85–$101.85. This is a small exploratory sample,
not a confidence interval. The refined PDE CVA of $94.43 is $1.34 below that
mean and $1.05 above the 100,000-path Sobol estimate. A further 100,000-path
Mersenne Twister run (seed 42) reports CVA $94.52. That is $0.09 (0.09%) above
the refined PDE result. The default-grid PDE CVA is still $3.31 higher than
that ORE estimate, so the grid refinement materially improves parity. The
100,000-path pseudorandom result is a single seed and does not provide its own
sampling error estimate; the $1.14 difference between the two 100,000-path
sequences also shows that the Sobol result should not be treated as a seed
independent reference here. The ORE report/profile and the comparison with the
refined PDE CVA are saved in
`parity_artifacts/lgm_fx_pde_second_forward_mt100k_seed42.json`.

## Credit and funding AAD checks

The `check_lgm_fx_pde_xva_aad.py` script enables both survival curves and
borrowing/lending funding curves, then compares one curve-node sensitivity
with a central bump for each of CVA, DVA, FCA, and FBA.

| Metric | Bumped input | AAD | Central bump | Relative error |
|---|---|---:|---:|---:|
| CVA | Counterparty survival at 0.25 | 7,430.246679 | 7,430.246678 | 7.2e-12 |
| DVA | Own survival at 0.25 | 8,049.433903 | 8,049.433903 | 6.9e-12 |
| FCA | Borrowing curve DF at 0.50 | 18,807.484439 | 18,807.484438 | 8.3e-11 |
| FBA | Lending curve DF at 0.50 | 17,607.678006 | 17,607.678002 | 2.0e-10 |

The largest relative error is 2.0e-10, within the script's 1% check. These
checks validate differentiation through the discrete synthetic model; they do
not verify ORE's curve mapping. Reproduce them with:

```bash
PYTHONPATH=src python3 check_lgm_fx_pde_xva_aad.py \
  --output parity_artifacts/lgm_fx_pde_xva_aad.json
```

The volatility mapping, source averaging, and second-trade checks were
committed as `3c8a932a5`. The exposure-profile follow-up is covered by the
analytic profile check, ORE date-profile comparisons, both XVA/AAD validation
scripts, and all 14 targeted PDE tests.
