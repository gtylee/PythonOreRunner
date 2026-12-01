# Python LGM FX PDE and AAD

This module is a Python reference implementation for one uncollateralized FX
forward under two one-factor Gaussian rate models and one FX factor. It uses
PyTorch autograd to compute sensitivities through the finite-difference solve.
The ORE adapter reads a single-trade ORE case and maps its curves, calibrated
model parameters, credit inputs, funding curves, and reports into the PDE.

## Model and supported inputs

The state is `(x_domestic, x_foreign, log(S / S0))`. The PDE uses a domestic
currency numeraire, with domestic and foreign short rates fit to deterministic
discount curves. It accepts piecewise-constant LGM volatility, mean reversion,
and FX volatility schedules; deterministic discount curves; three static
instantaneous correlations; counterparty and own survival curves; and borrowing
and lending funding curves.

The ORE adapter supports exactly one `FxForward` trade, the two trade
currencies, an inactive CSA, and zero MPOR. It reads `Output/calibration.xml`
when available, otherwise the model inputs in `Input/simulation.xml`. It inserts
the trade's exact ORE cashflow discount factors into the discount curves so the
PDE starts from the same payment-date discount factors as ORE. It also ignores
post-maturity exposure rows in longer simulation grids.

Simulation dates use the configured `Parameters/DayCounter`, defaulting to
Actual/Actual ISDA like ORE. The adapter supports Hull-White reversion and both
Hull-White and Hagan volatility parameterizations. Hagan alpha buckets remain
the AAD inputs; the PDE evaluates their equivalent short-rate volatility as
`alpha(t) * exp(-integral(kappa))` at each time step. Hull-White volatility
inputs are treated directly as short-rate sigma.

By default, positive and negative exposure sources are averaged over the
node-centered FX log-state cells. The implementation integrates the positive
part of the piecewise-linear value interpolation exactly within each cell.
This reduces sensitivity to whether a value zero-crossing falls on a node or
between nodes. Set `average_fx_exposure_source=False` for nodewise ReLU
diagnostics. `log_fx_grid_shift` can shift the grid for phase-sensitivity checks;
the PDE still evaluates at the true initial state `log(S/S0)=0` by interpolation.

The ORE comparison defaults to a `21 x 21 x 61` state grid and 450 base time
steps. Grid sizes and time steps can be overridden from the demo CLI. The result
includes grid spacing and a conservative explicit-scheme stability number; the
number must stay below 0.45, though that condition alone does not establish
convergence.

The ORE-style XVA terms are applied on the reported exposure grid:

- CVA uses counterparty default probability over `(t[i-1], t[i]]`, LGD, and
  positive exposure at `t[i]`.
- DVA uses own default probability over the same interval and negative exposure.
- FCA/FBA use ORE borrowing/lending discount-factor ratios versus the domestic
  discount curve, weighted by counterparty and own survival at `t[i-1]`.
- Funding curves are optional. If they are absent, the legacy `funding_spread`
  input provides a continuous one-sided FCA approximation for the generic demo.

`XVA` is reported as the cost convention `CVA - DVA + FCA + FBA`; FBA may be
negative, as it is in ORE reports. AAD derivatives are per unit of each scalar
or curve node. Piecewise schedule sensitivities are returned as arrays, with
the first element corresponding to the first supplied bucket value. Discount
curve and survival sensitivities omit their fixed first node (`DF(0)=1` and
`Q(0)=1`).

When `exposure_times` are supplied, results also include an `exposure_profile`
with unconditional domestic-currency EPE and ENE at those dates. The solver
integrates the forward Gaussian state distribution over its backward value
surface, using exact normal integration across the piecewise-linear FX grid
and Gaussian quadrature over the two rate factors. Profiles are valuation
outputs; AAD sensitivities are currently reported for NPV and XVA metrics.

ORE's published exposure reports average cube values after conversion by
`FX / numeraire`; those values are not directly comparable with the PDE's
date-currency profile. When ORE's raw cube and aggregation scenario data are
available, the adapter multiplies each path by its matching simulated
domestic numeraire before computing EPE and ENE. This restores the
date-currency convention while retaining ORE's FX conversion, but the profile
expectation remains under the measure in `Input/simulation.xml`. The PDE profile
uses the domestic bank-account measure. Therefore a pathwise reinstated profile
is directly comparable only when ORE uses `BA`; with `LGM`, the adapter reports
reinstated ORE exposures as diagnostics and suppresses profile differences
until a measure conversion is validated. If path data are missing, the adapter
reports the ORE profile values without calculating cross-model profile differences.
At time zero, ORE's cube uses `SimMarket::fxRate`
while the NPV report uses spot FX, so a small opening-date conversion gap can
remain even when the domestic-currency NPVs otherwise agree.

## Run and compare with ORE

From the Engine checkout:

```bash
PYTHONPATH=src python3.13 demo_lgm_fx_pde_ore.py
```

Add `--bump-check` to compare selected AAD sensitivities with central
revaluations. `--case PATH` selects another supported ORE case. For example,
`--grid-domestic 25 --grid-foreign 25 --grid-fx 81 --time-steps 700` runs a
refined grid. The ORE demo includes date-matched EPE/ENE comparisons only when
raw path data are available and the ORE and PDE measures align. Run the refinement report with:

```bash
PYTHONPATH=src python3.13 check_lgm_fx_pde_convergence.py \
  --output parity_artifacts/fxfwd_ore_xva_benchmark/python_lgm_fx_pde_convergence.json
```

Run the analytic exposure-source check and credit/funding AAD bump checks with:

```bash
PYTHONPATH=src python3.13 check_lgm_fx_pde_source_analytic.py \
  --output parity_artifacts/lgm_fx_pde_source_analytic.json
PYTHONPATH=src python3.13 check_lgm_fx_pde_xva_aad.py \
  --output parity_artifacts/lgm_fx_pde_xva_aad.json
```

The generic model-only demonstration remains available through
`demo_lgm_fx_pde_aad.py`.

## Numerical limits

The solve uses a three-dimensional central finite-difference grid and explicit
Euler stepping. The input validator applies a conservative stability bound, but
that is not a substitute for grid and time-step convergence checks. The AAD is
through this discrete numerical scheme, so Greeks should also be checked for
grid convergence and against bumps at the intended resolution. The model does
not implement multiple trades or netting, collateral, margin period of risk,
stochastic credit, stochastic funding, dynamic correlations, exercise, or
general ORE product valuation. The benchmark is a reproducible validation for
this supported configuration, not a claim of full ORE engine equivalence or
production certification for other cases.
