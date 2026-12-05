# Input-only file-level acceptance matrix

Updated 2026-12-05. This matrix records bounded acceptance evidence for PythonORE
invoked from `ore.xml`. A price marked accepted covers only the listed report
and product configurations; it does not imply general ORE file-level
compatibility. XVA remains diagnostic where indicated. Python runs use copied
input trees with no ORE output or expected-output tree; the ORE baseline is run
separately and compared after both programs finish.

## Matrix

| Case and raw inputs | Analytics checked | Fresh independent ORE comparison | Result | Scope / tolerance |
| --- | --- | --- | --- | --- |
| EUR vanilla swap, `Examples/MinimalSetup/Input` | `npv.csv`, `flows.csv` | Yes; fresh native process from a separate copy | **Accepted for these two reports** | NPV: 1 row, same schema, max numeric difference 0. Cashflows: 60 rows, same schema, max numeric difference `9.02e-10`; numeric tolerance `1e-6`. Curves, sensitivities and XVA are outside this result. |
| GBP/USD FX forward, `Examples/InputOnlyFx` | `npv.csv` for 3M, 1Y, 5Y, each currency direction | Yes; `scripts/run_input_only_fx_acceptance.py --fresh-ore ...` | **Accepted for NPV only** | Schema exact; configured tolerance `$10` in each trade currency and `1e-6` maturity-time. Five cases matched printed precision; two 5Y cases differ by `$0.77` and `$0.55`. No XVA, flows or exposure acceptance. |
| Cap, floor and collar portfolio, `Examples/Exposure/Input/ore_capfloor.xml` | Per-trade `npv.csv` rows; 128-path XVA and exposure diagnostics | Yes; a separate fresh native ORE run from raw inputs | **Pricing accepted narrowly; XVA diagnostic only** | Three unique rows (`cap_01`, `floor_01`, `collar_02`); each USD NPV residual is under `$150` (observed `$67.17`, `$68.66`, `$135.82`). For XVA, CVA/DVA/FBA/FCA signs agree, but numerical and exposure differences below remain; no overall file-level acceptance. |
| Three swaps plus GBP/USD forward, no active CSA, 1,024-path Sobol bridge | `npv.csv`, trade/netting EPE/ENE/PFE, CVA/DVA/FBA/FCA | Yes; Python and native ORE each ran from fresh input-only copies, seed 42 | **Diagnostic only** | After the source-matched fixing update, CVA/DVA/FBA/FCA residuals are `-€342.70/-€395.51/-€109.84/+€33.06`. Netting EPE/ENE/PFE/ExpectedCollateral RMSE is `€8,036/€3,259/€27,639/€156`; maximum absolute gaps are `€17,584/€5,577/€102,754/€813`. The configured own-credit curve and source-matched fixing reduce some profile differences, while trade marks still differ and prevent acceptance. |
| Three swaps plus GBP/USD forward, active CSA and 2W sticky-date MPOR, 1,024-path Sobol bridge | `npv.csv`, trade/netting exposure, paired closeout paths, XVA | Yes; Python and native ORE each ran from fresh input-only copies, seed 42 | **Diagnostic only; fail-closed** | 27 exposure dates, 26 paired future dates. After the source-matched fixing update, CVA/DVA/FBA/FCA residuals are `-€50.12/-€66.63/-€8.35/+€5.91`. Netting EPE/ENE/PFE/ExpectedCollateral RMSE is `€4,000/€2,545/€17,676/€7,795`; maximum absolute gaps are `€17,745/€10,787/€86,303/€20,417`. Trade EPE/ENE paths and marginal allocations still differ; XVA report values are not accepted. |
| Single USD Swap_3, inactive CSA and active CSA with 2W sticky-date MPOR | Input-only CLI run; paired default and closeout marks; CVA/DVA/FBA/FCA | Yes; 128 Sobol bridge paths, seed 42, native ORE from separate fresh inputs | **Diagnostic only; fail-closed** | Input-only Python XVA CLI runs for one swap. ORE depth-0 overlay changes first-date default RMSE `€55,248` to `€2,310`, but closeout RMSE remains `€75,729`; overlay-on XVA still differs materially. |

The XVA comparator checks the netting-set aggregate and trade rows by key.
For the fresh active-CSA mixed rates/FX run above, both engines write five rows
(the aggregate plus `GBPUSD_FWD_1Y`, `Swap_1`, `Swap_2`, and `Swap_3`) with the
same schema and complete key coverage. This establishes report-row coverage for this
case, but does not establish value parity: standalone trade XVA and marginal
allocated values still differ. The reported allocated rows also do not
conserve to the aggregate for either engine (Python row-sum residuals are
`€276.69` for AllocatedCVA and `-€17,188.10` for AllocatedDVA), so allocation
remains diagnostic.

The latest active-CSA diagnostic used a fresh source input copy based on
`Examples/ExposureWithCollateral/Input/ore_closeout_mpor.xml` and
`simulation_closeout.xml`. The simulation analytic was enabled and its cube
and scenario paths pointed into the same fresh output directory. Python ran
first in a separate input-only tree with no ORE output directory; native ORE
then ran independently from its own fresh input copy. No native output was a
Python runtime input.

An alternative sticky-date clock split was tested and discarded. Pricing at
the default-date clock while substituting the closeout state, with a separate
quote-generation clock, increased the first-date Swap_3 RMSE from `€2,335` to
about `€1.95m` and produced similarly catastrophic FX-forward residuals. No
production change was retained from that experiment; later-date mark
differences remain unexplained.

Source review of ORE's `ReportWriter::writeXVA` and `ValueAdjustmentCalculator`
distinguishes two kinds of trade values: `CVA/DVA/FBA/FCA` are standalone trade
XVA calculated from each trade's exposure profile; `AllocatedCVA/AllocatedDVA`
are calculated separately from allocated exposure profiles. For this fixture,
`allocationMethod=Marginal`. `NettedExposureCalculator` allocates each path's
collateral-adjusted netting exposure using the trade default NPV divided by
the netting-set default NPV. When the collateral balance is zero, it uses the
trade default NPV directly; when the netting NPV is within the configured
`marginalAllocationLimit`, it splits adjusted exposure evenly by trade count.
Thus allocated values depend on paired path values and collateral, and cannot
be reconstructed proportionally from aggregate XVA or today's NPV.

The native ORE rows for this 128-path comparison contain the following
standalone and marginally allocated values (EUR):

| Trade | Standalone CVA | Standalone DVA | Standalone FBA | Standalone FCA | Allocated CVA | Allocated DVA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GBPUSD_FWD_1Y | 7,316.35 | 2,180.20 | 1,067.27 | -1,208.99 | 769.49 | 5,046.41 |
| Swap_1 | 111,812.99 | 184,364.65 | 87,548.24 | -17,176.84 | 16,981.82 | -3,110.13 |
| Swap_2 | 67,819.61 | 97,274.44 | 45,857.20 | -10,607.96 | -19,081.75 | 18,362.95 |
| Swap_3 | 70,422.65 | 90,257.11 | 42,893.21 | -11,131.64 | 21,776.84 | 2,251.07 |

The Python report does not yet produce these standalone per-trade XVA fields or
the marginal allocations, and its exposure output does not expose the pathwise
collateral-adjusted allocation inputs needed to reproduce ORE's Marginal
method. No synthetic trade rows are emitted. The row-coverage assertion stays
red and XVA file-level acceptance remains closed. Adding pathwise curve states
to ORE's current aggregation scenario report would still not produce coupon
PV decomposition; that would require separate instrument-level valuation
instrumentation, so it was not attempted in this pass.

## Cap/floor fresh-baseline values

The 128-path run used seed 42 and the same Sobol bridge configuration. Amounts
are as reported in each netting-set row:

| Netting set | Metric | ORE | Python | Python minus ORE |
| --- | --- | ---: | ---: | ---: |
| CPTY_A | CVA | 1,251.49 | 1,244.49 | -7.00 |
| CPTY_A | DVA | 1,044.84 | 1,035.82 | -9.02 |
| CPTY_A | FBA | 496.66 | 498.24 | +1.58 |
| CPTY_A | FCA | -194.36 | -193.46 | +0.90 |
| CPTY_B | CVA | 638.42 | 639.85 | +1.43 |
| CPTY_B | DVA | 2,047.26 | 2,013.67 | -33.59 |
| CPTY_B | FBA | 972.53 | 968.02 | -4.51 |
| CPTY_B | FCA | -99.26 | -99.57 | -0.31 |

The largest listed core-metric residual is CPTY_B DVA at `-1.64%`. Trade
exposure RMSEs in EUR are: cap ENE `71.64`, floor EPE `57.38`, collar EPE
`84.35` and ENE `45.11`. The small path count and nonzero trade exposure,
funding-decomposition and report-field differences keep this case diagnostic
only for XVA.

ORE can populate DVA when `dvaName` is configured and FBA/FCA when funding
curves are configured, even if corresponding XML metric switches are `N`.
Python follows those configured-name conditions. When neither an own default
name nor funding curves are present, those report amounts remain zero.

## Fresh paired XVA diagnostics (8 paths, seed 42)

These low-path runs are diagnostics, not acceptance thresholds. For the no-CSA
mixed rates/FX case, the aggregate XVA schema matches. Python versus ORE is:

| Metric | Python | ORE | Absolute difference |
| --- | ---: | ---: | ---: |
| CVA | 119,614.57 | 119,431.47 | 183.10 |
| DVA | 86,404.11 | 87,876.29 | 1,472.18 |
| FBA | 41,035.80 | 41,261.09 | 225.29 |
| FCA | -18,371.20 | -18,318.80 | 52.40 |
| FBAexOwnSP | 44,768.33 | 45,054.89 | 286.56 |
| FCAexOwnSP | -19,942.31 | -19,911.81 | 30.50 |
| FBAexAllSP | 47,208.22 | 47,505.61 | 297.39 |
| FCAexAllSP | -20,971.75 | -20,943.52 | 28.23 |

The active-CSA, NoLag, sticky-date 2W-MPOR pair was rerun from clean input-only
copies after removing a duplicate FX-forward row from the source fixture (the
diagnostic now avoids appending a second forward when one is already present).
The 128-path aggregate XVA differences were CVA `+€1,210.13` (8.72%), DVA
`+€929.93` (3.84%), FBA `+€570.80` (4.93%) and FCA `-€182.22` (8.31%). Funding
decomposition differences ranged from `€201.78` to `€691.16`. Netting exposure
maximum absolute residuals were EPE `€222,915`, ENE `€371,337`, PFE `€1,287,193`,
and ExpectedCollateral `€60,146`.

ORE's sticky-date closeout pricing keeps the valuation/reference date fixed
while applying the closeout-date market scenario. Python now separates the
closeout quote-generation time from the fixed scenario-curve knot reference
time, and moves floating-fixing projection to the closeout observation. On
the instrumented first paired Swap_3 path (Feb 19 default → Mar 4 closeout),
the normalized Python mark is `€1,587,942.94` versus native ORE
`€1,588,065.52` (residual `-€122.58`); using the ordinary Mar 4 valuation mark
instead gives `€1,611,813.06`. This validates the sticky-date convention for
that path, but not the full profile: a fresh 128-path active-CSA run still has
Feb 19 netting EPE/ENE of `€320,148.76`/`€333,788.47` versus ORE
`€293,825.34`/`€361,273.97`, and CVA/DVA/FBA/FCA of
`€7,142.17`/`€13,331.92`/`€6,494.58`/`-€1,136.93` versus
`€5,913.41`/`€15,321.64`/`€7,347.47`/`-€946.17`. XVA remains diagnostic.

Exposure report mark selection follows ORE's configuration: trade profiles use
default marks unless `exposureProfilesUseCloseOutValues` is enabled; active-CSA
netting profiles use closeout marks for `calculationType=NoLag`, while other
calculation types use default marks unless that explicit flag is enabled. A
focused report regression covers both NoLag and Symmetric selection.

An ORE source check found that its exposure calculators use cube t0 NPV for
time-zero exposure; the first closeout mark belongs to a future observation.
Python had used that first MPOR closeout mark at t0. The report fix now takes
t0 EPE/ENE/PFE from today's valuation path. On the 8-path active case this
changed Python t0 EPE from `€2,340,426.76` to `€2,255,911.55`; fresh ORE t0 EPE
is `€2,196,799.75`. The remaining `€59,111.80` difference is the measured
raw-input Python pricing NPV versus ORE simulation cube t0 wedge. Python keeps
its input-only valuation and does not substitute the native cube output.

The closeout diagnostic now compares ORE rawcube depth 1 after dividing by the
valuation-date numeraire, as required by ORE's `CubeInterpretation` and XVA
post-processing. It compares both Python values at the closeout date and the
candidate valuation-date value under the closeout state. At 128 paths, the
candidate state substitution slightly helps FX first-date RMSE (`€12,129` vs
`€12,508`) but worsens Swap_1 (`€43,862` vs `€28,977`), Swap_2 (`€31,895` vs
`€24,744`) and Swap_3 (`€92,364` vs `€84,302`); it is therefore not enabled.
The corrected closeout-value RMSE still peaks at `€2.29m` for FX over the full
grid and `€1.11m`, `€1.08m`, `€0.63m` for Swap_1, Swap_2 and Swap_3. These
differences remain diagnostic-only; no tolerance was widened.

## Torch GBP forward target-curve correction

The ordinary CLI selects Torch/MPS on this host. Its scenario-node forward
curve construction had reused the already reconstructed ScenarioSimMarket
curve as the target curve. ORE instead samples the configured, date-converted
index curve to form conditional nodes, then rebuilds a separate log-linear
ScenarioSimMarket curve from those nodes. The Torch path now keeps these two
representations separate: the reconstructed curve still serves the existing
t0 calculation, and the configured target curve feeds nonzero-time conditional
node generation. The NumPy backend is unchanged.

On the fresh active-CSA 128-path seed-42 case, comparing sample 0 by closeout
date and fixing date against the separately generated ORE trace reduced the
Swap_1 GBP-LIBOR-6M forward error from the prior Torch trace's 2.998 bp RMSE
and 12.056 bp maximum to 1.014 bp RMSE and 3.218 bp maximum over 190 matched
rows. For the 2022-02-07 observation / 2022-02-22 closeout / 2022-03-07
fixing, the forward gap fell from 12.056 bp to 0.789 bp. This validates the
curve-base correction for the sampled forward marks, not overall exposure
parity. Active-CSA aggregate CVA/DVA/FBA/FCA remain `€13,295.85`/`€24,158.01`/
`€11,856.87`/`-€2,124.94` versus fresh ORE `€12,773.93`/`€22,623.83`/
`€10,957.74`/`-€2,041.04`; the file-level gate remains closed.

A separate fresh no-CSA 128-path run confirmed both runtime backends still
execute from raw inputs. Torch/MPS reports CVA/DVA/FBA/FCA of
`€149,551.97`/`€198,152.50`/`€96,428.85`/`-€23,619.55`; NumPy reports
`€149,203.23`/`€199,313.05`/`€96,997.88`/`-€23,563.28`; fresh native ORE
reports `€150,573.80`/`€200,856.98`/`€96,549.20`/`-€23,739.69`. The backend
differences are reported separately because NumPy does not use the corrected
Torch scenario-node path. Both remain diagnostic-only against ORE.

## Swap_3 raw-input valuation trace

The active-CSA 128-path case was rerun through the ordinary Python CLI from a
new directory containing only copied `Input` trees; it had no ORE `Output` or
`ExpectedOutput` directory. A separate fresh native ORE run supplied the
comparison reports. The Python summary records
`ore_output_artifacts_used_by_runtime: false`.

ORE's `todaysmarketcalibration.csv` and the raw curve configuration show that
the USD3M deposit, FRA and swap helpers use the same quotes and pillar dates as
Python's configured QuantLib fit. Both use USD-LIBOR-3M, the USD1D discount
curve, semiannual fixed legs, Modified Following, 30/360, A365 curve time and
log-linear discount interpolation. ORE's native `addDeposits`, `addFras` and
`addSwaps` source constructs the corresponding QuantLib helpers.

The demonstrated error was at curve lookup: ORE event times use
Actual/Actual(ISDA), while the configured curve nodes use A365. For the first
projected Swap_3 coupon, the schedule times are `77/366` and `168/366`; querying
the A365 curve directly at those numbers produced `0.74642098%` versus ORE's
`0.74943368%`. Translating event time to its calendar date and then to A365
curve time gives `0.749433683%`, matching ORE's `fixingValue` to report
precision. The raw-input runtime now does that conversion at curve calls.

The remaining Swap_1/Swap_2 residuals were traced to two independent input
conventions. First, the generic EUR projection bootstrap used by the active
EUR3M path consumed deposits and swaps but omitted the configured FRA segment.
ORE builds those FRAs through `YieldCurve::addFras`; the existing configured
QuantLib path already builds the same deposit/FRA/swap helper set. Routing EUR3M
and EUR6M through that path makes Swap_2's projected coupons match the fresh
ORE `flows.csv` coupons to less than `7e-8` absolute rate error across the
schedule.

Second, when `FloatingLegData/FixingDays` is absent, Python had assumed a
two-business-day lag for GBP-LIBOR. QuantLib's GBPLibor index and ORE use zero
days here. Swap_1's first fixing therefore used 2015-09-03 (`0.0074188`) in
Python instead of ORE's 2015-09-07 fixing (`0.0074063`). The runtime now uses
the supported index-family default unless XML explicitly overrides it.

A new independent native ORE baseline and the corrected Python input-only run
used the same copied inputs, seed 42 and 128 paths. The NPV comparison is:

| Trade | ORE NPV (EUR) | Python NPV (EUR) | Python minus ORE |
| --- | ---: | ---: | ---: |
| GBP/USD forward | 994,873.67 | 994,873.57 | -0.10 |
| Swap_1 | -1,743,092.40 | -1,743,091.66 | +0.74 |
| Swap_2 | 1,317,437.19 | 1,317,431.14 | -6.04 |
| Swap_3 | 1,682,932.84 | 1,682,933.86 | +1.02 |
| Portfolio | 2,252,151.30 | 2,252,146.91 | -4.39 |

The forward discrepancy was caused by a maturity-clock mismatch. When
`simulation.xml` omits `DayCounter`, the runtime now defaults date-backed
products to ORE's `ActualActual(ISDA)` simulation clock rather than `A365F`.
The 2017-02-06 maturity therefore maps to the same event time as the scenario
grid. With this fix, the forward NPV residual is `-€0.10`.

For the same fresh 128-path active-CSA comparison, the forward's first-date
paired closeout RMSE is `€12,084` (bias `-€11,919`, correlation `0.999995`);
the previous run had RMSE `€11,516`. This pathwise XVA mark is still not
accepted. Swap_1 first-date closeout RMSE is `€19,833` with bias `-€19,812`
and correlation `0.99999990`; Swap_2 RMSE is `€20,476` with bias `+€20,458`
and correlation `0.99999954`. Their near-unit correlations and systematic
offsets indicate a level discrepancy rather than path ordering. Swap_3 RMSE
is `€75,626`.

The native scenario-data export for this case contains index rates, FX spots
and the numeraire, but not pathwise discount curves or individual coupon PVs.
The separately generated `flows.csv` provides deterministic valuation-date
amounts and discount factors only. It is insufficient to attribute paired
future Swap_1/Swap_2 offsets to particular coupons without reconstructing
ORE's scenario-dependent curve state. No output marks were used to tune the
Python values; these closeout gaps remain open and acceptance remains closed.

Active-CSA aggregate XVA remains diagnostic. A second source review corrected
the collateral-measure interpretation: ORE writes the cube cell as local NPV
times FX divided by the numeraire (`NPVCalculator::npv()`), and the default
cube cell is the mark passed to the collateral helper. Python now passes the
same numeraire-deflated, reporting-currency default mark (`vals_xva_val`) to
the collateral-path calculation. In the fresh 128-path run below, native
depth-0 cube means agree with native `ExpectedCollateral` to cents on Feb 19
and Mar 4. The Python collateral still differs because its pathwise marks
differ; this is not evidence for changing the collateral convention. Python
and ORE numeraires match on the first three future dates to RMSEs of
`4.4e-7`, `1.5e-6`, and `6.8e-7`.

ORE's `CubeInterpretation::getCloseOutNpv()` divides each raw closeout-date mark
by the numeraire at the valuation/default date. Python now applies that same
valuation-date numeraire to raw closeout marks. ORE's sticky-date aggregation
also sets MPOR cashflow contribution to zero, matching this runtime path. The
Those earlier pointwise residuals were computed before correcting the
Actual/Actual time-to-date mapping and are superseded by the fresh results
below. The date conversion is now a proven source of off-grid coupon-forward
error; the remaining mark and XVA gaps still fail the acceptance criteria.

The fresh 128-path run with the corrected collateral measure and date mapping
still fails XVA parity. Python/ORE CVA is `€7,409.22/€5,913.41`, DVA
`€12,815.34/€15,321.64`, FBA `€6,242.51/€7,347.47`, and FCA
`-€1,179.69/-€946.17`. On Feb 19, netting EPE/ENE is
`€332,994/€322,839` in Python versus `€293,825/€361,274` in ORE;
expected collateral is `€1,622,126` versus `€1,675,994`. On Mar 4 the
corresponding EPE/ENE is `€322,043/€325,696` versus `€286,628/€368,526`,
and expected collateral is `€1,632,487` versus `€1,686,392`. Both engines
report zero netting exposure and collateral on Sep 5, 2025 after the portfolio
and MPOR account close. The XVA acceptance gate remains closed.

The no-CSA control (same portfolio, seed, paths, and native baseline with
`ActiveCSAFlag=false`) is materially closer: Python/ORE CVA is
`€7,409.21/€7,013.77`, DVA `€12,815.37/€12,680.83`, FBA
`€6,242.53/€6,099.89`, and FCA `-€1,179.69/-€1,118.19`. On Feb 19,
no-CSA netting EPE/ENE is `€332,994/€322,839` versus
`€320,773/€334,378`; on Mar 4 it is `€322,043/€325,697` versus
`€310,945/€338,999`. The active-CSA exposure and XVA residuals are therefore
larger than the no-CSA pricing residual, focusing the next reconciliation on
pathwise collateral and sticky closeout handling rather than standalone
valuation curve fit.

### Exact calendar mapping for simulated curve nodes

The node-level discrepancy was narrowed to the simulation time-to-date
conversion. The scenario grid uses Actual/Actual (ISDA), but Python converted
model times with a fixed 365.25-day multiplier. For a 2016-10-24 payment this
mapped the query to Oct 23, shifting the off-grid conditional forward. The
runtime now inverts the configured simulation day counter when mapping model
times to calendar dates, for both the scenario node generation date and the
curve interpolation query date. A leap-year regression covers this inversion.

For the Oct 24, 2016 coupon on the Feb 19, path-0 valuation, the reconstructed
Python conditional forward moves from `0.00860625` to `0.00870128`; the fresh
native diagnostic reports `0.0087014694` (residual `0.019 bp`). The neighboring
Jul 22 coupon is `0.00817342` in Python versus `0.0081733012` in ORE. This
establishes the one-day date conversion as a concrete off-grid forward error.
The improvement does not materially change portfolio exposure or XVA, so the
remaining closeout-mark and XVA residuals above stay diagnostic-only.

Strict USD3M fit failures now stop rather than substituting the generic
bootstrap, and QuantLib is listed as a runtime dependency. The two prior curve
assertions were checked against fresh native ORE values: EURIBOR-6M at
2026-02-05 is `0.932623418` in `curves.csv`, and USD3M's 10Y calibration node is
`0.84408169` in `todaysmarketcalibration.csv`. The stale expected values have
been corrected to those independent native reports. The focused file now
passes, including the new EUR3M FRA and GBP fixing-date regression.

Reproduction used Python 3.14 with QuantLib 1.44 and 128 paths, seed 42,
`ore_sobol_bridge`:

```bash
PYTHONPATH=src python -m pythonore.workflows.ore_snapshot_cli \
  /path/to/clean/Examples/ExposureWithCollateral/Input/ore.xml \
  --xva --engine python --paths 128 --seed 42 \
  --rng ore_sobol_bridge --lgm-param-source python \
  --output-root /tmp/pythonore-clean-output
```

Without QuantLib, the ordinary exposure CLI fails at ORE calendar-grid
construction. The focused strict-fit regression separately verifies that the
USD3M curve cannot fall back to the generic bootstrap when QuantLib fitting is
unavailable.

The fresh 128-path run now writes five Python XVA rows with the same 22-column
schema as ORE: one netting-set aggregate plus all four trade IDs. The comparator
matches rows by `(NettingSetId, TradeId)`, so repeated trade IDs in different
netting sets remain distinct. Python's allocation method is `Marginal` on both
aggregate and trade rows. Its allocation inputs follow ORE's
`NettedExposureCalculator`: raw default-date trade cube NPVs are kept separate
from the numeraire-adjusted netting closeout data, and the zero-balance,
near-zero-netting and proportional branches are applied pathwise.

This establishes report coverage and source-level formula correspondence, not
numerical allocation parity. For this case, Python/ORE trade `AllocatedCVA`
values are GBPUSD `€208.61/€769.49`, Swap_1 `-€10,943.85/€16,981.82`, Swap_2
`€16,471.26/-€19,081.75`, and Swap_3 `€6,918.28/€21,776.84`. Trade allocated
row sums are Python/ORE `€12,654.30/€20,446.40` for AllocatedCVA and
`€31,007.03/€22,550.30` for AllocatedDVA; they need not equal aggregate XVA
because ORE's zero-balance branch assigns default trade NPVs individually.
The large per-trade residuals remain material, consistent with the documented
pathwise closeout level offsets. Allocation and broader active-CSA acceptance
therefore remain diagnostic and fail closed.

## Reproduction commands

Run from the repository root with the project Python environment and a built
native ORE executable:

```bash
PYTHONPATH=src python scripts/run_input_only_eur_swap_acceptance.py --ore-exe /path/to/ore
PYTHONPATH=src python scripts/run_input_only_fx_acceptance.py --fresh-ore /path/to/ore
PYTHONPATH=src:. python scripts/run_mixed_rates_fx_xva_diagnostic.py \
  --ore-exe /path/to/ore --input-dir /path/to/clean/ORE/Input \
  --paths 8 --seed 42 --paired-paths --work-dir /tmp/mixed-rates-fx-check
PYTHONPATH=src:. pytest -q \
  tests/test_ore_snapshot_cli.py::TestOreSnapshotCli::test_clean_room_capfloor_cli_prices_all_trades_without_reference_outputs \
  tests/test_ore_snapshot_cli.py::TestOreSnapshotCli::test_portfolio_capfloor_price_dispatches_each_trade_and_writes_unique_npv_rows \
  tests/test_runtime_native_workflow.py::test_input_only_capfloor_loads_named_forward_curve_from_active_market_config
```

The cap/floor clean-room test checks absence of `Output` and `ExpectedOutput`
before Python starts, runs the ordinary CLI from `ore.xml`, and verifies unique
trade IDs, currencies and observed per-trade values. The independent native
baseline values above are comparator evidence only; Python runtime never reads
them.

## Test differential

Command on both detached worktrees, using Python 3.13 and the same environment:

```bash
PYTHONPATH=src:. python -m pytest -q --tb=line \
  tests/test_ore_snapshot_cli.py tests/test_runtime_native_workflow.py
```

Base `2643f9a42`: 67 failed, 202 passed, 1 skipped, 9 subtests passed. Feature
`0b2e336ef`: 66 failed, 205 passed, 1 skipped, 12 subtests passed. The only
base-only failing test is the stale `test_capfloor_price_only_surfaces_large_parity_break`, replaced by a
regression asserting the now-correct net portfolio NPV. All other failing test
IDs are shared; there are no feature-only failures in these modules. The
focused regressions listed above pass. The broad suite still has 66 existing
failures and therefore is not a clean-suite claim.

## Gate

Keep broad production/file-level acceptance closed. The bounded EUR swap
NPV/cashflow case and six FX forward NPV cases pass their stated report-level
tolerances. Cap/floor/collar price rows have a narrow observed price tolerance,
but XVA decomposition and exposure are not accepted. Mixed rates/FX XVA and
active-CSA MPOR are diagnostic only. Missing report analytics and the existing
shared test failures remain open work.

## Single-swap default and closeout mark isolation (128 paths, seed 42)

A clean input-only `Swap_3` case was run twice through the ordinary Python
`ore.xml` CLI, once with inactive CSA and once with active CSA/2W sticky-date
MPOR. Each Python input directory contained only copied inputs; no `Output` or
`ExpectedOutput` directory was present or used. Native ORE was executed
separately on its own input copy. Both used 128 Sobol Brownian-bridge paths,
seed 42 and the same 290-date ORE valuation grid. The paired path correlation
for default marks was 1.0 on the first future dates.

The standalone ORE trade NPV is `€1,682,932.84`; Python's t0 simulation mark
is `€1,682,933.61`. With ORE's default `cubeNpvOverlay=false`, its AMC cube t0
mark is `€1,629,089.38`, a `€53,843.46` gap from its own standalone NPV. ORE
source confirms that `OverlayNPVCube` adds this same depth-0 correction at all
cube dates, and never changes depth 1. A separate fresh ORE run with
`cubeNpvOverlay=Y` under the simulation analytic moved t0 to `€1,682,932.84`.

| Paired point | ORE overlay off: Python minus ORE | ORE overlay on: Python minus ORE |
| --- | ---: | ---: |
| First future default mark bias | +€55,216.71 | +€1,373.25 |
| First future default mark RMSE | €55,247.93 | €2,309.70 |
| Second future default mark bias | +€51,442.56 | -€2,400.90 |
| Second future default mark RMSE | €51,511.60 | €3,587.79 |
| First future closeout mark bias | +€75,543.13 | +€75,543.13 |
| First future closeout mark RMSE | €75,729.42 | €75,729.42 |

The overlay explains most of the early **default** mark gap, but not the
closeout mark residual. Later default residuals also grow: with overlay on,
the 2016-06-24 bias/RMSE is `-€14,400.94/€29,570.63`, and the 2017-03-31
bias/RMSE is `-€77,805.75/€144,079.02`. Thus a constant t0 correction alone
cannot establish full pathwise parity.

On the active-CSA case, overlay-off ORE reports CVA/DVA/FBA/FCA
`€7,013.77/€12,680.83/€6,099.89/-€1,118.19`; Python reports
`€10,511.63/€12,201.33/€5,939.95/-€1,653.13`. The separately rerun overlay-on
ORE values are `€5,913.41/€15,321.64/€7,347.47/-€946.17`, so overlay does not
close the XVA differences. The earlier collateral convention correction is
retained: the margin call uses raw default-date NPV per ORE source even though
that increases the Python CVA residual. No report tolerance or acceptance gate
was weakened.

The normal CLI's prior single-trade swap XVA branch fell through to a
reference-report snapshot and could not run without ORE output. It now routes a
one-trade swap portfolio through the native input-only portfolio runtime. The
end-to-end regression confirms the runtime completes with one trade, reports
`ore_output_artifacts_used_by_runtime=false`, and creates no ORE output tree.

**Remaining blocker:** A temporary build at the exact Engine revision was
compiled in an isolated worktree and instrumented the native trade calculator
for the paired dates and paths. At the first paired closeout (Feb 19 valuation,
Mar 4 closeout, path 0), ORE reports USD fixed/floating leg NPVs of
`+$8,223,380/-$6,422,990`; the Python model reports approximately
`+$8,230,167/-$6,342,310` for the corresponding date/path. The fixed-leg
difference is small relative to the roughly `$80.7k` floating-leg difference.
The first trace compared the wrong Python array position: array index 4 is the
Jan 22, 2017–Apr 24, 2017 coupon, while ORE flow index 4 is the Apr 22–Jul 22,
2016 coupon. That earlier 12.3 bp coupon-forward comparison is invalid and is
retracted. The date-matched Python coupon is array index 1. Its deterministic
forward from the raw-quote ORE-style bootstrap is `0.0074943368`, matching
ORE's independently reported projected coupon `0.0074943368`; schedule dates,
index accrual (`0.2527777778`) and fixing date (Apr 20) also agree. This rules
out the static USD3M curve mapping/bootstrap as the cause for this coupon.

The paired scenario forward still differs. Comparing the actual Apr 22–Jul 22
coupon rate from native trade instrumentation with Python's date-matched
conditional forward gives:

| Valuation → closeout/grid date | Sample 0 difference | Sample 1 difference | Sample 127 difference |
| --- | ---: | ---: | ---: |
| Feb 19 default mark | +6.77 bp | +6.74 bp | +6.84 bp |
| Feb 19 → Mar 4 closeout | +7.96 bp | +7.55 bp | +7.84 bp |
| Mar 4 → Mar 18 closeout | +7.16 bp | +6.82 bp | +6.78 bp |
| Apr 1 → Apr 15 closeout | +0.98 bp | +0.86 bp | +1.44 bp |

The same sample IDs show closely corresponding rate variation at these dates,
with an almost constant level shift on the first three pairs. This is evidence
against a simple path permutation for those sampled paths, but three IDs do
not prove coordinate equivalence across the full path set. ORE's aggregation
scenario-data exporter stores `IndexFixing` as `index->fixing(adjust(d))` at
the current grid date; it does not export the LGM factor state or the forward
curve state for the future coupon. Therefore it cannot settle whether the
level shift comes from factor-state construction, calibration/model dynamics,
or conditional-forward reconstruction. No calibration or mark was adjusted
to fit the cube.

The native trace also confirms that at Mar 4 sticky closeout ORE retains the
Feb 19 evaluation date, uses the Mar 4 scenario, and leaves the Apr 20 fixing
projected. At Apr 29 closeout it retains Apr 15 as evaluation date. Thus the
sticky fixing-manager convention is reproduced by the native diagnostic, but
it does not account for the first two residuals, which occur before any reset
crosses the MPOR. The state and scenario-node comparison requested here has
since been completed; the cause and remaining node-level residual are recorded
in the following sections. Keep acceptance closed until paired trade-level
exposure/XVA comparisons pass.

## Sticky-date fixing convention trace (local Engine source revision)

This bounded source check used the existing independent 128-path Swap_3
baselines above; it did not alter or rebuild the Engine checkout. In the local
`OREAnalytics/orea/engine/valuationengine.cpp`, `populateCube()` executes
`preUpdate()`, updates the evaluation date only for value dates or non-sticky
marks, applies the scenario, then calls `postUpdate(d, !isStickyDate || isValueDate)`.
`ScenarioSimMarket::postUpdate()` refreshes scenario-backed curves before it
calls `FixingManager::update()`. Therefore the closeout mark in sticky-date
mode receives the closeout scenario while the evaluation date and fixing
manager remain at the associated default date; a fixing between default and
closeout is not recorded as historical by ORE at that closeout mark.

The Python path differs for a closeout mark: it obtains the mark from
`vals[obs_closeout_idx]`; `compute_realized_float_coupons()` evaluates coupon
resets along the simulated path, and the path pricer treats a fixing whose time
has passed at the closeout time as realized. Its separate
`sticky_closeout_npv_paths` candidate instead values at the default time with
the closeout state substituted.

The raw-input Python schedule and ORE's fresh `flows.csv` agree on the first
floating coupon and its first projected successor. The first coupon reset was
2016-01-20 at `0.006213`, present in the copied fixing file; accrual is
`0.2527777778`. Its local USD amount/PV is `-78,525.4167/-78,385.1248` in
Python versus `-78,525.4167/-78,385.1086` in ORE; discount factors are
`0.9982134212/0.9982132150`, FX is `0.8831293157` in both, and base EUR PV is
`-69,224.2016/-69,224.1874`. The next coupon resets 2016-04-20 and is
projected at `0.007494336834` in Python versus `0.0074943368` in ORE. Its
accrual is again `0.2527777778`; local amount/PV is
`-94,720.0905/-94,323.6477` versus `-94,720.0905/-94,323.6963`; discount
factors are `0.9958145859/0.9958150984`; base EUR PV is
`-83,299.9785/-83,300.0214`. The Python and ORE t0 base portfolio NPVs differ
by about `€1.02`. These deterministic schedule, fixing, forward, discount and
currency-conversion components are too close to explain the first pair's
roughly `€75k` pathwise closeout offset.

The first two paired observations do not cross the Apr 20 reset during their
2W MPORs: Feb 19 -> Mar 4, then Mar 4 -> Mar 18. Python-minus-ORE pathwise
bias/RMSE is respectively `+€75,543/€75,729` and `+€74,346/€74,538` for
closeout marks. Thus the sticky fixing-manager convention does not explain
those first two residuals. It becomes relevant at the Apr 15 -> Apr 29 pair,
which crosses the Apr 20 reset: the direct Python closeout path has
`-€82,164` bias and `€84,115` RMSE, while the default-time valuation with
closeout-state substitution has `+€79,403` bias and `€79,611` RMSE. That
large change supports the source-derived fixing difference as a contributor
to the reset-crossing pair, but neither Python candidate is close enough to
ORE to select as a fix. No mark or collateral behavior was changed.

**Proven:** ORE's sticky closeout does not advance the evaluation date or
fixing manager; the Python direct closeout path can realize reset dates crossed
by MPOR; the schedule and first two coupon inputs above match closely.
**Unresolved:** The first two closeout offsets precede any new reset and remain
material. The isolated native state-level export now exposes the USD model
state, simulated index nodes and coupon forward, and Python reproduces most of
the node-interpolated coupon forward. Python and native node DFs still differ
slightly; for Feb 19 sample 0 the 3M/6M residuals are about `7.0e-5` and
`5.0e-5`. The next diagnostic should compare the raw-input USD3M term
structure, curve day counter and model-forward binding at those node dates.
Keep acceptance closed until the remaining paired trade exposure and XVA
differences are resolved.

## Scenario index-curve reconstruction in Python

The isolated native diagnostic completed the next comparison at the model
state and simulated-curve levels. For the same selected paths, the native USD
LGM state matches Python's simulated `x` state to the shown precision. The
native `ModelImpliedYtsFwdFwdCorrected` curve evaluated directly at the coupon
dates also matches Python's direct conditional-bond forward. ORE's trade
fixing is different because `CrossAssetModelScenarioGenerator` samples the
index curve at configured tenors and `ScenarioSimMarket` rebuilds that curve
using the configured `LogLinear` interpolation. On Feb 19, sample 0, the
configured nodes are DF `0.997966811729779` at 3M and
`0.995884087866127` at 6M. Log-linear reconstruction at the Apr 22–Jul 22
coupon dates gives a forward of `0.00817330122`, matching ORE's live coupon
fixing `0.00817330`; the direct model-implied off-grid forward is
`0.00749659475`. This establishes off-grid simulated-curve interpolation as
one cause of the scenario mark mismatch; it does not establish full exposure
or XVA parity.

The Torch swap pricer now evaluates floating-period start/end discount factors
from the configured scenario tenor nodes and log-linearly interpolates in log
discount space. It computes the node curve once for all live floating coupon
dates at each valuation time. Without tenor metadata it retains the prior
direct conditional-bond path. A focused regression verifies off-grid node
interpolation against the explicit node curve and distinguishes it from direct
off-grid bond valuation.

Fresh input-only run (128 paths, seed 42, `ore_sobol_bridge`) used the ordinary
CLI with `--engine python`; its output root was outside the case directory and
the case's configured ORE output directory remained absent:

```bash
PYTHONPATH=src python -m pythonore.workflows.ore_snapshot_cli \
  /path/to/input-only/Examples/ExposureWithCollateral/Input/ore.xml \
  --xva --engine python --paths 128 --seed 42 \
  --rng ore_sobol_bridge --lgm-param-source python \
  --output-root /tmp/pythonore-swap3-node-interp-out
```

Against the separately executed fresh native 128-path baseline, output schemas
and all 291 exposure dates match. Netting-set maximum absolute date-wise EPE
and ENE differences are `€169,335` and `€87,404`; the first-date differences
on Feb 19 are `+€38,786` EPE and `-€35,384` ENE. Maximum absolute trade
Swap_3 EPE difference is `€300,904`. Aggregate CVA/DVA/FBA/FCA are
`€10,511.63/€12,201.33/€5,939.95/-€1,653.13` in Python versus
`€5,913.41/€15,321.64/€7,347.47/-€946.17` in ORE. These residuals remain
material; active-CSA XVA acceptance stays closed. Next isolate default versus
closeout mark and collateral-date aggregation after confirming the reconstructed
coupon forward from the Python runtime at the same selected sample IDs.
However, the first profile metrics above came from the scalar Torch pricing
kernel and are superseded by this follow-up: the ordinary runtime uses the
vectorized path kernel. That path now applies the same scenario-node
interpolation in one batched calculation per valuation grid (and retains exact
initial-curve treatment at t0). Its fresh rerun used the same input-only case,
seed and separate native baseline. Schemas and 291 exposure dates still match;
maximum netting-set EPE/ENE differences are `€169,018`/`€87,591`, with Feb 19
differences `+€36,900` EPE and `-€36,405` ENE. Maximum Swap_3 trade EPE
difference is `€301,311`. Aggregate XVA is Python/ORE CVA
`€10,500.06/€5,913.41`, DVA `€12,170.19/€15,321.64`, FBA
`€5,924.59/€7,347.47`, and FCA `-€1,651.28/-€946.17`. Node reconstruction
therefore fixes a proved implementation gap but does not materially close this
case's exposure/XVA residual; it remains diagnostic-only.

The runtime node tenors are date-specific: each configured `Period` is advanced
from every valuation date, then mapped to the simulation clock. On Feb 19,
sample 0, Python's node DFs are `0.998036533943765` and `0.995934384700772`;
the same native nodes are `0.997966811729779` and `0.995884087866127`. Python's
reconstructed Apr 22–Jul 22 forward is now `0.008143602047`, versus native
`0.008173301222` (about `0.30 bp` residual), while direct off-grid valuation
was `0.007496594750` (about `6.77 bp` residual). Thus node interpolation
removes most of that specific coupon-forward error. The remaining node DF
level gap and large trade/netting exposure residuals show that node
interpolation is a necessary correction, not the complete exposure fix.

The `6.77 bp` and `0.30 bp` coupon differences above are historical values
from before the time-to-date inversion below. They are superseded by the fresh
`0.019 bp` residual measured after correcting the Actual/Actual calendar map.

### Exposure report mark selection

ORE's `ExposureCalculator` reports trade EPE/ENE/PFE from default-date cube
marks unless `exposureProfilesUseCloseOutValues` is enabled. For NoLag netting
sets, ORE uses closeout marks when the CSA is active (or when that flag is
enabled). The Python report writer now selects each profile's valuation or
closeout series using those rules. A regression checks both the trade and
active-CSA netting rows. In the fresh active-CSA report, the Feb 19 trade EPE
is now the default mark distribution (`€1,627,107` versus ORE `€1,680,189`);
the netting-set row remains a closeout exposure (`€332,994` versus ORE
`€293,825`). This fixes which metric is written, but the remaining numeric
gaps still fail exposure and XVA acceptance.

## Raw quote curve fit and no-CSA follow-up

The previous node-level comparison used the generic market-overlay curve. A
fresh isolated native diagnostic showed that the Python state itself matched,
but the Python underlying USD-LIBOR-3M curve did not: strict input-only mode
was not selecting the configured ORE helper bootstrap unless the optional
`python.curve_fit_mode=ore_fit` flag was explicitly supplied. Strict mode now
defaults to the configured quote fit and fails if that fit cannot be built.
On a clean copy containing only XML, market quotes and conventions (with no
ORE output directory), the regression confirms `ore_quote_fit` provenance and
the native USD curve DF at Feb 19, 2016 of `0.999756559798094` within
`2e-10`. At Feb 19, sample 0, Python and native USD3M node DFs now agree to
the printed precision (3M `0.997724126365661`, 6M `0.995642614421387`), and
the node-interpolated coupon forward is `0.00817327698` in Python versus
`0.00817330122` in native ORE (about `0.0000024 bp`).

This correction does not establish XVA parity. The fresh active-CSA CLI still
has material residuals: CVA Python/ORE `€10,500.09/€5,913.41`, DVA
`€12,170.21/€15,321.64`, FBA `€5,924.60/€7,347.47`, FCA
`-€1,651.28/-€946.17`; exposure profiles also retain large date-wise and
trade-level differences. Production acceptance remains gated.

A separate raw-input ORE run with ActiveCSAFlag=false and StickyDate 2W MPOR
completed at 128 paths. This uncovered two independent parser gaps: composite
periods (`1Y3M`, `1Y6M`) in the Sobol process grid, and explicit period lists
in the exposure reporting grid. Both are now parsed from XML. The fresh Python
CLI then completed input-only with a 53-point process grid and 27 reporting
dates, matching the independent native date set exactly; report schemas also
match. The paired no-CSA profile still has maximum date-wise EPE/ENE errors of
`€95,405.75`/`€86,805.31` (first-date EPE error `-€53,845.12`). Python/ORE
netting-set CVA is `€62,276.61/€62,827.95`, DVA
`€79,480.39/€81,085.47`, FBA `€38,886.11/€39,178.13`, and FCA
`-€9,982.52/-€10,056.66`. The exposure gap persists without active
collateral, so it is not explained by CSA balance/netting aggregation alone;
the remaining cause is in scenario valuation/closeout marks and/or XVA
integration. The case remains diagnostic-only and production acceptance stays
closed.

The standalone NPV evidence narrows the next diagnostic. Native ORE pricing
reports `Swap_3 NPV(Base)=€1,682,932.84`; Python standalone PV is
`€1,682,933.86`, within about `€1.02`. Yet native ORE XVA t0 EPE is
`€1,629,089.38`, while Python t0 EPE is `€1,682,934.50`. Thus the native
simulation cube's t0 mark differs from standalone pricing by about `€53,843`.
With no active CSA, this points next to simulation-cube valuation conventions
and market state (including native `cubeNpvOverlay` behavior), before any
collateral changes.

As a separate native control, setting `cubeNpvOverlay=Y` on the simulation
analytic (not in `simulation.xml`) changes ORE t0 EPE to `€1,682,932.88`, in
line with its standalone `NPV(Base)`; the default no-overlay t0 EPE remains
`€1,629,089.38`. Running Python with the same analytic flag gives t0 EPE
`€1,682,933.86`. The overlay is therefore a demonstrated configuration
semantic, but it does not eliminate later-date differences: against fresh ORE
with overlay enabled, max EPE/ENE differences are `€105,266.59`/`€103,298.37`.
XVA is Python/ORE-with-overlay CVA `€62,276.61/€64,922.41`, DVA
`€79,480.39/€79,000.65`, FBA `€38,886.11/€38,174.99`, FCA
`-€9,982.52/-€10,377.74`. Keep the distinction between default ORE and
overlay-enabled ORE explicit; neither comparison currently meets the complete
exposure/XVA acceptance criteria.

### Sticky closeout mark decomposition (no active CSA, overlay on)

Using the isolated native diagnostic binary, a fresh 128-path ORE run, and a
separate input-only Python CLI run (seed 42, `ore_sobol_bridge`), I compared
Swap_3 at the paired Feb 19 valuation / Mar 4 closeout state for samples 0, 1,
and 127. ORE leaves the sticky evaluation date at Feb 19 while applying the
Mar 4 scenario. Python's ordinary conditional closeout marks remain the better
of the two Python methods tested; the additional frozen-date reprice candidate
was removed because it worsened the aggregate profile.

At sample 0, the native closeout NPV is USD `1,800,391.90`, with fixed and
floating legs `USD 8,223,378.81` and `USD -6,422,986.91`. The Python paired
scenario-date mark is USD `1,824,089.00`, with legs `USD 8,229,606.00` and
`USD -6,405,517.00`. The USD-to-EUR scenario conversion is `0.88109893` in
Python versus `0.88195679` in ORE. Samples 1 and 127 show the same FX level
offset: Python `0.88467905` vs ORE `0.88554053`, and Python `0.93469656` vs
ORE `0.93560605`.

For the first future USD-LIBOR-3M coupon (fixing Apr 20, accrual Apr 22 to Jul
22), Python's reconstructed scenario forward is `0.00822538195` at sample 0;
ORE's applied simulation-market curve gives `0.00829395598`. The Python
scenario index DFs are `0.99888813496 / 0.99681556225`, versus ORE applied
DFs `0.99853894000 / 0.99644985521`. The July 22 discount DF is
`0.99646615982` in Python versus `0.99603821886` in ORE. The forward difference
is `-0.69 bp`; Python's discount DF is about `4.28 bp` higher. These market
and FX level gaps explain why standalone t0 parity and similar rate states do
not imply closeout-mark parity. We have not yet proven the exact cause in the
scenario curve construction or FX state mapping, so no fit to the cube/report
was applied.

The Torch runtime now uses the configured scenario tenor curve for payment
discount factors as well as floating forwards, with log-linear interpolation
between the generated nodes. The focused regression checks that the swap
pricer uses those discount nodes. The ordinary raw-input CLI still completes;
the configured ORE output directory remains absent. On the fresh 128-path
overlay-on comparison, schemas and 27 dates match. Python/ORE XVA is CVA
`€62,267.62/€64,922.41`, DVA `€79,479.37/€79,000.65`, FBA
`€38,885.60/€38,174.99`, FCA `-€9,981.07/-€10,377.74`. Maximum netting
EPE/ENE differences are `€105,474.40`/`€103,253.25`. This scoped correction
does not close acceptance; the case remains diagnostic-only. Next isolate the
applied USD curve node construction and the roughly 9.7 bp USD-to-EUR path spot
offset independently, then repeat the paired closeout comparison.

### Default-to-closeout curve and FX isolation

The same instrumented native build was used for fresh 128-path no-CSA and
active-CSA runs (seed 42, overlay enabled), each compared to Python from its
own raw-input copy. At the default Feb 19 state, Python's July payment DF is
`0.99614101648` vs native `0.99614139694`, and its first future coupon forward
is `0.00816994905` vs native `0.00817330122`. At the Mar 4 closeout state,
Python's payment DF is `0.99646615982` vs native `0.99603821886`, while the
forward is `0.00822559837` vs `0.00829395598`. The default curve is therefore
close at these dates; the closeout conditional discount curve is not.

At sample 0, the USD mark difference at closeout is `+$23,697`. Holding the
native FX rate fixed, that mark gap contributes about `+€20,900` to the
converted value. Holding the native USD mark fixed, Python's FX rate
`0.88109893` vs native `0.88195679` contributes about `-€1,544` (plus a
`-€20` interaction). The combined pre-numeraire difference is about
`+€19,335`. This separates the FX conversion effect from the larger USD
discounting/floating-mark gap; it does not attribute aggregate CVA linearly.

An instrumented runtime trace identified why two pricing-context calls appear
for this trade. The ordinary call prices the main simulated paths. Only when
`python.store_npv_cube_paths` is enabled with StickyDate MPOR, the caller at
`runtime_impl.py:1702-1737` creates a diagnostic candidate: it copies the
closeout scenario state into the corresponding observation row, including the
shared FX `x`, `s` and `log_s` arrays, and reprices the trade to record
`sticky_closeout_npv_paths`. This call is not used by ordinary XVA aggregation.
Its row retains the observation date label while containing the later
closeout state by design; it is not a second production simulation starting at
a shifted spot. The ordinary FX path remains aligned to the process grid.

For sample 0, the diagnostic candidate at the Feb 19 valuation row with the
Mar 4 state gives USD `1,834,064.00` (fixed `8,227,794.50`, floating
`-6,393,730.50`). The native Mar 4 sticky mark, valued with Feb 19 retained as
the evaluation date, is USD `1,800,391.90` (fixed `8,223,378.81`, floating
`-6,422,986.91`). The candidate's total is USD `33,672` higher; both legs
contribute, chiefly the floating leg. The ordinary Python Mar 4 process-row
mark is USD `1,824,089.00`. This confirms the candidate is a distinct
valuation-date reprice diagnostic and does not resolve the native/Python
scenario-mark difference. No production path shift or empirical adjustment
was made; the exact conditional curve construction and FX level residual
remain unresolved, and XVA acceptance remains closed.

The fresh active-CSA raw-input run also completes with the configured ORE
output path absent, and its schemas and 27 exposure dates match the independent
native baseline. Python/ORE XVA is CVA `€10,438.11/€5,304.69`, DVA
`€11,032.70/€13,787.30`, FBA `€5,424.89/€6,689.55`, and FCA
`-€1,663.15/-€856.47`; max EPE/ENE differences are `€154,346.63`/`€69,709.33`.
For no CSA, the same fresh run gives CVA `€62,267.62/€64,922.41`, DVA
`€79,479.37/€79,000.65`, FBA `€38,885.60/€38,174.99`, and FCA
`-€9,981.07/-€10,377.74`; max EPE/ENE differences are
`€105,474.40`/`€103,253.25`. Thus the market/FX mark issue is present in the
no-CSA control, while the active-CSA aggregation adds a separate, larger CVA
residual. Both cases remain diagnostic-only. The second pricing-context
question is resolved: it is the opt-in sticky-closeout candidate described
above, not a shifted production path.

### Matched active-CSA FX drift and curve-node trace

Both engines were rerun from separate fresh copies of the active case's raw
`Input` tree with 128 paths, seed 42 and Sobol Brownian bridge. Python used its
ordinary `ore.xml` CLI entry point and had no configured output directory
available as input. The native comparison came from a separate fresh ORE run
and a diagnostic build. No ORE output artifact was exposed to Python.

The earlier node table in this section was invalid: the temporary Python
tracer passed relative tenor offsets to an API that expects absolute maturity
times. Correcting the diagnostic arguments shows the USD discount and USD3M
forward conditional DFs agree closely at the requested nodes (typically within
about `5e-7` in the sampled dates and tenors). Paired rate states also agree to
about `5e-6`. The prior node-bias conclusion is withdrawn; it was a diagnostic
indexing error, not a product-runtime finding.

The FX spot still had a nearly path-independent relative bias: Python/native
was about `0.999527` at Feb 19 and `0.999026` at Mar 4. Source tracing found the
first divergence in Python's deterministic FX drift. The runtime adapts model
times to calendar-backed curves by snapping each query to a date. Its original
finite-difference interval was `1e-4` years, so both endpoints often snapped to
the same date and produced zero domestic and foreign forwards. ORE evaluates
nonzero instantaneous forwards at those times. The FX drift now uses a
one-day-scale central interval (`1/365.25` years), which resolves the snapped
curve slope without fitting to ORE outputs.

At the Feb 19 path-0 state, the native drift's domestic/foreign forwards were
`-0.00137083` and `0.00847740`; Python's old interval returned zero for both.
With the new interval, Python gives `-0.00134539` and `0.00848223`. At Mar 4,
the corresponding native values were `-0.00243836` and `0.00847740`; Python
gives `-0.00236881` and `0.00848223`. On sampled FX spots (paths 0, 1 and 127),
the relative spot residual improves from about `-4.7 bp` to `-0.3 bp` at Feb
19 and from `-9.7 bp` to `-0.7 bp` at Mar 4. The remaining drift difference
and broader exposure residual are still material; active-CSA XVA acceptance
remains gated.

The 128-path fresh input-only Python run reports CVA/DVA/FBA/FCA of
`€11,471/€13,018/€6,329/-€1,800`, versus fresh native ORE's
`€5,913/€15,322/€7,347/-€946`. The FX path improvement therefore does not
establish XVA parity. The active-CSA case remains diagnostic-only pending
further reconciliation of scenario marks and collateral exposure.

### Active-CSA depth and collateral reconciliation (4 Dec 2026)

This is a fresh, isolated 128-path run of the single-`Swap_3`, active-CSA
2W-sticky-MPOR case, seed 42, Sobol bridge. Python received only 48 copied raw
input files (`Examples/Input` and `Examples/ExposureWithCollateral/Input`);
its output root was separate, and `ore_output_artifacts_used_by_runtime` is
`false`. Native `rawcube.csv`, `netcube.csv` and reports were read only by this
offline comparator.

ORE source `orea/cube/overlaynpvcube.cpp` defines the depth-0 overlay as the
pricing NPV minus the unoverlaid cube's t0 value; depth 1 is unchanged. In this
case the independent pricing NPV is `€1,682,932.84`, the unoverlaid native
depth-0 t0 mark is `€1,629,089.38`, and the resulting correction is
`€53,843.46`. Native depth-0 marks at Feb 19 are `€53,843.46` above the
separate no-overlay run. Python's overlay on/off runs differ by less than
`€1` in the Feb 19 default mark and CVA, so Python currently lacks the native
unoverlaid t0 cube basis needed to reproduce this source-defined correction.
The cause is now localized to default depth-0 initialization; no native output
was used to adjust Python runtime values.

Until the CSA account closes, native mean depth-0 marks equal the reported
ExpectedCollateral to within half a cent through Oct 18, 2024; on Nov 15, after
the Nov 1 trade maturity, the difference is `€2.85`. The native ExpectedCollateral
report is zero from Nov 29 even though rawcube depth 0 still contains the
`€53,843.46` overlay. Netcube and exposure are zero then. This is why rawcube
depth 0 is a valid collateral proxy only while the account remains open.
Before closure, native depth-1 minus depth-0 tracks netcube closely (Feb 19
pathwise RMSE `€210`), with the small residual reflecting carry/numeraire
handling.

Python had also kept this account open too long because it took the later
`product.maturity_years` value (`9.53046`) over actual scheduled payments
ending at `8.73770` (ORE maturity Nov 1, 2024). The runtime now uses scheduled
cashflow maturity when payment dates exist, and uses product maturity only as
a fallback when they do not. A clean-input rerun now zeros collateral and
exposure on Nov 29, matching ORE's account closure; regression coverage checks
that stale product-maturity metadata cannot override a live payment schedule.

The remaining CVA residual is quantified without promoting native data into
runtime. Python's fresh input-only CVA is `€7,142.16` versus native `€5,913.41`
(gap `€1,228.75`). Recomputing Python exposures offline with native depth-0
collateral marks reduces Python CVA to `€6,108.47`, explaining `€1,033.70`
(84%) of the gap. At Feb 19, Python EPE/ENE move from
`€320,148.76/€333,788.47` to `€293,150.67/€360,659.26`; native is
`€293,825.35/€361,273.96`. Reweighting native EPE with Python's credit curve
gives CVA `€5,907.93`, only `€5.48` from ORE's report. The remaining
`€195.06` after collateral replacement therefore comes mainly from later
paired closeout marks: their RMSE reaches `€153,022` on Apr 15, 2016 and is
larger at some later dates. The default depth-0 overlay/collateral difference
explains most of the `€1,228.75` CVA gap; the later closeout valuation residual
remains unresolved, so active-CSA XVA stays diagnostic-only.

The per-path no-overlay comparison narrows the first mismatch further. At t0,
the independent Python cube mark is `€1,682,934.50`, within `€1.66` of the
pricing report NPV, while the native no-overlay simulation cube mark is
`€1,629,089.38`. On the first future observation (Feb 19), Python and native
no-overlay default marks instead agree closely across 128 paired paths:
mean bias `-€24.78`, RMSE `€1,413`, maximum absolute residual `€4,485`. Mar 4
RMSE is `€2,083`, and Apr 15 RMSE is `€3,420`. Later default marks also diverge
(Jan 2018 RMSE `€16,898`; Oct 2020 RMSE `€31,763`, maximum residual
`€120,382`), so a t0-only adjustment will not settle all later path errors.
The native overlay adds exactly `€53,843.4645`–`€53,843.4646` to every
depth-zero cell in this case; Python's overlay-on and overlay-off outputs
differ by less than `€1` at the first observation. Thus the measured CVA
benefit from substituting native default collateral is the t0 overlay basis
carried through the active margin path, not a broad error in the first-date
Python scenario valuation.

ORE source locates the convention: `XvaAnalyticImpl::setUpConfigurations()`
sets a distinct exposure simulation market; `ValuationEngine::buildCube()`
calls `calculateT0()` on that market; `NPVCalculator::npv()` writes instrument
NPV times the simulation-market FX rate divided by its numeraire. The overlay
then adds the independently priced NPV minus that simulation cube t0 value to
depth zero only. Python's current t0 path starts from its independent pricing
value, so it cannot produce ORE's `€1,629,089.38` anchor from the existing
input-only path. The isolated native diagnostic binary does not log t0
instrument/curve internals, and no additional native build or runtime
output-dependent adjustment was made in this pass. The next diagnostic needs
to expose the t0 simulation-market USD discount/forward curves, FX conversion,
numeraire and the two swap leg NPVs, then reproduce that configuration from
raw inputs in Python before considering a correction.

## USD3M simulation-market tenor-grid correction (2026-12-04)

The preceding t0 conclusion is superseded by a source-level comparison of the
pricing and exposure markets. ORE's `ScenarioSimMarket` starts from the raw
configured index curve, samples its discount factors at the tenor dates in
`simulation.xml`, then rebuilds an `InterpolatedDiscountCurve2` using the
configured interpolation and extrapolation. Python now keeps this raw-input
simulation index curve separate from the original fitted pricing curve. It
uses the simulation representation for exposure-path values and retains the
original curve for the standalone t0 valuation and overlay anchor.

On the USD-LIBOR-3M coupon from 2016-04-22 to 2016-07-22, both engines use the
same as-of date, Actual/360 index accrual, London fixing calendar, two fixing
days, and USD discount factors. The independent ORE market probe measured:

| Context | Forecast | Forward DF at 2016-04-22 | Forward DF at 2016-07-22 |
| --- | ---: | ---: | ---: |
| Pricing market | 0.749433683% | 0.998171627070 | 0.996284264356 |
| Simulation market | 0.798725197% | 0.998290012721 | 0.996278526573 |

The simulation curve generated from raw quotes reproduces those values to
`1e-12`; the pricing curve remains unchanged. Fresh 128-path runs used seed 42
and Sobol bridge, with Python input-only runtime and a separate native ORE
baseline. Python's runtime summary reports `ore_output_artifacts_used=false`.

With cube NPV overlay enabled, standalone NPV is `€1,682,933.86` in Python and
`€1,682,932.84` in ORE, a `€1.02` difference. Time-zero exposure is
`€1,682,933.86` versus `€1,682,932.88`. Aggregate XVA is:

| Metric | Python | ORE | Difference |
| --- | ---: | ---: | ---: |
| CVA | €6,029.73 | €5,913.41 | +€116.32 (1.97%) |
| DVA | €15,853.44 | €15,321.64 | +€531.80 |
| FBA | €7,702.73 | €7,347.47 | +€355.26 |
| FCA | -€962.92 | -€946.17 | -€16.75 |

With cube NPV overlay disabled, the unoverlaid simulation t0 is `€1,629,122.78`
in Python versus `€1,629,089.38` in ORE, a `€33.40` difference; standalone
pricing remains on the original curve. In this run CVA differs by `€149.16`
(2.13%), DVA by `€604.30`, FBA by `€372.64`, and FCA by `-€21.79`.

The paired active-CSA closeout comparison still has residuals: on Feb 19 the
128-path RMSE is `€2,396` (bias `-€1,187`), growing to a maximum date RMSE of
`€307,293` on Oct 18, 2024. Netting exposure maximum absolute residuals are
EPE `€129,470`, ENE `€100,641`, PFE `€448,108`, and ExpectedCollateral
`€50,572` in the no-overlay run. This is a material improvement to the t0
simulation mark, but active-CSA XVA and later exposure parity remain diagnostic
and the file-level acceptance gate remains closed.

Regression command:

```bash
/path/to/project-python -m pytest -q \
  tests/test_xva_marginal_allocation.py \
  tests/test_runtime_cube_npv_overlay.py \
  tests/test_lgm_torch.py tests/test_lgm_fx_hybrid.py \
  tests/test_lgm_fx_hybrid_torch.py \
  tests/test_raw_quote_funding_curve_fit.py \
  tests/test_runtime_native_workflow.py::test_model_time_to_date_uses_actual_actual_leap_year_clock \
  tests/test_runtime_native_workflow.py::test_native_runtime_fva_with_mpor_uses_closeout_exposure_after_csa_thresholds \
  tests/test_runtime_native_workflow.py::test_zero_threshold_csa_uses_sticky_mpor_closeout_not_same_day_valuation \
  tests/test_runtime_native_workflow.py::test_cross_currency_csa_threshold_is_converted_to_reporting_currency
```

All 62 tests passed in 15.29 seconds.

### Active-CSA paired leg-trace follow-up (4 Dec 2026)

A fresh ORE run used the same generated four-trade input-only fixture as the
128-path Python diagnostic, then emitted sample-0 trade and future coupon
details for all 26 sticky closeout dates. The diagnostic queried only live
cashflows; evaluating expired floating coupons would request unavailable
historical fixings and invalidate the native run. With that guard, the
instrumented ORE run completed without trade valuation errors. Its 26,628
`rawcube.csv` rows match the separate native baseline row-for-row, including
values (maximum absolute difference `€0`). This confirms that the trace itself
does not change the native comparison.

The paired sample-0 normalized trade marks show the same growing level residual
as the 128-path statistics. The table gives the first closeout observation and
the largest absolute sample-0 difference across the dates:

| Trade | First observation: ORE / Python / gap | Largest sample-0 gap: date / ORE / Python / gap |
| --- | --- | --- |
| Swap_1 | 2016-02-19: `-€1,689,995` / `-€1,691,784` / `+€1,788` | 2022-02-07: `€1,515,255` / `€1,432,062` / `+€83,193` |
| Swap_2 | 2016-02-19: `€1,282,963` / `€1,284,437` / `-€1,474` | 2025-02-05: `-€627,012` / `-€553,691` / `-€73,320` |
| Swap_3 | 2016-02-19: `€1,588,066` / `€1,586,813` / `+€1,252` | 2017-02-06: `€880,279` / `€832,009` / `+€48,270` |

The offline Python coupon trace now records the same sample-0 coupon arrays.
It aligns schedules by trade, observation, closeout, leg, payment date and
accrual period rather than using Python's filtered flow index. It uses exact
simulation observation dates and resolves native closeout dates from the
separate ORE trace. The trace wrapper changes no pricing code and does not
make native artifacts available to the Python process.

For both active CSA and inactive CSA, the fresh native baseline matched the
Python coupon trace on 2,018 coupon/date rows; 1,352 Python coupon rows remain
unmatched by the offline date keys and are excluded from residual statistics.
On matched rows, fixed coupon amounts agree within `5.1e-9` currency units.
Floating coupon amount RMSEs are `€14,906` for Swap_1, `€9,915` for Swap_2,
and `$12,111` for Swap_3. The maximum absolute discount-factor gaps by trade
are `0.003253`, `0.002493`, and `0.001562`; the largest normalized coupon PV
gap is `€58,343` on Swap_1. This separates the issue: static fixed coupon
amounts and date/leg mapping now check out, while simulated discount factors
and floating amounts remain materially different. No source-supported cause
for those remaining pathwise market-state differences was established, so no
pricing adjustment was made.

The date-level trace did reveal one concrete fixing-calendar defect. For the
USD-LIBOR-3M coupon accrued from 23 Apr 2019, the Python UK-calendar helper
previously returned 19 Apr, while native ORE returned 17 Apr because Good
Friday and Easter Monday are UK holidays. Python's business-day logic now
follows QuantLib's UK calendar holiday rules for this date, and all 2,018
matched rows have equal fixing dates. The monthly exposure grid has no date
between the old and corrected fixing dates, so this fix does not change the
measured coupon amounts or XVA for this fixture.

The paired Python coupon arrays are identical with active CSA and no CSA
(maximum difference zero for amount, discount factor, FX, numeraire and
normalized PV). The residual therefore originates in valuation-state
construction, before collateral aggregation; active-CSA parity remains
diagnostic-only and the acceptance gate stays closed.

### Default-backend control for the coupon trace (4 Dec 2026)

The coupon-level trace above was run from an isolated copy whose `ore.xml`
explicitly set `python.torch_device=numpy`. It therefore measures the NumPy
fallback and must not be treated as a coupon trace of the ordinary CLI backend.
The unmodified raw-input case selects `torch (mps)` on this host. The NumPy
trace's direct conditional-bond coupons (including the large GBP-LIBOR-6M
forward differences) are not evidence that the default Torch path has the same
coupon inputs. Active/no-CSA equality in that trace only establishes that the
NumPy diagnostic inputs were unchanged by CSA aggregation.

To check the actual default path, I copied only the case's `Input` trees into
a new directory with no ORE output files, then ran the normal Python CLI to a
separate output root (128 paths, seed 42, Sobol bridge). The runtime selected
Torch/MPS and completed without reading ORE artifacts. Against the separately
instrumented fresh ORE sample-0 trade marks, all 26 future sticky-MPOR dates
for Swap_1 aligned. Default-Torch Python minus ORE normalized-mark bias is
`-€19,996`, RMSE is `€30,842`, and maximum absolute residual is `€83,193`
(2022-02-07). The first-date residual is `-€1,788`. This confirms a material
later-date mark difference on the default backend, but the NumPy coupon trace
does not locate its source.

**Next diagnostic:** extend the offline trace to capture the vectorized Torch
floating-forward and discount arrays for the same trade/date/path keys, then
compare those components with the native applied simulated-curve nodes and
fixing inputs. Keep the existing ORE acceptance gate closed until that
backend-matched trace explains the residual and fresh active/no-CSA XVA runs
confirm a source-grounded correction. The previously measured 20 broad-suite
failures reproduce on base `abd3e3e5a`; they are baseline failures, not evidence
from this coupon discrepancy.

### Three-engine swap pricing follow-up (4 Dec 2026)

A fresh ten-case manifest compared raw-input PythonORE CLI results with
separately executed fresh native ORE and Ingot runs. Python received only each
fixture's `Input` tree; each engine wrote to a separate output directory. The
Python pass now accepts six cases for NPV and cashflow output: the minimal EUR
swap, EUR OIS bootstrap swap, 2Y and 10Y payer swaps, and 5Y and 30Y receiver
swaps. Across the six cases, all 261 cashflow rows match schedule keys and
amounts, have zero sign mismatches, and have maximum present-value residual
`9.90e-10` against ORE (test tolerance `1e-6`). Trade NPVs match at the
reported precision and match the Ingot results.

Two causes were fixed from input conventions and implementation semantics:

* Swap leg loading already applies the payer direction to `fixed_amount`.
  Cashflow reporting applied `fixed_sign` a second time, reversing payer fixed
  amounts and PVs while leaving standalone NPV correct. Removing that second
  sign application makes the 2Y payer's 6 rows and 10Y payer's 30 rows agree
  with both independent engines; maximum flow-PV residuals are about
  `1.0e-10` and `3.0e-10`, respectively.
* EUR OIS bootstrapping previously used hardcoded helper conventions. The
  configured builder now reads OIS/deposit segments and convention XML for the
  bounded supported overnight indices, including spot/payment lag, frequency,
  day counter, calendars and schedule rule. The 20Y discount factor moves from
  `0.6022078650` to `0.6063194404`, matching native ORE and Ingot to report
  precision. The resulting swap NPV moves from `-2,958.967279` to
  `-2,690.682086`, matching both engines; all 60 flow PVs agree within
  `9.90e-10`.

Four of ten manifest cases remain explicitly unsupported by this input-only
pricing path and fail closed: cap/floor lacks a configured EUR zero curve;
FX forward pricing and GBP/USD OIS bootstrapping currently require exactly one
trade; the multi-swap portfolio requires exactly one vanilla swap. Native ORE
and Ingot completed those fixture runs, but that is not evidence PythonORE
supports them. No acceptance gate was relaxed. Focused regression command:

```bash
PYTHONPATH=src /path/to/project-python -m pytest -q \
  tests/test_ore_snapshot_cli.py::TestOreSnapshotCli::test_input_only_eur_payer_swap_cashflow_signs_match_ore \
  tests/test_ore_snapshot_cli.py::TestOreSnapshotCli::test_configured_eur_ois_curve_uses_xml_helper_conventions \
  tests/test_ore_snapshot_cli.py::TestOreSnapshotCli::test_input_only_eur_swap_generates_npv_and_cashflows
```

Result: 3 passed. This pricing pass does not alter the outstanding Torch/MPS
paired closeout investigation or establish XVA parity.

### Fresh default Torch/MPS closeout component trace (4 Dec 2026)

The ordinary CLI was run from a newly copied input-only `ExposureWithCollateral`
tree with 128 paths and seed 42; it selected Torch/MPS. Native ORE ran separately,
and its diagnostic output was read only by the offline comparator. The comparator
now matches sticky rows on both observation (curve-reference) date and closeout
evaluation date, and uses each trade's actual floating-leg index and payment date.
This corrects the prior pass, which accidentally paired a normal valuation row
with a sticky closeout row.

Across 839 matched future floating coupons for path 0, Python-minus-ORE projected
forward bias/RMSE/maximum absolute gap are `-0.0474/0.0813/0.3770` bp. Payment-DF
bias/RMSE/maximum are `-3.53e-6/1.52e-5/0.0002059`. These small projected-rate
residuals do not explain the much larger later coupon amount differences. On the
6 Feb 2023 observation / 21 Feb 2023 sticky mark, Swap_1's 2023-03-06 coupon
amount is `€424,074.84` in unmodified Python versus `€476,752.23` in the matched
native row. Coupon payment and fixing dates are aligned, so this points to
realized-fixing history, not projected forward interpolation. A discarded trial
that used the next
Python reporting valuation date as ORE's fixing update changed Python to
`€494,696.25`, overshooting native; it was not a valid fix. Native historical
fixings were not queried by the current diagnostic, so these amounts locate the
discrepancy but do not yet identify its exact assigned-rate value.

ORE source explains the mechanism: `FixingManager::update()` is called from
`ScenarioSimMarket::postUpdate()` on valuation updates. Its
`applyFixings(start,end)` obtains one fixing at the adjusted interval end and
assigns it to required fixing dates in that interval. Sticky closeout calls do
not advance the fixing manager. For this case, the fresh native run reports 26
scenario-grid points; the configured 2W closeout dates are added to that grid,
giving the same 53 effective times (including as-of) as Python's runtime grid.
The earlier 291-point count came from another diagnostic setup and does not
describe this acceptance case.

I added a narrowly scoped source-matched fixing update: compute the assigned
fixing at the next valuation update from the configured target forwarding curve,
and share that locked coupon into sticky closeout pricing. This reproduces the
native fixing-manager date convention while preserving the separate configured
target curve. A temporary native-only diagnostic measured the GBP 6M rate at
the 6 Feb 2023 update as `2.39030995%`; Python's new update-curve calculation is
`2.40119048%` for sample 0. Across 128 paths its rate bias/RMSE/max absolute gap
are `+1.15/1.61/3.88` bp. The model state is already closely aligned at that
date (`x=-0.00250509` Python vs `-0.00251465` ORE; `H=6.316291506` in both),
so the remaining small rate gap is in conditional curve/variance construction.

On 51 matched sticky-closeout trade/date marks (Swap_1/2/3, path 0), local mark
RMSE fell from `€14,989` to `€1,802`; maximum absolute gap fell from `€56,701`
to `€5,394`. At the 6 Feb 2023 / 21 Feb 2023 Swap_1 mark, Python moved from
`€1,260,730` to `€1,315,490` against ORE's `€1,317,431`.

Before the later FX-forward settlement-date correction, the fresh 128-path
native baseline reported CVA/DVA/FBA/FCA of
`€12,773.93/€22,623.83/€10,957.74/-€2,041.04`. Python with the fixing update
reports `€12,767.71/€23,271.23/€11,428.88/-€2,043.31`: CVA is now within
`€6.22`, while DVA and FBA remain high by about `€647` and `€471`. EPE profile
RMSE improved slightly (`€16,377` to `€15,615`), ENE RMSE remains about
`€211,679`, and expected-collateral RMSE is about `€196,781`. This is a
demonstrated coupon/closeout correction, not XVA acceptance; the broader gate
remains closed and native files remain offline-only.

**Next step:** isolate the remaining DVA/FBA and ENE profile residuals by their
own default/funding integrands, keeping this fixing convention and sticky cache
in place unless a paired path falsifies them. No reference artifacts are runtime
inputs.

### FX-forward settlement date exposure (4 Dec 2026)

The same fresh 128-path input-only Torch/MPS run exposed a separate date-boundary
error. `GBPUSD_FWD_1Y` has `ValueDate=2017-02-06`; Python's report had a nonzero
mark on that settlement date while fresh ORE reports zero. The native and Python
time grids both label that date `1.003002`. The stochastic NumPy/Torch pricing
helpers treated maturity as live (`t > maturity` was the old cutoff), unlike
ORE's settled-trade exposure. Changing the cutoff to zero the forward at and
after maturity also covers deterministic pricing.

This single-trade correction removes the spurious `€1,454,933` EPE and
`€433,334` ENE at settlement. On the 27-date netting profile, Python-vs-ORE
EPE/ENE/ExpectedCollateral RMSE is now `€4,147/€2,684/€7,808`; max absolute
residual is `€18,600/€11,667/€20,652`. The prior maturity-date error dominated
ENE RMSE at about `€211,679`.

The fresh native XVA remains `€12,773.93/€22,623.83/€10,957.74/-€2,041.04`
(CVA/DVA/FBA/FCA). Python after the maturity cutoff is
`€12,726.61/€22,321.72/€10,958.14/-€2,036.56`, differences of
`-€47.32/-€302.11/+€0.40/+€4.48`. The XVA/profile residuals are materially
smaller, but the case remains diagnostic-only: DVA and some date-wise profile
gaps still exceed the acceptance tolerance.

Regression: `tests/test_lgm_fx_hybrid.py::TestLgmFxHybrid::test_fx_forward_is_settled_at_maturity_on_numpy_and_torch_paths` checks the
settlement cutoff in both implementations. Fresh input-only CLI command used:

```bash
PYTHONPATH=src /path/to/project-python scripts/diagnostics/trace_python_closeout_coupons.py \
  /fresh/input-only/ExposureWithCollateral/Input/ore.xml \
  --output-root /fresh/python-artifacts \
  --trace-output /fresh/python-trace.json \
  --ore-stderr /separate/native-run/ore.stderr \
  --paths 128 --seed 42 --path-index 0
```

The first 1,024-path rerun used `ore_parity` MT draws, but the ORE fixture is
configured for `SobolBrownianBridge`; those numbers were not a paired comparison
and are superseded below. Both fresh runs were repeated with the configured
sequence and seed 42. For active CSA, Python CVA/DVA/FBA/FCA were
`€13,324.98/€23,162.06/€11,367.48/-€2,131.28`; ORE reported
`€13,374.74/€23,480.09/€11,369.58/-€2,136.03`, differences of
`-€49.76/-€318.03/-€2.10/+€4.75`. EPE/ENE/ExpectedCollateral profile RMSE is
`€4,001/€2,545/€7,731` (maximum absolute gaps `€17,746/€10,789/€20,564`).

The matching RNG produces strongly paired default-date netting marks: at the
five sampled dates, path correlations range from `0.99897` to `0.9999998`. For
example, on 7 Mar 2016 sample 0, Python default/closeout marks are
`€2,445,227/€2,424,728`, versus ORE's `€2,457,650/€2,444,171`; on 5 Feb 2021
they are `€75,072/€62,778` versus `€80,392/€67,912`. A separate native-only
diagnostic recorded ORE's sample-0 collateral account balance equal to the
default-date mark at both dates (and at all 25 path-0 report dates logged).
For this zero-threshold, zero-MTA, zero-spread, EUR-collateral `NoLag` case,
the remaining collateral-profile gap therefore follows the residual default
mark paths; the daily account ledger is not the material source. No collateral
logic change is justified from this comparison.

The initial fresh 1,024-path no-CSA run gave Python CVA/DVA/FBA/FCA
`€145,079.51/€196,468.51/€95,629.74/-€22,908.47` versus ORE
`€145,371.87/€198,907.00/€95,626.61/-€22,918.24`. Its `-€2,438.49` DVA
residual was later traced mainly to Python's flat spread/LGD own-credit
approximation. The updated result and the evidence for that fix are recorded
below; the broad file-level parity gate remains closed.

## Configured CDS bootstrap and remaining DVA residual

The no-CSA and active-CSA cases were rerun at 1,024 paths, seed 42, with the
configured Sobol Brownian bridge. Python used the ordinary `ore.xml` CLI in a
new directory containing only copied `Input` trees; no ORE output directory or
reference artifact was available to that runtime. Native ORE ran independently
from a separate fresh input copy. The commands were:

```bash
PYTHONPATH=/private/tmp/pythonorerunner-input-only-fx/src \
  /private/tmp/pythonore-aad-venv/bin/python -m pythonore.workflows.ore_snapshot_cli \
  /fresh/python/Examples/ExposureWithCollateral/Input/ore.xml \
  --price --xva --engine python --paths 1024 --seed 42 \
  --xva-mode ore --rng ore_sobol_bridge --output-root /fresh/python-artifacts

/Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore Input/ore.xml
```

The runtime now follows the active `DefaultCurves` mapping and configured
`SpreadCDS` curve. It builds QuantLib CDS helpers from the raw spread and
recovery quote keys, the configured USD3M discount curve, and the XML CDS
conventions (1 settlement day, WeekendsOnly calendar, quarterly, Following,
CDS2015, A360, accrual settlement and payment at default). The configured
curve day counter is A365 and the hazard interpolation is backward-flat. This
matches the helper family in ORE's `OREData/ored/marketdata/defaultcurve.cpp`;
ORE uses its `PiecewiseDefaultCurve<SurvivalProbability, LogLinear>` and
`QuantExt::IterativeBootstrap`, while Python currently uses QuantLib's
`PiecewiseFlatHazardRate` and default iterative bootstrap. The focused helper
test reprices each 1Y/5Y/10Y spread quote to `1e-10` and fails when a configured
raw quote is missing.

| Case | Metric | Before configured CDS bootstrap | After | Fresh ORE | Residual after |
| --- | --- | ---: | ---: | ---: | ---: |
| No CSA | DVA | 196,468.51 | 198,597.31 | 198,907.00 | -309.69 |
| Active CSA + 2W sticky MPOR | DVA | 23,162.06 | 23,414.09 | 23,480.09 | -66.00 |

At this stage, the configured bootstrap reduced the DVA gap by 87% in the
no-CSA case and 79% with active CSA. The other then-current no-CSA residuals
were CVA `-€292.36`, FBA `-€69.02`, and FCA `+€25.58`; with active CSA they
were CVA `-€49.76`, FBA `-€8.05`, and FCA `+€5.85`. The later fixing update
diagnostic below supersedes these values for the latest paired run. The
own-credit survival curve also enters FBA weighting, so the configured
bootstrap moves FBA as well as DVA.

Offline comparison of the Python bootstrap with the separate fresh ORE
`curves.csv` found maximum absolute BANK survival-probability difference
`9.152e-5` at the 27 exposure dates. Reweighting the unchanged Python ENE
profiles with the ORE survival curve changes DVA by only `€16.47` without CSA
and `€25.61` with CSA. The remaining XVA difference is therefore no longer
explained primarily by the credit curve. At that pre-fixing-update revision,
paired netting ENE RMSE was
`€3,546` without CSA and `€2,545` with CSA (mean Python-minus-ORE gaps
`-€2,065` and `+€218`). Across matched default-date samples, trade mark
residuals remain highly correlated but have systematic levels: for the no-CSA
case, default-mark RMSE is `€7,918` for the FX forward, `€21,507` for Swap_1,
`€4,656` for Swap_2 and `€9,915` for Swap_3. A prior paired numeraire check
showed bias `-8.34e-6`, RMSE `1.84e-4` and maximum absolute difference
`0.00415`; this is not the main source of the DVA residual. The subsequent
paired fixing update and current FX alignment checks are reported below; both
CSA cases remain diagnostic-only pending exposure and XVA parity.

Focused checks run:

```bash
/private/tmp/pythonore-aad-venv/bin/python -m pytest -q \
  tests/test_raw_quote_credit_curve_fit.py \
  tests/test_raw_quote_funding_curve_fit.py::test_strict_input_only_ore_case_defaults_to_configured_quote_curve_fit
```

Result: 3 passed. This validates configured raw-input CDS fitting and strict
input-only extraction; it does not establish overall XVA parity.

The wider `tests/test_raw_quote_credit_curve_fit.py` plus
`tests/test_raw_quote_funding_curve_fit.py` run reported 13 passed and one
failure in the EUR ten-year discount-factor assertion
(`0.9610052635` observed versus `0.9610067609` expected, tolerance `2e-8`).
The same assertion fails on an isolated clean worktree at base `cae48b7b8`, so
it is a pre-existing QuantLib 1.44 curve-fit failure and was not changed in
this credit-curve pass.

### Paired fixing update diagnostic (5 December 2026)

The fresh 1,024-path seed-42 Sobol run now traces coupon PVs from the actual
Torch swap pricer. On sample 0 at the 6 November 2017 observation and
20 November sticky closeout, the USD swap's 22 January 2018 floating amount
was `-129,167.23` in Python versus `+132,892.90` before payer direction in
ORE. The native `FixingManager` requests the index on the updated scenario
market. Python had projected the locked fixing from the continuous model
target curve. Rebuilding the configured log-linear tenor curve at the fixing
update date changes the Python amount to `-132,865.52`, leaving `€27.38` on
that coupon before discounting. The GBP swap's first floating amount changes
from `+180,244.00` to `+179,163.47`, versus ORE `+179,216.19`.

The change is a source-convention correction, not a calibration to native
output. The same fixed quote inputs were used in fresh, separate native and
Python runs. Overall parity remains gated:

| Case, 1,024 paths | Metric | Python after | Fresh ORE | Python minus ORE |
| --- | --- | ---: | ---: | ---: |
| No CSA | CVA | 145,029.17 | 145,371.87 | -342.70 |
| No CSA | DVA | 198,511.49 | 198,907.00 | -395.51 |
| Active CSA, 2W sticky MPOR | CVA | 13,324.62 | 13,374.74 | -50.12 |
| Active CSA, 2W sticky MPOR | DVA | 23,413.46 | 23,480.09 | -66.63 |

The same input-only 1,024-path runs show that USD/EUR spot is well aligned at
the largest 2017 default-mark date once native `scenariodata` dates are mapped
to Python observation times rather than process-grid array positions. At
6 November 2017, all 1,024 paired spots have RMSE `0.00014945`, mean
Python/ORE ratio `0.999827`, and maximum absolute relative gap `0.0273%`.
This removes the apparent multi-percent FX discrepancy caused by comparing
different process-grid indices. On the matching Swap_3 sticky path, the
remaining measured difference is in conditional curve nodes: native versus
Python 3M/6M/1Y/2Y forward node DFs are
`0.99725846/0.99429189/0.98793249/0.97348574` versus
`0.99732578/0.99425977/0.98790044/0.97345173`; the discount node DFs are
`0.99561272/0.99136580/0.98230207/0.96239475` versus
`0.99570608/0.99131614/0.98225182/0.96233386`. These small node residuals
and pathwise coupon mark differences remain the next source-level target; no
XVA acceptance tolerance was changed.

The first corrected coupons align more closely, but other pathwise coupon and
trade marks still differ. The no-CSA aggregate CVA/DVA residuals increase
because previously offsetting coupon errors no longer cancel. No acceptance
tolerance was relaxed. The diagnostic hook uses `--focus-date` for the
observation and closeout dates; native trace files are read only after the
Python CLI completes.

The three focused fixing tests pass. A wider run of
`test_runtime_rate_swap_support.py`, `test_irs_xva_utils.py`, and
`test_lgm_torch_sensitivity.py` yielded 116 passed and 16 failed. The
unchanged `2d13a0e9a` worktree under the same Python/QuantLib/Torch
environment yielded 115 passed and the identical 16 failures.

### Paired-path index and remaining ENE trace (5 December 2026)

The offline coupon comparator previously ignored the native `sample` field.
That allowed a selected Python path to be compared with whichever ORE sample
was last parsed. It now matches the zero-based ORE diagnostic sample to the
Python `path_index`; the native `rawcube.csv` label is one-based, so Python
path 127 corresponds to raw-cube `Sample=128`. The Python runner still receives
only a fresh copy of raw XML, market quotes, fixings and portfolio inputs; the
native cube and diagnostic logs are read only by the offline comparator.

The regression verifies that Python path 127 does not match an ORE trace that
contains only sample 0. A fresh 1,024-path Python run confirms zero coupon
matches for that pair. The path-0 control matches 522 coupons against the ORE
sample-0 diagnostic. It still shows a maximum normalized coupon PV gap of
`€58,341.64` (Swap_1, 6 September 2016 observation, 20 September closeout,
5 September 2023 payment), so a valid path match does not imply valuation
parity.

For the no-CSA trade exposure profiles, the largest date-level ENE gaps are
Swap_1 `-€6,159` on 5 February 2020, Swap_2 `-€2,903` on 5 February 2018,
Swap_3 `-€3,109` on 5 January 2017 and the GBP/USD forward `+€3,691` on
6 June 2016. The largest netting-set ENE gap is `-€5,577` on 6 February 2017.
On the selected paired Python path 127, Swap_1's normalized sticky-closeout
mark at 5 February 2020 is `-€1,252,244`; native raw-cube `Sample=128`,
depth 1 is `-€1,060,405`. This is one tail path, not an estimate of the
portfolio-average contribution.

The model calibration comparison identifies a source-level difference behind
the remaining rates-node drift. ORE's `LgmBuilder` calibrates the piecewise
Hagan alpha directly in its LGM model. Python currently calibrates QuantLib
GSR sigma and converts it to piecewise alpha by matching integrated state
variance. On a fresh independent USD/GBP calibration, the largest alpha-bucket
differences are `4.09e-5` (USD) and `4.72e-5` (GBP). At four years, Python's
integrated variance is lower by `1.44e-6` for USD (0.21%) and `2.22e-6` for
GBP (0.30%); EUR differs by only `1.64e-8`. This is consistent with the two
calibration parameterizations, not evidence of an FX path mismatch. The next
bounded pricing experiment is a Python-side bootstrap directly in ORE's
piecewise Hagan alpha representation, validated on helper prices and paired
trade marks. No C++ change or XVA acceptance change is included in this pass.

Focused trace regressions: `tests/test_closeout_coupon_trace_diagnostic.py`
reports 5 passed. The ordinary CLI remains diagnostic-only for these XVA
cases.
