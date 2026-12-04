# Native ORE Example Coverage

- Python commit: `33581f80e7c68858dc2ef59116079add611c2f4a`
- Python interpreter: `/private/tmp/pythonore-venv/bin/python` (QuantLib 1.44)
- Native executable: `/Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore`
- Samples per simulation: `32` (overridden equally in native and Python input copies)
- Python engine: raw-input mode (`--engine python`); native output artifacts are read only for the final comparison.
- Tolerances: absolute/relative as listed below; XVA and exposure checks are diagnostic at 5% relative / 1 currency-unit absolute.
- Fresh native and Python runs are under `/private/tmp/pythonore-native-coverage-20261204-quantlib-final`.

## Findings

- Native ORE passed all four runs. The EUR swap Python run also completed from raw inputs, but none of its four comparable reports met the configured tolerance and its cashflow report was absent. NPV was 602.485572 native versus 602.425907 Python; profile PFE differed by up to 53% relative, while DVA and FBA differed by about 24–25%.
- The FX option is blocked by the missing `EUR-6M-SWAP-CONVENTIONS` convention needed for the configured EUR6M projection curve.
- The FX-forward example contains two trades; the current raw-input-only Python FX path requires exactly one trade.
- The cap/floor XVA example configures commodity, equity and credit simulation factors, which the Python `ore_sobol_direct` path does not support.
- No diagnostic or unsupported case is promoted to parity.

## Re-run

From the repository root, run `python3 scripts/validation/native_example_coverage.py --paths 32 --python /private/tmp/pythonore-venv/bin/python`. Run `python3 scripts/validation/native_example_coverage.py --self-test` for the comparator checks.

| Case | Scope | Native | Python support | Raw-input only | Comparison | Status |
|---|---|---:|---:|---:|---|---|
| `legacy_11_swap_xva` | EUR vanilla swap; price, cashflows, exposure and XVA | True | True | True | 0 within, 4 mismatch, 1 missing | **DIAGNOSTIC_ONLY** |
| `legacy_13_fx_option_xva` | EUR/USD FX option; price, cashflows, exposure and XVA | True | False | False | 0 within, 0 mismatch, 0 missing | **UNSUPPORTED** |
| `legacy_28_fx_forward_price` | EUR/USD FX forward; NPV and cashflows | True | False | False | 0 within, 0 mismatch, 0 missing | **UNSUPPORTED** |
| `exposure_capfloor_xva` | USD cap, floor and collar; price, cashflows, exposure and XVA | True | False | False | 0 within, 0 mismatch, 0 missing | **UNSUPPORTED** |

## Tolerances

| Metric family | Absolute | Relative |
|---|---:|---:|
| price | 1e-07 | 1e-06 |
| cashflow | 1e-07 | 1e-06 |
| xva | 1 | 0.05 |
| exposure | 1 | 0.05 |

## Case findings

### legacy_11_swap_xva

Python portfolio XVA runtime; raw market/portfolio inputs only. Status: **DIAGNOSTIC_ONLY**.

- Native `exposure_nettingset_CPTY_A.csv`: 241 rows; headers #NettingSet, Date, Time, EPE, ENE, PFE, ExpectedCollateral, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#NettingSet": ["CPTY_A"]}; metric sums {}; profile ranges {"BaselEE": {"last": 100201.04, "max": 661495.71, "min": 597.96}, "BaselEEE": {"last": 661495.71, "max": 661495.71, "min": 597.96}, "ENE": {"last": 5688.08, "max": 469620.91, "min": 0.0}, "EPE": {"last": 67434.41, "max": 603140.94, "min": 597.96}, "ExpectedCollateral": {"last": 0.0, "max": 597.96, "min": 0.0}, "PFE": {"last": 217286.95, "max": 2257682.5, "min": 597.96}}.
- Native `exposure_trade_Swap.csv`: 241 rows; headers #TradeId, Date, Time, EPE, ENE, AllocatedEPE, AllocatedENE, PFE, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#TradeId": ["Swap"]}; metric sums {}; profile ranges {"BaselEE": {"last": 100201.0, "max": 661496.0, "min": 598.0}, "BaselEEE": {"last": 661496.0, "max": 661496.0, "min": 598.0}, "ENE": {"last": 5688.0, "max": 469621.0, "min": 0.0}, "EPE": {"last": 67434.0, "max": 603141.0, "min": 598.0}, "PFE": {"last": 217287.0, "max": 2257683.0, "min": 598.0}}.
- Native `flows.csv`: 60 rows; headers #TradeId, Type, CashflowNo, LegNo, PayDate, FlowType, Amount, Currency, Coupon, Accrual, AccrualStartDate, AccrualEndDate, AccruedAmount, fixingDate, fixingValue, Notional, DiscountFactor, PresentValue, FXRate(Local-Base), PresentValue(Base), BaseCurrency, FloorStrike, CapStrike, FloorVolatility, CapVolatility, EffectiveFloorVolatility, EffectiveCapVolatility; keys {"#TradeId": ["Swap"]}; metric sums {"Amount": 20386.5484, "PresentValue": 602.485572283, "PresentValue(Base)": 602.485572283}; profile ranges {}.
- Native `npv.csv`: 1 rows; headers #TradeId, TradeType, Maturity, MaturityTime, NPV, NpvCurrency, NPV(Base), BaseCurrency, Notional, NotionalCurrency, Notional(Base), NettingSet, CounterParty; keys {"#TradeId": ["Swap"], "NettingSet": ["CPTY_A"], "TradeType": ["Swap"]}; metric sums {"NPV": 602.485572, "NPV(Base)": 602.485572}; profile ranges {}.
  - Row metrics: {"#TradeId": "Swap", "NPV": "602.485572", "NPV(Base)": "602.485572", "NettingSet": "CPTY_A", "TradeType": "Swap"}
- Native `xva.csv`: 2 rows; headers #TradeId, NettingSetId, CVA, DVA, FBA, FCA, FBAexOwnSP, FCAexOwnSP, FBAexAllSP, FCAexAllSP, COLVA, MVA, OurKVACCR, TheirKVACCR, OurKVACVA, TheirKVACVA, CollateralFloor, AllocatedCVA, AllocatedDVA, AllocationMethod, BaselEPE, BaselEEPE; keys {"#TradeId": ["Swap"], "NettingSetId": ["CPTY_A"]}; metric sums {"BaselEEPE": 512944.86, "BaselEPE": 511786.62, "COLVA": 0.0, "CVA": 82473.22, "DVA": 110189.46, "FBA": 53335.3, "FCA": -8508.12, "MVA": 0.0}; profile ranges {}.
  - Row metrics: {"BaselEEPE": "256472.43", "BaselEPE": "255893.31", "COLVA": "0.00", "CVA": "41236.61", "DVA": "55094.73", "FBA": "26667.65", "FCA": "-4254.06", "MVA": "0.00", "NettingSetId": "CPTY_A"}
  - Row metrics: {"#TradeId": "Swap", "BaselEEPE": "256472.43", "BaselEPE": "255893.31", "COLVA": "#N/A", "CVA": "41236.61", "DVA": "55094.73", "FBA": "26667.65", "FCA": "-4254.06", "MVA": "#N/A", "NettingSetId": "CPTY_A"}

No parity promotion: native/Python schema, key or metric checks did not all meet tolerance.

- `exposure_nettingset_CPTY_A.csv`: mismatch; rows native/Python 241/241; max absolute error 1728759.35; max relative error 0.6199801650545186.
  - Schema match: True; report keys match: True.
  - `EPE`: 213 cells out of tolerance; max abs diff 225640.48 (rel 0.485654) at `['CPTY_A', '2029-11-05', '13.748207']`, native `464611.88` vs Python `238971.40`.
  - `ENE`: 230 cells out of tolerance; max abs diff 244024.79 (rel 0.362208) at `['CPTY_A', '2021-08-05', '5.496152']`, native `429689.16` vs Python `673713.95`.
  - `PFE`: 222 cells out of tolerance; max abs diff 1728759.4 (rel 0.532632) at `['CPTY_A', '2019-09-05', '3.581084']`, native `1516931.75` vs Python `3245691.10`.
  - `BaselEE`: 213 cells out of tolerance; max abs diff 296246.42 (rel 0.485654) at `['CPTY_A', '2029-11-05', '13.748207']`, native `609995.22` vs Python `313748.80`.
  - `BaselEEE`: 231 cells out of tolerance; max abs diff 133773.91 (rel 0.203594) at `['CPTY_A', '2018-11-05', '2.748207']`, native `523288.96` vs Python `657062.87`.
  - `TimeWeightedBaselEPE`: 149 cells out of tolerance; max abs diff 83627.66 (rel 0.266246) at `['CPTY_A', '2016-12-05', '0.830601']`, native `230471.80` vs Python `314099.46`.
  - `TimeWeightedBaselEEPE`: 240 cells out of tolerance; max abs diff 85820.55 (rel 0.260878) at `['CPTY_A', '2017-01-05', '0.915330']`, native `243147.51` vs Python `328968.06`.
- `exposure_trade_Swap.csv`: mismatch; rows native/Python 241/241; max absolute error 1728759.0; max relative error 0.6199801177157465.
  - Schema match: True; report keys match: True.
  - `EPE`: 213 cells out of tolerance; max abs diff 225641 (rel 0.485655) at `['Swap', '2029-11-05', '13.748207']`, native `464612` vs Python `238971`.
  - `ENE`: 230 cells out of tolerance; max abs diff 244025 (rel 0.362209) at `['Swap', '2021-08-05', '5.496152']`, native `429689` vs Python `673714`.
  - `AllocatedEPE`: 241 text cells differ; example `{'key': ['Swap', '2016-02-05', '0.000000'], 'native': '0', 'python': '#N/A'}`.
  - `AllocatedENE`: 241 text cells differ; example `{'key': ['Swap', '2016-02-05', '0.000000'], 'native': '0', 'python': '#N/A'}`.
  - `PFE`: 222 cells out of tolerance; max abs diff 1728759 (rel 0.532632) at `['Swap', '2019-09-05', '3.581084']`, native `1516932` vs Python `3245691`.
  - `BaselEE`: 213 cells out of tolerance; max abs diff 296246 (rel 0.485653) at `['Swap', '2029-11-05', '13.748207']`, native `609995` vs Python `313749`.
  - `BaselEEE`: 231 cells out of tolerance; max abs diff 133774 (rel 0.203594) at `['Swap', '2018-11-05', '2.748207']`, native `523289` vs Python `657063`.
  - `TimeWeightedBaselEPE`: 149 cells out of tolerance; max abs diff 83627.66 (rel 0.266246) at `['Swap', '2016-12-05', '0.830601']`, native `230471.80` vs Python `314099.46`.
  - `TimeWeightedBaselEEPE`: 240 cells out of tolerance; max abs diff 85820.55 (rel 0.260878) at `['Swap', '2017-01-05', '0.915330']`, native `243147.51` vs Python `328968.06`.
- `flows.csv`: missing; rows native/Python —/—; max absolute error —; max relative error —.
- `npv.csv`: mismatch; rows native/Python 1/1; max absolute error 20.07377; max relative error 1.0.
  - Schema match: True; report keys match: True.
  - `TradeType`: 1 text cells differ; example `{'key': ['Swap', 'CPTY_A'], 'native': 'Swap', 'python': 'Portfolio'}`.
  - `Maturity`: 1 text cells differ; example `{'key': ['Swap', 'CPTY_A'], 'native': '2036-03-03', 'python': ''}`.
  - `MaturityTime`: 1 cells out of tolerance; max abs diff 20.07377 (rel 1) at `['Swap', 'CPTY_A']`, native `20.073770` vs Python `0.000000`.
  - `NPV`: 1 cells out of tolerance; max abs diff 0.059665 (rel 9.90314e-05) at `['Swap', 'CPTY_A']`, native `602.485572` vs Python `602.425907`.
  - `NPV(Base)`: 1 cells out of tolerance; max abs diff 0.059665 (rel 9.90314e-05) at `['Swap', 'CPTY_A']`, native `602.485572` vs Python `602.425907`.
- `xva.csv`: mismatch; rows native/Python 2/2; max absolute error 83710.40000000002; max relative error 0.24946075743878918.
  - Schema match: True; report keys match: True.
  - `DVA`: 2 cells out of tolerance; max abs diff 17198.8 (rel 0.237902) at `['', 'CPTY_A']`, native `55094.73` vs Python `72293.53`.
  - `FBA`: 2 cells out of tolerance; max abs diff 8863.67 (rel 0.249461) at `['', 'CPTY_A']`, native `26667.65` vs Python `35531.32`.
  - `FBAexOwnSP`: 2 cells out of tolerance; max abs diff 9871.56 (rel 0.244065) at `['', 'CPTY_A']`, native `30574.92` vs Python `40446.48`.
  - `FBAexAllSP`: 2 cells out of tolerance; max abs diff 10582.73 (rel 0.241401) at `['', 'CPTY_A']`, native `33256.11` vs Python `43838.84`.
  - `AllocatedDVA`: 1 cells out of tolerance; max abs diff 17198.8 (rel 0.237902) at `['', 'CPTY_A']`, native `55094.73` vs Python `72293.53`.
  - `BaselEPE`: 2 cells out of tolerance; max abs diff 80772.82 (rel 0.23992) at `['', 'CPTY_A']`, native `255893.31` vs Python `336666.13`.
  - `BaselEEPE`: 2 cells out of tolerance; max abs diff 83710.4 (rel 0.246075) at `['', 'CPTY_A']`, native `256472.43` vs Python `340182.83`.

### legacy_13_fx_option_xva

Python FX option XVA runtime; raw market/portfolio inputs only. Status: **UNSUPPORTED**.

Python run reason: `ValueError: configured EUR projection curve EUR6M requires Swap convention 'EUR-6M-SWAP-CONVENTIONS'`

- Native `exposure_nettingset_CPTY_A.csv`: 271 rows; headers #NettingSet, Date, Time, EPE, ENE, PFE, ExpectedCollateral, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#NettingSet": ["CPTY_A"]}; metric sums {}; profile ranges {"BaselEE": {"last": 0.0, "max": 167125.34, "min": 0.0}, "BaselEEE": {"last": 167125.34, "max": 167125.34, "min": 139533.44}, "ENE": {"last": 0.0, "max": 0.0, "min": 0.0}, "EPE": {"last": 0.0, "max": 149574.63, "min": 0.0}, "ExpectedCollateral": {"last": 0.0, "max": 139533.44, "min": 0.0}, "PFE": {"last": 0.0, "max": 442022.72, "min": 0.0}}.
- Native `exposure_trade_FxOption.csv`: 271 rows; headers #TradeId, Date, Time, EPE, ENE, AllocatedEPE, AllocatedENE, PFE, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#TradeId": ["FxOption"]}; metric sums {}; profile ranges {"BaselEE": {"last": 0.0, "max": 167125.0, "min": 0.0}, "BaselEEE": {"last": 167125.0, "max": 167125.0, "min": 139533.0}, "ENE": {"last": 0.0, "max": 0.0, "min": 0.0}, "EPE": {"last": 0.0, "max": 149575.0, "min": 0.0}, "PFE": {"last": 0.0, "max": 442023.0, "min": 0.0}}.
- Native `flows.csv`: 1 rows; headers #TradeId, Type, CashflowNo, LegNo, PayDate, FlowType, Amount, Currency, Coupon, Accrual, AccrualStartDate, AccrualEndDate, AccruedAmount, fixingDate, fixingValue, Notional, DiscountFactor, PresentValue, FXRate(Local-Base), PresentValue(Base), BaseCurrency, FloorStrike, CapStrike, FloorVolatility, CapVolatility, EffectiveFloorVolatility, EffectiveCapVolatility; keys {"#TradeId": ["FxOption"]}; metric sums {"Amount": 186657.4342, "PresentValue": 157957.797636082, "PresentValue(Base)": 139497.1617425572}; profile ranges {}.
- Native `npv.csv`: 1 rows; headers #TradeId, TradeType, Maturity, MaturityTime, NPV, NpvCurrency, NPV(Base), BaseCurrency, Notional, NotionalCurrency, Notional(Base), NettingSet, CounterParty; keys {"#TradeId": ["FxOption"], "NettingSet": ["CPTY_A"], "TradeType": ["FxOption"]}; metric sums {"NPV": 157957.797636, "NPV(Base)": 139497.161743}; profile ranges {}.
  - Row metrics: {"#TradeId": "FxOption", "NPV": "157957.797636", "NPV(Base)": "139497.161743", "NettingSet": "CPTY_A", "TradeType": "FxOption"}
- Native `xva.csv`: 2 rows; headers #TradeId, NettingSetId, CVA, DVA, FBA, FCA, FBAexOwnSP, FCAexOwnSP, FBAexAllSP, FCAexAllSP, COLVA, MVA, OurKVACCR, TheirKVACCR, OurKVACVA, TheirKVACVA, CollateralFloor, AllocatedCVA, AllocatedDVA, AllocationMethod, BaselEPE, BaselEEPE; keys {"#TradeId": ["FxOption"], "NettingSetId": ["CPTY_A"]}; metric sums {"BaselEEPE": 283655.42, "BaselEPE": 283314.36, "COLVA": 0.0, "CVA": 16058.52, "DVA": 0.0, "FBA": 0.0, "FCA": -1756.02, "MVA": -125.72}; profile ranges {}.
  - Row metrics: {"BaselEEPE": "141827.71", "BaselEPE": "141657.18", "COLVA": "0.00", "CVA": "8029.26", "DVA": "0.00", "FBA": "0.00", "FCA": "-878.01", "MVA": "-125.72", "NettingSetId": "CPTY_A"}
  - Row metrics: {"#TradeId": "FxOption", "BaselEEPE": "141827.71", "BaselEPE": "141657.18", "COLVA": "#N/A", "CVA": "8029.26", "DVA": "0.00", "FBA": "0.00", "FCA": "-878.01", "MVA": "#N/A", "NettingSetId": "CPTY_A"}


### legacy_28_fx_forward_price

Input-only FX-forward pricing path; XVA is outside this case. Status: **UNSUPPORTED**.

Python run reason: `NotImplementedError: input-only FX pricing supports exactly one trade`

- Native `flows_eur_base.csv`: 4 rows; headers #TradeId, Type, CashflowNo, LegNo, PayDate, FlowType, Amount, Currency, Coupon, Accrual, AccrualStartDate, AccrualEndDate, AccruedAmount, fixingDate, fixingValue, Notional, DiscountFactor, PresentValue, FXRate(Local-Base), PresentValue(Base), BaseCurrency, FloorStrike, CapStrike, FloorVolatility, CapVolatility, EffectiveFloorVolatility, EffectiveCapVolatility; keys {"#TradeId": ["FXFWD_1Y", "FXFWD_5Y"]}; metric sums {"Amount": 3478046.5309999995, "PresentValue": 4169207.1079862267, "PresentValue(Base)": 8302.1748806685}; profile ranges {}.
- Native `npv_eur_base.csv`: 2 rows; headers #TradeId, TradeType, Maturity, MaturityTime, NPV, NpvCurrency, NPV(Base), BaseCurrency, Notional, NotionalCurrency, Notional(Base), NettingSet, CounterParty; keys {"#TradeId": ["FXFWD_1Y", "FXFWD_5Y"], "NettingSet": ["NS"], "TradeType": ["FxForward"]}; metric sums {"NPV": 6740.851268, "NPV(Base)": 8302.174881}; profile ranges {}.
  - Row metrics: {"#TradeId": "FXFWD_1Y", "NPV": "1094.870785", "NPV(Base)": "1348.465997", "NettingSet": "NS", "TradeType": "FxForward"}
  - Row metrics: {"#TradeId": "FXFWD_5Y", "NPV": "5645.980483", "NPV(Base)": "6953.708884", "NettingSet": "NS", "TradeType": "FxForward"}


### exposure_capfloor_xva

Python cap/floor portfolio runtime; raw market/portfolio inputs only. Status: **UNSUPPORTED**.

Python run reason: `pythonore.runtime.exceptions.EngineRunError: ore_sobol_direct supports LGM and CrossCcyLGM factors only; simulation.xml configures CommodityModels, EquityModels, CreditModels`

- Native `exposure_nettingset_CPTY_A.csv`: 82 rows; headers #NettingSet, Date, Time, EPE, ENE, PFE, ExpectedCollateral, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#NettingSet": ["CPTY_A"]}; metric sums {}; profile ranges {"BaselEE": {"last": 0.0, "max": 32577.17, "min": 0.0}, "BaselEEE": {"last": 32577.17, "max": 32577.17, "min": 13297.33}, "ENE": {"last": 0.0, "max": 15545.18, "min": 0.0}, "EPE": {"last": 0.0, "max": 32899.2, "min": 0.0}, "ExpectedCollateral": {"last": 0.0, "max": 13297.33, "min": 0.0}, "PFE": {"last": 0.0, "max": 99478.07, "min": 0.0}}.
- Native `exposure_nettingset_CPTY_B.csv`: 82 rows; headers #NettingSet, Date, Time, EPE, ENE, PFE, ExpectedCollateral, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#NettingSet": ["CPTY_B"]}; metric sums {}; profile ranges {"BaselEE": {"last": 0.0, "max": 15393.02, "min": 0.0}, "BaselEEE": {"last": 15393.02, "max": 15393.02, "min": 0.0}, "ENE": {"last": 0.0, "max": 32899.2, "min": 0.0}, "EPE": {"last": 0.0, "max": 15545.18, "min": 0.0}, "ExpectedCollateral": {"last": 0.0, "max": 0.0, "min": -13297.33}, "PFE": {"last": 0.0, "max": 99630.47, "min": 0.0}}.
- Native `exposure_trade_cap_01.csv`: 82 rows; headers #TradeId, Date, Time, EPE, ENE, AllocatedEPE, AllocatedENE, PFE, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#TradeId": ["cap_01"]}; metric sums {}; profile ranges {"BaselEE": {"last": 0.0, "max": 0.0, "min": 0.0}, "BaselEEE": {"last": 0.0, "max": 0.0, "min": 0.0}, "ENE": {"last": 0.0, "max": 34795.0, "min": 0.0}, "EPE": {"last": 0.0, "max": 0.0, "min": 0.0}, "PFE": {"last": 0.0, "max": 0.0, "min": 0.0}}.
- Native `exposure_trade_collar_02.csv`: 82 rows; headers #TradeId, Date, Time, EPE, ENE, AllocatedEPE, AllocatedENE, PFE, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#TradeId": ["collar_02"]}; metric sums {}; profile ranges {"BaselEE": {"last": 0.0, "max": 32577.0, "min": 0.0}, "BaselEEE": {"last": 32577.0, "max": 32577.0, "min": 13297.0}, "ENE": {"last": 0.0, "max": 15545.0, "min": 0.0}, "EPE": {"last": 0.0, "max": 32899.0, "min": 0.0}, "PFE": {"last": 0.0, "max": 99478.0, "min": 0.0}}.
- Native `exposure_trade_floor_01.csv`: 82 rows; headers #TradeId, Date, Time, EPE, ENE, AllocatedEPE, AllocatedENE, PFE, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#TradeId": ["floor_01"]}; metric sums {}; profile ranges {"BaselEE": {"last": 0.0, "max": 19313.0, "min": 0.0}, "BaselEEE": {"last": 19313.0, "max": 19313.0, "min": 15861.0}, "ENE": {"last": 0.0, "max": 0.0, "min": 0.0}, "EPE": {"last": 0.0, "max": 19411.0, "min": 0.0}, "PFE": {"last": 0.0, "max": 101022.0, "min": 0.0}}.
- Native `flows.csv`: 129 rows; headers #TradeId, Type, CashflowNo, LegNo, PayDate, FlowType, Amount, Currency, Coupon, Accrual, AccrualStartDate, AccrualEndDate, AccruedAmount, fixingDate, fixingValue, Notional, DiscountFactor, PresentValue, FXRate(Local-Base), PresentValue(Base), BaseCurrency, FloorStrike, CapStrike, FloorVolatility, CapVolatility, EffectiveFloorVolatility, EffectiveCapVolatility; keys {"#TradeId": ["cap_01", "collar_02", "floor_01"]}; metric sums {"Amount": -36242.3094, "PresentValue": -30115.9908869402, "PresentValue(Base)": -26596.3144248934}; profile ranges {}.
- Native `npv.csv`: 3 rows; headers #TradeId, TradeType, Maturity, MaturityTime, NPV, NpvCurrency, NPV(Base), BaseCurrency, Notional, NotionalCurrency, Notional(Base), NettingSet, CounterParty; keys {"#TradeId": ["cap_01", "collar_02", "floor_01"], "NettingSet": ["CPTY_A", "CPTY_B"], "TradeType": ["CapFloor"]}; metric sums {"NPV": 0.0, "NPV(Base)": -0.0}; profile ranges {}.
  - Row metrics: {"#TradeId": "cap_01", "NPV": "-33040.494949", "NPV(Base)": "-29179.029696", "NettingSet": "CPTY_B", "TradeType": "CapFloor"}
  - Row metrics: {"#TradeId": "collar_02", "NPV": "15057.995443", "NPV(Base)": "13298.157212", "NettingSet": "CPTY_A", "TradeType": "CapFloor"}
  - Row metrics: {"#TradeId": "floor_01", "NPV": "17982.499506", "NPV(Base)": "15880.872484", "NettingSet": "CPTY_B", "TradeType": "CapFloor"}
- Native `xva.csv`: 5 rows; headers #TradeId, NettingSetId, CVA, DVA, FBA, FCA, FBAexOwnSP, FCAexOwnSP, FBAexAllSP, FCAexAllSP, COLVA, MVA, OurKVACCR, TheirKVACCR, OurKVACVA, TheirKVACVA, CollateralFloor, AllocatedCVA, AllocatedDVA, AllocationMethod, BaselEPE, BaselEEPE; keys {"#TradeId": ["cap_01", "collar_02", "floor_01"], "NettingSetId": ["CPTY_A", "CPTY_B"]}; metric sums {"BaselEEPE": 56354.66, "BaselEPE": 55979.65, "COLVA": 0.0, "CVA": 3705.51, "DVA": 0.0, "FBA": 0.0, "FCA": 0.0, "MVA": 0.0}; profile ranges {}.
  - Row metrics: {"BaselEEPE": "17188.59", "BaselEPE": "17188.59", "COLVA": "0.00", "CVA": "1272.76", "DVA": "0.00", "FBA": "0.00", "FCA": "0.00", "MVA": "0.00", "NettingSetId": "CPTY_A"}
  - Row metrics: {"#TradeId": "collar_02", "BaselEEPE": "17188.59", "BaselEPE": "17188.59", "COLVA": "#N/A", "CVA": "1272.76", "DVA": "0.00", "FBA": "0.00", "FCA": "0.00", "MVA": "#N/A", "NettingSetId": "CPTY_A"}
  - Row metrics: {"BaselEEPE": "4567.41", "BaselEPE": "4567.41", "COLVA": "0.00", "CVA": "489.39", "DVA": "0.00", "FBA": "0.00", "FCA": "0.00", "MVA": "0.00", "NettingSetId": "CPTY_B"}
  - Row metrics: {"#TradeId": "cap_01", "BaselEEPE": "0.00", "BaselEPE": "0.00", "COLVA": "#N/A", "CVA": "0.00", "DVA": "0.00", "FBA": "0.00", "FCA": "0.00", "MVA": "#N/A", "NettingSetId": "CPTY_B"}
  - Row metrics: {"#TradeId": "floor_01", "BaselEEPE": "17410.07", "BaselEPE": "17035.06", "COLVA": "#N/A", "CVA": "670.60", "DVA": "0.00", "FBA": "0.00", "FCA": "0.00", "MVA": "#N/A", "NettingSetId": "CPTY_B"}


Diagnostic-only, unsupported, and environment-blocked cases are never counted as parity passes.
