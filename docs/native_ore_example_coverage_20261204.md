# Native ORE Example Coverage

- Python commit: `8cf289e671f11699e5534dd2606e3a4575d6743a`
- Native executable: `/Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore`
- Samples per simulation: `32` (overridden equally in native and Python input copies)
- Python engine: raw-input mode (`--engine python`); native output artifacts are read only for the final comparison.
- Tolerances: absolute/relative as listed below; XVA and exposure checks are diagnostic at 5% relative / 1 currency-unit absolute.
- Fresh native output folders and Python-only input copies were kept under `/private/tmp/pythonore-native-coverage-20261204-final`.
- The Python runner could not compare three cases because this environment lacks `QuantLib>=1.30`; the FX-forward portfolio has two trades while the current raw-input-only path accepts one.

## Re-run

Run `python3 scripts/validation/native_example_coverage.py --paths 32` from the repository root. The harness prints a new artifact folder under `/private/tmp`. Run `python3 scripts/validation/native_example_coverage.py --self-test` for the comparator checks.

| Case | Scope | Native | Python support | Raw-input only | Comparison | Status |
|---|---|---:|---:|---:|---|---|
| `legacy_11_swap_xva` | EUR vanilla swap; price, cashflows, exposure and XVA | True | False | False | 0 within, 0 mismatch, 0 missing | **ENV_BLOCKED** |
| `legacy_13_fx_option_xva` | EUR/USD FX option; price, cashflows, exposure and XVA | True | False | False | 0 within, 0 mismatch, 0 missing | **ENV_BLOCKED** |
| `legacy_28_fx_forward_price` | EUR/USD FX forward; NPV and cashflows | True | False | False | 0 within, 0 mismatch, 0 missing | **UNSUPPORTED** |
| `exposure_capfloor_xva` | USD cap, floor and collar; price, cashflows, exposure and XVA | True | False | False | 0 within, 0 mismatch, 0 missing | **ENV_BLOCKED** |

## Tolerances

| Metric family | Absolute | Relative |
|---|---:|---:|
| price | 1e-07 | 1e-06 |
| cashflow | 1e-07 | 1e-06 |
| xva | 1 | 0.05 |
| exposure | 1 | 0.05 |

## Case findings

### legacy_11_swap_xva

Python portfolio XVA runtime; raw market/portfolio inputs only. Status: **ENV_BLOCKED**.

Python run reason: `RuntimeError: QuantLib is required to reproduce ORE exposure-grid calendars`

- Native `exposure_nettingset_CPTY_A.csv`: 241 rows; headers #NettingSet, Date, Time, EPE, ENE, PFE, ExpectedCollateral, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#NettingSet": ["CPTY_A"]}; metric sums {}; profile ranges {"BaselEE": {"last": 100201.04, "max": 661495.71, "min": 597.96}, "BaselEEE": {"last": 661495.71, "max": 661495.71, "min": 597.96}, "ENE": {"last": 5688.08, "max": 469620.91, "min": 0.0}, "EPE": {"last": 67434.41, "max": 603140.94, "min": 597.96}, "ExpectedCollateral": {"last": 0.0, "max": 597.96, "min": 0.0}, "PFE": {"last": 217286.95, "max": 2257682.5, "min": 597.96}}.
- Native `exposure_trade_Swap.csv`: 241 rows; headers #TradeId, Date, Time, EPE, ENE, AllocatedEPE, AllocatedENE, PFE, BaselEE, BaselEEE, TimeWeightedBaselEPE, TimeWeightedBaselEEPE; keys {"#TradeId": ["Swap"]}; metric sums {}; profile ranges {"BaselEE": {"last": 100201.0, "max": 661496.0, "min": 598.0}, "BaselEEE": {"last": 661496.0, "max": 661496.0, "min": 598.0}, "ENE": {"last": 5688.0, "max": 469621.0, "min": 0.0}, "EPE": {"last": 67434.0, "max": 603141.0, "min": 598.0}, "PFE": {"last": 217287.0, "max": 2257683.0, "min": 598.0}}.
- Native `flows.csv`: 60 rows; headers #TradeId, Type, CashflowNo, LegNo, PayDate, FlowType, Amount, Currency, Coupon, Accrual, AccrualStartDate, AccrualEndDate, AccruedAmount, fixingDate, fixingValue, Notional, DiscountFactor, PresentValue, FXRate(Local-Base), PresentValue(Base), BaseCurrency, FloorStrike, CapStrike, FloorVolatility, CapVolatility, EffectiveFloorVolatility, EffectiveCapVolatility; keys {"#TradeId": ["Swap"]}; metric sums {"Amount": 20386.5484, "PresentValue": 602.485572283, "PresentValue(Base)": 602.485572283}; profile ranges {}.
- Native `npv.csv`: 1 rows; headers #TradeId, TradeType, Maturity, MaturityTime, NPV, NpvCurrency, NPV(Base), BaseCurrency, Notional, NotionalCurrency, Notional(Base), NettingSet, CounterParty; keys {"#TradeId": ["Swap"], "NettingSet": ["CPTY_A"], "TradeType": ["Swap"]}; metric sums {"NPV": 602.485572, "NPV(Base)": 602.485572}; profile ranges {}.
  - Row metrics: {"#TradeId": "Swap", "NPV": "602.485572", "NPV(Base)": "602.485572", "NettingSet": "CPTY_A", "TradeType": "Swap"}
- Native `xva.csv`: 2 rows; headers #TradeId, NettingSetId, CVA, DVA, FBA, FCA, FBAexOwnSP, FCAexOwnSP, FBAexAllSP, FCAexAllSP, COLVA, MVA, OurKVACCR, TheirKVACCR, OurKVACVA, TheirKVACVA, CollateralFloor, AllocatedCVA, AllocatedDVA, AllocationMethod, BaselEPE, BaselEEPE; keys {"#TradeId": ["Swap"], "NettingSetId": ["CPTY_A"]}; metric sums {"BaselEEPE": 512944.86, "BaselEPE": 511786.62, "COLVA": 0.0, "CVA": 82473.22, "DVA": 110189.46, "FBA": 53335.3, "FCA": -8508.12, "MVA": 0.0}; profile ranges {}.
  - Row metrics: {"BaselEEPE": "256472.43", "BaselEPE": "255893.31", "COLVA": "0.00", "CVA": "41236.61", "DVA": "55094.73", "FBA": "26667.65", "FCA": "-4254.06", "MVA": "0.00", "NettingSetId": "CPTY_A"}
  - Row metrics: {"#TradeId": "Swap", "BaselEEPE": "256472.43", "BaselEPE": "255893.31", "COLVA": "#N/A", "CVA": "41236.61", "DVA": "55094.73", "FBA": "26667.65", "FCA": "-4254.06", "MVA": "#N/A", "NettingSetId": "CPTY_A"}


### legacy_13_fx_option_xva

Python FX option XVA runtime; raw market/portfolio inputs only. Status: **ENV_BLOCKED**.

Python run reason: `RuntimeError: QuantLib is required for configured ORE curve fitting`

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

Python cap/floor portfolio runtime; raw market/portfolio inputs only. Status: **ENV_BLOCKED**.

Python run reason: `RuntimeError: QuantLib is required to reproduce ORE exposure-grid calendars`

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
