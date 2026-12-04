from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pythonore.domain.dataclasses import (
    BermudanSwaption,
    CollateralBalance,
    CollateralConfig,
    FXForward,
    FixingsData,
    GenericProduct,
    IRS,
    MarketData,
    MarketQuote,
    NettingConfig,
    NettingSet,
    Portfolio,
    RuntimeConfig,
    Trade,
    XVAAnalyticConfig,
    XVAConfig,
    XVASnapshot,
)
from pythonore.io.loader import XVALoader
from pythonore.runtime.exceptions import EngineRunError
from pythonore.runtime.results import XVAResult
from pythonore.runtime.runtime import (
    DeterministicToyAdapter,
    PythonLgmAdapter,
    XVAEngine,
    _PricingContext,
    _PythonLgmInputs,
    _SharedFxSimulation,
    _TradeSpec,
    _forward_index_family,
    _normalize_forward_tenor_family,
    _parse_ore_exposure_date_grid_from_simulation_xml_text,
    _parse_exposure_times_from_simulation_xml_text,
    _parse_market_overlay,
    _quote_matches_discount_curve,
    _quote_matches_forward_curve,
    _convert_fx_forward_npv_to_reporting_ccy,
    classify_portfolio_support,
)
from pythonore.compute.irs_xva_utils import curve_values
from pythonore.runtime.lgm import market as lgm_market
from pythonore.runtime.lgm.market import _forward_index_family as _lgm_forward_index_family
from pythonore.runtime.lgm.products.capfloor_market import (
    _market_capfloor_terms,
    _kruger_cubic_value,
    market_capfloor_t0_value,
)
from pythonore.mapping.mapper import map_snapshot

TOOLS_DIR = Path(__file__).resolve().parents[1]


def test_capfloor_cubic_vol_interpolation_matches_quantlib_kruger_extrapolation():
    ql = pytest.importorskip("QuantLib")
    x = (0.0, 0.4, 1.1, 2.0, 3.2)
    y = (0.008, 0.009, 0.0075, 0.011, 0.0105)
    expected = ql.KrugerCubic(x, y)

    for query in (-0.25, 0.0, 0.2, 0.8, 1.7, 3.2, 3.8):
        actual = _kruger_cubic_value(x, y, query)
        assert actual == pytest.approx(expected(query, True), abs=2.0e-15)


def test_model_time_to_date_uses_actual_actual_leap_year_clock():
    from datetime import date

    snapshot = _make_snapshot()
    snapshot = replace(
        snapshot,
        market=replace(snapshot.market, asof="2016-02-05"),
        config=replace(snapshot.config, asof="2016-02-05"),
    )
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    actual = adapter._calendar_date_from_model_time(
        snapshot, 262.0 / 366.0, "ActualActual(ISDA)"
    )
    assert actual == date(2016, 10, 24)


def _make_snapshot(*, include_unsupported: bool = False, runtime: RuntimeConfig | None = None, params=None) -> XVASnapshot:
    trades = [
        Trade(
            trade_id="IRS_DEMO_1",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="Swap",
            product=IRS(ccy="EUR", notional=5_000_000, fixed_rate=0.024, maturity_years=5.0, pay_fixed=True),
        ),
        Trade(
            trade_id="FXFWD_DEMO_1",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="FxForward",
            product=FXForward(pair="EURUSD", notional=2_000_000, strike=1.11, maturity_years=1.0, buy_base=True),
        ),
    ]
    if include_unsupported:
        trades.append(
            Trade(
                trade_id="UNSUPPORTED_1",
                counterparty="CP_A",
                netting_set="NS_EUR",
                trade_type="EquityOption",
                product=GenericProduct(payload={"trade_type": "EquityOption"}),
            )
        )
    return XVASnapshot(
        market=MarketData(
            asof="2026-03-08",
            raw_quotes=(
                MarketQuote(date="2026-03-08", key="FX/EUR/USD", value=1.10),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/1Y", value=0.0210),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/1Y", value=0.0315),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/EUR/EUR-ESTR/1Y/5Y", value=0.0230),
            ),
        ),
        fixings=FixingsData(),
        portfolio=Portfolio(trades=tuple(trades)),
        netting=NettingConfig(
            netting_sets={
                "NS_EUR": NettingSet(
                    netting_set_id="NS_EUR",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="EUR",
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_EUR", currency="EUR"),)
        ),
        config=XVAConfig(
            asof="2026-03-08",
            base_currency="EUR",
            analytics=("CVA", "DVA", "FVA", "MVA"),
            num_paths=8,
            horizon_years=5,
            runtime=runtime,
            params=dict(params or {}),
        ),
    )


def _cashflow_trade_xml(*, payment_date: str, amount: float, currency: str = "EUR") -> str:
    return f"""
<CashflowData>
  <PaymentDate>{payment_date}</PaymentDate>
  <Amount>{amount}</Amount>
  <Currency>{currency}</Currency>
</CashflowData>
""".strip()


def _cashflow_trade_xml_multi(*, payments: list[tuple[str, float]], currency: str = "EUR") -> str:
    amounts = "\n".join(f'      <Amount date="{pay_date}">{amount}</Amount>' for pay_date, amount in payments)
    return f"""
<CashflowData>
  <Currency>{currency}</Currency>
  <Cashflow>
{amounts}
  </Cashflow>
</CashflowData>
""".strip()


def _generic_cashflow_leg_swap_trade_xml(*, payments: list[tuple[str, float]], currency: str = "USD", payer: bool = False) -> str:
    amounts = "\n".join(f'        <Amount date="{pay_date}">{amount}</Amount>' for pay_date, amount in payments)
    return f"""
<SwapData>
  <LegData>
    <Payer>{"true" if payer else "false"}</Payer>
    <LegType>Cashflow</LegType>
    <Currency>{currency}</Currency>
    <CashflowData>
      <Cashflow>
{amounts}
      </Cashflow>
    </CashflowData>
  </LegData>
</SwapData>
""".strip()


class _UnitDiscountModel:
    def discount_bond_paths(self, t, maturities, x_t, p_t, p_T):
        mats = np.asarray(maturities, dtype=float)
        return np.ones((mats.size, np.asarray(x_t, dtype=float).size), dtype=float)


def _minimal_python_lgm_inputs(*, model_ccy: str, fx_spots: dict[str, float]) -> _PythonLgmInputs:
    unit_curve = lambda t: 1.0
    ccys = {model_ccy.upper()}
    for pair in fx_spots:
        if "/" in pair:
            base, quote = pair.split("/", 1)
        else:
            base, quote = pair[:3], pair[3:6]
        ccys.update({base.upper(), quote.upper()})
    return _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={ccy: unit_curve for ccy in ccys},
        forward_curves={ccy: unit_curve for ccy in ccys},
        forward_curves_by_tenor={ccy: {} for ccy in ccys},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy=model_ccy.upper(),
        seed=42,
        fx_spots={k.replace("/", "").upper(): float(v) for k, v in fx_spots.items()},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=(),
        torch_device=None,
        trade_specs=(),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
    )


def _torch_irs_backend(device: str = "cpu"):
    from pythonore.compute.lgm_torch_xva import (
        TorchDiscountCurve,
        capfloor_npv_paths_torch,
        deflate_lgm_npv_paths_torch_batched,
        par_swap_rate_paths_torch,
        price_plain_rate_leg_paths_torch,
        swap_npv_paths_from_ore_legs_dual_curve_torch,
    )

    return (
        TorchDiscountCurve,
        swap_npv_paths_from_ore_legs_dual_curve_torch,
        deflate_lgm_npv_paths_torch_batched,
        device,
        price_plain_rate_leg_paths_torch,
        par_swap_rate_paths_torch,
        capfloor_npv_paths_torch,
    )


def _assert_numpy_safe_result_arrays(result):
    for cube in result.cubes.values():
        payload = cube.payload
        if not isinstance(payload, dict):
            continue
        for item in payload.values():
            if not isinstance(item, dict):
                continue
            for value in item.values():
                if isinstance(value, (list, tuple)):
                    try:
                        arr = np.asarray(value, dtype=float)
                    except (TypeError, ValueError):
                        continue
                    assert not hasattr(arr, "detach")
    for profile in result.exposure_profiles_by_netting_set.values():
        for value in profile.values():
            if isinstance(value, (list, tuple)):
                try:
                    arr = np.asarray(value, dtype=float)
                except (TypeError, ValueError):
                    continue
                assert not hasattr(arr, "detach")


def _generic_capfloor_trade_xml(
    *,
    option: str = "cap",
    long_short: str = "Long",
    ccy: str = "EUR",
    index: str = "EUR-EURIBOR-6M",
    tenor: str = "6M",
    calendar: str = "TARGET",
    day_counter: str = "A360",
    fixing_days: int = 2,
    in_arrears: bool = False,
    gearing: float = 1.0,
    spread: float = 0.0,
    strike: float | None = None,
) -> str:
    option = option.strip().lower()
    if option not in {"cap", "floor"}:
        raise ValueError(f"unsupported capfloor option {option!r}")
    strike = 0.03 if strike is None and option == "cap" else 0.01 if strike is None else float(strike)
    caps = f"<Caps><Cap>{strike}</Cap></Caps>" if option == "cap" else "<Caps/>"
    floors = f"<Floors><Floor>{strike}</Floor></Floors>" if option == "floor" else "<Floors/>"
    return f"""
<CapFloorData>
  <LongShort>{long_short}</LongShort>
  {caps}
  {floors}
  <LegData>
    <LegType>Floating</LegType>
    <Currency>{ccy}</Currency>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>{day_counter}</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-09-08</EndDate>
        <Tenor>{tenor}</Tenor>
        <Calendar>{calendar}</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>{index}</Index>
      <FixingDays>{fixing_days}</FixingDays>
      <IsInArrears>{"true" if in_arrears else "false"}</IsInArrears>
      <Spreads><Spread>{spread}</Spread></Spreads>
      <Gearings><Gearing>{gearing}</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</CapFloorData>
""".strip()


def _generic_capfloor_in_arrears_trade_xml() -> str:
    return """
<CapFloorData>
  <LongShort>Long</LongShort>
  <Caps><Cap>0.03</Cap></Caps>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>USD</Currency>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-09-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>USD-SOFR-3M</Index>
      <FixingDays>0</FixingDays>
      <IsInArrears>true</IsInArrears>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</CapFloorData>
""".strip()


def _generic_swaption_trade_xml() -> str:
    return """
<SwaptionData>
  <OptionData>
    <Style>European</Style>
    <Settlement>Physical</Settlement>
    <LongShort>Long</LongShort>
    <ExerciseDates><ExerciseDate>2026-09-08</ExerciseDate></ExerciseDates>
  </OptionData>
  <LegData>
    <LegType>Fixed</LegType>
    <Currency>EUR</Currency>
    <Payer>true</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>30/360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-09-08</StartDate>
        <EndDate>2028-09-08</EndDate>
        <Tenor>1Y</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.025</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>EUR</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-09-08</StartDate>
        <EndDate>2028-09-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>EUR-EURIBOR-6M</Index>
      <FixingDays>2</FixingDays>
      <Spreads><Spread>0.0</Spread></Spreads>
    </FloatingLegData>
  </LegData>
</SwaptionData>
""".strip()


def _generic_swaption_trade_xml_with_premium(
    *,
    style: str = "European",
    settlement: str = "Physical",
    long_short: str = "Long",
    premium_amount: float = 1090000.0,
    premium_currency: str = "EUR",
    premium_pay_date: str = "2026-03-01",
    premium_nested: bool = False,
    exercise_dates: tuple[str, ...] = ("2026-09-08",),
) -> str:
    exercise_xml = "\n      ".join(f"<ExerciseDate>{d}</ExerciseDate>" for d in exercise_dates)
    premium_xml = (
        f"""
                <Premiums>
                    <Premium>
                        <Amount>{premium_amount}</Amount>
                        <Currency>{premium_currency}</Currency>
                        <PayDate>{premium_pay_date}</PayDate>
                    </Premium>
                </Premiums>
"""
        if premium_nested
        else f"""
                <PremiumAmount>{premium_amount}</PremiumAmount>
                <PremiumCurrency>{premium_currency}</PremiumCurrency>
                <PremiumPayDate>{premium_pay_date}</PremiumPayDate>
"""
    )
    return f"""
<SwaptionData>
  <OptionData>
    <Style>{style}</Style>
    <Settlement>{settlement}</Settlement>
    <LongShort>{long_short}</LongShort>
    <ExerciseDates>
      {exercise_xml}
    </ExerciseDates>
{premium_xml.rstrip()}
  </OptionData>
  <LegData>
    <LegType>Fixed</LegType>
    <Currency>EUR</Currency>
    <Payer>true</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>30/360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-09-08</StartDate>
        <EndDate>2028-09-08</EndDate>
        <Tenor>1Y</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.025</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>EUR</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-09-08</StartDate>
        <EndDate>2028-09-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>EUR-EURIBOR-6M</Index>
      <FixingDays>2</FixingDays>
      <Spreads><Spread>0.0</Spread></Spreads>
    </FloatingLegData>
  </LegData>
</SwaptionData>
""".strip()


def _generic_digital_cmsspread_trade_xml() -> str:
    return """
<SwapData>
  <LegData>
    <LegType>DigitalCMSSpread</LegType>
    <Payer>false</Payer>
    <Currency>USD</Currency>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>30/360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <DigitalCMSSpreadLegData>
      <CMSSpreadLegData>
        <Index1>USD-CMS-30Y</Index1>
        <Index2>USD-CMS-2Y</Index2>
        <IsInArrears>false</IsInArrears>
        <FixingDays>2</FixingDays>
        <Gearings><Gearing>2.0</Gearing></Gearings>
        <Spreads><Spread>0.001</Spread></Spreads>
      </CMSSpreadLegData>
      <CallPosition>Long</CallPosition>
      <IsCallATMIncluded>false</IsCallATMIncluded>
      <CallStrikes><Strike>0.002</Strike></CallStrikes>
      <CallPayoffs><Payoff>0.002</Payoff></CallPayoffs>
      <PutPosition>Long</PutPosition>
      <IsPutATMIncluded>false</IsPutATMIncluded>
      <PutStrikes><Strike>0.0005</Strike></PutStrikes>
      <PutPayoffs><Payoff>0.001</Payoff></PutPayoffs>
    </DigitalCMSSpreadLegData>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2031-03-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Payer>true</Payer>
    <Currency>USD</Currency>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <FloatingLegData>
      <Index>USD-LIBOR-6M</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.002</Spread></Spreads>
    </FloatingLegData>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2031-03-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
  </LegData>
</SwapData>
""".strip()


def _generic_rate_swap_trade_xml(
    *,
    start_date: str = "2024-03-08",
    end_date: str = "2028-03-08",
    float_gearing: float = 1.0,
    float_is_in_arrears: bool = False,
    float_spread: float = 0.0,
) -> str:
    return f"""
<SwapData>
  <LegData>
    <LegType>Fixed</LegType>
    <Currency>EUR</Currency>
    <Payer>true</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>30/360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>{start_date}</StartDate>
        <EndDate>{end_date}</EndDate>
        <Tenor>1Y</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.025</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>EUR</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>{start_date}</StartDate>
        <EndDate>{end_date}</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>EUR-EURIBOR-6M</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>{"true" if float_is_in_arrears else "false"}</IsInArrears>
      <Spreads><Spread>{float(float_spread):.16g}</Spread></Spreads>
      <Gearings><Gearing>{float(float_gearing):.16g}</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _generic_averaged_overnight_rate_swap_trade_xml(*, ccy: str = "USD", index: str = "USD-SOFR", rate_cutoff: int = 0) -> str:
    calendar = "US" if ccy.upper() == "USD" else "JP" if ccy.upper() == "JPY" else "TARGET"
    fixed_dc = "A360" if ccy.upper() in {"USD", "JPY"} else "30/360"
    return f"""
<SwapData>
  <LegData>
    <LegType>Fixed</LegType>
    <Currency>{ccy}</Currency>
    <Payer>true</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>{fixed_dc}</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>{calendar}</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.025</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>{ccy}</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>{calendar}</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>{index}</Index>
      <FixingDays>0</FixingDays>
      <IsInArrears>false</IsInArrears>
      <IsAveraged>true</IsAveraged>
      <RateCutoff>{int(rate_cutoff)}</RateCutoff>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _generic_plain_overnight_rate_swap_trade_xml(*, ccy: str = "USD", index: str = "USD-FEDFUNDS") -> str:
    calendar = "US" if ccy.upper() == "USD" else "JP" if ccy.upper() == "JPY" else "TARGET"
    return f"""
<SwapData>
  <LegData>
    <LegType>Fixed</LegType>
    <Currency>{ccy}</Currency>
    <Payer>true</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>{calendar}</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.025</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>{ccy}</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>{calendar}</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>{index}</Index>
      <FixingDays>0</FixingDays>
      <IsInArrears>false</IsInArrears>
      <IsAveraged>false</IsAveraged>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _generic_sifma_fixed_float_rate_swap_trade_xml(*, rate_cutoff: int = 0, is_averaged: bool = False) -> str:
    return f"""
<SwapData>
  <LegData>
    <LegType>Fixed</LegType>
    <Currency>USD</Currency>
    <Payer>true</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.020</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>USD</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>USD-SIFMA-1W</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <IsAveraged>{"true" if is_averaged else "false"}</IsAveraged>
      <RateCutoff>{int(rate_cutoff)}</RateCutoff>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _generic_float_float_basis_swap_trade_xml(
    *,
    index0: str = "USD-LIBOR-3M",
    index1: str = "USD-LIBOR-6M",
    tenor0: str = "3M",
    tenor1: str = "6M",
) -> str:
    return f"""
<SwapData>
  <LegData>
    <LegType>Floating</LegType>
    <Payer>false</Payer>
    <Currency>USD</Currency>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>{tenor0}</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>{index0}</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.001</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Payer>true</Payer>
    <Currency>USD</Currency>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>{tenor1}</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>{index1}</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _generic_cms_trade_xml(*, gearing: float = 1.0, spread: float = 0.0, index_name: str = "USD-CMS-10Y") -> str:
    return f"""
<SwapData>
  <LegData>
    <LegType>CMS</LegType>
    <Currency>USD</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <CMSLegData>
      <Index>{index_name}</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Gearings><Gearing>{float(gearing):.16g}</Gearing></Gearings>
      <Spreads><Spread>{float(spread):.16g}</Spread></Spreads>
    </CMSLegData>
  </LegData>
</SwapData>
""".strip()


def _generic_sifma_rate_swap_trade_xml(*, rate_cutoff: int = 1) -> str:
    return f"""
<SwapData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>USD</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>US</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>USD-SIFMA-1W</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <RateCutoff>{int(rate_cutoff)}</RateCutoff>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _simulation_xml_with_ccy_grid(spec: str, ccy: str) -> str:
    return f"""
<Simulation>
  <Parameters><Grid>{spec}</Grid></Parameters>
  <CrossAssetModel>
    <InterestRateModels>
      <LGM ccy="{ccy.upper()}">
        <Reversion><Value>0.03</Value></Reversion>
        <Volatility><Value>0.01</Value></Volatility>
        <ParameterTransformation><ShiftHorizon>0</ShiftHorizon><Scaling>1</Scaling></ParameterTransformation>
      </LGM>
    </InterestRateModels>
  </CrossAssetModel>
</Simulation>
""".strip()


def _simulation_xml_with_usd_grid(spec: str) -> str:
    return _simulation_xml_with_ccy_grid(spec, "USD")


def _swaption_premium_runtime_case(
    *,
    long_short: str = "Long",
    premium_nested: bool = False,
) -> tuple[PythonLgmAdapter, _TradeSpec, _PricingContext, dict[str, object]]:
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id=f"SWO_PREM_{long_short.upper()}_{'N' if premium_nested else 'F'}",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swaption",
        product=GenericProduct(
            payload={
                "trade_type": "Swaption",
                "xml": _generic_swaption_trade_xml_with_premium(
                    long_short=long_short,
                    premium_nested=premium_nested,
                    premium_amount=10.0,
                    premium_currency="EUR",
                    premium_pay_date="2026-09-08",
                    exercise_dates=("2026-09-08",),
                ),
            }
        ),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")},
        ),
    )
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    state = adapter._build_generic_swaption_state(trade, snapshot)
    assert state is not None
    spec = _TradeSpec(
        trade=trade,
        kind="Swaption",
        notional=1_000_000.0,
        ccy="EUR",
        sticky_state=state,
    )
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0, 0.75], dtype=float),
        valuation_times=np.array([0.0, 0.75], dtype=float),
        observation_times=np.array([0.0, 0.75], dtype=float),
        observation_closeout_times=np.array([0.0, 0.75], dtype=float),
        discount_curves={"EUR": (lambda t: 1.0)},
        forward_curves={"EUR": (lambda t: 1.0)},
        forward_curves_by_tenor={"EUR": {"6M": (lambda t: 1.0)}},
        forward_curves_by_name={"EUR-EURIBOR-6M": (lambda t: 1.0)},
        swap_index_forward_tenors={"EUR-EURIBOR-6M": "6M"},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="EUR",
        seed=42,
        fx_spots={},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=(),
        torch_device=None,
        trade_specs=(spec,),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )
    ctx = _PricingContext(
        snapshot=snapshot,
        inputs=inputs,
        model=_UnitDiscountModel(),
        x_paths=np.zeros((inputs.times.size, 3), dtype=float),
        irs_backend=None,
        shared_fx_sim=None,
        n_times=inputs.times.size,
        n_paths=3,
        torch_curve_cache={},
        torch_rate_leg_value_cache={},
        irs_curve_cache={},
    )
    return adapter, spec, ctx, state


def _generic_bermudan_swaption_trade_xml() -> str:
    return """
<SwaptionData>
  <OptionData>
    <Style>Bermudan</Style>
    <Settlement>Physical</Settlement>
    <LongShort>Long</LongShort>
    <ExerciseDates>
      <ExerciseDate>2026-09-08</ExerciseDate>
      <ExerciseDate>2027-03-08</ExerciseDate>
    </ExerciseDates>
  </OptionData>
  <LegData>
    <LegType>Fixed</LegType>
    <Currency>EUR</Currency>
    <Payer>true</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>30/360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-09-08</StartDate>
        <EndDate>2029-09-08</EndDate>
        <Tenor>1Y</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.025</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>EUR</Currency>
    <Payer>false</Payer>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-09-08</StartDate>
        <EndDate>2029-09-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>EUR-EURIBOR-6M</Index>
      <FixingDays>2</FixingDays>
      <Spreads><Spread>0.0</Spread></Spreads>
    </FloatingLegData>
  </LegData>
</SwaptionData>
""".strip()


def _generic_live_capfloor_with_past_coupon_xml() -> str:
    return """
<CapFloorData>
  <LongShort>Long</LongShort>
  <Caps><Cap>0.03</Cap></Caps>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>EUR</Currency>
    <PaymentConvention>F</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-09-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>F</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>EUR-EURIBOR-6M</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</CapFloorData>
""".strip()


def _generic_amortizing_capfloor_trade_xml() -> str:
    return """
<CapFloorData>
  <LongShort>Long</LongShort>
  <Caps><Cap>0.03</Cap></Caps>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>GBP</Currency>
    <PaymentConvention>MF</PaymentConvention>
    <DayCounter>ACT/365</DayCounter>
    <Notionals>
      <Notional>3000000</Notional>
      <Notional>2900000</Notional>
      <Notional>2800000</Notional>
    </Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-09-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>UK</Calendar>
        <Convention>MF</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>GBP-LIBOR-6M</Index>
      <FixingDays>0</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</CapFloorData>
""".strip()


def _generic_xccy_float_swap_trade_xml() -> str:
    return """
<SwapData>
  <LegData>
    <LegType>Floating</LegType>
    <Payer>false</Payer>
    <Currency>EUR</Currency>
    <PaymentConvention>MF</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>MF</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>EUR-ESTR</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Payer>true</Payer>
    <Currency>USD</Currency>
    <PaymentConvention>MF</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1100000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>USD</Calendar>
        <Convention>MF</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>USD-LIBOR-6M</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _generic_xccy_fixed_float_swap_trade_xml() -> str:
    return """
<SwapData>
  <LegData>
    <LegType>Fixed</LegType>
    <Payer>false</Payer>
    <Currency>EUR</Currency>
    <PaymentConvention>MF</PaymentConvention>
    <DayCounter>30/360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>1Y</Tenor>
        <Calendar>TARGET</Calendar>
        <Convention>MF</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.025</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Payer>true</Payer>
    <Currency>USD</Currency>
    <PaymentConvention>MF</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1100000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>6M</Tenor>
        <Calendar>USD</Calendar>
        <Convention>MF</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>USD-LIBOR-6M</Index>
      <FixingDays>2</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _generic_usd_jpy_fixed_jpy_libor_swap_trade_xml() -> str:
    return """
<SwapData>
  <LegData>
    <LegType>Fixed</LegType>
    <Payer>false</Payer>
    <Currency>USD</Currency>
    <PaymentConvention>MF</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>1000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>1Y</Tenor>
        <Calendar>US</Calendar>
        <Convention>MF</Convention>
      </Rules>
    </ScheduleData>
    <FixedLegData><Rates><Rate>0.025</Rate></Rates></FixedLegData>
  </LegData>
  <LegData>
    <LegType>Floating</LegType>
    <Payer>true</Payer>
    <Currency>JPY</Currency>
    <PaymentConvention>MF</PaymentConvention>
    <DayCounter>A360</DayCounter>
    <Notionals><Notional>150000000</Notional></Notionals>
    <ScheduleData>
      <Rules>
        <StartDate>2026-03-08</StartDate>
        <EndDate>2027-03-08</EndDate>
        <Tenor>3M</Tenor>
        <Calendar>JP</Calendar>
        <Convention>MF</Convention>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>JPY-LIBOR-3M</Index>
      <FixingDays>0</FixingDays>
      <IsInArrears>false</IsInArrears>
      <Spreads><Spread>0.0</Spread></Spreads>
      <Gearings><Gearing>1.0</Gearing></Gearings>
    </FloatingLegData>
  </LegData>
</SwapData>
""".strip()


def _simulation_xml_with_grid(grid: str) -> str:
    return f"""
<Simulation>
  <Parameters><Grid>{grid}</Grid></Parameters>
  <CrossAssetModel>
    <InterestRateModels>
      <LGM ccy="EUR">
        <Volatility><InitialValue>0.01</InitialValue></Volatility>
        <Reversion><InitialValue>0.03</InitialValue></Reversion>
        <ParameterTransformation><ShiftHorizon>0</ShiftHorizon><Scaling>1</Scaling></ParameterTransformation>
      </LGM>
    </InterestRateModels>
  </CrossAssetModel>
</Simulation>
""".strip()


def _dynamic_im_feeder():
    fx_delta = [[2.0, 2.1, 2.2]]
    fx_vega = [[[0.2, 0.22, 0.24]]]
    return {
        "dim_model": "DynamicIM",
        "currencies": ["EUR", "USD"],
        "ir_delta_terms": ["1Y", "5Y"],
        "ir_vega_terms": ["1Y"],
        "fx_vega_terms": ["1Y"],
        "simm_config": {
            "corr_ir_fx": 0.25,
            "ir_delta_rw": [0.01, 0.02],
            "ir_vega_rw": 0.30,
            "ir_gamma": 0.50,
            "ir_curvature_scaling": 0.75,
            "ir_delta_correlations": [[1.0, 0.2], [0.2, 1.0]],
            "ir_vega_correlations": [[1.0]],
            "ir_curvature_weights": [1.0],
            "fx_delta_rw": 0.15,
            "fx_vega_rw": 0.35,
            "fx_sigma": 0.20,
            "fx_hvr": 0.50,
            "fx_corr": 0.30,
            "fx_vega_correlations": [[1.0]],
            "fx_curvature_weights": [1.0],
        },
        "netting_sets": {
            "NS_EUR": {
                "current_slice": {
                    "time": 0.0,
                    "date": "2026-03-08",
                    "days_in_period": 0,
                    "numeraire": [1.0, 1.0, 1.0],
                    "ir_delta": [
                        [[10.0, 12.0, 14.0], [8.0, 9.0, 10.0]],
                        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    ],
                    "ir_vega": [
                        [[1.0, 1.1, 1.2]],
                        [[0.0, 0.0, 0.0]],
                    ],
                    "fx_delta": fx_delta,
                    "fx_vega": fx_vega,
                },
                "time_slices": [
                    {
                        "time": 0.5,
                        "date": "2026-09-08",
                        "days_in_period": 182,
                        "numeraire": [1.0, 1.01, 1.02],
                        "ir_delta": [
                            [[9.0, 10.0, 11.0], [7.5, 8.0, 8.5]],
                            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                        ],
                        "ir_vega": [
                            [[0.9, 1.0, 1.1]],
                            [[0.0, 0.0, 0.0]],
                        ],
                        "fx_delta": fx_delta,
                        "fx_vega": fx_vega,
                        "flow": [0.1, 0.1, 0.1],
                    }
                ],
            }
        },
    }


def test_classify_portfolio_support_flags_swig_only_trades():
    snapshot = _make_snapshot(include_unsupported=True)
    support = classify_portfolio_support(snapshot, fallback_to_swig=False)

    assert support["mode"] == "native_only"
    assert support["native_trade_count"] == 2
    assert support["requires_swig_trade_count"] == 1
    assert support["requires_swig_trade_ids"] == ["UNSUPPORTED_1"]
    assert support["requires_swig_trade_types"] == ["EquityOption"]


def test_proxy_capfloor_requires_ore_for_term_and_unhandled_optionlet_inputs():
    source_config = """
<CurveConfiguration><CapFloorVolatilities>
  <CapFloorVolatility><CurveId>USD-SOFR-3M</CurveId><ProxyConfig>
    <Source><CurveId>CapFloorVolatility/USD/USD</CurveId><Index>USD-SOFR</Index><RateComputationPeriod>1D</RateComputationPeriod></Source>
    <Target><Index>USD-SOFR-3M</Index><RateComputationPeriod>3M</RateComputationPeriod></Target>
  </ProxyConfig></CapFloorVolatility>
  <CapFloorVolatility><CurveId>USD</CurveId><VolatilityType>Normal</VolatilityType>
    <Tenors>1Y,2Y</Tenors><Strikes>0.02,0.05</Strikes>
    <InterpolateOn>OptionletVolatilities</InterpolateOn>
    <TimeInterpolation>BackwardFlat</TimeInterpolation><StrikeInterpolation>LinearFlat</StrikeInterpolation>
  </CapFloorVolatility>
</CapFloorVolatilities></CurveConfiguration>
"""
    trade = Trade(
        trade_id="CAP_PROXY_TERM_VOL",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="CapFloor",
        product=GenericProduct(
            payload={"trade_type": "CapFloor", "xml": _generic_capfloor_in_arrears_trade_xml()}
        ),
    )
    base = _make_snapshot()

    term_snapshot = replace(
        base,
        portfolio=replace(base.portfolio, trades=(trade,)),
        config=replace(base.config, xml_buffers={"curveconfig.xml": source_config}),
    )
    term_support = classify_portfolio_support(term_snapshot, fallback_to_swig=False)
    assert term_support["native_trade_count"] == 0
    assert term_support["requires_swig_trade_ids"] == [trade.trade_id]
    assert "cap-to-optionlet stripping" in term_support["requires_swig_reasons"][trade.trade_id]

    optionlet_xml = source_config.replace(
        "<InterpolateOn>OptionletVolatilities</InterpolateOn>",
        "<InputType>OptionletVolatilities</InputType>",
    )
    optionlet_snapshot = replace(
        term_snapshot,
        config=replace(term_snapshot.config, xml_buffers={"curveconfig.xml": optionlet_xml}),
    )
    optionlet_support = classify_portfolio_support(optionlet_snapshot, fallback_to_swig=False)
    assert optionlet_support["native_trade_ids"] == [trade.trade_id]
    assert optionlet_support["requires_swig_trade_ids"] == []

    unsupported_source_xml = optionlet_xml.replace(
        "<RateComputationPeriod>1D</RateComputationPeriod>",
        "<RateComputationPeriod>3M</RateComputationPeriod>",
        1,
    )
    unsupported_source_snapshot = replace(
        term_snapshot,
        config=replace(term_snapshot.config, xml_buffers={"curveconfig.xml": unsupported_source_xml}),
    )
    unsupported_source_support = classify_portfolio_support(unsupported_source_snapshot, fallback_to_swig=False)
    assert unsupported_source_support["native_trade_ids"] == []
    assert unsupported_source_support["requires_swig_trade_ids"] == [trade.trade_id]
    assert "only a 1D overnight source index" in unsupported_source_support["requires_swig_reasons"][trade.trade_id]

    unsupported_index_xml = optionlet_xml.replace("<Index>USD-SOFR</Index>", "<Index>USD-FED-FUNDS</Index>", 1)
    unsupported_index_snapshot = replace(
        term_snapshot,
        config=replace(term_snapshot.config, xml_buffers={"curveconfig.xml": unsupported_index_xml}),
    )
    unsupported_index_support = classify_portfolio_support(unsupported_index_snapshot, fallback_to_swig=False)
    assert unsupported_index_support["native_trade_ids"] == []
    assert unsupported_index_support["requires_swig_trade_ids"] == [trade.trade_id]
    assert "only SOFR source indices" in unsupported_index_support["requires_swig_reasons"][trade.trade_id]


def test_portfolio_classification_cache_does_not_depend_on_recyclable_object_ids():
    snapshot = _make_snapshot()
    irs_trade, fx_trade = snapshot.portfolio.trades
    adapter = PythonLgmAdapter(fallback_to_swig=False)

    with patch("pythonore.runtime.runtime_impl.id", return_value=17, create=True):
        irs_snapshot = replace(snapshot, portfolio=replace(snapshot.portfolio, trades=(irs_trade,)))
        irs_support = adapter.classify_portfolio_support(irs_snapshot)
        fx_snapshot = replace(snapshot, portfolio=replace(snapshot.portfolio, trades=(fx_trade,)))
        fx_support = adapter.classify_portfolio_support(fx_snapshot)

    assert irs_support["native_trade_ids"] == [irs_trade.trade_id]
    assert fx_support["native_trade_ids"] == [fx_trade.trade_id]


def test_xva_session_incremental_updates_track_rebuild_counts():
    snapshot = _make_snapshot()
    session = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot)

    base = session.run(return_cubes=False)
    assert base.metadata["rebuild_counts"] == {"market": 1, "portfolio": 1, "config": 1}

    session.update_market(snapshot.market)
    no_op = session.run(return_cubes=False)
    assert no_op.metadata["rebuild_counts"] == {"market": 1, "portfolio": 1, "config": 1}

    bumped_market = replace(
        snapshot.market,
        raw_quotes=tuple(
            replace(q, value=q.value + 0.001) if q.key == "ZERO/RATE/EUR/1Y" else q
            for q in snapshot.market.raw_quotes
        ),
    )
    session.update_market(bumped_market)
    after_market = session.run(return_cubes=False)
    assert after_market.metadata["rebuild_counts"] == {"market": 2, "portfolio": 1, "config": 1}

    session.update_config(num_paths=16)
    after_config = session.run(return_cubes=False)
    assert after_config.metadata["rebuild_counts"] == {"market": 2, "portfolio": 1, "config": 2}

    session.update_portfolio(
        add=[
            Trade(
                trade_id="FXFWD_PATCH_2",
                counterparty="CP_A",
                netting_set="NS_EUR",
                trade_type="FxForward",
                product=FXForward(pair="EURUSD", notional=1_500_000, strike=1.12, maturity_years=1.5, buy_base=False),
            )
        ]
    )
    after_portfolio = session.run(return_cubes=False)
    assert after_portfolio.metadata["rebuild_counts"] == {"market": 2, "portfolio": 2, "config": 2}


def test_python_lgm_adapter_native_only_error_is_explicit():
    snapshot = _make_snapshot(include_unsupported=True)
    adapter = PythonLgmAdapter(fallback_to_swig=False)

    try:
        adapter.run(snapshot, mapped=XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs, run_id="native-only")
    except EngineRunError as exc:
        text = str(exc)
        assert "native-only mode" in text
        assert "supported only through the ORE SWIG fallback" in text
        assert "UNSUPPORTED_1:EquityOption" in text
    else:  # pragma: no cover
        raise AssertionError("Expected EngineRunError")


def test_python_lgm_adapter_swig_unavailable_error_is_explicit():
    snapshot = _make_snapshot(include_unsupported=True)
    adapter = PythonLgmAdapter(fallback_to_swig=True)
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs

    with patch("pythonore.runtime.runtime.ORESwigAdapter", side_effect=RuntimeError("swig missing")):
        try:
            adapter.run(snapshot, mapped=mapped, run_id="hybrid")
        except EngineRunError as exc:
            text = str(exc)
            assert "ORE SWIG fallback" in text
            assert "SWIG adapter unavailable" in text
            assert "UNSUPPORTED_1:EquityOption" in text
        else:  # pragma: no cover
            raise AssertionError("Expected EngineRunError")


def test_hybrid_fallback_routes_entire_netting_set_to_swig():
    snapshot = _make_snapshot(include_unsupported=True)
    unrelated_native_trade = replace(
        snapshot.portfolio.trades[0],
        trade_id="IRS_OTHER_NETTING_SET",
        netting_set="NS_OTHER",
    )
    snapshot = replace(
        snapshot,
        portfolio=Portfolio(trades=(*snapshot.portfolio.trades, unrelated_native_trade)),
        netting=NettingConfig(),
        collateral=CollateralConfig(),
        config=replace(snapshot.config, analytics=("CVA",), num_paths=16),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    swig_calls = []

    class RecordingSwigAdapter:
        def run(self, partial_snapshot, *, mapped, run_id):
            swig_calls.append(
                {
                    "trade_ids": tuple(trade.trade_id for trade in partial_snapshot.portfolio.trades),
                    "run_id": run_id,
                }
            )
            return XVAResult(
                run_id=run_id,
                pv_total=123.0,
                xva_total=10.0,
                xva_by_metric={"CVA": 10.0},
                exposure_by_netting_set={"NS_EUR": 321.0},
            )

    adapter = PythonLgmAdapter(fallback_to_swig=True)
    with patch("pythonore.runtime.runtime.ORESwigAdapter", RecordingSwigAdapter):
        result = adapter.run(snapshot, mapped=mapped, run_id="whole-netting-set-fallback")

    assert len(swig_calls) == 1
    assert set(swig_calls[0]["trade_ids"]) == {
        "IRS_DEMO_1",
        "FXFWD_DEMO_1",
        "UNSUPPORTED_1",
    }
    assert "IRS_OTHER_NETTING_SET" not in swig_calls[0]["trade_ids"]
    assert result.metadata["coverage"]["python_trades"] == 1
    assert result.metadata["coverage"]["fallback_trades"] == 3
    assert result.exposure_by_netting_set["NS_EUR"] == pytest.approx(321.0)


def test_native_runtime_keeps_fixed_ore_grid_without_trade_date_augmentation():
    snapshot = _make_snapshot(
        params={},
    )
    cashflow_trade = Trade(
        trade_id="CF_OFFGRID",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Cashflow",
        product=GenericProduct(payload={"trade_type": "Cashflow", "xml": _cashflow_trade_xml(payment_date="2027-09-08", amount=1000.0)}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(cashflow_trade,)),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            xml_buffers={
                "simulation.xml": _simulation_xml_with_grid("2,1Y"),
            },
        ),
    )
    result = XVAEngine.python_lgm_default(fallback_to_swig=False).create_session(snapshot).run(return_cubes=False)
    assert result.metadata["valuation_grid_size"] == 3
    assert result.metadata["grid_size"] >= 3


def test_python_lgm_default_is_native_only_by_default():
    engine = XVAEngine.python_lgm_default()
    assert engine.adapter.fallback_to_swig is False


def test_python_lgm_adapter_runs_direct_ore_sobol_on_xml_process_grid():
    pytest.importorskip("QuantLib")
    snapshot = _make_snapshot(
        params={
            "python.lgm_rng_mode": "ore_sobol_direct",
            "python.torch_device": "numpy",
            "python.progress": "N",
        }
    )
    simulation_xml = """
<Simulation>
  <Parameters>
    <Sequence>SobolBrownianBridge</Sequence>
    <Ordering>Steps</Ordering>
    <DirectionIntegers>JoeKuoD7</DirectionIntegers>
    <Grid>10,6M</Grid><Calendar>TARGET</Calendar><DayCounter>A365F</DayCounter>
    <TimeStepsPerYear>2</TimeStepsPerYear>
  </Parameters>
  <CrossAssetModel><DomesticCcy>EUR</DomesticCcy><InterestRateModels>
    <LGM ccy="EUR">
      <Volatility><TimeGrid/><InitialValue>0.01</InitialValue></Volatility>
      <Reversion><TimeGrid/><InitialValue>0.03</InitialValue></Reversion>
      <ParameterTransformation><ShiftHorizon>0</ShiftHorizon><Scaling>1</Scaling></ParameterTransformation>
    </LGM>
  </InterestRateModels></CrossAssetModel>
</Simulation>
""".strip()
    snapshot = replace(
        snapshot,
        portfolio=Portfolio(trades=(snapshot.portfolio.trades[0],)),
        config=replace(
            snapshot.config,
            num_paths=32,
            xml_buffers={"simulation.xml": simulation_xml},
        ),
    )

    result = XVAEngine.python_lgm_default(fallback_to_swig=False).create_session(snapshot).run()

    assert result.metadata["python_lgm_rng_mode"] == "ore_sobol_direct"
    assert float(result.pv_total) != 0.0


def test_direct_ore_sobol_rejects_unaligned_stochastic_fx_factors():
    snapshot = _make_snapshot()
    inputs = SimpleNamespace(stochastic_fx_pairs=("EUR/USD",), trade_specs=())
    with pytest.raises(EngineRunError, match="single-factor IR-only portfolios"):
        PythonLgmAdapter._validate_ore_sobol_direct_scope(snapshot, inputs)


def test_native_runtime_filters_past_cashflow_payments():
    snapshot = _make_snapshot()
    past_cashflow_trade = Trade(
        trade_id="CF_PAST",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Cashflow",
        product=GenericProduct(payload={"trade_type": "Cashflow", "xml": _cashflow_trade_xml(payment_date="2025-03-08", amount=1000.0)}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(past_cashflow_trade,)),
        config=replace(snapshot.config, analytics=("CVA",)),
    )
    result = XVAEngine.python_lgm_default(fallback_to_swig=False).create_session(snapshot).run(return_cubes=False)
    assert abs(float(result.pv_total)) <= 1.0e-12


def test_zero_cashflow_does_not_change_netted_cva_or_one_bp_sensitivity():
    snapshot = _make_snapshot()
    irs_trade = snapshot.portfolio.trades[0]
    zero_cashflow = Trade(
        trade_id="CF_ZERO",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Cashflow",
        product=GenericProduct(
            payload={
                "trade_type": "Cashflow",
                "xml": _cashflow_trade_xml(payment_date="2027-03-08", amount=0.0),
            }
        ),
    )
    base_config = replace(
        snapshot.config,
        analytics=("CVA",),
        num_paths=64,
        params={"python.lgm_rng_mode": "numpy"},
    )
    common = replace(
        snapshot,
        netting=NettingConfig(),
        collateral=CollateralConfig(),
        config=base_config,
    )
    swap_only = replace(common, portfolio=Portfolio(trades=(irs_trade,)))
    swap_and_zero = replace(common, portfolio=Portfolio(trades=(irs_trade, zero_cashflow)))
    engine = XVAEngine.python_lgm_default(fallback_to_swig=False)

    def cva(case: XVASnapshot, shift: float = 0.0) -> float:
        params = dict(case.config.params)
        if shift:
            params["python.curve_node_shocks"] = {
                "discount": {"EUR": {"node_times": [5.0], "node_shifts": [shift]}}
            }
        bumped = replace(case, config=replace(case.config, params=params))
        result = engine.create_session(bumped).run(return_cubes=False)
        return float(result.xva_by_metric["CVA"])

    swap_cva = cva(swap_only)
    swap_up_cva = cva(swap_only, 1.0e-4)
    swap_down_cva = cva(swap_only, -1.0e-4)
    mixed_cva = cva(swap_and_zero)
    mixed_up_cva = cva(swap_and_zero, 1.0e-4)
    mixed_down_cva = cva(swap_and_zero, -1.0e-4)

    assert mixed_cva == pytest.approx(swap_cva, abs=1.0e-10)
    assert mixed_up_cva == pytest.approx(swap_up_cva, abs=1.0e-10)
    assert mixed_down_cva == pytest.approx(swap_down_cva, abs=1.0e-10)
    swap_sensitivity = (swap_up_cva - swap_down_cva) / 2.0
    mixed_sensitivity = (mixed_up_cva - mixed_down_cva) / 2.0
    assert mixed_sensitivity == pytest.approx(swap_sensitivity, abs=1.0e-10)


def test_generic_cashflow_state_returns_empty_live_flows_for_fully_past_payment():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CF_PAST_DIRECT",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Cashflow",
        product=GenericProduct(payload={"trade_type": "Cashflow", "xml": _cashflow_trade_xml(payment_date="2025-03-08", amount=1000.0)}),
    )
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    state = adapter._build_generic_cashflow_state(trade, snapshot)

    assert state is not None
    assert np.asarray(state["pay_time"], dtype=float).size == 0
    assert np.asarray(state["amount"], dtype=float).size == 0


def test_generic_cashflow_state_supports_multiple_payments_and_filters_past_nodes():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CF_MULTI_DIRECT",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Cashflow",
        product=GenericProduct(
            payload={
                "trade_type": "Cashflow",
                "xml": _cashflow_trade_xml_multi(
                    payments=[("2025-03-08", 1000.0), ("2026-09-08", 1500.0), ("2027-03-08", 2500.0)],
                    currency="USD",
                ),
            }
        ),
    )
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    state = adapter._build_generic_cashflow_state(trade, snapshot)

    assert state is not None
    assert state["ccy"] == "USD"
    np.testing.assert_allclose(np.asarray(state["amount"], dtype=float), np.array([1500.0, 2500.0], dtype=float))
    assert np.asarray(state["pay_time"], dtype=float).size == 2
    assert np.all(np.asarray(state["pay_time"], dtype=float) > 0.0)


def test_generic_rate_swap_builder_supports_cashflow_legs():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="SWAP_CASHFLOW_LEG",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swap",
        product=GenericProduct(
            payload={
                "trade_type": "Swap",
                "xml": _generic_cashflow_leg_swap_trade_xml(
                    payments=[("2025-03-08", 1000.0), ("2027-03-08", 2500.0)],
                    currency="USD",
                    payer=True,
                ),
            }
        ),
    )
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    state = adapter._build_generic_rate_swap_legs(trade, snapshot)

    assert state is not None
    assert len(state["rate_legs"]) == 1
    leg = state["rate_legs"][0]
    assert leg["kind"] == "CASHFLOW"
    assert leg["ccy"] == "USD"
    np.testing.assert_allclose(np.asarray(leg["amount"], dtype=float), np.array([-2500.0], dtype=float))
    assert np.asarray(leg["pay_time"], dtype=float).size == 1


def test_generic_rate_swap_builder_drops_fully_past_coupons():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="GENERIC_SWAP_FILTER",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_rate_swap_trade_xml()}),
    )
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    state = adapter._build_generic_rate_swap_legs(trade, snapshot)

    assert state is not None
    assert state["rate_legs"]
    for leg in state["rate_legs"]:
        pay = np.asarray(leg["pay_time"], dtype=float)
        assert pay.size > 0
        assert np.all(pay >= -1.0e-12)


def test_native_runtime_emits_progress_logs(capsys):
    snapshot = _make_snapshot(params={"python.progress": "Y", "python.progress_bar": "N", "python.progress_log_interval": 1})
    XVAEngine.python_lgm_default(fallback_to_swig=False).create_session(snapshot).run(return_cubes=False)
    err = capsys.readouterr().err
    assert "extracting runtime inputs" in err
    assert "support classification:" in err
    assert "native pricing:" in err
    assert "run complete:" in err


def test_native_runtime_auto_lgm_calibration_does_not_fall_back_to_ore_subprocess():
    snapshot = _make_snapshot(params={"python.lgm_param_source": "auto"})
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()
    runtime_params = {
        "alpha_times": np.array([], dtype=float),
        "alpha_values": np.array([0.01], dtype=float),
        "kappa_times": np.array([], dtype=float),
        "kappa_values": np.array([0.03], dtype=float),
        "shift": 0.0,
        "scaling": 1.0,
    }
    snapshot = replace(
        snapshot,
        config=replace(
            snapshot.config,
            source_meta=SimpleNamespace(path="/tmp/fake/ore.xml"),
        ),
    )
    xml = {"simulation.xml": _simulation_xml_with_grid("4,6M")}
    fake_root = ET.fromstring(
        """
<ORE>
  <Setup>
    <Parameter name="marketDataFile">market.txt</Parameter>
    <Parameter name="curveConfigFile">curve.xml</Parameter>
    <Parameter name="conventionsFile">conv.xml</Parameter>
    <Parameter name="marketConfigFile">todaysmarket.xml</Parameter>
    <Parameter name="outputPath">Output</Parameter>
  </Setup>
  <Analytics>
    <Analytic type="simulation">
      <Parameter name="simulationConfigFile">simulation.xml</Parameter>
    </Analytic>
  </Analytics>
</ORE>
""".strip()
    )
    with patch.object(adapter, "_is_ore_case_snapshot", return_value=True), patch(
        "pythonore.runtime.runtime.ET.parse",
        return_value=SimpleNamespace(getroot=lambda: fake_root),
    ), patch.object(
        adapter._ore_snapshot_mod,
        "_resolve_case_dirs",
        return_value=(Path("/tmp/fake/ore.xml"), fake_root, Path("/tmp/fake/Input")),
    ), patch.object(
        adapter._ore_snapshot_mod,
        "_resolve_ore_path",
        side_effect=lambda rel, base: Path(base) / str(rel or "missing"),
    ), patch.object(
        adapter._ore_snapshot_mod,
        "_resolve_output_ore_path",
        return_value=Path("/tmp/fake/Output"),
    ), patch.object(
        adapter._ore_snapshot_mod,
        "calibrate_lgm_params_in_python",
        return_value=runtime_params,
    ) as py_cal, patch.object(
        adapter._ore_snapshot_mod,
        "calibrate_lgm_params_via_ore",
        side_effect=AssertionError("ORE calibration subprocess should not run in auto mode"),
    ):
        params, source = adapter._parse_model_params(xml, "EUR", snapshot)
    assert source == "calibration"
    assert float(np.asarray(params["alpha_values"], dtype=float)[0]) == 0.01
    py_cal.assert_called()


def test_native_runtime_fails_fast_on_trade_nan():
    snapshot = _make_snapshot()
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    with patch.object(PythonLgmAdapter, "_price_fx_forward", return_value=np.full((2, 8), np.nan)):
        try:
            adapter.run(snapshot, mapped=mapped, run_id="nan-fast-fail")
        except EngineRunError as exc:
            assert "NaN detected in native trade pricing" in str(exc)
            assert "FXFWD_DEMO_1" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("Expected EngineRunError")


def test_native_runtime_supports_generic_cashflow_capfloor_and_swaption():
    snapshot = _make_snapshot()
    trades = (
        Trade(
            trade_id="CF_NATIVE",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="Cashflow",
            product=GenericProduct(payload={"trade_type": "Cashflow", "xml": _cashflow_trade_xml(payment_date="2027-03-08", amount=5000.0)}),
        ),
        Trade(
            trade_id="CAP_NATIVE",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="CapFloor",
            product=GenericProduct(payload={"trade_type": "CapFloor", "xml": _generic_capfloor_trade_xml()}),
        ),
        Trade(
            trade_id="SWO_NATIVE",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="Swaption",
            product=GenericProduct(payload={"trade_type": "Swaption", "xml": _generic_swaption_trade_xml()}),
        ),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=trades),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")},
        ),
    )
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    with patch.object(adapter._ir_options_mod, "capfloor_npv_paths", return_value=np.zeros((5, snapshot.config.num_paths))), patch.object(
        adapter._ir_options_mod,
        "bermudan_npv_paths",
        return_value=np.zeros((5, snapshot.config.num_paths)),
    ):
        result = adapter.run(snapshot, mapped=XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs, run_id="generic-native")
    coverage = result.metadata["coverage"]
    assert coverage["fallback_trades"] == 0
    assert coverage["unsupported"] == []


def test_input_only_capfloor_loads_named_forward_curve_from_active_market_config():
    input_dir = Path(__file__).resolve().parents[1] / "Examples" / "Exposure" / "Input"
    snapshot = XVALoader.from_files(str(input_dir), ore_file="ore_capfloor.xml")
    snapshot = replace(
        snapshot,
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            num_paths=32,
            params={
                **snapshot.config.params,
                "python.curve_fit_mode": "ore_fit",
                "python.strict_ore_inputs": "Y",
                "python.use_ore_output_curves": "N",
                "python.use_ore_output_lgm_params": "N",
                "python.lgm_param_source": "python",
            },
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    result = adapter.run(snapshot, mapped=mapped, run_id="capfloor-input-only-forward-curve")

    assert result.metadata["coverage"]["unsupported"] == []
    assert result.metadata["input_provenance"]["market"] == "ore_quote_fit"
    assert "CVA" in result.xva_by_metric
    # This fixture has no own default name or funding curves, so the additional
    # report amounts remain zero despite any internally available estimates.
    for values in result.metadata["xva_by_netting_set"].values():
        assert values["DVA"] == 0.0
        assert values["FBA"] == 0.0
        assert values["FCA"] == 0.0

    inputs = adapter._extract_inputs(snapshot, mapped)
    # Today's Market maps CPTY_B onto the CPTY_A default curve. The raw
    # quotes are therefore shared, rather than falling back to Python's 2%
    # generic hazard rate for the unquoted alias.
    assert np.array_equal(inputs.hazard_rates["CPTY_B"], inputs.hazard_rates["CPTY_A"])
    assert inputs.recovery_rates["CPTY_B"] == inputs.recovery_rates["CPTY_A"] == 0.4
    ctx = SimpleNamespace(snapshot=snapshot, inputs=inputs)
    cap = next(spec for spec in inputs.trade_specs if spec.trade.trade_id == "cap_01")
    terms = _market_capfloor_terms(adapter, cap, ctx)
    assert terms is not None
    # Independent fresh ORE flow report: fixing 2016-03-21, strike 3%,
    # normal optionlet vol 0.0074275701 and forward 0.0077250894.
    assert abs(float(terms["volatilities"][1]) - 0.0074275701) < 3.0e-6
    assert abs(float(terms["target_forwards"][1]) - 0.0077250894) < 2.0e-7
    # ORE npv.csv gives -33,040.494949 USD; raw-input-only Python is within $100.
    assert abs(market_capfloor_t0_value(adapter, cap, ctx) - (-33040.494949)) < 100.0

    with patch(
        "pythonore.runtime.lgm.products.capfloor_market._stripped_optionlet_surface",
        return_value=None,
    ):
        with pytest.raises(EngineRunError, match="Cannot build optionlet volatilities"):
            adapter.run(snapshot, mapped=mapped, run_id="capfloor-missing-optionlet-surface")


def test_input_only_mixed_rates_fx_emits_ore_survival_weighted_fva_decompositions():
    input_dir = Path(__file__).resolve().parents[1] / "Examples" / "ExposureWithCollateral" / "Input"
    snapshot = XVALoader.from_files(str(input_dir), ore_file="ore.xml")
    snapshot = replace(
        snapshot,
        config=replace(
            snapshot.config,
            # Native ORE still calculates DVA/FVA report fields from configured
            # names and curves even though those analytics switches are N.
            analytics=("CVA",),
            num_paths=8,
            params={
                **snapshot.config.params,
                "python.curve_fit_mode": "ore_fit",
                "python.strict_ore_inputs": "Y",
                "python.use_ore_output_curves": "N",
                "python.use_ore_output_lgm_params": "N",
                "python.lgm_param_source": "python",
                "python.lgm_rng_mode": "ore_sobol_bridge",
            },
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    result = adapter.run(snapshot, mapped=mapped, run_id="mixed-rates-fx-fva-decomposition")

    assert result.metadata["coverage"]["unsupported"] == []
    values = result.metadata["xva_by_netting_set"]["CPTY_A"]
    assert math.isfinite(float(values["t0_npv"]))
    for field in ("FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP", "FBAexAllSP", "FCAexAllSP"):
        assert math.isfinite(float(values[field]))
    assert values["FBAexOwnSP"] != values["FBAexAllSP"]
    assert values["FCAexOwnSP"] != values["FCAexAllSP"]
    assert "DVA" in result.xva_by_metric
    assert "FVA" in result.xva_by_metric
    assert values["DVA"] != 0.0
    assert values["FBA"] != 0.0
    assert values["FCA"] != 0.0


def test_native_runtime_fva_uses_explicit_funding_curves_from_market_overlay():
    runtime = RuntimeConfig(
        xva_analytic=XVAAnalyticConfig(
            dva_name="BANK",
            fva_borrowing_curve="BANK_BORROW",
            fva_lending_curve="BANK_LEND",
        )
    )
    snapshot = _make_snapshot(runtime=runtime)
    trades = (
        Trade(
            trade_id="CF_POS",
            counterparty="CP_A",
            netting_set="NS_POS",
            trade_type="Cashflow",
            product=GenericProduct(
                payload={
                    "trade_type": "Cashflow",
                    "xml": _cashflow_trade_xml(payment_date="2028-03-08", amount=1000.0),
                }
            ),
        ),
        Trade(
            trade_id="CF_NEG",
            counterparty="CP_A",
            netting_set="NS_NEG",
            trade_type="Cashflow",
            product=GenericProduct(
                payload={
                    "trade_type": "Cashflow",
                    "xml": _cashflow_trade_xml(payment_date="2028-03-08", amount=-700.0),
                }
            ),
        ),
    )
    funding_quotes = (
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2Y", value=0.0100),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_BORROW/A365F/1Y", value=0.0300),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_BORROW/A365F/2Y", value=0.0300),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_LEND/A365F/1Y", value=0.0050),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_LEND/A365F/2Y", value=0.0050),
        MarketQuote(date="2026-03-08", key="ZERO/YIELD_SPREAD/EUR/BANK_BORROW/1Y", value=0.0200),
        MarketQuote(date="2026-03-08", key="ZERO/YIELD_SPREAD/EUR/BANK_LEND/1Y", value=-0.0050),
    )
    snapshot = replace(
        snapshot,
        market=replace(snapshot.market, raw_quotes=tuple(snapshot.market.raw_quotes) + funding_quotes),
        portfolio=replace(snapshot.portfolio, trades=trades),
        netting=NettingConfig(
            netting_sets={
                "NS_POS": NettingSet(netting_set_id="NS_POS", counterparty="CP_A", active_csa=False, csa_currency="EUR"),
                "NS_NEG": NettingSet(netting_set_id="NS_NEG", counterparty="CP_A", active_csa=False, csa_currency="EUR"),
            }
        ),
        collateral=CollateralConfig(
            balances=(
                CollateralBalance(netting_set_id="NS_POS", currency="EUR"),
                CollateralBalance(netting_set_id="NS_NEG", currency="EUR"),
            )
        ),
        config=replace(
            snapshot.config,
            analytics=("FVA",),
            num_paths=4,
            horizon_years=2,
            runtime=runtime,
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("1Y,2Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    result = adapter.run(snapshot, mapped=mapped, run_id="funding-curves-fva")
    inputs = adapter._extract_inputs(snapshot, mapped)

    cube = result.cube("exposure_cube").payload
    times = np.asarray(cube["NS_POS"]["times"], dtype=float)
    assert times[0] == 0.0
    assert times[-1] >= 2.0 - 1.0e-12
    epe = sum(np.asarray(cube[ns]["closeout_epe"], dtype=float) for ns in ("NS_POS", "NS_NEG"))
    ene = sum(np.asarray(cube[ns]["closeout_ene"], dtype=float) for ns in ("NS_POS", "NS_NEG"))
    q_c = (
        np.asarray([inputs.survival_curves["CP_A"](float(t)) for t in times], dtype=float)
        if "CP_A" in inputs.survival_curves
        else adapter._irs_utils.survival_probability_from_hazard(times, inputs.hazard_times["CP_A"], inputs.hazard_rates["CP_A"])
    )
    q_b = (
        np.asarray([inputs.survival_curves["BANK"](float(t)) for t in times], dtype=float)
        if "BANK" in inputs.survival_curves
        else adapter._irs_utils.survival_probability_from_hazard(times, inputs.hazard_times["BANK"], inputs.hazard_rates["BANK"])
    )
    assert inputs.funding_borrow_curve is not None
    assert inputs.funding_lend_curve is not None
    p_ois = inputs.xva_discount_curve or inputs.discount_curves["EUR"]
    p_borrow = inputs.funding_borrow_curve
    p_lend = inputs.funding_lend_curve
    df_ois = np.asarray([p_ois(float(t)) for t in times], dtype=float)
    df_borrow = np.asarray([p_borrow(float(t)) for t in times], dtype=float)
    df_lend = np.asarray([p_lend(float(t)) for t in times], dtype=float)
    surv_joint = q_c[:-1] * q_b[:-1]
    expected_fca = float(np.sum(surv_joint * epe[1:] * (df_borrow[:-1] / df_borrow[1:] - df_ois[:-1] / df_ois[1:])))
    expected_fba = float(np.sum(surv_joint * ene[1:] * (df_lend[:-1] / df_lend[1:] - df_ois[:-1] / df_ois[1:])))

    assert math.isclose(float(result.xva_by_metric["FCA"]), expected_fca, rel_tol=0.0, abs_tol=1.0e-10)
    assert math.isclose(float(result.xva_by_metric["FBA"]), expected_fba, rel_tol=0.0, abs_tol=1.0e-10)
    assert math.isclose(float(result.xva_by_metric["FVA"]), expected_fba + expected_fca, rel_tol=0.0, abs_tol=1.0e-10)
    assert float(result.xva_by_metric["FCA"]) > 0.0
    assert float(result.xva_by_metric["FBA"]) < 0.0


def test_native_runtime_fva_with_mpor_uses_closeout_exposure_after_csa_thresholds():
    runtime = RuntimeConfig(
        xva_analytic=XVAAnalyticConfig(
            dva_name="BANK",
            fva_borrowing_curve="BANK_BORROW",
            fva_lending_curve="BANK_LEND",
            collateral_calculation_type="NoLag",
        )
    )
    snapshot = _make_snapshot(runtime=runtime)
    trades = (
        Trade(
            trade_id="CF_POS_MPOR_FVA",
            counterparty="CP_A",
            netting_set="NS_POS_MPOR",
            trade_type="Cashflow",
            product=GenericProduct(
                payload={
                    "trade_type": "Cashflow",
                    "xml": _cashflow_trade_xml(payment_date="2028-03-08", amount=1000.0),
                }
            ),
        ),
        Trade(
            trade_id="CF_NEG_MPOR_FVA",
            counterparty="CP_A",
            netting_set="NS_NEG_MPOR",
            trade_type="Cashflow",
            product=GenericProduct(
                payload={
                    "trade_type": "Cashflow",
                    "xml": _cashflow_trade_xml(payment_date="2028-03-08", amount=-700.0),
                }
            ),
        ),
    )
    funding_quotes = (
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2Y", value=0.0100),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_BORROW/A365F/1Y", value=0.0300),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_BORROW/A365F/2Y", value=0.0300),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_LEND/A365F/1Y", value=0.0050),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_LEND/A365F/2Y", value=0.0050),
        MarketQuote(date="2026-03-08", key="ZERO/YIELD_SPREAD/EUR/BANK_BORROW/1Y", value=0.0200),
        MarketQuote(date="2026-03-08", key="ZERO/YIELD_SPREAD/EUR/BANK_LEND/1Y", value=-0.0050),
    )
    snapshot = replace(
        snapshot,
        market=replace(snapshot.market, raw_quotes=tuple(snapshot.market.raw_quotes) + funding_quotes),
        portfolio=replace(snapshot.portfolio, trades=trades),
        netting=NettingConfig(
            netting_sets={
                "NS_POS_MPOR": NettingSet(
                    netting_set_id="NS_POS_MPOR",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="EUR",
                    threshold_receive=100.0,
                    threshold_pay=100.0,
                    mta_receive=25.0,
                    mta_pay=25.0,
                ),
                "NS_NEG_MPOR": NettingSet(
                    netting_set_id="NS_NEG_MPOR",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="EUR",
                    threshold_receive=100.0,
                    threshold_pay=100.0,
                    mta_receive=25.0,
                    mta_pay=25.0,
                ),
            }
        ),
        collateral=CollateralConfig(
            balances=(
                CollateralBalance(netting_set_id="NS_POS_MPOR", currency="EUR"),
                CollateralBalance(netting_set_id="NS_NEG_MPOR", currency="EUR"),
            )
        ),
        config=replace(
            snapshot.config,
            analytics=("FVA",),
            num_paths=4,
            horizon_years=2,
            runtime=runtime,
            params={**snapshot.config.params, "python.mpor_source_override": "1Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("6M,1Y,18M,2Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    result = adapter.run(snapshot, mapped=mapped, run_id="funding-curves-csa-mpor")
    inputs = adapter._extract_inputs(snapshot, mapped)
    cube = result.cube("exposure_cube").payload
    times = np.asarray(cube["NS_POS_MPOR"]["times"], dtype=float)
    q_c = (
        np.asarray([inputs.survival_curves["CP_A"](float(t)) for t in times], dtype=float)
        if "CP_A" in inputs.survival_curves
        else adapter._irs_utils.survival_probability_from_hazard(times, inputs.hazard_times["CP_A"], inputs.hazard_rates["CP_A"])
    )
    q_b = (
        np.asarray([inputs.survival_curves["BANK"](float(t)) for t in times], dtype=float)
        if "BANK" in inputs.survival_curves
        else adapter._irs_utils.survival_probability_from_hazard(times, inputs.hazard_times["BANK"], inputs.hazard_rates["BANK"])
    )
    assert inputs.funding_borrow_curve is not None
    assert inputs.funding_lend_curve is not None
    p_ois = inputs.xva_discount_curve or inputs.discount_curves["EUR"]
    df_ois = np.asarray([p_ois(float(t)) for t in times], dtype=float)
    df_borrow = np.asarray([inputs.funding_borrow_curve(float(t)) for t in times], dtype=float)
    df_lend = np.asarray([inputs.funding_lend_curve(float(t)) for t in times], dtype=float)
    dcf_borrow = df_borrow[:-1] / df_borrow[1:] - df_ois[:-1] / df_ois[1:]
    dcf_lend = df_lend[:-1] / df_lend[1:] - df_ois[:-1] / df_ois[1:]
    surv_joint = q_c[:-1] * q_b[:-1]

    closeout_epe = sum(np.asarray(cube[ns]["closeout_epe"], dtype=float) for ns in ("NS_POS_MPOR", "NS_NEG_MPOR"))
    closeout_ene = sum(np.asarray(cube[ns]["closeout_ene"], dtype=float) for ns in ("NS_POS_MPOR", "NS_NEG_MPOR"))
    valuation_epe = sum(np.asarray(cube[ns]["valuation_epe"], dtype=float) for ns in ("NS_POS_MPOR", "NS_NEG_MPOR"))
    valuation_ene = sum(np.asarray(cube[ns]["valuation_ene"], dtype=float) for ns in ("NS_POS_MPOR", "NS_NEG_MPOR"))
    expected_fca = float(np.sum(surv_joint * closeout_epe[1:] * dcf_borrow))
    expected_fba = float(np.sum(surv_joint * closeout_ene[1:] * dcf_lend))
    valuation_fva = float(np.sum(surv_joint * valuation_epe[1:] * dcf_borrow) + np.sum(surv_joint * valuation_ene[1:] * dcf_lend))

    assert result.metadata["mpor_enabled"] is True
    assert max(float(x) for x in closeout_epe[1:]) > max(float(x) for x in valuation_epe[1:])
    assert math.isclose(float(result.xva_by_metric["FCA"]), expected_fca, rel_tol=0.0, abs_tol=1.0e-10)
    assert math.isclose(float(result.xva_by_metric["FBA"]), expected_fba, rel_tol=0.0, abs_tol=1.0e-10)
    assert math.isclose(float(result.xva_by_metric["FVA"]), expected_fba + expected_fca, rel_tol=0.0, abs_tol=1.0e-10)
    assert not math.isclose(float(result.xva_by_metric["FVA"]), valuation_fva, rel_tol=0.0, abs_tol=1.0e-8)


def test_native_runtime_fx_forward_fva_with_mpor_has_both_funding_sides():
    runtime = RuntimeConfig(
        xva_analytic=XVAAnalyticConfig(
            dva_name="BANK",
            fva_borrowing_curve="BANK_BORROW",
            fva_lending_curve="BANK_LEND",
        )
    )
    snapshot = _make_snapshot(runtime=runtime)
    trades = (
        Trade(
            trade_id="FXFWD_POS_MPOR_FVA",
            counterparty="CP_A",
            netting_set="NS_FXFWD_POS",
            trade_type="FxForward",
            product=FXForward(pair="EURUSD", notional=1_000_000.0, strike=1.0, maturity_years=2.0, buy_base=True),
        ),
        Trade(
            trade_id="FXFWD_NEG_MPOR_FVA",
            counterparty="CP_A",
            netting_set="NS_FXFWD_NEG",
            trade_type="FxForward",
            product=FXForward(pair="EURUSD", notional=1_000_000.0, strike=1.0, maturity_years=2.0, buy_base=False),
        ),
    )
    funding_quotes = (
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2Y", value=0.0100),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0300),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_BORROW/A365F/1Y", value=0.0300),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_BORROW/A365F/2Y", value=0.0300),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_LEND/A365F/1Y", value=0.0050),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/BANK_LEND/A365F/2Y", value=0.0050),
    )
    snapshot = replace(
        snapshot,
        market=replace(snapshot.market, raw_quotes=tuple(snapshot.market.raw_quotes) + funding_quotes),
        portfolio=replace(snapshot.portfolio, trades=trades),
        netting=NettingConfig(
            netting_sets={
                "NS_FXFWD_POS": NettingSet(
                    netting_set_id="NS_FXFWD_POS",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="EUR",
                    threshold_receive=1_000.0,
                    threshold_pay=1_000.0,
                ),
                "NS_FXFWD_NEG": NettingSet(
                    netting_set_id="NS_FXFWD_NEG",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="EUR",
                    threshold_receive=1_000.0,
                    threshold_pay=1_000.0,
                ),
            }
        ),
        collateral=CollateralConfig(
            balances=(
                CollateralBalance(netting_set_id="NS_FXFWD_POS", currency="EUR"),
                CollateralBalance(netting_set_id="NS_FXFWD_NEG", currency="EUR"),
            )
        ),
        config=replace(
            snapshot.config,
            analytics=("FVA",),
            num_paths=8,
            horizon_years=2,
            runtime=runtime,
            params={**snapshot.config.params, "python.mpor_source_override": "1Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("6M,1Y,18M,2Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    result = adapter.run(snapshot, mapped=mapped, run_id="fx-forward-fva-csa-mpor")
    inputs = adapter._extract_inputs(snapshot, mapped)
    cube = result.cube("exposure_cube").payload
    times = np.asarray(cube["NS_FXFWD_POS"]["times"], dtype=float)
    q_c = (
        np.asarray([inputs.survival_curves["CP_A"](float(t)) for t in times], dtype=float)
        if "CP_A" in inputs.survival_curves
        else adapter._irs_utils.survival_probability_from_hazard(times, inputs.hazard_times["CP_A"], inputs.hazard_rates["CP_A"])
    )
    q_b = (
        np.asarray([inputs.survival_curves["BANK"](float(t)) for t in times], dtype=float)
        if "BANK" in inputs.survival_curves
        else adapter._irs_utils.survival_probability_from_hazard(times, inputs.hazard_times["BANK"], inputs.hazard_rates["BANK"])
    )
    assert inputs.funding_borrow_curve is not None
    assert inputs.funding_lend_curve is not None
    p_ois = inputs.xva_discount_curve or inputs.discount_curves["EUR"]
    df_ois = np.asarray([p_ois(float(t)) for t in times], dtype=float)
    df_borrow = np.asarray([inputs.funding_borrow_curve(float(t)) for t in times], dtype=float)
    df_lend = np.asarray([inputs.funding_lend_curve(float(t)) for t in times], dtype=float)
    closeout_epe = sum(np.asarray(cube[ns]["closeout_epe"], dtype=float) for ns in ("NS_FXFWD_POS", "NS_FXFWD_NEG"))
    closeout_ene = sum(np.asarray(cube[ns]["closeout_ene"], dtype=float) for ns in ("NS_FXFWD_POS", "NS_FXFWD_NEG"))
    expected_fca = float(np.sum(q_c[:-1] * q_b[:-1] * closeout_epe[1:] * (df_borrow[:-1] / df_borrow[1:] - df_ois[:-1] / df_ois[1:])))
    expected_fba = float(np.sum(q_c[:-1] * q_b[:-1] * closeout_ene[1:] * (df_lend[:-1] / df_lend[1:] - df_ois[:-1] / df_ois[1:])))

    assert result.metadata["mpor_enabled"] is True
    assert max(float(x) for x in closeout_epe) > 0.0
    assert max(float(x) for x in closeout_ene) > 0.0
    assert math.isclose(float(result.xva_by_metric["FCA"]), expected_fca, rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(float(result.xva_by_metric["FBA"]), expected_fba, rel_tol=0.0, abs_tol=1.0e-8)
    assert float(result.xva_by_metric["FCA"]) > 0.0
    assert float(result.xva_by_metric["FBA"]) < 0.0


def test_zero_threshold_csa_uses_sticky_mpor_closeout_not_same_day_valuation():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CF_ZERO_THRESHOLD_MPOR",
        counterparty="CP_A",
        netting_set="NS_MPOR",
        trade_type="Cashflow",
        product=GenericProduct(
            payload={
                "trade_type": "Cashflow",
                "xml": _cashflow_trade_xml(payment_date="2028-03-08", amount=1000.0),
            }
        ),
    )
    base_snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_MPOR": NettingSet(
                    netting_set_id="NS_MPOR",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="EUR",
                    threshold_pay=0.0,
                    threshold_receive=0.0,
                    mta_pay=0.0,
                    mta_receive=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_MPOR", currency="EUR"),)
        ),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            num_paths=4,
            horizon_years=2,
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("6M,1Y,18M,2Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(base_snapshot).state.mapped_inputs

    adapter_no_mpor = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    no_mpor = adapter_no_mpor.run(base_snapshot, mapped=mapped, run_id="zero-threshold-no-mpor")
    no_mpor_profile = no_mpor.exposure_profiles_by_netting_set["NS_MPOR"]
    assert no_mpor.metadata["mpor_enabled"] is False
    assert max(abs(float(x)) for x in no_mpor_profile["valuation_epe"][1:]) <= 1.0e-10
    assert max(abs(float(x)) for x in no_mpor_profile["closeout_epe"][1:]) <= 1.0e-10

    mpor_snapshot = replace(
        base_snapshot,
        config=replace(
            base_snapshot.config,
            params={
                **base_snapshot.config.params,
                "python.mpor_source_override": "1Y",
                "python.store_npv_cube_paths": "Y",
            },
        ),
    )
    mapped_mpor = XVAEngine(adapter=DeterministicToyAdapter()).create_session(mpor_snapshot).state.mapped_inputs
    adapter_mpor = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with_mpor = adapter_mpor.run(mpor_snapshot, mapped=mapped_mpor, run_id="zero-threshold-with-mpor")
    mpor_profile = with_mpor.exposure_profiles_by_netting_set["NS_MPOR"]

    assert with_mpor.metadata["mpor_enabled"] is True
    assert with_mpor.metadata["mpor_source"] == "python.mpor_source_override"
    assert with_mpor.metadata["mpor_days"] == 252
    assert max(abs(float(x)) for x in mpor_profile["valuation_epe"][1:]) <= 1.0e-10
    assert max(float(x) for x in mpor_profile["closeout_epe"]) > 1.0
    npv_cube = with_mpor.cube("npv_cube").payload[trade.trade_id]
    closeout_npv_paths = np.asarray(npv_cube["closeout_npv_paths"], dtype=float)
    closeout_npv_xva_paths = np.asarray(npv_cube["closeout_npv_xva_paths"], dtype=float)
    sticky_closeout_npv_paths = np.asarray(npv_cube["sticky_closeout_npv_paths"], dtype=float)
    assert closeout_npv_paths.shape == closeout_npv_xva_paths.shape == (
        len(npv_cube["dates"]),
        base_snapshot.config.num_paths,
    )
    assert sticky_closeout_npv_paths.shape == closeout_npv_paths.shape
    assert npv_cube["closeout_dates"] == npv_cube["dates"]
    np.testing.assert_allclose(
        np.asarray(npv_cube["closeout_npv_mean"], dtype=float),
        np.mean(closeout_npv_paths, axis=1),
        rtol=0.0,
        atol=1.0e-12,
    )
    assert np.allclose(
        np.asarray(mpor_profile["closeout_times"], dtype=float),
        np.minimum(
            np.asarray(mpor_profile["times"], dtype=float) + 1.0,
            float(np.asarray(mpor_profile["times"], dtype=float)[-1]),
        ),
        atol=1.0e-12,
    )


def test_fx_forward_zero_threshold_csa_uses_sticky_mpor_closeout_interpolation():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="FXFWD_ZERO_THRESHOLD_MPOR",
        counterparty="CP_A",
        netting_set="NS_FX_MPOR",
        trade_type="FxForward",
        product=FXForward(pair="EURUSD", notional=1_000_000.0, strike=1.0, maturity_years=2.0, buy_base=True),
    )
    extra_quotes = (
        MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2Y", value=0.0100),
        MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0300),
    )
    base_snapshot = replace(
        snapshot,
        market=replace(snapshot.market, raw_quotes=tuple(snapshot.market.raw_quotes) + extra_quotes),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_FX_MPOR": NettingSet(
                    netting_set_id="NS_FX_MPOR",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="EUR",
                    threshold_pay=0.0,
                    threshold_receive=0.0,
                    mta_pay=0.0,
                    mta_receive=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_FX_MPOR", currency="EUR"),)
        ),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            num_paths=4,
            horizon_years=2,
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("6M,1Y,18M,2Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(base_snapshot).state.mapped_inputs
    adapter_no_mpor = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    no_mpor = adapter_no_mpor.run(base_snapshot, mapped=mapped, run_id="fx-zero-threshold-no-mpor")
    no_mpor_profile = no_mpor.exposure_profiles_by_netting_set["NS_FX_MPOR"]
    assert max(abs(float(x)) for x in no_mpor_profile["valuation_epe"]) <= 1.0e-10
    assert max(abs(float(x)) for x in no_mpor_profile["closeout_epe"]) <= 1.0e-10

    mpor_snapshot = replace(
        base_snapshot,
        config=replace(
            base_snapshot.config,
            params={**base_snapshot.config.params, "python.mpor_source_override": "1Y"},
        ),
    )
    mapped_mpor = XVAEngine(adapter=DeterministicToyAdapter()).create_session(mpor_snapshot).state.mapped_inputs
    adapter_mpor = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with_mpor = adapter_mpor.run(mpor_snapshot, mapped=mapped_mpor, run_id="fx-zero-threshold-with-mpor")
    mpor_profile = with_mpor.exposure_profiles_by_netting_set["NS_FX_MPOR"]
    npv_cube = with_mpor.cube("npv_cube").payload["FXFWD_ZERO_THRESHOLD_MPOR"]

    assert with_mpor.metadata["mpor_enabled"] is True
    assert max(abs(float(x)) for x in mpor_profile["valuation_epe"]) <= 1.0e-10
    assert max(float(x) for x in mpor_profile["closeout_epe"]) > 1.0
    assert np.allclose(
        np.asarray(mpor_profile["closeout_times"], dtype=float),
        np.minimum(np.asarray(mpor_profile["times"], dtype=float) + 1.0, float(np.asarray(mpor_profile["times"], dtype=float)[-1])),
        atol=1.0e-12,
    )
    assert np.allclose(
        np.asarray(npv_cube["closeout_times"], dtype=float),
        np.minimum(np.asarray(npv_cube["times"], dtype=float) + 1.0, float(np.asarray(npv_cube["times"], dtype=float)[-1])),
        atol=1.0e-12,
    )
    assert not np.allclose(
        np.asarray(npv_cube["closeout_npv_mean"], dtype=float),
        np.asarray(npv_cube["npv_xva_mean"], dtype=float),
        atol=1.0e-10,
    )


def test_cross_currency_csa_threshold_is_converted_to_reporting_currency():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CF_USD_CSA_THRESHOLD",
        counterparty="CP_A",
        netting_set="NS_USD_CSA",
        trade_type="Swap",
        product=GenericProduct(
            payload={
                "trade_type": "Swap",
                "xml": _generic_cashflow_leg_swap_trade_xml(
                    payments=[("2027-03-09", 1000.0)],
                    currency="USD",
                ),
            }
        ),
    )
    market = replace(
        snapshot.market,
        raw_quotes=tuple(q for q in snapshot.market.raw_quotes if str(q.key).upper() != "FX/EUR/USD")
        + (
            MarketQuote(date="2026-03-08", key="FX/USD/EUR", value=0.5),
            MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2Y", value=0.0100),
            MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0100),
        ),
    )

    def _run_with_csa_currency(csa_currency: str):
        case = replace(
            snapshot,
            market=market,
            portfolio=replace(snapshot.portfolio, trades=(trade,)),
            netting=NettingConfig(
                netting_sets={
                    "NS_USD_CSA": NettingSet(
                        netting_set_id="NS_USD_CSA",
                        counterparty="CP_A",
                        active_csa=True,
                        csa_currency=csa_currency,
                        threshold_receive=100.0,
                        threshold_pay=100.0,
                        mta_receive=0.0,
                        mta_pay=0.0,
                    )
                }
            ),
            collateral=CollateralConfig(
                balances=(CollateralBalance(netting_set_id="NS_USD_CSA", currency=csa_currency),)
            ),
            config=replace(
                snapshot.config,
                analytics=("CVA",),
                num_paths=4,
                horizon_years=1,
                xml_buffers={"simulation.xml": _simulation_xml_with_grid("1Y")},
            ),
        )
        mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(case).state.mapped_inputs
        adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
        with patch.object(adapter, "_resolve_irs_pricing_backend", return_value=None):
            return adapter.run(case, mapped=mapped, run_id=f"csa-{csa_currency.lower()}-threshold")

    eur_csa = _run_with_csa_currency("EUR").exposure_profiles_by_netting_set["NS_USD_CSA"]
    usd_csa = _run_with_csa_currency("USD").exposure_profiles_by_netting_set["NS_USD_CSA"]
    # No call is made at t0; thresholds apply from the first future margin date.
    assert float(eur_csa["expected_collateral"][0]) == 0.0
    assert float(usd_csa["expected_collateral"][0]) == 0.0
    eur_residual = float(eur_csa["valuation_epe"][1])
    usd_residual = float(usd_csa["valuation_epe"][1])
    eur_collateral = float(eur_csa["expected_collateral"][1])
    usd_collateral = float(usd_csa["expected_collateral"][1])

    assert math.isclose(eur_residual, 100.0, rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(usd_residual, 50.0, rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(usd_collateral - eur_collateral, 50.0, rel_tol=0.0, abs_tol=1.0e-8)


def test_cross_currency_vm_balance_is_converted_to_reporting_currency():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CF_USD_VM_BALANCE",
        counterparty="CP_A",
        netting_set="NS_USD_VM",
        trade_type="Swap",
        product=GenericProduct(
            payload={
                "trade_type": "Swap",
                "xml": _generic_cashflow_leg_swap_trade_xml(
                    payments=[("2027-03-08", 1000.0)],
                    currency="USD",
                ),
            }
        ),
    )
    market = replace(
        snapshot.market,
        raw_quotes=tuple(q for q in snapshot.market.raw_quotes if str(q.key).upper() != "FX/EUR/USD")
        + (
            MarketQuote(date="2026-03-08", key="FX/USD/EUR", value=0.5),
            MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2Y", value=0.0100),
            MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0100),
        ),
    )

    def _run_with_vm(variation_margin: float):
        case = replace(
            snapshot,
            market=market,
            portfolio=replace(snapshot.portfolio, trades=(trade,)),
            netting=NettingConfig(
                netting_sets={
                    "NS_USD_VM": NettingSet(
                        netting_set_id="NS_USD_VM",
                        counterparty="CP_A",
                        active_csa=True,
                        csa_currency="USD",
                        threshold_receive=10_000.0,
                        threshold_pay=10_000.0,
                        mta_receive=0.0,
                        mta_pay=0.0,
                    )
                }
            ),
            collateral=CollateralConfig(
                balances=(
                    CollateralBalance(
                        netting_set_id="NS_USD_VM",
                        currency="USD",
                        variation_margin=variation_margin,
                    ),
                )
            ),
            config=replace(
                snapshot.config,
                analytics=("CVA",),
                num_paths=4,
                horizon_years=1,
                xml_buffers={"simulation.xml": _simulation_xml_with_grid("1Y")},
            ),
        )
        mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(case).state.mapped_inputs
        adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
        with patch.object(adapter, "_resolve_irs_pricing_backend", return_value=None):
            return adapter.run(case, mapped=mapped, run_id=f"usd-vm-{variation_margin:g}")

    no_vm = _run_with_vm(0.0).exposure_profiles_by_netting_set["NS_USD_VM"]
    usd_vm = _run_with_vm(100.0).exposure_profiles_by_netting_set["NS_USD_VM"]
    no_vm_epe = float(no_vm["valuation_epe"][0])
    usd_vm_epe = float(usd_vm["valuation_epe"][0])
    usd_vm_collateral = float(usd_vm["expected_collateral"][0])

    assert math.isclose(usd_vm_collateral, 50.0, rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(no_vm_epe - usd_vm_epe, 50.0, rel_tol=0.0, abs_tol=1.0e-8)
    assert not math.isclose(no_vm_epe - usd_vm_epe, 100.0, rel_tol=0.0, abs_tol=1.0e-8)


def test_native_runtime_handles_usd_digital_cmsspread_without_nan():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="DIGITAL_CMSSPREAD_NATIVE",
        counterparty="CP_A",
        netting_set="NS_USD",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_digital_cmsspread_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        market=replace(
            snapshot.market,
            raw_quotes=tuple(snapshot.market.raw_quotes)
            + (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/30Y", value=0.0315),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-LIBOR-6M/1Y/30Y", value=0.0330),
            ),
        ),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=replace(
            snapshot.netting,
            netting_sets={
                "NS_USD": NettingSet(
                    netting_set_id="NS_USD",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="USD",
                )
            },
        ),
        collateral=replace(
            snapshot.collateral,
            balances=(CollateralBalance(netting_set_id="NS_USD", currency="USD"),),
        ),
        config=replace(
            snapshot.config,
            base_currency="USD",
            analytics=("CVA",),
            xml_buffers={"simulation.xml": _simulation_xml_with_usd_grid("4,6M")},
        ),
    )
    result = XVAEngine.python_lgm_default(fallback_to_swig=False).create_session(snapshot).run(return_cubes=False)
    coverage = result.metadata["coverage"]
    assert coverage["fallback_trades"] == 0
    assert coverage["unsupported"] == []
    assert np.isfinite(float(result.pv_total))


def test_torch_generic_capfloor_matches_numpy_runtime():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CAP_TORCH_PARITY",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="CapFloor",
        product=GenericProduct(payload={"trade_type": "CapFloor", "xml": _generic_capfloor_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="capfloor-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="capfloor-torch")

    assert abs(float(torch_result.pv_total) - float(numpy_result.pv_total)) < 1.0e-8
    assert abs(float(torch_result.xva_by_metric.get("CVA", 0.0)) - float(numpy_result.xva_by_metric.get("CVA", 0.0))) < 1.0e-8


def test_torch_generic_rate_swap_matches_numpy_runtime_with_zero_threshold_csa_mpor():
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="SWAP_TORCH_MPOR_PARITY",
        counterparty="CP_A",
        netting_set="NS_SWAP_MPOR",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_rate_swap_trade_xml(end_date="2028-03-08")}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_SWAP_MPOR": NettingSet(
                    netting_set_id="NS_SWAP_MPOR",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="EUR",
                    threshold_receive=0.0,
                    threshold_pay=0.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_SWAP_MPOR", currency="EUR"),)
        ),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            num_paths=4,
            horizon_years=2,
            params={**snapshot.config.params, "python.mpor_source_override": "1Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("6M,1Y,18M,2Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="swap-mpor-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="swap-mpor-torch")

    numpy_profile = numpy_result.exposure_profiles_by_netting_set["NS_SWAP_MPOR"]
    torch_profile = torch_result.exposure_profiles_by_netting_set["NS_SWAP_MPOR"]
    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert numpy_result.metadata["mpor_enabled"] is True
    assert torch_result.metadata["mpor_enabled"] is True
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(
        float(torch_result.xva_by_metric.get("CVA", 0.0)),
        float(numpy_result.xva_by_metric.get("CVA", 0.0)),
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(torch_profile["closeout_epe"], dtype=float),
        np.asarray(numpy_profile["closeout_epe"], dtype=float),
        rtol=0.0,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


@pytest.mark.parametrize(
    ("ccy", "index_name", "quotes"),
    (
        (
            "USD",
            "USD-SOFR",
            (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0315),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-SOFR/1Y/2Y", value=0.0320),
                MarketQuote(date="2026-03-08", key="MM/RATE/USD/SOFR/0D/1D", value=0.0310),
            ),
        ),
        (
            "JPY",
            "JPY-TONAR",
            (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/JPY/2Y", value=0.0040),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/JPY/2D/1D/2Y", value=0.0045),
                MarketQuote(date="2026-03-08", key="MM/RATE/JPY/0D/1D", value=0.0038),
            ),
        ),
    ),
)
def test_torch_averaged_overnight_rate_swap_matches_numpy_runtime_with_csa_mpor(ccy, index_name, quotes):
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id=f"AVG_{ccy}_OIS_TORCH_MPOR_PARITY",
        counterparty="CP_A",
        netting_set="NS_AVG_OIS",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_averaged_overnight_rate_swap_trade_xml(ccy=ccy, index=index_name)}),
    )
    snapshot = replace(
        snapshot,
        market=replace(
            snapshot.market,
            raw_quotes=tuple(snapshot.market.raw_quotes)
            + tuple(quotes),
        ),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_AVG_OIS": NettingSet(
                    netting_set_id="NS_AVG_OIS",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency=ccy,
                    threshold_receive=0.0,
                    threshold_pay=0.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_AVG_OIS", currency=ccy),)
        ),
        config=replace(
            snapshot.config,
            base_currency=ccy,
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            params={**snapshot.config.params, "python.mpor_source_override": "2W", "python.store_npv_cube_paths": "Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_ccy_grid("3M,6M,9M,1Y", ccy)},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in specs if s.trade.trade_id == trade.trade_id)
    assert adapter._supports_torch_rate_swap(spec)

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id=f"avg-{ccy.lower()}-ois-mpor-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id=f"avg-{ccy.lower()}-ois-mpor-torch")

    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert "torch_rate_swap_exclusions" not in torch_result.metadata
    pv_abs_tol = max(1.0e-8, 1.0e-8 * abs(float(numpy_result.pv_total)))
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=1.0e-8, abs_tol=pv_abs_tol)
    assert math.isclose(
        float(torch_result.xva_by_metric.get("CVA", 0.0)),
        float(numpy_result.xva_by_metric.get("CVA", 0.0)),
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(torch_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        np.asarray(numpy_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


@pytest.mark.parametrize(
    ("ccy", "index_name", "quotes"),
    (
        (
            "USD",
            "USD-SOFR",
            (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0315),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-SOFR/1Y/2Y", value=0.0320),
                MarketQuote(date="2026-03-08", key="MM/RATE/USD/SOFR/0D/1D", value=0.0310),
            ),
        ),
        (
            "JPY",
            "JPY-TONAR",
            (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/JPY/2Y", value=0.0040),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/JPY/2D/1D/2Y", value=0.0045),
                MarketQuote(date="2026-03-08", key="MM/RATE/JPY/0D/1D", value=0.0038),
            ),
        ),
    ),
)
def test_torch_averaged_overnight_with_cutoff_matches_numpy_runtime(ccy, index_name, quotes):
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id=f"AVG_{ccy}_OIS_CUTOFF_TORCH_PARITY",
        counterparty="CP_A",
        netting_set="NS_AVG_OIS_CUTOFF",
        trade_type="Swap",
        product=GenericProduct(
            payload={
                "trade_type": "Swap",
                "xml": _generic_averaged_overnight_rate_swap_trade_xml(ccy=ccy, index=index_name, rate_cutoff=2),
            }
        ),
    )
    snapshot = replace(
        snapshot,
        market=replace(snapshot.market, raw_quotes=tuple(snapshot.market.raw_quotes) + tuple(quotes)),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_AVG_OIS_CUTOFF": NettingSet(
                    netting_set_id="NS_AVG_OIS_CUTOFF",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency=ccy,
                    threshold_receive=0.0,
                    threshold_pay=0.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_AVG_OIS_CUTOFF", currency=ccy),)
        ),
        config=replace(
            snapshot.config,
            base_currency=ccy,
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            params={**snapshot.config.params, "python.mpor_source_override": "2W", "python.store_npv_cube_paths": "Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_ccy_grid("3M,6M,9M,1Y", ccy)},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in specs if s.trade.trade_id == trade.trade_id)
    assert adapter._supports_torch_rate_swap(spec)

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id=f"avg-{ccy.lower()}-ois-cutoff-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id=f"avg-{ccy.lower()}-ois-cutoff-torch")

    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert "torch_rate_swap_exclusions" not in torch_result.metadata
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=1.0e-8, abs_tol=1.0e-8)
    np.testing.assert_allclose(
        np.asarray(torch_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        np.asarray(numpy_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


@pytest.mark.parametrize(
    ("ccy", "index_name", "quotes"),
    (
        (
            "USD",
            "USD-FEDFUNDS",
            (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0315),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/USD-FEDFUNDS/A360/2027-03-08", value=0.0310),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/USD-FEDFUNDS/A360/2028-03-08", value=0.0312),
                MarketQuote(date="2026-03-08", key="MM/RATE/USD/FEDFUNDS/0D/1D", value=0.0310),
            ),
        ),
        (
            "JPY",
            "JPY-TONAR",
            (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/JPY/2Y", value=0.0040),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/JPY/2D/1D/2Y", value=0.0045),
                MarketQuote(date="2026-03-08", key="MM/RATE/JPY/0D/1D", value=0.0038),
            ),
        ),
    ),
)
def test_torch_plain_overnight_rate_swap_matches_numpy_runtime(ccy, index_name, quotes):
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id=f"PLAIN_{ccy}_ON_TORCH_PARITY",
        counterparty="CP_A",
        netting_set="NS_PLAIN_ON",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_plain_overnight_rate_swap_trade_xml(ccy=ccy, index=index_name)}),
    )
    snapshot = replace(
        snapshot,
        market=replace(snapshot.market, raw_quotes=tuple(snapshot.market.raw_quotes) + tuple(quotes)),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_PLAIN_ON": NettingSet(
                    netting_set_id="NS_PLAIN_ON",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency=ccy,
                    threshold_receive=0.0,
                    threshold_pay=0.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_PLAIN_ON", currency=ccy),)
        ),
        config=replace(
            snapshot.config,
            base_currency=ccy,
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            params={**snapshot.config.params, "python.mpor_source_override": "2W", "python.store_npv_cube_paths": "Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_ccy_grid("3M,6M,9M,1Y", ccy)},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in specs if s.trade.trade_id == trade.trade_id)
    assert adapter._supports_torch_rate_swap(spec)

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id=f"plain-{ccy.lower()}-on-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id=f"plain-{ccy.lower()}-on-torch")

    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert "torch_rate_swap_exclusions" not in torch_result.metadata
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=1.0e-8, abs_tol=1.0e-8)
    if ccy == "JPY":
        assert abs(float(torch_result.pv_total)) < 5_000_000.0
    np.testing.assert_allclose(
        np.asarray(torch_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        np.asarray(numpy_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


def test_torch_plain_sifma_rate_swap_uses_bma_curve_and_matches_numpy_runtime():
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="PLAIN_SIFMA_TORCH_PARITY",
        counterparty="CP_A",
        netting_set="NS_SIFMA",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_sifma_fixed_float_rate_swap_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        market=replace(
            snapshot.market,
            raw_quotes=tuple(snapshot.market.raw_quotes)
            + (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0315),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-LIBOR-3M/1Y/2Y", value=0.0320),
                MarketQuote(date="2026-03-08", key="BMA_SWAP/RATIO/USD/3M/2Y", value=0.72),
            ),
        ),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_SIFMA": NettingSet(
                    netting_set_id="NS_SIFMA",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="USD",
                    threshold_receive=0.0,
                    threshold_pay=0.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_SIFMA", currency="USD"),)
        ),
        config=replace(
            snapshot.config,
            base_currency="USD",
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            params={**snapshot.config.params, "python.mpor_source_override": "2W", "python.store_npv_cube_paths": "Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_usd_grid("3M,6M,9M,1Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    inputs = adapter._extract_inputs(snapshot, mapped)
    assert "USD-SIFMA" in inputs.forward_curves_by_name
    assert inputs.forward_curves_by_name["USD-SIFMA"] is inputs.forward_curves_by_name["USD-BMA"]
    specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in specs if s.trade.trade_id == trade.trade_id)
    assert adapter._supports_torch_rate_swap(spec)

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="plain-sifma-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="plain-sifma-torch")

    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert "torch_rate_swap_exclusions" not in torch_result.metadata
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=1.0e-8, abs_tol=1.0e-8)
    np.testing.assert_allclose(
        np.asarray(torch_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        np.asarray(numpy_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


def test_torch_averaged_sifma_cutoff_rate_swap_uses_bma_curve_and_matches_numpy_runtime():
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="AVG_SIFMA_CUTOFF_TORCH_PARITY",
        counterparty="CP_A",
        netting_set="NS_SIFMA_AVG",
        trade_type="Swap",
        product=GenericProduct(
            payload={
                "trade_type": "Swap",
                "xml": _generic_sifma_fixed_float_rate_swap_trade_xml(rate_cutoff=2, is_averaged=True),
            }
        ),
    )
    snapshot = replace(
        snapshot,
        market=replace(
            snapshot.market,
            raw_quotes=tuple(snapshot.market.raw_quotes)
            + (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0315),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-LIBOR-3M/1Y/2Y", value=0.0320),
                MarketQuote(date="2026-03-08", key="BMA_SWAP/RATIO/USD/3M/2Y", value=0.72),
            ),
        ),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_SIFMA_AVG": NettingSet(
                    netting_set_id="NS_SIFMA_AVG",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="USD",
                    threshold_receive=0.0,
                    threshold_pay=0.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_SIFMA_AVG", currency="USD"),)
        ),
        config=replace(
            snapshot.config,
            base_currency="USD",
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            params={**snapshot.config.params, "python.mpor_source_override": "2W", "python.store_npv_cube_paths": "Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_usd_grid("3M,6M,9M,1Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    inputs = adapter._extract_inputs(snapshot, mapped)
    assert "USD-SIFMA" in inputs.forward_curves_by_name
    assert inputs.forward_curves_by_name["USD-SIFMA"] is inputs.forward_curves_by_name["USD-BMA"]
    specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in specs if s.trade.trade_id == trade.trade_id)
    assert adapter._supports_torch_rate_swap(spec)

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="avg-sifma-cutoff-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="avg-sifma-cutoff-torch")

    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert "torch_rate_swap_exclusions" not in torch_result.metadata
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=1.0e-8, abs_tol=1.0e-8)
    np.testing.assert_allclose(
        np.asarray(torch_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        np.asarray(numpy_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


@pytest.mark.parametrize(
    ("trade_id", "xml", "quotes"),
    (
        (
            "USD_LIB3M_LIB6M_BASIS_TORCH",
            _generic_float_float_basis_swap_trade_xml(),
            (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0300),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-LIBOR-3M/1Y/2Y", value=0.0310),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-LIBOR-6M/1Y/2Y", value=0.0320),
            ),
        ),
        (
            "USD_SOFR3M_LIB3M_BASIS_TORCH",
            _generic_float_float_basis_swap_trade_xml(index0="USD-SOFR-3M", index1="USD-LIBOR-3M", tenor0="3M", tenor1="3M"),
            (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0300),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-SOFR-3M/1Y/2Y", value=0.0305),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-LIBOR-3M/1Y/2Y", value=0.0310),
            ),
        ),
    ),
)
def test_torch_float_float_basis_swap_matches_numpy_runtime(trade_id, xml, quotes):
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id=trade_id,
        counterparty="CP_A",
        netting_set="NS_USD_BASIS",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": xml}),
    )
    snapshot = replace(
        snapshot,
        market=replace(
            snapshot.market,
            raw_quotes=tuple(snapshot.market.raw_quotes) + tuple(quotes),
        ),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_USD_BASIS": NettingSet(
                    netting_set_id="NS_USD_BASIS",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="USD",
                    threshold_receive=0.0,
                    threshold_pay=0.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_USD_BASIS", currency="USD"),)
        ),
        config=replace(
            snapshot.config,
            base_currency="USD",
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            params={**snapshot.config.params, "python.mpor_source_override": "2W", "python.store_npv_cube_paths": "Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_usd_grid("3M,6M,9M,1Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in specs if s.trade.trade_id == trade_id)
    assert adapter._supports_torch_rate_swap(spec)

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id=f"{trade_id.lower()}-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id=f"{trade_id.lower()}-torch")

    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert "torch_rate_swap_exclusions" not in torch_result.metadata
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(
        float(torch_result.xva_by_metric.get("CVA", 0.0)),
        float(numpy_result.xva_by_metric.get("CVA", 0.0)),
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(torch_result.cubes["npv_cube"].payload[trade_id]["npv_paths"], dtype=float),
        np.asarray(numpy_result.cubes["npv_cube"].payload[trade_id]["npv_paths"], dtype=float),
        rtol=0.0,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


def test_torch_generic_capfloor_matches_numpy_runtime_with_zero_threshold_csa_mpor():
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CAP_TORCH_MPOR_PARITY",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="CapFloor",
        product=GenericProduct(payload={"trade_type": "CapFloor", "xml": _generic_capfloor_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            params={**snapshot.config.params, "python.mpor_source_override": "1Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("6M,1Y,18M,2Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="capfloor-mpor-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="capfloor-mpor-torch")

    numpy_profile = numpy_result.exposure_profiles_by_netting_set["NS_EUR"]
    torch_profile = torch_result.exposure_profiles_by_netting_set["NS_EUR"]
    assert numpy_result.metadata["mpor_enabled"] is True
    assert torch_result.metadata["mpor_enabled"] is True
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(
        float(torch_result.xva_by_metric.get("CVA", 0.0)),
        float(numpy_result.xva_by_metric.get("CVA", 0.0)),
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(torch_profile["closeout_epe"], dtype=float)[1:],
        np.asarray(numpy_profile["closeout_epe"], dtype=float)[1:],
        rtol=0.0,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


def test_torch_generic_xccy_swap_matches_numpy_runtime_with_cross_currency_csa():
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="XCCY_TORCH_CSA_PARITY",
        counterparty="CP_A",
        netting_set="NS_XCCY_CSA",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_xccy_float_swap_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        market=replace(
            snapshot.market,
            raw_quotes=tuple(snapshot.market.raw_quotes)
            + (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2Y", value=0.0100),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0300),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-LIBOR-6M/1Y/2Y", value=0.0320),
            ),
        ),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_XCCY_CSA": NettingSet(
                    netting_set_id="NS_XCCY_CSA",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="USD",
                    threshold_receive=100.0,
                    threshold_pay=100.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(
                CollateralBalance(
                    netting_set_id="NS_XCCY_CSA",
                    currency="USD",
                    variation_margin=50.0,
                ),
            )
        ),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("6M,1Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="xccy-csa-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="xccy-csa-torch")

    numpy_profile = numpy_result.exposure_profiles_by_netting_set["NS_XCCY_CSA"]
    torch_profile = torch_result.exposure_profiles_by_netting_set["NS_XCCY_CSA"]
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(
        float(torch_result.xva_by_metric.get("CVA", 0.0)),
        float(numpy_result.xva_by_metric.get("CVA", 0.0)),
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(torch_profile["valuation_epe"], dtype=float),
        np.asarray(numpy_profile["valuation_epe"], dtype=float),
        rtol=0.0,
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(torch_profile["expected_collateral"], dtype=float),
        np.asarray(numpy_profile["expected_collateral"], dtype=float),
        rtol=0.0,
        atol=1.0e-8,
    )


def test_torch_generic_xccy_fixed_float_swap_matches_numpy_runtime_with_fx_conversion():
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="XCCY_FIXED_FLOAT_TORCH_FX_PARITY",
        counterparty="CP_A",
        netting_set="NS_XCCY_FIXED_FLOAT",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_xccy_fixed_float_swap_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        market=replace(
            snapshot.market,
            raw_quotes=tuple(snapshot.market.raw_quotes)
            + (
                MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2Y", value=0.0100),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0300),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-SOFR/1Y/2Y", value=0.0320),
            ),
        ),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_XCCY_FIXED_FLOAT": NettingSet(
                    netting_set_id="NS_XCCY_FIXED_FLOAT",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="USD",
                    threshold_receive=100.0,
                    threshold_pay=100.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_XCCY_FIXED_FLOAT", currency="USD"),)
        ),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            params={**snapshot.config.params, "python.mpor_source_override": "6M"},
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("6M,1Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="xccy-fixed-float-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="xccy-fixed-float-torch")

    numpy_profile = numpy_result.exposure_profiles_by_netting_set["NS_XCCY_FIXED_FLOAT"]
    torch_profile = torch_result.exposure_profiles_by_netting_set["NS_XCCY_FIXED_FLOAT"]
    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert "torch_rate_swap_exclusions" not in torch_result.metadata
    assert torch_result.metadata["mpor_enabled"] is True
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(
        float(torch_result.xva_by_metric.get("CVA", 0.0)),
        float(numpy_result.xva_by_metric.get("CVA", 0.0)),
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(torch_profile["closeout_epe"], dtype=float),
        np.asarray(numpy_profile["closeout_epe"], dtype=float),
        rtol=0.0,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


def test_torch_usd_jpy_xccy_fixed_jpy_libor_swap_matches_numpy_without_fx_blowup():
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="USD_JPY_FIXED_JPY_LIBOR_TORCH_PARITY",
        counterparty="CP_A",
        netting_set="NS_USD_JPY_XCCY",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_usd_jpy_fixed_jpy_libor_swap_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        market=replace(
            snapshot.market,
            raw_quotes=tuple(snapshot.market.raw_quotes)
            + (
                MarketQuote(date="2026-03-08", key="FX/USD/JPY", value=150.0),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/USD/2Y", value=0.0300),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/JPY/1Y", value=0.0035),
                MarketQuote(date="2026-03-08", key="ZERO/RATE/JPY/2Y", value=0.0040),
                MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/JPY/JPY-LIBOR-3M/1Y/2Y", value=0.0045),
            ),
        ),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        netting=NettingConfig(
            netting_sets={
                "NS_USD_JPY_XCCY": NettingSet(
                    netting_set_id="NS_USD_JPY_XCCY",
                    counterparty="CP_A",
                    active_csa=True,
                    csa_currency="USD",
                    threshold_receive=0.0,
                    threshold_pay=0.0,
                    mta_receive=0.0,
                    mta_pay=0.0,
                )
            }
        ),
        collateral=CollateralConfig(
            balances=(CollateralBalance(netting_set_id="NS_USD_JPY_XCCY", currency="USD"),)
        ),
        config=replace(
            snapshot.config,
            base_currency="USD",
            analytics=("CVA",),
            num_paths=4,
            horizon_years=1,
            params={**snapshot.config.params, "python.mpor_source_override": "2W", "python.store_npv_cube_paths": "Y"},
            xml_buffers={"simulation.xml": _simulation_xml_with_usd_grid("3M,6M,9M,1Y")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in specs if s.trade.trade_id == trade.trade_id)
    assert adapter._supports_torch_rate_swap(spec)

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="usd-jpy-fixed-jpy-libor-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="usd-jpy-fixed-jpy-libor-torch")

    assert torch_result.metadata["irs_pricing_backend"] == "torch:cpu"
    assert "torch_rate_swap_exclusions" not in torch_result.metadata
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=0.0, abs_tol=1.0e-8)
    assert abs(float(torch_result.pv_total)) < 5_000_000.0
    np.testing.assert_allclose(
        np.asarray(torch_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        np.asarray(numpy_result.cubes["npv_cube"].payload[trade.trade_id]["npv_paths"], dtype=float),
        rtol=0.0,
        atol=1.0e-8,
    )
    _assert_numpy_safe_result_arrays(torch_result)


@pytest.mark.parametrize(
    ("trade_id", "xml"),
    (
        ("CAP_EUR_FORWARD_GEARED", _generic_capfloor_trade_xml(option="cap", gearing=1.35, spread=0.001, strike=0.028)),
        ("FLOOR_EUR_SHORT", _generic_capfloor_trade_xml(option="floor", long_short="Short", strike=0.012)),
        (
            "CAP_USD_SOFR_IN_ARREARS",
            _generic_capfloor_trade_xml(
                option="cap",
                ccy="USD",
                index="USD-SOFR-3M",
                tenor="3M",
                calendar="US",
                fixing_days=0,
                in_arrears=True,
                gearing=1.20,
                spread=-0.0005,
                strike=0.035,
            ),
        ),
    ),
)
def test_torch_generic_capfloor_variant_matrix_matches_numpy_runtime(trade_id, xml):
    pytest.importorskip("torch")
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id=trade_id,
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="CapFloor",
        product=GenericProduct(payload={"trade_type": "CapFloor", "xml": xml}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id=f"{trade_id.lower()}-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=_torch_irs_backend()):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id=f"{trade_id.lower()}-torch")

    assert math.isfinite(float(numpy_result.pv_total))
    assert math.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rel_tol=0.0, abs_tol=1.0e-8)
    assert math.isclose(
        float(torch_result.xva_by_metric.get("CVA", 0.0)),
        float(numpy_result.xva_by_metric.get("CVA", 0.0)),
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )


def test_torch_generic_rate_swap_supports_in_arrears_non_unit_gearing():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="RATE_SWAP_IN_ARREARS_GEARED",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swap",
        product=GenericProduct(
            payload={
                "trade_type": "Swap",
                "xml": _generic_rate_swap_trade_xml(
                    float_gearing=1.75,
                    float_is_in_arrears=True,
                    float_spread=0.0005,
                ),
            }
        ),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()

    specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in specs if s.trade.trade_id == trade.trade_id)
    assert spec.kind == "RateSwap"
    assert adapter._supports_torch_rate_swap(spec)

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None), patch(
        "pythonore.io.ore_snapshot.calibrate_lgm_params_in_python", return_value=None
    ), patch("pythonore.io.ore_snapshot.calibrate_lgm_params_via_ore", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="rate-swap-in-arrears-geared-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    from pythonore.compute.lgm_torch_xva import (
        TorchDiscountCurve,
        capfloor_npv_paths_torch,
        deflate_lgm_npv_paths_torch_batched,
        par_swap_rate_paths_torch,
        price_plain_rate_leg_paths_torch,
        swap_npv_paths_from_ore_legs_dual_curve_torch,
    )

    backend = (
        TorchDiscountCurve,
        swap_npv_paths_from_ore_legs_dual_curve_torch,
        deflate_lgm_npv_paths_torch_batched,
        "cpu",
        price_plain_rate_leg_paths_torch,
        par_swap_rate_paths_torch,
        capfloor_npv_paths_torch,
    )
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=backend), patch(
        "pythonore.io.ore_snapshot.calibrate_lgm_params_in_python", return_value=None
    ), patch("pythonore.io.ore_snapshot.calibrate_lgm_params_via_ore", return_value=None):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="rate-swap-in-arrears-geared-torch")

    assert np.isfinite(float(torch_result.pv_total))
    assert np.isclose(float(torch_result.pv_total), float(numpy_result.pv_total), rtol=2.0e-5, atol=1.0e-8)
    coverage = torch_result.metadata["coverage"]
    assert coverage["fallback_trades"] == 0
    assert coverage["unsupported"] == []


def test_preflight_does_not_block_torch_supported_in_arrears_geared_rate_swap():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="RATE_SWAP_IN_ARREARS_GEARED_PREFLIGHT",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swap",
        product=GenericProduct(
            payload={
                "trade_type": "Swap",
                "xml": _generic_rate_swap_trade_xml(
                    float_gearing=1.75,
                    float_is_in_arrears=True,
                    float_spread=0.0005,
                ),
            }
        ),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")},
        ),
    )
    support = classify_portfolio_support(snapshot, fallback_to_swig=False)
    assert support["python_supported"] is True
    assert support["native_trade_count"] == 1
    assert support["requires_swig_trade_count"] == 0
    assert support["requires_swig_trade_ids"] == []
    assert support["requires_swig_trade_types"] == []


def test_native_runtime_supports_in_arrears_capfloors():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CAP_IN_ARREARS",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="CapFloor",
        product=GenericProduct(payload={"trade_type": "CapFloor", "xml": _generic_capfloor_in_arrears_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(snapshot.config, analytics=("CVA",)),
    )
    support = classify_portfolio_support(snapshot, fallback_to_swig=False)
    assert support["native_trade_count"] == 1
    assert support["requires_swig_trade_ids"] == []

    result = XVAEngine.python_lgm_default(fallback_to_swig=False).create_session(snapshot).run(return_cubes=False)
    assert np.isfinite(float(result.pv_total))


def test_native_runtime_torch_bermudan_parity():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="BERM_TORCH_PARITY",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swaption",
        product=GenericProduct(payload={"trade_type": "Swaption", "xml": _generic_bermudan_swaption_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(
            snapshot.config,
            analytics=("CVA",),
            xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")},
        ),
    )
    mapped = XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs

    numpy_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    with patch.object(numpy_adapter, "_resolve_irs_pricing_backend", return_value=None):
        numpy_result = numpy_adapter.run(snapshot, mapped=mapped, run_id="bermudan-numpy")

    torch_adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    from pythonore.compute.lgm_torch_xva import (
        TorchDiscountCurve,
        capfloor_npv_paths_torch,
        deflate_lgm_npv_paths_torch_batched,
        par_swap_rate_paths_torch,
        price_plain_rate_leg_paths_torch,
        swap_npv_paths_from_ore_legs_dual_curve_torch,
    )

    backend = (
        TorchDiscountCurve,
        swap_npv_paths_from_ore_legs_dual_curve_torch,
        deflate_lgm_npv_paths_torch_batched,
        "cpu",
        price_plain_rate_leg_paths_torch,
        par_swap_rate_paths_torch,
        capfloor_npv_paths_torch,
    )
    with patch.object(torch_adapter, "_resolve_irs_pricing_backend", return_value=backend):
        torch_result = torch_adapter.run(snapshot, mapped=mapped, run_id="bermudan-torch")

    assert abs(float(torch_result.pv_total) - float(numpy_result.pv_total)) < 1.0e-8
    assert abs(float(torch_result.xva_by_metric.get("CVA", 0.0)) - float(numpy_result.xva_by_metric.get("CVA", 0.0))) < 1.0e-8


def test_native_runtime_swaption_premium_records_and_signs_are_applied():
    for long_short in ("Long", "Short"):
        for premium_nested in (False, True):
            adapter, spec, ctx, state = _swaption_premium_runtime_case(
                long_short=long_short,
                premium_nested=premium_nested,
            )
            assert state is not None
            assert len(state["premium_records"]) == 1
            assert state["premium_records"][0]["source"] == ("nested" if premium_nested else "flat")
            assert float(state["premium_sign"]) == (1.0 if long_short != "Short" else -1.0)

            def _fake_bermudan_npv_paths(*, model, p0_disc, p0_fwd, bermudan, times, x_paths, **kwargs):
                return np.full((len(times), x_paths.shape[1]), 100.0 * float(bermudan.exercise_sign), dtype=float)

            with patch.object(adapter._ir_options_mod, "bermudan_npv_paths", side_effect=_fake_bermudan_npv_paths):
                vals, exact = adapter._price_trade_swaption_paths(spec, ctx)

            assert exact is False
            expected_first = 90.0 if long_short != "Short" else -90.0
            expected_second = 100.0 if long_short != "Short" else -100.0
            assert abs(float(vals[0, 0]) - expected_first) < 1.0e-12
            assert abs(float(vals[1, 0]) - expected_second) < 1.0e-12


def test_parse_market_overlay_accepts_named_dated_zero_quotes():
    overlay = _parse_market_overlay(
        (
            MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/EUR-EURIBOR-6M/A365/2037-06-15", value=0.02),
            MarketQuote(date="2026-03-08", key="ZERO/RATE/EUR/2037-06-15", value=0.021),
        ),
        asof_date="2026-03-08",
    )

    named = overlay["named_zero"]["EUR-EURIBOR-6M"]
    unnamed = overlay["zero"]["EUR"]
    assert len(named) == 1
    assert len(unnamed) == 1
    assert named[0][0] > 11.0
    assert abs(named[0][1] - 0.02) < 1.0e-12
    assert unnamed[0][0] > 11.0


def test_parse_market_overlay_does_not_make_sifma_curve_from_swap_quotes():
    overlay = _parse_market_overlay(
        (
            MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-SIFMA/1Y/5Y", value=0.028),
            MarketQuote(date="2026-03-08", key="MM/RATE/USD/USD-SIFMA/1W/1W", value=0.027),
            MarketQuote(date="2026-03-08", key="BMA_SWAP/RATIO/USD/3M/5Y", value=0.75),
            MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-LIBOR-3M/3M/5Y", value=0.04),
        ),
        asof_date="2026-03-08",
    )

    assert "USD-SIFMA" not in overlay["fwd_by_index"].get("USD", {})
    assert "USD-SIFMA" not in overlay["fwd"].get("USD", {})
    assert overlay["bma_ratio"]["USD"] == [(5.0, 0.75)]
    lgm_overlay = lgm_market._parse_market_overlay(
        (
            MarketQuote(date="2026-03-08", key="IR_SWAP/RATE/USD/USD-SIFMA/1Y/5Y", value=0.028),
            MarketQuote(date="2026-03-08", key="MM/RATE/USD/USD-SIFMA/1W/1W", value=0.027),
            MarketQuote(date="2026-03-08", key="BMA_SWAP/RATIO/USD/3M/5Y", value=0.75),
        ),
        asof_date="2026-03-08",
    )
    assert "USD-SIFMA" not in lgm_overlay["fwd_by_index"].get("USD", {})
    assert "USD-SIFMA" not in lgm_overlay["fwd"].get("USD", {})
    assert lgm_overlay["bma_ratio"]["USD"] == [(5.0, 0.75)]


def test_resolve_sifma_requires_bma_ratio_built_named_curve():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={"USD": (lambda t: 0.99)},
        forward_curves={"USD": (lambda t: 0.98)},
        forward_curves_by_tenor={"USD": {"1D": (lambda t: 0.97), "3M": (lambda t: 0.96)}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="USD",
        seed=42,
        fx_spots={},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=(),
        torch_device=None,
        trade_specs=(),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )

    with pytest.raises(EngineRunError, match="BMA_SWAP/RATIO"):
        adapter._resolve_index_curve(inputs, "USD", "USD-SIFMA-1W")

    bma_curve = lambda t: 0.95
    inputs_with_bma = replace(
        inputs,
        forward_curves_by_name={"USD-SIFMA": bma_curve, "USD-BMA": bma_curve},
    )
    assert adapter._resolve_index_curve(inputs_with_bma, "USD", "USD-SIFMA-7D") is bma_curve
    assert adapter._resolve_index_curve(inputs_with_bma, "USD", "USD-BMA") is bma_curve


def test_loader_from_ore_xml_matches_from_files():
    ore_xml = TOOLS_DIR / "Examples" / "Legacy" / "Example_6" / "Input" / "ore_portfolio_2.xml"
    from_xml = XVALoader.from_ore_xml(ore_xml)
    from_dir = XVALoader.from_files(str(ore_xml.parent), ore_file=ore_xml.name)

    assert from_xml.config.source_meta.path == str(ore_xml)
    assert from_dir.config.source_meta.path == str(ore_xml)
    assert "<ORE>" in from_xml.config.xml_buffers["ore.xml"]
    assert "<ORE>" in from_dir.config.xml_buffers["ore.xml"]
    assert len(from_xml.portfolio.trades) == len(from_dir.portfolio.trades)
    assert tuple(t.trade_id for t in from_xml.portfolio.trades) == tuple(t.trade_id for t in from_dir.portfolio.trades)


def test_loader_includes_symmetric_dva_when_ore_reports_it_with_cva(tmp_path):
    input_dir = tmp_path / "Input"
    input_dir.mkdir()
    (input_dir / "portfolio.xml").write_text("<Portfolio />\n", encoding="utf-8")
    ore_xml = input_dir / "ore.xml"
    ore_xml.write_text(
        """<ORE>
  <Setup>
    <Parameter name="asofDate">2025-02-10</Parameter>
    <Parameter name="portfolioFile">portfolio.xml</Parameter>
  </Setup>
  <Analytics>
    <Analytic type="xva">
      <Parameter name="cva">Y</Parameter>
      <Parameter name="dva">N</Parameter>
      <Parameter name="calculationType">Symmetric</Parameter>
      <Parameter name="dvaName">DVA</Parameter>
      <Parameter name="fvaBorrowingCurve">BANK_EUR_BORROW</Parameter>
      <Parameter name="fvaLendingCurve">BANK_EUR_LEND</Parameter>
    </Analytic>
  </Analytics>
</ORE>
""",
        encoding="utf-8",
    )
    snapshot = XVALoader.from_files(str(input_dir), ore_file=ore_xml.name)

    assert "CVA" in snapshot.config.analytics
    assert "DVA" in snapshot.config.analytics
    assert snapshot.config.params["xva.fvaBorrowingCurve"] == "BANK_EUR_BORROW"
    assert snapshot.config.params["xva.fvaLendingCurve"] == "BANK_EUR_LEND"


def test_native_observation_grid_excludes_market_and_calibration_tenors():
    simulation_xml = """
<Simulation>
  <Parameters><Grid>2,1Y</Grid></Parameters>
  <Market>
    <YieldCurves><Configuration><Tenors>1Y,5Y,10Y</Tenors></Configuration></YieldCurves>
    <DefaultCurves><Tenors>3Y,7Y</Tenors></DefaultCurves>
  </Market>
  <CrossAssetModel>
    <InterestRateModels>
      <LGM><CalibrationSwaptions><Expiries>4Y,8Y</Expiries></CalibrationSwaptions></LGM>
    </InterestRateModels>
  </CrossAssetModel>
</Simulation>
"""
    times = _parse_exposure_times_from_simulation_xml_text(simulation_xml)

    assert times.tolist() == [0.0, 1.0, 2.0]


def test_native_observation_grid_uses_ore_calendar_dates():
    from pythonore.compute import irs_xva_utils

    simulation_xml = """
<Simulation>
  <Parameters>
    <Grid>4,1M</Grid>
    <Calendar>TARGET</Calendar>
  </Parameters>
</Simulation>
"""
    times, dates = _parse_ore_exposure_date_grid_from_simulation_xml_text(
        simulation_xml,
        "2016-02-05",
        irs_xva_utils,
    )

    assert dates == ("2016-02-05", "2016-03-07", "2016-04-05", "2016-05-05", "2016-06-06")
    np.testing.assert_allclose(times[:3], [0.0, 31.0 / 366.0, 60.0 / 366.0])


def test_native_observation_grid_honors_configured_day_counter():
    from pythonore.compute import irs_xva_utils

    simulation_xml = """
<Simulation>
  <Parameters>
    <Grid>2,1M</Grid>
    <Calendar>TARGET</Calendar>
    <DayCounter>A365F</DayCounter>
  </Parameters>
</Simulation>
"""
    times, dates = _parse_ore_exposure_date_grid_from_simulation_xml_text(
        simulation_xml,
        "2016-02-05",
        irs_xva_utils,
    )

    assert dates == ("2016-02-05", "2016-03-07", "2016-04-05")
    np.testing.assert_allclose(times, [0.0, 31.0 / 365.0, 60.0 / 365.0])


def test_mpor_closeout_times_follow_ore_calendar_period_advance():
    from pythonore.compute import irs_xva_utils
    from pythonore.runtime.runtime_impl import _build_ore_calendar_closeout_times

    dates = ("2016-02-05", "2016-02-19", "2016-03-04")
    times = np.asarray([0.0, 14.0 / 366.0, 28.0 / 366.0])
    simulation_xml = """
<Simulation><Parameters>
  <Calendar>EUR,USD,GBP,CHF</Calendar>
  <DayCounter>ActualActual(ISDA)</DayCounter>
</Parameters></Simulation>
"""
    actual = _build_ore_calendar_closeout_times(
        times,
        dates,
        "2016-02-05",
        "2W",
        14.0 / 365.25,
        simulation_xml,
        irs_xva_utils,
    )
    expected_dates = ("2016-02-19", "2016-03-04", "2016-03-18")
    expected = np.asarray(
        [
            irs_xva_utils._time_from_dates(
                irs_xva_utils._parse_yyyymmdd("2016-02-05"),
                irs_xva_utils._parse_yyyymmdd(day),
                "ActualActual(ISDA)",
            )
            for day in expected_dates
        ]
    )

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-12)


def test_ore_sobol_process_grid_includes_calendar_mpor_dates():
    from pythonore.io.loader import XVALoader
    from pythonore.mapping.mapper import _resolve_mpor_config
    from pythonore.runtime.runtime_impl import _build_ore_calendar_closeout_times

    example_input = Path(__file__).resolve().parents[1] / "Examples" / "ExposureWithCollateral" / "Input"
    snapshot = XVALoader.from_files(str(example_input), ore_file="ore_mpor.xml")
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()
    xml = snapshot.config.xml_buffers
    valuation_times, _, dates, _ = adapter._build_exposure_grid(snapshot, xml)
    mpor = _resolve_mpor_config(snapshot, xml)
    closeout_times = _build_ore_calendar_closeout_times(
        valuation_times,
        dates,
        snapshot.config.asof,
        mpor.closeout_lag_period,
        mpor.mpor_years,
        xml["simulation.xml"],
        adapter._irs_utils,
    )
    expected = np.unique(np.concatenate((valuation_times, closeout_times)))
    mandatory = adapter._ore_sobol_mandatory_times(snapshot)
    settings = adapter._python_lgm_rng_settings(snapshot)
    process = adapter._lgm_mod.build_ore_process_time_grid(
        mandatory,
        steps_per_year=int(settings["time_steps_per_year"]),
    )

    assert mpor.closeout_lag_period == "2W"
    assert valuation_times.size == 291
    assert expected.size > valuation_times.size
    np.testing.assert_allclose(process, expected, rtol=0.0, atol=1.0e-12)


def test_ore_sobol_grid_accepts_composite_year_month_periods():
    from pythonore.io.loader import XVALoader

    example_input = Path(__file__).resolve().parents[1] / "Examples" / "ExposureWithCollateral" / "Input"
    snapshot = XVALoader.from_files(str(example_input), ore_file="ore_mpor.xml")
    snapshot.config.xml_buffers["simulation.xml"] = """<Simulation><Parameters>
      <Grid>1Y,1Y3M,1Y6M,2Y</Grid><Calendar>TGT</Calendar><DayCounter>ActualActual(ISDA)</DayCounter>
    </Parameters></Simulation>"""
    mandatory = PythonLgmAdapter(fallback_to_swig=False)._ore_sobol_mandatory_times(snapshot)
    assert mandatory.size == 9  # four valuation dates plus their four MPOR closeout dates and t0
    assert np.all(np.diff(mandatory) > 0.0)


def test_native_observation_grid_matches_ore_joint_currency_calendar():
    from pythonore.compute import irs_xva_utils

    simulation_xml = """
<Simulation>
  <Parameters>
    <Grid>290,2W</Grid>
    <Calendar>EUR,USD,GBP,CHF</Calendar>
  </Parameters>
</Simulation>
"""
    times, dates = _parse_ore_exposure_date_grid_from_simulation_xml_text(
        simulation_xml,
        "2016-02-05",
        irs_xva_utils,
    )

    assert len(dates) == 291
    assert dates[31] == "2017-04-18"  # Good Friday and Easter Monday
    assert dates[56] == "2018-04-03"
    assert dates[109] == "2020-04-14"
    assert dates[111] == "2020-05-11"  # UK VE Day bank holiday
    assert dates[114] == "2020-06-19"  # ORE's settlement calendar history
    assert dates[154] == "2022-01-04"
    assert dates[284] == "2026-12-29"
    assert times[114] == pytest.approx(4.368852459016393)


def test_ore_exposure_grid_accepts_explicit_composite_period_list():
    from pythonore.compute import irs_xva_utils

    simulation_xml = """<Simulation><Parameters>
      <Grid>2W,1M,2M,1Y,1Y3M,2Y</Grid><Calendar>EUR,USD,GBP,CHF</Calendar>
      <DayCounter>ActualActual(ISDA)</DayCounter>
    </Parameters></Simulation>"""
    _, dates = _parse_ore_exposure_date_grid_from_simulation_xml_text(
        simulation_xml, "2016-02-05", irs_xva_utils
    )
    assert dates == (
        "2016-02-05", "2016-02-19", "2016-03-07", "2016-04-05",
        "2017-02-06", "2017-05-05", "2018-02-05",
    )


def test_native_observation_grid_rejects_unknown_calendar():
    from pythonore.compute import irs_xva_utils

    simulation_xml = """
<Simulation>
  <Parameters>
    <Grid>4,1M</Grid>
    <Calendar>NOT_A_REAL_CALENDAR</Calendar>
  </Parameters>
</Simulation>
"""
    with pytest.raises(ValueError, match="unsupported ORE exposure-grid calendar"):
        _parse_ore_exposure_date_grid_from_simulation_xml_text(
            simulation_xml,
            "2016-02-05",
            irs_xva_utils,
        )


def test_curve_values_does_not_reuse_stale_callable_id_cache():
    times = np.array([0.5, 1.0], dtype=float)
    first = curve_values(lambda t: 1.0 + t, times)
    second = curve_values(lambda t: 2.0 + t, times)

    np.testing.assert_allclose(first, [1.5, 2.0])
    np.testing.assert_allclose(second, [2.5, 3.0])


def test_live_capfloor_with_past_coupon_stays_native_and_filters_paid_cashflows():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CAP_LIVE_PAST_COUPON",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="CapFloor",
        product=GenericProduct(payload={"trade_type": "CapFloor", "xml": _generic_live_capfloor_with_past_coupon_xml()}),
    )
    snapshot = replace(
        snapshot,
        market=replace(snapshot.market, asof="2026-04-15"),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(snapshot.config, asof="2026-04-15", analytics=("CVA",)),
    )
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    state = adapter._build_generic_capfloor_state(trade, snapshot)

    assert state is not None
    definition = state["definition"]
    assert np.all(np.asarray(definition.pay_time, dtype=float) >= -1.0e-12)
    assert np.min(np.asarray(definition.start_time, dtype=float)) < 0.0

    support = classify_portfolio_support(snapshot, fallback_to_swig=False)
    assert support["native_trade_count"] == 1
    assert support["requires_swig_trade_ids"] == []


def test_live_capfloor_filters_invalid_coupon_time_ordering():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CAP_INVALID_COUPON_TIMES",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="CapFloor",
        product=GenericProduct(payload={"trade_type": "CapFloor", "xml": _generic_live_capfloor_with_past_coupon_xml()}),
    )
    snapshot = replace(
        snapshot,
        market=replace(snapshot.market, asof="2026-04-15"),
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(snapshot.config, asof="2026-04-15", analytics=("CVA",)),
    )
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    parse_date = adapter._irs_utils._parse_yyyymmdd
    s_dates = [parse_date("2026-03-08"), parse_date("2027-09-08"), parse_date("2027-03-08")]
    e_dates = [parse_date("2026-09-08"), parse_date("2027-03-08"), parse_date("2027-09-08")]
    p_dates = [parse_date("2026-09-08"), parse_date("2027-09-08"), parse_date("2027-03-08")]

    with patch.object(adapter._irs_utils, "_schedule_from_leg", return_value=(s_dates, e_dates, p_dates)):
        state = adapter._build_generic_capfloor_state(trade, snapshot)

    assert state is not None
    definition = state["definition"]
    start = np.asarray(definition.start_time, dtype=float)
    end = np.asarray(definition.end_time, dtype=float)
    pay = np.asarray(definition.pay_time, dtype=float)
    assert pay.size == 1
    assert np.all(end >= start - 1.0e-12)
    assert np.all(pay >= end - 1.0e-12)


def test_generic_capfloor_uses_period_notionals_from_xml_schedule():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="CAP_AMORT_XML",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="CapFloor",
        product=GenericProduct(payload={"trade_type": "CapFloor", "xml": _generic_amortizing_capfloor_trade_xml()}),
    )
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    state = adapter._build_generic_capfloor_state(trade, snapshot)

    assert state is not None
    np.testing.assert_allclose(np.asarray(state["definition"].notional, dtype=float), np.array([3_000_000.0, 2_900_000.0, 2_800_000.0]))


def test_native_runtime_supports_generic_bermudan_swaption():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="BERM_GENERIC",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swaption",
        product=GenericProduct(payload={"trade_type": "Swaption", "xml": _generic_bermudan_swaption_trade_xml()}),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(snapshot.config, analytics=("CVA",), xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")}),
    )
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    with patch.object(adapter._ir_options_mod, "bermudan_npv_paths", return_value=np.zeros((5, snapshot.config.num_paths))):
        result = adapter.run(snapshot, mapped=XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs, run_id="berm-generic")

    coverage = result.metadata["coverage"]
    assert coverage["fallback_trades"] == 0
    assert coverage["unsupported"] == []


def test_native_runtime_supports_dataclass_bermudan_swaption():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="BERM_DATACLASS",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swaption",
        product=BermudanSwaption(
            ccy="EUR",
            notional=1_000_000.0,
            fixed_rate=0.025,
            maturity_years=3.0,
            pay_fixed=True,
            exercise_dates=("2026-09-08", "2027-03-08"),
            start_date="2026-09-08",
            end_date="2029-09-08",
            float_index="EUR-EURIBOR-6M",
        ),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(snapshot.config, analytics=("CVA",), xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")}),
    )
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    with patch.object(adapter._ir_options_mod, "bermudan_npv_paths", return_value=np.zeros((5, snapshot.config.num_paths))):
        result = adapter.run(snapshot, mapped=XVAEngine(adapter=DeterministicToyAdapter()).create_session(snapshot).state.mapped_inputs, run_id="berm-dataclass")

    coverage = result.metadata["coverage"]
    assert coverage["fallback_trades"] == 0
    assert coverage["unsupported"] == []


def test_python_lgm_runtime_attaches_dim_reports_and_metadata():
    runtime = RuntimeConfig(
        xva_analytic=XVAAnalyticConfig(
            dim_model="DynamicIM",
            mva_enabled=True,
            dim_enabled=True,
        )
    )
    snapshot = _make_snapshot(
        runtime=runtime,
        params={"python.dim_feeder": _dynamic_im_feeder()},
    )

    result = XVAEngine.python_lgm_default(fallback_to_swig=False).create_session(snapshot).run()

    assert result.metadata["dim_mode"] == "DynamicIM"
    assert result.metadata["dim_engine"] == "python-dim"
    assert "NS_EUR" in result.metadata["dim_current"]
    assert "dim_evolution" in result.reports
    assert "dim_cube" in result.cubes
    assert result.metadata["support_classification"]["mode"] == "native_only"
    assert result.metadata["fallback_mode"] == "native_only"


def test_quote_matches_discount_curve_uses_unique_trade_family_as_fallback():
    quote_6m = "IR_SWAP/RATE/GBP/0D/6M/10Y"
    quote_1d = "IR_SWAP/RATE/GBP/0D/1D/10Y"

    assert _quote_matches_discount_curve(quote_6m, "GBP", "GBP", fallback_family="6M") is True
    assert _quote_matches_discount_curve(quote_1d, "GBP", "GBP", fallback_family="6M") is False
    assert _quote_matches_discount_curve(quote_1d, "GBP", "GBP") is True


def test_quote_matches_forward_curve_accepts_zero_quotes_for_zero_tenor_family():
    assert _quote_matches_forward_curve("ZERO/RATE/EUR/1Y", "EUR", "1D") is True
    assert _quote_matches_forward_curve("ZERO/RATE/EUR/EUR-ESTR/A365/2027-03-08", "EUR", "ON") is True
    assert _quote_matches_forward_curve("IR_SWAP/RATE/EUR/2D/1D/10Y", "EUR", "0D") is True
    assert _quote_matches_forward_curve("IR_SWAP/RATE/EUR/2D/6M/10Y", "EUR", "ON") is False


def test_quote_matches_forward_curve_can_require_exact_named_overnight_index():
    assert _quote_matches_forward_curve(
        "ZERO/RATE/USD/USD-FEDFUNDS/A360/2027-03-08",
        "USD",
        "1D",
        index_name="USD-FedFunds",
    ) is True
    assert _quote_matches_forward_curve(
        "ZERO/RATE/USD/USD-SOFR/A360/2027-03-08",
        "USD",
        "1D",
        index_name="USD-FedFunds",
    ) is False
    assert _quote_matches_forward_curve(
        "MM/RATE/USD/SOFR/0D/1D",
        "USD",
        "1D",
        index_name="USD-SOFR",
    ) is True
    assert _quote_matches_forward_curve(
        "MM/RATE/USD/SOFR/0D/1D",
        "USD",
        "1D",
        index_name="USD-FedFunds",
    ) is False


def test_normalize_forward_tenor_family_maps_estr_aliases_to_overnight():
    assert _normalize_forward_tenor_family("ESTR") == "1D"
    assert _normalize_forward_tenor_family("ESTER") == "1D"


def test_resolve_index_curve_uses_overnight_family_before_generic_forward_fallback():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={"USD": (lambda t: 0.97)},
        forward_curves={"USD": (lambda t: 0.91)},
        forward_curves_by_tenor={"USD": {"1D": (lambda t: 0.99), "6M": (lambda t: 0.95)}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="USD",
        seed=42,
        fx_spots={},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=(),
        torch_device=None,
        trade_specs=(),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )

    curve = adapter._resolve_index_curve(inputs, "USD", "USD-FedFunds")

    assert curve(1.0) == 0.99


def test_forward_index_family_treats_sifma_as_overnight():
    assert _forward_index_family("USD-SIFMA") == "1D"
    assert _forward_index_family("USD-BMA") == "1D"
    assert _lgm_forward_index_family("USD-SIFMA") == "1D"
    assert _lgm_forward_index_family("USD-SIFMA-1W") == "1D"


def test_cms_coupon_path_respects_gearing():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0, 0.5], dtype=float),
        valuation_times=np.array([0.0, 0.5], dtype=float),
        observation_times=np.array([0.0, 0.5], dtype=float),
        observation_closeout_times=np.array([0.0, 0.5], dtype=float),
        discount_curves={"USD": (lambda t: float(np.exp(-0.01 * float(t))))},
        forward_curves={"USD": (lambda t: float(np.exp(-0.01 * float(t))))},
        forward_curves_by_tenor={"USD": {"10Y": (lambda t: float(np.exp(-0.01 * float(t))))}},
        forward_curves_by_name={"USD-CMS-10Y": (lambda t: float(np.exp(-0.01 * float(t))))},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": np.array([0.0]), "alpha_values": np.array([0.01]), "kappa_times": np.array([0.0]), "kappa_values": np.array([0.01]), "shift": 0.0, "scaling": 1.0},
        model_ccy="USD",
        seed=42,
        fx_spots={},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=(),
        torch_device=None,
        trade_specs=(),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )

    class _DummyModel:
        pass

    leg = {
        "kind": "CMS",
        "ccy": "USD",
        "index_name": "USD-CMS-10Y",
        "start_time": np.array([0.0], dtype=float),
        "end_time": np.array([0.5], dtype=float),
        "pay_time": np.array([0.5], dtype=float),
        "accrual": np.array([0.5], dtype=float),
        "spread": np.array([0.02], dtype=float),
        "gearing": np.array([1.75], dtype=float),
        "quoted_coupon": np.array([0.0], dtype=float),
        "is_historically_fixed": np.array([False], dtype=bool),
        "fixing_time": np.array([1.0], dtype=float),
        "fixing_date": np.array(["2026-03-10"], dtype=object),
        "day_counter": "A360",
    }
    with patch.object(adapter, "_par_swap_rate_paths", return_value=np.array([0.1], dtype=float)):
        coupons = adapter._rate_leg_coupon_paths(_DummyModel(), leg, "USD", inputs, 0.25, np.array([0.0, 0.0], dtype=float))
    assert coupons.shape == (1, 2)
    np.testing.assert_allclose(coupons[0], np.full(2, 1.75 * 0.1 + 0.02))


def test_sifma_rate_swap_with_rate_cutoff_is_treated_as_overnight():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="SIFMA_RATE_CUTOFF",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_sifma_rate_swap_trade_xml(rate_cutoff=1)}),
    )
    snapshot = replace(snapshot, portfolio=replace(snapshot.portfolio, trades=(trade,)))
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    mapped = map_snapshot(snapshot)

    trade_specs, unsupported, _ = adapter._classify_portfolio_trades(snapshot, mapped)
    assert unsupported == []
    spec = next(s for s in trade_specs if s.trade.trade_id == "SIFMA_RATE_CUTOFF")
    assert spec.kind == "RateSwap"
    assert spec.legs is not None
    floating = next(leg for leg in spec.legs["rate_legs"] if str(leg.get("kind", "")).upper() == "FLOATING")
    assert bool(floating.get("overnight_indexed", False))
    assert int(floating.get("rate_cutoff", 0) or 0) == 1
    assert adapter._supports_torch_rate_swap(spec) is False
    reasons = adapter._torch_rate_swap_exclusion_reasons(spec)
    assert "overnight_indexed" in reasons
    assert "rate_cutoff" in reasons


def test_torch_rate_swap_exclusions_are_specific_for_non_plain_conventions():
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    base_trade = Trade(
        trade_id="TORCH_GATE",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap"}),
    )
    fixed_leg = {
        "kind": "FIXED",
        "ccy": "USD",
        "pay_time": np.array([0.5], dtype=float),
        "start_time": np.array([0.0], dtype=float),
        "end_time": np.array([0.5], dtype=float),
        "accrual": np.array([0.5], dtype=float),
        "notional": np.array([1_000_000.0], dtype=float),
        "rate": np.array([0.03], dtype=float),
    }
    vanilla_float = {
        "kind": "FLOATING",
        "ccy": "USD",
        "index_name": "USD-LIBOR-3M",
        "schedule_rule": "FORWARD",
        "pay_time": np.array([0.5], dtype=float),
        "start_time": np.array([0.0], dtype=float),
        "end_time": np.array([0.5], dtype=float),
        "accrual": np.array([0.5], dtype=float),
        "notional": np.array([1_000_000.0], dtype=float),
        "spread": np.array([0.0], dtype=float),
        "gearing": np.array([1.0], dtype=float),
    }
    vanilla_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={"rate_legs": [fixed_leg, vanilla_float]},
    )
    assert adapter._torch_rate_swap_exclusion_reasons(vanilla_spec) == ()
    assert adapter._supports_torch_rate_swap(vanilla_spec)

    overnight_float = {
        **vanilla_float,
        "index_name": "USD-SIFMA-1W",
        "schedule_rule": "BACKWARD",
        "overnight_indexed": True,
        "is_averaged": True,
        "rate_cutoff": 2,
        "lookback_days": 1,
        "local_cap_floor": True,
        "cap": np.array([0.04], dtype=float),
        "floor": np.array([0.0], dtype=float),
    }
    overnight_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={"rate_legs": [fixed_leg, overnight_float]},
    )
    reasons = adapter._torch_rate_swap_exclusion_reasons(overnight_spec)
    for expected in (
        "overnight_indexed",
        "averaged_coupon",
        "lookback_days",
        "local_cap_floor",
        "cap",
        "floor",
        "non_forward_bma_sifma_basis",
    ):
        assert expected in reasons
    assert "rate_cutoff" in reasons
    assert not adapter._supports_torch_rate_swap(overnight_spec)

    plain_overnight_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={"rate_legs": [fixed_leg, {**vanilla_float, "index_name": "USD-FEDFUNDS", "overnight_indexed": True}]},
    )
    assert adapter._torch_rate_swap_exclusion_reasons(plain_overnight_spec) == ()
    assert adapter._supports_torch_rate_swap(plain_overnight_spec)

    cutoff_overnight_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={"rate_legs": [fixed_leg, {**vanilla_float, "index_name": "USD-FEDFUNDS", "overnight_indexed": True, "rate_cutoff": 2}]},
    )
    cutoff_reasons = adapter._torch_rate_swap_exclusion_reasons(cutoff_overnight_spec)
    assert "overnight_indexed" in cutoff_reasons
    assert "rate_cutoff" in cutoff_reasons

    averaged_cutoff_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={
            "rate_legs": [
                fixed_leg,
                {**vanilla_float, "index_name": "USD-SOFR", "overnight_indexed": True, "is_averaged": True, "rate_cutoff": 2},
            ]
        },
    )
    assert adapter._torch_rate_swap_exclusion_reasons(averaged_cutoff_spec) == ()
    assert adapter._supports_torch_rate_swap(averaged_cutoff_spec)

    xccy_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={"rate_legs": [fixed_leg, {**vanilla_float, "ccy": "JPY", "fx_reset": {"index": "FX-USD-JPY"}}]},
    )
    assert set(adapter._torch_rate_swap_exclusion_reasons(xccy_spec)).issuperset({"fx_reset", "multi_currency"})

    basis_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={"rate_legs": [vanilla_float, {**vanilla_float, "index_name": "USD-LIBOR-6M"}]},
    )
    assert adapter._torch_rate_swap_exclusion_reasons(basis_spec) == ()
    assert adapter._supports_torch_rate_swap(basis_spec)

    sifma_basis_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={"rate_legs": [vanilla_float, {**vanilla_float, "index_name": "USD-SIFMA-1W", "overnight_indexed": True}]},
    )
    sifma_reasons = adapter._torch_rate_swap_exclusion_reasons(sifma_basis_spec)
    assert "floating_basis_swap" in sifma_reasons
    assert "overnight_indexed" not in sifma_reasons

    plain_sifma_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={"rate_legs": [fixed_leg, {**vanilla_float, "index_name": "USD-SIFMA-1W", "overnight_indexed": True}]},
    )
    assert adapter._torch_rate_swap_exclusion_reasons(plain_sifma_spec) == ()
    assert adapter._supports_torch_rate_swap(plain_sifma_spec)

    averaged_sifma_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={
            "rate_legs": [
                fixed_leg,
                {**vanilla_float, "index_name": "USD-SIFMA-1W", "overnight_indexed": True, "is_averaged": True},
            ]
        },
    )
    assert adapter._torch_rate_swap_exclusion_reasons(averaged_sifma_spec) == ()
    assert adapter._supports_torch_rate_swap(averaged_sifma_spec)

    averaged_sifma_cutoff_spec = _TradeSpec(
        trade=base_trade,
        kind="RateSwap",
        notional=1_000_000.0,
        ccy="USD",
        legs={
            "rate_legs": [
                fixed_leg,
                {**vanilla_float, "index_name": "USD-SIFMA-1W", "overnight_indexed": True, "is_averaged": True, "rate_cutoff": 2},
            ]
        },
    )
    assert adapter._torch_rate_swap_exclusion_reasons(averaged_sifma_cutoff_spec) == ()
    assert adapter._supports_torch_rate_swap(averaged_sifma_cutoff_spec)


def test_classify_portfolio_trades_collects_all_generic_xccy_swap_currencies():
    snapshot = _make_snapshot()
    xccy_trade = Trade(
        trade_id="XCCY_SWAP_1",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swap",
        product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_xccy_float_swap_trade_xml()}),
    )
    snapshot = replace(snapshot, portfolio=replace(snapshot.portfolio, trades=(xccy_trade,)))
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()

    trade_specs, unsupported, ccy_set = adapter._classify_portfolio_trades(snapshot, map_snapshot(snapshot))

    assert unsupported == []
    assert len(trade_specs) == 1
    assert ccy_set.issuperset({"EUR", "USD"})


def test_generic_xccy_rate_swap_pricing_converts_each_leg_before_summing():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    spec = _TradeSpec(
        trade=Trade(
            trade_id="XCCY_FIXED_TEST",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="Swap",
            product=GenericProduct(payload={"trade_type": "Swap", "xml": _generic_xccy_float_swap_trade_xml()}),
        ),
        kind="RateSwap",
        notional=100.0,
        ccy="EUR",
        legs={
            "rate_legs": [
                {
                    "kind": "FIXED",
                    "ccy": "EUR",
                    "pay_time": np.array([1.0], dtype=float),
                    "start_time": np.array([0.0], dtype=float),
                    "accrual": np.array([1.0], dtype=float),
                    "amount": np.array([100.0], dtype=float),
                },
                {
                    "kind": "FIXED",
                    "ccy": "USD",
                    "pay_time": np.array([1.0], dtype=float),
                    "start_time": np.array([0.0], dtype=float),
                    "accrual": np.array([1.0], dtype=float),
                    "amount": np.array([-100.0], dtype=float),
                },
            ]
        },
    )
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves_by_tenor={"EUR": {}, "USD": {}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="USD",
        seed=42,
        fx_spots={"EURUSD": 2.0},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=("EUR/USD",),
        torch_device=None,
        trade_specs=(spec,),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )
    shared_fx_sim = _SharedFxSimulation(
        hybrid=None,
        sim={
            "x": {
                "EUR": np.zeros((1, 2), dtype=float),
                "USD": np.zeros((1, 2), dtype=float),
            },
            "s": {
                "EUR/USD": np.full((1, 2), 2.0, dtype=float),
            },
        },
        pair_keys=("EUR/USD",),
    )
    ctx = _PricingContext(
        snapshot=_make_snapshot(),
        inputs=inputs,
        model=_UnitDiscountModel(),
        x_paths=np.zeros((1, 2), dtype=float),
        irs_backend=None,
        shared_fx_sim=shared_fx_sim,
        n_times=1,
        n_paths=2,
        torch_curve_cache={},
        torch_rate_leg_value_cache={},
        irs_curve_cache={},
    )

    vals, _ = adapter._price_trade_rate_swap_paths(spec, ctx)

    np.testing.assert_allclose(vals[0], np.array([100.0, 100.0], dtype=float))


def test_generic_rate_swap_converts_jpy_to_usd_by_dividing_usdjpy():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()
    spec = _TradeSpec(
        trade=Trade(
            trade_id="JPY_FIXED_TEST",
            counterparty="CP_A",
            netting_set="NS_USD",
            trade_type="Swap",
            product=GenericProduct(payload={"trade_type": "Swap", "xml": ""}),
        ),
        kind="RateSwap",
        notional=11000.0,
        ccy="JPY",
        legs={
            "rate_legs": [
                {
                    "kind": "FIXED",
                    "ccy": "JPY",
                    "pay_time": np.array([1.0], dtype=float),
                    "start_time": np.array([0.0], dtype=float),
                    "accrual": np.array([1.0], dtype=float),
                    "amount": np.array([11000.0], dtype=float),
                }
            ]
        },
    )
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={"USD": (lambda t: 1.0), "JPY": (lambda t: 1.0)},
        forward_curves={"USD": (lambda t: 1.0), "JPY": (lambda t: 1.0)},
        forward_curves_by_tenor={"USD": {}, "JPY": {}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="USD",
        seed=42,
        fx_spots={"USDJPY": 110.0},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=("USD/JPY",),
        torch_device=None,
        trade_specs=(spec,),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )
    shared_fx_sim = _SharedFxSimulation(
        hybrid=None,
        sim={
            "x": {"USD": np.zeros((1, 2), dtype=float), "JPY": np.zeros((1, 2), dtype=float)},
            "s": {"USD/JPY": np.full((1, 2), 110.0, dtype=float)},
        },
        pair_keys=("USD/JPY",),
    )
    ctx = _PricingContext(
        snapshot=_make_snapshot(),
        inputs=inputs,
        model=_UnitDiscountModel(),
        x_paths=np.zeros((1, 2), dtype=float),
        irs_backend=None,
        shared_fx_sim=shared_fx_sim,
        n_times=1,
        n_paths=2,
        torch_curve_cache={},
        torch_rate_leg_value_cache={},
        irs_curve_cache={},
    )

    vals, _ = adapter._price_trade_rate_swap_paths(spec, ctx)

    np.testing.assert_allclose(vals[0], np.array([100.0, 100.0], dtype=float))
    assert np.max(np.abs(vals[0])) < 1000.0


def test_torch_rate_swap_converts_jpy_to_usd_by_dividing_usdjpy():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    class _FakeTorchCurve:
        def __init__(self, *args, **kwargs):
            pass

    def _fake_torch_pricer(*args, **kwargs):
        return np.full((1, 2), 11000.0, dtype=float)

    spec = _TradeSpec(
        trade=Trade(
            trade_id="JPY_FIXED_TORCH_TEST",
            counterparty="CP_A",
            netting_set="NS_USD",
            trade_type="Swap",
            product=GenericProduct(payload={"trade_type": "Swap", "xml": ""}),
        ),
        kind="RateSwap",
        notional=11000.0,
        ccy="JPY",
        legs={
            "rate_legs": [
                {
                    "kind": "FIXED",
                    "ccy": "JPY",
                    "pay_time": np.array([1.0], dtype=float),
                    "start_time": np.array([0.0], dtype=float),
                    "end_time": np.array([1.0], dtype=float),
                    "accrual": np.array([1.0], dtype=float),
                    "amount": np.array([11000.0], dtype=float),
                }
            ]
        },
    )
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={"USD": (lambda t: 1.0), "JPY": (lambda t: 1.0)},
        forward_curves={"USD": (lambda t: 1.0), "JPY": (lambda t: 1.0)},
        forward_curves_by_tenor={"USD": {}, "JPY": {}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="USD",
        seed=42,
        fx_spots={"USDJPY": 110.0},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=("USD/JPY",),
        torch_device="cpu",
        trade_specs=(spec,),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )
    shared_fx_sim = _SharedFxSimulation(
        hybrid=None,
        sim={
            "x": {"USD": np.zeros((1, 2), dtype=float), "JPY": np.zeros((1, 2), dtype=float)},
            "s": {"USD/JPY": np.full((1, 2), 110.0, dtype=float)},
        },
        pair_keys=("USD/JPY",),
    )
    ctx = _PricingContext(
        snapshot=_make_snapshot(),
        inputs=inputs,
        model=_UnitDiscountModel(),
        x_paths=np.zeros((1, 2), dtype=float),
        irs_backend=(_FakeTorchCurve, None, None, "cpu", _fake_torch_pricer, None, None),
        shared_fx_sim=shared_fx_sim,
        n_times=1,
        n_paths=2,
        torch_curve_cache={},
        torch_rate_leg_value_cache={},
        irs_curve_cache={},
    )

    vals, _ = adapter._price_trade_rate_swap_paths(spec, ctx)

    np.testing.assert_allclose(vals[0], np.array([100.0, 100.0], dtype=float))
    assert np.max(np.abs(vals[0])) < 1000.0


def test_fx_forward_quote_npv_reports_base_currency_by_dividing_live_spot():
    inputs = _minimal_python_lgm_inputs(model_ccy="EUR", fx_spots={"EURUSD": 1.132337})
    npv_quote = np.array([203_138.757488], dtype=float)
    converted = _convert_fx_forward_npv_to_reporting_ccy(
        npv_quote=npv_quote,
        report_ccy="EUR",
        base_ccy="EUR",
        quote_ccy="USD",
        spot_path=np.array([1.132337], dtype=float),
        inputs=inputs,
    )

    np.testing.assert_allclose(converted, npv_quote / 1.132337, rtol=0.0, atol=1.0e-10)
    assert converted[0] < npv_quote[0]


def test_fx_forward_cross_reporting_converts_jpy_quote_npv_by_dividing_usdjpy():
    inputs = _minimal_python_lgm_inputs(model_ccy="USD", fx_spots={"USDJPY": 110.0})
    converted = _convert_fx_forward_npv_to_reporting_ccy(
        npv_quote=np.array([11_000.0], dtype=float),
        report_ccy="USD",
        base_ccy="EUR",
        quote_ccy="JPY",
        spot_path=np.array([130.0], dtype=float),
        inputs=inputs,
    )

    np.testing.assert_allclose(converted, np.array([100.0], dtype=float), rtol=0.0, atol=1.0e-12)
    assert converted[0] < 1_000.0


def test_fx_forward_cross_reporting_uses_simulated_quote_to_report_fx_path():
    inputs = _minimal_python_lgm_inputs(model_ccy="EUR", fx_spots={"EURUSD": 1.132337})
    npv_quote = np.array([100.0, -250.0], dtype=float)
    converted = _convert_fx_forward_npv_to_reporting_ccy(
        npv_quote=npv_quote,
        report_ccy="EUR",
        base_ccy="GBP",
        quote_ccy="USD",
        spot_path=np.array([1.30, 1.40], dtype=float),
        inputs=inputs,
        quote_to_report_path=np.array([0.80, 0.90], dtype=float),
    )

    np.testing.assert_allclose(converted, np.array([80.0, -225.0]), rtol=0.0, atol=1.0e-12)


def test_standalone_cashflow_pricing_converts_to_reporting_currency():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    spec = _TradeSpec(
        trade=Trade(
            trade_id="CF_FX_TEST",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="Cashflow",
            product=GenericProduct(payload={"trade_type": "Cashflow", "xml": _cashflow_trade_xml(payment_date="2027-03-08", amount=100.0, currency="USD")}),
        ),
        kind="Cashflow",
        notional=100.0,
        ccy="USD",
        sticky_state={
            "ccy": "USD",
            "pay_time": np.array([1.0], dtype=float),
            "amount": np.array([100.0], dtype=float),
        },
    )
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves_by_tenor={"EUR": {}, "USD": {}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="EUR",
        seed=42,
        fx_spots={"USDEUR": 0.5},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=("USD/EUR",),
        torch_device=None,
        trade_specs=(spec,),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )
    shared_fx_sim = _SharedFxSimulation(
        hybrid=None,
        sim={
            "x": {
                "EUR": np.zeros((1, 2), dtype=float),
                "USD": np.zeros((1, 2), dtype=float),
            },
            "s": {
                "USD/EUR": np.full((1, 2), 0.5, dtype=float),
            },
        },
        pair_keys=("USD/EUR",),
    )
    ctx = _PricingContext(
        snapshot=_make_snapshot(),
        inputs=inputs,
        model=_UnitDiscountModel(),
        x_paths=np.zeros((1, 2), dtype=float),
        irs_backend=None,
        shared_fx_sim=shared_fx_sim,
        n_times=1,
        n_paths=2,
        torch_curve_cache={},
        torch_rate_leg_value_cache={},
        irs_curve_cache={},
    )

    vals, _ = adapter._price_trade_cashflow_paths(spec, ctx)

    np.testing.assert_allclose(vals[0], np.array([50.0, 50.0], dtype=float))


def test_standalone_xccy_cashflow_uses_local_currency_ir_state_for_discounting():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    class _StateDiscountModel:
        def discount_bond_paths(self, t, maturities, x_t, p_t, p_T):
            x = np.asarray(x_t, dtype=float)
            mats = np.asarray(maturities, dtype=float)
            return np.exp(-x)[None, :].repeat(mats.size, axis=0)

    spec = _TradeSpec(
        trade=Trade(
            trade_id="CF_FX_STATE_TEST",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="Cashflow",
            product=GenericProduct(payload={"trade_type": "Cashflow", "xml": _cashflow_trade_xml(payment_date="2027-03-08", amount=100.0, currency="USD")}),
        ),
        kind="Cashflow",
        notional=100.0,
        ccy="USD",
        sticky_state={
            "ccy": "USD",
            "pay_time": np.array([1.0], dtype=float),
            "amount": np.array([100.0], dtype=float),
        },
    )
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves_by_tenor={"EUR": {}, "USD": {}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="EUR",
        seed=42,
        fx_spots={"USDEUR": 0.5},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=("USD/EUR",),
        torch_device=None,
        trade_specs=(spec,),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )
    shared_fx_sim = _SharedFxSimulation(
        hybrid=None,
        sim={
            "x": {
                "EUR": np.zeros((1, 2), dtype=float),
                "USD": np.array([[1.0, 2.0]], dtype=float),
            },
            "s": {
                "USD/EUR": np.full((1, 2), 0.5, dtype=float),
            },
        },
        pair_keys=("USD/EUR",),
    )
    ctx = _PricingContext(
        snapshot=_make_snapshot(),
        inputs=inputs,
        model=_StateDiscountModel(),
        x_paths=np.zeros((1, 2), dtype=float),
        irs_backend=None,
        shared_fx_sim=shared_fx_sim,
        n_times=1,
        n_paths=2,
        torch_curve_cache={},
        torch_rate_leg_value_cache={},
        irs_curve_cache={},
    )

    vals, _ = adapter._price_trade_cashflow_paths(spec, ctx)

    np.testing.assert_allclose(vals[0], 50.0 * np.exp(-np.array([1.0, 2.0], dtype=float)))


def test_generic_cashflow_leg_pricing_converts_to_reporting_currency():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    spec = _TradeSpec(
        trade=Trade(
            trade_id="SWAP_CASHFLOW_PRICE",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="Swap",
            product=GenericProduct(
                payload={
                    "trade_type": "Swap",
                    "xml": _generic_cashflow_leg_swap_trade_xml(
                        payments=[("2027-03-08", 100.0), ("2028-03-08", -20.0)],
                        currency="USD",
                    ),
                }
            ),
        ),
        kind="RateSwap",
        notional=100.0,
        ccy="USD",
        legs={
            "rate_legs": [
                {
                    "kind": "CASHFLOW",
                    "ccy": "USD",
                    "pay_time": np.array([1.0, 2.0], dtype=float),
                    "amount": np.array([100.0, -20.0], dtype=float),
                }
            ]
        },
    )
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0], dtype=float),
        valuation_times=np.array([0.0], dtype=float),
        observation_times=np.array([0.0], dtype=float),
        observation_closeout_times=np.array([0.0], dtype=float),
        discount_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves_by_tenor={"EUR": {}, "USD": {}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="EUR",
        seed=42,
        fx_spots={"USDEUR": 0.5},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=("USD/EUR",),
        torch_device=None,
        trade_specs=(spec,),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )
    shared_fx_sim = _SharedFxSimulation(
        hybrid=None,
        sim={
            "x": {
                "EUR": np.zeros((1, 2), dtype=float),
                "USD": np.zeros((1, 2), dtype=float),
            },
            "s": {
                "USD/EUR": np.full((1, 2), 0.5, dtype=float),
            },
        },
        pair_keys=("USD/EUR",),
    )
    ctx = _PricingContext(
        snapshot=_make_snapshot(),
        inputs=inputs,
        model=_UnitDiscountModel(),
        x_paths=np.zeros((1, 2), dtype=float),
        irs_backend=None,
        shared_fx_sim=shared_fx_sim,
        n_times=1,
        n_paths=2,
        torch_curve_cache={},
        torch_rate_leg_value_cache={},
        irs_curve_cache={},
    )

    vals, _ = adapter._price_trade_rate_swap_paths(spec, ctx)

    np.testing.assert_allclose(vals[0], np.array([40.0, 40.0], dtype=float))


def test_classify_portfolio_trades_collects_generic_cashflow_currencies():
    snapshot = _make_snapshot()
    cashflow_trade = Trade(
        trade_id="CF_USD_GENERIC",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Cashflow",
        product=GenericProduct(
            payload={
                "trade_type": "Cashflow",
                "xml": _cashflow_trade_xml(payment_date="2027-03-08", amount=1000.0, currency="USD"),
            }
        ),
    )
    snapshot = replace(snapshot, portfolio=replace(snapshot.portfolio, trades=(cashflow_trade,)))
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    _, _, ccy_set = adapter._classify_portfolio_trades(snapshot, map_snapshot(snapshot))

    assert "USD" in ccy_set


def test_build_shared_fx_simulation_supports_generic_cashflow_trades():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()

    class _FakeHybrid:
        def __init__(self, params):
            self.params = params

        def simulate_paths(self, times, n_paths, rng, log_s0, rd_minus_rf):
            return {
                "x": {
                    "EUR": np.zeros((len(times), n_paths), dtype=float),
                    "USD": np.ones((len(times), n_paths), dtype=float),
                },
                "s": {
                    "USD/EUR": np.full((len(times), n_paths), 0.5, dtype=float),
                },
            }

    adapter._fx_utils = SimpleNamespace(
        build_lgm_params=lambda **kwargs: kwargs,
        MultiCcyLgmParams=lambda **kwargs: kwargs,
        LgmFxHybrid=_FakeHybrid,
    )

    spec = _TradeSpec(
        trade=Trade(
            trade_id="CF_XCCY_SIM",
            counterparty="CP_A",
            netting_set="NS_EUR",
            trade_type="Cashflow",
            product=GenericProduct(payload={"trade_type": "Cashflow", "xml": _cashflow_trade_xml(payment_date="2027-03-08", amount=100.0, currency="USD")}),
        ),
        kind="Cashflow",
        notional=100.0,
        ccy="USD",
        sticky_state={
            "ccy": "USD",
            "pay_time": np.array([1.0], dtype=float),
            "amount": np.array([100.0], dtype=float),
        },
    )
    inputs = _PythonLgmInputs(
        asof="2026-03-08",
        times=np.array([0.0, 1.0], dtype=float),
        valuation_times=np.array([0.0, 1.0], dtype=float),
        observation_times=np.array([0.0, 1.0], dtype=float),
        observation_closeout_times=np.array([0.0, 1.0], dtype=float),
        discount_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves={"EUR": (lambda t: 1.0), "USD": (lambda t: 1.0)},
        forward_curves_by_tenor={"EUR": {}, "USD": {}},
        forward_curves_by_name={},
        swap_index_forward_tenors={},
        inflation_curves={},
        xva_discount_curve=None,
        funding_borrow_curve=None,
        funding_lend_curve=None,
        survival_curves={},
        hazard_times={},
        hazard_rates={},
        recovery_rates={},
        lgm_params={"alpha_times": (), "alpha_values": (0.01,), "kappa_times": (), "kappa_values": (0.03,), "shift": 0.0, "scaling": 1.0},
        model_ccy="EUR",
        seed=42,
        fx_spots={"USDEUR": 0.5},
        fx_vols={},
        swaption_normal_vols={},
        cms_correlations={},
        stochastic_fx_pairs=("USD/EUR",),
        torch_device=None,
        trade_specs=(spec,),
        unsupported=(),
        mpor=SimpleNamespace(),
        input_provenance={},
        input_fallbacks=(),
    )
    snapshot = _make_snapshot()

    shared = adapter._build_shared_fx_simulation(snapshot, inputs, n_paths=2)

    assert shared is not None
    assert shared.pair_keys == ("USD/EUR",)


def test_parse_swap_index_forward_tenors_caches_conventions_root():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    conventions_xml = """
    <Conventions>
      <Swap>
        <Id>EUR_SWAP_6M</Id>
        <Index>EUR-EURIBOR-6M</Index>
      </Swap>
      <SwapIndex>
        <Id>EUR-CMS-10Y</Id>
        <Conventions>EUR_SWAP_6M</Conventions>
      </SwapIndex>
    </Conventions>
    """.strip()

    with patch("pythonore.runtime.runtime.ET.fromstring", wraps=ET.fromstring) as fromstring:
        first = adapter._parse_swap_index_forward_tenors(conventions_xml)
        second = adapter._parse_swap_index_forward_tenors(conventions_xml)

    assert first == {"EUR-CMS-10Y": "6M"}
    assert second == first
    assert fromstring.call_count == 1


def test_generic_bermudan_runtime_drops_past_exercise_dates():
    snapshot = _make_snapshot()
    trade = Trade(
        trade_id="BERM_PAST_EX",
        counterparty="CP_A",
        netting_set="NS_EUR",
        trade_type="Swaption",
        product=GenericProduct(
            payload={
                "trade_type": "Swaption",
                "xml": _generic_bermudan_swaption_trade_xml().replace(
                    "<ExerciseDate>2026-09-08</ExerciseDate>",
                    "<ExerciseDate>2025-09-08</ExerciseDate>",
                    1,
                ),
            }
        ),
    )
    snapshot = replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=(trade,)),
        config=replace(snapshot.config, analytics=("CVA",), xml_buffers={"simulation.xml": _simulation_xml_with_grid("4,6M")}),
    )
    adapter = XVAEngine.python_lgm_default(fallback_to_swig=False).adapter
    adapter._ensure_py_lgm_imports()
    fake_legs = {
        "float_index": "EUR-EURIBOR-6M",
        "fixed_notional": np.array([1_000_000.0], dtype=float),
    }
    with patch.object(adapter._irs_utils, "load_swap_legs_from_portfolio_root", return_value=fake_legs):
        state = adapter._build_generic_swaption_state(trade, snapshot)
    assert state is not None
    ex = np.asarray(state["definition"].exercise_times, dtype=float)
    assert ex.size == 1
    assert np.all(ex >= 0.0)


def test_torch_swap_pricer_handles_negative_schedule_times():
    pytest = __import__("pytest")
    torch = pytest.importorskip("torch")
    from pythonore.compute.lgm import LGM1F, LGMParams
    from pythonore.compute.lgm_torch_xva import (
        TorchDiscountCurve,
        deflate_lgm_npv_paths_torch_batched,
        swap_npv_paths_from_ore_legs_dual_curve_torch,
    )

    model = LGM1F(LGMParams.constant(alpha=0.01, kappa=0.03))
    curve = TorchDiscountCurve(
        times=np.array([0.0, 1.0, 5.0], dtype=float),
        dfs=np.array([1.0, 0.98, 0.90], dtype=float),
        device="cpu",
        dtype=torch.float64,
    )
    legs = {
        "fixed_pay_time": np.array([-0.25, 1.0], dtype=float),
        "fixed_amount": np.array([100.0, 100.0], dtype=float),
        "fixed_start_time": np.array([-0.75, 0.5], dtype=float),
        "float_pay_time": np.array([0.5, 1.0], dtype=float),
        "float_start_time": np.array([-0.5, 0.5], dtype=float),
        "float_end_time": np.array([0.5, 1.0], dtype=float),
        "float_fixing_time": np.array([-0.5, 0.5], dtype=float),
        "float_accrual": np.array([0.5, 0.5], dtype=float),
        "float_index_accrual": np.array([0.5, 0.5], dtype=float),
        "float_notional": np.array([1_000_000.0, 1_000_000.0], dtype=float),
        "float_sign": np.array([1.0, 1.0], dtype=float),
        "float_spread": np.array([np.nan, 0.001], dtype=float),
        "float_coupon": np.array([0.0, 0.0], dtype=float),
    }
    times = np.array([-0.25, 0.0, 0.5, 1.0], dtype=float)
    x_paths = np.zeros((times.size, 4), dtype=float)
    npv = swap_npv_paths_from_ore_legs_dual_curve_torch(
        model,
        curve,
        curve,
        legs,
        times,
        x_paths,
        return_numpy=True,
    )
    deflated = deflate_lgm_npv_paths_torch_batched(
        model,
        curve,
        times,
        x_paths,
        npv,
        return_numpy=True,
    )
    assert np.all(np.isfinite(npv))
    assert np.all(np.isfinite(deflated))
