from __future__ import annotations

import math

import pytest

ql = pytest.importorskip("QuantLib")

from pythonore.io.ore_snapshot import fit_configured_default_curves_from_quote_inputs


TODAYSMARKET = """<TodaysMarket>
  <Configuration id="default"><DefaultCurvesId>default</DefaultCurvesId></Configuration>
  <DefaultCurves id="default">
    <DefaultCurve name="BANK">Default/USD/BANK_SR_USD</DefaultCurve>
  </DefaultCurves>
</TodaysMarket>"""

CURVECONFIG = """<CurveConfiguration><DefaultCurves><DefaultCurve>
  <CurveId>BANK_SR_USD</CurveId><Type>SpreadCDS</Type><Currency>USD</Currency>
  <DiscountCurve>Yield/USD/USD3M</DiscountCurve><DayCounter>A365</DayCounter>
  <RecoveryRate>RECOVERY_RATE/RATE/BANK/SR/USD</RecoveryRate>
  <Quotes>
    <Quote>CDS/CREDIT_SPREAD/BANK/SR/USD/1Y</Quote>
    <Quote>CDS/CREDIT_SPREAD/BANK/SR/USD/5Y</Quote>
    <Quote>CDS/CREDIT_SPREAD/BANK/SR/USD/10Y</Quote>
  </Quotes><Conventions>CDS-STANDARD-CONVENTIONS</Conventions>
</DefaultCurve></DefaultCurves></CurveConfiguration>"""

CONVENTIONS = """<Conventions><CDS>
  <Id>CDS-STANDARD-CONVENTIONS</Id><SettlementDays>1</SettlementDays>
  <Calendar>WeekendsOnly</Calendar><Frequency>Quarterly</Frequency>
  <PaymentConvention>Following</PaymentConvention><Rule>CDS2015</Rule>
  <DayCounter>A360</DayCounter><SettlesAccrual>true</SettlesAccrual>
  <PaysAtDefaultTime>true</PaysAtDefaultTime>
</CDS></Conventions>"""


def _raw_quotes():
    return [
        {"key": "RECOVERY_RATE/RATE/BANK/SR/USD", "value": 0.4},
        *(
            {"key": f"CDS/CREDIT_SPREAD/BANK/SR/USD/{tenor}", "value": 0.01}
            for tenor in ("1Y", "5Y", "10Y")
        ),
    ]


def _discount_curve():
    reference = ql.Date(5, 2, 2016)
    ql.Settings.instance().evaluationDate = reference
    curve = ql.FlatForward(reference, 0.01, ql.Actual365Fixed())
    curve.enableExtrapolation()
    return curve


def test_configured_spread_cds_bootstrap_reprices_raw_quotes_and_uses_configured_conventions():
    result = fit_configured_default_curves_from_quote_inputs(
        "2016-02-05",
        _raw_quotes(),
        TODAYSMARKET,
        CURVECONFIG,
        CONVENTIONS,
        {"USD3M": _discount_curve()},
        curve_names=("BANK",),
    )["BANK"]

    assert [helper.impliedQuote() for helper in result["helpers"]] == pytest.approx(
        [0.01, 0.01, 0.01], abs=1.0e-10
    )
    assert result["recovery_rate"] == pytest.approx(0.4)
    assert result["survival_curve"](0.0) == pytest.approx(1.0)
    assert 1.0 > result["survival_curve"](1.0) > result["survival_curve"](5.0) > result["survival_curve"](10.0)
    # The configured CDS helper fit is not the old spread/LGD flat hazard.
    flat_proxy = math.exp(-(0.01 / (1.0 - 0.4)))
    assert abs(result["survival_curve"](1.0) - flat_proxy) > 1.0e-4


def test_configured_spread_cds_bootstrap_fails_when_a_configured_quote_is_missing():
    quotes = [quote for quote in _raw_quotes() if not quote["key"].endswith("/5Y")]
    with pytest.raises(ValueError, match="missing raw quote.*5Y"):
        fit_configured_default_curves_from_quote_inputs(
            "2016-02-05",
            quotes,
            TODAYSMARKET,
            CURVECONFIG,
            CONVENTIONS,
            {"USD3M": _discount_curve()},
            curve_names=("BANK",),
        )
