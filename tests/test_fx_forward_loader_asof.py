from datetime import date
import math
import xml.etree.ElementTree as ET

from pythonore.domain.dataclasses import FXForward
from pythonore.io.loader import _parse_product_from_trade_xml


def test_fx_forward_maturity_uses_ore_asof_date():
    trade = ET.fromstring(
        """<Trade id="FXFWD">
        <FxForwardData>
          <ValueDate>2026-03-01</ValueDate>
          <BoughtCurrency>EUR</BoughtCurrency>
          <BoughtAmount>1000000</BoughtAmount>
          <SoldCurrency>USD</SoldCurrency>
          <SoldAmount>1100000</SoldAmount>
        </FxForwardData>
        </Trade>"""
    )

    product = _parse_product_from_trade_xml(
        trade,
        "FxForward",
        asof_date="2016-02-05",
        model_day_counter="A365",
    )

    expected_payment_date = date(2026, 3, 3)  # ORE default: T+2 on the EUR/USD joint calendar.
    expected_years = (expected_payment_date - date(2016, 2, 5)).days / 365.0
    assert isinstance(product, FXForward)
    assert math.isclose(product.maturity_years, expected_years)
    assert product.value_date == "2026-03-01"
    assert product.payment_date == expected_payment_date.isoformat()


def test_fx_forward_uses_pair_calendar_and_model_day_counter():
    trade = ET.fromstring(
        """<Trade id="FXFWD">
        <FxForwardData>
          <ValueDate>2026-03-01</ValueDate>
          <BoughtCurrency>EUR</BoughtCurrency>
          <BoughtAmount>1000000</BoughtAmount>
          <SoldCurrency>USD</SoldCurrency>
          <SoldAmount>1100000</SoldAmount>
        </FxForwardData>
        </Trade>"""
    )
    conventions = """<Conventions><FX>
      <Id>EUR-USD-FX-CONVENTIONS</Id>
      <SpotDays>0</SpotDays>
      <SourceCurrency>EUR</SourceCurrency>
      <TargetCurrency>USD</TargetCurrency>
      <AdvanceCalendar>TARGET,US, UK</AdvanceCalendar>
    </FX></Conventions>"""

    product = _parse_product_from_trade_xml(
        trade,
        "FxForward",
        asof_date="2016-02-05",
        conventions_xml=conventions,
        model_day_counter="A365",
    )

    expected_payment_date = date(2026, 3, 2)
    assert isinstance(product, FXForward)
    assert product.value_date == "2026-03-01"
    assert product.payment_date == expected_payment_date.isoformat()
    assert math.isclose(product.maturity_years, (expected_payment_date - date(2016, 2, 5)).days / 365.0)
