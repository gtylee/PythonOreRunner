from datetime import date
import math
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

from pythonore.domain.dataclasses import FXForward
from pythonore.compute.irs_xva_utils import _time_from_dates
from pythonore.io.loader import XVALoader, _parse_product_from_trade_xml


REPO_ROOT = Path(__file__).resolve().parents[1]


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


def test_ore_loader_defaults_date_backed_fx_maturity_to_simulation_clock():
    with tempfile.TemporaryDirectory() as tmp:
        case_root = Path(tmp) / "InputOnlyFx"
        shutil.copytree(REPO_ROOT / "Examples" / "InputOnlyFx", case_root)
        case_input = case_root / "Input"
        assert not (case_root / "Output").exists()
        assert not (case_root / "ExpectedOutput").exists()

        snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")
        trade = next(
            item for item in snapshot.portfolio.trades
            if item.trade_id == "GBPUSD_FWD_1Y"
        )
        product = trade.product
        assert isinstance(product, FXForward)
        expected = _time_from_dates(
            date(2016, 2, 5), date(2017, 2, 6), "ACTUALACTUAL(ISDA)"
        )
        assert math.isclose(product.maturity_years, expected, rel_tol=0.0, abs_tol=1.0e-14)

        simulation_path = case_input / "simulation.xml"
        simulation_path.write_text(
            "<Simulation><DayCounter>A365F</DayCounter></Simulation>",
            encoding="utf-8",
        )
        configured_snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")
        configured_trade = next(
            item for item in configured_snapshot.portfolio.trades
            if item.trade_id == "GBPUSD_FWD_1Y"
        )
        configured_expected = _time_from_dates(
            date(2016, 2, 5), date(2017, 2, 6), "A365F"
        )
        assert math.isclose(
            configured_trade.product.maturity_years,
            configured_expected,
            rel_tol=0.0,
            abs_tol=1.0e-14,
        )
