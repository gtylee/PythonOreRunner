from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pythonore.domain.dataclasses import (
    FixingsData,
    GenericProduct,
    MarketData,
    MarketQuote,
    Portfolio,
    Trade,
    XVAConfig,
    XVASnapshot,
)
from pythonore.runtime.case_sensitivity import run_case_sensitivities


def _fx_snapshot():
    asof = "2026-01-02"
    portfolio_xml = """<Portfolio><Trade id="FX1"><TradeType>FxForward</TradeType>
      <FxForwardData><ValueDate>2027-01-02</ValueDate></FxForwardData></Trade></Portfolio>"""
    return XVASnapshot(
        market=MarketData(asof=asof, raw_quotes=(MarketQuote(asof, "FX/RATE/EUR/USD", 1.1),)),
        fixings=FixingsData(),
        portfolio=Portfolio(trades=(Trade(
            trade_id="FX1", counterparty="CPTY", netting_set="NS1",
            trade_type="FxForward", product=GenericProduct(payload={}),
        ),)),
        config=XVAConfig(asof=asof, base_currency="EUR", xml_buffers={"portfolio.xml": portfolio_xml}),
    )


def test_unsupported_product_uses_python_quote_bump_fallback(tmp_path):
    source = tmp_path / "Input" / "ore.xml"
    source.parent.mkdir()
    source.write_text("<ORE/>", encoding="utf-8")
    snapshot = _fx_snapshot()

    class FakeEngine:
        def prepare_sensitivity_snapshot(self, case, **kwargs):
            return case

        def create_session(self, case):
            value = sum(quote.value for quote in case.market.raw_quotes) * 100.0
            return SimpleNamespace(run=lambda **kwargs: SimpleNamespace(pv_total=value, xva_by_metric={}))

    with (
        patch("pythonore.runtime.case_sensitivity.XVALoader.from_files", return_value=snapshot),
        patch("pythonore.runtime.case_sensitivity.XVAEngine.python_lgm_default", return_value=FakeEngine()),
    ):
        risk = run_case_sensitivities(
            source,
            metric="NPV",
            method="auto",
            paths=16,
        )

    assert risk.method == "python-bump"
    assert risk.reason == "outside domestic vanilla-swap AAD coverage: FX1"
    assert risk.trade_ids == ("FX1",)
    assert risk.value == pytest.approx(110.0)
    assert risk.rows[0][:2] == ("FX/RATE/EUR/USD", None)
    assert risk.rows[0][2] == pytest.approx(0.01)


def test_aad_only_mode_rejects_non_swap_products(tmp_path):
    source = tmp_path / "Input" / "ore.xml"
    source.parent.mkdir()
    source.write_text("<ORE/>", encoding="utf-8")
    snapshot = _fx_snapshot()

    with patch("pythonore.runtime.case_sensitivity.XVALoader.from_files", return_value=snapshot):
        with pytest.raises(ValueError, match="outside domestic vanilla-swap AAD coverage"):
            run_case_sensitivities(source, metric="NPV", method="aad", paths=16)
