import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from pythonore.domain.dataclasses import GenericProduct

from pythonore.domain.dataclasses import MarketQuote
from pythonore.runtime.sensitivity import (
    OreSnapshotPythonLgmSensitivityComparator,
    PythonSensitivityEntry,
    _portfolio_has_irs_trades,
    _portfolio_factor_predicate,
    _prune_native_factor_setup_for_portfolio,
    _sample_times_for_legs,
)
from pythonore.runtime.runtime import ORESwigAdapter, PythonLgmAdapter


def test_sensitivity_comparator_defaults_to_native_only():
    comparator = OreSnapshotPythonLgmSensitivityComparator()
    assert comparator.engine.adapter.fallback_to_swig is False


def test_ore_swig_adapter_primes_engine_swig_paths(tmp_path, monkeypatch):
    engine_root = tmp_path / "Engine"
    swig_root = engine_root / "ORE-SWIG"
    build_lib = swig_root / "build" / "lib.fake"
    build_lib.mkdir(parents=True)
    swig_root.mkdir(exist_ok=True)
    monkeypatch.setattr("pythonore.runtime.swig.find_engine_repo_root", lambda: engine_root)
    original_path = list(sys.path)
    try:
        adapter = object.__new__(ORESwigAdapter)
        adapter._prime_swig_module_search_path()
        assert str(swig_root) in sys.path
        assert str(build_lib) in sys.path
    finally:
        sys.path[:] = original_path


def test_compute_python_sensitivities_uses_fast_npv_path_when_available():
    comparator = OreSnapshotPythonLgmSensitivityComparator(engine=SimpleNamespace())
    snapshot = SimpleNamespace(
        market=SimpleNamespace(
            raw_quotes=(
                MarketQuote(date="2026-03-21", key="ZERO/RATE/EUR/1Y", value=0.01),
            )
        ),
        config=SimpleNamespace(xml_buffers={}, params={}),
    )
    expected = [
        PythonSensitivityEntry(
            raw_quote_key="curve:DiscountCurve/EUR/0/1Y",
            normalized_factor="zero:EUR:1Y",
            ore_factor="DiscountCurve/EUR/0/1Y",
            shift_size=1.0e-4,
            base_value=0.0,
            base_metric_value=1.0,
            bumped_up_metric_value=1.1,
            bumped_down_metric_value=0.9,
            delta=0.1,
        )
    ]
    with patch.object(
        comparator,
        "_compute_python_npv_sensitivities_fast",
        return_value=expected,
    ) as mocked_fast:
        out = comparator.compute_python_sensitivities(
            snapshot,
            metric="NPV",
            factor_shifts={"zero:EUR:1Y": 1.0e-4},
            output_mode="bump_change",
        )
    assert out == expected
    mocked_fast.assert_called_once()


def test_compute_python_sensitivities_passes_progress_callback_to_fast_path():
    comparator = OreSnapshotPythonLgmSensitivityComparator(engine=SimpleNamespace())
    snapshot = SimpleNamespace(
        market=SimpleNamespace(
            raw_quotes=(MarketQuote(date="2026-03-21", key="ZERO/RATE/EUR/1Y", value=0.01),)
        ),
        config=SimpleNamespace(xml_buffers={}, params={}),
    )
    callback = lambda completed, total, factor: None
    with patch.object(
        comparator,
        "_compute_python_npv_sensitivities_fast",
        return_value=[],
    ) as mocked_fast:
        comparator.compute_python_sensitivities(
            snapshot,
            metric="NPV",
            factor_shifts={"zero:EUR:1Y": 1.0e-4},
            output_mode="bump_change",
            progress_callback=callback,
        )
    assert mocked_fast.call_args.kwargs["progress_callback"] is callback


def test_xva_metric_sensitivities_reuse_each_bump_valuation():
    class _Engine:
        def __init__(self):
            self.run_count = 0
            self.base_values = {"CVA": 100.0, "DVA": 200.0, "FBA": 300.0, "FCA": 400.0}
            self.bump_values = {"CVA": 2.0, "DVA": 3.0, "FBA": 4.0, "FCA": 5.0}

        def prepare_sensitivity_snapshot(self, snapshot, **kwargs):
            return snapshot

        def create_session(self, snapshot):
            engine = self

            class _Session:
                def run(self, return_cubes=False):
                    engine.run_count += 1
                    bump = float(getattr(snapshot, "bump", 0.0))
                    return SimpleNamespace(
                        pv_total=0.0,
                        xva_by_metric={
                            metric: value + bump * engine.bump_values[metric]
                            for metric, value in engine.base_values.items()
                        },
                    )

            return _Session()

    engine = _Engine()
    comparator = OreSnapshotPythonLgmSensitivityComparator(engine=engine)
    snapshot = SimpleNamespace(
        market=SimpleNamespace(raw_quotes=()),
        config=SimpleNamespace(params={}, xml_buffers={}),
    )
    curve_specs = {
        "zero:EUR:1Y": {
            "kind": "discount",
            "ccy": "EUR",
            "target_time": 1.0,
            "node_times": [1.0],
            "ore_factor": "DiscountCurve/EUR/0/1Y",
        }
    }

    def _bump_snapshot(_snapshot, _spec, shift_size, _frozen_float_spreads=None):
        return SimpleNamespace(
            market=snapshot.market,
            config=snapshot.config,
            bump=1.0 if shift_size > 0.0 else -1.0,
        )

    with patch.object(comparator, "_discover_supported_quotes", return_value={}), patch.object(
        comparator, "_bump_snapshot_curve", side_effect=_bump_snapshot
    ):
        cva = comparator.compute_python_sensitivities(
            snapshot,
            metric="CVA",
            factor_shifts={"zero:EUR:1Y": 1.0e-4},
            curve_factor_specs=curve_specs,
            output_mode="bump_change",
            compute_down_bump=False,
        )
        dva = comparator.compute_python_sensitivities(
            snapshot,
            metric="DVA",
            factor_shifts={"zero:EUR:1Y": 1.0e-4},
            curve_factor_specs=curve_specs,
            output_mode="bump_change",
            compute_down_bump=False,
        )

    assert engine.run_count == 2
    assert cva[0].delta == 2.0
    assert dva[0].delta == 3.0
    assert cva[0].down_bump_computed is False


def test_supports_fast_npv_sensitivity_for_native_rate_option_kinds():
    comparator = OreSnapshotPythonLgmSensitivityComparator(engine=SimpleNamespace())
    snapshot = SimpleNamespace()
    fake_inputs = SimpleNamespace(
        unsupported=(),
        trade_specs=(
            SimpleNamespace(kind="IRS"),
            SimpleNamespace(kind="RateSwap"),
            SimpleNamespace(kind="CapFloor"),
            SimpleNamespace(kind="Swaption"),
        ),
    )
    comparator.engine.adapter = SimpleNamespace(
        _ensure_py_lgm_imports=lambda: None,
        _extract_inputs=lambda snapshot, mapped: fake_inputs,
    )
    with patch("pythonore.runtime.sensitivity.map_snapshot", return_value=object()):
        assert comparator._supports_fast_npv_sensitivity(snapshot) is True


def test_resolve_swap_npv_backend_skips_torch_for_small_irs_books():
    comparator = OreSnapshotPythonLgmSensitivityComparator(engine=SimpleNamespace())
    inputs = SimpleNamespace(trade_specs=(SimpleNamespace(kind="IRS"),))
    assert comparator._resolve_swap_npv_backend(inputs) is None


def test_resolve_swap_npv_backend_skips_torch_when_no_irs_are_present():
    comparator = OreSnapshotPythonLgmSensitivityComparator(engine=SimpleNamespace())
    inputs = SimpleNamespace(trade_specs=(SimpleNamespace(kind="RateSwap"),))
    assert comparator._resolve_swap_npv_backend(inputs) is None


def test_portfolio_has_irs_trades_detects_native_irs_products():
    snapshot = SimpleNamespace(
        portfolio=SimpleNamespace(
            trades=(SimpleNamespace(product=SimpleNamespace(product_type="IRS")),)
        )
    )
    assert _portfolio_has_irs_trades(snapshot) is True


def test_parse_model_params_honors_simulation_xml_source_for_ore_case():
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    snapshot = SimpleNamespace(
        config=SimpleNamespace(
            params={"python.lgm_param_source": "simulation_xml"},
            source_meta=SimpleNamespace(path="/tmp/fake/ore.xml"),
        )
    )
    expected = {
        "alpha_times": np.array([], dtype=float),
        "alpha_values": np.array([0.01], dtype=float),
        "kappa_times": np.array([], dtype=float),
        "kappa_values": np.array([0.03], dtype=float),
        "shift": 0.0,
        "scaling": 1.0,
    }
    with patch.object(adapter, "_is_ore_case_snapshot", return_value=True):
        with patch("pythonore.runtime.lgm.market._parse_lgm_params_from_simulation_xml_text", return_value=expected) as mocked:
            params, source = adapter._parse_model_params({"simulation.xml": "<Simulation/>"}, "USD", snapshot)
    assert source == "simulation"
    assert params is expected
    mocked.assert_called_once_with("<Simulation/>", ccy_key="USD")


def test_sample_times_for_legs_collects_relevant_curve_points():
    legs = {
        "fixed_pay_time": [1.0, 2.0],
        "float_start_time": [0.5, 1.5],
        "float_end_time": [1.0, 2.0],
        "float_pay_time": [1.0, 2.0],
        "float_fixing_time": [0.4, 1.4],
    }
    out = _sample_times_for_legs(legs, include_float_coupon_dates=True)
    assert out.tolist() == [0.0, 0.4, 0.5, 1.0, 1.4, 1.5, 2.0]


def test_portfolio_factor_predicate_prunes_irrelevant_currencies_for_eur_swap():
    trade = SimpleNamespace(
        counterparty="CPTY_A",
        product=SimpleNamespace(ccy="EUR", float_index="EUR-EURIBOR-6M"),
    )
    snapshot = SimpleNamespace(
        portfolio=SimpleNamespace(trades=(trade,)),
        config=SimpleNamespace(base_currency="EUR"),
    )
    keep = _portfolio_factor_predicate(snapshot)
    assert keep("zero:EUR:5Y") is True
    assert keep("fwd:EUR:6M:5Y") is True
    assert keep("hazard:CPTY_A:5Y") is True
    assert keep("zero:CHF:5Y") is False
    assert keep("fwd:CHF:3M:5Y") is False


def test_prune_native_factor_setup_for_portfolio_keeps_only_relevant_factors():
    trade = SimpleNamespace(
        counterparty="CPTY_A",
        product=SimpleNamespace(ccy="EUR", float_index="EUR-EURIBOR-6M"),
    )
    snapshot = SimpleNamespace(
        portfolio=SimpleNamespace(trades=(trade,)),
        config=SimpleNamespace(base_currency="EUR"),
    )
    factor_shifts = {
        "zero:EUR:5Y": 1.0e-4,
        "fwd:EUR:6M:5Y": 1.0e-4,
        "zero:CHF:5Y": 1.0e-4,
    }
    curve_specs = {
        "zero:EUR:5Y": {"kind": "discount"},
        "fwd:EUR:6M:5Y": {"kind": "forward"},
        "zero:CHF:5Y": {"kind": "discount"},
    }
    labels = {
        "zero:EUR:5Y": "DiscountCurve/EUR/0/5Y",
        "fwd:EUR:6M:5Y": "IndexCurve/EUR-EURIBOR-6M/0/5Y",
        "zero:CHF:5Y": "DiscountCurve/CHF/0/5Y",
    }
    pruned_shifts, pruned_specs, pruned_labels, pruned_count = _prune_native_factor_setup_for_portfolio(
        snapshot,
        factor_shifts=factor_shifts,
        curve_factor_specs=curve_specs,
        factor_labels=labels,
    )
    assert set(pruned_shifts) == {"zero:EUR:5Y", "fwd:EUR:6M:5Y"}
    assert set(pruned_specs) == {"zero:EUR:5Y", "fwd:EUR:6M:5Y"}
    assert set(pruned_labels) == {"zero:EUR:5Y", "fwd:EUR:6M:5Y"}
    assert pruned_count == 1


def test_portfolio_factor_predicate_prunes_tenors_beyond_trade_horizon():
    trade = SimpleNamespace(
        counterparty="CPTY_A",
        product=SimpleNamespace(ccy="USD", float_index="USD-LIBOR-3M", maturity_years=10.0),
    )
    snapshot = SimpleNamespace(
        portfolio=SimpleNamespace(trades=(trade,)),
        config=SimpleNamespace(base_currency="USD", asof="2025-02-10"),
    )
    keep = _portfolio_factor_predicate(snapshot)
    assert keep("zero:USD:10Y") is True
    assert keep("fwd:USD:3M:10Y") is True
    assert keep("zero:USD:30Y") is False
    assert keep("fwd:USD:3M:30Y") is False


def test_portfolio_factor_predicate_parses_generic_product_horizon_and_index():
    payload = {
        "xml": """
<SwapData>
  <LegData>
    <LegType>Floating</LegType>
    <Currency>USD</Currency>
    <ScheduleData>
      <Rules>
        <StartDate>2025-02-10</StartDate>
        <EndDate>2030-02-10</EndDate>
      </Rules>
    </ScheduleData>
    <FloatingLegData>
      <Index>USD-SOFR-3M</Index>
    </FloatingLegData>
  </LegData>
</SwapData>
""",
    }
    trade = SimpleNamespace(
        counterparty="CPTY_A",
        product=GenericProduct(payload=payload),
    )
    snapshot = SimpleNamespace(
        portfolio=SimpleNamespace(trades=(trade,)),
        config=SimpleNamespace(base_currency="USD", asof="2025-02-10"),
    )
    keep = _portfolio_factor_predicate(snapshot)
    assert keep("fwd:USD:3M:5Y") is True
    assert keep("fwd:USD:3M:10Y") is False
