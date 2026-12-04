"""Regression checks for ORE ZeroSpread funding curves in raw-quote mode."""

from __future__ import annotations

from dataclasses import replace
import math
from datetime import date, timedelta
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pythonore.io.loader import XVALoader
from pythonore.compute.irs_xva_utils import _time_from_dates
from pythonore.io.ore_snapshot import (
    fit_discount_curves_from_programmatic_quotes,
    fit_projection_curve_with_quantlib_discount_curve,
)
from pythonore.mapping.mapper import map_snapshot
from pythonore.runtime.runtime import PythonLgmAdapter
from pythonore.runtime.exceptions import EngineRunError
from pythonore.runtime.runtime_impl import (
    _calibrate_cclgm_fx_sigma_from_atm_quotes,
    _piecewise_fx_sigma_from_atm_quotes,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_piecewise_fx_sigma_fit_matches_atm_total_variance_at_bucket_dates():
    grid, sigmas = _piecewise_fx_sigma_from_atm_quotes(
        ((1.0, 0.20), (2.0, 0.18), (4.0, 0.19)),
        (1.0, 2.0, 4.0),
    )
    assert grid == (1.0, 2.0, 4.0)
    assert len(sigmas) == len(grid) + 1
    for expiry, market_vol in ((1.0, 0.20), (2.0, 0.18), (4.0, 0.19)):
        bucket_edges = (0.0, *grid)
        variance = sum(
            sigmas[index] ** 2 * (min(expiry, bucket_edges[index + 1]) - bucket_edges[index])
            for index in range(len(grid))
            if expiry > bucket_edges[index]
        )
        assert math.isclose(variance, market_vol**2 * expiry, rel_tol=0.0, abs_tol=1.0e-14)


def test_cclgm_fx_sigma_bootstrap_uses_calibration_expiries_and_recovers_black_buckets():
    class FlatUnitHLgm:
        alpha_times = ()
        kappa_times = ()

        def __init__(self, rate_vol):
            self.rate_vol = float(rate_vol)

        @staticmethod
        def H(t):
            return np.ones_like(np.asarray(t, dtype=float))

        def zeta(self, t):
            return self.rate_vol**2 * float(t)

        def alpha(self, t):
            return np.full_like(np.asarray(t, dtype=float), self.rate_vol)

    expiries = (1.0, 2.0, 4.0)
    quotes = ((1.0, 0.20), (2.0, 0.18), (4.0, 0.19))
    sigma_times, sigma_values = _calibrate_cclgm_fx_sigma_from_atm_quotes(
        quotes,
        expiries,
        FlatUnitHLgm(0.01),
        FlatUnitHLgm(0.02),
        rho_dom_foreign=0.3,
        rho_dom_fx=0.0,
        rho_foreign_fx=0.0,
    )
    assert sigma_times == expiries[:-1]
    assert len(sigma_values) == len(expiries)
    for expiry, market_vol in quotes:
        total_variance = sum(
            sigma_values[index] ** 2 * (min(expiry, edge) - prior)
            for index, (prior, edge) in enumerate(zip((0.0, *sigma_times), (*sigma_times, float("inf"))))
            if expiry > prior
        )
        assert math.isclose(total_variance, market_vol**2 * expiry, rel_tol=0.0, abs_tol=1.0e-12)


def test_raw_quote_fit_composes_configured_zero_spread_funding_curves():
    snapshot = XVALoader.from_files(
        str(REPO_ROOT / "Examples" / "Exposure" / "Input"),
        ore_file="ore_equity.xml",
    )
    snapshot = replace(
        snapshot,
        config=replace(
            snapshot.config,
            params={
                **snapshot.config.params,
                "python.curve_fit_mode": "ore_fit",
                "python.use_ore_output_curves": "N",
            },
        ),
    )

    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()
    inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))

    assert inputs.input_provenance["market"] == "ore_quote_fit"
    assert inputs.funding_borrow_curve is not None
    assert inputs.funding_lend_curve is not None

    # BANK_EUR_BORROW is EUR1D - 10 bp and BANK_EUR_LEND is EUR1D + 50 bp.
    # Their discount-factor ratio therefore depends only on the 60 bp spread.
    asof = date(2016, 2, 5)
    for years in (1.0, 2.0, 5.0, 10.0):
        observed_ratio = inputs.funding_borrow_curve(years) / inputs.funding_lend_curve(years)
        approximate_date = asof + timedelta(days=round(years * 365.25))
        event_date = min(
            (approximate_date + timedelta(days=offset) for offset in range(-2, 3)),
            key=lambda candidate: abs(_time_from_dates(asof, candidate, "ACTUALACTUAL(ISDA)") - years),
        )
        curve_time = (event_date - asof).days / 365.0
        assert math.isclose(observed_ratio, math.exp(0.006 * curve_time), rel_tol=1.0e-12, abs_tol=1.0e-12)

    # The funding curves must reference the configured EUR1D OIS curve rather
    # than the generic single-curve approximation used for ordinary swaps.
    ten_year_curve_date = asof + timedelta(days=3650)
    ten_year_event_time = _time_from_dates(asof, ten_year_curve_date, "ACTUALACTUAL(ISDA)")
    assert math.isclose(
        inputs.discount_curves["EUR"](ten_year_event_time),
        0.9610067609394196,
        rel_tol=0.0,
        abs_tol=2.0e-8,
    )


def test_raw_quote_fit_uses_eur_reference_discounting_for_the_6m_projection_curve():
    snapshot = XVALoader.from_files(
        str(REPO_ROOT / "Examples" / "Exposure" / "Input"),
        ore_file="ore_swap.xml",
    )
    snapshot = replace(
        snapshot,
        config=replace(
            snapshot.config,
            params={
                **snapshot.config.params,
                "python.curve_fit_mode": "ore_fit",
                "python.use_ore_output_curves": "N",
            },
        ),
    )

    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()
    inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))

    forward_curve = inputs.forward_curves_by_name["EUR-EURIBOR-6M"]
    assert inputs.input_provenance["market"] == "ore_quote_fit"
    # Fresh ORE curves.csv reports 0.932623418377414 on the same 2026-02-05
    # date. The prior hard-coded expectation predated configured helper fitting.
    assert math.isclose(forward_curve(10.0), 0.932623418377414, rel_tol=0.0, abs_tol=2.0e-7)


def test_usd_libor_curve_fit_uses_usd_overnight_discount_curve():
    input_root = REPO_ROOT / "Examples" / "Input"
    curve_root = ET.parse(input_root / "curveconfig.xml").getroot()
    convention_root = ET.parse(input_root / "conventions.xml").getroot()
    market_quotes: dict[str, float] = {}
    with (input_root / "market_20160205.txt").open(encoding="utf-8") as market_file:
        for line in market_file:
            fields = line.split()
            if len(fields) >= 3 and fields[0] == "20160205":
                market_quotes[fields[1].strip().upper()] = float(fields[2])

    curve_nodes = {
        (node.findtext("./CurveId") or "").strip(): node
        for node in curve_root.findall("./YieldCurves/YieldCurve")
    }

    def configured_quotes(curve_id: str) -> list[tuple[str, float]]:
        node = curve_nodes[curve_id]
        return [
            (key, market_quotes[key.upper()])
            for quote_node in node.findall(".//Quotes/Quote")
            if (key := (quote_node.text or "").strip()) and key.upper() in market_quotes
        ]

    overnight = fit_discount_curves_from_programmatic_quotes(
        "2016-02-05",
        configured_quotes("USD1D"),
        fit_method="ql_helper_eur_v1",
    )["USD"]
    swap_convention = next(
        convention
        for convention in convention_root.findall("./Swap")
        if (convention.findtext("./Id") or "").strip() == "USD-3M-SWAP-CONVENTIONS"
    )
    projection = fit_projection_curve_with_quantlib_discount_curve(
        "2016-02-05",
        configured_quotes("USD3M"),
        overnight,
        index_name=swap_convention.findtext("./Index") or "",
        fixed_calendar=swap_convention.findtext("./FixedCalendar") or "",
        fixed_frequency=swap_convention.findtext("./FixedFrequency") or "",
        fixed_convention=swap_convention.findtext("./FixedConvention") or "",
        fixed_day_counter=swap_convention.findtext("./FixedDayCounter") or "",
        curve_day_counter=curve_nodes["USD3M"].findtext("./YieldCurveDayCounter") or "A365",
    )

    ten_year_node = min(
        range(len(projection["times"])),
        key=lambda index: abs(float(projection["times"][index]) - 10.0),
    )
    assert projection["curve_method"] == "quantlib_reference_discounted_projection_v1"
    assert math.isclose(
        float(projection["dfs"][ten_year_node]),
        0.84408169,
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )


def test_input_only_runtime_uses_configured_gbp6m_curve():
    import shutil
    import tempfile

    examples_dir = REPO_ROOT / "Examples"
    with tempfile.TemporaryDirectory() as tmp:
        examples_copy = Path(tmp) / "Examples"
        case_input = examples_copy / "ExposureWithCollateral" / "Input"
        case_input.parent.mkdir(parents=True)
        shutil.copytree(examples_dir / "ExposureWithCollateral" / "Input", case_input)
        shutil.copytree(examples_dir / "Input", examples_copy / "Input")

        snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")
        snapshot = replace(
            snapshot,
            config=replace(
                snapshot.config,
                params={
                    **snapshot.config.params,
                    "python.curve_fit_mode": "ore_fit",
                    "python.use_ore_output_curves": "N",
                    "python.strict_ore_inputs": "Y",
                },
            ),
        )

        adapter = PythonLgmAdapter(fallback_to_swig=False)
        adapter._ensure_py_lgm_imports()
        inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))
        curve = inputs.forward_curves_by_name["GBP-LIBOR-6M"]

        # These raw-quote bootstrap nodes match ORE's configured GBP6M curve.
        # The temporary case contains Inputs only, so runtime cannot read ORE
        # curves.csv or another generated report.
        assert inputs.input_provenance["market"] == "ore_quote_fit"
        assert math.isclose(
            curve(31.0 / 365.0),
            0.9994965248477945,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        assert math.isclose(
            curve(213.0 / 366.0),
            0.9953203637792356,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )


def test_input_only_sim_market_rebuilds_configured_usd3m_index_curve():
    import shutil
    import tempfile

    examples_dir = REPO_ROOT / "Examples"
    with tempfile.TemporaryDirectory() as tmp:
        examples_copy = Path(tmp) / "Examples"
        case_input = examples_copy / "ExposureWithCollateral" / "Input"
        case_input.parent.mkdir(parents=True)
        shutil.copytree(examples_dir / "ExposureWithCollateral" / "Input", case_input)
        shutil.copytree(examples_dir / "Input", examples_copy / "Input")
        assert not (case_input.parent / "Output").exists()
        assert not (case_input.parent / "ExpectedOutput").exists()

        snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")
        snapshot = replace(
            snapshot,
            config=replace(
                snapshot.config,
                params={
                    **snapshot.config.params,
                    "python.curve_fit_mode": "ore_fit",
                    "python.strict_ore_inputs": "Y",
                    "python.use_ore_output_curves": "N",
                },
            ),
        )
        adapter = PythonLgmAdapter(fallback_to_swig=False)
        adapter._ensure_py_lgm_imports()
        inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))
        assert inputs.input_provenance["market"] == "ore_quote_fit"
        pricing_curve = inputs.forward_curves_by_name["USD-LIBOR-3M"]
        sim_curve = inputs.simulation_forward_curves_by_name["USD-LIBOR-3M"]
        assert pricing_curve is not sim_curve

        asof = date(2016, 2, 5)
        start = date(2016, 4, 22)
        end = date(2016, 7, 22)
        model_dc = adapter._day_counter_from_sim_xml(snapshot.config.xml_buffers["simulation.xml"])
        t_start = adapter._irs_utils._time_from_dates(asof, start, model_dc)
        t_end = adapter._irs_utils._time_from_dates(asof, end, model_dc)
        accrual = (end - start).days / 360.0
        pricing_forward = (pricing_curve(t_start) / pricing_curve(t_end) - 1.0) / accrual
        simulation_forward = (sim_curve(t_start) / sim_curve(t_end) - 1.0) / accrual

        # The separate raw-input sim curve reproduces ORE's configured
        # ScenarioSimMarket tenor-grid reconstruction; the pricing curve stays
        # on the original configured USD3M bootstrap.
        assert math.isclose(pricing_forward, 0.00749433683435231, rel_tol=0.0, abs_tol=1.0e-12)
        assert math.isclose(simulation_forward, 0.00798725196599283, rel_tol=0.0, abs_tol=1.0e-12)


def test_input_only_rates_use_configured_eur3m_fras_and_gbp_libor_fixing_lag():
    import shutil
    import tempfile

    examples_dir = REPO_ROOT / "Examples"
    with tempfile.TemporaryDirectory() as tmp:
        examples_copy = Path(tmp) / "Examples"
        case_input = examples_copy / "ExposureWithCollateral" / "Input"
        case_input.parent.mkdir(parents=True)
        shutil.copytree(examples_dir / "ExposureWithCollateral" / "Input", case_input)
        shutil.copytree(examples_dir / "Input", examples_copy / "Input")
        assert not (case_input.parent / "Output").exists()
        assert not (case_input.parent / "ExpectedOutput").exists()

        snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")
        snapshot = replace(
            snapshot,
            config=replace(
                snapshot.config,
                params={
                    **snapshot.config.params,
                    "python.curve_fit_mode": "ore_fit",
                    "python.strict_ore_inputs": "Y",
                    "python.use_ore_output_curves": "N",
                },
            ),
        )
        adapter = PythonLgmAdapter(fallback_to_swig=False)
        adapter._ensure_py_lgm_imports()
        inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))
        assert inputs.input_provenance["market"] == "ore_quote_fit"

        swap_1 = next(spec for spec in inputs.trade_specs if spec.trade.trade_id == "Swap_1")
        assert swap_1.legs["float_fixing_days"] == 0
        assert swap_1.legs["float_fixing_date"][0] == date(2015, 9, 7)
        assert math.isclose(
            float(swap_1.legs["float_coupon"][0]),
            0.0074063,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )

        swap_2 = next(spec for spec in inputs.trade_specs if spec.trade.trade_id == "Swap_2")
        curve = inputs.forward_curves_by_name["EUR-EURIBOR-3M"]
        start = float(swap_2.legs["float_start_time"][1])
        end = float(swap_2.legs["float_end_time"][1])
        accrual = float(swap_2.legs["float_index_accrual"][1])
        projected_coupon = (curve(start) / curve(end) - 1.0) / accrual
        # Fresh ORE flows.csv for this input case reports -0.0011422797 for
        # the 2016-03-07 to 2016-06-06 EURIBOR-3M coupon.
        assert math.isclose(
            projected_coupon,
            -0.0011422797,
            rel_tol=0.0,
            abs_tol=1.0e-10,
        )


def test_input_only_usd3m_projection_uses_configured_multi_curve_helper():
    import shutil
    import tempfile

    examples_dir = REPO_ROOT / "Examples"
    with tempfile.TemporaryDirectory() as tmp:
        examples_copy = Path(tmp) / "Examples"
        case_input = examples_copy / "ExposureWithCollateral" / "Input"
        case_input.parent.mkdir(parents=True)
        shutil.copytree(examples_dir / "ExposureWithCollateral" / "Input", case_input)
        shutil.copytree(examples_dir / "Input", examples_copy / "Input")

        snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")
        snapshot = replace(
            snapshot,
            config=replace(
                snapshot.config,
                params={
                    **snapshot.config.params,
                    "python.curve_fit_mode": "ore_fit",
                    "python.use_ore_output_curves": "N",
                    "python.strict_ore_inputs": "Y",
                },
            ),
        )
        adapter = PythonLgmAdapter(fallback_to_swig=False)
        adapter._ensure_py_lgm_imports()
        inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))

        # The raw-input USD3M curve and its A365 date-based query reproduce the
        # ORE first future Swap_3 coupon. Querying A365 nodes with the event
        # clock directly shifted this rate by about 0.30 bp.
        curve = inputs.forward_curves_by_name["USD-LIBOR-3M"]
        start, end, accrual = 0.2103825136612022, 0.45901639344262296, 91.0 / 360.0
        first_projected_coupon = (curve(start) / curve(end) - 1.0) / accrual
        assert math.isclose(first_projected_coupon, 0.007494336834352305, rel_tol=0.0, abs_tol=1.0e-10)


def test_strict_usd3m_fit_does_not_silently_fall_back_to_generic_bootstrap(monkeypatch):
    import shutil
    import tempfile

    examples_dir = REPO_ROOT / "Examples"
    with tempfile.TemporaryDirectory() as tmp:
        examples_copy = Path(tmp) / "Examples"
        case_input = examples_copy / "ExposureWithCollateral" / "Input"
        case_input.parent.mkdir(parents=True)
        shutil.copytree(examples_dir / "ExposureWithCollateral" / "Input", case_input)
        shutil.copytree(examples_dir / "Input", examples_copy / "Input")

        snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")
        snapshot = replace(
            snapshot,
            config=replace(
                snapshot.config,
                params={
                    **snapshot.config.params,
                    "python.curve_fit_mode": "ore_fit",
                    "python.use_ore_output_curves": "N",
                    "python.strict_ore_inputs": "Y",
                },
            ),
        )
        adapter = PythonLgmAdapter(fallback_to_swig=False)
        adapter._ensure_py_lgm_imports()

        def unavailable_quantlib_fit(*args, **kwargs):
            raise RuntimeError("QuantLib fit unavailable")

        monkeypatch.setattr(
            adapter._ore_snapshot_mod,
            "fit_projection_curve_with_quantlib_discount_curve",
            unavailable_quantlib_fit,
        )
        with pytest.raises(EngineRunError, match="requires the configured USD3M QuantLib multi-curve bootstrap"):
            adapter._extract_inputs(snapshot, map_snapshot(snapshot))


def test_shared_fx_paths_reuse_the_primary_base_currency_lgm_state():
    import shutil
    import tempfile

    examples_dir = REPO_ROOT / "Examples"
    with tempfile.TemporaryDirectory() as tmp:
        examples_copy = Path(tmp) / "Examples"
        case_input = examples_copy / "ExposureWithCollateral" / "Input"
        case_input.parent.mkdir(parents=True)
        shutil.copytree(examples_dir / "ExposureWithCollateral" / "Input", case_input)
        shutil.copytree(examples_dir / "Input", examples_copy / "Input")

        snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")
        snapshot = replace(
            snapshot,
            config=replace(
                snapshot.config,
                num_paths=8,
                params={
                    **snapshot.config.params,
                    "python.curve_fit_mode": "ore_fit",
                    "python.use_ore_output_curves": "N",
                    "python.strict_ore_inputs": "Y",
                    "python.lgm_rng_mode": "numpy",
                },
            ),
        )

        adapter = PythonLgmAdapter(fallback_to_swig=False)
        adapter._ensure_py_lgm_imports()
        inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))
        model = adapter._lgm_mod.LGM1F(
            adapter._lgm_mod.LGMParams(
                alpha_times=tuple(float(x) for x in inputs.lgm_params["alpha_times"]),
                alpha_values=tuple(float(x) for x in inputs.lgm_params["alpha_values"]),
                kappa_times=tuple(float(x) for x in inputs.lgm_params["kappa_times"]),
                kappa_values=tuple(float(x) for x in inputs.lgm_params["kappa_values"]),
                shift=float(inputs.lgm_params["shift"]),
                scaling=float(inputs.lgm_params["scaling"]),
            )
        )

        base_paths, shared = adapter._simulate_lgm_paths_cached(
            snapshot, inputs, model, n_paths=8, rng_mode="numpy"
        )

        assert shared is not None
        assert shared.hybrid.factor_ordering()[0] == "IR:EUR"
        np.testing.assert_allclose(shared.sim["x"]["EUR"], base_paths, rtol=0.0, atol=1.0e-14)
        factor_labels = tuple(shared.hybrid.factor_ordering())
        corr = shared.hybrid.corr
        assert math.isclose(
            corr[factor_labels.index("IR:EUR"), factor_labels.index("IR:USD")],
            0.3,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        assert math.isclose(
            corr[factor_labels.index("IR:EUR"), factor_labels.index("IR:GBP")],
            0.3,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        assert "GBP/USD" in shared.sim["s"]
        cross_spot = (
            shared.sim["s"]["GBP/EUR"][0, 0]
            / shared.sim["s"]["USD/EUR"][0, 0]
        )
        assert math.isclose(
            shared.sim["s"]["GBP/USD"][0, 0],
            cross_spot,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        assert float(np.std(shared.sim["s"]["GBP/USD"][-1, :])) > 0.0

        # The ORE Sobol route draws the full configured CAM factor layout,
        # including inactive CHF/JPY factors, then selects the active factors
        # without reading any generated ORE path or report.
        sobol_snapshot = replace(
            snapshot,
            config=replace(
                snapshot.config,
                params={**snapshot.config.params, "python.lgm_rng_mode": "ore_sobol_bridge"},
            ),
        )
        sobol_paths, sobol_shared = adapter._simulate_lgm_paths_cached(
            sobol_snapshot, inputs, model, n_paths=8, rng_mode="ore_sobol_bridge"
        )
        assert sobol_shared is not None
        assert sobol_shared.hybrid.factor_ordering()[0] == "IR:EUR"
        np.testing.assert_array_equal(sobol_shared.sim["x"]["EUR"], sobol_paths)
        assert float(np.std(sobol_shared.sim["s"]["GBP/USD"][-1, :])) > 0.0


def test_strict_input_only_ore_case_defaults_to_configured_quote_curve_fit(tmp_path):
    source = REPO_ROOT / "Examples"
    case_root = tmp_path / "Examples"
    shutil.copytree(source / "Input", case_root / "Input")
    shutil.copytree(source / "ExposureWithCollateral" / "Input", case_root / "ExposureWithCollateral" / "Input")
    case_input = case_root / "ExposureWithCollateral" / "Input"
    ore_xml = case_input / "ore.xml"
    ore_text = ore_xml.read_text(encoding="utf-8")
    ore_xml.write_text(
        ore_text.replace(
            "</Setup>",
            '<Parameter name="python.strict_ore_inputs">Y</Parameter>'
            '<Parameter name="python.use_ore_output_curves">N</Parameter></Setup>',
        ),
        encoding="utf-8",
    )
    snapshot = XVALoader.from_files(str(case_input), ore_file="ore.xml")

    # This clean copy has no ORE output tree, and the XML disables output-curve
    # loading. Strict raw-input mode must therefore fit configured curves from
    # the copied quote and convention inputs without an extra Python flag.
    assert not (case_input.parent / "Output").exists()
    assert "python.curve_fit_mode" not in snapshot.config.params
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()
    inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))

    assert inputs.input_provenance["market"] == "ore_quote_fit"
    # Fresh native ORE's USD-LIBOR-3M term structure at Feb 19, 2016.
    assert math.isclose(
        inputs.forward_curves_by_tenor["USD"]["3M"](14.0 / 366.0),
        0.999756559798094,
        rel_tol=0.0,
        abs_tol=2.0e-10,
    )
    # BANK is configured as SpreadCDS. The strict raw-input path must use the
    # configured CDS helper bootstrap instead of the spread/LGD flat-hazard
    # proxy, which gives exp(-1% / 60% * t) for these flat spread quotes.
    flat_hazard_proxy = math.exp(-0.01 / (1.0 - 0.4))
    assert abs(inputs.survival_curves["BANK"](1.0) - flat_hazard_proxy) > 1.0e-4
    assert inputs.survival_curves["BANK"](1.0) > inputs.survival_curves["BANK"](5.0)
