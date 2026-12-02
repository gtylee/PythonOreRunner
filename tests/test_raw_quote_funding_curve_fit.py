"""Regression checks for ORE ZeroSpread funding curves in raw-quote mode."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from pythonore.io.loader import XVALoader
from pythonore.io.ore_snapshot import (
    fit_discount_curves_from_programmatic_quotes,
    fit_projection_curve_with_quantlib_discount_curve,
)
from pythonore.mapping.mapper import map_snapshot
from pythonore.runtime.runtime import PythonLgmAdapter


REPO_ROOT = Path(__file__).resolve().parents[1]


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
    for years in (1.0, 2.0, 5.0, 10.0):
        observed_ratio = inputs.funding_borrow_curve(years) / inputs.funding_lend_curve(years)
        assert math.isclose(observed_ratio, math.exp(0.006 * years), rel_tol=1.0e-12, abs_tol=1.0e-12)

    # The funding curves must reference the configured EUR1D OIS curve rather
    # than the generic single-curve approximation used for ordinary swaps.
    assert math.isclose(
        inputs.discount_curves["EUR"](10.0),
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
    assert math.isclose(forward_curve(10.0), 0.9328914186055814, rel_tol=0.0, abs_tol=1.0e-9)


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
        0.844081457112925,
        rel_tol=0.0,
        abs_tol=1.0e-8,
    )
