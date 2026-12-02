"""Regression checks for ORE ZeroSpread funding curves in raw-quote mode."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

from pythonore.io.loader import XVALoader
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
    assert math.isclose(forward_curve(10.0), 0.9328951551051807, rel_tol=0.0, abs_tol=1.0e-9)
