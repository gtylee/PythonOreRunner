from pathlib import Path
import sys

from pythonore.runtime.xva_diagnostics import (
    _load_ore_rawcube_profile,
    _parse_args,
    compare_native_exposure_to_ore,
)


def test_xva_diagnostic_cli_accepts_direct_sobol(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["xva_diagnostics", "/tmp/case", "--rng", "ore_sobol_direct"])
    assert _parse_args().rng == "ore_sobol_direct"


def test_rawcube_profile_uses_only_valuation_depth_zero(tmp_path):
    rawcube = tmp_path / "rawcube.csv"
    rawcube.write_text(
        "#Id,NettingSet,DateIndex,Date,Sample,Depth,Value\n"
        "SWAP,NS,1,2016-02-19,1,0,10\n"
        "SWAP,NS,1,2016-02-19,1,1,900\n"
        "SWAP,NS,1,2016-02-19,1,2,0\n"
        "SWAP,NS,1,2016-02-19,2,0,-5\n"
        "SWAP,NS,1,2016-02-19,2,1,900\n",
        encoding="utf-8",
    )

    profile = _load_ore_rawcube_profile(rawcube, "SWAP")

    assert profile["2016-02-19"] == {
        "mean": 2.5,
        "epe": 5.0,
        "ene": 2.5,
        "paths": 2,
    }


def test_xva_exposure_diagnostic_splits_formula_from_exposure_shape():
    case_dir = (
        Path(__file__).resolve().parents[1]
        / "parity_artifacts"
        / "multiccy_benchmark_final"
        / "cases"
        / "flat_EUR_5Y_A"
    )

    result = compare_native_exposure_to_ore(case_dir, paths=8, rng_mode="ore_parity")
    summary = result["summary"]

    assert summary["trade_id"] == "SWAP_EUR_5Y_A_flat"
    assert summary["grid_points"] == 122
    assert summary["grid_mismatch"] is False
    assert summary["native_only_grid_points"] == 0
    assert summary["market_source"] == "ore_output_curves"
    assert summary["cube_comparison_points"] == 122
    assert summary["native_raw_cube_paths"] == 8
    assert summary["backend_comparison"]["numpy_backend"] == "numpy"
    assert summary["backend_comparison"]["torch_backend"].startswith("torch:")
    assert summary["backend_comparison"]["raw_cube_max_abs_diff"] == 0.0
    assert summary["t0_leg_split"]["native"]["fixed_pv"] > 0.0
    assert summary["t0_leg_split"]["native"]["float_pv"] < 0.0
    assert summary["t0_leg_split"]["ore_flow_report"]["net_pv"] > 0.0
    assert summary["t0_leg_split"]["coupon_comparison"]["points"] == 10
    assert summary["t0_leg_split"]["coupon_comparison"]["max_abs_pv_diff"] > 0.0
    assert len(result["floating_coupon_comparison"]) == 10
    assert result["floating_coupon_comparison"][0]["CouponNo"] == 1
    assert summary["first_material_epe_divergence"]["Date"] == "2016-03-07"
    assert summary["worst_epe_divergence"]["Date"] == "2016-10-05"
    assert abs(summary["python_formula_on_ore_epe_cva"] - summary["ore_report_cva"]) < 5.0
    assert result["pointwise"][0]["Date"] == "2016-02-05"
