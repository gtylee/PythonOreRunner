"""Compare the Python single-FX/two-rate LGM PDE and AAD with an ORE case."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from pythonore.compute.lgm_fx_pde import price_lgm_fx_forward_pde_aad
from pythonore.compute.lgm_fx_pde_ore import (
    compare_lgm_fx_pde_exposure_profiles,
    load_lgm_fx_pde_ore_case,
)


def _bump_check(config, base_result, name: str, bump: float, index: int) -> dict[str, float]:
    values = list(getattr(config, f"{name}_values"))
    values_up, values_down = values.copy(), values.copy()
    values_up[index] += bump
    values_down[index] -= bump
    up = price_lgm_fx_forward_pde_aad(
        replace(config, **{f"{name}_values": tuple(values_up)}), calculate_aad=False
    )
    down = price_lgm_fx_forward_pde_aad(
        replace(config, **{f"{name}_values": tuple(values_down)}), calculate_aad=False
    )
    finite_difference = (up["CVA"] - down["CVA"]) / (2.0 * bump)
    aad = base_result["AAD"]["CVA"][f"{name}_values"][index]
    return {
        "aad": aad,
        "central_bump": finite_difference,
        "relative_error": abs(aad - finite_difference) / max(abs(finite_difference), 1.0e-12),
    }


def _active_risk_node_count(sensitivities) -> tuple[int, int]:
    total = 0
    active = 0
    for value in sensitivities.values():
        values = value if isinstance(value, list) else [value]
        total += len(values)
        active += sum(abs(float(item)) > 1.0e-12 for item in values)
    return total, active


def main() -> None:
    default_case = (
        Path(__file__).resolve().parent
        / "tests/fixtures/lgm_fx_pde_ore"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=default_case, help="supported ORE case directory")
    parser.add_argument("--bump-check", action="store_true", help="revalue selected AAD inputs with central bumps")
    parser.add_argument("--grid-domestic", type=int, default=21)
    parser.add_argument("--grid-foreign", type=int, default=21)
    parser.add_argument("--grid-fx", type=int, default=61)
    parser.add_argument("--time-steps", type=int, default=450)
    parser.add_argument("--output", type=Path, help="also save the JSON summary to this path")
    args = parser.parse_args()

    config, reference = load_lgm_fx_pde_ore_case(
        args.case,
        grid_domestic=args.grid_domestic,
        grid_foreign=args.grid_foreign,
        grid_fx=args.grid_fx,
        time_steps=args.time_steps,
    )
    repo_root = Path(__file__).resolve().parent
    resolved_case = args.case.resolve()
    try:
        display_case = str(resolved_case.relative_to(repo_root))
    except ValueError:
        display_case = str(resolved_case)
    started = perf_counter()
    result = price_lgm_fx_forward_pde_aad(config)
    aad_seconds = perf_counter() - started
    risk_nodes_total, risk_nodes_active = _active_risk_node_count(result["AAD"]["CVA"])

    summary = {
        "case": display_case,
        "pair": result["pair"],
        "grid": result["grid"],
        "grid_spacing": result["grid_spacing"],
        "explicit_stability_number": result["explicit_stability_number"],
        "explicit_stability_limit": result["explicit_stability_limit"],
        "time_steps": result["time_steps"],
        "exposure_profile": result["exposure_profile"],
        "exposure_profile_comparison": compare_lgm_fx_pde_exposure_profiles(
            result["exposure_profile"], reference
        ),
        "model_parameter_source": reference["model_parameter_source"],
        "python": {
            key: result[key] for key in ("NPV", "CVA", "DVA", "FCA", "FBA", "FVA", "XVA")
        },
        "ore": {
            key: reference[f"ore_{key.lower()}"]
            for key in ("NPV", "CVA", "DVA", "FCA", "FBA", "FVA")
        },
        "relative_difference": {
            "NPV": (result["NPV"] - reference["ore_npv"]) / max(abs(reference["ore_npv"]), 1.0),
            **{
                key: (result[key] - reference[f"ore_{key.lower()}"])
                / max(abs(reference[f"ore_{key.lower()}"]), 1.0)
                for key in ("CVA", "DVA", "FCA", "FBA", "FVA")
            },
        },
        "absolute_difference": {
            "NPV": result["NPV"] - reference["ore_npv"],
            **{
                key: result[key] - reference[f"ore_{key.lower()}"]
                for key in ("CVA", "DVA", "FCA", "FBA", "FVA")
            },
        },
        "ore_exposure_dates": len(reference["ore_times"]),
        "aad_seconds": aad_seconds,
        "aad_CVA_risk_nodes": {"total": risk_nodes_total, "active": risk_nodes_active},
        "aad_CVA": {
            key: value
            for key, value in result["AAD"]["CVA"].items()
            if key.endswith("_values") or key.endswith("_survival") or key.endswith("_curve_dfs")
        },
    }

    if args.bump_check:
        bump_started = perf_counter()
        checks = {
            "fx_vol_first_bucket": _bump_check(config, result, "fx_vol", 1.0e-4, 0),
            "domestic_alpha_first_bucket": _bump_check(config, result, "alpha_domestic", 1.0e-4, 0),
        }
        bump_seconds = perf_counter() - bump_started
        summary["aad_vs_bump"] = checks
        summary["bump_seconds"] = bump_seconds
        one_revaluation_seconds = bump_seconds / 4.0
        projected_all_bucket_bumps = 2.0 * risk_nodes_active * one_revaluation_seconds
        summary["speed_comparison"] = {
            "selected_four_revaluations_seconds": bump_seconds,
            "measured_revaluation_seconds_each": one_revaluation_seconds,
            "estimated_central_bump_seconds_for_active_CVA_nodes": projected_all_bucket_bumps,
            "estimated_central_bump_over_AAD_speedup": projected_all_bucket_bumps / max(aad_seconds, 1.0e-12),
            "estimate_note": "linear extrapolation from four no-AAD revaluations",
        }

    rendered = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
