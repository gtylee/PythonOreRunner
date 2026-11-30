"""Run a no-AAD grid refinement study against a supported ORE FX-forward case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from pythonore.compute.lgm_fx_pde import price_lgm_fx_forward_pde_aad
from pythonore.compute.lgm_fx_pde_ore import load_lgm_fx_pde_ore_case


def _level(value: str) -> tuple[int, int, int]:
    try:
        rate_grid, fx_grid, steps = (int(part) for part in value.split(","))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("levels must be RATE_GRID,FX_GRID,TIME_STEPS") from exc
    return rate_grid, fx_grid, steps


def main() -> None:
    default_case = (
        Path(__file__).resolve().parent
        / "tests/fixtures/lgm_fx_pde_ore"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=default_case)
    parser.add_argument(
        "--levels",
        type=_level,
        nargs="+",
        default=[(17, 41, 300), (21, 61, 450), (25, 81, 700)],
        metavar="RATE,FX,STEPS",
        help="odd grid sizes and base time steps; rate grid is used for both rates",
    )
    parser.add_argument("--output", type=Path, help="also save the JSON results")
    args = parser.parse_args()

    rows = []
    previous = None
    reference = None
    for rate_grid, fx_grid, steps in args.levels:
        config, reference = load_lgm_fx_pde_ore_case(
            args.case,
            grid_domestic=rate_grid,
            grid_foreign=rate_grid,
            grid_fx=fx_grid,
            time_steps=steps,
        )
        started = perf_counter()
        result = price_lgm_fx_forward_pde_aad(config, calculate_aad=False)
        elapsed = perf_counter() - started
        rows.append(
            {
                "grid": result["grid"],
                "base_time_steps": steps,
                "actual_time_steps": result["time_steps"],
                "explicit_stability_number": result["explicit_stability_number"],
                "NPV": result["NPV"],
                "NPV_abs_diff_vs_ore": result["NPV"] - reference["ore_npv"],
                "CVA": result["CVA"],
                "CVA_abs_diff_vs_ore": result["CVA"] - reference["ore_cva"],
                "CVA_change_from_previous_grid": (
                    None if previous is None else result["CVA"] - previous
                ),
                "no_aad_seconds": elapsed,
            }
        )
        previous = result["CVA"]

    case_path = args.case.resolve()
    repo_root = Path(__file__).resolve().parent
    try:
        display_case = str(case_path.relative_to(repo_root))
    except ValueError:
        display_case = str(case_path)
    summary = {
        "case": display_case,
        "ore": {"NPV": reference["ore_npv"], "CVA": reference["ore_cva"]},
        "rows": rows,
        "note": "ORE XVA is the case report estimate; use a path-matched fresh ORE run when assessing residual Monte Carlo noise.",
    }
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
