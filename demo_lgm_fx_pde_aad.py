"""Run the one-FX/two-rate PDE and compare selected CVA AAD with bumps.

From the PythonOreRunner checkout:

    PYTHONPATH=src python3 demo_lgm_fx_pde_aad.py
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from time import perf_counter

from pythonore.compute.lgm_fx_pde import LgmFxPDEConfig, price_lgm_fx_forward_pde_aad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="use a smaller grid for a fast smoke demo")
    args = parser.parse_args()
    config = LgmFxPDEConfig()
    if args.quick:
        config = replace(config, time_steps=50, grid_domestic=9, grid_foreign=9, grid_fx=17)

    started = perf_counter()
    aad = price_lgm_fx_forward_pde_aad(config)
    aad_seconds = perf_counter() - started

    # A compact central-bump check across rate, FX, dependence, and credit inputs.
    bump_sizes = {
        "domestic_rate": 1.0e-4,
        "alpha_domestic": 1.0e-4,
        "fx_vol": 1.0e-4,
        "corr_domestic_fx": 1.0e-3,
        "counterparty_hazard": 1.0e-4,
    }
    bump_rows = {}
    bump_started = perf_counter()
    for name, bump in bump_sizes.items():
        up = price_lgm_fx_forward_pde_aad(
            replace(config, **{name: getattr(config, name) + bump}), calculate_aad=False
        )
        down = price_lgm_fx_forward_pde_aad(
            replace(config, **{name: getattr(config, name) - bump}), calculate_aad=False
        )
        fd = (up["CVA"] - down["CVA"]) / (2.0 * bump)
        ad = aad["AAD"]["CVA"][name]
        bump_rows[name] = {
            "aad": ad,
            "central_bump": fd,
            "relative_error": abs(ad - fd) / max(abs(fd), 1.0e-12),
        }
    bump_seconds = perf_counter() - bump_started

    result = {
        "pair": aad["pair"],
        "scheme": aad["scheme"],
        "grid": aad["grid"],
        "time_steps": aad["time_steps"],
        "NPV": aad["NPV"],
        "flat_curve_parity_NPV": aad["flat_curve_parity_NPV"],
        "NPV_parity_error": aad["NPV_parity_error"],
        "CVA": aad["CVA"],
        "DVA": aad["DVA"],
        "FVA": aad["FVA"],
        "XVA": aad["XVA"],
        "CVA_AAD_vs_bump": bump_rows,
        "timing_seconds": {
            "aad_all_outputs_and_18_inputs": aad_seconds,
            "five_central_bump_inputs": bump_seconds,
            "bump_over_aad_elapsed": bump_seconds / max(aad_seconds, 1.0e-12),
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
