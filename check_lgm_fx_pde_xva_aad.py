"""Check PyTorch AAD against central bumps for CVA, DVA, FCA and FBA."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

from pythonore.compute.lgm_fx_pde import LgmFxPDEConfig, price_lgm_fx_forward_pde_aad


def _central_bump_check(
    config: LgmFxPDEConfig,
    base_result: dict[str, Any],
    *,
    metric: str,
    parameter: str,
    index: int,
    bump: float,
) -> dict[str, float | int | str]:
    attribute = f"{parameter}_values" if parameter in {
        "alpha_domestic", "alpha_foreign", "kappa_domestic", "kappa_foreign", "fx_vol"
    } else parameter
    values = list(getattr(config, attribute))
    values_up, values_down = values.copy(), values.copy()
    values_up[index] += bump
    values_down[index] -= bump
    up = price_lgm_fx_forward_pde_aad(
        replace(config, **{attribute: tuple(values_up)}), calculate_aad=False
    )
    down = price_lgm_fx_forward_pde_aad(
        replace(config, **{attribute: tuple(values_down)}), calculate_aad=False
    )
    finite_difference = (up[metric] - down[metric]) / (2.0 * bump)
    aad_index = index - 1 if attribute.endswith("_survival") or attribute.endswith("_curve_dfs") else index
    aad = base_result["AAD"][metric][attribute][aad_index]
    return {
        "metric": metric,
        "parameter": attribute,
        "index": index,
        "aad": float(aad),
        "central_bump": float(finite_difference),
        "relative_error": float(abs(aad - finite_difference) / max(abs(finite_difference), 1.0e-12)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--output", type=Path, help="also save the JSON results")
    args = parser.parse_args()
    if not 0.0 < args.tolerance < 1.0:
        parser.error("--tolerance must be between zero and one")

    exposure_times = (0.0, 0.25, 0.50, 0.75, 1.0)
    config = LgmFxPDEConfig(
        pair="GBP/USD",
        spot=1.30,
        strike=1.35,
        notional_base=1_000_000.0,
        maturity=1.0,
        alpha_domestic=0.010,
        alpha_foreign=0.008,
        alpha_domestic_times=(0.5,),
        alpha_domestic_values=(0.010, 0.010),
        alpha_foreign_times=(0.5,),
        alpha_foreign_values=(0.008, 0.008),
        fx_vol=0.12,
        fx_vol_times=(0.5,),
        fx_vol_values=(0.12, 0.12),
        corr_domestic_foreign=0.10,
        corr_domestic_fx=0.10,
        corr_foreign_fx=-0.10,
        counterparty_hazard=0.0,
        own_hazard=0.0,
        counterparty_recovery=0.40,
        own_recovery=0.35,
        compute_cva=True,
        compute_dva=True,
        compute_fva=True,
        exposure_times=exposure_times,
        counterparty_survival=(1.0, 0.995, 0.985, 0.970, 0.950),
        own_survival=(1.0, 0.997, 0.990, 0.980, 0.960),
        domestic_curve_times=(0.0, 0.5, 1.0),
        domestic_curve_dfs=(1.0, 0.9801986733067553, 0.9607894391523232),
        foreign_curve_times=(0.0, 0.5, 1.0),
        foreign_curve_dfs=(1.0, 0.9900498337491681, 0.9801986733067553),
        funding_borrow_curve_times=(0.0, 0.5, 1.0),
        funding_borrow_curve_dfs=(1.0, 0.9753099120283326, 0.9512294245007140),
        funding_lend_curve_times=(0.0, 0.5, 1.0),
        funding_lend_curve_dfs=(1.0, 0.9910403787728836, 0.9821610323583008),
        time_steps=120,
        grid_domestic=7,
        grid_foreign=7,
        grid_fx=31,
        rate_state_width=0.07,
        log_fx_width=0.70,
    )
    result = price_lgm_fx_forward_pde_aad(config)
    specifications = (
        ("CVA", "counterparty_survival", 1, 1.0e-5),
        ("DVA", "own_survival", 1, 1.0e-5),
        ("FCA", "funding_borrow_curve_dfs", 1, 1.0e-5),
        ("FBA", "funding_lend_curve_dfs", 1, 1.0e-5),
    )
    checks = [
        _central_bump_check(
            config,
            result,
            metric=metric,
            parameter=parameter,
            index=index,
            bump=bump,
        )
        for metric, parameter, index, bump in specifications
    ]
    max_relative_error = max(float(item["relative_error"]) for item in checks)
    summary = {
        "purpose": "Check AAD for exposure-date credit and funding cashflows.",
        "base_metrics": {key: result[key] for key in ("CVA", "DVA", "FCA", "FBA", "FVA", "XVA")},
        "checks": checks,
        "tolerance": args.tolerance,
        "max_relative_error": max_relative_error,
        "within_tolerance": max_relative_error <= args.tolerance,
        "note": "Synthetic schedule-based case; funding curves and both survival curves are enabled. This validates derivatives of the discrete PDE, not ORE market-data mapping.",
    }
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if not summary["within_tolerance"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
