"""Check FX exposure-source averaging against analytic call/put exposures."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from math import erf, log, sqrt
from pathlib import Path

from pythonore.compute.lgm_fx_pde import LgmFxPDEConfig, price_lgm_fx_forward_pde_aad


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _analytic_exposure(
    time: float, *, spot: float, strike: float, notional: float, volatility: float, sign: float
) -> float:
    """Expected positive mark-to-market with deterministic zero rates."""
    if time <= 0.0:
        return max(sign * notional * (spot - strike), 0.0)
    sigma_t = volatility * sqrt(time)
    d1 = (log(spot / strike) + 0.5 * volatility**2 * time) / sigma_t
    d2 = d1 - sigma_t
    if sign > 0.0:
        return notional * (spot * _normal_cdf(d1) - strike * _normal_cdf(d2))
    return notional * (strike * _normal_cdf(-d2) - spot * _normal_cdf(-d1))


def _case_rows(
    base: LgmFxPDEConfig,
    *,
    name: str,
    strike: float,
    sign: float,
    default_probability: float,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    recovery = base.counterparty_recovery
    full_profile = price_lgm_fx_forward_pde_aad(
        replace(base, strike=strike, position_sign=sign), calculate_aad=False
    )["exposure_profile"]
    profile_by_time = {float(row["time"]): row for row in full_profile}
    for event_index, time in enumerate(base.exposure_times[1:], start=1):
        survival = [1.0] * len(base.exposure_times)
        for index in range(event_index, len(survival)):
            survival[index] = 1.0 - default_probability
        config = replace(
            base,
            strike=strike,
            position_sign=sign,
            counterparty_survival=tuple(survival),
        )
        result = price_lgm_fx_forward_pde_aad(config, calculate_aad=False)
        pde_exposure = result["CVA"] / (default_probability * (1.0 - recovery))
        analytic_exposure = _analytic_exposure(
            time,
            spot=base.spot,
            strike=strike,
            notional=base.notional_base,
            volatility=base.fx_vol,
            sign=sign,
        )
        difference = pde_exposure - analytic_exposure
        relative_error = difference / max(abs(analytic_exposure), 1.0)
        profile_exposure = float(profile_by_time[float(time)]["EPE"])
        profile_difference = profile_exposure - analytic_exposure
        profile_relative_error = profile_difference / max(abs(analytic_exposure), 1.0)
        rows.append(
            {
                "case": name,
                "time": float(time),
                "analytic_epe": float(analytic_exposure),
                "pde_epe": float(pde_exposure),
                "absolute_error": float(difference),
                "relative_error": float(relative_error),
                "profile_epe": profile_exposure,
                "profile_absolute_error": profile_difference,
                "profile_relative_error": profile_relative_error,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-fx", type=int, default=151)
    parser.add_argument("--time-steps", type=int, default=800)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--output", type=Path, help="also save the JSON results")
    args = parser.parse_args()

    if not 0.0 < args.tolerance < 1.0:
        parser.error("--tolerance must be between zero and one")

    exposure_times = (0.0, 0.25, 0.50, 0.75, 1.0)
    default_probability = 0.01
    base = LgmFxPDEConfig(
        pair="GBP/USD",
        spot=1.30,
        strike=1.40,
        notional_base=10_000_000.0,
        position_sign=1.0,
        maturity=1.0,
        domestic_rate=0.0,
        foreign_rate=0.0,
        alpha_domestic=0.0,
        alpha_foreign=0.0,
        fx_vol=0.20,
        counterparty_recovery=0.40,
        counterparty_hazard=0.0,
        compute_cva=True,
        compute_dva=False,
        compute_fva=False,
        time_steps=args.time_steps,
        exposure_times=exposure_times,
        counterparty_survival=(1.0, 1.0 - default_probability, 1.0 - default_probability,
                               1.0 - default_probability, 1.0 - default_probability),
        grid_domestic=7,
        grid_foreign=7,
        grid_fx=args.grid_fx,
        rate_state_width=0.07,
        log_fx_width=0.90,
        average_fx_exposure_source=True,
    )

    cases = (
        ("long_base_otm_call", 1.40, 1.0),
        ("short_base_otm_put", 1.20, -1.0),
    )
    rows = [
        row
        for name, strike, sign in cases
        for row in _case_rows(
            base,
            name=name,
            strike=strike,
            sign=sign,
            default_probability=default_probability,
        )
    ]
    max_relative_error = max(abs(float(row["relative_error"])) for row in rows)
    max_profile_relative_error = max(abs(float(row["profile_relative_error"])) for row in rows)
    summary = {
        "purpose": "Isolate FX positive-part source accuracy against analytic exposures.",
        "assumptions": {
            "spot": base.spot,
            "notional_base": base.notional_base,
            "fx_volatility": base.fx_vol,
            "domestic_rate": base.domestic_rate,
            "foreign_rate": base.foreign_rate,
            "rate_volatilities": [base.alpha_domestic, base.alpha_foreign],
            "default_probability_per_event": default_probability,
            "counterparty_recovery": base.counterparty_recovery,
            "source_cell_average": base.average_fx_exposure_source,
            "grid": [base.grid_domestic, base.grid_foreign, base.grid_fx],
            "time_steps": base.time_steps,
        },
        "tolerance": args.tolerance,
        "max_absolute_relative_error": max_relative_error,
        "max_profile_relative_error": max_profile_relative_error,
        "within_tolerance": max_relative_error <= args.tolerance,
        "profile_within_tolerance": max_profile_relative_error <= args.tolerance,
        "rows": rows,
        "note": "Each date is isolated by placing one default-probability jump there. Zero rates and zero rate volatilities make the date exposure equal to its undiscounted Black call or put expectation.",
    }
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if not summary["within_tolerance"] or not summary["profile_within_tolerance"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
