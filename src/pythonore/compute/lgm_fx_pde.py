"""Small three-factor Gaussian FX-forward PDE with PyTorch AAD.

The state is ``(x_dom, x_for, log(S / S0))``. Each rate factor follows a
one-factor mean-reverting Gaussian process, with deterministic shifts calibrated
to the input discount curves; the FX spot follows the domestic risk-neutral carry
equation. A central-difference backward PDE prices one FX forward; CVA, DVA,
and funding adjustments use the same operator.

Rate volatilities are Hull-White short-rate sigmas by default. The ORE adapter
can mark Hagan alpha schedules so the effective sigma
``alpha(t) * exp(-integral kappa)`` is evaluated at each PDE time while AAD
remains with respect to the original alpha.

This is a deliberately scoped numerical model, not a full ORE CAM implementation.
It supports deterministic discount curves, piecewise-constant model parameters,
and discrete exposure/default dates, but covers a single uncollateralized FX
forward and uses explicit time stepping. The grid and time step must be checked
for convergence before using results for production decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LgmFxPDEConfig:
    """Inputs for one base/quote FX forward and its XVA PDE."""

    pair: str = "EUR/USD"
    spot: float = 1.08
    strike: float = 1.10
    notional_base: float = 1_000_000.0
    position_sign: float = 1.0
    maturity: float = 1.0
    domestic_rate: float = 0.04
    foreign_rate: float = 0.025
    alpha_domestic: float = 0.010
    alpha_foreign: float = 0.008
    kappa_domestic: float = 0.03
    kappa_foreign: float = 0.05
    fx_vol: float = 0.12
    alpha_domestic_times: tuple[float, ...] = ()
    alpha_domestic_values: tuple[float, ...] = ()
    alpha_foreign_times: tuple[float, ...] = ()
    alpha_foreign_values: tuple[float, ...] = ()
    kappa_domestic_times: tuple[float, ...] = ()
    kappa_domestic_values: tuple[float, ...] = ()
    kappa_foreign_times: tuple[float, ...] = ()
    kappa_foreign_values: tuple[float, ...] = ()
    fx_vol_times: tuple[float, ...] = ()
    fx_vol_values: tuple[float, ...] = ()
    corr_domestic_foreign: float = 0.10
    corr_domestic_fx: float = 0.15
    corr_foreign_fx: float = -0.20
    counterparty_hazard: float = 0.015
    own_hazard: float = 0.010
    counterparty_recovery: float = 0.40
    own_recovery: float = 0.40
    funding_spread: float = 0.0015
    compute_cva: bool = True
    compute_dva: bool = True
    compute_fva: bool = True
    domestic_curve_times: tuple[float, ...] = ()
    domestic_curve_dfs: tuple[float, ...] = ()
    foreign_curve_times: tuple[float, ...] = ()
    foreign_curve_dfs: tuple[float, ...] = ()
    funding_borrow_curve_times: tuple[float, ...] = ()
    funding_borrow_curve_dfs: tuple[float, ...] = ()
    funding_lend_curve_times: tuple[float, ...] = ()
    funding_lend_curve_dfs: tuple[float, ...] = ()
    time_steps: int = 100
    exposure_times: tuple[float, ...] = ()
    counterparty_survival: tuple[float, ...] = ()
    own_survival: tuple[float, ...] = ()
    grid_domestic: int = 13
    grid_foreign: int = 13
    grid_fx: int = 25
    rate_state_width: float = 0.07
    log_fx_width: float = 0.70
    # When true, values are raw Hagan alpha inputs rather than HW short-rate sigma.
    alpha_domestic_hagan: bool = False
    alpha_foreign_hagan: bool = False
    # Translate the uniform FX log-state grid while retaining S=S0 at valuation.
    log_fx_grid_shift: float = 0.0
    # Average ReLU exposure sources over the local FX log-state cell.
    average_fx_exposure_source: bool = True


_AAD_INPUTS = (
    "spot",
    "strike",
    "notional_base",
    "domestic_rate",
    "foreign_rate",
    "alpha_domestic",
    "alpha_foreign",
    "kappa_domestic",
    "kappa_foreign",
    "fx_vol",
    "corr_domestic_foreign",
    "corr_domestic_fx",
    "corr_foreign_fx",
    "counterparty_hazard",
    "own_hazard",
    "counterparty_recovery",
    "own_recovery",
    "funding_spread",
)


def _validate(config: LgmFxPDEConfig) -> None:
    pair = config.pair.strip().upper().replace("-", "/")
    if len(pair.split("/")) != 2 or any(len(c) != 3 for c in pair.split("/")):
        raise ValueError("pair must be a single BASE/QUOTE pair, e.g. EUR/USD")
    if config.spot <= 0 or config.strike <= 0 or config.notional_base <= 0:
        raise ValueError("spot, strike, and notional_base must be positive")
    if config.position_sign not in {-1.0, 1.0}:
        raise ValueError("position_sign must be +1.0 or -1.0")
    finite_scalars = (
        config.spot,
        config.strike,
        config.notional_base,
        config.position_sign,
        config.maturity,
        config.domestic_rate,
        config.foreign_rate,
        config.alpha_domestic,
        config.alpha_foreign,
        config.kappa_domestic,
        config.kappa_foreign,
        config.fx_vol,
        config.corr_domestic_foreign,
        config.corr_domestic_fx,
        config.corr_foreign_fx,
        config.counterparty_hazard,
        config.own_hazard,
        config.counterparty_recovery,
        config.own_recovery,
        config.funding_spread,
    )
    if not np.all(np.isfinite(finite_scalars)):
        raise ValueError("all scalar model and trade inputs must be finite")
    if config.maturity <= 0 or config.time_steps < 2:
        raise ValueError("maturity must be positive and time_steps must be at least two")
    if min(config.alpha_domestic, config.alpha_foreign, config.fx_vol) < 0:
        raise ValueError("volatilities must be non-negative")
    if min(config.kappa_domestic, config.kappa_foreign) < 0:
        raise ValueError("mean reversions must be non-negative")
    if min(config.counterparty_hazard, config.own_hazard) < 0:
        raise ValueError("hazard rates must be non-negative")
    if config.funding_spread < 0:
        raise ValueError("funding_spread must be non-negative")
    if not (0 <= config.counterparty_recovery <= 1 and 0 <= config.own_recovery <= 1):
        raise ValueError("recoveries must be between zero and one")
    grids = (config.grid_domestic, config.grid_foreign, config.grid_fx)
    if any(n < 5 or n % 2 == 0 for n in grids):
        raise ValueError("each PDE grid size must be odd and at least five")
    if config.rate_state_width <= 0 or config.log_fx_width <= 0:
        raise ValueError("grid widths must be positive")
    if not np.isfinite(config.log_fx_grid_shift) or abs(config.log_fx_grid_shift) >= config.log_fx_width:
        raise ValueError("log_fx_grid_shift must be finite and keep log-moneyness zero inside the FX grid")
    for name in (
        "alpha_domestic",
        "alpha_foreign",
        "kappa_domestic",
        "kappa_foreign",
        "fx_vol",
    ):
        times = np.asarray(getattr(config, f"{name}_times"), dtype=float)
        values = np.asarray(getattr(config, f"{name}_values"), dtype=float)
        if values.size == 0:
            if times.size:
                raise ValueError(f"{name}_times requires {name}_values")
            continue
        if (
            times.size != values.size - 1
            or np.any(~np.isfinite(times))
            or np.any(~np.isfinite(values))
            or np.any(times <= 0.0)
            or np.any(np.diff(times) <= 0.0)
            or np.any(values < 0.0)
        ):
            raise ValueError(
                f"{name} schedule requires finite non-negative values and one more value than time knots"
            )
    for label, times, dfs in (
        ("domestic", config.domestic_curve_times, config.domestic_curve_dfs),
        ("foreign", config.foreign_curve_times, config.foreign_curve_dfs),
        ("funding borrowing", config.funding_borrow_curve_times, config.funding_borrow_curve_dfs),
        ("funding lending", config.funding_lend_curve_times, config.funding_lend_curve_dfs),
    ):
        if bool(times) != bool(dfs):
            raise ValueError(f"{label} curve times and discount factors must be supplied together")
        if times:
            curve_t = np.asarray(times, dtype=float)
            curve_df = np.asarray(dfs, dtype=float)
            if (
                curve_t.ndim != 1
                or curve_df.shape != curve_t.shape
                or curve_t.size < 2
                or curve_t[0] != 0.0
                or abs(curve_df[0] - 1.0) > 1.0e-12
                or np.any(np.diff(curve_t) <= 0.0)
                or np.any(~np.isfinite(curve_df))
                or np.any(curve_df <= 0.0)
            ):
                raise ValueError(f"invalid {label} discount curve nodes")
            if curve_t[-1] < config.maturity - 1.0e-12:
                raise ValueError(f"{label} discount curve does not cover trade maturity")
    if config.exposure_times:
        exposure_times = np.asarray(config.exposure_times, dtype=float)
        if (
            exposure_times.ndim != 1
            or exposure_times.size < 2
            or exposure_times[0] != 0.0
            or np.any(~np.isfinite(exposure_times))
            or np.any(np.diff(exposure_times) <= 0.0)
        ):
            raise ValueError("exposure_times must be strictly increasing, finite, and start at zero")
        if exposure_times[-1] > config.maturity + 1.0e-12:
            raise ValueError("exposure_times cannot extend beyond trade maturity")
        for label, survival in (
            ("counterparty", config.counterparty_survival),
            ("own", config.own_survival),
        ):
            if survival:
                q = np.asarray(survival, dtype=float)
                if (
                    q.shape != exposure_times.shape
                    or np.any(~np.isfinite(q))
                    or abs(float(q[0]) - 1.0) > 1.0e-12
                    or np.any(q < 0.0)
                    or np.any(q > 1.0)
                    or np.any(np.diff(q) > 1.0e-12)
                ):
                    raise ValueError(f"invalid {label} survival curve on exposure_times")
    elif config.counterparty_survival or config.own_survival:
        raise ValueError("survival curves require an exposure_times grid")
    corr = np.array(
        [
            [1.0, config.corr_domestic_foreign, config.corr_domestic_fx],
            [config.corr_domestic_foreign, 1.0, config.corr_foreign_fx],
            [config.corr_domestic_fx, config.corr_foreign_fx, 1.0],
        ]
    )
    if np.linalg.eigvalsh(corr).min() < -1.0e-10:
        raise ValueError("the three-factor correlation matrix must be positive semidefinite")

    # Conservative explicit-scheme bound. It is intended to stop clearly
    # unstable user-supplied grids before they silently produce exploding XVA.
    stability_number = _explicit_stability_number(config)
    if stability_number > 0.45:
        raise ValueError(
            "explicit PDE grid is outside the conservative stability bound; "
            "increase time_steps or use a coarser spatial grid"
        )


def _explicit_stability_number(config: LgmFxPDEConfig) -> float:
    """Return a conservative explicit-Euler diffusion/advection number."""
    hd = 2.0 * config.rate_state_width / (config.grid_domestic - 1)
    hf = 2.0 * config.rate_state_width / (config.grid_foreign - 1)
    hs = 2.0 * config.log_fx_width / (config.grid_fx - 1)
    dt = config.maturity / config.time_steps
    alpha_dom_max = max((config.alpha_domestic, *config.alpha_domestic_values))
    alpha_for_max = max((config.alpha_foreign, *config.alpha_foreign_values))
    kappa_dom_max = max((config.kappa_domestic, *config.kappa_domestic_values))
    kappa_for_max = max((config.kappa_foreign, *config.kappa_foreign_values))
    fx_vol_max = max((config.fx_vol, *config.fx_vol_values))
    diffusion_bound = (
        alpha_dom_max**2 / hd**2
        + alpha_for_max**2 / hf**2
        + fx_vol_max**2 / hs**2
        + 2.0 * abs(config.corr_domestic_foreign * alpha_dom_max * alpha_for_max) / (hd * hf)
        + 2.0 * abs(config.corr_domestic_fx * alpha_dom_max * fx_vol_max) / (hd * hs)
        + 2.0 * abs(config.corr_foreign_fx * alpha_for_max * fx_vol_max) / (hf * hs)
    )
    drift_bound = (
        kappa_dom_max * config.rate_state_width / hd
        + (
            kappa_for_max * config.rate_state_width
            + abs(config.corr_foreign_fx * alpha_for_max * fx_vol_max)
        ) / hf
        + (abs(config.domestic_rate - config.foreign_rate) + 2.0 * config.rate_state_width + 0.5 * fx_vol_max**2) / hs
    )
    return float(dt * (diffusion_bound + drift_bound))


def _derivative(torch, value, axis: int, spacing: float):
    """Second-order centered first derivative with one-sided edge values."""
    n = value.shape[axis]
    lo = [slice(None)] * value.ndim
    hi = [slice(None)] * value.ndim
    lo[axis] = slice(0, n - 2)
    hi[axis] = slice(2, n)
    mid = (value[tuple(hi)] - value[tuple(lo)]) / (2.0 * spacing)
    edge_lo_idx = [slice(None)] * value.ndim
    edge_hi_idx = [slice(None)] * value.ndim
    next_lo_idx = [slice(None)] * value.ndim
    prev_hi_idx = [slice(None)] * value.ndim
    edge_lo_idx[axis], next_lo_idx[axis] = 0, 1
    edge_hi_idx[axis], prev_hi_idx[axis] = n - 1, n - 2
    edge_lo = ((value[tuple(next_lo_idx)] - value[tuple(edge_lo_idx)]) / spacing).unsqueeze(axis)
    edge_hi = ((value[tuple(edge_hi_idx)] - value[tuple(prev_hi_idx)]) / spacing).unsqueeze(axis)
    return torch.cat((edge_lo, mid, edge_hi), dim=axis)


def _second_derivative(torch, value, axis: int, spacing: float):
    """Centered second derivative, with three-point one-sided boundary values."""
    n = value.shape[axis]
    mid_idx = [slice(None)] * value.ndim
    lo_idx = [slice(None)] * value.ndim
    hi_idx = [slice(None)] * value.ndim
    mid_idx[axis] = slice(1, n - 1)
    lo_idx[axis] = slice(0, n - 2)
    hi_idx[axis] = slice(2, n)
    mid = (
        value[tuple(hi_idx)] - 2.0 * value[tuple(mid_idx)] + value[tuple(lo_idx)]
    ) / (spacing * spacing)
    first = [slice(None)] * value.ndim
    second = [slice(None)] * value.ndim
    third = [slice(None)] * value.ndim
    first[axis], second[axis], third[axis] = 0, 1, 2
    edge_lo = (value[tuple(first)] - 2.0 * value[tuple(second)] + value[tuple(third)]) / (spacing * spacing)
    first[axis], second[axis], third[axis] = n - 1, n - 2, n - 3
    edge_hi = (value[tuple(first)] - 2.0 * value[tuple(second)] + value[tuple(third)]) / (spacing * spacing)
    return torch.cat((edge_lo.unsqueeze(axis), mid, edge_hi.unsqueeze(axis)), dim=axis)


def _positive_linear_segment_average(torch, left, right):
    """Average max(linear interpolation(left, right), 0) over a unit segment."""
    both_positive = (left >= 0.0) & (right >= 0.0)
    both_negative = (left <= 0.0) & (right <= 0.0)
    safe_left_denominator = torch.where(left > right, left - right, torch.ones_like(left))
    safe_right_denominator = torch.where(right > left, right - left, torch.ones_like(right))
    crossing_from_positive = 0.5 * left.square() / safe_left_denominator
    crossing_to_positive = 0.5 * right.square() / safe_right_denominator
    crossing_average = torch.where(left > 0.0, crossing_from_positive, crossing_to_positive)
    return torch.where(
        both_positive,
        0.5 * (left + right),
        torch.where(both_negative, torch.zeros_like(left), crossing_average),
    )


def _positive_part_fx_cell_average(torch, value):
    """Return local averages of a positive part over log-FX dual cells.

    A piecewise-linear interpolation is assumed between neighboring FX nodes,
    and its positive part is integrated exactly over each node-centered dual
    cell. This reduces phase error when the exposure zero crossing lies between
    grid nodes.
    """
    moved = torch.movedim(value, 2, -1)
    averaged = torch.empty_like(moved)
    left = moved[..., :-2]
    center = moved[..., 1:-1]
    right = moved[..., 2:]
    left_midpoint = 0.5 * (left + center)
    right_midpoint = 0.5 * (center + right)
    averaged[..., 1:-1] = 0.5 * (
        _positive_linear_segment_average(torch, left_midpoint, center)
        + _positive_linear_segment_average(torch, center, right_midpoint)
    )
    first_midpoint = 0.5 * (moved[..., 0] + moved[..., 1])
    last_midpoint = 0.5 * (moved[..., -2] + moved[..., -1])
    averaged[..., 0] = _positive_linear_segment_average(
        torch, moved[..., 0], first_midpoint
    )
    averaged[..., -1] = _positive_linear_segment_average(
        torch, last_midpoint, moved[..., -1]
    )
    return torch.movedim(averaged, -1, 2)


def _term_value(torch, p, config, name: str, time: float):
    times = getattr(config, f"{name}_times")
    values = getattr(config, f"{name}_values")
    if not values:
        value = p[name]
    else:
        idx = int(np.searchsorted(times, float(time), side="right"))
        value = p[f"{name}_values"][idx]
    if name.startswith("alpha_") and getattr(config, f"{name}_hagan"):
        # ORE stores the unscaled Hagan alpha. In its LGM parametrization,
        # alpha(t) = raw_alpha(t) / scaling and H'(t) = scaling * exp(-K(t)),
        # so the equivalent Hull-White short-rate volatility is
        # raw_alpha(t) * exp(-K(t)). Keep this calculation in torch so AAD
        # differentiates the original alpha buckets and the reversion schedule.
        kappa_name = f"kappa_{name.removeprefix('alpha_')}"
        value = value * torch.exp(
            -_integrated_kappa(torch, p, config, kappa_name, 0.0, float(time))
        )
    return value


_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(8)


def _integrated_kappa(torch, p, config, name: str, start: float, end: float):
    if end <= start:
        return p[name].new_zeros(())
    times = getattr(config, f"{name}_times")
    values = getattr(config, f"{name}_values")
    if not values:
        return p[name] * (end - start)
    boundaries = (0.0, *times, float("inf"))
    result = p[name].new_zeros(())
    for idx, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        overlap = min(end, right) - max(start, left)
        if overlap > 0.0:
            result = result + p[f"{name}_values"][idx] * overlap
    return result


def _bond_loading(torch, p, config, kappa_name: str, start: float, end: float):
    """Compute integral_start^end exp(-integral_start^s kappa) ds exactly."""
    if end <= start:
        return p[kappa_name].new_zeros(())
    times = getattr(config, f"{kappa_name}_times")
    values = getattr(config, f"{kappa_name}_values")
    if not values:
        kappa = p[kappa_name]
        duration = end - start
        safe_kappa = torch.where(kappa > 1.0e-8, kappa, torch.ones_like(kappa))
        return torch.where(kappa > 1.0e-8, -torch.expm1(-kappa * duration) / safe_kappa, duration)
    cuts = sorted({float(start), float(end), *(x for x in times if start < x < end)})
    result = p[kappa_name].new_zeros(())
    for left, right in zip(cuts[:-1], cuts[1:]):
        idx = int(np.searchsorted(times, 0.5 * (left + right), side="right"))
        kappa = p[f"{kappa_name}_values"][idx]
        duration = right - left
        safe_kappa = torch.where(kappa > 1.0e-8, kappa, torch.ones_like(kappa))
        segment = torch.where(kappa > 1.0e-8, -torch.expm1(-kappa * duration) / safe_kappa, duration)
        result = result + torch.exp(-_integrated_kappa(torch, p, config, kappa_name, start, left)) * segment
    return result


def _curve_shift(torch, p, config, label: str, time: float):
    """Deterministic LGM shift that fits the input instantaneous forward curve."""
    alpha_name = f"alpha_{label}"
    kappa_name = f"kappa_{label}"
    alpha = _term_value(torch, p, config, alpha_name, time)
    kappa = _term_value(torch, p, config, kappa_name, time)
    rate = _curve_forward(torch, p, config, label, time)
    alpha_times = getattr(config, f"{alpha_name}_times")
    kappa_times = getattr(config, f"{kappa_name}_times")
    if not alpha_times and not kappa_times and not getattr(config, f"{alpha_name}_hagan"):
        safe_kappa = torch.where(kappa > 1.0e-8, kappa, torch.ones_like(kappa))
        b = torch.where(kappa > 1.0e-8, -torch.expm1(-kappa * time) / safe_kappa, time)
        return rate + 0.5 * alpha * alpha * b * b

    # phi(t) = f(0,t) + integral_0^t alpha(u)^2 exp(-K(u,t)) B(u,t) du.
    # Gaussian quadrature is split at every parameter knot, and K/B are computed
    # from the piecewise-constant reversion schedule. All arithmetic involving
    # model parameters remains in torch so the shift is included in AAD.
    cuts = sorted({0.0, float(time), *(x for x in alpha_times if 0.0 < x < time), *(x for x in kappa_times if 0.0 < x < time)})
    correction = rate.new_zeros(())
    for left, right in zip(cuts[:-1], cuts[1:]):
        midpoint = 0.5 * (left + right)
        half_width = 0.5 * (right - left)
        for gx, gw in zip(_GAUSS_X, _GAUSS_W):
            u = midpoint + half_width * float(gx)
            alpha_u = _term_value(torch, p, config, alpha_name, u)
            attenuation = torch.exp(-_integrated_kappa(torch, p, config, kappa_name, u, time))
            b_value = _bond_loading(torch, p, config, kappa_name, u, time)
            correction = correction + float(gw) * half_width * alpha_u * alpha_u * attenuation * b_value
    return rate + correction


def _curve_forward(torch, p, config, label: str, time: float):
    times = getattr(config, f"{label}_curve_times")
    dfs = getattr(config, f"{label}_curve_dfs")
    if not times:
        return p[f"{label}_rate"]
    idx = int(np.searchsorted(times, float(time), side="right") - 1)
    idx = max(0, min(idx, len(times) - 2))
    curve_dfs = torch.cat((p[f"{label}_rate"].new_ones(1), p[f"{label}_curve_dfs"]))
    dt = float(times[idx + 1] - times[idx])
    return -(torch.log(curve_dfs[idx + 1]) - torch.log(curve_dfs[idx])) / dt


def _curve_discount(config, label: str, time: float) -> float:
    times = getattr(config, f"{label}_curve_times")
    dfs = getattr(config, f"{label}_curve_dfs")
    if not times:
        rate = config.domestic_rate if label == "domestic" else config.foreign_rate
        return float(np.exp(-rate * time))
    return float(np.exp(np.interp(time, times, np.log(dfs))))


def _curve_discount_torch(torch, p, config, label: str, time: float):
    times = getattr(config, f"{label}_curve_times")
    dfs = getattr(config, f"{label}_curve_dfs")
    if not times:
        rate = p["domestic_rate"] if label == "domestic" else p["foreign_rate"]
        return torch.exp(-rate * float(time))
    idx = int(np.searchsorted(times, float(time), side="right") - 1)
    idx = max(0, min(idx, len(times) - 2))
    curve_dfs = torch.cat((p["domestic_rate"].new_ones(1), p[f"{label}_curve_dfs"]))
    weight = (float(time) - float(times[idx])) / float(times[idx + 1] - times[idx])
    log_df = (1.0 - weight) * torch.log(curve_dfs[idx]) + weight * torch.log(curve_dfs[idx + 1])
    return torch.exp(log_df)


def _operator(torch, value, axes, state, p, config, dt, time):
    xd, xf, _log_moneyness = state
    hd = (axes[1] - axes[0]) / (value.shape[0] - 1)
    hf = (axes[3] - axes[2]) / (value.shape[1] - 1)
    hs = (axes[5] - axes[4]) / (value.shape[2] - 1)
    d0 = _derivative(torch, value, 0, hd)
    d1 = _derivative(torch, value, 1, hf)
    d2 = _derivative(torch, value, 2, hs)
    d00 = _second_derivative(torch, value, 0, hd)
    d11 = _second_derivative(torch, value, 1, hf)
    d22 = _second_derivative(torch, value, 2, hs)
    d01 = _derivative(torch, d0, 1, hf)
    d02 = _derivative(torch, d0, 2, hs)
    d12 = _derivative(torch, d1, 2, hs)

    alpha_domestic = _term_value(torch, p, config, "alpha_domestic", time)
    alpha_foreign = _term_value(torch, p, config, "alpha_foreign", time)
    kappa_domestic = _term_value(torch, p, config, "kappa_domestic", time)
    kappa_foreign = _term_value(torch, p, config, "kappa_foreign", time)
    fx_vol = _term_value(torch, p, config, "fx_vol", time)
    rd_shift = _curve_shift(torch, p, config, "domestic", time)
    rf_shift = _curve_shift(torch, p, config, "foreign", time)
    # Under the domestic measure, the foreign-rate drift includes the FX
    # numeraire-change term with the sign implied by the quote convention
    # BASE/QUOTE and domestic=QUOTE.
    mu_d = -kappa_domestic * xd
    mu_f = (
        -kappa_foreign * xf
        - p["corr_foreign_fx"] * alpha_foreign * fx_vol
    )
    rd = rd_shift + xd
    rf = rf_shift + xf
    mu_s = rd - rf - 0.5 * fx_vol**2
    cov_df = p["corr_domestic_foreign"] * alpha_domestic * alpha_foreign
    cov_ds = p["corr_domestic_fx"] * alpha_domestic * fx_vol
    cov_fs = p["corr_foreign_fx"] * alpha_foreign * fx_vol

    generator = (
        mu_d * d0
        + mu_f * d1
        + mu_s * d2
        + 0.5 * alpha_domestic**2 * d00
        + 0.5 * alpha_foreign**2 * d11
        + 0.5 * fx_vol**2 * d22
        + cov_df * d01
        + cov_ds * d02
        + cov_fs * d12
        - rd * value
    )
    return value + dt * generator


def price_lgm_fx_forward_pde_aad(
    config: LgmFxPDEConfig = LgmFxPDEConfig(), *, calculate_aad: bool = True
) -> dict[str, Any]:
    """Return PDE NPV, CVA, DVA, FVA and PyTorch AAD gradients for one FX forward.

    Sensitivities are derivatives per unit of the named input (for example,
    ``dCVA/dalpha_domestic``), not per-bp amounts.  Correlation inputs are direct
    correlations; bump comparisons should keep the resulting matrix PSD.
    """
    _validate(config)
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on optional installation
        raise ImportError("PyTorch is required for the LGM FX PDE/AAD example") from exc

    raw = {name: float(getattr(config, name)) for name in _AAD_INPUTS}
    p = {
        name: torch.tensor(value, dtype=torch.float64, requires_grad=calculate_aad)
        for name, value in raw.items()
    }
    gradient_specs = [(name, p[name]) for name in _AAD_INPUTS]
    for name in (
        "alpha_domestic",
        "alpha_foreign",
        "kappa_domestic",
        "kappa_foreign",
        "fx_vol",
    ):
        values = getattr(config, f"{name}_values")
        if values:
            p[f"{name}_values"] = torch.tensor(
                values, dtype=torch.float64, requires_grad=calculate_aad
            )
            gradient_specs.append((f"{name}_values", p[f"{name}_values"]))
    for label in ("domestic", "foreign", "funding_borrow", "funding_lend"):
        curve_dfs = getattr(config, f"{label}_curve_dfs")
        if curve_dfs:
            p[f"{label}_curve_dfs"] = torch.tensor(
                curve_dfs[1:], dtype=torch.float64, requires_grad=calculate_aad
            )
            gradient_specs.append((f"{label}_curve_dfs", p[f"{label}_curve_dfs"]))
    for label in ("counterparty", "own"):
        survival = getattr(config, f"{label}_survival")
        if survival:
            p[f"{label}_survival"] = torch.tensor(
                survival[1:], dtype=torch.float64, requires_grad=calculate_aad
            )
            gradient_specs.append((f"{label}_survival", p[f"{label}_survival"]))
    nd, nf, ns = config.grid_domestic, config.grid_foreign, config.grid_fx
    xd_axis = torch.linspace(
        -config.rate_state_width, config.rate_state_width, nd, dtype=torch.float64
    )
    xf_axis = torch.linspace(
        -config.rate_state_width, config.rate_state_width, nf, dtype=torch.float64
    )
    logm_axis = torch.linspace(
        -config.log_fx_width + config.log_fx_grid_shift,
        config.log_fx_width + config.log_fx_grid_shift,
        ns,
        dtype=torch.float64,
    )
    xd, xf, logm = torch.meshgrid(xd_axis, xf_axis, logm_axis, indexing="ij")
    state = (
        xd.reshape(nd, nf, ns),
        xf.reshape(nd, nf, ns),
        logm.reshape(nd, nf, ns),
    )
    axes = (
        -config.rate_state_width,
        config.rate_state_width,
        -config.rate_state_width,
        config.rate_state_width,
        -config.log_fx_width,
        config.log_fx_width,
    )
    dt = config.maturity / config.time_steps
    terminal_spot = p["spot"] * torch.exp(state[2])
    value = config.position_sign * p["notional_base"] * (terminal_spot - p["strike"])
    cva = torch.zeros_like(value)
    dva = torch.zeros_like(value)
    fca = torch.zeros_like(value)
    fba = torch.zeros_like(value)

    def positive_exposure(surface):
        if config.average_fx_exposure_source:
            return _positive_part_fx_cell_average(torch, surface)
        return torch.relu(surface)

    # Backward explicit Euler for the derivative and XVA source equations.
    # Discrete credit/funding jumps are evaluated at each report exposure date
    # before propagating the resulting amount back through the time interval.
    base_nodes = np.linspace(0.0, config.maturity, config.time_steps + 1)
    active_exposure_times = [
        float(t) for t in config.exposure_times if 0.0 < t <= config.maturity + 1.0e-12
    ]
    model_knots = []
    for name in (
        "alpha_domestic",
        "alpha_foreign",
        "kappa_domestic",
        "kappa_foreign",
        "fx_vol",
    ):
        model_knots.extend(
            t for t in getattr(config, f"{name}_times") if 0.0 < t < config.maturity
        )
    for label in ("domestic", "foreign", "funding_borrow", "funding_lend"):
        model_knots.extend(
            t for t in getattr(config, f"{label}_curve_times") if 0.0 < t < config.maturity
        )
    time_nodes = np.unique(
        np.concatenate((base_nodes, active_exposure_times, model_knots, [config.maturity]))
    )
    event_cpty: dict[float, float] = {}
    event_own: dict[float, float] = {}
    event_fca: dict[float, Any] = {}
    event_fba: dict[float, Any] = {}
    if config.exposure_times:
        q_c_nodes = (
            torch.cat((p["counterparty_hazard"].new_ones(1), p["counterparty_survival"]))
            if config.counterparty_survival
            else None
        )
        q_o_nodes = (
            torch.cat((p["own_hazard"].new_ones(1), p["own_survival"]))
            if config.own_survival
            else None
        )
        previous_q_c = p["counterparty_hazard"].new_ones(())
        previous_q_o = p["own_hazard"].new_ones(())
        for event_time in active_exposure_times:
            event_idx = config.exposure_times.index(event_time)
            q_c = (
                q_c_nodes[event_idx]
                if q_c_nodes is not None
                else torch.exp(-p["counterparty_hazard"] * event_time)
            )
            q_o = (
                q_o_nodes[event_idx]
                if q_o_nodes is not None
                else torch.exp(-p["own_hazard"] * event_time)
            )
            event_cpty[event_time] = torch.clamp(previous_q_c - q_c, min=0.0)
            event_own[event_time] = torch.clamp(previous_q_o - q_o, min=0.0)
            previous_q_c, previous_q_o = q_c, q_o
            if config.funding_borrow_curve_times or config.funding_lend_curve_times:
                prior_time = float(config.exposure_times[event_idx - 1])
                cpty_survival = (
                    q_c_nodes[event_idx - 1]
                    if q_c_nodes is not None
                    else torch.exp(-p["counterparty_hazard"] * prior_time)
                )
                own_survival = (
                    q_o_nodes[event_idx - 1]
                    if q_o_nodes is not None
                    else torch.exp(-p["own_hazard"] * prior_time)
                )
                survival_weight = cpty_survival * own_survival
                domestic_ratio = _curve_discount_torch(
                    torch, p, config, "domestic", prior_time
                ) / _curve_discount_torch(torch, p, config, "domestic", event_time)
                if config.funding_borrow_curve_times:
                    funding_ratio = _curve_discount_torch(
                        torch, p, config, "funding_borrow", prior_time
                    ) / _curve_discount_torch(torch, p, config, "funding_borrow", event_time)
                    event_fca[event_time] = survival_weight * (funding_ratio - domestic_ratio)
                if config.funding_lend_curve_times:
                    funding_ratio = _curve_discount_torch(
                        torch, p, config, "funding_lend", prior_time
                    ) / _curve_discount_torch(torch, p, config, "funding_lend", event_time)
                    event_fba[event_time] = survival_weight * (funding_ratio - domestic_ratio)

    for step in reversed(range(time_nodes.size - 1)):
        t0 = float(time_nodes[step])
        t1 = float(time_nodes[step + 1])
        step_dt = t1 - t0
        time = 0.5 * (t0 + t1)
        # ORE assigns the default probability over (t0, t1] to exposure at t1.
        # Inject the event while the exposure surface is still at t1, including
        # the final maturity date, then discount/propagate its XVA contribution
        # back to t0.
        if config.compute_cva and config.exposure_times and t1 in event_cpty:
            cva = cva + event_cpty[t1] * (1.0 - p["counterparty_recovery"]) * positive_exposure(value)
        if config.compute_dva and config.exposure_times and t1 in event_own:
            dva = dva + event_own[t1] * (1.0 - p["own_recovery"]) * positive_exposure(-value)
        if config.compute_fva and t1 in event_fca:
            fca = fca + event_fca[t1] * positive_exposure(value)
        if config.compute_fva and t1 in event_fba:
            fba = fba + event_fba[t1] * positive_exposure(-value)
        value = _operator(torch, value, axes, state, p, config, step_dt, time)
        cva = _operator(torch, cva, axes, state, p, config, step_dt, time)
        dva = _operator(torch, dva, axes, state, p, config, step_dt, time)
        fca = _operator(torch, fca, axes, state, p, config, step_dt, time)
        fba = _operator(torch, fba, axes, state, p, config, step_dt, time)
        if config.compute_cva and not config.exposure_times:
            cva = cva + step_dt * p["counterparty_hazard"] * (
                1.0 - p["counterparty_recovery"]
            ) * positive_exposure(value)
        if config.compute_dva and not config.exposure_times:
            dva = dva + step_dt * p["own_hazard"] * (1.0 - p["own_recovery"]) * positive_exposure(-value)
        if config.compute_fva and (not config.exposure_times or not (
            config.funding_borrow_curve_times or config.funding_lend_curve_times
        )):
            fca = fca + step_dt * p["funding_spread"] * positive_exposure(value)

    center = (nd // 2, nf // 2)
    fx_spacing = 2.0 * config.log_fx_width / (ns - 1)
    fx_position = (config.log_fx_width - config.log_fx_grid_shift) / fx_spacing
    fx_lower = int(np.floor(fx_position))
    fx_weight = float(fx_position - fx_lower)

    def value_at_initial_state(surface):
        return (
            (1.0 - fx_weight) * surface[center[0], center[1], fx_lower]
            + fx_weight * surface[center[0], center[1], fx_lower + 1]
        )

    metrics = {
        "NPV": value_at_initial_state(value),
        "CVA": value_at_initial_state(cva),
        "DVA": value_at_initial_state(dva),
        "FCA": value_at_initial_state(fca),
        "FBA": value_at_initial_state(fba),
        "FVA": value_at_initial_state(fca + fba),
        "XVA": value_at_initial_state(cva - dva + fca + fba),
    }
    sensitivities: dict[str, dict[str, float]] = {}
    if calculate_aad:
        metric_items = list(metrics.items())
        for index, (metric, result) in enumerate(metric_items):
            grads = torch.autograd.grad(
                result,
                tuple(tensor for _, tensor in gradient_specs),
                retain_graph=index < len(metric_items) - 1,
                allow_unused=True,
            )
            sensitivities[metric] = {
                name: (
                    0.0
                    if grad is None
                    else (
                        float(grad.detach())
                        if grad.ndim == 0
                        else grad.detach().cpu().numpy().tolist()
                    )
                )
                for (name, _), grad in zip(gradient_specs, grads)
            }
    base, quote = config.pair.strip().upper().replace("-", "/").split("/")
    p0_domestic = _curve_discount(config, "domestic", config.maturity)
    p0_foreign = _curve_discount(config, "foreign", config.maturity)
    curve_parity_npv = config.position_sign * config.notional_base * (
        config.spot * p0_foreign - config.strike * p0_domestic
    )
    parameter_output: dict[str, Any] = dict(raw)
    parameter_output["alpha_domestic_volatility_type"] = (
        "Hagan" if config.alpha_domestic_hagan else "HullWhite"
    )
    parameter_output["alpha_foreign_volatility_type"] = (
        "Hagan" if config.alpha_foreign_hagan else "HullWhite"
    )
    parameter_output["average_fx_exposure_source"] = config.average_fx_exposure_source
    for name in (
        "alpha_domestic",
        "alpha_foreign",
        "kappa_domestic",
        "kappa_foreign",
        "fx_vol",
    ):
        times = getattr(config, f"{name}_times")
        values = getattr(config, f"{name}_values")
        if values:
            parameter_output[f"{name}_times"] = list(times)
            parameter_output[f"{name}_values"] = list(values)
    for label in ("domestic", "foreign", "funding_borrow", "funding_lend"):
        times = getattr(config, f"{label}_curve_times")
        dfs = getattr(config, f"{label}_curve_dfs")
        if times:
            parameter_output[f"{label}_curve_times"] = list(times)
            parameter_output[f"{label}_curve_dfs"] = list(dfs)
    for label in ("counterparty", "own"):
        survival = getattr(config, f"{label}_survival")
        if survival:
            parameter_output[f"{label}_survival"] = list(survival)
    return {
        "pair": f"{base}/{quote}",
        "position_sign": config.position_sign,
        "measure": "domestic risk-neutral",
        "scheme": "3D central finite differences, explicit Euler",
        "grid": [nd, nf, ns],
        "grid_spacing": [
            2.0 * config.rate_state_width / (nd - 1),
            2.0 * config.rate_state_width / (nf - 1),
            2.0 * config.log_fx_width / (ns - 1),
        ],
        "log_fx_grid_shift": config.log_fx_grid_shift,
        "explicit_stability_number": _explicit_stability_number(config),
        "explicit_stability_limit": 0.45,
        "time_steps": int(time_nodes.size - 1),
        "base_time_steps": config.time_steps,
        "exposure_times": list(config.exposure_times),
        "counterparty_survival": list(config.counterparty_survival),
        "own_survival": list(config.own_survival),
        "NPV": float(metrics["NPV"].detach()),
        "CVA": float(metrics["CVA"].detach()),
        "DVA": float(metrics["DVA"].detach()),
        "FVA": float(metrics["FVA"].detach()),
        "FCA": float(metrics["FCA"].detach()),
        "FBA": float(metrics["FBA"].detach()),
        "XVA": float(metrics["XVA"].detach()),
        "curve_parity_NPV": float(curve_parity_npv),
        "flat_curve_parity_NPV": float(curve_parity_npv),
        "NPV_parity_error": float(metrics["NPV"].detach()) - float(curve_parity_npv),
        "AAD": sensitivities,
        "parameters": parameter_output,
    }


__all__ = ["LgmFxPDEConfig", "price_lgm_fx_forward_pde_aad"]
