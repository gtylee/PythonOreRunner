"""First-order zero-rate node risk of a vanilla LGM swap with frozen calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .lgm import LGM1F, _validate_time_grid
from .lgm_torch import _require_torch, simulate_lgm_measure_torch
from .lgm_torch_xva import (
    TorchDiscountCurve,
    deflate_lgm_npv_paths_torch_batched,
    swap_npv_paths_from_ore_legs_dual_curve_torch,
)


@dataclass(frozen=True)
class SwapCurveRisk:
    """Signed change per +1 bp, in input node order, with the other curve held fixed."""

    metric: str
    value: float
    discount_dv01: np.ndarray
    forward_dv01: np.ndarray


def _realized_coupons(model, curve, legs, future, fixing_rows, x):
    """Keep observed coupons fixed and project future coupons at their simulated resets."""
    torch = _require_torch()
    if not future.any():
        return None  # The swap pricer uses the supplied all-in coupons.
    quoted = torch.as_tensor(legs["float_coupon"], dtype=x.dtype, device=x.device)
    coupons = quoted[:, None].expand(-1, x.shape[1])

    start = np.asarray(legs["float_start_time"])[future]
    end = np.asarray(legs["float_end_time"])[future]
    fixing = np.asarray(legs.get("float_fixing_time", legs["float_start_time"]))[future]
    accrual = np.asarray(legs.get("float_index_accrual", legs["float_accrual"]))[future]
    if np.any(accrual <= 0):
        raise ValueError("projected coupons require a positive index accrual")
    # P(fix,start) / P(fix,end) cancels the discount factor and H at the fixing time.
    h_start, h_end = model.H(start), model.H(end)
    loading = x.new_tensor(h_end - h_start)
    adjustment = x.new_tensor(0.5 * (h_end**2 - h_start**2) * model.zeta(fixing))
    initial_ratio = curve.discount(start) / curve.discount(end)
    ratio = initial_ratio[:, None] * torch.exp(loading[:, None] * x[fixing_rows] + adjustment[:, None])
    projected = (ratio - 1) / x.new_tensor(accrual)[:, None]
    result = coupons.clone()
    result[future] = projected + x.new_tensor(np.asarray(legs["float_spread"])[future])[:, None]
    return result


def swap_curve_dv01_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    fwd_curve: TorchDiscountCurve,
    legs: Mapping[str, np.ndarray],
    *,
    metric: str = "NPV",
    exposure_times=None,
    survival_cpty=None,
    recovery_cpty: float = 0.4,
    n_paths: int = 500,
    seed: int = 42,
    path_batch_size: int = 256,
) -> SwapCurveRisk:
    """Differentiate spot NPV or unilateral, uncollateralized CVA by curve role.

    Each bucket shocks its continuous zero rate before linear interpolation of
    discount factors. A time-zero node has zero DV01. Sum both roles for a
    shared curve. Coupons fixed on or before today use the supplied all-in
    float_coupon. Spreads, model parameters, survival and recovery are frozen.

    CVA uses right-endpoint positive numeraire-deflated exposure. Supply survival
    probabilities on the exposure grid starting at zero. Fixings between exposure
    dates are simulated on the union grid. Path batching limits reverse-mode
    memory without changing the random sequence.
    """
    result = portfolio_curve_dv01_torch(
        model, {"discount": disc_curve, "forward": fwd_curve}, "discount",
        [SwapRiskTrade(legs, "forward", "standalone")], metric=metric,
        exposure_times=exposure_times, credit={"standalone": (survival_cpty, recovery_cpty)},
        n_paths=n_paths, seed=seed, path_batch_size=path_batch_size,
    )
    return SwapCurveRisk(result.metric, result.value, result.dv01["discount"], result.dv01["forward"])


@dataclass(frozen=True)
class SwapRiskTrade:
    legs: Mapping[str, np.ndarray]
    forward_curve: str
    netting_set: str


@dataclass(frozen=True)
class PortfolioCurveRisk:
    metric: str
    value: float
    dv01: dict[str, np.ndarray]


def portfolio_curve_dv01_torch(
    model: LGM1F,
    curves: Mapping[str, TorchDiscountCurve],
    discount_curve: str,
    trades: Sequence[SwapRiskTrade],
    *,
    metric: str = "NPV",
    exposure_times=None,
    credit: Mapping[str, tuple[np.ndarray, float]] | None = None,
    n_paths: int = 500,
    seed: int = 42,
    path_batch_size: int = 256,
) -> PortfolioCurveRisk:
    """Single-currency swap book with named curves and uncollateralized CVA per netting set.

    Each credit entry contains survival probabilities on the exposure grid and
    recovery for that set. All trades share one domestic LGM path simulation.
    Use the same curve key for every role that should move under a node shock.
    """
    torch = _require_torch()
    metric = metric.upper()
    if metric not in ("NPV", "CVA"):
        raise ValueError("metric must be NPV or CVA")
    if not trades or path_batch_size <= 0:
        raise ValueError("at least one trade and a positive path_batch_size are required")
    base = curves[discount_curve]
    if any(c.device_obj != base.device_obj or c.dtype != base.dtype for c in curves.values()):
        raise ValueError("all curves must share dtype and device")
    times = np.array([0.0])
    default_weights = {}
    if metric == "CVA":
        if exposure_times is None or credit is None:
            raise ValueError("CVA requires exposure_times and counterparty credit inputs")
        times = _validate_time_grid(exposure_times)
        if times.size < 2 or times[0] != 0:
            raise ValueError("CVA exposure times must start at zero and include a future date")
        for ns in dict.fromkeys(trade.netting_set for trade in trades):
            if ns not in credit:
                raise ValueError(f"missing credit inputs for netting set {ns}")
            survival, recovery = credit[ns]
            survival = np.asarray(survival, dtype=float)
            if (survival.shape != times.shape or not np.isfinite(survival).all()
                    or survival[0] != 1 or np.any(survival < 0) or np.any(np.diff(survival) > 0)):
                raise ValueError(f"invalid survival probabilities for netting set {ns}")
            if not 0 <= recovery <= 1:
                raise ValueError("recovery must be between zero and one")
            default_weights[ns] = (1 - recovery) * -np.diff(survival)

    resets = []
    for trade in trades:
        if trade.forward_curve not in curves:
            raise ValueError(f"unknown forward curve {trade.forward_curve}")
        fixing = np.asarray(trade.legs.get("float_fixing_time", trade.legs.get("float_start_time", [])))
        future = (fixing > 1.0e-12) & (fixing <= times[-1] + 1.0e-12)
        resets.append((future, fixing[future]))
    sim_times = np.unique(np.concatenate([times, *(dates for _, dates in resets)]))
    exposure_rows = np.searchsorted(sim_times, times)
    reset_rows = [(future, np.searchsorted(sim_times, dates)) for future, dates in resets]

    with torch.inference_mode(False), torch.enable_grad():
        active = {
            name: TorchDiscountCurve(c.times, c._dfs_t.detach().clone().requires_grad_(), c.device, c.dtype)
            for name, c in curves.items()
        }
        discount = active[discount_curve]
        leaves = tuple(c.dfs for c in active.values())
        gradients = [torch.zeros_like(leaf) for leaf in leaves]
        total = discount.dfs.new_zeros(())
        if metric == "CVA":
            states = simulate_lgm_measure_torch(
                model, sim_times, n_paths, rng=np.random.default_rng(seed),
                dtype=discount.dtype, device=discount.device, return_numpy=False,
            )
            weights = {ns: total.new_tensor(w) for ns, w in default_weights.items()}
        else:
            states = total.new_zeros((1, 1))

        for x in states.split(path_batch_size, dim=1):
            # Rebuild the small curve graph for each path batch. The leaf discount
            # factors are shared, while each batch gets an independent reverse pass.
            for curve in active.values():
                curve.log_dfs = torch.log(curve.dfs)
                curve.left_log_slope = (curve.log_dfs[1] - curve.log_dfs[0]) / max(
                    curve.times[1] - curve.times[0], 1.0e-12
                )
                curve.right_log_slope = (curve.log_dfs[-1] - curve.log_dfs[-2]) / max(
                    curve.times[-1] - curve.times[-2], 1.0e-12
                )
            x_exp = x[exposure_rows]
            net = {}
            for trade, (future, fixing_rows) in zip(trades, reset_rows):
                forward = active[trade.forward_curve]
                coupons = _realized_coupons(model, forward, trade.legs, future, fixing_rows, x)
                pv = swap_npv_paths_from_ore_legs_dual_curve_torch(
                    model, discount, forward, trade.legs, times, x_exp,
                    realized_float_coupon=coupons, return_numpy=False,
                )
                ns = trade.netting_set
                net[ns] = net[ns] + pv if ns in net else pv
            batch_value = total.new_zeros(())
            for ns, pv in net.items():
                if metric == "CVA":
                    deflated = deflate_lgm_npv_paths_torch_batched(
                        model, discount, times, x_exp, pv, return_numpy=False,
                    )
                    batch_value = batch_value + weights[ns] @ torch.relu(deflated[1:]).sum(dim=1) / n_paths
                else:
                    batch_value = batch_value + pv[0, 0]
            total += batch_value.detach()
            if batch_value.requires_grad:
                for result, grad in zip(gradients, torch.autograd.grad(batch_value, leaves, allow_unused=True)):
                    if grad is not None:
                        result += grad

        buckets = {
            name: (-1.0e-4 * grad * curve._times_t * curve.dfs.detach()).cpu().numpy()
            for grad, (name, curve) in zip(gradients, active.items())
        }
        return PortfolioCurveRisk(metric, total.item(), buckets)
