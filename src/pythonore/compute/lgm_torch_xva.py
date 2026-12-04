"""Torch-backed LGM swap/XVA helpers.

This module keeps the pathwise simulation and a representative downstream pricing
kernel on torch so CPU vs GPU comparisons include more of the real workflow than
state evolution alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Optional

import numpy as np

if TYPE_CHECKING:
    import torch

from .lgm import LGM1F
from .lgm_torch import _require_torch
from .lgm_ir_options import CapFloorDef, _fixing_times
from .irs_xva_utils import interpolate_path_grid


def _to_numpy_float_array(values) -> np.ndarray:
    torch = _require_torch()
    if isinstance(values, torch.Tensor):
        return values.detach().cpu().numpy().astype(float, copy=False)
    return np.asarray(values, dtype=float)


def _clamp_nonnegative_times(times) -> np.ndarray:
    arr = _to_numpy_float_array(times)
    if arr.ndim == 0:
        return np.asarray(max(float(arr), 0.0), dtype=float)
    out = arr.copy()
    out[~np.isfinite(out)] = 0.0
    out[out < 0.0] = 0.0
    return out


def _natural_cubic_spline_coefficients(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("x and y must be one-dimensional with matching size")
    if x.size < 3:
        raise ValueError("curve requires at least three points for cubic interpolation")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("curve times must be strictly increasing")

    h = np.diff(x)
    alpha = np.zeros_like(x)
    for i in range(1, x.size - 1):
        alpha[i] = 3.0 * (y[i + 1] - y[i]) / h[i] - 3.0 * (y[i] - y[i - 1]) / h[i - 1]

    l = np.ones_like(x)
    mu = np.zeros_like(x)
    z = np.zeros_like(x)
    for i in range(1, x.size - 1):
        l[i] = 2.0 * (x[i + 1] - x[i - 1]) - h[i - 1] * mu[i - 1]
        if abs(l[i]) <= 1.0e-14:
            l[i] = 1.0e-14
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]

    a = y[:-1].copy()
    b = np.zeros(x.size - 1, dtype=float)
    c = np.zeros(x.size, dtype=float)
    d = np.zeros(x.size - 1, dtype=float)
    for j in range(x.size - 2, -1, -1):
        c[j] = z[j] - mu[j] * c[j + 1]
        b[j] = (y[j + 1] - y[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j])
    return a, b, c[:-1], d


@dataclass
class TorchDiscountCurve:
    times: np.ndarray
    dfs: np.ndarray | torch.Tensor
    device: Optional[str] = None
    dtype: object = None
    interpolation: str = "loglinear"
    left_flat: bool = True
    right_flat: bool = False

    def __post_init__(self) -> None:
        torch = _require_torch()
        times = np.asarray(self.times, dtype=float)
        is_tensor = torch.is_tensor(self.dfs)
        dfs = self.dfs if is_tensor else np.asarray(self.dfs, dtype=float)
        dfs_size = int(dfs.numel()) if is_tensor else int(dfs.size)
        if times.ndim != 1 or dfs.ndim != 1 or times.size != dfs_size:
            raise ValueError("times and dfs must be one-dimensional with matching size")
        if times.size < 2:
            raise ValueError("curve requires at least two points")
        if np.any(np.diff(times) <= 0.0):
            raise ValueError("curve times must be strictly increasing")
        if is_tensor:
            if not torch.all(torch.isfinite(dfs) & (dfs > 0.0)).item():
                raise ValueError("curve discount factors must be finite and positive")
        elif np.any(dfs <= 0.0):
            raise ValueError("curve discount factors must be positive")
        self.times = times
        self.dfs = dfs
        mode = str(self.interpolation).strip().lower()
        if mode not in {"loglinear", "cubic", "logcubic"}:
            raise ValueError("interpolation must be 'loglinear', 'cubic', or 'logcubic'")
        if is_tensor and mode != "loglinear":
            raise ValueError("differentiable discount curves currently require loglinear interpolation")
        self.interpolation = mode
        device_obj = torch.device(self.device) if self.device is not None else torch.device("cpu")
        self.device = str(device_obj)
        if self.dtype is None:
            self.dtype = torch.float32 if device_obj.type == "mps" else torch.float64
        self._times_t = torch.as_tensor(times, dtype=self.dtype, device=device_obj)
        self._dfs_t = torch.as_tensor(dfs, dtype=self.dtype, device=device_obj)
        self.log_dfs = torch.log(self._dfs_t) if is_tensor else np.log(dfs)
        self.left_log_slope = (self.log_dfs[1] - self.log_dfs[0]) / max(self.times[1] - self.times[0], 1.0e-12)
        self.right_log_slope = (self.log_dfs[-1] - self.log_dfs[-2]) / max(self.times[-1] - self.times[-2], 1.0e-12)
        if self.interpolation in {"cubic", "logcubic"}:
            basis = np.log(dfs) if self.interpolation == "logcubic" else dfs
            a, b, c, d = _natural_cubic_spline_coefficients(times, np.asarray(basis, dtype=float))
            self._cubic_a = torch.as_tensor(a, dtype=self.dtype, device=device_obj)
            self._cubic_b = torch.as_tensor(b, dtype=self.dtype, device=device_obj)
            self._cubic_c = torch.as_tensor(c, dtype=self.dtype, device=device_obj)
            self._cubic_d = torch.as_tensor(d, dtype=self.dtype, device=device_obj)

    @property
    def device_obj(self):
        torch = _require_torch()
        return torch.device(self.device)

    def _eval_cubic(self, t_t):
        torch = _require_torch()
        flat = t_t.reshape(-1)
        out = torch.empty_like(flat)
        left = flat <= self._times_t[0]
        right = flat >= self._times_t[-1]
        interior = ~(left | right)
        if torch.any(left):
            if self.left_flat:
                out[left] = self._dfs_t[0]
            else:
                idx = torch.zeros(int(left.sum().item()), dtype=torch.long, device=flat.device)
                s = flat[left] - self._times_t[idx]
                val = self._cubic_a[idx] + self._cubic_b[idx] * s + self._cubic_c[idx] * s * s + self._cubic_d[idx] * s * s * s
                out[left] = torch.exp(val) if self.interpolation == "logcubic" else val
        if torch.any(right):
            idx = torch.full((int(right.sum().item()),), self._times_t.numel() - 2, dtype=torch.long, device=flat.device)
            s = flat[right] - self._times_t[idx]
            val = self._cubic_a[idx] + self._cubic_b[idx] * s + self._cubic_c[idx] * s * s + self._cubic_d[idx] * s * s * s
            if self.right_flat:
                out[right] = self._dfs_t[-1]
            else:
                out[right] = torch.exp(val) if self.interpolation == "logcubic" else val
        if torch.any(interior):
            idx = torch.searchsorted(self._times_t, flat[interior], right=False)
            idx = torch.clamp(idx, 1, self._times_t.numel() - 1)
            idx0 = idx - 1
            s = flat[interior] - self._times_t[idx0]
            val = self._cubic_a[idx0] + self._cubic_b[idx0] * s + self._cubic_c[idx0] * s * s + self._cubic_d[idx0] * s * s * s
            out[interior] = torch.exp(val) if self.interpolation == "logcubic" else val
        return out.reshape(t_t.shape)

    def discount(self, t):
        torch = _require_torch()
        t_t = torch.as_tensor(t, dtype=self.dtype, device=self.device_obj)
        if t_t.ndim == 0:
            return self._discount_scalar(t_t)
        if self.interpolation in {"cubic", "logcubic"}:
            return self._eval_cubic(t_t)
        flat = t_t.reshape(-1)
        out = torch.empty_like(flat)
        left = flat <= self._times_t[0]
        right = flat >= self._times_t[-1]
        interior = ~(left | right)
        if torch.any(left):
            vals = flat[left]
            left_out = torch.exp(torch.as_tensor(self.log_dfs[0], dtype=self.dtype, device=self.device_obj) + (vals - self._times_t[0]) * torch.as_tensor(self.left_log_slope, dtype=self.dtype, device=self.device_obj))
            left_out = torch.where(vals <= 1.0e-14, torch.as_tensor(1.0, dtype=self.dtype, device=self.device_obj), left_out)
            out[left] = left_out
        if torch.any(right):
            vals = flat[right]
            out[right] = torch.exp(torch.as_tensor(self.log_dfs[-1], dtype=self.dtype, device=self.device_obj) + (vals - self._times_t[-1]) * torch.as_tensor(self.right_log_slope, dtype=self.dtype, device=self.device_obj))
        if torch.any(interior):
            x = flat[interior]
            idx = torch.searchsorted(self._times_t, x, right=False)
            idx = torch.clamp(idx, 1, self._times_t.numel() - 1)
            t0 = self._times_t[idx - 1]
            t1 = self._times_t[idx]
            y0 = torch.as_tensor(self.log_dfs, dtype=self.dtype, device=self.device_obj)[idx - 1]
            y1 = torch.as_tensor(self.log_dfs, dtype=self.dtype, device=self.device_obj)[idx]
            w = (x - t0) / torch.clamp(t1 - t0, min=torch.as_tensor(1.0e-12, dtype=self.dtype, device=self.device_obj))
            out[interior] = torch.exp((1.0 - w) * y0 + w * y1)
        return out.reshape(t_t.shape)

    def _discount_scalar(self, t_t):
        torch = _require_torch()
        if self.interpolation in {"cubic", "logcubic"}:
            if t_t <= self._times_t[0]:
                if self.left_flat:
                    return self._dfs_t[0]
                idx = 0
            elif t_t >= self._times_t[-1]:
                if self.right_flat:
                    return self._dfs_t[-1]
                idx = self._times_t.numel() - 2
            else:
                idx = int(torch.searchsorted(self._times_t, t_t, right=False).item())
                idx = max(1, min(idx, self._times_t.numel() - 1)) - 1
            s = t_t - self._times_t[idx]
            val = self._cubic_a[idx] + self._cubic_b[idx] * s + self._cubic_c[idx] * s * s + self._cubic_d[idx] * s * s * s
            return torch.exp(val) if self.interpolation == "logcubic" else val
        if t_t <= self._times_t[0]:
            return torch.exp(
                torch.as_tensor(self.log_dfs[0], dtype=self.dtype, device=self.device_obj)
                + (t_t - self._times_t[0]) * torch.as_tensor(self.left_log_slope, dtype=self.dtype, device=self.device_obj)
            )
        if t_t >= self._times_t[-1]:
            return torch.exp(
                torch.as_tensor(self.log_dfs[-1], dtype=self.dtype, device=self.device_obj)
                + (t_t - self._times_t[-1]) * torch.as_tensor(self.right_log_slope, dtype=self.dtype, device=self.device_obj)
            )
        idx = int(torch.searchsorted(self._times_t, t_t, right=False).item())
        idx = max(1, min(idx, self._times_t.numel() - 1))
        t0 = self._times_t[idx - 1]
        t1 = self._times_t[idx]
        y0 = torch.as_tensor(self.log_dfs, dtype=self.dtype, device=self.device_obj)[idx - 1]
        y1 = torch.as_tensor(self.log_dfs, dtype=self.dtype, device=self.device_obj)[idx]
        w = (t_t - t0) / max(float((t1 - t0).item()), 1.0e-12)
        return torch.exp((1.0 - w) * y0 + w * y1)


def _tensorize_legs(legs: Mapping[str, np.ndarray], *, device: str, dtype):
    torch = _require_torch()
    out = {}
    for k, v in legs.items():
        try:
            arr = _to_numpy_float_array(v)
        except (TypeError, ValueError):
            continue
        if arr.dtype.kind in ("f", "i", "u"):
            out[k] = torch.as_tensor(arr, dtype=dtype, device=torch.device(device))
    return out


def _capfloor_realized_forward_paths_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    fwd_curve: TorchDiscountCurve,
    capfloor: CapFloorDef,
    times: np.ndarray,
    x_paths,
    lock_fixings: bool,
    fixings: Mapping[tuple[str, str], float] | None = None,
    fixing_index: str | None = None,
) -> np.ndarray | None:
    if not lock_fixings:
        return None
    torch = _require_torch()
    fixing = _fixing_times(capfloor)
    start = np.asarray(capfloor.start_time, dtype=float)
    end = np.asarray(capfloor.end_time, dtype=float)
    tau = np.asarray(capfloor.accrual, dtype=float)
    n_coupons = fixing.size
    x = _to_numpy_float_array(x_paths)
    if n_coupons == 0:
        return np.zeros((0, x.shape[1]), dtype=float)

    realized = np.zeros((n_coupons, x.shape[1]), dtype=float)
    fixing_dates = None if capfloor.fixing_date is None else np.asarray(capfloor.fixing_date, dtype=object)
    if fixings and fixing_index is not None and fixing_dates is not None:
        for j, fixing_date in enumerate(fixing_dates):
            fixing_key = (fixing_index.upper(), str(fixing_date))
            if fixing_key in fixings:
                realized[j, :] = float(fixings[fixing_key])

    future_fixings = np.asarray(fixing > 1.0e-12, dtype=bool)
    if np.any(future_fixings):
        unique_fixings = np.unique(fixing[future_fixings])
        for tf in unique_fixings:
            idx = np.where(np.abs(fixing - tf) <= 1.0e-12)[0]
            if idx.size == 0:
                continue
            x_fix = interpolate_path_grid(times, x, float(tf))[0, :]
            fwd = forward_rate_from_bonds_torch(
                model,
                disc_curve,
                fwd_curve,
                float(tf),
                x_fix,
                start[idx],
                end[idx],
                tau[idx],
            ).detach().cpu().numpy()
            realized[idx, :] = fwd

    nonpositive = np.where(fixing <= 1.0e-12)[0]
    if nonpositive.size:
        ps = _to_numpy_float_array(
            fwd_curve.discount(
                torch.as_tensor(np.maximum(start[nonpositive], 0.0), dtype=disc_curve.dtype, device=disc_curve.device_obj)
            )
        )
        pe = _to_numpy_float_array(
            fwd_curve.discount(torch.as_tensor(end[nonpositive], dtype=disc_curve.dtype, device=disc_curve.device_obj))
        )
        realized[nonpositive, :] = ((ps / pe - 1.0) / np.clip(tau[nonpositive], 1.0e-18, None))[:, None]

    return realized


def discount_bond_paths_torch(
    model: LGM1F,
    t: float,
    maturities,
    x_t,
    p0_t,
    p0_T,
):
    torch = _require_torch()
    x = torch.as_tensor(x_t)
    t_eff = max(float(t), 0.0)
    T_np = _clamp_nonnegative_times(_to_numpy_float_array(maturities))
    h_t = float(model.H(t_eff))
    z_t = float(model.zeta(t_eff))
    h_T = torch.as_tensor(np.asarray(model.H(T_np), dtype=float), dtype=x.dtype, device=x.device)
    p0_T_t = torch.as_tensor(p0_T, dtype=x.dtype, device=x.device)
    p0_t_t = torch.as_tensor(p0_t, dtype=x.dtype, device=x.device)
    p_ratio = p0_T_t / p0_t_t
    d_h = h_T - h_t
    d_h2 = h_T * h_T - h_t * h_t
    return p_ratio[:, None] * torch.exp(-d_h[:, None] * x[None, :] - 0.5 * d_h2[:, None] * z_t)


def discount_bond_path_grid_torch(
    model: LGM1F,
    eval_times,
    maturities,
    x_paths,
    p0_t,
    p0_T,
):
    torch = _require_torch()
    x = torch.as_tensor(x_paths)
    t_np = _clamp_nonnegative_times(_to_numpy_float_array(eval_times))
    T_np = _clamp_nonnegative_times(_to_numpy_float_array(maturities))
    h_t = torch.as_tensor(np.asarray(model.H(t_np), dtype=float), dtype=x.dtype, device=x.device)
    z_t = torch.as_tensor(np.asarray(model.zeta(t_np), dtype=float), dtype=x.dtype, device=x.device)
    h_T = torch.as_tensor(np.asarray(model.H(T_np), dtype=float), dtype=x.dtype, device=x.device)
    p0_t_t = torch.as_tensor(p0_t, dtype=x.dtype, device=x.device)
    p0_T_t = torch.as_tensor(p0_T, dtype=x.dtype, device=x.device)
    return _discount_bond_path_grid_from_terms_torch(x, h_t, z_t, h_T, p0_t_t, p0_T_t)


def _discount_bond_path_grid_from_terms_torch(
    x,
    h_t,
    z_t,
    h_T,
    p0_t_t,
    p0_T_t,
):
    torch = _require_torch()
    d_h = h_T[None, :] - h_t[:, None]
    d_h2 = h_T[None, :] * h_T[None, :] - h_t[:, None] * h_t[:, None]
    return (p0_T_t[None, :] / p0_t_t[:, None])[:, :, None] * torch.exp(
        -d_h[:, :, None] * x[:, None, :] - 0.5 * d_h2[:, :, None] * z_t[:, None, None]
    )


def numeraire_lgm_torch(model: LGM1F, t: float, x_t, p0_t):
    torch = _require_torch()
    x = torch.as_tensor(x_t)
    t_eff = max(float(t), 0.0)
    h_t = float(model.H(t_eff))
    z_t = float(model.zeta(t_eff))
    p_t = torch.as_tensor(p0_t, dtype=x.dtype, device=x.device)
    return torch.exp(h_t * x + 0.5 * h_t * h_t * z_t) / p_t


def forward_rate_from_bonds_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    fwd_curve: TorchDiscountCurve,
    t: float,
    x_t,
    start,
    end,
    accrual,
):
    torch = _require_torch()
    x = torch.as_tensor(x_t, dtype=disc_curve.dtype, device=disc_curve.device_obj)
    s = torch.as_tensor(start, dtype=disc_curve.dtype, device=disc_curve.device_obj)
    e = torch.as_tensor(end, dtype=disc_curve.dtype, device=disc_curve.device_obj)
    tau = torch.as_tensor(accrual, dtype=disc_curve.dtype, device=disc_curve.device_obj)
    s = torch.maximum(s, torch.as_tensor(float(t), dtype=disc_curve.dtype, device=disc_curve.device_obj))
    p_t_disc = disc_curve.discount(float(t))
    p_ts_d = discount_bond_paths_torch(model, float(t), s, x, p_t_disc, disc_curve.discount(s))
    p_te_d = discount_bond_paths_torch(model, float(t), e, x, p_t_disc, disc_curve.discount(e))
    bt = fwd_curve.discount(float(t)) / disc_curve.discount(float(t))
    bs = fwd_curve.discount(s) / disc_curve.discount(s)
    be = fwd_curve.discount(e) / disc_curve.discount(e)
    p_ts_f = p_ts_d * (bs / bt)[:, None]
    p_te_f = p_te_d * (be / bt)[:, None]
    return (p_ts_f / p_te_f - 1.0) / tau[:, None]


def _scenario_curve_discount_torch(
    model: LGM1F,
    curve: TorchDiscountCurve,
    t: float,
    x,
    maturities,
    node_tenors,
):
    """Evaluate conditional discount factors on ORE's simulated tenor curve.

    ORE's scenario market does not query the model-implied curve at every
    coupon date. It samples configured tenor nodes and rebuilds the simulated
    curve using log-linear discount interpolation. Reproduce that construction
    for floating-rate projection so off-grid fixings use the same curve.
    """
    torch = _require_torch()
    target = torch.as_tensor(maturities, dtype=x.dtype, device=x.device)
    tenors = torch.as_tensor(node_tenors, dtype=x.dtype, device=x.device).reshape(-1)
    if tenors.numel() == 0:
        return discount_bond_paths_torch(
            model, float(t), target, x, curve.discount(float(t)), curve.discount(target)
        )

    grid = float(t) + tenors
    valid = grid > float(t) + 1.0e-12
    grid = grid[valid]
    if grid.numel() == 0:
        return discount_bond_paths_torch(
            model, float(t), target, x, curve.discount(float(t)), curve.discount(target)
        )
    node_df = discount_bond_paths_torch(
        model, float(t), grid, x, curve.discount(float(t)), curve.discount(grid)
    )
    curve_times = torch.cat((torch.as_tensor([float(t)], dtype=x.dtype, device=x.device), grid))
    log_df = torch.cat((torch.zeros((1, x.numel()), dtype=x.dtype, device=x.device), torch.log(torch.clamp(node_df, min=1.0e-18))), dim=0)

    # Log-linear interpolation, with linear extrapolation of log discount
    # factors beyond the final configured node, matching the simulated curve.
    right = torch.searchsorted(curve_times.contiguous(), target.contiguous(), right=True)
    right = torch.clamp(right, min=1, max=curve_times.numel() - 1)
    left = right - 1
    t0, t1 = curve_times[left], curve_times[right]
    w = (target - t0) / torch.clamp(t1 - t0, min=1.0e-14)
    return torch.exp(log_df[left] + w[:, None] * (log_df[right] - log_df[left]))


def _scenario_curve_discount_grid_torch(
    model: LGM1F,
    curve: TorchDiscountCurve,
    eval_times: np.ndarray,
    x_paths,
    maturities: np.ndarray,
    node_tenors: np.ndarray,
    *,
    interpolation_node_tenors: np.ndarray | None = None,
    maturity_interpolation_tenors: np.ndarray | None = None,
):
    """Vectorized conditional DFs from ORE's log-linear scenario node curve."""
    torch = _require_torch()
    t_np = np.asarray(eval_times, dtype=float)
    maturity_np = np.asarray(maturities, dtype=float)
    tenors = np.asarray(node_tenors, dtype=float)
    x = torch.as_tensor(x_paths, dtype=curve.dtype, device=curve.device_obj)
    t_t = torch.as_tensor(t_np, dtype=x.dtype, device=x.device)
    tenor_t = torch.as_tensor(tenors, dtype=x.dtype, device=x.device)
    if tenor_t.ndim == 1:
        tenor_grid = tenor_t[None, :].expand(t_t.numel(), -1)
    elif tenor_t.ndim == 2 and tenor_t.shape[0] == t_t.numel():
        tenor_grid = tenor_t
    else:
        raise ValueError("node_tenors must be [nodes] or [evaluation_times, nodes]")
    node_times = t_t[:, None] + tenor_grid
    h_t = torch.as_tensor(np.asarray(model.H(t_np), dtype=float), dtype=x.dtype, device=x.device)
    z_t = torch.as_tensor(np.asarray(model.zeta(t_np), dtype=float), dtype=x.dtype, device=x.device)
    h_nodes_np = np.asarray(model.H(node_times.cpu().numpy()), dtype=float).reshape(tuple(node_times.shape))
    h_nodes = torch.as_tensor(h_nodes_np, dtype=x.dtype, device=x.device)
    p_t = curve.discount(t_t)
    p_nodes_0 = curve.discount(node_times)
    node_dfs = (p_nodes_0 / p_t[:, None])[:, :, None] * torch.exp(
        -(h_nodes - h_t[:, None])[:, :, None] * x[:, None, :]
        - 0.5 * (h_nodes * h_nodes - h_t[:, None] * h_t[:, None])[:, :, None] * z_t[:, None, None]
    )
    # Add the valuation date as the unit-DF anchor used by ORE's rebuilt curve.
    log_nodes = torch.cat(
        (torch.zeros((x.shape[0], 1, x.shape[1]), dtype=x.dtype, device=x.device), torch.log(torch.clamp(node_dfs, min=1.0e-18))),
        dim=1,
    )
    if interpolation_node_tenors is None:
        interpolation_grid = tenor_grid
    else:
        interpolation_t = torch.as_tensor(
            np.asarray(interpolation_node_tenors, dtype=float), dtype=x.dtype, device=x.device
        )
        if interpolation_t.ndim == 1:
            interpolation_grid = interpolation_t[None, :].expand(t_t.numel(), -1)
        elif interpolation_t.ndim == 2 and interpolation_t.shape[0] == t_t.numel():
            interpolation_grid = interpolation_t
        else:
            raise ValueError("interpolation_node_tenors must be [nodes] or [evaluation_times, nodes]")
        if interpolation_grid.shape != tenor_grid.shape:
            raise ValueError("interpolation_node_tenors must match node_tenors shape")
    curve_tenors = torch.cat(
        (torch.zeros((t_t.numel(), 1), dtype=x.dtype, device=x.device), interpolation_grid), dim=1
    )
    if maturity_interpolation_tenors is None:
        rel_np = maturity_np[None, :] - t_np[:, None]
    else:
        rel_np = np.asarray(maturity_interpolation_tenors, dtype=float)
        if rel_np.shape != (t_t.numel(), maturity_np.size):
            raise ValueError("maturity_interpolation_tenors must have shape [evaluation_times, maturities]")
    rel = torch.as_tensor(rel_np, dtype=x.dtype, device=x.device)
    right = torch.searchsorted(curve_tenors.contiguous(), rel.contiguous(), right=True)
    right = torch.clamp(right, min=1, max=curve_tenors.shape[1] - 1)
    left = right - 1
    t0 = torch.gather(curve_tenors, 1, left)
    t1 = torch.gather(curve_tenors, 1, right)
    w = (rel - t0) / torch.clamp(t1 - t0, min=1.0e-14)
    e_idx = torch.arange(x.shape[0], device=x.device)[:, None]
    left_log = log_nodes[e_idx, left]
    right_log = log_nodes[e_idx, right]
    result = torch.exp(left_log + w[:, :, None] * (right_log - left_log))
    return torch.where((rel <= 1.0e-14)[:, :, None], torch.ones_like(result), result)


def swap_npv_from_ore_legs_dual_curve_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    fwd_curve: TorchDiscountCurve,
    legs: Mapping[str, np.ndarray],
    t: float,
    x_t,
    *,
    realized_float_coupon: Optional[np.ndarray] = None,
    live_float_coupon: Optional[np.ndarray] = None,
    return_numpy: bool = True,
):
    torch = _require_torch()
    with torch.inference_mode():
        x = torch.as_tensor(x_t, dtype=disc_curve.dtype, device=disc_curve.device_obj)
        legs_t = _tensorize_legs(legs, device=disc_curve.device, dtype=disc_curve.dtype)
        pv = torch.zeros_like(x)
        p_t_d = disc_curve.discount(float(t))
        p_t_f = fwd_curve.discount(float(t))

    mask_f = legs_t["fixed_pay_time"] > float(t) + 1.0e-12
    if torch.any(mask_f):
        pay = legs_t["fixed_pay_time"][mask_f]
        disc = discount_bond_paths_torch(
            model,
            float(t),
            pay,
            x,
            p_t_d,
            disc_curve.discount(pay),
        )
        cash = legs_t["fixed_amount"][mask_f]
        pv = pv + torch.sum(cash[:, None] * disc, dim=0)

    fix_t = legs_t.get("float_fixing_time", legs_t["float_start_time"])
    pay_all = legs_t["float_pay_time"]
    live = pay_all > float(t) + 1.0e-12
    if torch.any(live):
        s = legs_t["float_start_time"][live]
        e = legs_t["float_end_time"][live]
        pay = pay_all[live]
        tau = legs_t["float_accrual"][live]
        index_tau = legs_t.get("float_index_accrual", legs_t["float_accrual"])[live]
        n = legs_t["float_notional"][live]
        sign = legs_t["float_sign"][live]
        spread = torch.nan_to_num(legs_t["float_spread"][live], nan=0.0, posinf=0.0, neginf=0.0)
        fixed = fix_t[live] <= float(t) + 1.0e-12

        p_tp_d = discount_bond_paths_torch(
            model,
            float(t),
            pay,
            x,
            p_t_d,
            disc_curve.discount(pay),
        )
        amount = torch.zeros((pay.numel(), x.numel()), dtype=x.dtype, device=x.device)

        if torch.any(fixed):
            if realized_float_coupon is not None:
                coupon_fix = torch.as_tensor(np.asarray(realized_float_coupon, dtype=float), dtype=x.dtype, device=x.device)[live][fixed]
            else:
                coupon_fix = legs_t["float_coupon"][live][fixed][:, None].expand(-1, x.numel())
            coupon_fix = torch.nan_to_num(coupon_fix, nan=0.0, posinf=0.0, neginf=0.0)
            amount[fixed, :] = sign[fixed, None] * n[fixed, None] * coupon_fix * tau[fixed, None]

        if torch.any(~fixed):
            s2 = s[~fixed]
            e2 = e[~fixed]
            tau2 = tau[~fixed]
            index_tau2 = index_tau[~fixed]
            n2 = n[~fixed]
            sign2 = sign[~fixed]
            spread2 = spread[~fixed]
            if bool(np.asarray(legs.get("float_is_averaged", False), dtype=bool).any()) and live_float_coupon is not None:
                live_coupon = torch.as_tensor(np.asarray(live_float_coupon, dtype=float), dtype=x.dtype, device=x.device)
                if live_coupon.shape[0] != pay.numel():
                    raise ValueError("live_float_coupon must match coupon array shape")
                amount[~fixed, :] = sign2[:, None] * n2[:, None] * torch.nan_to_num(
                    live_coupon[~fixed], nan=0.0, posinf=0.0, neginf=0.0
                ) * tau2[:, None]
            else:
                node_tenors = np.asarray(legs.get("node_tenors", np.array([], dtype=float)), dtype=float)
                # At the valuation date retain exact initial-curve pricing;
                # ORE's simulated-node interpolation applies to scenario
                # curves after the first time step.
                if node_tenors.size and float(t) > 1.0e-14:
                    n_start = s2.numel()
                    curve_dfs = _scenario_curve_discount_torch(
                        model,
                        fwd_curve,
                        float(t),
                        x,
                        torch.cat((s2, e2)),
                        node_tenors,
                    )
                    p_ts_f2 = curve_dfs[:n_start]
                    p_te_f2 = curve_dfs[n_start:]
                else:
                    p_ts_f2 = discount_bond_paths_torch(
                        model,
                        float(t),
                        s2,
                        x,
                        p_t_f,
                        fwd_curve.discount(s2),
                    )
                    p_te_f2 = discount_bond_paths_torch(
                        model,
                        float(t),
                        e2,
                        x,
                        p_t_f,
                        fwd_curve.discount(e2),
                    )
                fwd2 = (p_ts_f2 / p_te_f2 - 1.0) / index_tau2[:, None]
                fwd2 = torch.nan_to_num(fwd2, nan=0.0, posinf=0.0, neginf=0.0)
                amount[~fixed, :] = sign2[:, None] * n2[:, None] * (fwd2 + spread2[:, None]) * tau2[:, None]

        pv = pv + torch.sum(amount * p_tp_d, dim=0)

        return pv.detach().cpu().numpy() if return_numpy else pv


def deflate_lgm_npv_paths_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    times: np.ndarray,
    x_paths,
    npv_paths,
    *,
    return_numpy: bool = True,
):
    torch = _require_torch()
    with torch.inference_mode():
        t = _clamp_nonnegative_times(times)
        x = torch.as_tensor(x_paths, dtype=disc_curve.dtype, device=disc_curve.device_obj)
        v = torch.as_tensor(npv_paths, dtype=disc_curve.dtype, device=disc_curve.device_obj)
        out = torch.empty_like(v)
        for i, ti in enumerate(t):
            out[i, :] = v[i, :] / numeraire_lgm_torch(model, float(ti), x[i, :], disc_curve.discount(float(ti)))
        return out.detach().cpu().numpy() if return_numpy else out


def deflate_lgm_npv_paths_torch_batched(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    times: np.ndarray,
    x_paths,
    npv_paths,
    *,
    return_numpy: bool = True,
):
    torch = _require_torch()
    with torch.inference_mode(False):
        t = _clamp_nonnegative_times(times)
        x = torch.as_tensor(x_paths, dtype=disc_curve.dtype, device=disc_curve.device_obj)
        v = torch.as_tensor(npv_paths, dtype=disc_curve.dtype, device=disc_curve.device_obj)
        h_t = torch.as_tensor(np.asarray(model.H(t), dtype=float), dtype=x.dtype, device=x.device)
        z_t = torch.as_tensor(np.asarray(model.zeta(t), dtype=float), dtype=x.dtype, device=x.device)
        p_t = disc_curve.discount(torch.as_tensor(t, dtype=x.dtype, device=x.device))
        numeraires = torch.exp(h_t[:, None] * x + 0.5 * (h_t * h_t * z_t)[:, None]) / p_t[:, None]
        out = v / numeraires
        return out.detach().cpu().numpy() if return_numpy else out


def swap_npv_paths_from_ore_legs_dual_curve_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    fwd_curve: TorchDiscountCurve,
    legs: Mapping[str, np.ndarray],
    times: np.ndarray,
    x_paths,
    *,
    scenario_fwd_curve: Optional[TorchDiscountCurve] = None,
    realized_float_coupon: Optional[np.ndarray] = None,
    live_float_coupon: Optional[np.ndarray] = None,
    exercise_into_whole_periods: bool = False,
    deterministic_fixings_cutoff: Optional[float] = None,
    return_numpy: bool = True,
):
    torch = _require_torch()
    with torch.inference_mode(False):
        eval_times_np = _clamp_nonnegative_times(times)
        x = torch.as_tensor(x_paths, dtype=disc_curve.dtype, device=disc_curve.device_obj)
        if x.ndim != 2 or x.shape[0] != eval_times_np.size:
            raise ValueError("x_paths must have shape [n_times, n_paths]")
        legs_t = _tensorize_legs(legs, device=disc_curve.device, dtype=disc_curve.dtype)
        eval_times = torch.as_tensor(eval_times_np, dtype=x.dtype, device=x.device)
        pv = torch.zeros_like(x)
        h_eval = torch.as_tensor(np.asarray(model.H(eval_times_np), dtype=float), dtype=x.dtype, device=x.device)
        z_eval = torch.as_tensor(np.asarray(model.zeta(eval_times_np), dtype=float), dtype=x.dtype, device=x.device)
        disc_eval = disc_curve.discount(eval_times)
        fwd_eval = fwd_curve.discount(eval_times)

        fixed_pay_np = _clamp_nonnegative_times(legs.get("fixed_pay_time", []))
        float_pay_np = _clamp_nonnegative_times(legs.get("float_pay_time", []))
        float_start_np = _clamp_nonnegative_times(legs.get("float_start_time", []))
        float_end_np = _clamp_nonnegative_times(legs.get("float_end_time", []))

        disc_parts = []
        disc_meta: dict[str, np.ndarray] = {}
        if fixed_pay_np.size > 0:
            disc_parts.append(fixed_pay_np)
        if float_pay_np.size > 0:
            disc_parts.append(float_pay_np)
        if disc_parts:
            disc_union, disc_inverse = np.unique(np.concatenate(disc_parts), return_inverse=True)
            offset = 0
            if fixed_pay_np.size > 0:
                disc_meta["fixed_pay"] = disc_inverse[offset : offset + fixed_pay_np.size]
                offset += fixed_pay_np.size
            if float_pay_np.size > 0:
                disc_meta["float_pay"] = disc_inverse[offset : offset + float_pay_np.size]
            h_disc = torch.as_tensor(np.asarray(model.H(disc_union), dtype=float), dtype=x.dtype, device=x.device)
            p_disc_union = disc_curve.discount(torch.as_tensor(disc_union, dtype=x.dtype, device=x.device))
            disc_grid_union = _discount_bond_path_grid_from_terms_torch(x, h_eval, z_eval, h_disc, disc_eval, p_disc_union)
            disc_node_tenors = np.asarray(
                legs.get("scenario_discount_node_tenor_grid", np.array([], dtype=float)), dtype=float
            )
            if disc_node_tenors.size:
                disc_query_times = np.asarray(legs.get("scenario_disc_query_times", []), dtype=float)
                disc_query_tenors = np.asarray(legs.get("scenario_disc_query_tenors", []), dtype=float)
                disc_interp_tenors = legs.get("scenario_disc_interpolation_node_tenors")
                query_grid = None
                if disc_query_times.size and disc_query_tenors.size:
                    query_idx = np.searchsorted(disc_query_times, disc_union)
                    if np.any(query_idx >= disc_query_times.size) or not np.allclose(
                        disc_query_times[query_idx], disc_union, rtol=0.0, atol=1.0e-12
                    ):
                        raise ValueError("discount interpolation query grid does not cover all cashflow dates")
                    query_grid = disc_query_tenors[:, query_idx]
                scenario_disc_grid = _scenario_curve_discount_grid_torch(
                    model,
                    disc_curve,
                    eval_times_np,
                    x,
                    disc_union,
                    disc_node_tenors,
                    interpolation_node_tenors=disc_interp_tenors,
                    maturity_interpolation_tenors=query_grid,
                )
                after_t0 = torch.as_tensor(eval_times_np > 1.0e-14, dtype=torch.bool, device=x.device)
                disc_grid_union = torch.where(after_t0[:, None, None], scenario_disc_grid, disc_grid_union)
        else:
            disc_grid_union = torch.empty((eval_times.numel(), 0, x.shape[1]), dtype=x.dtype, device=x.device)

        fwd_parts = []
        fwd_meta: dict[str, np.ndarray] = {}
        if float_start_np.size > 0:
            fwd_parts.append(float_start_np)
        if float_end_np.size > 0:
            fwd_parts.append(float_end_np)
        if fwd_parts:
            fwd_union, fwd_inverse = np.unique(np.concatenate(fwd_parts), return_inverse=True)
            offset = 0
            if float_start_np.size > 0:
                fwd_meta["float_start"] = fwd_inverse[offset : offset + float_start_np.size]
                offset += float_start_np.size
            if float_end_np.size > 0:
                fwd_meta["float_end"] = fwd_inverse[offset : offset + float_end_np.size]
            h_fwd = torch.as_tensor(np.asarray(model.H(fwd_union), dtype=float), dtype=x.dtype, device=x.device)
            p_fwd_union = fwd_curve.discount(torch.as_tensor(fwd_union, dtype=x.dtype, device=x.device))
            fwd_grid_union = _discount_bond_path_grid_from_terms_torch(x, h_eval, z_eval, h_fwd, fwd_eval, p_fwd_union)
            node_tenors = np.asarray(
                legs.get("scenario_node_tenor_grid", legs.get("node_tenors", np.array([], dtype=float))),
                dtype=float,
            )
            if node_tenors.size:
                # ORE projects off-grid fixings from its simulated tenor curve,
                # reconstructed from conditional node DFs with LogLinear
                # interpolation. Preserve exact initial-curve valuation at t0.
                fwd_query_times = np.asarray(legs.get("scenario_fwd_query_times", []), dtype=float)
                fwd_query_tenors = np.asarray(legs.get("scenario_fwd_query_tenors", []), dtype=float)
                fwd_interp_tenors = legs.get("scenario_fwd_interpolation_node_tenors")
                query_grid = None
                if fwd_query_times.size and fwd_query_tenors.size:
                    query_idx = np.searchsorted(fwd_query_times, fwd_union)
                    if np.any(query_idx >= fwd_query_times.size) or not np.allclose(
                        fwd_query_times[query_idx], fwd_union, rtol=0.0, atol=1.0e-12
                    ):
                        raise ValueError("forward interpolation query grid does not cover all fixing dates")
                    query_grid = fwd_query_tenors[:, query_idx]
                scenario_grid = _scenario_curve_discount_grid_torch(
                    model,
                    scenario_fwd_curve or fwd_curve,
                    eval_times_np,
                    x,
                    fwd_union,
                    node_tenors,
                    interpolation_node_tenors=fwd_interp_tenors,
                    maturity_interpolation_tenors=query_grid,
                )
                after_t0 = torch.as_tensor(eval_times_np > 1.0e-14, dtype=torch.bool, device=x.device)
                fwd_grid_union = torch.where(after_t0[:, None, None], scenario_grid, fwd_grid_union)
        else:
            fwd_grid_union = torch.empty((eval_times.numel(), 0, x.shape[1]), dtype=x.dtype, device=x.device)

        def gather_grid(grid_union, inverse_idx: np.ndarray):
            if inverse_idx.size == 0:
                return torch.empty((eval_times.numel(), 0, x.shape[1]), dtype=x.dtype, device=x.device)
            idx_t = torch.as_tensor(np.asarray(inverse_idx, dtype=np.int64), dtype=torch.long, device=x.device)
            return torch.index_select(grid_union, 1, idx_t)

    fixed_pay = legs_t["fixed_pay_time"]
    fixed_amount = legs_t["fixed_amount"]
    if fixed_pay.numel() > 0:
        fixed_start = legs_t.get("fixed_start_time")
        if exercise_into_whole_periods and fixed_start is not None:
            fixed_live = fixed_start[None, :] >= eval_times[:, None] - 1.0e-12
        else:
            fixed_live = fixed_pay[None, :] > eval_times[:, None] + 1.0e-12
        fixed_disc = gather_grid(disc_grid_union, disc_meta["fixed_pay"])
        pv = pv + torch.sum(fixed_disc * fixed_amount[None, :, None] * fixed_live[:, :, None], dim=1)

    pay = legs_t["float_pay_time"]
    if pay.numel() > 0:
        start = legs_t["float_start_time"]
        end = legs_t["float_end_time"]
        fix_t = legs_t.get("float_fixing_time", start)
        tau = legs_t["float_accrual"]
        index_tau = legs_t.get("float_index_accrual", tau)
        notionals = legs_t["float_notional"]
        sign = legs_t["float_sign"]
        spread = torch.nan_to_num(legs_t["float_spread"], nan=0.0, posinf=0.0, neginf=0.0)
        p_tp_d = gather_grid(disc_grid_union, disc_meta["float_pay"])
        if exercise_into_whole_periods:
            live = start[None, :] >= eval_times[:, None] - 1.0e-12
        else:
            live = pay[None, :] > eval_times[:, None] + 1.0e-12
        if deterministic_fixings_cutoff is None:
            fixing_reference_times = np.asarray(
                legs.get("scenario_fixing_reference_times", eval_times_np), dtype=float
            )
            if fixing_reference_times.shape != eval_times_np.shape:
                raise ValueError("scenario_fixing_reference_times must match evaluation times")
            fixing_eval = torch.as_tensor(fixing_reference_times, dtype=x.dtype, device=x.device)
            fixed = fix_t[None, :] <= fixing_eval[:, None] + 1.0e-12
        else:
            cutoff = torch.as_tensor(float(deterministic_fixings_cutoff), dtype=x.dtype, device=x.device)
            fixed = fix_t[None, :] <= cutoff + 1.0e-12
        amount = torch.zeros((eval_times.numel(), pay.numel(), x.shape[1]), dtype=x.dtype, device=x.device)

        if torch.any(live & fixed):
            if realized_float_coupon is not None:
                if torch.is_tensor(realized_float_coupon):
                    coupons = realized_float_coupon.to(dtype=x.dtype, device=x.device)
                else:
                    coupons = torch.as_tensor(realized_float_coupon, dtype=x.dtype, device=x.device)
            else:
                coupons = legs_t["float_coupon"][:, None].expand(-1, x.shape[1])
            coupons = torch.nan_to_num(coupons, nan=0.0, posinf=0.0, neginf=0.0)
            fixed_amounts = sign[:, None] * notionals[:, None] * coupons * tau[:, None]
            amount = amount + fixed_amounts[None, :, :] * (live & fixed)[:, :, None]

        unfixed = live & ~fixed
        if torch.any(unfixed):
            if bool(np.asarray(legs.get("float_is_averaged", False), dtype=bool).any()) and live_float_coupon is not None:
                coupons_live = torch.as_tensor(np.asarray(live_float_coupon, dtype=float), dtype=x.dtype, device=x.device)
                if coupons_live.shape[0] != pay.numel():
                    raise ValueError("live_float_coupon must match coupon array shape")
                amount = amount + (
                    sign[None, :, None]
                    * notionals[None, :, None]
                    * torch.nan_to_num(coupons_live[:, None, :], nan=0.0, posinf=0.0, neginf=0.0)
                    * tau[None, :, None]
                ) * unfixed[:, :, None]
            else:
                p_ts_f = gather_grid(fwd_grid_union, fwd_meta["float_start"])
                p_te_f = gather_grid(fwd_grid_union, fwd_meta["float_end"])
                fwd = (p_ts_f / p_te_f - 1.0) / index_tau[None, :, None]
                fwd = torch.nan_to_num(fwd, nan=0.0, posinf=0.0, neginf=0.0)
                float_amounts = sign[None, :, None] * notionals[None, :, None] * (fwd + spread[None, :, None]) * tau[None, :, None]
                amount = amount + float_amounts * unfixed[:, :, None]

        pv = pv + torch.sum(amount * p_tp_d * live[:, :, None], dim=1)

        return pv.detach().cpu().numpy() if return_numpy else pv


def price_plain_rate_leg_paths_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    leg: Mapping[str, np.ndarray | float | str],
    times: np.ndarray,
    x_paths,
    *,
    fwd_curve: Optional[TorchDiscountCurve] = None,
    live_coupon_grid: Optional[np.ndarray] = None,
    return_numpy: bool = True,
):
    torch = _require_torch()
    kind = str(leg.get("kind", "")).upper()
    if kind not in {"FIXED", "FLOATING"}:
        raise ValueError(f"unsupported plain rate leg kind '{kind}'")
    with torch.inference_mode():
        eval_times_np = np.asarray(times, dtype=float)
        x = torch.as_tensor(x_paths, dtype=disc_curve.dtype, device=disc_curve.device_obj)
        if x.ndim != 2 or x.shape[0] != eval_times_np.size:
            raise ValueError("x_paths must have shape [n_times, n_paths]")
        eval_times = torch.as_tensor(eval_times_np, dtype=x.dtype, device=x.device)
        pay_np = np.asarray(leg.get("pay_time", []), dtype=float)
        if pay_np.size == 0:
            out = torch.zeros_like(x)
            return out.detach().cpu().numpy() if return_numpy else out
        pay = torch.as_tensor(pay_np, dtype=x.dtype, device=x.device)
        live = (pay[None, :] >= 0.0) & (pay[None, :] > eval_times[:, None] + 1.0e-12)
        p_tp_d = discount_bond_path_grid_torch(
            model,
            eval_times_np,
            pay_np,
            x,
            disc_curve.discount(eval_times),
            disc_curve.discount(pay),
        )

        if kind == "FIXED":
            amount = torch.as_tensor(np.asarray(leg.get("amount", np.zeros(pay_np.shape)), dtype=float), dtype=x.dtype, device=x.device)
            pv = torch.sum(p_tp_d * amount[None, :, None] * live[:, :, None], dim=1)
            return pv.detach().cpu().numpy() if return_numpy else pv

        uses_explicit_coupon_grid = bool(leg.get("overnight_indexed", False)) and live_coupon_grid is not None
        if fwd_curve is None and not uses_explicit_coupon_grid:
            raise ValueError("floating rate leg requires fwd_curve")

        start_np = np.asarray(leg.get("start_time", []), dtype=float)
        end_np = np.asarray(leg.get("end_time", []), dtype=float)
        fixing_np = np.asarray(leg.get("fixing_time", start_np), dtype=float)
        quoted_np = np.asarray(leg.get("quoted_coupon", np.zeros(start_np.shape)), dtype=float)
        fixed_mask_np = np.asarray(
            leg.get("is_historically_fixed", np.zeros(start_np.shape, dtype=bool)),
            dtype=bool,
        )
        spread_np = np.asarray(leg.get("spread", np.zeros(start_np.shape)), dtype=float)
        gearing_np = np.asarray(leg.get("gearing", np.ones(start_np.shape)), dtype=float)
        accr_np = np.asarray(leg.get("accrual", np.zeros(start_np.shape)), dtype=float)
        index_accr_np = np.asarray(leg.get("index_accrual", accr_np), dtype=float)
        start = torch.as_tensor(_clamp_nonnegative_times(start_np), dtype=x.dtype, device=x.device)
        end = torch.as_tensor(_clamp_nonnegative_times(end_np), dtype=x.dtype, device=x.device)
        fixing = torch.as_tensor(_clamp_nonnegative_times(fixing_np), dtype=x.dtype, device=x.device)
        quoted = torch.as_tensor(quoted_np, dtype=x.dtype, device=x.device)
        fixed_mask = torch.as_tensor(fixed_mask_np, dtype=torch.bool, device=x.device)
        spread = torch.nan_to_num(torch.as_tensor(spread_np, dtype=x.dtype, device=x.device), nan=0.0, posinf=0.0, neginf=0.0)
        gearing = torch.as_tensor(gearing_np, dtype=x.dtype, device=x.device)
        accr = torch.as_tensor(accr_np, dtype=x.dtype, device=x.device)
        index_accr = torch.as_tensor(index_accr_np, dtype=x.dtype, device=x.device)

        fixed_now = fixed_mask[None, :] | (fixing[None, :] <= eval_times[:, None] + 1.0e-12)
        if uses_explicit_coupon_grid:
            grid_np = np.asarray(live_coupon_grid, dtype=float)
            expected_shape = (eval_times_np.size, start_np.size, x.shape[1])
            if grid_np.shape != expected_shape:
                raise ValueError(f"live_coupon_grid must have shape {expected_shape}, got {grid_np.shape}")
            base = torch.nan_to_num(torch.as_tensor(grid_np, dtype=x.dtype, device=x.device), nan=0.0, posinf=0.0, neginf=0.0)
            coupon = base
        else:
            assert fwd_curve is not None
            p_t_f = fwd_curve.discount(eval_times)
            p_te_f = discount_bond_path_grid_torch(
                model,
                eval_times_np,
                end_np,
                x,
                p_t_f,
                fwd_curve.discount(end),
            )
            p_ts_f = discount_bond_path_grid_torch(
                model,
                eval_times_np,
                start_np,
                x,
                p_t_f,
                fwd_curve.discount(start),
            )
            after_start = eval_times[:, None] >= start[None, :] - 1.0e-12
            p_ts_f = torch.where(after_start[:, :, None], torch.ones_like(p_ts_f), p_ts_f)
            tau = torch.clamp(index_accr[None, :, None], min=torch.as_tensor(1.0e-8, dtype=x.dtype, device=x.device))
            floating_base = (p_ts_f / p_te_f - 1.0) / tau
            floating_base = torch.nan_to_num(floating_base, nan=0.0, posinf=0.0, neginf=0.0)
            base = torch.where(fixed_now[:, :, None], quoted[None, :, None], floating_base)
            coupon = gearing[None, :, None] * base + spread[None, :, None]
        notional = torch.as_tensor(
            np.asarray(leg.get("notional", np.zeros(start_np.shape)), dtype=float),
            dtype=x.dtype,
            device=x.device,
        )
        sign = float(leg.get("sign", 1.0))
        amount = sign * notional[None, :, None] * accr[None, :, None] * coupon
        pv = torch.sum(amount * p_tp_d * live[:, :, None], dim=1)
        return pv.detach().cpu().numpy() if return_numpy else pv


def par_swap_rate_paths_torch(
    model: LGM1F,
    curve: TorchDiscountCurve,
    t: float,
    x_t,
    start: float,
    tenor_years: float,
    *,
    return_numpy: bool = True,
):
    torch = _require_torch()
    with torch.inference_mode():
        x = torch.as_tensor(x_t, dtype=curve.dtype, device=curve.device_obj)
        effective_start = max(float(start), float(t))
        maturity = effective_start + max(float(tenor_years), 1.0e-8)
        pay_times = np.arange(effective_start + 1.0, maturity + 1.0e-10, 1.0)
        if pay_times.size == 0 or pay_times[-1] < maturity - 1.0e-10:
            pay_times = np.append(pay_times, maturity)
        p_t = curve.discount(float(t))
        p_start = discount_bond_paths_torch(
            model,
            float(t),
            np.asarray([effective_start], dtype=float),
            x,
            p_t,
            curve.discount(torch.as_tensor([effective_start], dtype=x.dtype, device=x.device)),
        )[0]
        p_end = discount_bond_paths_torch(
            model,
            float(t),
            np.asarray([maturity], dtype=float),
            x,
            p_t,
            curve.discount(torch.as_tensor([maturity], dtype=x.dtype, device=x.device)),
        )[0]
        annuity = torch.zeros_like(x)
        prev = effective_start
        for pay in pay_times:
            tau = max(float(pay) - prev, 1.0e-8)
            disc = discount_bond_paths_torch(
                model,
                float(t),
                np.asarray([float(pay)], dtype=float),
                x,
                p_t,
                curve.discount(torch.as_tensor([float(pay)], dtype=x.dtype, device=x.device)),
            )[0]
            annuity = annuity + float(tau) * disc
            prev = float(pay)
        eps = torch.as_tensor(1.0e-12, dtype=x.dtype, device=x.device)
        annuity = torch.where(torch.abs(annuity) < eps, eps, annuity)
        out = (p_start - p_end) / annuity
        return out.detach().cpu().numpy() if return_numpy else out


def _norm_cdf_torch(x):
    torch = _require_torch()
    return 0.5 * (1.0 + torch.erf(x / np.sqrt(2.0)))


def capfloor_npv_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    fwd_curve: TorchDiscountCurve,
    capfloor: CapFloorDef,
    t: float,
    x_t,
    *,
    realized_forward: Optional[np.ndarray] = None,
    return_numpy: bool = True,
):
    torch = _require_torch()
    with torch.inference_mode():
        x = torch.as_tensor(x_t, dtype=disc_curve.dtype, device=disc_curve.device_obj)
        if x.ndim != 1:
            raise ValueError("x_t must be one-dimensional")
        start = np.asarray(capfloor.start_time, dtype=float)
        end = np.asarray(capfloor.end_time, dtype=float)
        pay = np.asarray(capfloor.pay_time, dtype=float)
        tau = np.asarray(capfloor.accrual, dtype=float)
        notional = np.asarray(capfloor.notional, dtype=float)
        strike = np.asarray(capfloor.strike, dtype=float)
        fixing = _fixing_times(capfloor)
        live = pay >= float(t) - 1.0e-12
        if not np.any(live):
            out = torch.zeros_like(x)
            return out.detach().cpu().numpy() if return_numpy else out
        s = start[live]
        e = end[live]
        p = pay[live]
        a = tau[live]
        n = notional[live]
        k = strike[live]
        g = np.asarray(capfloor.gearing if capfloor.gearing is not None else np.ones_like(strike), dtype=float)[live]
        spread = np.asarray(capfloor.spread if capfloor.spread is not None else np.zeros_like(strike), dtype=float)[live]
        f = fixing[live]
        fixed_mask = f <= float(t) + 1.0e-12
        option_is_cap = capfloor.option_type.strip().lower() == "cap"

        pv_fix = torch.zeros_like(x)
        if np.any(fixed_mask):
            if realized_forward is None:
                ps = fwd_curve.discount(torch.as_tensor(s[fixed_mask], dtype=x.dtype, device=x.device))
                pe = fwd_curve.discount(torch.as_tensor(e[fixed_mask], dtype=x.dtype, device=x.device))
                l_fix = ((ps / pe) - 1.0)[:, None] / torch.as_tensor(a[fixed_mask], dtype=x.dtype, device=x.device)[:, None]
                l_fix = l_fix.expand(-1, x.numel())
            else:
                rf = np.asarray(realized_forward, dtype=float)
                if rf.shape != (p.size, x.numel()):
                    raise ValueError("realized_forward shape must be (n_live_coupons, n_paths)")
                l_fix = torch.as_tensor(rf[fixed_mask, :], dtype=x.dtype, device=x.device)
            effective_rate = (
                torch.as_tensor(g[fixed_mask], dtype=x.dtype, device=x.device)[:, None] * l_fix
                + torch.as_tensor(spread[fixed_mask], dtype=x.dtype, device=x.device)[:, None]
            )
            k_fix = torch.as_tensor(k[fixed_mask], dtype=x.dtype, device=x.device)[:, None]
            payoff_fix = torch.maximum(effective_rate - k_fix, torch.zeros_like(effective_rate)) if option_is_cap else torch.maximum(k_fix - effective_rate, torch.zeros_like(effective_rate))
            amount_fix = (
                float(capfloor.position)
                * torch.as_tensor(n[fixed_mask], dtype=x.dtype, device=x.device)[:, None]
                * torch.as_tensor(a[fixed_mask], dtype=x.dtype, device=x.device)[:, None]
                * payoff_fix
            )
            p_t = disc_curve.discount(float(t))
            disc_fix = discount_bond_paths_torch(
                model,
                float(t),
                p[fixed_mask],
                x,
                p_t,
                disc_curve.discount(torch.as_tensor(p[fixed_mask], dtype=x.dtype, device=x.device)),
            )
            pv_fix = torch.sum(amount_fix * disc_fix, dim=0)

        pv_unfixed = torch.zeros_like(x)
        if np.any(~fixed_mask):
            s2 = s[~fixed_mask]
            s2_eff = np.maximum(s2, float(t))
            e2 = e[~fixed_mask]
            p2 = p[~fixed_mask]
            a2 = a[~fixed_mask]
            n2 = n[~fixed_mask]
            k2 = k[~fixed_mask]
            g2 = g[~fixed_mask]
            spread2 = spread[~fixed_mask]

            p_t = disc_curve.discount(float(t))
            p_ts_d = discount_bond_paths_torch(
                model,
                float(t),
                s2_eff,
                x,
                p_t,
                disc_curve.discount(torch.as_tensor(s2_eff, dtype=x.dtype, device=x.device)),
            )
            p_te_d = discount_bond_paths_torch(
                model,
                float(t),
                e2,
                x,
                p_t,
                disc_curve.discount(torch.as_tensor(e2, dtype=x.dtype, device=x.device)),
            )
            bt = float(fwd_curve.discount(float(t)) / disc_curve.discount(float(t)))
            bs = (
                fwd_curve.discount(torch.as_tensor(s2_eff, dtype=x.dtype, device=x.device))
                / disc_curve.discount(torch.as_tensor(s2_eff, dtype=x.dtype, device=x.device))
            )
            be = (
                fwd_curve.discount(torch.as_tensor(e2, dtype=x.dtype, device=x.device))
                / disc_curve.discount(torch.as_tensor(e2, dtype=x.dtype, device=x.device))
            )
            c = be / bs
            strike_adj = torch.as_tensor(k2 - spread2, dtype=x.dtype, device=x.device)
            g2_t = torch.as_tensor(g2, dtype=x.dtype, device=x.device)
            a2_t = torch.as_tensor(a2, dtype=x.dtype, device=x.device)
            kbar_d = (1.0 + (strike_adj * a2_t) / torch.clamp(g2_t, min=torch.as_tensor(1.0e-18, dtype=x.dtype, device=x.device))) * c
            strike_bond = 1.0 / torch.clamp(kbar_d, min=torch.as_tensor(1.0e-18, dtype=x.dtype, device=x.device))
            h_s = torch.as_tensor(np.asarray(model.H(s2_eff), dtype=float), dtype=x.dtype, device=x.device)
            h_e = torch.as_tensor(np.asarray(model.H(e2), dtype=float), dtype=x.dtype, device=x.device)
            z_t = float(model.zeta(float(t)))
            z_s = torch.as_tensor(np.asarray(model.zeta(s2_eff), dtype=float), dtype=x.dtype, device=x.device)
            sigma = torch.abs(h_e - h_s) * torch.sqrt(torch.clamp(z_s - z_t, min=0.0))
            fwd_bond = p_te_d / torch.clamp(p_ts_d, min=torch.as_tensor(1.0e-18, dtype=x.dtype, device=x.device))
            k_mat = strike_bond[:, None]
            sig_mat = sigma[:, None]
            d1 = (
                torch.log(torch.clamp(fwd_bond, min=torch.as_tensor(1.0e-18, dtype=x.dtype, device=x.device)) / torch.clamp(k_mat, min=torch.as_tensor(1.0e-18, dtype=x.dtype, device=x.device)))
                + 0.5 * sig_mat * sig_mat
            ) / torch.clamp(sig_mat, min=torch.as_tensor(1.0e-18, dtype=x.dtype, device=x.device))
            d2 = d1 - sig_mat
            call = p_te_d * _norm_cdf_torch(d1) - k_mat * p_ts_d * _norm_cdf_torch(d2)
            put = k_mat * p_ts_d * _norm_cdf_torch(-d2) - p_te_d * _norm_cdf_torch(-d1)
            tiny = sigma < 1.0e-14
            if torch.any(tiny):
                idx = torch.nonzero(tiny, as_tuple=False).reshape(-1)
                call[idx, :] = torch.maximum(p_te_d[idx, :] - k_mat[idx, :] * p_ts_d[idx, :], torch.zeros_like(call[idx, :]))
                put[idx, :] = torch.maximum(k_mat[idx, :] * p_ts_d[idx, :] - p_te_d[idx, :], torch.zeros_like(put[idx, :]))
            scale = float(capfloor.position) * (
                torch.as_tensor(n2, dtype=x.dtype, device=x.device)
                * g2_t
                * kbar_d
            )[:, None]
            pv_unfixed = torch.sum(scale * (put if option_is_cap else call), dim=0)

        out = pv_fix + pv_unfixed
        return out.detach().cpu().numpy() if return_numpy else out


def capfloor_npv_paths_torch(
    model: LGM1F,
    disc_curve: TorchDiscountCurve,
    fwd_curve: TorchDiscountCurve,
    capfloor: CapFloorDef,
    times: np.ndarray,
    x_paths,
    *,
    lock_fixings: bool = True,
    fixings: Mapping[tuple[str, str], float] | None = None,
    fixing_index: str | None = None,
    return_numpy: bool = True,
):
    t = np.asarray(times, dtype=float)
    x = _to_numpy_float_array(x_paths)
    if x.shape[0] != t.size:
        raise ValueError("x_paths first dimension must match times size")
    realized_forward_full = _capfloor_realized_forward_paths_torch(
        model,
        disc_curve,
        fwd_curve,
        capfloor,
        t,
        x_paths,
        lock_fixings=lock_fixings,
        fixings=fixings,
        fixing_index=fixing_index,
    )
    out = np.empty_like(x)
    final_pay = float(np.max(np.asarray(capfloor.pay_time, dtype=float))) if capfloor.pay_time.size else 0.0
    for i, ti in enumerate(t):
        if ti >= final_pay - 1.0e-12:
            out[i, :] = 0.0
            continue
        live = np.asarray(capfloor.pay_time, dtype=float) >= ti - 1.0e-12
        rf_live = realized_forward_full[live, :] if realized_forward_full is not None else None
        out[i, :] = capfloor_npv_torch(
            model,
            disc_curve,
            fwd_curve,
            capfloor,
            float(ti),
            x[i, :],
            realized_forward=rf_live,
            return_numpy=True,
        )
    return out if return_numpy else _require_torch().as_tensor(out, dtype=disc_curve.dtype, device=disc_curve.device_obj)


__all__ = [
    "TorchDiscountCurve",
    "discount_bond_paths_torch",
    "discount_bond_path_grid_torch",
    "numeraire_lgm_torch",
    "swap_npv_from_ore_legs_dual_curve_torch",
    "deflate_lgm_npv_paths_torch",
    "swap_npv_paths_from_ore_legs_dual_curve_torch",
    "deflate_lgm_npv_paths_torch_batched",
    "price_plain_rate_leg_paths_torch",
    "par_swap_rate_paths_torch",
    "capfloor_npv_torch",
    "capfloor_npv_paths_torch",
]
