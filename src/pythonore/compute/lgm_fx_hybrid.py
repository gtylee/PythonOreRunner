"""Multi-currency LGM + FX hybrid utilities anchored to ORE-style conventions.

ORE's cross-asset model couples one LGM factor per interest-rate currency with FX
factors.  This module provides a deliberately small Python analogue of that idea:

- each currency keeps the same 1F LGM state and bond formula as in ``lgm.py``
- FX pairs are simulated as correlated lognormal spots on the same path grid
- a user-supplied factor correlation matrix glues the IR and FX factors together

The purpose is not full ORE CAM parity; it is to give the surrounding exposure/XVA
utilities enough structure to price multi-currency cashflows using ORE-like inputs
and factor naming.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np

try:
    from .lgm import LGM1F, LGMParams
except ImportError:  # pragma: no cover - script-mode fallback
    from lgm import LGM1F, LGMParams


def _instantaneous_forward_from_discount_curve(curve: Callable[[float], float], t_value: float) -> float:
    """Estimate the local instantaneous forward from a discount curve.

    Runtime curves can map model times back to calendar dates before evaluating
    the underlying curve. A sub-day finite-difference step then maps both
    endpoints to the same date and incorrectly returns a zero forward. Use a
    one-day-scale central difference so date-mapped curves expose their local
    slope; this remains a small step for smooth continuous-time curves.
    """
    eps = 1.0 / 365.25
    left = max(0.0, float(t_value) - eps)
    right = float(t_value) + eps
    p_left = float(curve(left))
    p_right = float(curve(right))
    if p_left <= 0.0 or p_right <= 0.0:
        raise ValueError("discount curve returned a non-positive value")
    return float(-(np.log(p_right) - np.log(p_left)) / (right - left))


def _as_sorted_unique_times(values: Iterable[float], name: str) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must be finite and non-negative")
    if np.any(np.diff(arr) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return arr


def _to_pair_key(pair: str) -> Tuple[str, str]:
    p = pair.strip().upper().replace("-", "/")
    if "/" not in p:
        raise ValueError(f"invalid FX pair '{pair}', expected BASE/QUOTE")
    base, quote = p.split("/", 1)
    if len(base) != 3 or len(quote) != 3:
        raise ValueError(f"invalid FX pair '{pair}', expected 3-letter currencies")
    return base, quote


@dataclass(frozen=True)
class MultiCcyLgmParams:
    """Container for per-ccy LGM and FX model inputs.

    `ir_params` maps currency code -> LGMParams.
    `fx_vols` maps FX pair BASE/QUOTE -> piecewise-constant vol term structure.
    `corr` is a full factor correlation matrix matching ordering:
      [IR(EUR), IR(USD), ..., FX(EUR/USD), FX(GBP/USD), ...]

    This mirrors how ORE users typically think about the cross-asset setup: one
    block of IR factors, one block of FX factors, then a correlation specification
    across the combined factor set.
    """

    ir_params: Mapping[str, LGMParams]
    fx_vols: Mapping[str, Tuple[Tuple[float, ...], Tuple[float, ...]]]
    corr: np.ndarray
    factor_ordering: Tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.ir_params:
            raise ValueError("ir_params must not be empty")
        for ccy in self.ir_params:
            if len(ccy) != 3:
                raise ValueError(f"invalid currency key '{ccy}'")
        for pair, tv in self.fx_vols.items():
            _ = _to_pair_key(pair)
            if len(tv) != 2:
                raise ValueError(f"fx_vols['{pair}'] must be (times, values)")
            times = np.asarray(tv[0], dtype=float)
            vols = np.asarray(tv[1], dtype=float)
            if times.ndim != 1 or vols.ndim != 1:
                raise ValueError(f"fx_vols['{pair}'] arrays must be one-dimensional")
            if vols.size != times.size + 1:
                raise ValueError(f"fx_vols['{pair}'] values size must equal times size + 1")
            if np.any(vols < 0.0):
                raise ValueError(f"fx_vols['{pair}'] contains negative vol")
            if times.size > 0 and (np.any(times <= 0.0) or np.any(np.diff(times) <= 0.0)):
                raise ValueError(f"fx_vols['{pair}'] times must be strictly increasing and positive")


class LgmFxHybrid:
    """Correlated multi-ccy LGM + FX simulation helper.

    This is the bridge between single-currency ORE-style rate dynamics and
    multi-currency products.  Trade pricers elsewhere in the package treat it as a
    path generator plus a small library of pathwise pricing identities.
    """

    def __init__(self, params: MultiCcyLgmParams, zero_eig_clip: float = 1.0e-12) -> None:
        self.params = params
        self.zero_eig_clip = float(zero_eig_clip)
        if self.zero_eig_clip <= 0.0:
            raise ValueError("zero_eig_clip must be positive")

        self.ir_ccys = tuple(sorted(ccy.upper() for ccy in params.ir_params.keys()))
        self.ir_models: Dict[str, LGM1F] = {
            c: LGM1F(params.ir_params[c]) for c in self.ir_ccys
        }

        self.fx_pairs = tuple(sorted(p.upper().replace("-", "/") for p in params.fx_vols.keys()))
        self._fx_times: Dict[str, np.ndarray] = {}
        self._fx_vols: Dict[str, np.ndarray] = {}
        for p in self.fx_pairs:
            t, v = params.fx_vols[p]
            self._fx_times[p] = np.asarray(t, dtype=float)
            self._fx_vols[p] = np.asarray(v, dtype=float)

        default_order = [f"IR:{c}" for c in self.ir_ccys] + [f"FX:{p}" for p in self.fx_pairs]
        self.factor_labels = list(params.factor_ordering or default_order)
        if len(self.factor_labels) != len(default_order) or set(self.factor_labels) != set(default_order):
            raise ValueError("factor_ordering must permute the configured IR and FX factors")
        self._factor_index = {label: i for i, label in enumerate(self.factor_labels)}
        self.n_factors = len(self.factor_labels)
        corr = np.asarray(params.corr, dtype=float)
        if corr.shape != (self.n_factors, self.n_factors):
            raise ValueError(
                f"corr shape {corr.shape} must match {(self.n_factors, self.n_factors)} "
                f"for factor ordering {self.factor_labels}"
            )
        if not np.allclose(corr, corr.T, atol=1.0e-12, rtol=0.0):
            raise ValueError("corr must be symmetric")
        if np.max(np.abs(np.diag(corr) - 1.0)) > 1.0e-10:
            raise ValueError("corr must have unit diagonal")

        self.corr = corr
        self.corr_psd, self._chol = self._make_psd_cholesky(corr)

    def _make_psd_cholesky(self, corr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Empirical / hand-authored correlation matrices are often only "nearly" PSD.
        # Clip tiny negative eigenvalues so path generation remains robust while
        # preserving the intended factor structure as closely as possible.
        eigvals, eigvecs = np.linalg.eigh(corr)
        clipped = np.maximum(eigvals, self.zero_eig_clip)
        corr_psd = eigvecs @ np.diag(clipped) @ eigvecs.T
        d = np.sqrt(np.clip(np.diag(corr_psd), self.zero_eig_clip, None))
        corr_psd = corr_psd / d[:, None] / d[None, :]
        corr_psd = 0.5 * (corr_psd + corr_psd.T)
        chol = np.linalg.cholesky(corr_psd)
        return corr_psd, chol

    @staticmethod
    def _piecewise_value(times: np.ndarray, values: np.ndarray, t: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(times, t, side="right")
        return values[idx]

    def fx_vol(self, pair: str, t: np.ndarray) -> np.ndarray:
        p = pair.upper().replace("-", "/")
        if p not in self._fx_times:
            raise ValueError(f"unknown FX pair '{pair}'")
        tt = np.asarray(t, dtype=float)
        if np.any(tt < 0.0):
            raise ValueError("time must be non-negative")
        return self._piecewise_value(self._fx_times[p], self._fx_vols[p], tt)

    def factor_ordering(self) -> Sequence[str]:
        return tuple(self.factor_labels)

    def simulate_paths(
        self,
        times: Sequence[float],
        n_paths: int,
        rng: np.random.Generator | None = None,
        x0: Mapping[str, float] | None = None,
        log_s0: Mapping[str, float] | None = None,
        rd_minus_rf: Mapping[str, float] | None = None,
        antithetic: bool = False,
        normal_draws: np.ndarray | None = None,
        cam_domestic_ccy: str | None = None,
        discount_curves: Mapping[str, Callable[[float], float]] | None = None,
    ) -> Dict[str, np.ndarray]:
        """Simulate correlated IR factors and FX log-spot states.

        Returns dict:
          - `times`: shape (n_times,)
          - `x`: dict cc y-> shape (n_times, n_paths)
          - `log_s`: dict pair-> shape (n_times, n_paths)
          - `s`: dict pair-> shape (n_times, n_paths)

        ORE linkage:
        - IR states use the exact LGM variance clock from the single-currency model
        - without ``cam_domestic_ccy``, FX states use deterministic carry
          ``rd_minus_rf``
        - with a domestic currency and discount curves, integrate the linear
          LGM-measure CAM state process and covariance over each step with RK4
          quadrature; this approximates ORE's exact discretization
        """
        t = _as_sorted_unique_times(times, "times")
        if t[0] != 0.0:
            raise ValueError("times must start at 0.0")
        if n_paths <= 0:
            raise ValueError("n_paths must be positive")
        if normal_draws is None and rng is None:
            raise ValueError("rng is required when normal_draws are not supplied")
        if normal_draws is not None:
            normal_draws = np.asarray(normal_draws, dtype=float)
            expected_shape = (n_paths, t.size - 1, self.n_factors)
            if normal_draws.shape != expected_shape:
                raise ValueError(f"normal_draws must have shape {expected_shape}, got {normal_draws.shape}")
            if antithetic:
                raise ValueError("antithetic=True cannot be combined with explicit normal_draws")
            if antithetic:
                raise ValueError("antithetic=True cannot be combined with explicit normal_draws")

        x0 = {k.upper(): float(v) for k, v in (x0 or {}).items()}
        log_s0 = {k.upper().replace("-", "/"): float(v) for k, v in (log_s0 or {}).items()}
        rd_minus_rf = {k.upper().replace("-", "/"): float(v) for k, v in (rd_minus_rf or {}).items()}
        cam_domestic = str(cam_domestic_ccy or "").strip().upper()
        cam_fx_by_foreign: Dict[str, str] = {}
        normalized_curves: Dict[str, Callable[[float], float]] = {
            str(ccy).strip().upper(): curve for ccy, curve in (discount_curves or {}).items()
        }
        if cam_domestic:
            if cam_domestic not in self.ir_models or cam_domestic not in normalized_curves:
                raise ValueError("CAM dynamics require a domestic LGM model and discount curve")
            for pair in self.fx_pairs:
                foreign, quote = pair.split("/", 1)
                if quote != cam_domestic:
                    raise ValueError(
                        "CAM FX dynamics require FX factors oriented as foreign/domestic; "
                        f"got {pair} for domestic currency {cam_domestic}"
                    )
                if foreign in cam_fx_by_foreign:
                    raise ValueError(f"multiple CAM FX factors configured for {foreign}/{cam_domestic}")
                cam_fx_by_foreign[foreign] = pair
            missing_foreign = set(self.ir_ccys).difference({cam_domestic}, cam_fx_by_foreign)
            if missing_foreign:
                raise ValueError(
                    "CAM dynamics require a domestic FX factor for each foreign rate model: "
                    + ", ".join(sorted(missing_foreign))
                )
            missing_curves = set(self.ir_ccys).difference(normalized_curves)
            if missing_curves:
                raise ValueError(
                    "CAM dynamics are missing discount curves for: " + ", ".join(sorted(missing_curves))
                )

        x_out: Dict[str, np.ndarray] = {c: np.zeros((t.size, n_paths), dtype=float) for c in self.ir_ccys}
        ls_out: Dict[str, np.ndarray] = {p: np.zeros((t.size, n_paths), dtype=float) for p in self.fx_pairs}

        for c in self.ir_ccys:
            x_out[c][0, :] = x0.get(c, 0.0)
        for p in self.fx_pairs:
            ls_out[p][0, :] = log_s0.get(p, 0.0)

        half_paths = (n_paths + 1) // 2 if antithetic else n_paths

        def instantaneous_forward(ccy: str, t_value: float) -> float:
            try:
                return _instantaneous_forward_from_discount_curve(normalized_curves[ccy], t_value)
            except ValueError as exc:
                raise ValueError(f"discount curve for {ccy}: {exc}") from exc

        cam_transitions: list[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        if cam_domestic:
            def coefficients(t_value: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                drift_matrix = np.zeros((self.n_factors, self.n_factors), dtype=float)
                drift_vector = np.zeros(self.n_factors, dtype=float)
                diffusion_scales = np.zeros(self.n_factors, dtype=float)
                domestic_model = self.ir_models[cam_domestic]
                domestic_index = self._factor_index[f"IR:{cam_domestic}"]
                alpha_0 = float(domestic_model.alpha(t_value))
                h_0 = float(domestic_model.H(t_value))
                hprime_0 = float(domestic_model.Hprime(t_value))
                zeta_0 = float(domestic_model.zeta(t_value))
                for ccy, model in self.ir_models.items():
                    factor_index = self._factor_index[f"IR:{ccy}"]
                    diffusion_scales[factor_index] = float(model.alpha(t_value))
                    if ccy == cam_domestic:
                        continue
                    pair = cam_fx_by_foreign[ccy]
                    fx_index = self._factor_index[f"FX:{pair}"]
                    sigma_fx = float(self.fx_vol(pair, np.asarray([t_value]))[0])
                    alpha_i = float(model.alpha(t_value))
                    h_i = float(model.H(t_value))
                    rho_0i = float(self.corr_psd[domestic_index, factor_index])
                    rho_ifx = float(self.corr_psd[factor_index, fx_index])
                    drift_vector[factor_index] = (
                        -h_i * alpha_i * alpha_i
                        + h_0 * alpha_0 * alpha_i * rho_0i
                        - sigma_fx * alpha_i * rho_ifx
                    )

                    hprime_i = float(model.Hprime(t_value))
                    zeta_i = float(model.zeta(t_value))
                    rho_0fx = float(self.corr_psd[domestic_index, fx_index])
                    drift_matrix[fx_index, domestic_index] = hprime_0
                    drift_matrix[fx_index, factor_index] = -hprime_i
                    drift_vector[fx_index] = (
                        instantaneous_forward(cam_domestic, t_value)
                        - instantaneous_forward(ccy, t_value)
                        - 0.5 * sigma_fx * sigma_fx
                        + h_0 * alpha_0 * sigma_fx * rho_0fx
                        + zeta_0 * hprime_0 * h_0
                        - zeta_i * hprime_i * h_i
                    )
                    diffusion_scales[fx_index] = sigma_fx

                covariance_rate = (
                    diffusion_scales[:, None]
                    * self.corr_psd
                    * diffusion_scales[None, :]
                )
                return drift_matrix, drift_vector, covariance_rate

            def transition(t0: float, t1: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                # Integrate the linear-Gaussian CAM state process over each ORE
                # step. Splitting at parameter knots avoids integrating across
                # jumps in piecewise alpha, kappa, or FX sigma.
                boundaries = list(np.linspace(t0, t1, 5))
                for model in self.ir_models.values():
                    boundaries.extend(
                        float(knot)
                        for knot in (*model.alpha_times, *model.kappa_times)
                        if t0 < float(knot) < t1
                    )
                for knots in self._fx_times.values():
                    boundaries.extend(float(knot) for knot in knots if t0 < float(knot) < t1)
                grid = np.asarray(sorted(set(boundaries)), dtype=float)
                phi = np.eye(self.n_factors, dtype=float)
                mean = np.zeros(self.n_factors, dtype=float)
                covariance = np.zeros((self.n_factors, self.n_factors), dtype=float)

                def slope(
                    time_value: float,
                    current_phi: np.ndarray,
                    current_mean: np.ndarray,
                    current_covariance: np.ndarray,
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
                    a, b, d = coefficients(time_value)
                    return (
                        a @ current_phi,
                        a @ current_mean + b,
                        a @ current_covariance + current_covariance @ a.T + d,
                    )

                for left, right in zip(grid[:-1], grid[1:]):
                    width = float(right - left)
                    midpoint = 0.5 * (left + right)
                    before_right = float(np.nextafter(right, left))
                    k1 = slope(float(left), phi, mean, covariance)
                    k2 = slope(
                        midpoint,
                        phi + 0.5 * width * k1[0],
                        mean + 0.5 * width * k1[1],
                        covariance + 0.5 * width * k1[2],
                    )
                    k3 = slope(
                        midpoint,
                        phi + 0.5 * width * k2[0],
                        mean + 0.5 * width * k2[1],
                        covariance + 0.5 * width * k2[2],
                    )
                    k4 = slope(
                        before_right,
                        phi + width * k3[0],
                        mean + width * k3[1],
                        covariance + width * k3[2],
                    )
                    phi += (width / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                    mean += (width / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                    covariance += (width / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

                covariance = 0.5 * (covariance + covariance.T)
                eigenvalues = np.linalg.eigvalsh(covariance)
                if eigenvalues[0] < -1.0e-12:
                    raise ValueError(
                        "integrated CAM covariance is not positive semidefinite: "
                        f"minimum eigenvalue {eigenvalues[0]:.6g}"
                    )
                if eigenvalues[0] <= 0.0:
                    covariance += np.eye(self.n_factors) * (1.0e-15 - eigenvalues[0])
                return phi, mean, np.linalg.cholesky(covariance)

            cam_transitions = [transition(float(t0), float(t1)) for t0, t1 in zip(t[:-1], t[1:])]

        for i in range(t.size - 1):
            t0 = t[i]
            t1 = t[i + 1]
            dt = t1 - t0

            # Draw all factor shocks together so the supplied CAM-style correlation
            # is respected pathwise across currencies and FX pairs.
            z = (
                rng.standard_normal(size=(self.n_factors, half_paths))
                if normal_draws is None
                else normal_draws[:, i, :].T
            )
            if antithetic:
                z = np.concatenate((z, -z), axis=1)[:, :n_paths]
            if cam_domestic:
                phi, mean, root = cam_transitions[i]
                current_state = np.zeros((self.n_factors, n_paths), dtype=float)
                for ccy in self.ir_ccys:
                    current_state[self._factor_index[f"IR:{ccy}"], :] = x_out[ccy][i, :]
                for pair in self.fx_pairs:
                    current_state[self._factor_index[f"FX:{pair}"], :] = ls_out[pair][i, :]
                next_state = phi @ current_state + mean[:, None] + root @ z
                for ccy in self.ir_ccys:
                    x_out[ccy][i + 1, :] = next_state[self._factor_index[f"IR:{ccy}"], :]
                for pair in self.fx_pairs:
                    ls_out[pair][i + 1, :] = next_state[self._factor_index[f"FX:{pair}"], :]
                continue

            zc = self._chol @ z

            for c in self.ir_ccys:
                m = self.ir_models[c]
                # In the LGM measure the increment variance is exactly Delta zeta.
                dz = float(m.zeta(t1) - m.zeta(t0))
                if dz < -1.0e-14:
                    raise ValueError(f"non-monotone zeta interval for {c} at step {i}")
                vol = np.sqrt(max(dz, 0.0))
                factor_idx = self._factor_index[f"IR:{c}"]
                x_out[c][i + 1, :] = x_out[c][i, :] + vol * zc[factor_idx, :]

            for p in self.fx_pairs:
                idx = self._factor_index[f"FX:{p}"]
                # FX is evolved as a lognormal factor using the mid-interval vol
                # bucket.  That is a lightweight proxy for the richer ORE CAM
                # treatment, but it keeps all trades on one shared simulation grid.
                sigma = float(self.fx_vol(p, np.array([0.5 * (t0 + t1)]))[0])
                mu = rd_minus_rf.get(p, 0.0)
                dlog = (mu - 0.5 * sigma * sigma) * dt + sigma * np.sqrt(dt) * zc[idx, :]
                ls_out[p][i + 1, :] = ls_out[p][i, :] + dlog

        s_out = {p: np.exp(ls_out[p]) for p in self.fx_pairs}
        return {"times": t, "x": x_out, "log_s": ls_out, "s": s_out}

    def zc_bond(
        self,
        ccy: str,
        t: float,
        T: float,
        x_t: np.ndarray,
        p0_t: float,
        p0_T: float,
    ) -> np.ndarray:
        """Pathwise zero-coupon bond in currency `ccy` using the underlying LGM1F.

        This is the same single-currency ORE/LGM bond identity, just routed through
        the currency-specific model chosen from the hybrid container.
        """
        c = ccy.upper()
        if c not in self.ir_models:
            raise ValueError(f"unknown currency '{ccy}'")
        return self.ir_models[c].discount_bond(t, T, x_t, p0_t, p0_T)

    def fx_forward(
        self,
        pair: str,
        t: float,
        T: float,
        s_t: np.ndarray,
        p_d_t_T: np.ndarray,
        p_f_t_T: np.ndarray,
    ) -> np.ndarray:
        """Pathwise FX forward F_t(T) = S_t * P_f(t,T)/P_d(t,T).

        The formula matches the usual covered-interest-parity relationship used by
        ORE when valuing FX forwards and FX-linked cashflows.
        """
        _ = _to_pair_key(pair)
        s = np.asarray(s_t, dtype=float)
        p_d = np.asarray(p_d_t_T, dtype=float)
        p_f = np.asarray(p_f_t_T, dtype=float)
        if s.shape != p_d.shape or s.shape != p_f.shape:
            raise ValueError("s_t, p_d_t_T, p_f_t_T must have identical shape")
        if np.any(p_d <= 0.0) or np.any(p_f <= 0.0):
            raise ValueError("bond prices must be positive")
        return s * p_f / p_d


__all__ = ["MultiCcyLgmParams", "LgmFxHybrid"]
