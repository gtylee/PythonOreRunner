"""XVA runtime: orchestration layer for Python-native and ORE-SWIG XVA computation.

Architecture
------------
The module is organised in three layers:

* **Orchestration** – :class:`XVAEngine` is the top-level entry point.  It holds a
  :class:`RunnerAdapter` and creates :class:`XVASession` objects.  ``XVASession``
  owns the live computation state and exposes incremental-update helpers
  (``update_market``, ``update_portfolio``, ``update_config``).

* **Python-LGM path** – :class:`PythonLgmAdapter` implements the native Python LGM
  pricing pipeline.  It simulates LGM state-variable paths, prices IRS and
  FXForward trades, assembles XVA metrics, and optionally delegates unsupported
  trade types to the ORE SWIG fallback.

* **ORE SWIG fallback** – :class:`ORESwigAdapter` drives the ORE C++ engine through
  the Python SWIG bindings when they are available in the environment.

Input regimes
-------------
Two snapshot formats are supported:

1. **Full ORE-backed snapshot** – the snapshot was loaded from an ORE Input
   directory via ``XVALoader.from_files``.  ``snapshot.config.xml_buffers`` contains
   at minimum ``simulation.xml``, and the ORE output directory may hold
   ``curves.csv`` and ``calibration.xml`` artefacts that are consumed directly.

2. **Lightweight dataclass snapshot** – only ``snapshot.market.raw_quotes`` is
   populated.  Curves are bootstrapped on-the-fly from the market quotes without
   any ORE output artefacts.

Testing
-------
:class:`DeterministicToyAdapter` is the default in-memory adapter.  It applies
simple closed-form formulas to produce deterministic XVA numbers suitable for
unit-test assertions without requiring the full LGM or SWIG stack.
"""
from __future__ import annotations

import calendar
import contextlib
import csv
from dataclasses import replace
from datetime import date, datetime, timedelta
from functools import lru_cache
import hashlib
import importlib
import json
import math
import os
import re
from pathlib import Path
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from pythonore.domain.dataclasses import (
    BermudanSwaption,
    FXForward,
    GenericProduct,
    InflationCapFloor,
    InflationSwap,
    IRS,
    Trade,
    XVASnapshot,
    _fingerprint_normalize,
)
from pythonore.mapping.mapper import (
    MappedInputs,
    _default_index_for_ccy,
    _apply_mpor_to_simulation_xml,
    _resolve_mpor_config,
    build_input_parameters,
    map_snapshot,
)
from pythonore.payoff_ir.exec_amc import LSMCContinuation
from pythonore.runtime.exposure_profiles import (
    build_ore_exposure_profile_from_paths,
    one_year_profile_value,
    ore_pfe_quantile,
)
from pythonore.runtime.dim import calculate_python_dim
from pythonore.runtime.exceptions import EngineRunError
from pythonore.runtime.core import RunnerAdapter, SessionState, _ConsoleRunReporter, XVAEngine, XVASession
from pythonore.runtime.lgm import inputs as lgm_inputs
from pythonore.runtime.lgm import market as lgm_market
from pythonore.runtime.lgm.types import (
    _CurveBundle,
    _PricingContext,
    _PythonLgmInputs,
    _SharedFxSimulation,
    _TradeSpec,
)
from pythonore.runtime.lgm.products.fx import (
    convert_fx_forward_npv_to_reporting_ccy as _convert_fx_forward_npv_to_reporting_ccy,
    fx_carry_for_pair as _fx_carry_for_pair,
    fx_forward_closeout_paths as _fx_forward_closeout_paths,
    fx_vol_for_trade as _fx_vol_for_trade,
    price_fx_forward as _lgm_price_fx_forward,
    price_fx_forward_deterministic as _lgm_price_fx_forward_deterministic,
    spot_from_quotes as _spot_from_quotes,
    today_spot_from_quotes as _today_spot_from_quotes,
)
from pythonore.runtime.lgm.products.capfloor import price_trade_capfloor_paths as _lgm_price_trade_capfloor_paths
from pythonore.runtime.lgm.products.capfloor_market import (
    proxy_capfloor_fallback_reason as _proxy_capfloor_fallback_reason,
)
from pythonore.runtime.lgm.products.swaption import (
    price_swaption_premium_paths as _lgm_price_swaption_premium_paths,
    price_trade_swaption_paths as _lgm_price_trade_swaption_paths,
)
from pythonore.runtime.lgm.products.simple_rates import (
    price_trade_cashflow_paths as _lgm_price_trade_cashflow_paths,
    price_trade_fra_paths as _lgm_price_trade_fra_paths,
)
from pythonore.runtime.lgm.products.rate_coupons import (
    capped_floored_rate as _lgm_capped_floored_rate,
    digital_option_rate as _lgm_digital_option_rate,
    rate_leg_pricing_cache_key as _lgm_rate_leg_pricing_cache_key,
    torch_curve_from_handle as _lgm_torch_curve_from_handle,
)
from pythonore.runtime.swig import ORESwigAdapter
from pythonore.runtime.toy import DeterministicToyAdapter, _toy_trade_numbers
from pythonore.runtime.results import CubeAccessor, XVAResult, xva_total_from_metrics
from pythonore.repo_paths import find_engine_repo_root


# Keep the pre-split runtime import path working for callers that used this
# helper before the LGM trade parsing code moved into ``runtime.lgm.inputs``.
_build_irs_legs_from_trade = lgm_inputs._build_irs_legs_from_trade


def _normalize_forward_tenor_family(tenor: str) -> str:
    token = str(tenor or "").strip().upper()
    if token in {"", "0D", "1D", "ON", "O/N", "ESTR", "ESTER", "EONIA", "SOFR", "SONIA", "SARON", "TONAR"}:
        return "1D"
    return token


def _normalize_curve_lookup_key(name: str) -> str:
    token = str(name or "").strip().upper().replace("O/N", "ON")
    return token.replace("ESTER", "ESTR")


def _apply_cube_npv_overlay(
    npv_paths: np.ndarray,
    *,
    t0_index: int,
    pricing_t0_value: np.ndarray | float,
) -> np.ndarray:
    """Apply ORE's additive pricing-versus-simulation t0 correction to depth 0.

    ORE's OverlayNPVCube adds the correction to every date/sample in depth 0,
    not only to the t0 cell. Closeout marks at depth 1 are left unchanged.
    Callers keep standalone pricing values separately for the NPV report.
    """
    values = np.asarray(npv_paths, dtype=float)
    if values.ndim != 2:
        raise ValueError("NPV cube paths must have shape (dates, paths)")
    index = int(t0_index)
    if index < 0 or index >= values.shape[0]:
        raise ValueError(f"t0_index {index} is outside the NPV cube date dimension")
    pricing_value = np.asarray(pricing_t0_value, dtype=float)
    if pricing_value.ndim == 0:
        correction = float(pricing_value) - values[index]
    elif pricing_value.shape == (values.shape[1],):
        correction = pricing_value - values[index]
    else:
        raise ValueError(
            "pricing_t0_value must be scalar or have one value per NPV cube path"
        )
    values += correction[np.newaxis, :]
    return values


def _apply_cube_npv_overlay_to_depth_zero(
    default_npv_paths: np.ndarray,
    closeout_npv_paths: np.ndarray,
    *,
    t0_index: int,
    pricing_t0_value: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply ORE's cube overlay to depth 0 while preserving closeout depth 1."""
    closeout = np.asarray(closeout_npv_paths, dtype=float).copy()
    _apply_cube_npv_overlay(
        default_npv_paths,
        t0_index=t0_index,
        pricing_t0_value=pricing_t0_value,
    )
    return default_npv_paths, closeout


def _content_fingerprint(value: object) -> str:
    normalized = _fingerprint_normalize(value)
    blob = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _text_fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _forward_index_family(index_name: str, swap_index_forward_tenors: Mapping[str, str] | None = None) -> str:
    key = str(index_name or "").strip().upper()
    if key in {"USD-SIFMA", "USD-BMA", "USD-SIFMA-1W", "USD-SIFMA-7D", "USD-BMA-1W", "USD-BMA-7D"}:
        return "1D"
    mapped = str((swap_index_forward_tenors or {}).get(key, "")).strip().upper()
    if mapped:
        return _normalize_forward_tenor_family(mapped)
    tenor_match = re.search(r"(\d+[YMWD])$", key)
    if tenor_match is not None:
        return _normalize_forward_tenor_family(tenor_match.group(1).upper())
    if any(tag in key for tag in ("EONIA", "ESTR", "ESTER", "FEDFUNDS", "SOFR", "SONIA", "SARON", "TOIS", "TONAR")):
        return "1D"
    return ""


def _is_bma_sifma_index(index_name: str) -> bool:
    key = str(index_name or "").strip().upper()
    return bool(re.search(r"(^|-)SIFMA($|-)|(^|-)BMA($|-)", key))


def _default_index_for_ccy_tenor(ccy: str, tenor: str) -> str:
    base = _default_index_for_ccy(ccy).upper()
    tenor_key = str(tenor or "").strip().upper()
    if not tenor_key:
        return base
    return re.sub(r"(\d+[YMWD])$", tenor_key, base)


def _trade_curve_need_signature(
    trade_specs: Sequence[Any],
    swap_index_forward_tenors: Mapping[str, str],
) -> tuple[tuple[object, ...], tuple[tuple[str, str], ...]]:
    spec_sig: list[tuple[object, ...]] = []
    for spec in trade_specs:
        kind = str(getattr(spec, "kind", "")).upper()
        ccy = str(getattr(spec, "ccy", "")).upper()
        legs = getattr(spec, "legs", None)
        if kind == "IRS" and isinstance(legs, dict):
            spec_sig.append(
                (
                    kind,
                    ccy,
                    str(legs.get("float_index", "")).upper(),
                    str(legs.get("float_index_tenor", "")).upper(),
                )
            )
            continue
        sticky_state = getattr(spec, "sticky_state", None)
        if kind == "CAPFLOOR" and isinstance(sticky_state, dict):
            spec_sig.append((kind, ccy, str(sticky_state.get("index_name", "")).upper()))
            continue
        if kind == "RATESWAP" and isinstance(legs, dict):
            leg_sigs: list[tuple[str, str, str, str]] = []
            for leg in legs.get("rate_legs", []):
                leg_sigs.append(
                    (
                        str(leg.get("ccy", ccy)).upper(),
                        str(leg.get("index_name", "")).upper(),
                        str(leg.get("index_name_1", "")).upper(),
                        str(leg.get("index_name_2", "")).upper(),
                    )
                )
            spec_sig.append((kind, ccy, tuple(sorted(leg_sigs))))
    swap_sig = tuple(sorted((str(k).upper(), str(v).upper()) for k, v in swap_index_forward_tenors.items()))
    return tuple(spec_sig), swap_sig


@lru_cache(maxsize=256)
def _derive_curve_needs_from_signature(
    spec_sig: tuple[tuple[object, ...], ...],
    swap_sig: tuple[tuple[str, str], ...],
) -> tuple[tuple[tuple[str, tuple[str, ...]], ...], tuple[tuple[str, tuple[str, ...]], ...]]:
    swap_index_forward_tenors = {k: v for k, v in swap_sig}
    needed_tenors: Dict[str, set[str]] = {}
    needed_forward_names: Dict[str, set[str]] = {}
    for spec in spec_sig:
        kind = str(spec[0]).upper()
        ccy = str(spec[1]).upper()
        if kind == "IRS":
            index_name = str(spec[2]).upper()
            tenor = str(spec[3]).upper()
            if index_name:
                needed_forward_names.setdefault(ccy, set()).add(index_name)
            if tenor:
                needed_tenors.setdefault(ccy, set()).add(tenor)
        elif kind == "CAPFLOOR":
            index_name = str(spec[2]).upper()
            if index_name:
                needed_forward_names.setdefault(ccy, set()).add(index_name)
        elif kind == "RATESWAP":
            for leg_ccy, *index_names in spec[2]:
                curve_ccy = str(leg_ccy or ccy).upper()
                for index_name in index_names:
                    if not index_name:
                        continue
                    needed_forward_names.setdefault(curve_ccy, set()).add(index_name)
                    tenor = swap_index_forward_tenors.get(index_name, "")
                    if tenor:
                        needed_tenors.setdefault(curve_ccy, set()).add(str(tenor).upper())
    tenors_sig = tuple((ccy, tuple(sorted(tenors))) for ccy, tenors in sorted(needed_tenors.items()))
    names_sig = tuple((ccy, tuple(sorted(names))) for ccy, names in sorted(needed_forward_names.items()))
    return tenors_sig, names_sig


def _strict_missing_forward_curve_reasons(
    needed_forward_names: Mapping[str, set[str]],
    forward_curves_by_tenor: Mapping[str, Mapping[str, Callable[[float], float]]],
    forward_curves_by_name: Mapping[str, Callable[[float], float]],
    swap_index_forward_tenors: Mapping[str, str],
    bma_ratio_curves: Mapping[str, Sequence[Tuple[float, float]]],
) -> List[str]:
    missing: List[str] = []
    named_keys = {_normalize_curve_lookup_key(name) for name in forward_curves_by_name}
    for ccy, names in needed_forward_names.items():
        tenor_curves = {
            _normalize_forward_tenor_family(tenor)
            for tenor in forward_curves_by_tenor.get(str(ccy).upper(), {})
        }
        for raw_name in sorted(names):
            name = _normalize_curve_lookup_key(raw_name)
            lookup = name
            if lookup in {"USD-SIFMA-1W", "USD-SIFMA-7D"}:
                lookup = "USD-SIFMA"
            elif lookup in {"USD-BMA-1W", "USD-BMA-7D"}:
                lookup = "USD-BMA"
            if _is_bma_sifma_index(name) and not bma_ratio_curves.get(str(ccy).upper()):
                missing.append(f"missing_bma_ratio_curve:{name}")
                continue
            if lookup in named_keys:
                continue
            family = _forward_index_family(name, swap_index_forward_tenors)
            if "SOFR" in name:
                if f"{str(ccy).upper()}-SOFR" in named_keys or "1D" in tenor_curves or "0D" in tenor_curves:
                    continue
                missing.append(f"missing_forward_curve:{name}")
                continue
            mapped_tenor = _normalize_forward_tenor_family(swap_index_forward_tenors.get(name, ""))
            if mapped_tenor and mapped_tenor in tenor_curves:
                continue
            if family and family in tenor_curves:
                continue
            if _is_bma_sifma_index(name):
                missing.append(f"missing_bma_ratio_curve:{name}")
            else:
                missing.append(f"missing_forward_curve:{name}")
    return missing


def _index_name_matches_quote_token(token: str, index_name: str, ccy: str) -> bool:
    quote_token = _normalize_curve_lookup_key(token)
    exact_name = _normalize_curve_lookup_key(index_name)
    if not quote_token or not exact_name:
        return False
    if quote_token == exact_name:
        return True
    ccy_prefix = str(ccy or "").strip().upper() + "-"
    if exact_name.startswith(ccy_prefix) and quote_token == exact_name[len(ccy_prefix):]:
        return True
    if quote_token.startswith(ccy_prefix) and exact_name == quote_token[len(ccy_prefix):]:
        return True
    return False


def _filter_leg_arrays_by_mask(leg: Dict[str, object], mask: np.ndarray) -> Dict[str, object]:
    out = dict(leg)
    n = int(mask.size)
    for key, value in leg.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n:
            out[key] = value[mask].copy()
    return out


def _rate_leg_currencies(legs_payload: Dict[str, object] | None, fallback_ccy: str = "") -> tuple[str, ...]:
    if not isinstance(legs_payload, dict):
        return (str(fallback_ccy).upper(),) if fallback_ccy else ()
    values: list[str] = []
    for leg in legs_payload.get("rate_legs", []):
        ccy = str(leg.get("ccy", "")).strip().upper()
        if ccy and ccy not in values:
            values.append(ccy)
    if not values and fallback_ccy:
        values.append(str(fallback_ccy).upper())
    return tuple(values)


def _build_bma_proxy_curve(
    base_curve: Callable[[float], float],
    ratio_times: np.ndarray,
    ratio_vals: np.ndarray,
) -> Callable[[float], float]:
    times = np.asarray(ratio_times, dtype=float)
    ratios = np.asarray(ratio_vals, dtype=float)
    scalar_cache: Dict[float, float] = {}

    def curve(t: float) -> float:
        tt = float(t)
        cached = scalar_cache.get(tt)
        if cached is not None:
            return cached
        if times.size == 0:
            rr = 1.0
        elif times.size == 1:
            rr = float(ratios[0])
        else:
            rr = float(np.interp(tt, times, ratios, left=float(ratios[0]), right=float(ratios[-1])))
        rr = float(np.clip(rr, 0.01, 10.0))
        out = float(max(float(base_curve(tt)) ** rr, 1.0e-12))
        scalar_cache[tt] = out
        return out

    return curve


def _resolve_fx_pair_name(ccy1: str, ccy2: str, available_pairs: Sequence[str]) -> str | None:
    left = str(ccy1).upper()
    right = str(ccy2).upper()
    if not left or not right or left == right:
        return None
    direct = f"{left}/{right}"
    inverse = f"{right}/{left}"
    available = {str(pair).upper().replace("-", "/") for pair in available_pairs}
    if direct in available:
        return direct
    if inverse in available:
        return inverse
    return direct


def _add_derived_fx_cross_rates(
    sim: Dict[str, Any], requested_pairs: Iterable[str]
) -> Tuple[str, ...]:
    """Add cross FX paths implied by the simulated pair graph.

    ORE's CAM simulates currencies against its domestic currency. Products can
    still reference a cross such as GBP/USD, which is implied by GBP/EUR and
    USD/EUR. Constructing that cross from the shared paths preserves the joint
    FX/rates scenario; treating it as a deterministic forward loses its FX risk.
    """
    spots = sim.get("s")
    if not isinstance(spots, dict) or not spots:
        return tuple(str(pair).upper().replace("-", "/") for pair in requested_pairs)

    sample = np.asarray(next(iter(spots.values())), dtype=float)
    identity = np.ones_like(sample)
    graph: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    for raw_pair, raw_path in tuple(spots.items()):
        pair = str(raw_pair).upper().replace("-", "/")
        if "/" not in pair:
            if len(pair) != 6:
                continue
            pair = f"{pair[:3]}/{pair[3:]}"
        base, quote = pair.split("/", 1)
        path = np.asarray(raw_path, dtype=float)
        if path.shape != sample.shape or np.any(path <= 0.0):
            raise EngineRunError(f"Invalid simulated FX path for {pair}")
        graph.setdefault(base, []).append((quote, path))
        graph.setdefault(quote, []).append((base, 1.0 / path))

    missing: List[str] = []
    for raw_pair in requested_pairs:
        pair = str(raw_pair).upper().replace("-", "/")
        if "/" not in pair:
            if len(pair) != 6:
                missing.append(pair)
                continue
            pair = f"{pair[:3]}/{pair[3:]}"
        if pair in spots:
            continue
        base, quote = pair.split("/", 1)
        if base == quote:
            spots[pair] = identity.copy()
            sim.setdefault("log_s", {})[pair] = np.zeros_like(identity)
            continue

        frontier: List[Tuple[str, np.ndarray, frozenset[str]]] = [(base, identity, frozenset((base,)))]
        derived: np.ndarray | None = None
        while frontier and derived is None:
            currency, rate, visited = frontier.pop(0)
            for next_currency, edge_rate in graph.get(currency, ()):
                if next_currency in visited:
                    continue
                next_rate = rate * edge_rate
                if next_currency == quote:
                    derived = next_rate
                    break
                frontier.append((next_currency, next_rate, visited | frozenset((next_currency,))))
        if derived is None:
            missing.append(pair)
            continue
        spots[pair] = derived
        sim.setdefault("log_s", {})[pair] = np.log(derived)
    return tuple(missing)


def _piecewise_fx_sigma_from_atm_quotes(
    atm_quotes: Sequence[Tuple[float, float]], time_grid: Sequence[float]
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Match ATM total variance at configured CAM sigma bucket dates.

    The ORE calibration fits piecewise FX sigma parameters to ATM option prices.
    This input-only bootstrap uses the quoted ATM total variance as the target at
    each configured bucket date, then takes the non-negative bucket variance
    increments. It is a documented approximation to the option-helper fit.
    """
    points = sorted(
        (float(expiry), float(vol))
        for expiry, vol in atm_quotes
        if float(expiry) > 0.0 and float(vol) > 0.0
    )
    grid = tuple(float(time) for time in time_grid)
    if not points:
        raise ValueError("no positive ATM FX volatility quotes are available")
    if any(time <= 0.0 for time in grid) or any(
        right <= left for left, right in zip(grid, grid[1:])
    ):
        raise ValueError("FX sigma time grid must be strictly increasing and positive")
    if not grid:
        raise ValueError("configured FX sigma time grid is empty")

    quote_times = np.asarray([item[0] for item in points], dtype=float)
    quote_variances = np.asarray([item[0] * item[1] * item[1] for item in points], dtype=float)
    # Interpolate variance, not volatility. Extrapolate the final variance slope
    # so a configured long bucket remains consistent with the last quoted tenor.
    targets = np.interp(np.asarray(grid, dtype=float), quote_times, quote_variances)
    beyond = np.asarray(grid, dtype=float) > quote_times[-1]
    if np.any(beyond):
        if quote_times.size < 2:
            slope = quote_variances[-1] / quote_times[-1]
        else:
            slope = (quote_variances[-1] - quote_variances[-2]) / (
                quote_times[-1] - quote_times[-2]
            )
        targets[beyond] = quote_variances[-1] + slope * (np.asarray(grid)[beyond] - quote_times[-1])

    prior_times = np.asarray((0.0, *grid[:-1]), dtype=float)
    prior_variances = np.asarray((0.0, *targets[:-1]), dtype=float)
    increments = targets - prior_variances
    widths = np.asarray(grid, dtype=float) - prior_times
    if np.any(increments < -1.0e-12):
        raise ValueError("ATM FX total variance decreases across configured sigma buckets")
    bucket_sigmas = np.sqrt(np.maximum(increments, 0.0) / widths)
    if not bucket_sigmas.size:
        raise ValueError("FX sigma fit produced no buckets")
    return grid, tuple(float(value) for value in (*bucket_sigmas, bucket_sigmas[-1]))


def _calibrate_cclgm_fx_sigma_from_atm_quotes(
    atm_quotes: Sequence[Tuple[float, float]],
    expiry_times: Sequence[float],
    domestic_model: Any,
    foreign_model: Any,
    *,
    rho_dom_foreign: float,
    rho_dom_fx: float,
    rho_foreign_fx: float,
    initial_sigma: float = 0.1,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Bootstrap piecewise FX sigma against ATM quotes using ORE's LGM variance.

    ORE's FX option helper prices under the domestic and foreign LGM factors,
    so quoted Black variance is not equal to the integral of FX sigma squared.
    This solves the same effective Black variance bucket by bucket.
    """
    points = sorted((float(t), float(v)) for t, v in atm_quotes if t > 0.0 and v > 0.0)
    expiries = tuple(float(t) for t in expiry_times)
    if not points:
        raise ValueError("no positive ATM FX volatility quotes are available")
    if not expiries or any(t <= 0.0 for t in expiries) or any(
        b <= a for a, b in zip(expiries, expiries[1:])
    ):
        raise ValueError("FX calibration expiry times must be positive and increasing")
    qt = np.asarray([p[0] for p in points], dtype=float)
    qv = np.asarray([p[1] for p in points], dtype=float)
    target_total_variance = np.interp(np.asarray(expiries), qt, qt * qv**2)
    target_vols = np.sqrt(np.maximum(target_total_variance, 0.0) / np.asarray(expiries))
    # FxBsBuilder replaces the XML sigma time grid with option expiry times
    # (excluding the final expiry) for Bootstrap + Piecewise calibration.
    sigma_times = expiries[:-1]
    sigma_values = np.full(len(expiries), float(initial_sigma), dtype=float)
    gx, gw = np.polynomial.legendre.leggauss(16)

    def effective_variance(expiry: float, sigmas: np.ndarray) -> float:
        h0_t = float(domestic_model.H(expiry))
        hi_t = float(foreign_model.H(expiry))
        value = h0_t**2 * float(domestic_model.zeta(expiry))
        value += hi_t**2 * float(foreign_model.zeta(expiry))
        breaks = {0.0, expiry}
        for model in (domestic_model, foreign_model):
            breaks.update(float(t) for t in (*model.alpha_times, *model.kappa_times) if 0.0 < float(t) < expiry)
        breaks.update(t for t in sigma_times if 0.0 < t < expiry)
        grid = sorted(breaks)
        for left, right in zip(grid[:-1], grid[1:]):
            half = (right - left) * 0.5
            nodes = (right + left) * 0.5 + half * gx
            weights = half * gw
            sigma = float(sigmas[int(np.searchsorted(sigma_times, (left + right) * 0.5, side="right"))])
            a0 = np.asarray(domestic_model.alpha(nodes), dtype=float)
            ai = np.asarray(foreign_model.alpha(nodes), dtype=float)
            h0 = np.asarray(domestic_model.H(nodes), dtype=float)
            hi = np.asarray(foreign_model.H(nodes), dtype=float)
            # Direct transcription of AnalyticCcLgmFxOptionEngine::value().
            rate_terms = (
                -2.0 * h0_t * h0 * a0**2 + h0**2 * a0**2
                -2.0 * hi_t * hi * ai**2 + hi**2 * ai**2
                -2.0 * (h0_t * hi_t * a0 * ai * rho_dom_foreign
                        - h0_t * hi * ai * a0 * rho_dom_foreign
                        - hi_t * h0 * a0 * ai * rho_dom_foreign
                        + h0 * hi * a0 * ai * rho_dom_foreign)
            )
            fx_cross = 2.0 * sigma * (
                h0_t * a0 * rho_dom_fx - h0 * a0 * rho_dom_fx
                - hi_t * ai * rho_foreign_fx + hi * ai * rho_foreign_fx
            )
            value += float(np.sum(weights * (rate_terms + fx_cross + sigma**2)))
        return value

    for bucket, (expiry, market_vol) in enumerate(zip(expiries, target_vols)):
        target = float(expiry * market_vol**2)
        zero, one, two = (sigma_values.copy() for _ in range(3))
        zero[bucket], one[bucket], two[bucket] = 0.0, 1.0, 2.0
        v0, v1, v2 = (effective_variance(expiry, x) for x in (zero, one, two))
        quadratic = 0.5 * (v2 - 2.0 * v1 + v0)
        linear = v1 - v0 - quadratic
        discriminant = linear**2 - 4.0 * quadratic * (v0 - target)
        if quadratic <= 0.0 or discriminant < -1.0e-12:
            raise ValueError(
                f"no non-negative FX sigma solves {expiry:.8g}Y ATM calibration "
                f"(base variance={v0:.8g}, target={target:.8g})"
            )
        root = math.sqrt(max(discriminant, 0.0))
        candidates = [(-linear + root) / (2.0 * quadratic), (-linear - root) / (2.0 * quadratic)]
        candidates = [x for x in candidates if np.isfinite(x) and x >= 0.0]
        if not candidates:
            raise ValueError(f"no non-negative FX sigma solves {expiry:.8g}Y ATM calibration")
        sigma_values[bucket] = min(candidates, key=lambda x: abs(x - initial_sigma))
        if not math.isclose(effective_variance(expiry, sigma_values), target, rel_tol=2.0e-7, abs_tol=1.0e-10):
            raise ValueError(f"FX sigma calibration residual is too large at {expiry:.8g}Y")
    return sigma_times, tuple(float(x) for x in sigma_values)


class _SelectedSobolBrownianFactor:
    """Expose one component of ORE's multi-factor Sobol path to the 1F LGM simulator."""

    def __init__(self, generator: Any, factor_index: int, steps: int):
        self.generator = generator
        self.factor_index = int(factor_index)
        self.steps = int(steps)

    def next_sequence(self, size: int) -> np.ndarray:
        if int(size) != self.steps:
            raise ValueError(f"ORE Sobol factor view expects {self.steps} steps, got {int(size)}")
        path = np.asarray(self.generator.next_path(), dtype=float)
        if path.ndim != 2 or path.shape[0] != self.steps:
            raise ValueError("ORE Sobol generator returned an unexpected path shape")
        if self.factor_index < 0 or self.factor_index >= path.shape[1]:
            raise ValueError(
                f"ORE Sobol factor index {self.factor_index} is outside {path.shape[1]} factors"
            )
        return path[:, self.factor_index]


class PythonLgmAdapter:
    """Adapter that values supported trades using the Python LGM stack."""

    def __init__(self, fallback_to_swig: bool = False):
        self.fallback_to_swig = bool(fallback_to_swig)
        self._loaded = False
        self._lgm_mod = None
        self._irs_utils = None
        self._fx_utils = None
        self._inflation_mod = None
        self._ir_options_mod = None
        self._ore_snapshot_mod = None
        self._asof_cache: Dict[str, str] = {}
        self._fixings_cache: Dict[tuple[str, tuple[object, ...]], Dict[tuple[str, str], float]] = {}
        self._time_date_cache: Dict[tuple[str, float], str] = {}
        self._portfolio_root_cache: Dict[str, ET.Element] = {}
        self._ore_root_cache: Dict[str, ET.Element] = {}
        self._todaysmarket_root_cache: Dict[str, ET.Element] = {}
        self._simulation_root_cache: Dict[str, ET.Element] = {}
        self._simulation_tenor_cache: Dict[str, np.ndarray] = {}
        self._swap_index_forward_tenor_cache: Dict[str, Dict[str, str]] = {}
        self._fx_index_convention_cache: Dict[str, Dict[str, Dict[str, object]]] = {}
        self._generic_rate_swap_legs_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_capfloor_state_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_swaption_state_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_cashflow_state_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_fra_state_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_rate_swap_legs_xml_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_capfloor_state_xml_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_swaption_state_xml_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_cashflow_state_xml_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._generic_fra_state_xml_cache: Dict[tuple[object, ...], Optional[Dict[str, object]]] = {}
        self._irs_leg_cache: Dict[tuple[object, ...], Dict[str, np.ndarray]] = {}
        self._market_overlay_cache: Dict[tuple[object, ...], Dict[str, Any]] = {}
        self._market_overlay_scan_cache: Dict[tuple[object, ...], Dict[str, Any]] = {}
        self._capfloor_vol_cache: Dict[tuple[tuple[object, ...], str], Dict[str, Any]] = {}
        self._quote_dict_cache: Dict[tuple[object, ...], Tuple[Dict[str, object], ...]] = {}
        self._extract_inputs_cache: Dict[str, _PythonLgmInputs] = {}
        self._portfolio_classification_cache: Dict[
            tuple[object, ...],
            tuple[list["_TradeSpec"], list["Trade"], set[str]],
        ] = {}
        self._curve_fit_cache: Dict[tuple[object, ...], Optional[_CurveBundle]] = {}
        self._swap_pricing_backend_cache: Dict[tuple[str, bool], tuple[object, ...] | None] = {}
        self._last_irs_backend_error: str = ""
        self._par_swap_deterministic_cache: Dict[tuple[int, float, float, float, int], np.ndarray] = {}
        self._coupon_path_cache: Dict[tuple[object, ...], np.ndarray] = {}
        self._lgm_path_cache: Dict[tuple[object, ...], tuple[np.ndarray, Any | None]] = {}

    def _progress_enabled(self, snapshot: XVASnapshot) -> bool:
        raw = str(snapshot.config.params.get("python.progress", "Y")).strip().upper()
        return raw not in {"N", "NO", "FALSE", "0", "OFF"}

    def _build_reporter(self, snapshot: XVASnapshot) -> _ConsoleRunReporter:
        raw_bar = str(snapshot.config.params.get("python.progress_bar", "Y")).strip().upper()
        use_bar = raw_bar not in {"N", "NO", "FALSE", "0", "OFF"}
        interval_raw = snapshot.config.params.get("python.progress_log_interval", 25)
        try:
            checkpoint_interval = int(interval_raw)
        except Exception:
            checkpoint_interval = 25
        return _ConsoleRunReporter(
            enabled=self._progress_enabled(snapshot),
            use_bar=use_bar,
            checkpoint_interval=checkpoint_interval,
        )

    def _resolve_irs_pricing_backend(self, inputs: _PythonLgmInputs):
        self._last_irs_backend_error = ""
        irs_count = sum(1 for spec in inputs.trade_specs if spec.kind == "IRS")
        rate_swap_count = sum(1 for spec in inputs.trade_specs if spec.kind == "RateSwap")
        if irs_count == 0 and rate_swap_count == 0:
            return None
        requested_device = str(inputs.torch_device or "").strip().lower()
        if requested_device in {"numpy", "none", "off", "disabled", "disable"}:
            return None
        try:
            import torch
            from pythonore.compute.lgm_torch_xva import (
                TorchDiscountCurve,
                capfloor_npv_paths_torch,
                deflate_lgm_npv_paths_torch_batched,
                par_swap_rate_paths_torch,
                price_plain_rate_leg_paths_torch,
                swap_npv_paths_from_ore_legs_dual_curve_torch,
            )
        except Exception as exc:
            self._last_irs_backend_error = f"{type(exc).__name__}: {exc}"
            return None
        mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        device = requested_device
        if device in {"", "auto"}:
            device = "mps" if mps_available else "cpu"
        elif device not in {"cpu", "mps"}:
            device = "mps" if mps_available else "cpu"
        elif device == "mps" and not mps_available:
            device = "cpu"

        cache_key = (device, mps_available)
        cached = self._swap_pricing_backend_cache.get(cache_key)
        if cached is not None or cache_key in self._swap_pricing_backend_cache:
            return cached
        backend = (
            TorchDiscountCurve,
            swap_npv_paths_from_ore_legs_dual_curve_torch,
            deflate_lgm_npv_paths_torch_batched,
            device,
            price_plain_rate_leg_paths_torch,
            par_swap_rate_paths_torch,
            capfloor_npv_paths_torch,
        )
        self._swap_pricing_backend_cache[cache_key] = backend
        return backend

    def _supports_torch_rate_swap(self, spec: _TradeSpec) -> bool:
        return not self._torch_rate_swap_exclusion_reasons(spec)

    def _supports_torch_averaged_overnight_rate_leg(self, leg: Dict[str, object]) -> bool:
        if str(leg.get("kind", "")).upper() != "FLOATING":
            return False
        if not bool(leg.get("overnight_indexed", False)) or not bool(leg.get("is_averaged", False)):
            return False
        if leg.get("cap") is not None or leg.get("floor") is not None:
            return False
        if bool(leg.get("naked_option", False)) or bool(leg.get("local_cap_floor", False)):
            return False
        if bool(leg.get("apply_observation_shift", False)) or bool(leg.get("has_sub_periods", False)):
            return False
        if int(leg.get("lookback_days", 0) or 0) != 0:
            return False
        return True

    def _supports_torch_plain_overnight_rate_leg(self, leg: Dict[str, object]) -> bool:
        if str(leg.get("kind", "")).upper() != "FLOATING":
            return False
        if not bool(leg.get("overnight_indexed", False)) or bool(leg.get("is_averaged", False)):
            return False
        if leg.get("cap") is not None or leg.get("floor") is not None:
            return False
        if bool(leg.get("naked_option", False)) or bool(leg.get("local_cap_floor", False)):
            return False
        if bool(leg.get("apply_observation_shift", False)) or bool(leg.get("has_sub_periods", False)):
            return False
        if int(leg.get("lookback_days", 0) or 0) != 0:
            return False
        if int(leg.get("rate_cutoff", 0) or 0) != 0:
            return False
        return True

    def _torch_rate_swap_exclusion_reasons(self, spec: _TradeSpec) -> tuple[str, ...]:
        reasons: list[str] = []
        if spec.kind != "RateSwap" or not isinstance(spec.legs, dict):
            return ("not_rate_swap",)
        rate_legs = list(spec.legs.get("rate_legs", []))
        if not rate_legs:
            return ("no_rate_legs",)
        has_fx_reset = any(isinstance(leg.get("fx_reset"), dict) for leg in rate_legs)
        if has_fx_reset:
            reasons.append("fx_reset")
        floating_count = sum(str(leg.get("kind", "")).upper() == "FLOATING" for leg in rate_legs)
        fixed_count = sum(str(leg.get("kind", "")).upper() == "FIXED" for leg in rate_legs)
        multi_currency = len(_rate_leg_currencies(spec.legs, spec.ccy)) > 1
        supports_xccy_fixed_float = multi_currency and not has_fx_reset and fixed_count > 0 and floating_count <= 1
        basis_has_special_index = any(
            any(tag in str(leg.get("index_name", "")).upper() for tag in ("BMA", "SIFMA", "BASIS"))
            for leg in rate_legs
            if str(leg.get("kind", "")).upper() == "FLOATING"
        )
        supports_same_ccy_plain_basis = (
            not multi_currency
            and not has_fx_reset
            and floating_count > 1
            and fixed_count == 0
            and not basis_has_special_index
            and all(
                not bool(leg.get("overnight_indexed", False)) and not bool(leg.get("is_averaged", False))
                for leg in rate_legs
                if str(leg.get("kind", "")).upper() == "FLOATING"
            )
        )
        if multi_currency and not supports_xccy_fixed_float:
            reasons.append("multi_currency")
        if floating_count > 1 and fixed_count == 0 and not supports_same_ccy_plain_basis:
            reasons.append("floating_basis_swap")
        # The torch path supports plain vanilla fixed/floating coupons. We still
        # keep the generic builder for pure floating basis swaps, overnight-indexed
        # coupons, cap/floor features, naked-option legs, and other conventions
        # that need ORE's stripping, lookback, or rate-cutoff handling.
        for leg in rate_legs:
            kind = str(leg.get("kind", "")).upper()
            if kind not in {"FIXED", "FLOATING"}:
                reasons.append(f"unsupported_leg_kind:{kind or 'UNKNOWN'}")
            if kind != "FLOATING":
                continue
            schedule_rule = str(leg.get("schedule_rule", "FORWARD")).upper()
            index_name = str(leg.get("index_name", "")).upper()
            averaged_overnight_torch = self._supports_torch_averaged_overnight_rate_leg(leg)
            plain_overnight_torch = self._supports_torch_plain_overnight_rate_leg(leg)
            if bool(leg.get("overnight_indexed", False)) and not (averaged_overnight_torch or plain_overnight_torch):
                reasons.append("overnight_indexed")
            if bool(leg.get("is_averaged", False)) and not averaged_overnight_torch:
                reasons.append("averaged_coupon")
            if leg.get("cap") is not None:
                reasons.append("cap")
            if leg.get("floor") is not None:
                reasons.append("floor")
            if bool(leg.get("naked_option", False)):
                reasons.append("naked_option")
            if bool(leg.get("local_cap_floor", False)):
                reasons.append("local_cap_floor")
            if bool(leg.get("apply_observation_shift", False)):
                reasons.append("observation_shift")
            if bool(leg.get("has_sub_periods", False)):
                reasons.append("sub_periods")
            if int(leg.get("lookback_days", 0) or 0) != 0:
                reasons.append("lookback_days")
            if int(leg.get("rate_cutoff", 0) or 0) != 0 and not averaged_overnight_torch:
                reasons.append("rate_cutoff")
            if any(tag in index_name for tag in ("BMA", "SIFMA", "BASIS")) and schedule_rule != "FORWARD":
                reasons.append("non_forward_bma_sifma_basis")
        return tuple(dict.fromkeys(reasons))

    def _torch_curve_from_handle(
        self,
        curve_cache: Dict[tuple[str, str], object],
        torch_curve_ctor: object,
        torch_device: str,
        key: tuple[str, str],
        curve: Callable[[float], float],
        sample_times: np.ndarray,
    ):
        return _lgm_torch_curve_from_handle(curve_cache, torch_curve_ctor, torch_device, key, curve, sample_times)

    def _torch_capped_floored_rate(
        self,
        raw_rate: np.ndarray,
        cap: Optional[float] = None,
        floor: Optional[float] = None,
    ) -> np.ndarray:
        return _lgm_capped_floored_rate(raw_rate, cap=cap, floor=floor)

    def _torch_digital_option_rate(
        self,
        raw_rate: np.ndarray,
        strike: float,
        payoff: float,
        *,
        is_call: bool,
        long_short: float,
        fixed_mode: bool,
        atm_included: bool,
        capped_rate_fn: Optional[Callable[[float, float], np.ndarray]] = None,
    ) -> np.ndarray:
        return self._digital_option_rate(
            raw_rate,
            strike,
            payoff,
            is_call=is_call,
            long_short=long_short,
            fixed_mode=fixed_mode,
            atm_included=atm_included,
            capped_rate_fn=capped_rate_fn,
        )

    def _rate_leg_pricing_cache_key(self, ccy: str, leg: Dict[str, object]) -> tuple[object, ...]:
        return _lgm_rate_leg_pricing_cache_key(ccy, leg)

    def _rate_leg_coupon_paths_torch(
        self,
        model: Any,
        leg: Dict[str, object],
        ccy: str,
        inputs: _PythonLgmInputs,
        t: float,
        x_t: np.ndarray,
        *,
        torch_backend: tuple[object, ...],
        curve_cache: Dict[tuple[str, str], object],
        snapshot: XVASnapshot | None = None,
    ) -> np.ndarray:
        kind = str(leg.get("kind", "")).upper()
        torch_curve_ctor, _, _, torch_device, _, torch_par_swap = torch_backend
        start = np.asarray(leg.get("start_time", []), dtype=float)
        end = np.asarray(leg.get("end_time", []), dtype=float)
        pay = np.asarray(leg.get("pay_time", end), dtype=float)
        fixing = np.asarray(leg.get("fixing_time", start), dtype=float)
        quoted = np.asarray(leg.get("quoted_coupon", np.zeros(start.shape)), dtype=float)
        fixed_mask = np.asarray(leg.get("is_historically_fixed", np.zeros(start.shape, dtype=bool)), dtype=bool)
        spread = np.asarray(leg.get("spread", np.zeros(start.shape)), dtype=float)
        gearing = np.asarray(leg.get("gearing", np.ones(start.shape)), dtype=float)
        coupons = np.zeros((start.size, x_t.size), dtype=float)
        sample_base = np.concatenate((np.asarray([t], dtype=float), start, end, pay))
        for i in range(start.size):
            fixed_now = bool(fixed_mask[i] or fixing[i] <= t + 1.0e-12)
            if fixed_now:
                base = np.full(x_t.shape, quoted[i], dtype=float)
            elif kind == "CMS":
                index_name = str(leg.get("index_name", ""))
                curve = self._resolve_index_curve(inputs, ccy, index_name)
                tenor_match = re.search(r"(\d+[YMWD])$", index_name.upper())
                tenor_years = _parse_ore_tenor_to_years(tenor_match.group(1)) if tenor_match else 10.0
                ql_rate = None
                if t <= 1.0e-12:
                    ql_rate = self._static_ql_cms_rate(
                        inputs,
                        asof=inputs.asof,
                        ccy=ccy,
                        index_name=index_name,
                        start_time=float(start[i]),
                        end_time=float(end[i]),
                        pay_time=float(pay[i]),
                        fixing_days=int(leg.get("fixing_days", 2)),
                        day_counter_name=str(leg.get("day_counter", "A365")),
                        in_arrears=bool(leg.get("is_in_arrears", False)),
                    )
                if ql_rate is not None:
                    base = np.full(x_t.shape, ql_rate, dtype=float)
                else:
                    cms_horizon = max(float(np.max(sample_base)) if sample_base.size else 0.0, float(start[i]) + float(tenor_years))
                    cms_dense_grid = np.arange(0.0, cms_horizon + 0.2500001, 0.25, dtype=float)
                    cms_sample = np.unique(np.concatenate((sample_base, cms_dense_grid, np.asarray([cms_horizon], dtype=float))))
                    torch_curve = self._torch_curve_from_handle(
                        curve_cache,
                        torch_curve_ctor,
                        torch_device,
                        ("cms", index_name.upper()),
                        curve,
                        cms_sample,
                    )
                    base = torch_par_swap(
                        model,
                        torch_curve,
                        float(t),
                        x_t,
                        float(start[i]),
                        float(tenor_years),
                        return_numpy=True,
                    )
            elif kind in {"CMSSPREAD", "DIGITALCMSSPREAD"}:
                idx1 = str(leg.get("index_name_1", ""))
                idx2 = str(leg.get("index_name_2", ""))
                curve1 = self._resolve_index_curve(inputs, ccy, idx1)
                curve2 = self._resolve_index_curve(inputs, ccy, idx2)
                tenor1 = re.search(r"(\d+[YMWD])$", idx1.upper())
                tenor2 = re.search(r"(\d+[YMWD])$", idx2.upper())
                ql_rate1 = ql_rate2 = None
                if kind == "DIGITALCMSSPREAD" and t <= 1.0e-12:
                    ql_rate1 = self._static_ql_cms_rate(
                        inputs,
                        asof=inputs.asof,
                        ccy=ccy,
                        index_name=idx1,
                        start_time=float(start[i]),
                        end_time=float(end[i]),
                        pay_time=float(pay[i]),
                        fixing_days=int(leg.get("fixing_days", 2)),
                        day_counter_name=str(leg.get("day_counter", "A365")),
                        in_arrears=bool(leg.get("is_in_arrears", False)),
                    )
                    ql_rate2 = self._static_ql_cms_rate(
                        inputs,
                        asof=inputs.asof,
                        ccy=ccy,
                        index_name=idx2,
                        start_time=float(start[i]),
                        end_time=float(end[i]),
                        pay_time=float(pay[i]),
                        fixing_days=int(leg.get("fixing_days", 2)),
                        day_counter_name=str(leg.get("day_counter", "A365")),
                        in_arrears=bool(leg.get("is_in_arrears", False)),
                    )
                if ql_rate1 is None:
                    tenor_years_1 = float(_parse_ore_tenor_to_years(tenor1.group(1)) if tenor1 else 10.0)
                    cms_horizon_1 = max(float(np.max(sample_base)) if sample_base.size else 0.0, float(start[i]) + tenor_years_1)
                    cms_sample_1 = np.unique(
                        np.concatenate(
                            (
                                sample_base,
                                np.arange(0.0, cms_horizon_1 + 0.2500001, 0.25, dtype=float),
                                np.asarray([cms_horizon_1], dtype=float),
                            )
                        )
                    )
                    torch_curve1 = self._torch_curve_from_handle(
                        curve_cache,
                        torch_curve_ctor,
                        torch_device,
                        ("cms", idx1.upper()),
                        curve1,
                        cms_sample_1,
                    )
                    rate1 = torch_par_swap(
                        model,
                        torch_curve1,
                        float(t),
                        x_t,
                        float(start[i]),
                        tenor_years_1,
                        return_numpy=True,
                    )
                else:
                    rate1 = np.full(x_t.shape, ql_rate1, dtype=float)
                if ql_rate2 is None:
                    tenor_years_2 = float(_parse_ore_tenor_to_years(tenor2.group(1)) if tenor2 else 2.0)
                    cms_horizon_2 = max(float(np.max(sample_base)) if sample_base.size else 0.0, float(start[i]) + tenor_years_2)
                    cms_sample_2 = np.unique(
                        np.concatenate(
                            (
                                sample_base,
                                np.arange(0.0, cms_horizon_2 + 0.2500001, 0.25, dtype=float),
                                np.asarray([cms_horizon_2], dtype=float),
                            )
                        )
                    )
                    torch_curve2 = self._torch_curve_from_handle(
                        curve_cache,
                        torch_curve_ctor,
                        torch_device,
                        ("cms", idx2.upper()),
                        curve2,
                        cms_sample_2,
                    )
                    rate2 = torch_par_swap(
                        model,
                        torch_curve2,
                        float(t),
                        x_t,
                        float(start[i]),
                        tenor_years_2,
                        return_numpy=True,
                    )
                else:
                    rate2 = np.full(x_t.shape, ql_rate2, dtype=float)
                base = rate1 - rate2
            elif kind == "FLOATING":
                return self._rate_leg_coupon_paths(model, leg, ccy, inputs, t, x_t, snapshot=snapshot)
            else:
                base = np.zeros_like(x_t, dtype=float)

            raw_coupon = gearing[i] * base + spread[i]
            coupon = raw_coupon
            if kind == "FLOATING":
                cap = leg.get("cap")
                floor = leg.get("floor")
                if cap is not None or floor is not None:
                    coupon = self._capped_floored_rate(
                        raw_coupon,
                        cap=float(cap) if cap is not None else None,
                        floor=float(floor) if floor is not None else None,
                    )
            if kind == "CMSSPREAD":
                cap = leg.get("cap")
                floor = leg.get("floor")
                ql_rate = None
                if t <= 1.0e-12:
                    ql_rate = self._static_ql_cmsspread_rate(
                        inputs,
                        asof=inputs.asof,
                        ccy=ccy,
                        idx1=str(leg.get("index_name_1", "")),
                        idx2=str(leg.get("index_name_2", "")),
                        start_time=float(start[i]),
                        end_time=float(end[i]),
                        pay_time=float(pay[i]),
                        fixing_days=int(leg.get("fixing_days", 2)),
                        day_counter_name=str(leg.get("day_counter", "A365")),
                        in_arrears=bool(leg.get("is_in_arrears", False)),
                        gearing=float(gearing[i]),
                        spread=float(spread[i]),
                        cap=float(cap) if cap is not None else None,
                        floor=float(floor) if floor is not None else None,
                    )
                if ql_rate is not None:
                    coupon = np.full_like(raw_coupon, ql_rate, dtype=float)
                elif fixed_now:
                    coupon = self._torch_capped_floored_rate(
                        raw_coupon,
                        cap=float(cap) if cap is not None else None,
                        floor=float(floor) if floor is not None else None,
                    )
                else:
                    coupon = self._cmsspread_coupon_rate(
                        inputs,
                        ccy=ccy,
                        idx1=str(leg.get("index_name_1", "")),
                        idx2=str(leg.get("index_name_2", "")),
                        fixing_time=float(fixing[i]),
                        raw_coupon=raw_coupon,
                        cap=float(cap) if cap is not None else None,
                        floor=float(floor) if floor is not None else None,
                    )
            elif kind == "DIGITALCMSSPREAD":
                ql_raw = None
                ql_capped_rate_fn = None
                if not fixed_now and t <= 1.0e-12:
                    idx1 = str(leg.get("index_name_1", ""))
                    idx2 = str(leg.get("index_name_2", ""))
                    ql_raw = self._static_ql_cmsspread_rate(
                        inputs,
                        asof=inputs.asof,
                        ccy=ccy,
                        idx1=idx1,
                        idx2=idx2,
                        start_time=float(start[i]),
                        end_time=float(end[i]),
                        pay_time=float(pay[i]),
                        fixing_days=int(leg.get("fixing_days", 2)),
                        day_counter_name=str(leg.get("day_counter", "A365")),
                        in_arrears=bool(leg.get("is_in_arrears", False)),
                        gearing=float(gearing[i]),
                        spread=float(spread[i]),
                    )
                    ql_capped_rate_fn = lambda cap, floor, idx1_=idx1, idx2_=idx2: np.full_like(
                        raw_coupon,
                        self._static_ql_cmsspread_rate(
                            inputs,
                            asof=inputs.asof,
                            ccy=ccy,
                            idx1=idx1_,
                            idx2=idx2_,
                            start_time=float(start[i]),
                            end_time=float(end[i]),
                            pay_time=float(pay[i]),
                            fixing_days=int(leg.get("fixing_days", 2)),
                            day_counter_name=str(leg.get("day_counter", "A365")),
                            in_arrears=bool(leg.get("is_in_arrears", False)),
                            gearing=float(gearing[i]),
                            spread=float(spread[i]),
                            cap=None if math.isnan(cap) else float(cap),
                            floor=None if math.isnan(floor) else float(floor),
                        ),
                        dtype=float,
                    )
                if bool(leg.get("naked_option", False)):
                    coupon = np.zeros_like(raw_coupon, dtype=float)
                elif ql_raw is not None:
                    coupon = np.full_like(raw_coupon, ql_raw, dtype=float)
                capped_rate_fn = ql_capped_rate_fn
                if capped_rate_fn is None and not fixed_now:
                    idx1 = str(leg.get("index_name_1", ""))
                    idx2 = str(leg.get("index_name_2", ""))
                    fixing_time = float(fixing[i])
                    capped_rate_fn = lambda cap, floor, raw=raw_coupon, ccy_=ccy, idx1_=idx1, idx2_=idx2, ft=fixing_time: self._cmsspread_coupon_rate(
                        inputs,
                        ccy=ccy_,
                        idx1=idx1_,
                        idx2=idx2_,
                        fixing_time=ft,
                        raw_coupon=raw,
                        cap=None if math.isnan(cap) else float(cap),
                        floor=None if math.isnan(floor) else float(floor),
                    )
                coupon = coupon + self._torch_digital_option_rate(
                    raw_coupon,
                    float(leg.get("call_strike", float("nan"))),
                    float(leg.get("call_payoff", float("nan"))),
                    is_call=True,
                    long_short=float(leg.get("call_position", 1.0)),
                    fixed_mode=fixed_now,
                    atm_included=bool(leg.get("is_call_atm_included", False)),
                    capped_rate_fn=capped_rate_fn,
                )
                coupon = coupon + self._torch_digital_option_rate(
                    raw_coupon,
                    float(leg.get("put_strike", float("nan"))),
                    float(leg.get("put_payoff", float("nan"))),
                    is_call=False,
                    long_short=float(leg.get("put_position", 1.0)),
                    fixed_mode=fixed_now,
                    atm_included=bool(leg.get("is_put_atm_included", False)),
                    capped_rate_fn=capped_rate_fn,
                )
            coupons[i, :] = coupon
        return coupons

    def classify_portfolio_support(self, snapshot: XVASnapshot) -> Dict[str, Any]:
        """Classify a portfolio into Python-native and SWIG-only buckets."""
        self._ensure_py_lgm_imports()
        mapped = map_snapshot(snapshot)
        trade_specs, unsupported, _ = self._classify_portfolio_trades(snapshot, mapped)
        native_trade_ids = [spec.trade.trade_id for spec in trade_specs]
        native_trade_types = sorted({spec.trade.trade_type for spec in trade_specs})
        swig_trade_ids = [trade.trade_id for trade in unsupported]
        swig_trade_types = sorted({trade.trade_type for trade in unsupported})
        return {
            "mode": "hybrid" if self.fallback_to_swig else "native_only",
            "native_only": not self.fallback_to_swig,
            "python_supported": len(unsupported) == 0,
            "native_trade_ids": native_trade_ids,
            "native_trade_types": native_trade_types,
            "requires_swig_trade_ids": swig_trade_ids,
            "requires_swig_trade_types": swig_trade_types,
            "native_trade_count": len(native_trade_ids),
            "requires_swig_trade_count": len(swig_trade_ids),
            "requires_swig_reasons": {
                trade.trade_id: self._unsupported_trade_reason(trade, snapshot, mapped.xml_buffers)
                for trade in unsupported
            },
        }

    def _unsupported_trade_reason(
        self, trade: Trade, snapshot: XVASnapshot, xml_buffers: Mapping[str, str]
    ) -> str:
        product = trade.product
        if isinstance(product, GenericProduct) and str(product.payload.get("trade_type", "")).strip() == "CapFloor":
            state = self._build_generic_capfloor_state(trade, snapshot)
            if state:
                reason = _proxy_capfloor_fallback_reason(
                    str(xml_buffers.get("curveconfig.xml", "")), str(state.get("index_name", ""))
                )
                if reason:
                    return reason
        return "unsupported product type or structure"

    def run(self, snapshot: XVASnapshot, mapped: MappedInputs, run_id: str) -> XVAResult:
        """Execute the Python-LGM XVA computation pipeline.

        Simulates LGM state paths, prices each supported trade (IRS and
        FXForward), optionally falls back to the ORE SWIG adapter for
        unsupported trade types, then assembles and returns an
        :class:`XVAResult` with per-metric XVA figures and exposure cubes.
        """
        dim_mode = _active_dim_mode(snapshot)
        supported_python_dim_models = {
            "DynamicIM",
            "SimmAnalytic",
            "DeltaVaR",
            "DeltaGammaNormalVaR",
            "DeltaGammaVaR",
        }
        if dim_mode is not None and dim_mode not in supported_python_dim_models:
            raise EngineRunError(
                f"DIM mode '{dim_mode}' is not supported by the Python DIM port. "
                "Supported Python DIM models are DynamicIM, SimmAnalytic, DeltaVaR, DeltaGammaNormalVaR, DeltaGammaVaR."
            )
        if dim_mode in supported_python_dim_models and snapshot.config.params.get("python.dim_feeder") is None:
            raise EngineRunError(
                f"DIM mode '{dim_mode}' requires snapshot.config.params['python.dim_feeder'] for the Python DIM port."
            )
        self._ensure_py_lgm_imports()
        self._par_swap_deterministic_cache.clear()
        self._coupon_path_cache.clear()
        reporter = self._build_reporter(snapshot)
        reporter.log(
            f"run {run_id}: start mode={'hybrid' if self.fallback_to_swig else 'native_only'} "
            f"trades={len(snapshot.portfolio.trades)} paths={int(snapshot.config.num_paths)} "
            f"analytics={','.join(snapshot.config.analytics)}"
        )
        reporter.log("extracting runtime inputs")
        inputs = self._extract_inputs(snapshot, mapped)
        reporter.log(
            "inputs ready: "
            f"grid={inputs.times.size} valuation_grid={inputs.valuation_times.size} "
            f"obs={inputs.observation_times.size} native_specs={len(inputs.trade_specs)} unsupported={len(inputs.unsupported)}"
        )

        n_times = int(inputs.times.size)
        n_paths = int(snapshot.config.num_paths)
        amc_lsmc_enabled = str(snapshot.config.params.get("python.amc_lsmc", "N")).strip().upper() in {
            "Y",
            "YES",
            "TRUE",
            "1",
        }
        amc_lsmc_train_fraction = 0.25
        if amc_lsmc_enabled:
            try:
                amc_lsmc_train_fraction = float(
                    snapshot.config.params.get("python.amc_lsmc_train_fraction", 0.25)
                )
            except (TypeError, ValueError) as exc:
                raise EngineRunError(f"Invalid Python AMC LSMC training fraction: {exc}") from exc
            if not np.isfinite(amc_lsmc_train_fraction) or not 0.0 < amc_lsmc_train_fraction < 1.0:
                raise EngineRunError("python.amc_lsmc_train_fraction must be between 0 and 1")
            if n_paths < 4:
                raise EngineRunError("Python AMC LSMC requires at least four total paths")
        npv_by_trade: Dict[str, np.ndarray] = {}
        fallback_trades: List[Trade] = []
        unsupported: List[Trade] = list(inputs.unsupported)
        native_trade_specs = list(inputs.trade_specs)
        if self.fallback_to_swig and unsupported:
            fallback_netting_sets = {trade.netting_set for trade in unsupported}
            fallback_trade_ids = {trade.trade_id for trade in unsupported}
            routed_specs = [
                spec
                for spec in inputs.trade_specs
                if spec.trade.netting_set in fallback_netting_sets
            ]
            unsupported.extend(
                spec.trade for spec in routed_specs if spec.trade.trade_id not in fallback_trade_ids
            )
            native_trade_specs = [
                spec
                for spec in inputs.trade_specs
                if spec.trade.netting_set not in fallback_netting_sets
            ]
        fallback_trade_ids_at_start = {trade.trade_id for trade in unsupported}
        reporter.log(
            "support classification: "
            f"native={len(native_trade_specs)} "
            f"requires_swig={len(unsupported)}"
        )
        irs_backend = self._resolve_irs_pricing_backend(inputs)
        if irs_backend is None:
            reporter.log("irs pricing backend: numpy")
        else:
            reporter.log(f"irs pricing backend: torch ({irs_backend[3]})")

        # Single-currency LGM model for IRS path simulation.
        model = self._lgm_mod.LGM1F(
            self._lgm_mod.LGMParams(
                alpha_times=tuple(float(x) for x in inputs.lgm_params["alpha_times"]),
                alpha_values=tuple(float(x) for x in inputs.lgm_params["alpha_values"]),
                kappa_times=tuple(float(x) for x in inputs.lgm_params["kappa_times"]),
                kappa_values=tuple(float(x) for x in inputs.lgm_params["kappa_values"]),
                shift=float(inputs.lgm_params["shift"]),
                scaling=float(inputs.lgm_params["scaling"]),
            )
        )
        rng_mode = self._python_lgm_rng_mode(snapshot)
        reporter.log("simulating LGM state paths")
        x_paths_all, shared_fx_sim_all = self._simulate_lgm_paths_cached(
            snapshot, inputs, model, n_paths, rng_mode
        )
        reporter.log(f"simulation complete: x_paths_shape={tuple(x_paths_all.shape)}")
        if amc_lsmc_enabled:
            partition_rng = np.random.default_rng(int(inputs.seed) + 104729)
            path_order = partition_rng.permutation(n_paths)
            training_path_count = min(
                max(int(round(n_paths * amc_lsmc_train_fraction)), 2),
                n_paths - 2,
            )
            training_path_indices = path_order[:training_path_count]
            valuation_path_indices = path_order[training_path_count:]
            x_paths = x_paths_all[:, training_path_indices]
            shared_fx_sim = self._subset_shared_fx_simulation(
                shared_fx_sim_all, training_path_indices
            )
            x_paths_valuation = x_paths_all[:, valuation_path_indices]
            shared_fx_sim_valuation = self._subset_shared_fx_simulation(
                shared_fx_sim_all, valuation_path_indices
            )
            reporter.log(
                "portfolio AMC LSMC path split: "
                f"training={training_path_count} valuation={valuation_path_indices.size} "
                f"fraction={amc_lsmc_train_fraction:.3f}"
            )
        else:
            x_paths = x_paths_all
            shared_fx_sim = shared_fx_sim_all
            x_paths_valuation = x_paths_all
            shared_fx_sim_valuation = shared_fx_sim_all
            training_path_count = n_paths
            valuation_path_indices = np.arange(n_paths, dtype=np.int64)
        valuation_idx, obs_idx, obs_closeout_idx, obs_dates = self._validated_grid_indices(inputs)
        df_base = inputs.discount_curves[snapshot.config.base_currency.upper()]
        obs_df_vec = np.asarray([df_base(float(t)) for t in inputs.times], dtype=float)[obs_idx]
        base_numeraire_paths: np.ndarray | None = None
        pfe_quantile = _pfe_quantile(snapshot)
        use_flow_amounts_t0 = str(snapshot.config.params.get("python.use_ore_flow_amounts_t0", "N")).strip().upper() in {"Y", "YES", "TRUE", "1"}
        cube_npv_overlay = str(snapshot.config.params.get("python.cube_npv_overlay", "N")).strip().upper() in {"Y", "YES", "TRUE", "1"}
        store_npv_cube_paths = str(snapshot.config.params.get("python.store_npv_cube_paths", "N")).strip().upper() in {"Y", "YES", "TRUE", "1"}
        pv_total_native = 0.0
        pricing_npv_by_trade: Dict[str, float] = {}
        ns_valuation_paths: Dict[str, np.ndarray] = {}
        ns_closeout_paths: Dict[str, np.ndarray] = {}
        ns_collateral_input_paths: Dict[str, np.ndarray] = {}
        xva_deflated_by_ns: Dict[str, bool] = {}
        npv_cube_payload: Dict[str, Dict[str, object]] = {}
        exposure_profiles_by_trade: Dict[str, Dict[str, object]] = {}
        trade_default_npv_paths: Dict[str, np.ndarray] = {}
        trade_allocation_default_npv_paths: Dict[str, np.ndarray] = {}
        trade_closeout_npv_paths: Dict[str, np.ndarray] = {}
        reporter.start("native pricing", len(native_trade_specs))
        irs_curve_cache: Dict[tuple[str, str], Dict[str, object]] = {}
        torch_curve_cache: Dict[tuple[str, str], object] = {}
        torch_rate_leg_value_cache: Dict[tuple[object, ...], np.ndarray] = {}
        capfloor_value_cache: Dict[tuple[object, ...], np.ndarray] = {}
        swaption_value_cache: Dict[tuple[object, ...], np.ndarray] = {}
        trade_value_cache: Dict[tuple[object, ...], tuple[np.ndarray | None, bool]] = {}
        pricing_ctx = _PricingContext(
            snapshot=snapshot,
            inputs=inputs,
            model=model,
            x_paths=x_paths,
            irs_backend=irs_backend,
            shared_fx_sim=shared_fx_sim,
            n_times=n_times,
            n_paths=int(x_paths.shape[1]),
            torch_curve_cache=torch_curve_cache,
            torch_rate_leg_value_cache=torch_rate_leg_value_cache,
            capfloor_value_cache=capfloor_value_cache,
            swaption_value_cache=swaption_value_cache,
            trade_value_cache=trade_value_cache,
            irs_curve_cache=irs_curve_cache,
        )

        for trade_idx, spec in enumerate(native_trade_specs, start=1):
            vals, xva_deflated = self._price_trade_paths(spec, pricing_ctx)
            if vals is None:
                unsupported.append(spec.trade)
                continue
            standalone_t0_value: Any | None = None
            standalone_t0_npv: float | None = None
            if spec.kind == "IRS":
                standalone_t0_value = self._deterministic_irs_t0_value(spec, pricing_ctx)
                if standalone_t0_value is not None:
                    standalone_t0_npv = float(
                        np.mean(np.asarray(standalone_t0_value, dtype=float))
                    )
                if standalone_t0_value is not None and cube_npv_overlay:
                    # ORE's OverlayNPVCube adjusts default NPV (depth 0) at all
                    # dates. Closeout NPV (depth 1) remains the raw simulation
                    # value, so preserve it before applying the correction.
                    vals, closeout_npv_paths = _apply_cube_npv_overlay_to_depth_zero(
                        vals,
                        vals[obs_closeout_idx, :],
                        t0_index=int(valuation_idx[0]),
                        pricing_t0_value=np.asarray(standalone_t0_value, dtype=float),
                    )
                else:
                    closeout_npv_paths = vals[obs_closeout_idx, :]
            else:
                closeout_npv_paths = vals[obs_closeout_idx, :]
            pricing_npv_by_trade[spec.trade.trade_id] = (
                float(standalone_t0_npv)
                if standalone_t0_npv is not None
                else float(np.mean(vals[valuation_idx[0], :]))
            )
            if use_flow_amounts_t0 and spec.kind == "RateSwap":
                anchored = _load_ore_t0_npv_for_reporting_ccy(
                    snapshot,
                    trade_id=spec.trade.trade_id,
                    report_ccy=inputs.model_ccy,
                )
                if anchored is not None:
                    vals[valuation_idx[0], :] = anchored

            self._fail_on_trade_nan(spec, vals)
            npv_by_trade[spec.trade.trade_id] = vals
            if spec.kind == "RateSwap":
                reporter.log(
                    f"rateSwap trade {spec.trade.trade_id}: backend={pricing_ctx.last_trade_backend}"
                    + (f" detail={pricing_ctx.last_trade_backend_detail}" if pricing_ctx.last_trade_backend_detail else "")
                )
            capfloor_pv_accounted = False
            if spec.kind == "CapFloor" and spec.sticky_state is not None:
                reporter.log(
                    f"capfloor trade {spec.trade.trade_id}: backend={pricing_ctx.last_trade_backend}"
                    + (f" detail={pricing_ctx.last_trade_backend_detail}" if pricing_ctx.last_trade_backend_detail else "")
                )
                if "t0-market-capfloor-anchor" in str(pricing_ctx.last_trade_backend_detail or ""):
                    pv_total_native += float(np.mean(vals[valuation_idx[0], :]))
                    capfloor_pv_accounted = True
                else:
                    definition = spec.sticky_state.get("definition")
                    definitions = list(spec.sticky_state.get("definitions") or ([definition] if definition is not None else []))
                    index_name = str(spec.sticky_state.get("index_name", ""))
                    if definitions:
                        p_disc = inputs.discount_curves[spec.ccy]
                        p_fwd = self._resolve_index_curve(inputs, spec.ccy, index_name)
                        capfloor_model = self._model_for_currency(pricing_ctx, spec.ccy)
                        capfloor_paths = self._paths_for_currency(pricing_ctx, spec.ccy)
                        capfloor_t0 = float(inputs.times[valuation_idx[0]])
                        realized_forward = None
                        capfloor_pv = np.zeros((capfloor_paths.shape[1],), dtype=float)
                        fixings = self._fixings_lookup(snapshot)
                        for definition in definitions:
                            realized_forward = None
                            if fixings and getattr(definition, "fixing_date", None) is not None:
                                pay = np.asarray(definition.pay_time, dtype=float)
                                live = pay >= capfloor_t0 - 1.0e-12
                                if np.any(live):
                                    fix_dates = np.asarray(definition.fixing_date, dtype=object)[live]
                                    realized_forward = np.zeros((int(np.sum(live)), capfloor_paths.shape[1]), dtype=float)
                                    for k_local, fix_date in enumerate(fix_dates):
                                        fixing_key = (index_name.upper(), str(fix_date))
                                        if fixing_key in fixings:
                                            realized_forward[k_local, :] = float(fixings[fixing_key])
                            capfloor_pv += self._ir_options_mod.capfloor_npv(
                                capfloor_model,
                                p_disc,
                                p_fwd,
                                definition,
                                capfloor_t0,
                                capfloor_paths[valuation_idx[0], :],
                                realized_forward=realized_forward,
                            )
                        pv_total_native += float(np.mean(capfloor_pv))
                        capfloor_pv_accounted = True
            if not capfloor_pv_accounted:
                if (
                    use_flow_amounts_t0
                    and spec.kind == "IRS"
                    and spec.legs is not None
                    and spec.ccy.upper() == inputs.model_ccy.upper()
                ):
                    p_disc = inputs.discount_curves[spec.ccy]
                    anchored = _price_irs_t0_from_flow_amounts(spec.legs, p_disc)
                    pv_total_native += anchored if anchored is not None else float(np.mean(vals[valuation_idx[0], :]))
                elif standalone_t0_npv is not None:
                    pv_total_native += float(standalone_t0_npv)
                else:
                    pv_total_native += float(np.mean(vals[valuation_idx[0], :]))

            if xva_deflated:
                if spec.kind == "IRS" and irs_backend is not None and not bool((spec.legs or {}).get("float_is_averaged", False)):
                    _, _, torch_deflator, _, _, _, _ = irs_backend
                    curve_key = (
                        spec.ccy,
                        str(
                            (spec.legs or {}).get(
                                "float_index",
                                spec.trade.additional_fields.get("index", _default_index_for_ccy(spec.ccy)),
                            )
                        ),
                    )
                    curve_state = irs_curve_cache.get(curve_key)
                    if curve_state is None:
                        vals_xva = self._irs_utils.deflate_lgm_npv_paths(
                            model=model,
                            p0_disc=df_base,
                            times=inputs.times,
                            x_paths=x_paths,
                            npv_paths=vals,
                        )
                    else:
                        vals_xva = torch_deflator(
                            model=model,
                            disc_curve=curve_state["disc_curve"],
                            times=inputs.times,
                            x_paths=x_paths,
                            npv_paths=vals,
                            return_numpy=True,
                        )
                else:
                    vals_xva = self._irs_utils.deflate_lgm_npv_paths(
                        model=model,
                        p0_disc=df_base,
                        times=inputs.times,
                        x_paths=x_paths,
                        npv_paths=vals,
                    )
            else:
                # All native trade NPVs are in the reporting currency at this
                # point. Convert each one to the same base-currency LGM
                # numeraire before netting, so a mixed product set cannot
                # switch discounting conventions based on its membership.
                if base_numeraire_paths is None:
                    base_numeraire_paths = np.stack(
                        [
                            np.asarray(
                                model.numeraire_lgm(float(t), x_paths[i, :], df_base),
                                dtype=float,
                            )
                            for i, t in enumerate(inputs.times)
                        ],
                        axis=0,
                    )
                vals_xva = vals / base_numeraire_paths
            vals_xva_val = vals_xva[obs_idx, :]
            if base_numeraire_paths is None:
                base_numeraire_paths = np.stack(
                    [
                        np.asarray(
                            model.numeraire_lgm(float(t), x_paths[i, :], df_base), dtype=float
                        )
                        for i, t in enumerate(inputs.times)
                    ],
                    axis=0,
                )
            sticky_closeout_npv_xva = None
            if inputs.mpor.enabled and bool(inputs.mpor.sticky):
                sticky_x = np.asarray(pricing_ctx.x_paths, dtype=float).copy()
                sticky_x[obs_idx, :] = pricing_ctx.x_paths[obs_closeout_idx, :]
                sticky_times = np.asarray(inputs.times, dtype=float).copy()
                sticky_times[obs_idx] = np.asarray(inputs.times, dtype=float)[obs_closeout_idx]
                sticky_inputs = replace(
                    inputs,
                    times=sticky_times,
                    curve_reference_times=np.asarray(inputs.times, dtype=float).copy(),
                )
                sticky_sim = pricing_ctx.shared_fx_sim
                if sticky_sim is not None:
                    sim = dict(sticky_sim.sim)
                    for section in ("x", "s", "log_s"):
                        states = sim.get(section)
                        if not isinstance(states, Mapping):
                            continue
                        shifted: dict[str, np.ndarray] = {}
                        for key, values in states.items():
                            array = np.asarray(values, dtype=float).copy()
                            if array.ndim == 2 and obs_idx.size == obs_closeout_idx.size:
                                array[obs_idx, :] = np.asarray(values, dtype=float)[obs_closeout_idx, :]
                            shifted[str(key)] = array
                        sim[section] = shifted
                    sticky_sim = _SharedFxSimulation(
                        hybrid=sticky_sim.hybrid, sim=sim, pair_keys=sticky_sim.pair_keys
                    )
                sticky_ctx = replace(
                    pricing_ctx,
                    inputs=sticky_inputs,
                    x_paths=sticky_x,
                    shared_fx_sim=sticky_sim,
                    torch_curve_cache={},
                    torch_rate_leg_value_cache={},
                    capfloor_value_cache={},
                    swaption_value_cache={},
                    trade_value_cache={},
                    irs_curve_cache={},
                )
                sticky_values, _ = self._price_trade_paths(spec, sticky_ctx)
                if sticky_values is not None:
                    sticky_closeout_npv_xva = normalize_ore_closeout_paths(
                        sticky_values[obs_idx, :], base_numeraire_paths[obs_idx, :]
                    )
            if spec.kind == "FXForward":
                closeout_npv_raw = self._fx_forward_closeout_paths(
                    spec.trade,
                    vals,
                    inputs.times,
                    inputs.observation_times,
                    inputs.observation_closeout_times,
                )
            else:
                closeout_npv_raw = closeout_npv_paths
            # ORE CubeInterpretation::getCloseOutNpv divides the closeout-date
            # cube mark by the numeraire at the valuation/default date.
            vals_xva_obs = normalize_ore_closeout_paths(
                closeout_npv_raw, base_numeraire_paths[obs_idx, :]
            )
            if sticky_closeout_npv_xva is not None:
                vals_xva_obs = sticky_closeout_npv_xva
            self._fail_on_trade_nan(spec, vals_xva_obs)
            trade_default_npv_paths[spec.trade.trade_id] = vals_xva_val
            # ORE Marginal allocation uses CubeInterpretation::getDefaultNpv,
            # which reads the raw default-date cube depth. Keep that measure
            # separate from the numeraire-deflated paths used for XVA profiles.
            trade_allocation_default_npv_paths[spec.trade.trade_id] = vals[obs_idx, :]
            trade_closeout_npv_paths[spec.trade.trade_id] = vals_xva_obs
            profile = build_ore_exposure_profile_from_paths(
                spec.trade.trade_id,
                obs_dates,
                inputs.observation_times.tolist(),
                vals_xva_val,
                vals_xva_obs,
                discount_factors=obs_df_vec.tolist(),
                closeout_times=inputs.observation_closeout_times.tolist(),
                pfe_quantile=pfe_quantile,
                asof_date=inputs.asof,
            )
            exposure_profiles_by_trade[spec.trade.trade_id] = profile
            cube_payload = {
                "times": inputs.valuation_times.tolist(),
                "npv_mean": np.mean(vals[valuation_idx, :], axis=1).tolist(),
                "npv_xva_mean": np.mean(vals_xva[valuation_idx, :], axis=1).tolist(),
                "closeout_times": inputs.observation_closeout_times.tolist(),
                "closeout_npv_mean": np.mean(closeout_npv_paths, axis=1).tolist(),
                "valuation_epe": np.mean(np.maximum(vals_xva_val, 0.0), axis=1).tolist(),
                "valuation_ene": np.mean(np.maximum(-vals_xva_val, 0.0), axis=1).tolist(),
                "closeout_epe": np.mean(np.maximum(vals_xva_obs, 0.0), axis=1).tolist(),
                "closeout_ene": np.mean(np.maximum(-vals_xva_obs, 0.0), axis=1).tolist(),
                "pfe": ore_pfe_quantile(vals_xva_obs, pfe_quantile).tolist(),
                "basel_ee": profile["basel_ee"],
                "basel_eee": profile["basel_eee"],
                "time_weighted_basel_epe": profile["time_weighted_basel_epe"],
                "time_weighted_basel_eepe": profile["time_weighted_basel_eepe"],
            }
            if store_npv_cube_paths:
                cube_payload["npv_paths"] = vals[valuation_idx, :].tolist()
                cube_payload["npv_xva_paths"] = vals_xva[valuation_idx, :].tolist()
                cube_payload["closeout_npv_paths"] = closeout_npv_paths.tolist()
                cube_payload["closeout_npv_xva_paths"] = vals_xva_obs.tolist()
                cube_payload["dates"] = obs_dates
                cube_payload["closeout_dates"] = obs_dates
                # Diagnostic candidate for ORE StickyDate MPOR: value at the
                # observation time using the state/FX realization at closeout.
                # ORE's AMC engine passes distinct pathIdx and timeIdx vectors.
                # Keep this opt-in so ordinary runs do not pay for a second
                # trade valuation.
                if sticky_closeout_npv_xva is not None:
                    cube_payload["sticky_closeout_npv_paths"] = sticky_closeout_npv_xva.tolist()
            npv_cube_payload[spec.trade.trade_id] = cube_payload
            ns = spec.trade.netting_set
            ns_valuation_paths[ns] = ns_valuation_paths.get(ns, np.zeros_like(vals_xva_val)) + vals_xva_val
            ns_closeout_paths[ns] = ns_closeout_paths.get(ns, np.zeros_like(vals_xva_obs)) + vals_xva_obs
            ns_collateral_input_paths[ns] = ns_collateral_input_paths.get(
                ns, np.zeros_like(vals_xva_val)
            ) + vals_xva_val
            # Every path added to this netting set is now in the common base
            # numeraire, including products that do not have a product-specific
            # deflator.
            xva_deflated_by_ns[ns] = True
            reporter.update(trade_idx, f"{spec.trade.trade_id} [{spec.kind}]")

        reporter.finish("native trade pricing complete")

        if self.fallback_to_swig:
            late_fallback_trades = [
                trade for trade in unsupported
                if trade.trade_id not in fallback_trade_ids_at_start
            ]
            late_fallback_netting_sets = {trade.netting_set for trade in late_fallback_trades}
            split_late_netting_sets = sorted(
                netting_set
                for netting_set in late_fallback_netting_sets
                if any(
                    spec.trade.netting_set == netting_set
                    and spec.trade.trade_id in npv_by_trade
                    for spec in native_trade_specs
                )
            )
            if split_late_netting_sets:
                raise EngineRunError(
                    "A trade became unsupported during native pricing after another trade in its "
                    "netting set had already been valued. The affected netting set(s) cannot be "
                    "split between Python and ORE SWIG: "
                    + ", ".join(split_late_netting_sets)
                )

        fallback_result: XVAResult | None = None
        if unsupported:
            if not self.fallback_to_swig:
                bad = ", ".join(sorted({f"{t.trade_id}:{t.trade_type}" for t in unsupported}))
                preview = ", ".join(sorted({f"{t.trade_id}:{t.trade_type}" for t in unsupported})[:10])
                details = "; ".join(
                    f"{t.trade_id}: {self._unsupported_trade_reason(t, snapshot, mapped.xml_buffers)}"
                    for t in unsupported
                    if self._unsupported_trade_reason(t, snapshot, mapped.xml_buffers)
                    != "unsupported product type or structure"
                )
                reporter.log(
                    "native-only run blocked by unsupported trades: "
                    + preview
                    + (" ..." if len(unsupported) > 10 else "")
                )
                raise EngineRunError(
                    "Unsupported by PythonLgmAdapter in native-only mode: "
                    f"{bad}. These trades are supported only through the ORE SWIG fallback."
                    + (f" Details: {details}." if details else "")
                )
            try:
                reporter.log(f"entering SWIG fallback for {len(unsupported)} trades")
                swig_adapter = ORESwigAdapter()
            except Exception as exc:
                bad = ", ".join(sorted({f"{t.trade_id}:{t.trade_type}" for t in unsupported}))
                details = "; ".join(
                    f"{t.trade_id}: {self._unsupported_trade_reason(t, snapshot, mapped.xml_buffers)}"
                    for t in unsupported
                    if self._unsupported_trade_reason(t, snapshot, mapped.xml_buffers)
                    != "unsupported product type or structure"
                )
                raise EngineRunError(
                    "Trades supported only through the ORE SWIG fallback were encountered: "
                    f"{bad}. SWIG adapter unavailable: {exc}"
                    + (f" Details: {details}." if details else "")
                ) from exc
            fallback_trades = unsupported
            partial = replace(snapshot, portfolio=replace(snapshot.portfolio, trades=tuple(unsupported)))
            fallback_result = swig_adapter.run(partial, mapped=map_snapshot(partial), run_id=f"{run_id}-swig")
            reporter.log("SWIG fallback completed")

        reporter.log("assembling result payload")
        result = self._assemble_result(
            run_id=run_id,
            snapshot=snapshot,
            inputs=inputs,
            model=model,
            x_paths=x_paths_valuation,
            shared_fx_sim=shared_fx_sim_valuation,
            amc_lsmc_train_x_paths=x_paths if amc_lsmc_enabled else None,
            amc_lsmc_train_shared_fx_sim=shared_fx_sim if amc_lsmc_enabled else None,
            npv_by_trade=npv_by_trade,
            pv_total_precomputed=pv_total_native,
            npv_cube_payload_precomputed=npv_cube_payload,
            exposure_profiles_by_trade_precomputed=exposure_profiles_by_trade,
            ns_valuation_paths_precomputed=ns_valuation_paths,
            ns_closeout_paths_precomputed=ns_closeout_paths,
            ns_collateral_input_paths_precomputed=ns_collateral_input_paths,
            trade_default_npv_paths_precomputed=trade_default_npv_paths,
            trade_allocation_default_npv_paths_precomputed=trade_allocation_default_npv_paths,
            trade_closeout_npv_paths_precomputed=trade_closeout_npv_paths,
            xva_deflated_by_ns_precomputed=xva_deflated_by_ns,
            fallback=fallback_result,
            fallback_trades=fallback_trades,
            unsupported=unsupported if fallback_result is None else [],
        )
        result.metadata["python_pricing_npv_by_trade"] = dict(pricing_npv_by_trade)
        result.metadata["python_cube_npv_overlay"] = bool(cube_npv_overlay)
        reporter.log(
            "run complete: "
            f"pv_total={float(result.pv_total):.6f} "
            f"metrics={','.join(sorted(result.xva_by_metric)) if result.xva_by_metric else 'none'}"
        )
        result.metadata["python_lgm_rng_mode"] = rng_mode
        if rng_mode == "ore_sobol_direct":
            result.metadata["python_lgm_rng_factor_layout"] = self._ore_sobol_direct_factor_layout(snapshot)
        result.metadata["irs_pricing_backend"] = f"torch:{irs_backend[3]}" if irs_backend is not None else "numpy"
        if self._last_irs_backend_error:
            result.metadata["irs_pricing_backend_error"] = self._last_irs_backend_error
        if pricing_ctx.torch_rate_swap_exclusions:
            result.metadata["torch_rate_swap_exclusions"] = {
                trade_id: list(reasons)
                for trade_id, reasons in sorted(pricing_ctx.torch_rate_swap_exclusions.items())
            }
        if dim_mode in supported_python_dim_models:
            dim_result = calculate_python_dim(snapshot.config.params, dim_model=dim_mode)
            result.reports.update(dim_result.reports)
            result.cubes.update(dim_result.cubes)
            result.metadata["dim_mode"] = dim_mode
            result.metadata["dim_current"] = dict(dim_result.current_dim)
            result.metadata["dim_engine"] = dim_result.metadata.get("engine", "python-dim")
        result.metadata["support_classification"] = {
            "mode": "hybrid" if self.fallback_to_swig else "native_only",
            "native_only": not self.fallback_to_swig,
            "python_supported": len(unsupported) == 0 and len(inputs.unsupported) == 0,
            "native_trade_ids": [spec.trade.trade_id for spec in inputs.trade_specs],
            "native_trade_types": sorted({spec.trade.trade_type for spec in inputs.trade_specs}),
            "requires_swig_trade_ids": [trade.trade_id for trade in inputs.unsupported],
            "requires_swig_trade_types": sorted({trade.trade_type for trade in inputs.unsupported}),
            "requires_swig_reasons": {
                trade.trade_id: self._unsupported_trade_reason(trade, snapshot, mapped.xml_buffers)
                for trade in inputs.unsupported
            },
            "native_trade_count": len(inputs.trade_specs),
            "requires_swig_trade_count": len(inputs.unsupported),
        }
        return result

    def prepare_sensitivity_snapshot(
        self,
        snapshot: XVASnapshot,
        *,
        curve_node_shocks: Optional[Dict[str, object]] = None,
        curve_fit_mode: str = "ore_fit",
        use_ore_output_curves: bool = False,
        freeze_float_spreads: bool = False,
        frozen_float_spreads: Optional[Dict[str, List[float]]] = None,
    ) -> XVASnapshot:
        params = dict(snapshot.config.params)
        params["python.curve_fit_mode"] = str(curve_fit_mode)
        params["python.use_ore_output_curves"] = "Y" if use_ore_output_curves else "N"
        if curve_node_shocks is not None:
            params["python.curve_node_shocks"] = curve_node_shocks
        else:
            params.pop("python.curve_node_shocks", None)
        if frozen_float_spreads is not None:
            params["python.frozen_float_spreads"] = frozen_float_spreads
        elif freeze_float_spreads:
            frozen = self.compute_frozen_float_spreads(replace(snapshot, config=replace(snapshot.config, params=params)))
            if frozen:
                params["python.frozen_float_spreads"] = frozen
        return replace(snapshot, config=replace(snapshot.config, params=params))

    def compute_frozen_float_spreads(self, snapshot: XVASnapshot) -> Dict[str, List[float]]:
        self._ensure_py_lgm_imports()
        try:
            mapped = map_snapshot(snapshot)
            trade_specs, _, _ = self._classify_portfolio_trades(snapshot, mapped)
        except Exception:
            return {}
        out: Dict[str, List[float]] = {}
        for spec in trade_specs:
            if spec.kind != "IRS" or spec.legs is None:
                continue
            spread = np.asarray(spec.legs.get("float_spread", []), dtype=float)
            coupon = np.asarray(spec.legs.get("float_coupon", []), dtype=float)
            if spread.size and coupon.size == spread.size:
                out[spec.trade.trade_id] = [float(x) for x in spread]
        return out

    def _ensure_py_lgm_imports(self) -> None:
        """Lazily load the py_ore_tools modules required by the LGM pipeline.

        Tries the installed ``py_ore_tools`` package first, then falls back to
        importing directly from the relative path within the Engine repository
        (``legacy/py_ore_tools``).  Raises :class:`EngineRunError`
        if neither path succeeds.
        """
        if self._loaded:
            return
        try:
            from pythonore.compute import inflation, irs_xva_utils, lgm, lgm_fx_xva_utils, lgm_ir_options
            from pythonore.io import ore_snapshot

            self._inflation_mod = inflation
            self._lgm_mod = lgm
            self._irs_utils = irs_xva_utils
            self._fx_utils = lgm_fx_xva_utils
            self._ir_options_mod = lgm_ir_options
            self._ore_snapshot_mod = ore_snapshot
            self._loaded = True
            return
        except Exception:
            pass

        repo_root = Path(__file__).resolve().parents[3]
        tools_dir = repo_root / "legacy" / "py_ore_tools"
        if str(tools_dir) not in sys.path:
            sys.path.insert(0, str(tools_dir))

        try:
            import irs_xva_utils as irs_xva_utils_local
            import inflation as inflation_local
            import lgm as lgm_local
            import lgm_fx_xva_utils as lgm_fx_xva_utils_local
            import lgm_ir_options as lgm_ir_options_local
            import ore_snapshot as ore_snapshot_local

            self._inflation_mod = inflation_local
            self._lgm_mod = lgm_local
            self._irs_utils = irs_xva_utils_local
            self._fx_utils = lgm_fx_xva_utils_local
            self._ir_options_mod = lgm_ir_options_local
            self._ore_snapshot_mod = ore_snapshot_local
            self._loaded = True
        except Exception as exc:
            raise EngineRunError(f"Failed to import Python LGM toolchain: {exc}") from exc

    def _parse_model_params(
        self, xml: Dict[str, str], model_ccy: str, snapshot: "XVASnapshot"
    ) -> tuple[Dict[str, object], str]:
        """Return (lgm_params, param_source)."""
        param_source = "simulation"
        requested_source = str(
            snapshot.config.params.get(
                "python.lgm_param_source",
                snapshot.config.params.get("lgm_param_source", "auto"),
            )
            or "auto"
        ).strip().lower()
        use_ore_output_lgm = str(snapshot.config.params.get("python.use_ore_output_lgm_params", "N")).strip().upper() not in ("N", "FALSE", "0", "")
        if use_ore_output_lgm and "calibration.xml" in xml:
            lgm_params = lgm_market._parse_lgm_params_from_calibration_xml_text(xml["calibration.xml"], ccy_key=model_ccy)
            param_source = "calibration"
        elif requested_source in {"simulation", "simulation_xml"} and "simulation.xml" in xml:
            lgm_params = lgm_market._parse_lgm_params_from_simulation_xml_text(xml["simulation.xml"], ccy_key=model_ccy)
        elif self._is_ore_case_snapshot(snapshot):
            ore_path_txt = getattr(snapshot.config.source_meta, "path", "") or ""
            try:
                ore_path = Path(ore_path_txt).resolve()
                ore_root = ET.parse(ore_path).getroot()
                setup = {
                    n.attrib.get("name", ""): (n.text or "").strip()
                    for n in ore_root.findall("./Setup/Parameter")
                }
                sim_analytic = ore_root.find("./Analytics/Analytic[@type='simulation']")
                sim_cfg = "simulation.xml"
                if sim_analytic is not None:
                    sim_cfg = (
                        sim_analytic.findtext("./Parameter[@name='simulationConfigFile']")
                        or sim_cfg
                    ).strip()
                _, _, input_dir = self._ore_snapshot_mod._resolve_case_dirs(ore_path)
                simulation_xml_path = self._ore_snapshot_mod._resolve_ore_path(sim_cfg, input_dir)
                market_data_path = self._ore_snapshot_mod._resolve_ore_path(
                    setup.get("marketDataFile", ""),
                    input_dir,
                )
                curve_config_path = self._ore_snapshot_mod._resolve_ore_path(
                    setup.get("curveConfigFile", ""),
                    input_dir,
                )
                conventions_path = self._ore_snapshot_mod._resolve_ore_path(
                    setup.get("conventionsFile", ""),
                    input_dir,
                )
                todaysmarket_xml_path = self._ore_snapshot_mod._resolve_ore_path(
                    setup.get("marketConfigFile", "todaysmarket.xml"),
                    input_dir,
                )
                output_path = self._ore_snapshot_mod._resolve_output_ore_path(
                    setup.get("outputPath", "Output"),
                    ore_path.parent.parent,
                )
                lgm_params = None
                if requested_source in {"auto", "python", "ore", "runtime_calibration"}:
                    lgm_params = self._ore_snapshot_mod.calibrate_lgm_params_in_python(
                        ore_xml_path=ore_path,
                        input_dir=input_dir,
                        output_path=output_path,
                        market_data_path=market_data_path,
                        curve_config_path=curve_config_path,
                        conventions_path=conventions_path,
                        todaysmarket_xml_path=todaysmarket_xml_path,
                        simulation_xml_path=simulation_xml_path,
                        ccy_key=model_ccy,
                    )
                    if lgm_params is None and requested_source in {"ore", "runtime_calibration"}:
                        lgm_params = self._ore_snapshot_mod.calibrate_lgm_params_via_ore(
                            ore_xml_path=ore_path,
                            input_dir=input_dir,
                            output_path=output_path,
                            simulation_xml_path=simulation_xml_path,
                            ccy_key=model_ccy,
                        )
                if lgm_params is not None:
                    param_source = "calibration"
                elif use_ore_output_lgm and "calibration.xml" in xml:
                    lgm_params = lgm_market._parse_lgm_params_from_calibration_xml_text(xml["calibration.xml"], ccy_key=model_ccy)
                    param_source = "calibration"
                elif "simulation.xml" in xml:
                    try:
                        lgm_params = lgm_market._parse_lgm_params_from_simulation_xml_text(xml["simulation.xml"], ccy_key=model_ccy)
                    except Exception:
                        lgm_params = {
                            "alpha_times": np.array([1.0], dtype=float),
                            "alpha_values": np.array([0.01, 0.01], dtype=float),
                            "kappa_times": np.array([1.0], dtype=float),
                            "kappa_values": np.array([0.03, 0.03], dtype=float),
                            "shift": 0.0,
                            "scaling": 1.0,
                        }
                        param_source = "synthetic"
                elif simulation_xml_path.exists():
                    lgm_params = self._ore_snapshot_mod.parse_lgm_params_from_simulation_xml(
                        str(simulation_xml_path),
                        ccy_key=model_ccy,
                    )
                else:
                    lgm_params = {
                        "alpha_times": np.array([], dtype=float),
                        "alpha_values": np.array([0.01], dtype=float),
                        "kappa_times": np.array([], dtype=float),
                        "kappa_values": np.array([0.03], dtype=float),
                        "shift": 0.0,
                        "scaling": 1.0,
                    }
            except Exception:
                if use_ore_output_lgm and "calibration.xml" in xml:
                    lgm_params = lgm_market._parse_lgm_params_from_calibration_xml_text(xml["calibration.xml"], ccy_key=model_ccy)
                elif "simulation.xml" in xml:
                    try:
                        lgm_params = lgm_market._parse_lgm_params_from_simulation_xml_text(xml["simulation.xml"], ccy_key=model_ccy)
                    except Exception:
                        lgm_params = {
                            "alpha_times": np.array([1.0], dtype=float),
                            "alpha_values": np.array([0.01, 0.01], dtype=float),
                            "kappa_times": np.array([1.0], dtype=float),
                            "kappa_values": np.array([0.03, 0.03], dtype=float),
                            "shift": 0.0,
                            "scaling": 1.0,
                        }
                else:
                    lgm_params = {
                        "alpha_times": np.array([], dtype=float),
                        "alpha_values": np.array([0.01], dtype=float),
                        "kappa_times": np.array([], dtype=float),
                        "kappa_values": np.array([0.03], dtype=float),
                        "shift": 0.0,
                        "scaling": 1.0,
                    }
        elif "simulation.xml" in xml:
            lgm_params = lgm_market._parse_lgm_params_from_simulation_xml_text(xml["simulation.xml"], ccy_key=model_ccy)
        else:
            lgm_params = {
                "alpha_times": np.array([], dtype=float),
                "alpha_values": np.array([0.01], dtype=float),
                "kappa_times": np.array([], dtype=float),
                "kappa_values": np.array([0.03], dtype=float),
                "shift": 0.0,
                "scaling": 1.0,
            }
        if np.asarray(lgm_params["alpha_values"], dtype=float).size == 0:
            lgm_params["alpha_values"] = np.array([0.01], dtype=float)
        if np.asarray(lgm_params["kappa_values"], dtype=float).size == 0:
            lgm_params["kappa_values"] = np.array([0.03], dtype=float)
        return lgm_params, param_source

    def _build_exposure_grid(
        self, snapshot: "XVASnapshot", xml: Dict[str, str]
    ) -> tuple[np.ndarray, np.ndarray, Tuple[str, ...], str]:
        """Return (times, observation_times, observation_dates, grid_source)."""
        grid_source = "fallback"
        observation_dates: Tuple[str, ...] = ()
        if "simulation.xml" in xml:
            exact_grid = _parse_ore_exposure_date_grid_from_simulation_xml_text(
                xml["simulation.xml"],
                self._normalized_asof(snapshot),
                self._irs_utils,
            )
            if exact_grid is not None and exact_grid[0].size > 1:
                times, observation_dates = exact_grid
            else:
                times = _parse_exposure_times_from_simulation_xml_text(xml["simulation.xml"])
            if times.size > 1:
                grid_source = "xml"
            else:
                times = lgm_inputs._fallback_exposure_grid(snapshot)
        else:
            times = lgm_inputs._fallback_exposure_grid(snapshot)
        if times.size < 2:
            times = np.array([0.0, max(float(snapshot.config.horizon_years), 1.0)], dtype=float)
        observation_times = np.asarray(times, dtype=float)
        if len(observation_dates) != observation_times.size:
            observation_dates = tuple(self._date_from_time_cached(snapshot, float(t)) for t in observation_times)
        return times, observation_times, observation_dates, grid_source

    def _classify_portfolio_trades(
        self, snapshot: "XVASnapshot", mapped: "MappedInputs"
    ) -> tuple[list["_TradeSpec"], list["Trade"], set[str]]:
        """Return (trade_specs, unsupported, ccy_set)."""
        cache_key = (
            self._normalized_asof(snapshot),
            _content_fingerprint(snapshot.portfolio.trades),
            snapshot.fixings.points,
            _text_fingerprint(mapped.xml_buffers.get("portfolio.xml", "")),
            _text_fingerprint(mapped.xml_buffers.get("simulation.xml", "")),
            _text_fingerprint(mapped.xml_buffers.get("curveconfig.xml", "")),
            snapshot.config.base_currency.upper(),
        )
        cached = self._portfolio_classification_cache.get(cache_key)
        if cached is not None:
            return cached
        trade_specs: List[_TradeSpec] = []
        unsupported: List[Trade] = []
        generic_ccys: set[str] = set()
        for t in snapshot.portfolio.trades:
            if isinstance(t.product, IRS):
                trade_specs.append(
                    _TradeSpec(
                        trade=t,
                        kind="IRS",
                        notional=float(t.product.notional),
                        ccy=t.product.ccy.upper(),
                        legs=self._build_irs_legs(t, mapped, snapshot),
                    )
                )
            elif isinstance(t.product, FXForward):
                trade_specs.append(
                    _TradeSpec(
                        trade=t,
                        kind="FXForward",
                        notional=float(t.product.notional),
                        ccy=t.product.pair[3:].upper(),
                    )
                )
            elif isinstance(t.product, InflationSwap):
                trade_specs.append(
                    _TradeSpec(
                        trade=t,
                        kind="InflationSwap",
                        notional=float(t.product.notional),
                        ccy=t.product.ccy.upper(),
                    )
                )
            elif isinstance(t.product, InflationCapFloor):
                trade_specs.append(
                    _TradeSpec(
                        trade=t,
                        kind="InflationCapFloor",
                        notional=float(t.product.notional),
                        ccy=t.product.ccy.upper(),
                    )
                )
            elif isinstance(t.product, BermudanSwaption):
                bermudan_state = self._build_bermudan_swaption_state(t, snapshot, mapped)
                if bermudan_state is not None:
                    trade_specs.append(
                        _TradeSpec(
                            trade=t,
                            kind="Swaption",
                            notional=float(bermudan_state["notional"]),
                            ccy=str(bermudan_state["ccy"]).upper(),
                            legs=bermudan_state.get("underlying_legs"),
                            sticky_state=bermudan_state,
                        )
                    )
                else:
                    unsupported.append(t)
            elif isinstance(t.product, GenericProduct):
                generic_capfloor = self._build_generic_capfloor_state(t, snapshot)
                if generic_capfloor is not None:
                    if _proxy_capfloor_fallback_reason(
                        str(mapped.xml_buffers.get("curveconfig.xml", "")),
                        str(generic_capfloor.get("index_name", "")),
                    ) is not None:
                        unsupported.append(t)
                    else:
                        notionals = np.asarray(generic_capfloor["definition"].notional, dtype=float)
                        trade_specs.append(
                            _TradeSpec(
                                trade=t,
                                kind="CapFloor",
                                notional=float(np.max(np.abs(notionals))) if notionals.size else 0.0,
                                ccy=str(generic_capfloor["ccy"]).upper(),
                                sticky_state=generic_capfloor,
                            )
                        )
                else:
                    generic_swaption = self._build_generic_swaption_state(t, snapshot)
                    if generic_swaption is not None:
                        trade_specs.append(
                            _TradeSpec(
                                trade=t,
                                kind="Swaption",
                                notional=float(generic_swaption["notional"]),
                                ccy=str(generic_swaption["ccy"]).upper(),
                                legs=generic_swaption.get("underlying_legs"),
                                sticky_state=generic_swaption,
                            )
                        )
                    else:
                        generic_cashflow = self._build_generic_cashflow_state(t, snapshot)
                        if generic_cashflow is not None:
                            generic_ccys.add(str(generic_cashflow.get("ccy", snapshot.config.base_currency)).upper())
                            trade_specs.append(
                                _TradeSpec(
                                    trade=t,
                                    kind="Cashflow",
                                    notional=float(np.max(np.abs(np.asarray(generic_cashflow["amount"], dtype=float)))) if np.asarray(generic_cashflow["amount"], dtype=float).size else 0.0,
                                    ccy=str(generic_cashflow.get("ccy", snapshot.config.base_currency)).upper(),
                                    sticky_state=generic_cashflow,
                                )
                            )
                        else:
                            generic_fra = self._build_generic_fra_state(t, snapshot)
                            if generic_fra is not None:
                                generic_ccys.add(str(generic_fra.get("ccy", snapshot.config.base_currency)).upper())
                                trade_specs.append(
                                    _TradeSpec(
                                        trade=t,
                                        kind="FRA",
                                        notional=float(generic_fra.get("notional", 0.0)),
                                        ccy=str(generic_fra.get("ccy", snapshot.config.base_currency)).upper(),
                                        sticky_state=generic_fra,
                                    )
                                )
                            else:
                                generic_legs = self._build_generic_rate_swap_legs(t, snapshot)
                                if generic_legs is not None:
                                    notionals = [
                                        float(np.max(np.abs(np.asarray(leg.get("notional", np.asarray([0.0], dtype=float)), dtype=float))))
                                        for leg in generic_legs.get("rate_legs", [])
                                    ]
                                    generic_ccys.update(_rate_leg_currencies(generic_legs, str(generic_legs.get("ccy", snapshot.config.base_currency))))
                                    trade_specs.append(
                                        _TradeSpec(
                                            trade=t,
                                            kind="RateSwap",
                                            notional=max(notionals) if notionals else 0.0,
                                            ccy=str(generic_legs.get("ccy", snapshot.config.base_currency)).upper(),
                                            legs=generic_legs,
                                        )
                                    )
                                else:
                                    unsupported.append(t)
            else:
                unsupported.append(t)
        ccy_set: set[str] = {snapshot.config.base_currency.upper()}
        for t in snapshot.portfolio.trades:
            if isinstance(t.product, IRS):
                ccy_set.add(t.product.ccy.upper())
            if isinstance(t.product, FXForward):
                ccy_set.add(t.product.pair[:3].upper())
                ccy_set.add(t.product.pair[3:].upper())
            if isinstance(t.product, InflationSwap):
                ccy_set.add(t.product.ccy.upper())
            if isinstance(t.product, InflationCapFloor):
                ccy_set.add(t.product.ccy.upper())
            if isinstance(t.product, BermudanSwaption):
                ccy_set.add(t.product.ccy.upper())
        ccy_set.update(generic_ccys)
        result = (trade_specs, unsupported, ccy_set)
        self._portfolio_classification_cache[cache_key] = result
        return result

    def _normalized_asof(self, snapshot: XVASnapshot) -> str:
        key = str(snapshot.config.asof)
        cached = self._asof_cache.get(key)
        if cached is None:
            cached = _normalize_asof_date(snapshot.config.asof)
            self._asof_cache[key] = cached
        return cached

    def _fixings_lookup(self, snapshot: XVASnapshot) -> Dict[tuple[str, str], float]:
        key = (self._normalized_asof(snapshot), snapshot.fixings.points)
        cached = self._fixings_cache.get(key)
        if cached is None:
            cached = {
                (str(p.index).upper(), _normalize_asof_date(p.date)): float(p.value)
                for p in snapshot.fixings.points
            }
            self._fixings_cache[key] = cached
        return cached

    def _date_from_time_cached(self, snapshot: XVASnapshot, t: float) -> str:
        cache_key = (self._normalized_asof(snapshot), float(t))
        cached = self._time_date_cache.get(cache_key)
        if cached is None:
            cached = _date_from_time(self._normalized_asof(snapshot), float(t))
            self._time_date_cache[cache_key] = cached
        return cached

    def _calendar_date_from_model_time(
        self, snapshot: XVASnapshot, t: float, model_day_counter: str
    ) -> date:
        """Invert the configured simulation clock without assuming 365.25 days.

        ORE's scenario clock defaults to Actual/Actual (ISDA). Converting a
        model time to a date with a fixed 365.25 multiplier can move dates
        across leap years, which changes scenario quote and interpolation nodes.
        """
        self._ensure_py_lgm_imports()
        asof = self._irs_utils._parse_yyyymmdd(self._normalized_asof(snapshot))
        estimate = asof + timedelta(days=int(round(float(t) * 365.25)))
        year_fraction = getattr(self._irs_utils, "_year_fraction", None)
        if not callable(year_fraction):
            return self._irs_utils._parse_yyyymmdd(self._date_from_time_cached(snapshot, float(t)))
        candidates = (estimate + timedelta(days=offset) for offset in range(-5, 6))
        best = min(
            candidates,
            key=lambda candidate: abs(float(year_fraction(asof, candidate, model_day_counter)) - float(t)),
        )
        residual = abs(float(year_fraction(asof, best, model_day_counter)) - float(t))
        if residual > 1.0e-9:
            return self._irs_utils._parse_yyyymmdd(self._date_from_time_cached(snapshot, float(t)))
        return best

    def _portfolio_cache_key(
        self,
        trade: Trade,
        snapshot: XVASnapshot,
        portfolio_xml: str = "",
        simulation_xml: str = "",
    ) -> tuple[object, ...]:
        return (
            _content_fingerprint(trade),
            self._normalized_asof(snapshot),
            snapshot.fixings.points,
            _text_fingerprint(portfolio_xml),
            _text_fingerprint(simulation_xml),
            snapshot.config.base_currency.upper(),
        )

    def _clone_cached_trade_state(
        self,
        cached_state: Optional[Dict[str, object]],
        trade_id: str,
    ) -> Optional[Dict[str, object]]:
        if cached_state is None:
            return None
        definition = cached_state.get("definition")
        definitions = cached_state.get("definitions")
        if definition is None and not definitions:
            return cached_state
        definition_matches = definition is None or getattr(definition, "trade_id", trade_id) == trade_id
        definitions_match = not definitions or all(
            getattr(item, "trade_id", trade_id) == trade_id for item in definitions
        )
        if definition_matches and definitions_match:
            return cached_state
        cloned = dict(cached_state)
        if definition is not None:
            cloned["definition"] = replace(definition, trade_id=trade_id)
        if definitions:
            cloned["definitions"] = [replace(item, trade_id=trade_id) for item in definitions]
        return cloned

    def _generic_xml_cache_key(
        self,
        trade: Trade,
        snapshot: XVASnapshot,
    ) -> tuple[object, ...]:
        payload = getattr(trade.product, "payload", {})
        return (
            str(payload.get("trade_type", "")).strip(),
            _text_fingerprint(str(payload.get("xml", "")).strip()),
            self._normalized_asof(snapshot),
            snapshot.fixings.points,
            snapshot.config.base_currency.upper(),
        )

    def _portfolio_root_from_xml(self, portfolio_xml: str) -> ET.Element:
        key = _text_fingerprint(portfolio_xml)
        root = self._portfolio_root_cache.get(key)
        if root is None:
            root = ET.fromstring(portfolio_xml)
            self._portfolio_root_cache[key] = root
        return root

    def _ore_root_from_xml(self, ore_xml: str) -> Optional[ET.Element]:
        if not ore_xml.strip():
            return None
        key = _text_fingerprint(ore_xml)
        root = self._ore_root_cache.get(key)
        if root is None:
            root = ET.fromstring(ore_xml)
            self._ore_root_cache[key] = root
        return root

    def _todaysmarket_root_from_xml(self, todaysmarket_xml: str) -> Optional[ET.Element]:
        if not todaysmarket_xml.strip():
            return None
        key = _text_fingerprint(todaysmarket_xml)
        root = self._todaysmarket_root_cache.get(key)
        if root is None:
            root = ET.fromstring(todaysmarket_xml)
            self._todaysmarket_root_cache[key] = root
        return root

    def _simulation_root_from_xml(self, simulation_xml: str) -> ET.Element:
        key = _text_fingerprint(simulation_xml)
        root = self._simulation_root_cache.get(key)
        if root is None:
            root = ET.fromstring(simulation_xml)
            self._simulation_root_cache[key] = root
        return root

    def _simulation_node_tenors_from_xml(self, simulation_xml: str) -> np.ndarray:
        key = _text_fingerprint(simulation_xml)
        tenors = self._simulation_tenor_cache.get(key)
        if tenors is None:
            tenors = self._irs_utils.load_simulation_yield_tenors_from_root(
                self._simulation_root_from_xml(simulation_xml)
            )
            self._simulation_tenor_cache[key] = tenors
        return np.asarray(tenors, dtype=float)

    def _simulation_node_tenor_periods_from_xml(self, simulation_xml: str) -> tuple[str, ...]:
        root = self._simulation_root_from_xml(simulation_xml)
        raw = root.findtext("./Market/YieldCurves/Configuration/Tenors")
        if raw is None:
            raise EngineRunError("simulation xml missing Market/YieldCurves/Configuration/Tenors")
        periods = tuple(item.strip().upper() for item in raw.split(",") if item.strip())
        if not periods:
            raise EngineRunError("simulation xml has no yield-curve tenor periods")
        return periods

    def _scenario_node_tenor_grid(self, legs, inputs, snapshot) -> np.ndarray | None:
        """Build date-specific node offsets on the simulation time clock."""
        periods = tuple(str(x) for x in legs.get("node_tenor_periods", ()))
        if not periods:
            return None
        xml = (snapshot.config.xml_buffers or {}).get("simulation.xml", "")
        dc = self._day_counter_from_sim_xml(xml)
        parse_tenor = getattr(self._irs_utils, "_parse_tenor_value_unit", None)
        shift_date = getattr(self._irs_utils, "_shift_date_by_tenor", None)
        year_fraction = getattr(self._irs_utils, "_year_fraction", None)
        if not all(callable(fn) for fn in (parse_tenor, shift_date, year_fraction)):
            raise EngineRunError("cannot construct date-specific simulation tenor nodes")
        grid = np.empty((len(inputs.times), len(periods)), dtype=float)
        for i, t in enumerate(np.asarray(inputs.times, dtype=float)):
            valuation_date = self._calendar_date_from_model_time(snapshot, float(t), dc)
            for j, tenor in enumerate(periods):
                amount, unit = parse_tenor(tenor)
                maturity_date = shift_date(valuation_date, amount, unit)
                grid[i, j] = float(year_fraction(valuation_date, maturity_date, dc))
        if np.any(~np.isfinite(grid)) or np.any(grid <= 0.0):
            raise EngineRunError("simulation yield-curve tenor grid is invalid")
        return grid

    def _scenario_curve_time_coordinates(self, legs, inputs, snapshot, curve, maturities):
        """Return ORE's fixed curve-knot axis and date-based query offsets.

        Scenario nodes are generated at each process date using the simulation
        clock, but ScenarioSimMarket interpolates those quotes at knot times
        fixed from the original asof using the target curve's day counter.
        Keep the two clocks separate when rebuilding an off-grid curve value.
        """
        curve_dc = getattr(curve, "curve_day_counter", None)
        periods = tuple(str(x) for x in legs.get("node_tenor_periods", ()))
        if not curve_dc or not periods:
            return None
        parse_tenor = getattr(self._irs_utils, "_parse_tenor_value_unit", None)
        shift_date = getattr(self._irs_utils, "_shift_date_by_tenor", None)
        year_fraction = getattr(self._irs_utils, "_year_fraction", None)
        if not all(callable(fn) for fn in (parse_tenor, shift_date, year_fraction)):
            raise EngineRunError("cannot construct target-curve interpolation coordinates")
        asof_date = self._irs_utils._parse_yyyymmdd(inputs.asof)
        node_axis = np.empty(len(periods), dtype=float)
        for j, tenor in enumerate(periods):
            amount, unit = parse_tenor(tenor)
            node_date = shift_date(asof_date, amount, unit)
            node_axis[j] = float(year_fraction(asof_date, node_date, curve_dc))
        maturity_values = np.asarray(maturities, dtype=float)
        query_axis = np.empty((len(inputs.times), maturity_values.size), dtype=float)
        model_day_counter = str(
            getattr(curve, "model_day_counter", self._day_counter_from_sim_xml(
                (snapshot.config.xml_buffers or {}).get("simulation.xml", "")
            ))
        )
        maturity_dates = [
            self._calendar_date_from_model_time(snapshot, float(value), model_day_counter)
            for value in maturity_values
        ]
        reference_times = np.asarray(
            inputs.curve_reference_times
            if inputs.curve_reference_times is not None
            else inputs.times,
            dtype=float,
        )
        if reference_times.shape != np.asarray(inputs.times).shape:
            raise EngineRunError("scenario curve reference times must match process times")
        for i, reference_time in enumerate(reference_times):
            ref_date = self._calendar_date_from_model_time(snapshot, float(reference_time), model_day_counter)
            for j, maturity_date in enumerate(maturity_dates):
                query_axis[i, j] = max(0.0, float(year_fraction(ref_date, maturity_date, curve_dc)))
        if np.any(~np.isfinite(node_axis)) or np.any(node_axis <= 0.0):
            raise EngineRunError("target-curve interpolation knot axis is invalid")
        if np.any(~np.isfinite(query_axis)):
            raise EngineRunError("target-curve maturity coordinates are invalid")
        return node_axis, query_axis

    def _build_hazard_rates(
        self, snapshot: "XVASnapshot", hazards: Dict, recoveries: Dict
    ) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float]]:
        """Return (hazard_times, hazard_rates, recovery_rates)."""
        # ORE's Today'sMarket may map several counterparties to the same
        # configured default curve. Raw hazard quotes are keyed by the curve's
        # source name (e.g. CPTY_A), while netting sets can refer to an alias
        # (e.g. CPTY_B). Resolve that mapping before applying the generic
        # missing-curve fallback, or the alias silently gets a different 2%
        # fallback intensity than ORE's mapped 1% curve.
        xml_buffers = getattr(snapshot.config, "xml_buffers", {}) or {}
        curve_source_by_id: Dict[str, str] = {}
        try:
            curve_root = ET.fromstring(str(xml_buffers.get("curveconfig.xml", "")))
            for node in curve_root.findall(".//DefaultCurve"):
                curve_id = (node.findtext("./CurveId") or "").strip().upper()
                if not curve_id:
                    continue
                for quote in node.findall("./Quotes/Quote"):
                    parts = (quote.text or "").strip().upper().split("/")
                    if len(parts) >= 3 and parts[0] in {"HAZARD_RATE", "CDS"}:
                        curve_source_by_id[curve_id] = parts[2]
                        break
        except ET.ParseError:
            pass
        try:
            market_root = ET.fromstring(str(xml_buffers.get("todaysmarket.xml", "")))
            for node in market_root.findall(".//DefaultCurves/DefaultCurve"):
                alias = str(node.attrib.get("name", "")).strip().upper()
                curve_id = (node.text or "").strip().rstrip("/").split("/")[-1].upper()
                source = curve_source_by_id.get(curve_id)
                if alias and source and alias not in hazards and source in hazards:
                    hazards[alias] = list(hazards[source])
                if alias and source and alias not in recoveries and source in recoveries:
                    recoveries[alias] = recoveries[source]
        except ET.ParseError:
            pass

        hazard_times: Dict[str, np.ndarray] = {}
        hazard_rates: Dict[str, np.ndarray] = {}
        recovery_rates: Dict[str, float] = {}
        names = {t.counterparty.upper() for t in snapshot.portfolio.trades}
        own_name = _own_name_from_runtime(snapshot).upper()
        names.add(own_name)
        if snapshot.config.runtime is not None:
            names.update(str(x).upper() for x in snapshot.config.runtime.counterparties.ids)

        for ns in names:
            hz = hazards.get(ns)
            if hz is None and ns == own_name:
                # Own-name curve is sometimes not explicitly quoted in compact
                # stress datasets; use a conservative own-intensity fallback.
                hz = [(1.0, 0.017), (5.0, 0.017)]
            if hz is None:
                hz = [(1.0, 0.02), (5.0, 0.02)]
            hz = sorted((float(t), float(v)) for t, v in hz)
            hazard_times[ns] = np.asarray([x[0] for x in hz], dtype=float)
            hazard_rates[ns] = np.asarray([x[1] for x in hz], dtype=float)
            recovery_rates[ns] = float(recoveries.get(ns, 0.4))
        return hazard_times, hazard_rates, recovery_rates

    def _build_survival_curves(
        self,
        snapshot: "XVASnapshot",
        hazard_times: Dict[str, np.ndarray],
        hazard_rates: Dict[str, np.ndarray],
    ) -> Dict[str, Callable[[float], float]]:
        """Return survival curves, preferring explicit stressed survival nodes if present."""
        explicit = snapshot.config.params.get("python.credit_survival_curves", {})
        curves: Dict[str, Callable[[float], float]] = {}
        if isinstance(explicit, dict):
            for name, cfg in explicit.items():
                if not isinstance(cfg, dict):
                    continue
                node_times = np.asarray(cfg.get("node_times", []), dtype=float)
                node_surv = np.asarray(cfg.get("survival_probabilities", []), dtype=float)
                if node_times.size == 0 or node_surv.size == 0 or node_times.size != node_surv.size:
                    continue
                extrapolation = str(cfg.get("extrapolation", "flat_zero")).strip().lower()
                curves[str(name).upper()] = self._irs_utils.build_survival_probability_curve_from_nodes(
                    node_times,
                    node_surv,
                    extrapolation=extrapolation,
                )
        for name, times in hazard_times.items():
            uname = str(name).upper()
            if uname in curves:
                continue
            rates = hazard_rates.get(name)
            if rates is None:
                continue
            curves[uname] = lambda t, ht=times, hr=rates: float(
                self._irs_utils.survival_probability_from_hazard(
                    np.asarray([float(t)], dtype=float),
                    np.asarray(ht, dtype=float),
                    np.asarray(hr, dtype=float),
                )[0]
            )
        return curves

    def _parse_swap_index_forward_tenors(self, conventions_xml: str) -> Dict[str, str]:
        key = _text_fingerprint(conventions_xml)
        cached = self._swap_index_forward_tenor_cache.get(key)
        if cached is not None:
            return cached
        mapping: Dict[str, str] = {}
        if not conventions_xml.strip():
            return mapping
        try:
            root = ET.fromstring(conventions_xml)
        except Exception:
            return mapping
        swap_conv_to_index: Dict[str, str] = {}
        for node in root.findall("./Swap"):
            conv_id = (node.findtext("./Id") or "").strip()
            ibor_index = (node.findtext("./Index") or "").strip().upper()
            tenor_match = re.search(r"(\d+[YMWD])$", ibor_index)
            if conv_id and tenor_match is not None:
                swap_conv_to_index[conv_id] = tenor_match.group(1).upper()
        for node in root.findall("./SwapIndex"):
            index_id = (node.findtext("./Id") or "").strip().upper()
            conv_id = (node.findtext("./Conventions") or "").strip()
            tenor = swap_conv_to_index.get(conv_id, "")
            if index_id and tenor:
                mapping[index_id] = tenor
        self._swap_index_forward_tenor_cache[key] = mapping
        return mapping

    def _parse_fx_index_conventions(self, conventions_xml: str) -> Dict[str, Dict[str, object]]:
        key = _text_fingerprint(conventions_xml)
        cached = self._fx_index_convention_cache.get(key)
        if cached is not None:
            return cached
        mapping: Dict[str, Dict[str, object]] = {}
        if not conventions_xml.strip():
            return mapping
        try:
            root = ET.fromstring(conventions_xml)
        except Exception:
            return mapping
        for node in root.findall("./FX"):
            conv_id = (node.findtext("./Id") or "").strip().upper()
            source = (node.findtext("./SourceCurrency") or "").strip().upper()
            target = (node.findtext("./TargetCurrency") or "").strip().upper()
            if not source or not target:
                continue
            try:
                spot_days = int((node.findtext("./SpotDays") or "2").strip() or 2)
            except Exception:
                spot_days = 2
            advance_calendar = (node.findtext("./AdvanceCalendar") or f"{source},{target}").strip()
            convention = {
                "spot_days": spot_days,
                "advance_calendar": advance_calendar,
                "source_currency": source,
                "target_currency": target,
                "points_factor": float((node.findtext("./PointsFactor") or "10000").strip() or 10000.0),
                "spot_relative": (node.findtext("./SpotRelative") or "true").strip().lower() == "true",
            }
            keys = {
                conv_id,
                f"{source}{target}",
                f"{target}{source}",
                f"{source}/{target}",
                f"{target}/{source}",
                f"FX-{source}-{target}",
                f"FX-{target}-{source}",
            }
            for k in keys:
                if k:
                    mapping[k.upper()] = convention
        self._fx_index_convention_cache[key] = mapping
        return mapping

    def _resolve_fx_index_convention(
        self,
        conventions_xml: str,
        fx_index: str,
        foreign_ccy: str,
        domestic_ccy: str,
    ) -> Dict[str, object]:
        mapping = self._parse_fx_index_conventions(conventions_xml)
        fx_index_u = str(fx_index or "").strip().upper()
        foreign = str(foreign_ccy or "").strip().upper()
        domestic = str(domestic_ccy or "").strip().upper()
        candidates = [fx_index_u]
        parts = fx_index_u.split("-")
        if len(parts) >= 4 and parts[0] == "FX":
            source = parts[-2]
            target = parts[-1]
            family = "-".join(parts[1:-2])
            candidates.extend(
                [
                    f"FX-{family}-{source}-{target}",
                    f"FX-{family}-{target}-{source}",
                    f"{source}{target}",
                    f"{target}{source}",
                    f"{source}/{target}",
                    f"{target}/{source}",
                    f"FX-{source}-{target}",
                    f"FX-{target}-{source}",
                ]
            )
        if foreign and domestic:
            candidates.extend(
                [
                    f"{foreign}{domestic}",
                    f"{domestic}{foreign}",
                    f"{foreign}/{domestic}",
                    f"{domestic}/{foreign}",
                    f"FX-{foreign}-{domestic}",
                    f"FX-{domestic}-{foreign}",
                ]
            )
        for candidate in candidates:
            conv = mapping.get(str(candidate).upper())
            if conv is not None:
                return conv
        return {
            "spot_days": 2,
            "advance_calendar": f"{foreign},{domestic}" if foreign and domestic else "USD",
            "source_currency": foreign,
            "target_currency": domestic,
            "points_factor": 10000.0,
            "spot_relative": True,
        }

    def _fx_today_spots_from_settlement_quotes(
        self,
        fx_spots: Mapping[str, float],
        fx_forwards: Mapping[str, Sequence[Tuple[float, float]]],
        conventions_xml: str,
    ) -> Dict[str, float]:
        out = {str(k).upper(): float(v) for k, v in fx_spots.items()}
        for pair, raw_spot in list(out.items()):
            if len(pair) != 6:
                continue
            base = pair[:3]
            quote = pair[3:]
            conv = self._resolve_fx_index_convention(conventions_xml, f"FX-{base}-{quote}", base, quote)
            if not bool(conv.get("spot_relative", True)):
                continue
            spot_days = max(int(conv.get("spot_days", 0) or 0), 0)
            if spot_days <= 0:
                continue
            points_factor = max(float(conv.get("points_factor", 10000.0) or 10000.0), 1.0e-12)
            nodes = sorted(
                (float(t), float(points))
                for t, points in fx_forwards.get(pair, ())
                if np.isfinite(float(t)) and np.isfinite(float(points))
            )
            if not nodes:
                continue
            short_points: list[float] = []
            seen_times: set[float] = set()
            for t, points in nodes:
                # ON/TN/SN nodes are the first distinct maturities.  To turn an
                # ORE spot-date quote into today's FX quote, roll the spot quote
                # backwards over the settlement lag by subtracting those points.
                key = round(float(t), 12)
                if key in seen_times:
                    continue
                seen_times.add(key)
                short_points.append(float(points))
                if len(short_points) >= spot_days:
                    break
            if len(short_points) >= spot_days:
                out[pair] = float(raw_spot) - sum(short_points[:spot_days]) / points_factor
        return out

    def _load_inflation_curves(
        self,
        snapshot: XVASnapshot,
        trade_specs: Sequence[_TradeSpec],
    ) -> Dict[Tuple[str, str], Any]:
        needed = {
            (
                str(spec.trade.product.index).upper(),
                "YY" if str(spec.trade.product.inflation_type).upper() == "YY" else "ZC",
            )
            for spec in trade_specs
            if spec.kind in {"InflationSwap", "InflationCapFloor"}
            and isinstance(spec.trade.product, (InflationSwap, InflationCapFloor))
        }
        if not needed:
            return {}
        market_file: Path | None = None
        ore_path_txt = getattr(snapshot.config.source_meta, "path", "") or ""
        if ore_path_txt:
            try:
                ore_path = Path(ore_path_txt).resolve()
                _, _, market_data_file, _, _ = self._ore_snapshot_mod._resolve_ore_run_files(ore_path)
                market_file = Path(market_data_file)
            except Exception:
                market_file = None
        curves: Dict[Tuple[str, str], Any] = {}
        if market_file is not None and market_file.exists():
            for index_name, curve_type in sorted(needed):
                curves[(index_name, curve_type)] = self._inflation_mod.load_inflation_curve_from_market_data(
                    market_file,
                    snapshot.config.asof,
                    index_name,
                    curve_type=curve_type,
                )
        return curves

    def _extract_inputs(self, snapshot: XVASnapshot, mapped: MappedInputs) -> _PythonLgmInputs:
        """Resolve all model inputs from the snapshot and mapped inputs.

        Handles both the ORE-backed input regime (simulation.xml present, ORE
        output artefacts optionally available) and the lightweight-dataclass
        regime (raw_quotes only).  Classifies portfolio trades, builds or loads
        discount/forward curves, parses LGM calibration parameters, assembles
        the hazard-rate term structures, and returns a fully-populated
        :class:`_PythonLgmInputs` ready for simulation.
        """
        snapshot_key = snapshot.stable_key()
        cached_inputs = self._extract_inputs_cache.get(snapshot_key)
        if cached_inputs is not None:
            return cached_inputs
        xml = dict(snapshot.config.xml_buffers)
        xml.update(mapped.xml_buffers)
        model_ccy = snapshot.config.base_currency.upper()

        # There are two supported input regimes here:
        # 1. An ORE-backed snapshot with simulation.xml / todaysmarket.xml and,
        #    ideally, output artifacts like curves.csv and calibration.xml.
        # 2. A lightweight dataclass snapshot with only raw quotes, where we
        #    intentionally fall back to a simplified market-overlay build.
        #
        # The fragile case is "almost ORE-backed": if an ore.xml case is supplied
        # but the key XML buffers are missing, silent fallback gives plausible but
        # misleading numbers. Treat that as an input incompatibility instead.
        if self._is_ore_case_snapshot(snapshot) and "simulation.xml" not in xml:
            raise EngineRunError(
                "PythonLgmAdapter requires 'simulation.xml' in snapshot.config.xml_buffers "
                "for ORE-backed snapshots. Fix: load the snapshot with XVALoader.from_files(...) "
                "from the full ORE Input directory, or include simulation.xml explicitly in xml_buffers."
            )

        lgm_params, param_source = self._parse_model_params(xml, model_ccy, snapshot)
        valuation_times, observation_times, observation_dates, grid_source = self._build_exposure_grid(snapshot, xml)
        mpor = _resolve_mpor_config(snapshot, xml)

        market_cache_key = snapshot.market.raw_quotes
        overlay = self._market_overlay_cache.get(market_cache_key)
        if overlay is None:
            overlay = lgm_market._parse_market_overlay(snapshot.market.raw_quotes, snapshot.config.asof)
            self._market_overlay_cache[market_cache_key] = overlay
        fx_spots = overlay["fx"]
        fx_forwards = overlay.get("fx_forward", {})
        fx_spots_today = self._fx_today_spots_from_settlement_quotes(
            fx_spots,
            fx_forwards,
            xml.get("conventions.xml", ""),
        )
        fx_vols = overlay.get("fx_vol", {})
        swaption_normal_vols = overlay.get("swaption_normal_vols", {})
        cms_correlations = overlay.get("cms_correlations", {})
        swap_index_forward_tenors = self._parse_swap_index_forward_tenors(xml.get("conventions.xml", ""))
        zero_curves = overlay["zero"]
        named_zero_curves = overlay.get("named_zero", {})
        fwd_curves_raw = overlay.get("fwd", {})
        fwd_curves_by_index = overlay.get("fwd_by_index", {})
        bma_ratio_curves = overlay.get("bma_ratio", {})
        hazards = overlay["hazard"]
        recoveries = overlay["recovery"]
        input_fallbacks: List[str] = []
        strict_family_inputs = str(snapshot.config.params.get("python.strict_ore_inputs", "N")).strip().upper() in {
            "Y",
            "YES",
            "TRUE",
            "1",
        }

        trade_specs, unsupported, ccy_set = self._classify_portfolio_trades(snapshot, mapped)
        inflation_curves = self._load_inflation_curves(snapshot, trade_specs)
        stochastic_fx_pairs = _parse_stochastic_fx_pairs_from_simulation_xml_text(
            xml.get("simulation.xml", ""),
            model_ccy=model_ccy,
            trade_specs=trade_specs,
        )
        if strict_family_inputs:
            for pair in stochastic_fx_pairs:
                pair6 = str(pair).upper().replace("/", "")
                if pair6 and pair6 not in fx_spots and pair6[3:] + pair6[:3] not in fx_spots:
                    input_fallbacks.append(f"missing_fx_spot:{pair6}")
        need_sig = _trade_curve_need_signature(trade_specs, swap_index_forward_tenors)
        needed_tenors_sig, needed_forward_names_sig = _derive_curve_needs_from_signature(*need_sig)
        needed_tenors = {ccy: set(tenors) for ccy, tenors in needed_tenors_sig}
        needed_forward_names = {ccy: set(names) for ccy, names in needed_forward_names_sig}
        market_cache_key = snapshot.market.raw_quotes
        quote_dicts = self._quote_dict_cache.get(market_cache_key)
        if quote_dicts is None:
            quote_dicts = _scan_market_quotes(snapshot.market.raw_quotes)
            self._quote_dict_cache[market_cache_key] = quote_dicts
        strict_ore_inputs = self._is_ore_case_snapshot(snapshot)

        for spec in trade_specs:
            if spec.kind != "FXForward":
                continue
            pair6 = str(spec.trade.product.pair).upper()
            if pair6 not in fx_spots and pair6[3:] + pair6[:3] not in fx_spots:
                input_fallbacks.append(f"missing_fx_spot:{pair6}")
            if pair6 not in fx_vols and pair6[3:] + pair6[:3] not in fx_vols:
                input_fallbacks.append(f"missing_fx_vol:{pair6}")

        curve_payload = self._load_ore_output_curves(snapshot, mapped, trade_specs, bma_ratio_curves=bma_ratio_curves)
        fitted_credit_curves: Dict[str, Dict[str, Any]] = {}
        if curve_payload is not None:
            discount_curves = curve_payload.discount_curves
            discount_curve_dates = curve_payload.discount_curve_dates
            discount_curve_dfs = curve_payload.discount_curve_dfs
            forward_curves = curve_payload.forward_curves
            forward_curves_by_tenor = curve_payload.forward_curves_by_tenor
            forward_curves_by_name = curve_payload.forward_curves_by_name
            xva_discount_curve = curve_payload.xva_discount_curve
            funding_borrow_curve = curve_payload.funding_borrow_curve
            funding_lend_curve = curve_payload.funding_lend_curve
            curve_source = "ore_output_curves"
        else:
            discount_curve_dates = {}
            discount_curve_dfs = {}
            for c in list(ccy_set):
                if c not in zero_curves:
                    input_fallbacks.append(f"missing_zero_curve:{c}")
                    zero_curves.setdefault(c, [(0.0, 0.02), (max(float(snapshot.config.horizon_years), 1.0), 0.02)])
            discount_curves = {}
            forward_curves = {}
            forward_curves_by_tenor = {}
            forward_curves_by_name = {}
            xva_discount_curve = None
            funding_borrow_curve = None
            funding_lend_curve = None
            fitted_curve_mode = str(snapshot.config.params.get("python.curve_fit_mode", "")).strip().lower()
            if not fitted_curve_mode and strict_family_inputs:
                # Strict raw-input ORE runs must build the active configured
                # curves from quotes. The generic market overlay can produce
                # plausible curves while missing configured helper dates,
                # settlement and projection conventions.
                fitted_curve_mode = "ore_fit"
            fitted_curves = None
            if fitted_curve_mode == "ore_fit":
                fitted_curves = self._fit_curves_from_market_quotes(snapshot, trade_specs)
            if fitted_curves is not None:
                discount_curves = fitted_curves.discount_curves
                forward_curves = fitted_curves.forward_curves
                forward_curves_by_tenor = fitted_curves.forward_curves_by_tenor
                forward_curves_by_name = fitted_curves.forward_curves_by_name
                xva_discount_curve = fitted_curves.xva_discount_curve
                funding_borrow_curve = fitted_curves.funding_borrow_curve
                funding_lend_curve = fitted_curves.funding_lend_curve
                fitted_credit_curves = dict(fitted_curves.credit_curves)
                for ccy in sorted(ccy_set):
                    if ccy not in discount_curves and ccy in zero_curves:
                        pts = sorted(zero_curves[ccy], key=lambda x: x[0])
                        if pts:
                            discount_curves[ccy] = self._irs_utils.build_discount_curve_from_zero_rate_pairs(pts)
                    if ccy in discount_curves:
                        forward_curves.setdefault(ccy, discount_curves[ccy])
                        forward_curves_by_tenor.setdefault(ccy, {})
                curve_source = "ore_quote_fit"
            else:
                ore_root = self._ore_root_from_xml(xml.get("ore.xml", ""))
                tm_root = self._todaysmarket_root_from_xml(xml.get("todaysmarket.xml", ""))
                pricing_config_id = (
                    (ore_root.findtext("./Markets/Parameter[@name='pricing']") if ore_root is not None else None)
                    or "default"
                ).strip() or "default"
                discount_source_columns: Dict[str, str] = {}
                if tm_root is not None:
                    for ccy in sorted(ccy_set):
                        try:
                            discount_source_columns[ccy] = self._ore_snapshot_mod._resolve_discount_column(
                                tm_root,
                                pricing_config_id,
                                ccy,
                            )
                        except Exception:
                            discount_source_columns[ccy] = ""
                for ccy, pts in zero_curves.items():
                    preferred_discount_family = lgm_market._curve_family_from_source_column(
                        discount_source_columns.get(ccy, "")
                    )
                    if not preferred_discount_family:
                        tenors = needed_tenors.get(ccy, set())
                        if len(tenors) == 1:
                            preferred_discount_family = sorted(tenors)[0]
                    discount_pts = pts
                    if preferred_discount_family and preferred_discount_family not in ("", "1D", "ON", "O/N"):
                        discount_pts = fwd_curves_raw.get(ccy, {}).get(preferred_discount_family, pts)
                    by_time: Dict[float, List[float]] = {}
                    for t, r in discount_pts:
                        by_time.setdefault(float(t), []).append(float(r))
                    dedup: Dict[float, float] = {}
                    for t, vals in by_time.items():
                        dedup[t] = min(vals, key=lambda x: abs(x))
                    sorted_pts = sorted(dedup.items(), key=lambda x: x[0])
                    if len(sorted_pts) == 1:
                        sorted_pts = [(0.0, sorted_pts[0][1]), (max(float(snapshot.config.horizon_years), 1.0), sorted_pts[0][1])]
                    discount_curves[ccy] = self._irs_utils.build_discount_curve_from_zero_rate_pairs(sorted_pts)
                    fwd_pts = []
                    buckets: Mapping[str, List[Tuple[float, float]]] = fwd_curves_raw.get(ccy, {})
                    index_buckets: Mapping[str, List[Tuple[float, float]]] = fwd_curves_by_index.get(ccy, {})
                    tenor_curves: Dict[str, Callable[[float], float]] = {}
                    for tenor_key, bucket_pts in buckets.items():
                        tenor_by_t: Dict[float, List[float]] = {}
                        for t, r in bucket_pts:
                            tenor_by_t.setdefault(float(t), []).append(float(r))
                        if tenor_by_t:
                            pts_tenor = sorted(
                                ((t, min(vals, key=lambda x: abs(x))) for t, vals in tenor_by_t.items()),
                                key=lambda x: x[0],
                            )
                            if len(pts_tenor) == 1:
                                pts_tenor = [(0.0, pts_tenor[0][1]), (max(float(snapshot.config.horizon_years), 1.0), pts_tenor[0][1])]
                            tenor_curves[tenor_key.upper()] = self._irs_utils.build_discount_curve_from_zero_rate_pairs(pts_tenor)
                    if buckets:
                        merged_by_t: Dict[float, List[float]] = {}
                        for bucket_pts in buckets.values():
                            for t, r in bucket_pts:
                                merged_by_t.setdefault(float(t), []).append(float(r))
                        if merged_by_t:
                            fwd_pts = [(t, min(vals, key=lambda x: abs(x))) for t, vals in merged_by_t.items()]
                    if fwd_pts:
                        fwd_by_t: Dict[float, float] = {}
                        for t, r in fwd_pts:
                            fwd_by_t[float(t)] = float(r)
                        sp = sorted(fwd_by_t.items(), key=lambda x: x[0])
                        if len(sp) == 1:
                            sp = [(0.0, sp[0][1]), (max(float(snapshot.config.horizon_years), 1.0), sp[0][1])]
                        forward_curves[ccy] = self._irs_utils.build_discount_curve_from_zero_rate_pairs(sp)
                    else:
                        forward_curves[ccy] = discount_curves[ccy]
                    forward_curves_by_tenor[ccy] = tenor_curves
                    for index_name, bucket_pts in index_buckets.items():
                        by_time: Dict[float, List[float]] = {}
                        for t, r in bucket_pts:
                            by_time.setdefault(float(t), []).append(float(r))
                        if by_time:
                            pts_index = sorted(
                                ((t, min(vals, key=lambda x: abs(x))) for t, vals in by_time.items()),
                                key=lambda x: x[0],
                            )
                            if len(pts_index) == 1:
                                pts_index = [
                                    (0.0, pts_index[0][1]),
                                    (max(float(snapshot.config.horizon_years), 1.0), pts_index[0][1]),
                                ]
                            forward_curves_by_name[index_name.upper()] = self._irs_utils.build_discount_curve_from_zero_rate_pairs(
                                pts_index
                            )
                for index_name, tenor in swap_index_forward_tenors.items():
                    index_ccy = index_name.split("-", 1)[0].upper()
                    curve = forward_curves_by_tenor.get(index_ccy, {}).get(str(tenor).upper())
                    if curve is not None:
                        forward_curves_by_name.setdefault(index_name.upper(), curve)
                # A vanilla IRS already carries its index tenor in the product
                # data (for example EUR-EURIBOR-6M). Some ORE conventions files
                # define the matching <Swap> convention but omit a <SwapIndex>
                # alias, so the generic market-overlay builder above cannot
                # create this name mapping from conventions alone.
                for spec in trade_specs:
                    if spec.kind != "IRS" or not isinstance(spec.legs, dict):
                        continue
                    ccy = str(spec.ccy).upper()
                    index_name = str(spec.legs.get("float_index", "")).strip().upper()
                    tenor = _normalize_forward_tenor_family(
                        str(spec.legs.get("float_index_tenor", "")).strip().upper()
                    )
                    curve = forward_curves_by_tenor.get(ccy, {}).get(tenor)
                    if index_name and curve is not None:
                        forward_curves_by_name.setdefault(index_name, curve)
                for ccy, names in needed_forward_names.items():
                    for index_name in sorted(names):
                        family = _forward_index_family(index_name, swap_index_forward_tenors)
                        if not family:
                            continue
                        index_quotes = [
                            q
                            for q in quote_dicts
                            if lgm_market._quote_matches_forward_curve(str(q["key"]), ccy, family, index_name=index_name)
                        ]
                        if not index_quotes:
                            continue
                        payload = self._ore_snapshot_mod.fit_discount_curves_from_programmatic_quotes(
                            snapshot.config.asof,
                            index_quotes,
                            fit_method="bootstrap_mm_irs_v1",
                        ).get(ccy)
                        if not payload:
                            continue
                        forward_curves_by_name[index_name.upper()] = self._ore_snapshot_mod.build_discount_curve_from_discount_pairs(
                            list(zip(payload["times"], payload["dfs"]))
                        )
                for ccy, names in needed_forward_names.items():
                    for index_name in sorted(names):
                        payload = named_zero_curves.get(index_name)
                        if not payload:
                            continue
                        forward_curves_by_name[index_name] = self._irs_utils.build_discount_curve_from_zero_rate_pairs(
                            sorted(payload, key=lambda x: x[0])
                        )
                for ccy, pts in bma_ratio_curves.items():
                    if not pts:
                        continue
                    by_time: Dict[float, List[float]] = {}
                    for t, r in pts:
                        by_time.setdefault(float(t), []).append(float(r))
                    ratio_pts = sorted(
                        ((t, min(vals, key=lambda x: abs(x))) for t, vals in by_time.items()),
                        key=lambda x: x[0],
                    )
                    if len(ratio_pts) == 1:
                        ratio_pts = [
                            (0.0, ratio_pts[0][1]),
                            (max(float(snapshot.config.horizon_years), 1.0), ratio_pts[0][1]),
                        ]
                    ratio_times = np.asarray([float(t) for t, _ in ratio_pts], dtype=float)
                    ratio_vals = np.asarray([float(v) for _, v in ratio_pts], dtype=float)
                    libor_curve = (
                        forward_curves_by_name.get(f"{ccy.upper()}-LIBOR-3M")
                        or forward_curves_by_tenor.get(ccy.upper(), {}).get("3M")
                        or forward_curves.get(ccy.upper(), discount_curves.get(ccy.upper()))
                    )
                    if libor_curve is None:
                        continue

                    bma_curve = _build_bma_proxy_curve(libor_curve, ratio_times, ratio_vals)
                    forward_curves_by_name[f"{ccy.upper()}-SIFMA"] = bma_curve
                    forward_curves_by_name[f"{ccy.upper()}-BMA"] = bma_curve
                curve_source = "market_overlay"

        runtime = snapshot.config.runtime
        xva_cfg = runtime.xva_analytic if runtime is not None else None
        borrow_curve_name = (
            str(xva_cfg.fva_borrowing_curve)
            if xva_cfg is not None and xva_cfg.fva_borrowing_curve
            else str(snapshot.config.params.get("xva.fvaBorrowingCurve", "")).strip()
        )
        lend_curve_name = (
            str(xva_cfg.fva_lending_curve)
            if xva_cfg is not None and xva_cfg.fva_lending_curve
            else str(snapshot.config.params.get("xva.fvaLendingCurve", "")).strip()
        )
        if funding_borrow_curve is None and borrow_curve_name and borrow_curve_name in named_zero_curves:
            funding_borrow_curve = self._irs_utils.build_discount_curve_from_zero_rate_pairs(
                sorted(named_zero_curves[borrow_curve_name], key=lambda x: x[0])
            )
        if funding_lend_curve is None and lend_curve_name and lend_curve_name in named_zero_curves:
            funding_lend_curve = self._irs_utils.build_discount_curve_from_zero_rate_pairs(
                sorted(named_zero_curves[lend_curve_name], key=lambda x: x[0])
            )

        (
            discount_curves,
            forward_curves,
            forward_curves_by_tenor,
            forward_curves_by_name,
            xva_discount_curve,
        ) = lgm_market._apply_curve_node_shocks(
            snapshot,
            discount_curves,
            forward_curves,
            forward_curves_by_tenor,
            forward_curves_by_name,
            xva_discount_curve,
        )
        if curve_source == "ore_quote_fit":
            # Trade/event times use the simulation clock (ORE defaults to
            # Actual/Actual), while raw-quote term structures use the
            # YieldCurveDayCounter from curveconfig.xml (A365 for the bounded
            # EUR/USD/GBP cases). Convert through calendar dates at the curve
            # boundary; querying A365 nodes with Actual/Actual times shifts
            # early USD3M forwards by about 0.30 bp in leap years.
            curve_config_root = None
            try:
                curve_config_root = ET.fromstring(xml.get("curveconfig.xml", ""))
            except ET.ParseError:
                pass
            curve_day_counter_by_id = {
                (node.findtext("./CurveId") or "").strip().upper(): (
                    node.findtext("./YieldCurveDayCounter") or "A365F"
                )
                for node in (curve_config_root.findall("./YieldCurves/YieldCurve") if curve_config_root is not None else [])
            }
            ore_root = self._ore_root_from_xml(xml.get("ore.xml", ""))
            tm_root = self._todaysmarket_root_from_xml(xml.get("todaysmarket.xml", ""))
            pricing_config_id = (
                (ore_root.findtext("./Markets/Parameter[@name='pricing']") if ore_root is not None else None)
                or "default"
            ).strip() or "default"
            sim_config_id = (
                (ore_root.findtext("./Markets/Parameter[@name='simulation']") if ore_root is not None else None)
                or pricing_config_id
            ).strip() or pricing_config_id

            def curve_id_for_handle(config_id: str, section_key: str, section_tag: str, key: str) -> str:
                if tm_root is None:
                    return ""
                try:
                    section_id = self._ore_snapshot_mod._resolve_todaysmarket_section_id(
                        tm_root, config_id, section_key, section_tag
                    )
                    section = tm_root.find(f"./{section_tag}[@id='{section_id}']") if section_id else None
                    handle = section.findtext(key) if section is not None else None
                    return str(handle or "").strip().split("/")[-1].upper()
                except Exception:
                    return ""

            def curve_day_counter(curve_id: str, fallback: str = "A365F") -> str:
                return curve_day_counter_by_id.get(str(curve_id).strip().upper(), fallback)

            asof_date = datetime.strptime(self._normalized_asof(snapshot), "%Y-%m-%d").date()
            model_day_counter = self._day_counter_from_sim_xml(xml.get("simulation.xml", ""))
            curve_time_cache: Dict[Tuple[float, str], float] = {}

            def model_date_from_time(model_time: float) -> date:
                approximate_days = int(round(float(model_time) * 365.25))
                approximate_date = asof_date + timedelta(days=approximate_days)
                candidates = (approximate_date + timedelta(days=offset) for offset in range(-2, 3))
                return min(
                    candidates,
                    key=lambda candidate: abs(
                        self._irs_utils._time_from_dates(asof_date, candidate, model_day_counter)
                        - float(model_time)
                    ),
                )

            def curve_time_from_model_time(model_time: float, curve_dc: str) -> float:
                key = (float(model_time), str(curve_dc).upper())
                if key in curve_time_cache:
                    return curve_time_cache[key]
                event_date = model_date_from_time(model_time)
                result_time = float(self._irs_utils._time_from_dates(asof_date, event_date, curve_dc))
                curve_time_cache[key] = result_time
                return result_time

            def curve_in_model_time(curve: Callable[[float], float] | None, curve_dc: str):
                if curve is None:
                    return None

                def evaluate(model_time: float) -> float:
                    return float(curve(curve_time_from_model_time(float(model_time), curve_dc)))

                # Preserve the target curve's own time axis for ORE-style
                # simulated-curve interpolation (whose knots are fixed at asof).
                evaluate.curve_day_counter = str(curve_dc)  # type: ignore[attr-defined]
                evaluate.model_day_counter = str(model_day_counter)  # type: ignore[attr-defined]
                return evaluate

            discount_curve_ids = {
                ccy: curve_id_for_handle(
                    pricing_config_id,
                    "DiscountingCurvesId",
                    "DiscountingCurves",
                    f"./DiscountingCurve[@currency='{ccy.upper()}']",
                )
                for ccy in discount_curves
            }
            discount_curve_dcs = {
                ccy: curve_day_counter(discount_curve_ids.get(ccy, "")) for ccy in discount_curves
            }

            def index_curve_day_counter(index_name: str) -> str:
                ccy = str(index_name).split("-", 1)[0].upper()
                curve_id = curve_id_for_handle(
                    sim_config_id,
                    "IndexForwardingCurvesId",
                    "IndexForwardingCurves",
                    f"./Index[@name='{index_name}']",
                )
                return curve_day_counter(curve_id, discount_curve_dcs.get(ccy, "A365F"))

            def tenor_curve_day_counter(ccy: str, tenor: str) -> str:
                names = {
                    str(spec.legs.get("float_index", "")).strip().upper()
                    for spec in trade_specs
                    if spec.kind == "IRS"
                    and spec.ccy.upper() == ccy.upper()
                    and spec.legs is not None
                    and _normalize_forward_tenor_family(
                        str(spec.legs.get("float_index_tenor", "")).upper()
                    ) == tenor
                }
                names.update(
                    name
                    for name, mapped_tenor in swap_index_forward_tenors.items()
                    if name.startswith(ccy.upper() + "-")
                    and _normalize_forward_tenor_family(mapped_tenor) == tenor
                )
                if names:
                    return index_curve_day_counter(sorted(names)[0])
                return discount_curve_dcs.get(ccy, "A365F")

            discount_curves = {
                ccy: curve_in_model_time(curve, discount_curve_dcs.get(ccy, "A365F"))
                for ccy, curve in discount_curves.items()
            }
            forward_curves_by_name = {
                name: curve_in_model_time(curve, index_curve_day_counter(name))
                for name, curve in forward_curves_by_name.items()
            }
            forward_curves_by_tenor = {
                ccy: {
                    tenor: curve_in_model_time(
                        curve, tenor_curve_day_counter(ccy, tenor)
                    )
                    for tenor, curve in curves.items()
                }
                for ccy, curves in forward_curves_by_tenor.items()
            }
            forward_curves = {
                ccy: curve_in_model_time(
                    curve,
                    tenor_curve_day_counter(
                        ccy,
                        sorted(forward_curves_by_tenor.get(ccy, {}))[0]
                        if forward_curves_by_tenor.get(ccy)
                        else "",
                    ),
                )
                for ccy, curve in forward_curves.items()
            }

            # ORE's ScenarioSimMarket does not keep the original index curve
            # interpolation. It samples each configured index at the common
            # YieldCurves/Configuration tenor dates, then rebuilds a log-linear
            # discount curve on the index's own day-counter time axis. Keep this
            # exposure-only representation separate from the raw fitted curves
            # used above for trade calibration and standalone marks.
            simulation_forward_curves_by_name: Dict[str, Callable[[float], float]] = {}
            try:
                sim_root = ET.fromstring(xml.get("simulation.xml", ""))
                curve_configs = sim_root.findall("./Market/YieldCurves/Configuration")
                if not curve_configs:
                    curve_configs = sim_root.findall("./Simulation/Market/YieldCurves/Configuration")
                default_curve_config = next(
                    (node for node in curve_configs if not node.get("curve")), None
                )
                curve_tenors: Dict[str, List[str]] = {}
                for node in curve_configs:
                    curve_key = str(node.get("curve", "")).strip().upper()
                    node_tenors = [
                        part.strip().upper()
                        for part in (node.findtext("./Tenors") or "").split(",")
                        if part.strip()
                    ]
                    if curve_key:
                        curve_tenors[curve_key] = node_tenors
                sim_tenors = [
                    part.strip().upper()
                    for part in (
                        default_curve_config.findtext("./Tenors") if default_curve_config is not None else ""
                    ).split(",")
                    if part.strip()
                ]
                sim_interpolation = (
                    (default_curve_config.findtext("./Interpolation") if default_curve_config is not None else None)
                    or "LogLinear"
                ).strip().lower()
                sim_extrapolation = (
                    (default_curve_config.findtext("./Extrapolation") if default_curve_config is not None else None)
                    or "FlatFwd"
                ).strip().lower()
                if sim_extrapolation in {"y", "yes", "true", "1", "n", "no", "false", "0"}:
                    # ORE keeps this legacy boolean spelling as FlatFwd.
                    sim_extrapolation = "flatfwd"
                sim_index_names = {
                    (node.text or "").strip().upper()
                    for node in sim_root.findall("./Market/Indices/Index")
                    if (node.text or "").strip()
                }
                if sim_index_names and not sim_tenors and not any(curve_tenors.values()):
                    raise EngineRunError(
                        "ScenarioSimMarket has configured indices but no index-curve tenor grid"
                    )
                if (
                    (sim_tenors or any(curve_tenors.values()))
                    and sim_index_names
                    and sim_interpolation not in {"loglinear", "linearzero"}
                ):
                    raise EngineRunError(
                        f"Unsupported ScenarioSimMarket index interpolation '{sim_interpolation}'"
                    )
                if sim_extrapolation not in {"flatfwd", "flatzero"}:
                    raise EngineRunError(
                        f"Unsupported ScenarioSimMarket index extrapolation '{sim_extrapolation}'"
                    )

                def add_period(start: date, token: str) -> date:
                    match = re.fullmatch(r"([0-9]+)([DWMY])", token)
                    if match is None:
                        raise EngineRunError(
                            f"Unsupported ScenarioSimMarket index tenor '{token}'"
                        )
                    amount, unit = int(match.group(1)), match.group(2)
                    if unit == "D":
                        return start + timedelta(days=amount)
                    if unit == "W":
                        return start + timedelta(days=7 * amount)
                    months = amount * (12 if unit == "Y" else 1)
                    month_index = start.year * 12 + (start.month - 1) + months
                    year, month = divmod(month_index, 12)
                    month += 1
                    day = min(start.day, calendar.monthrange(year, month)[1])
                    return date(year, month, day)

                for index_name in sorted(sim_index_names):
                    source_curve = forward_curves_by_name.get(index_name)
                    if source_curve is None:
                        continue
                    index_tenors = curve_tenors.get(index_name, sim_tenors)
                    if not index_tenors:
                        raise EngineRunError(
                            f"ScenarioSimMarket has no tenor grid for configured index '{index_name}'"
                        )
                    index_dc = index_curve_day_counter(index_name)
                    node_x = [0.0]
                    node_y = [1.0]
                    for tenor in index_tenors:
                        node_date = add_period(asof_date, tenor)
                        model_t = self._irs_utils._time_from_dates(asof_date, node_date, model_day_counter)
                        curve_t = self._irs_utils._time_from_dates(asof_date, node_date, index_dc)
                        node_x.append(float(curve_t))
                        node_y.append(max(float(source_curve(model_t)), 1.0e-18))
                    order = np.argsort(np.asarray(node_x, dtype=float))
                    knot_times = np.asarray(node_x, dtype=float)[order]
                    knot_dfs = np.asarray(node_y, dtype=float)[order]
                    log_dfs = np.log(knot_dfs)

                    def make_sim_curve(
                        x: np.ndarray,
                        ylog: np.ndarray,
                        *,
                        day_counter: str,
                        interpolation: str,
                        extrapolation: str,
                    ):
                        def evaluate(model_t: float) -> float:
                            event_date = model_date_from_time(float(model_t))
                            t_curve = float(self._irs_utils._time_from_dates(asof_date, event_date, day_counter))
                            if interpolation == "linearzero":
                                zeros = -ylog[1:] / np.maximum(x[1:], 1.0e-16)
                                if t_curve >= x[-1]:
                                    if extrapolation == "flatzero":
                                        return math.exp(-float(zeros[-1]) * t_curve)
                                    zero_slope = float((zeros[-1] - zeros[-2]) / (x[-1] - x[-2]))
                                    fwd_last = float(zeros[-1] + x[-1] * zero_slope)
                                    return math.exp(
                                        -float(zeros[-1]) * x[-1] - fwd_last * (t_curve - x[-1])
                                    )
                                zero = float(np.interp(t_curve, x[1:], zeros))
                                return math.exp(-zero * t_curve)
                            if t_curve <= x[0]:
                                return 1.0
                            if t_curve >= x[-1]:
                                if extrapolation == "flatzero":
                                    z = -ylog[-1] / max(x[-1], 1.0e-16)
                                    return math.exp(-z * t_curve)
                                slope = (ylog[-1] - ylog[-2]) / (x[-1] - x[-2])
                                return math.exp(ylog[-1] + slope * (t_curve - x[-1]))
                            return math.exp(float(np.interp(t_curve, x, ylog)))

                        evaluate.curve_day_counter = day_counter  # type: ignore[attr-defined]
                        evaluate.model_day_counter = model_day_counter  # type: ignore[attr-defined]
                        return evaluate

                    simulation_forward_curves_by_name[index_name] = make_sim_curve(
                        knot_times,
                        log_dfs,
                        day_counter=index_dc,
                        interpolation=sim_interpolation,
                        extrapolation=sim_extrapolation,
                    )
            except ET.ParseError as exc:
                raise EngineRunError(f"Invalid simulation.xml while building simulation index curves: {exc}") from exc
            base_dc = discount_curve_dcs.get(model_ccy.upper(), "A365F")
            xva_discount_curve = curve_in_model_time(xva_discount_curve, base_dc)
            funding_borrow_curve = curve_in_model_time(funding_borrow_curve, base_dc)
            funding_lend_curve = curve_in_model_time(funding_lend_curve, base_dc)
        if strict_ore_inputs and strict_family_inputs:
            input_fallbacks.extend(
                _strict_missing_forward_curve_reasons(
                    needed_forward_names,
                    forward_curves_by_tenor,
                    forward_curves_by_name,
                    swap_index_forward_tenors,
                    bma_ratio_curves,
                )
            )

        calibrated_specs: List[_TradeSpec] = []
        frozen_spreads = snapshot.config.params.get("python.frozen_float_spreads", {})
        for spec in trade_specs:
            if spec.kind != "IRS" or spec.legs is None:
                calibrated_specs.append(spec)
                continue
            coupons = np.asarray(spec.legs.get("float_coupon", []), dtype=float)
            if coupons.size == 0 or np.allclose(coupons, 0.0):
                calibrated_specs.append(spec)
                continue
            frozen = None
            if isinstance(frozen_spreads, dict):
                frozen = frozen_spreads.get(spec.trade.trade_id)
            if frozen is not None:
                arr = np.asarray(frozen, dtype=float)
                if arr.size == coupons.size:
                    legs = {k: np.array(v, copy=True) for k, v in spec.legs.items()}
                    legs["float_spread"] = arr.copy()
                    calibrated_specs.append(
                        _TradeSpec(
                            trade=spec.trade,
                            kind=spec.kind,
                            notional=spec.notional,
                            ccy=spec.ccy,
                            legs=legs,
                        )
                    )
                    continue
            fwd_tenor = str(spec.legs.get("float_index_tenor", "")).upper()
            p_fwd = forward_curves_by_tenor.get(spec.ccy, {}).get(
                _normalize_forward_tenor_family(fwd_tenor),
                forward_curves.get(spec.ccy, discount_curves.get(spec.ccy)),
            )
            if p_fwd is None:
                calibrated_specs.append(spec)
                continue
            calibrated_specs.append(
                _TradeSpec(
                    trade=spec.trade,
                    kind=spec.kind,
                    notional=spec.notional,
                    ccy=spec.ccy,
                    legs=self._irs_utils.calibrate_float_spreads_from_coupon(spec.legs, p_fwd, t0=0.0),
                )
            )
        trade_specs = calibrated_specs

        if valuation_times.size < 2:
            valuation_times = np.array([0.0, max(float(snapshot.config.horizon_years), 1.0)], dtype=float)

        if self._is_ore_case_snapshot(snapshot) and mpor.closeout_lag_period:
            closeout_times = _build_ore_calendar_closeout_times(
                valuation_times,
                observation_dates,
                self._normalized_asof(snapshot),
                mpor.closeout_lag_period,
                mpor.mpor_years,
                xml.get("simulation.xml", ""),
                self._irs_utils,
            )
            observation_closeout_times = _build_ore_calendar_closeout_times(
                observation_times,
                observation_dates,
                self._normalized_asof(snapshot),
                mpor.closeout_lag_period,
                mpor.mpor_years,
                xml.get("simulation.xml", ""),
                self._irs_utils,
            )
        else:
            closeout_times = _build_sticky_closeout_times(valuation_times, mpor.mpor_years)
            observation_closeout_times = _build_sticky_closeout_times(observation_times, mpor.mpor_years)
        times = np.asarray(
            sorted(set(float(x) for x in np.concatenate((valuation_times, closeout_times)))),
            dtype=float,
        )

        hazard_times, hazard_rates, recovery_rates = self._build_hazard_rates(snapshot, hazards, recoveries)
        survival_curves = self._build_survival_curves(snapshot, hazard_times, hazard_rates)
        # Configured CDS helpers are bootstrapped from the same raw quote and
        # convention inputs as the yield curves. They override the simplified
        # spread/LGD proxy only for aliases whose active ORE curve is a
        # configured SpreadCDS curve.
        for name, credit_curve in fitted_credit_curves.items():
            key = str(name).upper()
            survival_curves[key] = credit_curve["survival_curve"]
            hazard_times[key] = np.asarray(credit_curve["hazard_times"], dtype=float)
            hazard_rates[key] = np.asarray(credit_curve["hazard_rates"], dtype=float)
            recovery_rates[key] = float(credit_curve["recovery_rate"])
        own_name = _own_name_from_runtime(snapshot).upper()
        if runtime := snapshot.config.runtime:
            xva = runtime.xva_analytic
            if xva.fva_borrowing_curve and _market_yield_spread(snapshot, model_ccy, xva.fva_borrowing_curve) is None:
                input_fallbacks.append(f"missing_funding_borrow_spread:{xva.fva_borrowing_curve}")
            if xva.fva_lending_curve and _market_yield_spread(snapshot, model_ccy, xva.fva_lending_curve) is None:
                input_fallbacks.append(f"missing_funding_lend_spread:{xva.fva_lending_curve}")
        if strict_ore_inputs and input_fallbacks:
            raise EngineRunError(
                "ORE-backed Python parity run is missing required market inputs and would fall back to synthetic assumptions: "
                + ", ".join(sorted(set(input_fallbacks)))
            )

        result = _PythonLgmInputs(
            asof=_normalize_asof_date(snapshot.config.asof),
            times=times,
            valuation_times=valuation_times,
            observation_times=observation_times,
            observation_dates=observation_dates,
            observation_closeout_times=observation_closeout_times,
            discount_curves=discount_curves,
            discount_curve_dates=discount_curve_dates,
            discount_curve_dfs=discount_curve_dfs,
            forward_curves=forward_curves,
            forward_curves_by_tenor=forward_curves_by_tenor,
            forward_curves_by_name=forward_curves_by_name,
            simulation_forward_curves_by_name=simulation_forward_curves_by_name if curve_source == "ore_quote_fit" else {},
            swap_index_forward_tenors=swap_index_forward_tenors,
            inflation_curves=inflation_curves,
            xva_discount_curve=xva_discount_curve,
            funding_borrow_curve=funding_borrow_curve,
            funding_lend_curve=funding_lend_curve,
            survival_curves=survival_curves,
            hazard_times=hazard_times,
            hazard_rates=hazard_rates,
            recovery_rates=recovery_rates,
            lgm_params=lgm_params,
            model_ccy=model_ccy,
            seed=int(snapshot.config.runtime.simulation.seed) if snapshot.config.runtime else 42,
            fx_spots=fx_spots,
            fx_spots_today=fx_spots_today,
            fx_forwards=fx_forwards,
            fx_vols=fx_vols,
            swaption_normal_vols=swaption_normal_vols,
            cms_correlations=cms_correlations,
            stochastic_fx_pairs=stochastic_fx_pairs,
            torch_device=(
                str(snapshot.config.params.get("python.torch_device", snapshot.config.params.get("python.device", ""))).strip().lower()
                or None
            ),
            trade_specs=tuple(trade_specs),
            unsupported=tuple(unsupported),
            mpor=mpor,
            input_provenance={
                "model_params": param_source,
                "market": curve_source,
                "grid": grid_source,
                "portfolio": "dataclass",
                "mpor": mpor.source,
            },
            input_fallbacks=tuple(sorted(set(input_fallbacks))),
        )
        self._extract_inputs_cache[snapshot_key] = result
        if len(self._extract_inputs_cache) > 16:
            self._extract_inputs_cache.pop(next(iter(self._extract_inputs_cache)))
        return result

    def _load_ore_output_curves(
        self,
        snapshot: XVASnapshot,
        mapped: MappedInputs,
        trade_specs: Sequence[_TradeSpec],
        *,
        bma_ratio_curves: Mapping[str, Sequence[Tuple[float, float]]] | None = None,
    ) -> Optional[_CurveBundle]:
        """Build discount, forward, and funding curves from ORE output artefacts.

        Reads ``curves.csv`` from the ORE output directory, resolves the
        relevant column names from ``todaysmarket.xml`` and ``ore.xml``, and
        constructs callable discount-factor curves for all required currencies.
        Returns ``None`` if the artefacts are absent, the feature is disabled,
        or the snapshot does not point to a full ORE directory.
        """
        if str(snapshot.config.params.get("python.use_ore_output_curves", "N")).strip().upper() in ("N", "FALSE", "0", ""):
            return None
        ore_path_txt = getattr(snapshot.config.source_meta, "path", "") or ""
        if not ore_path_txt:
            return None
        ore_path = Path(ore_path_txt).resolve()
        if ore_path.suffix.lower() != ".xml" or not ore_path.exists():
            return None

        curves_csv = (ore_path.parent.parent / snapshot.config.params.get("outputPath", "Output") / "curves.csv").resolve()
        if not curves_csv.exists():
            return None

        todaysmarket_xml = mapped.xml_buffers.get("todaysmarket.xml")
        simulation_xml = mapped.xml_buffers.get("simulation.xml")
        if not todaysmarket_xml or not simulation_xml:
            raise EngineRunError(
                "ORE output curves were found, but PythonLgmAdapter cannot consume them because "
                "'todaysmarket.xml' or 'simulation.xml' is missing from xml_buffers. "
                f"Fix: load the full ORE case rooted at '{ore_path.parent}' so both input XML files are available."
            )

        try:
            ore_root = ET.parse(ore_path).getroot()
            tm_root = self._todaysmarket_root_from_xml(todaysmarket_xml)
            if tm_root is None:
                raise EngineRunError("todaysmarket.xml is empty; cannot resolve ORE output curves.")
            sim_config_id = snapshot.config.params.get("market.simulation", "default")
            pricing_config_id = str(snapshot.config.params.get("market.pricing", "")).strip()
            if not pricing_config_id:
                curves_analytic = ore_root.find("./Analytics/Analytic[@type='curves']")
                if curves_analytic is not None:
                    curves_cfg_params = {
                        n.attrib.get("name", ""): (n.text or "").strip()
                        for n in curves_analytic.findall("./Parameter")
                    }
                    pricing_config_id = curves_cfg_params.get("configuration", "default")
                else:
                    pricing_config_id = "default"
            model_day_counter = self._day_counter_from_sim_xml(simulation_xml)
            ccy_set = {snapshot.config.base_currency.upper()}
            for spec in trade_specs:
                ccy_set.add(spec.ccy.upper())
                if spec.kind == "RateSwap" and isinstance(spec.legs, dict):
                    ccy_set.update(_rate_leg_currencies(spec.legs, spec.ccy))

            discount_meta = {
                ccy: {
                    "curve_id": "",
                    "source_column": self._ore_snapshot_mod._resolve_discount_column(tm_root, pricing_config_id, ccy),
                }
                for ccy in sorted(ccy_set)
            }
            xva_discount_meta = {
                ccy: {
                    "curve_id": "",
                    "source_column": self._ore_snapshot_mod._resolve_discount_column(tm_root, sim_config_id, ccy),
                }
                for ccy in sorted(ccy_set)
            }
            xva_params = {
                n.attrib.get("name", ""): (n.text or "").strip()
                for n in ore_root.findall("./Analytics/Analytic[@type='xva']/Parameter")
            }
            requested_columns = {meta["source_column"] for meta in discount_meta.values()}
            requested_columns.update(meta["source_column"] for meta in xva_discount_meta.values())
            forward_specs: Dict[str, Dict[str, str]] = {}
            forward_names: set[str] = set()
            swap_index_forward_tenors = self._parse_swap_index_forward_tenors(mapped.xml_buffers.get("conventions.xml", ""))
            capfloor_proxy_sources: Dict[str, str] = {}
            curveconfig_xml = mapped.xml_buffers.get("curveconfig.xml", "")
            if curveconfig_xml:
                try:
                    curveconfig_root = ET.fromstring(curveconfig_xml)
                    for node in curveconfig_root.findall("./CapFloorVolatilities/CapFloorVolatility"):
                        curve_id = (node.findtext("./CurveId") or "").strip().upper()
                        source_index = (node.findtext("./ProxyConfig/Source/Index") or "").strip()
                        if curve_id and source_index:
                            capfloor_proxy_sources[curve_id] = source_index
                except ET.ParseError:
                    capfloor_proxy_sources = {}
            for spec in trade_specs:
                if spec.kind == "CapFloor" and isinstance(spec.sticky_state, dict):
                    index_name = str(spec.sticky_state.get("index_name", "")).strip()
                    if index_name:
                        requested_columns.add(index_name)
                        forward_names.add(index_name.upper())
                        source_index = capfloor_proxy_sources.get(index_name.upper(), "").strip()
                        if source_index:
                            requested_columns.add(source_index)
                            forward_names.add(source_index.upper())
                    continue
                if spec.kind != "IRS" or spec.legs is None:
                    if spec.kind != "RateSwap" or spec.legs is None:
                        continue
                    for leg in spec.legs.get("rate_legs", []):
                        for field in ("index_name", "index_name_1", "index_name_2"):
                            index_name = str(leg.get(field, "")).strip()
                            if index_name:
                                mapped_tenor = swap_index_forward_tenors.get(index_name.upper(), "")
                                if mapped_tenor:
                                    underlying_index = _default_index_for_ccy_tenor(str(leg.get("ccy", spec.ccy)), mapped_tenor)
                                    requested_columns.add(underlying_index)
                                    forward_specs.setdefault(str(leg.get("ccy", spec.ccy)).upper(), {})[
                                        _normalize_forward_tenor_family(mapped_tenor)
                                    ] = underlying_index
                                elif not _is_bma_sifma_index(index_name):
                                    requested_columns.add(index_name)
                                forward_names.add(index_name.upper())
                    continue
                index_name = str(spec.legs.get("float_index", "")).strip()
                tenor_key = str(spec.legs.get("float_index_tenor", "")).upper()
                if index_name:
                    if not _is_bma_sifma_index(index_name):
                        requested_columns.add(index_name)
                    forward_names.add(index_name.upper())
                if not index_name or not tenor_key:
                    continue
                forward_specs.setdefault(spec.ccy, {})[tenor_key] = index_name

            xva_ccy = snapshot.config.base_currency.upper()
            xva_curve_name = xva_discount_meta.get(xva_ccy, {}).get("source_column")
            runtime = snapshot.config.runtime
            if runtime is not None:
                lend_curve_name = runtime.xva_analytic.fva_lending_curve
                borrow_curve_name = runtime.xva_analytic.fva_borrowing_curve
            else:
                lend_curve_name = None
                borrow_curve_name = None
            if not borrow_curve_name:
                borrow_curve_name = xva_params.get("fvaBorrowingCurve")
            if not lend_curve_name:
                lend_curve_name = xva_params.get("fvaLendingCurve")
            if borrow_curve_name:
                requested_columns.add(str(borrow_curve_name))
            if lend_curve_name:
                requested_columns.add(str(lend_curve_name))

            curve_data = self._ore_snapshot_mod._load_ore_discount_pairs_by_columns_with_day_counter(
                str(curves_csv),
                sorted(requested_columns),
                asof_date=snapshot.config.asof,
                day_counter=model_day_counter,
            )

            discount_curves: Dict[str, Callable[[float], float]] = {}
            discount_curve_dates: Dict[str, tuple[str, ...]] = {}
            discount_curve_dfs: Dict[str, tuple[float, ...]] = {}
            for ccy, meta in discount_meta.items():
                discount_curves[ccy] = self._curve_from_column(curve_data, meta["source_column"])
                dates, _, dfs = curve_data[meta["source_column"]]
                discount_curve_dates[ccy] = tuple(str(d) for d in dates)
                discount_curve_dfs[ccy] = tuple(float(df) for df in dfs)

            forward_curves: Dict[str, Callable[[float], float]] = {}
            forward_curves_by_tenor: Dict[str, Dict[str, Callable[[float], float]]] = {}
            forward_curves_by_name: Dict[str, Callable[[float], float]] = {}
            for ccy, tenor_map in forward_specs.items():
                tenor_curves: Dict[str, Callable[[float], float]] = {}
                for tenor_key, column_name in tenor_map.items():
                    tenor_curves[tenor_key] = self._curve_from_column(curve_data, column_name)
                    forward_curves_by_name[column_name.upper()] = tenor_curves[tenor_key]
                forward_curves_by_tenor[ccy] = tenor_curves
                if tenor_curves:
                    preferred = "6M" if "6M" in tenor_curves else sorted(tenor_curves)[0]
                    forward_curves[ccy] = tenor_curves[preferred]
            for index_name in sorted(forward_names):
                if index_name in curve_data and index_name not in forward_curves_by_name:
                    forward_curves_by_name[index_name] = self._curve_from_column(curve_data, index_name)
                elif index_name not in forward_curves_by_name:
                    mapped_tenor = _normalize_forward_tenor_family(swap_index_forward_tenors.get(index_name, ""))
                    index_ccy = index_name.split("-", 1)[0].upper()
                    curve = forward_curves_by_tenor.get(index_ccy, {}).get(mapped_tenor)
                    if curve is not None:
                        forward_curves_by_name[index_name] = curve
            for ccy, pts in (bma_ratio_curves or {}).items():
                if not pts:
                    continue
                by_time: Dict[float, List[float]] = {}
                for t, r in pts:
                    by_time.setdefault(float(t), []).append(float(r))
                ratio_pts = sorted(
                    ((t, min(vals, key=lambda x: abs(x))) for t, vals in by_time.items()),
                    key=lambda x: x[0],
                )
                if len(ratio_pts) == 1:
                    ratio_pts = [
                        (0.0, ratio_pts[0][1]),
                        (max(float(snapshot.config.horizon_years), 1.0), ratio_pts[0][1]),
                    ]
                ratio_times = np.asarray([float(t) for t, _ in ratio_pts], dtype=float)
                ratio_vals = np.asarray([float(v) for _, v in ratio_pts], dtype=float)
                ccy_key = ccy.upper()
                libor_curve = (
                    forward_curves_by_name.get(f"{ccy_key}-LIBOR-3M")
                    or forward_curves_by_tenor.get(ccy_key, {}).get("3M")
                    or forward_curves.get(ccy_key, discount_curves.get(ccy_key))
                )
                if libor_curve is None:
                    continue
                bma_curve = _build_bma_proxy_curve(libor_curve, ratio_times, ratio_vals)
                forward_curves_by_name[f"{ccy_key}-SIFMA"] = bma_curve
                forward_curves_by_name[f"{ccy_key}-BMA"] = bma_curve

            for ccy, disc in discount_curves.items():
                forward_curves.setdefault(ccy, disc)
                forward_curves_by_tenor.setdefault(ccy, {})
            xva_discount_curve = None
            if xva_curve_name and xva_curve_name in curve_data:
                xva_discount_curve = self._curve_from_column(curve_data, xva_curve_name)
            funding_borrow_curve = None
            if borrow_curve_name and str(borrow_curve_name) in curve_data:
                funding_borrow_curve = self._curve_from_column(curve_data, str(borrow_curve_name))
            funding_lend_curve = None
            if lend_curve_name and str(lend_curve_name) in curve_data:
                funding_lend_curve = self._curve_from_column(curve_data, str(lend_curve_name))

            return _CurveBundle(
                discount_curves=discount_curves,
                discount_curve_dates=discount_curve_dates,
                discount_curve_dfs=discount_curve_dfs,
                forward_curves=forward_curves,
                forward_curves_by_tenor=forward_curves_by_tenor,
                forward_curves_by_name=forward_curves_by_name,
                xva_discount_curve=xva_discount_curve,
                funding_borrow_curve=funding_borrow_curve,
                funding_lend_curve=funding_lend_curve,
            )
        except Exception as exc:
            raise EngineRunError(
                "Failed to build native curves from ORE output artifacts. "
                f"ore.xml='{ore_path}', curves.csv='{curves_csv}'. "
                "This usually means the case is only partially loaded, a required discount/forward curve "
                "handle cannot be resolved from todaysmarket.xml, or curves.csv does not contain the "
                "columns implied by the active ORE config. Fix: verify Input/todaysmarket.xml, "
                "Analytics/curves configuration in ore.xml, and the generated Output/curves.csv columns. "
                f"Original error: {exc}"
            ) from exc

    def _fit_curves_from_market_quotes(
        self,
        snapshot: XVASnapshot,
        trade_specs: Sequence[_TradeSpec],
    ) -> Optional[_CurveBundle]:
        """Bootstrap discount/forward curves from raw market quotes via the ORE SWIG curve-fitting path.

        Used as an alternative to reading pre-computed ORE output artefacts
        when ``python.curve_fit_mode`` is set to ``"ore_fit"``. In strict raw-
        input mode, configured-curve failures are surfaced instead of silently
        falling back to the generic market overlay.
        """
        strict_family_inputs = str(snapshot.config.params.get("python.strict_ore_inputs", "N")).strip().upper() in {
            "Y",
            "YES",
            "TRUE",
            "1",
        }
        try:
            ccy_set = {snapshot.config.base_currency.upper()}
            for spec in trade_specs:
                ccy_set.add(spec.ccy.upper())
                if spec.kind == "RateSwap" and isinstance(spec.legs, dict):
                    ccy_set.update(_rate_leg_currencies(spec.legs, spec.ccy))
            ore_xml_text = snapshot.config.xml_buffers.get("ore.xml", "")
            ore_root = self._ore_root_from_xml(ore_xml_text)
            curveconfig_xml = snapshot.config.xml_buffers.get("curveconfig.xml", "")
            try:
                curveconfig_root = ET.fromstring(curveconfig_xml) if curveconfig_xml else None
            except ET.ParseError:
                curveconfig_root = None
            tm_root = self._todaysmarket_root_from_xml(snapshot.config.xml_buffers.get("todaysmarket.xml", ""))
            xva_params = {
                node.attrib.get("name", ""): (node.text or "").strip()
                for node in (ore_root.findall("./Analytics/Analytic[@type='xva']/Parameter") if ore_root is not None else [])
            }
            runtime = snapshot.config.runtime
            xva_config = runtime.xva_analytic if runtime is not None else None
            borrow_curve_name = str(
                xva_config.fva_borrowing_curve
                if xva_config is not None and xva_config.fva_borrowing_curve
                else xva_params.get("fvaBorrowingCurve", "")
            ).strip()
            lend_curve_name = str(
                xva_config.fva_lending_curve
                if xva_config is not None and xva_config.fva_lending_curve
                else xva_params.get("fvaLendingCurve", "")
            ).strip()
            pricing_config_id = (
                (ore_root.findtext("./Markets/Parameter[@name='pricing']") if ore_root is not None else None)
                or "default"
            ).strip() or "default"
            sim_config_id = (
                (ore_root.findtext("./Markets/Parameter[@name='simulation']") if ore_root is not None else None)
                or pricing_config_id
            ).strip() or pricing_config_id
            market_cache_key = snapshot.market.raw_quotes
            quote_dicts = self._quote_dict_cache.get(market_cache_key)
            if quote_dicts is None:
                quote_dicts = _scan_market_quotes(snapshot.market.raw_quotes)
                self._quote_dict_cache[market_cache_key] = quote_dicts
            discount_meta = {
                ccy: {
                    "source_column": self._ore_snapshot_mod._resolve_discount_column(tm_root, pricing_config_id, ccy),
                }
                for ccy in sorted(ccy_set)
            }
            xva_discount_meta = {
                ccy: {
                    "source_column": self._ore_snapshot_mod._resolve_discount_column(tm_root, sim_config_id, ccy),
                }
                for ccy in sorted(ccy_set)
            }
            swap_index_forward_tenors = self._parse_swap_index_forward_tenors(
                snapshot.config.xml_buffers.get("conventions.xml", "")
            )
            need_sig = _trade_curve_need_signature(trade_specs, swap_index_forward_tenors)
            needed_tenors_sig, needed_forward_names_sig = _derive_curve_needs_from_signature(*need_sig)
            needed_tenors = {ccy: set(tenors) for ccy, tenors in needed_tenors_sig}
            needed_forward_names = {ccy: set(names) for ccy, names in needed_forward_names_sig}
            cache_key = (
                market_cache_key,
                snapshot.config.asof,
                pricing_config_id,
                sim_config_id,
                tuple(sorted(ccy_set)),
                tuple((ccy, tuple(sorted(tenors))) for ccy, tenors in sorted(needed_tenors.items())),
                tuple((ccy, tuple(sorted(names))) for ccy, names in sorted(needed_forward_names.items())),
                borrow_curve_name.upper(),
                lend_curve_name.upper(),
                curveconfig_xml,
                snapshot.config.xml_buffers.get("conventions.xml", ""),
                tuple(sorted({str(t.counterparty).strip().upper() for t in snapshot.portfolio.trades} | {_own_name_from_runtime(snapshot).upper()})),
            )
            cached_bundle = self._curve_fit_cache.get(cache_key)
            if cached_bundle is not None:
                return cached_bundle

            curve_nodes_by_id = {
                (node.findtext("./CurveId") or "").strip().upper(): node
                for node in (curveconfig_root.findall("./YieldCurves/YieldCurve") if curveconfig_root is not None else [])
                if (node.findtext("./CurveId") or "").strip()
            }
            quote_by_key = {
                str(quote["key"]).strip().upper(): quote
                for quote in quote_dicts
            }
            try:
                conventions_root = ET.fromstring(snapshot.config.xml_buffers.get("conventions.xml", ""))
            except ET.ParseError:
                conventions_root = None
            configured_curve_cache: Dict[tuple[str, str, str], Dict[str, Any] | None] = {}
            configured_bundle_cache: Dict[str, Dict[str, Any]] = {}

            def configured_bundle(config_id: str) -> Dict[str, Any]:
                normalized_config_id = str(config_id or "default").strip() or "default"
                bundle = configured_bundle_cache.get(normalized_config_id)
                if bundle is None:
                    bundle = self._ore_snapshot_mod.fit_configured_curves_from_quote_inputs(
                        snapshot.config.asof,
                        quote_dicts,
                        snapshot.config.xml_buffers.get("todaysmarket.xml", ""),
                        curveconfig_xml,
                        configuration_id=normalized_config_id,
                        currencies=sorted(ccy_set),
                        forward_tenors={
                            ccy: sorted(tenors) for ccy, tenors in needed_tenors.items() if tenors
                        },
                        conventions_xml=snapshot.config.xml_buffers.get("conventions.xml", ""),
                    )
                    configured_bundle_cache[normalized_config_id] = bundle
                return bundle

            def selected_curve_id(config_id: str, currency: str) -> str:
                try:
                    section_id = self._ore_snapshot_mod._resolve_todaysmarket_section_id(
                        tm_root, config_id, "DiscountingCurvesId", "DiscountingCurves"
                    )
                    section = tm_root.find(f"./DiscountingCurves[@id='{section_id}']") if section_id else None
                    handle = (
                        section.findtext(f"./DiscountingCurve[@currency='{currency.upper()}']")
                        if section is not None
                        else None
                    )
                    return str(handle or "").strip().split("/")[-1].upper()
                except Exception:
                    return ""

            def selected_index_curve_id(config_id: str, index_name: str) -> str:
                try:
                    section_id = self._ore_snapshot_mod._resolve_todaysmarket_section_id(
                        tm_root, config_id, "IndexForwardingCurvesId", "IndexForwardingCurves"
                    )
                    section = tm_root.find(f"./IndexForwardingCurves[@id='{section_id}']") if section_id else None
                    handle = (
                        section.findtext(f"./Index[@name='{index_name}']")
                        if section is not None
                        else None
                    )
                    return str(handle or "").strip().split("/")[-1].upper()
                except Exception:
                    return ""

            def fit_configured_curve(
                curve_id: str, ccy: str, config_id: str | None = None
            ) -> Dict[str, Any] | None:
                # Keep configured native curve use limited to curve IDs with
                # implemented raw-quote bootstraps. In particular, GBP 3M/6M
                # are built with explicit QuantLib index and basis conventions;
                # falling through to the generic quote fit gives visibly wrong
                # forward coupons even when the configured curve itself fits.
                normalized_ccy = str(ccy).strip().upper()
                normalized_id = str(curve_id or "").strip().upper()
                normalized_config_id = str(config_id or pricing_config_id).strip() or "default"
                if not normalized_id or normalized_id not in curve_nodes_by_id:
                    return None
                curve_node = curve_nodes_by_id[normalized_id]
                has_cross_currency = bool(curve_node.findall("./Segments/CrossCurrency"))
                configured_curve_ids = {
                    "EUR": {"EUR1D", "EUR3M", "EUR6M"},
                    "USD": {"USD1D", "USD3M"},
                    "GBP": {"GBP1D", "GBP3M", "GBP6M"},
                }
                if (
                    not has_cross_currency
                    and normalized_id not in configured_curve_ids.get(normalized_ccy, set())
                ):
                    return None
                key = (normalized_config_id, normalized_ccy, normalized_id)
                if key in configured_curve_cache:
                    return configured_curve_cache[key]
                # Prevent a malformed reference loop from recurring forever.
                configured_curve_cache[key] = None
                if has_cross_currency or normalized_id in {"EUR3M", "EUR6M"} or (
                    normalized_ccy == "GBP" and normalized_id in {"GBP3M", "GBP6M"}
                ) or (normalized_ccy == "EUR" and normalized_id == "EUR1D"):
                    # These curves use explicit configured dependencies and
                    # basis conventions. The GBP projection shortcuts below
                    # flatten its basis quote fit and can move early coupons
                    # by 10 bp. EUR1D must also use the configured bootstrap:
                    # the legacy ql_helper_eur_v1 path drops the initial
                    # negative-rate OIS nodes and incorrectly stays flat at 1.
                    # EURIBOR curves must use the configured helper set too:
                    # the generic projection shortcut omits the configured
                    # FRA segment, distorting first-year forwards.
                    payload = configured_bundle(normalized_config_id).get("curve_details", {}).get(
                        normalized_id
                    )
                    if payload is None:
                        raise ValueError(
                            f"active {normalized_config_id} configuration requires unsupported curve {normalized_id}"
                        )
                else:
                    configured_keys = {
                        (quote_node.text or "").strip().upper()
                        for quote_node in curve_node.findall(".//Quotes/Quote")
                        if (quote_node.text or "").strip()
                    }
                    curve_quotes = [
                        quote_by_key[name] for name in sorted(configured_keys) if name in quote_by_key
                    ]
                    if len(curve_quotes) < 2:
                        return None

                    payload: Dict[str, Any] | None = None
                    reference_id = (curve_node.findtext("./DiscountCurve") or "").strip().upper()
                    reference_fit = (
                        fit_configured_curve(reference_id, ccy, normalized_config_id)
                        if reference_id
                        else None
                    )
                    ois_segment = next(
                        (
                            segment
                            for segment in curve_node.findall("./Segments/Simple")
                            if (segment.findtext("./Type") or "").strip().upper() == "OIS"
                        ),
                        None,
                    )
                    swap_segment = next(
                        (
                            segment
                            for segment in curve_node.findall("./Segments/Simple")
                            if (segment.findtext("./Type") or "").strip().upper() == "SWAP"
                        ),
                        None,
                    )
                    if (
                        normalized_ccy in {"EUR", "USD"}
                        and ois_segment is not None
                        and any("/1D/" in str(quote.get("key", "")).upper() for quote in curve_quotes)
                    ):
                        try:
                            payload = self._ore_snapshot_mod.fit_discount_curves_from_programmatic_quotes(
                                snapshot.config.asof,
                                curve_quotes,
                                fit_method="ql_helper_eur_v1",
                            ).get(str(ccy).upper())
                        except Exception:
                            payload = None
                    if reference_fit is not None and swap_segment is not None and conventions_root is not None:
                        if payload is None:
                            convention_id = (swap_segment.findtext("./Conventions") or "").strip()
                            convention = next(
                                (
                                    item
                                    for item in conventions_root.findall("./Swap")
                                    if (item.findtext("./Id") or "").strip() == convention_id
                                ),
                                None,
                            )
                            swap_quote_key = next(
                                (
                                    (item.text or "").strip().upper()
                                    for item in swap_segment.findall(".//Quotes/Quote")
                                    if (item.text or "").strip().upper().startswith("IR_SWAP/RATE/")
                                ),
                                "",
                            )
                            quote_parts = swap_quote_key.split("/")
                            if convention is not None and len(quote_parts) >= 6:
                                fixed_day_counter = convention.findtext("./FixedDayCounter") or "30/360"
                                fixed_calendar = convention.findtext("./FixedCalendar") or "TARGET"
                                fixed_frequency = convention.findtext("./FixedFrequency") or "Annual"
                                fixed_convention = convention.findtext("./FixedConvention") or "MF"
                                curve_day_counter = curve_node.findtext("./YieldCurveDayCounter") or "A365"
                                try:
                                    if normalized_ccy == "USD":
                                        index_name = convention.findtext("./Index") or ""
                                        payload = self._ore_snapshot_mod.fit_projection_curve_with_quantlib_discount_curve(
                                            snapshot.config.asof,
                                            curve_quotes,
                                            reference_fit["payload"],
                                            index_name=index_name,
                                            fixed_calendar=fixed_calendar,
                                            fixed_frequency=fixed_frequency,
                                            fixed_convention=fixed_convention,
                                            fixed_day_counter=fixed_day_counter,
                                            curve_day_counter=curve_day_counter,
                                        )
                                    else:
                                        floating_day_counter = (
                                            "A360"
                                            if normalized_ccy in {"EUR", "USD", "CHF", "JPY", "CAD"}
                                            else "A365"
                                        )
                                        payload = self._ore_snapshot_mod.fit_projection_curve_with_discount_curve(
                                            snapshot.config.asof,
                                            curve_quotes,
                                            reference_fit["curve"],
                                            float_tenor=quote_parts[-2],
                                            spot_calendar=fixed_calendar,
                                            fixed_calendar=fixed_calendar,
                                            fixed_frequency=fixed_frequency,
                                            fixed_convention=fixed_convention,
                                            fixed_day_counter=fixed_day_counter,
                                            floating_day_counter=floating_day_counter,
                                            curve_day_counter=curve_day_counter,
                                        )
                                except (TypeError, ValueError, RuntimeError):
                                    payload = None

                    if payload is None:
                        if (
                            strict_family_inputs
                            and normalized_ccy == "USD"
                            and normalized_id == "USD3M"
                        ):
                            raise EngineRunError(
                                "Strict raw-input valuation requires the configured USD3M "
                                "QuantLib multi-curve bootstrap; the fit failed and the "
                                "generic fallback would change USD-LIBOR-3M forwards"
                            )
                        try:
                            payload = self._ore_snapshot_mod.fit_discount_curves_from_programmatic_quotes(
                                snapshot.config.asof,
                                curve_quotes,
                                fit_method="bootstrap_mm_irs_v1",
                            ).get(str(ccy).upper())
                        except Exception:
                            payload = None
                    if not payload:
                        return None
                curve = self._ore_snapshot_mod.build_discount_curve_from_discount_pairs(
                    list(zip(payload["times"], payload["dfs"]))
                )
                result = {"curve": curve, "payload": payload}
                configured_curve_cache[key] = result
                return result

            discount_family_fallbacks = {
                ccy: (sorted(tenors)[0] if len(tenors) == 1 else "")
                for ccy, tenors in needed_tenors.items()
            }

            discount_curves: Dict[str, Callable[[float], float]] = {}
            discount_curve_dates: Dict[str, tuple[str, ...]] = {}
            discount_curve_dfs: Dict[str, tuple[float, ...]] = {}
            for ccy in sorted(ccy_set):
                source_column = str(
                    discount_meta.get(ccy, {}).get("source_column")
                    or xva_discount_meta.get(ccy, {}).get("source_column")
                    or ""
                ).strip()
                curve_id = selected_curve_id(pricing_config_id, ccy) or selected_curve_id(sim_config_id, ccy)
                configured_fit = fit_configured_curve(curve_id, ccy, pricing_config_id)
                if configured_fit is not None:
                    payload = configured_fit["payload"]
                    discount_curve_dates[ccy] = tuple(str(d) for d in payload.get("calendar_dates", ()))
                    discount_curve_dfs[ccy] = tuple(float(df) for df in payload["dfs"])
                    discount_curves[ccy] = configured_fit["curve"]
                    continue
                discount_quotes = [
                    q
                    for q in quote_dicts
                    if lgm_market._quote_matches_discount_curve(
                        str(q["key"]),
                        ccy,
                        source_column,
                        fallback_family=discount_family_fallbacks.get(ccy, ""),
                    )
                ]
                if not discount_quotes:
                    continue
                payload = self._ore_snapshot_mod.fit_discount_curves_from_programmatic_quotes(
                    snapshot.config.asof,
                    discount_quotes,
                    fit_method="bootstrap_mm_irs_v1",
                ).get(ccy)
                if not payload:
                    continue
                # Programmatic quote fitting returns ``calendar_dates``;
                # ``dates`` is used by the ORE CSV loader but is not part of
                # the fit payload.  Asking for the latter silently discarded
                # the whole fitted bundle and forced the market-overlay
                # fallback, even when the raw quotes were sufficient to fit
                # the curve.
                fitted_dates = payload.get("calendar_dates", payload.get("dates", ()))
                discount_curve_dates[ccy] = tuple(str(d) for d in fitted_dates)
                discount_curve_dfs[ccy] = tuple(float(df) for df in payload["dfs"])
                discount_curves[ccy] = self._ore_snapshot_mod.build_discount_curve_from_discount_pairs(
                    list(zip(payload["times"], payload["dfs"]))
                )
            if not discount_curves:
                return None

            forward_curves: Dict[str, Callable[[float], float]] = {}
            forward_curves_by_tenor: Dict[str, Dict[str, Callable[[float], float]]] = {}
            forward_curves_by_name: Dict[str, Callable[[float], float]] = {}
            # An option such as a cap/floor requires a named forwarding curve
            # even when it does not declare a swap-tenor family in its
            # TradeSpec. Visit currencies found only in needed_forward_names
            # too, or the active index-to-curve mapping is silently omitted.
            for ccy in sorted(set(needed_tenors) | set(needed_forward_names)):
                tenors = needed_tenors.get(ccy, set())
                tenor_curves: Dict[str, Callable[[float], float]] = {}
                for tenor in sorted(tenors):
                    normalized_tenor = _normalize_forward_tenor_family(tenor)
                    candidate_index_names = {
                        str(spec.legs.get("float_index", "")).strip().upper()
                        for spec in trade_specs
                        if (
                            spec.kind == "IRS"
                            and spec.ccy == ccy
                            and spec.legs is not None
                            and _normalize_forward_tenor_family(
                                str(spec.legs.get("float_index_tenor", "")).upper()
                            ) == normalized_tenor
                        )
                    }
                    default_index_name = _default_index_for_ccy_tenor(ccy, normalized_tenor)
                    if default_index_name:
                        candidate_index_names.add(str(default_index_name).strip().upper())
                    configured_forward = None
                    configured_index_names = []
                    for index_name in sorted(name for name in candidate_index_names if name):
                        curve_id = selected_index_curve_id(sim_config_id, index_name)
                        configured_fit = fit_configured_curve(curve_id, ccy, sim_config_id)
                        if configured_fit is None:
                            if (
                                strict_family_inputs
                                and str(ccy).upper() == "USD"
                                and normalized_tenor == "3M"
                                and index_name == "USD-LIBOR-3M"
                            ):
                                raise EngineRunError(
                                    "Strict raw-input valuation could not build configured USD-LIBOR-3M "
                                    "from the QuantLib multi-curve bootstrap"
                                )
                            continue
                        configured_forward = configured_fit["curve"]
                        configured_index_names.append(index_name)
                    if configured_forward is not None:
                        tenor_curves[normalized_tenor] = configured_forward
                        for index_name in configured_index_names:
                            forward_curves_by_name[index_name] = configured_forward
                        continue
                    tenor_quotes = [
                    q for q in quote_dicts if lgm_market._quote_matches_forward_curve(str(q["key"]), ccy, tenor)
                    ]
                    if not tenor_quotes:
                        continue
                    payload = self._ore_snapshot_mod.fit_discount_curves_from_programmatic_quotes(
                        snapshot.config.asof,
                        tenor_quotes,
                        fit_method="bootstrap_mm_irs_v1",
                    ).get(ccy)
                    if not payload:
                        continue
                    tenor_curves[normalized_tenor] = self._ore_snapshot_mod.build_discount_curve_from_discount_pairs(
                        list(zip(payload["times"], payload["dfs"]))
                    )
                    for spec in trade_specs:
                        if (
                            spec.kind == "IRS"
                            and spec.ccy == ccy
                            and spec.legs is not None
                            and _normalize_forward_tenor_family(str(spec.legs.get("float_index_tenor", "")).upper()) == normalized_tenor
                        ):
                            index_name = str(spec.legs.get("float_index", "")).upper()
                            if index_name:
                                forward_curves_by_name[index_name] = tenor_curves[normalized_tenor]
                    for index_name, mapped_tenor in swap_index_forward_tenors.items():
                        if index_name.startswith(ccy + "-") and _normalize_forward_tenor_family(mapped_tenor) == normalized_tenor:
                            forward_curves_by_name.setdefault(index_name.upper(), tenor_curves[normalized_tenor])
                for index_name in sorted(needed_forward_names.get(ccy, ())):
                    family = _forward_index_family(index_name, swap_index_forward_tenors)
                    if not family:
                        continue
                    configured_fit = fit_configured_curve(
                        selected_index_curve_id(sim_config_id, index_name), ccy, sim_config_id
                    )
                    if configured_fit is not None:
                        forward_curves_by_name[index_name] = configured_fit["curve"]
                        continue
                    index_quotes = [
                        q
                        for q in quote_dicts
                        if lgm_market._quote_matches_forward_curve(str(q["key"]), ccy, family, index_name=index_name)
                    ]
                    if not index_quotes:
                        continue
                    payload = self._ore_snapshot_mod.fit_discount_curves_from_programmatic_quotes(
                        snapshot.config.asof,
                        index_quotes,
                        fit_method="bootstrap_mm_irs_v1",
                    ).get(ccy)
                    if not payload:
                        continue
                    forward_curves_by_name[index_name] = self._ore_snapshot_mod.build_discount_curve_from_discount_pairs(
                        list(zip(payload["times"], payload["dfs"]))
                    )
                forward_curves_by_tenor[ccy] = tenor_curves
                if tenor_curves:
                    preferred = "6M" if "6M" in tenor_curves else sorted(tenor_curves)[0]
                    forward_curves[ccy] = tenor_curves[preferred]
                else:
                    forward_curves[ccy] = discount_curves.get(ccy)

            for ccy in ccy_set:
                forward_curves.setdefault(ccy, discount_curves.get(ccy))
                forward_curves_by_tenor.setdefault(ccy, {})

            def fit_named_funding_curve(curve_name: str) -> Callable[[float], float] | None:
                if not curve_name:
                    return None
                ccy = snapshot.config.base_currency.upper()
                quotes_by_key = {
                    str(quote["key"]).strip().upper(): quote
                    for quote in quote_dicts
                }

                def fit_direct_curve() -> Callable[[float], float] | None:
                    quote_prefix = f"ZERO/RATE/{ccy}/{curve_name.upper()}/"
                    segment = None
                    if curveconfig_root is not None:
                        curve_node = next(
                            (
                                node
                                for node in curveconfig_root.findall("./YieldCurves/YieldCurve")
                                if (node.findtext("./CurveId") or "").strip().upper() == curve_name.upper()
                            ),
                            None,
                        )
                        segment = curve_node.find("./Segments/Direct") if curve_node is not None else None
                    configured_keys = {
                        (node.text or "").strip().upper()
                        for node in (segment.findall(".//Quotes/Quote") if segment is not None else [])
                        if (node.text or "").strip()
                    }
                    direct_quotes = [
                        quote
                        for key, quote in quotes_by_key.items()
                        if key.startswith(quote_prefix) and (not configured_keys or key in configured_keys)
                    ]
                    if not direct_quotes:
                        return None
                    try:
                        payload = self._ore_snapshot_mod.fit_discount_curves_from_programmatic_quotes(
                            snapshot.config.asof,
                            direct_quotes,
                            instrument_types=("ZERO",),
                            fit_method="bootstrap_mm_irs_v1",
                        ).get(ccy)
                    except Exception:
                        return None
                    if not payload:
                        return None
                    return self._ore_snapshot_mod.build_discount_curve_from_discount_pairs(
                        list(zip(payload["times"], payload["dfs"]))
                    )

                curve_node = next(
                    (
                        node
                        for node in (curveconfig_root.findall("./YieldCurves/YieldCurve") if curveconfig_root is not None else [])
                        if (node.findtext("./CurveId") or "").strip().upper() == curve_name.upper()
                    ),
                    None,
                )
                spread_segment = curve_node.find("./Segments/ZeroSpread") if curve_node is not None else None
                if spread_segment is None:
                    return fit_direct_curve()

                reference_name = (spread_segment.findtext("./ReferenceCurve") or "").strip().upper()
                reference_node = next(
                    (
                        node
                        for node in (curveconfig_root.findall("./YieldCurves/YieldCurve") if curveconfig_root is not None else [])
                        if (node.findtext("./CurveId") or "").strip().upper() == reference_name
                    ),
                    None,
                )
                reference_fit = fit_configured_curve(reference_name, ccy) if reference_name else None
                if reference_fit is not None:
                    reference_curve = reference_fit["curve"]
                else:
                    reference_keys = {
                        (node.text or "").strip().upper()
                        for node in (reference_node.findall(".//Quotes/Quote") if reference_node is not None else [])
                        if (node.text or "").strip()
                    }
                    reference_quotes = [quotes_by_key[key] for key in sorted(reference_keys) if key in quotes_by_key]
                    if len(reference_quotes) < 2:
                        return None
                    try:
                        reference_payloads = self._ore_snapshot_mod.fit_discount_curves_from_programmatic_quotes(
                            snapshot.config.asof,
                            reference_quotes,
                            fit_method="bootstrap_mm_irs_v1",
                        )
                    except Exception:
                        return None
                    reference_payload = reference_payloads.get(ccy)
                    if not reference_payload:
                        reference_payload = next(iter(reference_payloads.values()), None)
                    if not reference_payload:
                        return None
                    reference_curve = self._ore_snapshot_mod.build_discount_curve_from_discount_pairs(
                        list(zip(reference_payload["times"], reference_payload["dfs"]))
                    )

                spread_points = []
                for node in spread_segment.findall(".//Quotes/Quote"):
                    key = (node.text or "").strip().upper()
                    quote = quotes_by_key.get(key)
                    if quote is None:
                        continue
                    tenor = key.split("/")[-1]
                    years = _parse_ore_tenor_to_years(tenor)
                    if years > 0.0:
                        spread_points.append((years, float(quote["value"])))
                spread_points.sort()
                if not spread_points:
                    return None
                if len(spread_points) == 1:
                    spread_points = [(0.0, spread_points[0][1]), (max(spread_points[0][0], 1.0), spread_points[0][1])]
                elif spread_points[0][0] > 0.0:
                    spread_points.insert(0, (0.0, spread_points[0][1]))
                spread_curve = self._irs_utils.build_discount_curve_from_zero_rate_pairs(spread_points)
                return lambda t, base=reference_curve, spread=spread_curve: float(base(float(t))) * float(spread(float(t)))

            # The raw-quote curve fit also needs the named funding curves used
            # by ORE's FBA/FCA calculation.  Without these, the runtime falls
            # back to a hazard-based spread proxy, which can dominate FCA and
            # makes raw-quote XVA incomparable to ORE's configured curves.
            funding_borrow_curve = fit_named_funding_curve(borrow_curve_name)
            funding_lend_curve = fit_named_funding_curve(lend_curve_name)

            base_curve = discount_curves.get(snapshot.config.base_currency.upper())
            xva_curve_fit = fit_configured_curve(
                selected_curve_id(sim_config_id, snapshot.config.base_currency.upper()),
                snapshot.config.base_currency.upper(),
            )
            credit_curves: Dict[str, Dict[str, Any]] = {}
            credit_names = {
                str(trade.counterparty).strip().upper()
                for trade in snapshot.portfolio.trades
                if str(trade.counterparty).strip()
            }
            credit_names.add(_own_name_from_runtime(snapshot).upper())
            try:
                default_section_id = self._ore_snapshot_mod._resolve_todaysmarket_section_id(
                    tm_root, "default", "DefaultCurvesId", "DefaultCurves"
                ) or "default"
                default_section = tm_root.find(f"./DefaultCurves[@id='{default_section_id}']")
                default_curve_aliases = {
                    str(node.attrib.get("name", "")).strip().upper():
                    str(node.text or "").strip().rstrip("/").split("/")[-1].upper()
                    for node in (default_section.findall("./DefaultCurve") if default_section is not None else [])
                    if str(node.attrib.get("name", "")).strip() and str(node.text or "").strip()
                }
                configured_default_curves = {
                    (node.findtext("./CurveId") or "").strip().upper(): node
                    for node in (curveconfig_root.findall("./DefaultCurves/DefaultCurve") if curveconfig_root is not None else [])
                    if (node.findtext("./CurveId") or "").strip()
                }
                has_requested_spread_cds = any(
                    (configured_default_curves.get(default_curve_aliases.get(name, "")) is not None)
                    and (configured_default_curves[default_curve_aliases[name]].findtext("./Type") or "").strip().upper() == "SPREADCDS"
                    for name in credit_names
                    if name in default_curve_aliases
                )
                if has_requested_spread_cds:
                    raw_curve_details = configured_bundle(pricing_config_id).get("curve_details", {})
                    raw_term_structures = {
                        str(curve_id).upper(): details["term_structure"]
                        for curve_id, details in raw_curve_details.items()
                        if details.get("term_structure") is not None
                    }
                    credit_fit = self._ore_snapshot_mod.fit_configured_default_curves_from_quote_inputs(
                        snapshot.config.asof,
                        quote_dicts,
                        snapshot.config.xml_buffers.get("todaysmarket.xml", ""),
                        curveconfig_xml,
                        snapshot.config.xml_buffers.get("conventions.xml", ""),
                        raw_term_structures,
                        curve_names=sorted(credit_names),
                    )
                    credit_curves = {str(name).upper(): fit for name, fit in credit_fit.items()}
            except Exception:
                if strict_family_inputs:
                    raise
            result = _CurveBundle(
                discount_curves=discount_curves,
                discount_curve_dates=discount_curve_dates,
                discount_curve_dfs=discount_curve_dfs,
                forward_curves=forward_curves,
                forward_curves_by_tenor=forward_curves_by_tenor,
                forward_curves_by_name=forward_curves_by_name,
                xva_discount_curve=(xva_curve_fit["curve"] if xva_curve_fit is not None else base_curve),
                funding_borrow_curve=funding_borrow_curve,
                funding_lend_curve=funding_lend_curve,
                credit_curves=credit_curves,
            )
            self._curve_fit_cache[cache_key] = result
            if len(self._curve_fit_cache) > 16:
                self._curve_fit_cache.pop(next(iter(self._curve_fit_cache)))
            return result
        except EngineRunError:
            raise
        except Exception as exc:
            if strict_family_inputs:
                raise EngineRunError(
                    "Strict raw-input curve fitting failed; refusing the generic market-overlay fallback"
                ) from exc
            return None

    def _python_lgm_rng_mode(self, snapshot: XVASnapshot) -> str:
        """Determine the RNG mode for LGM path simulation from config params.

        Reads ``python.lgm_rng_mode`` from the snapshot config and returns a
        normalised lower-case string (``"numpy"``, ``"ore_parity"``,
        ``"ore_parity_antithetic"``, ``"ore_sobol"``,
        ``"ore_sobol_bridge"``, or ``"ore_sobol_direct"``).
        """
        return str(snapshot.config.params.get("python.lgm_rng_mode", "numpy")).strip().lower()

    def _python_lgm_rng_settings(self, snapshot: XVASnapshot) -> Dict[str, Any]:
        settings: Dict[str, Any] = {
            "ordering": "Steps",
            "direction_integers": "JoeKuoD7",
            "time_steps_per_year": 0,
        }
        sim_xml = snapshot.config.xml_buffers.get("simulation.xml", "")
        if not sim_xml:
            raise EngineRunError("ore_sobol_direct requires simulation.xml RNG settings")
        try:
            params = ET.fromstring(sim_xml).find("./Parameters")
            if params is None:
                raise ValueError("missing Parameters block")
            settings["ordering"] = (params.findtext("./Ordering") or "Steps").strip()
            settings["direction_integers"] = (
                params.findtext("./DirectionIntegers") or "JoeKuoD7"
            ).strip()
            settings["time_steps_per_year"] = max(
                int((params.findtext("./TimeStepsPerYear") or "0").strip()), 0
            )
        except (ET.ParseError, ValueError) as exc:
            raise EngineRunError(f"Failed to parse simulation.xml RNG settings: {exc}") from exc
        return settings

    def _ore_sobol_mandatory_times(self, snapshot: XVASnapshot) -> np.ndarray:
        """Recreate ORE's simulation and close-out dates in model year units."""
        sim_xml = snapshot.config.xml_buffers.get("simulation.xml", "")
        # ORE's AMC path grid is the union of valuation and MPOR close-out
        # dates. The loader keeps simulation.xml input-only and does not bake
        # the CSA-derived lag into the source XML, so reproduce that mapping
        # here before constructing the Sobol dimensions.
        mpor = _resolve_mpor_config(snapshot, dict(snapshot.config.xml_buffers))
        if mpor.enabled:
            sim_xml = _apply_mpor_to_simulation_xml(sim_xml, mpor)
        try:
            params = ET.fromstring(sim_xml).find("./Parameters") if sim_xml else None
        except ET.ParseError as exc:
            raise EngineRunError(f"Cannot parse simulation.xml for ORE Sobol grid: {exc}") from exc
        if params is None:
            raise EngineRunError("ore_sobol_direct requires simulation.xml Parameters/Grid")
        sequence = (params.findtext("./Sequence") or "SobolBrownianBridge").strip()
        if sequence != "SobolBrownianBridge":
            raise EngineRunError(
                "ore_sobol_direct requires simulation.xml Sequence=SobolBrownianBridge; "
                f"got '{sequence}'"
            )
        grid_text = (params.findtext("./Grid") or "").strip()
        calendar_name = (params.findtext("./Calendar") or "").strip()
        if not grid_text or not calendar_name:
            raise EngineRunError("ore_sobol_direct requires simulation.xml Grid and Calendar")
        try:
            import QuantLib as ql
        except ImportError as exc:
            raise EngineRunError("ore_sobol_direct requires QuantLib Python bindings") from exc

        def parse_period(raw: str):
            text = re.sub(r"\s+", "", raw.upper())
            components = list(re.finditer(r"(\d+)([DWMY])", text))
            if not components or "".join(match.group(0) for match in components) != text:
                raise ValueError(f"unsupported ORE grid period '{raw}'")
            units = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}
            period = ql.Period(0, ql.Days)
            for component in components:
                period += ql.Period(int(component.group(1)), units[component.group(2)])
            return period

        def parse_calendar(name: str):
            aliases = {
                "TGT": "TARGET", "EUTA": "TARGET", "EUR": "TARGET", "USD": "US", "USNY": "US",
                "US-SET": "US", "GBLO": "GB", "GBP": "GB", "DEU": "DE",
                "FRA": "DE", "CHF": "Switzerland", "JPN": "JP", "CAN": "CA", "AUS": "AU",
            }
            name = aliases.get(name.strip(), name.strip())
            if name == "TARGET":
                return ql.TARGET()
            if name in ("US", "UnitedStates"):
                return ql.UnitedStates(ql.UnitedStates.Settlement)
            if name == "US-GOV":
                return ql.UnitedStates(ql.UnitedStates.GovernmentBond)
            if name == "US-FED":
                return ql.UnitedStates(ql.UnitedStates.FederalReserve)
            if name == "US-NYSE":
                return ql.UnitedStates(ql.UnitedStates.NYSE)
            if name in ("GB", "UnitedKingdom"):
                return ql.UnitedKingdom(ql.UnitedKingdom.Settlement)
            if name in ("DE", "Germany"):
                return ql.Germany(ql.Germany.Settlement)
            if name in ("JP", "Japan"):
                return ql.Japan()
            if name == "CA":
                return ql.Canada()
            if name == "AU":
                return ql.Australia()
            if name == "WeekendsOnly":
                return ql.WeekendsOnly()
            if name == "NullCalendar":
                return ql.NullCalendar()
            calendar_type = getattr(ql, name, None)
            if calendar_type is not None:
                try:
                    return calendar_type()
                except TypeError:
                    pass
            raise ValueError(f"unsupported QuantLib calendar alias '{name}'")

        def calendar_from_xml(name: str):
            parts = [part.strip() for part in re.split(r"[,()]", name) if part.strip()]
            rule = ql.JoinBusinessDays if "JoinBusinessDays" in name else ql.JoinHolidays
            parts = [part for part in parts if part not in ("JoinHolidays", "JoinBusinessDays")]
            if not parts:
                raise ValueError(f"unsupported ORE calendar '{name}'")
            result = parse_calendar(parts[0])
            for part in parts[1:]:
                result = ql.JointCalendar(result, parse_calendar(part), rule)
            return result

        def day_counter_from_xml(name: str):
            normalized = str(name).strip().upper().replace(" ", "")
            if normalized in ("", "ACTUALACTUAL(ISDA)", "ACT/ACT(ISDA)", "ACTUALACTUALISDA"):
                return ql.ActualActual(ql.ActualActual.ISDA)
            if normalized in ("A365F", "A365", "ACTUAL/365(FIXED)", "ACT/365(FIXED)"):
                return ql.Actual365Fixed()
            if normalized in ("A360", "ACTUAL/360", "ACT/360"):
                return ql.Actual360()
            raise ValueError(f"unsupported ORE simulation day counter '{name}'")

        try:
            asof = datetime.strptime(str(snapshot.config.asof)[:10], "%Y-%m-%d")
            asof_date = ql.Date(asof.day, getattr(ql, asof.strftime("%B")), asof.year)
            calendar = calendar_from_xml(calendar_name)
            day_counter = day_counter_from_xml(params.findtext("./DayCounter") or "")
            tokens = [token.strip() for token in grid_text.split(",") if token.strip()]
            grid_dates = []
            if len(tokens) == 1 and tokens[0].upper() in ("ALPHA", "BETA"):
                if tokens[0].upper() == "ALPHA":
                    periods = [parse_period(f"{i * 3}M") for i in range(1, 40)]
                    periods += [parse_period(f"{i}Y") for i in range(10, 30)]
                    periods += [parse_period(f"{i}Y") for i in range(30, 105, 5)]
                else:
                    periods = [parse_period(f"{i}M") for i in range(1, 119)]
                    periods += [parse_period(f"{i * 3}M") for i in range(40, 80)]
                    periods += [parse_period(f"{i}Y") for i in range(20, 50)]
                    periods += [parse_period(f"{i}Y") for i in range(50, 101, 5)]
                tenor_specs = periods
            elif len(tokens) == 2 and tokens[0].isdigit():
                count = int(tokens[0])
                step = parse_period(tokens[1])
                if step.length() == 1 and step.units() == ql.Days:
                    date = asof_date
                    for _ in range(count):
                        date = calendar.advance(date, ql.Period(1, ql.Days), ql.Following, False)
                        grid_dates.append(date)
                    tenor_specs = []
                else:
                    tenor_specs = [ql.Period(step.length() * i, step.units()) for i in range(1, count + 1)]
            else:
                tenor_specs = [parse_period(token) for token in tokens]
            for period in tenor_specs:
                if period.units() == ql.Days:
                    date = calendar.adjust(asof_date + period, ql.Following)
                else:
                    date = calendar.advance(asof_date, period, ql.Following, False)
                if not grid_dates or date != grid_dates[-1]:
                    if grid_dates and date < grid_dates[-1]:
                        raise ValueError("simulation Grid periods are not increasing")
                    grid_dates.append(date)
            if not grid_dates:
                raise ValueError("simulation Grid produced no dates")
            base_times = np.asarray(
                [0.0, *(float(day_counter.yearFraction(asof_date, date)) for date in grid_dates)],
                dtype=float,
            )
            closeout_times = base_times.copy()
            lag_text = (params.findtext("./CloseOutLag") or "").strip()
            if lag_text:
                lag = parse_period(lag_text)
                if lag.length() > 0:
                    closeout_dates = []
                    for date in grid_dates:
                        closeout_date = (
                            calendar.adjust(date + lag, ql.Following)
                            if lag.units() == ql.Days
                            else calendar.advance(date, lag, ql.Following, False)
                        )
                        closeout_dates.append(closeout_date)
                    closeout_times = np.asarray(
                        [0.0, *(float(day_counter.yearFraction(asof_date, date)) for date in closeout_dates)],
                        dtype=float,
                    )
            return np.unique(np.concatenate((base_times, closeout_times)))
        except Exception as exc:
            raise EngineRunError(f"Cannot reproduce ORE Sobol DateGrid: {exc}") from exc

    @staticmethod
    def _ore_sobol_direct_factor_layout(snapshot: XVASnapshot) -> Dict[str, Any]:
        """Return ORE's factor dimension and the base-currency IR factor index.

        The direct path mode supports one-factor LGM and CrossCcyLGM components.
        ORE lays IR factors out in the CAM currency order, followed by FX factors
        for modeled foreign currencies. The target IR component must be first so
        its correlated Brownian driver remains the first Sobol component.
        """
        sim_xml = snapshot.config.xml_buffers.get("simulation.xml", "")
        try:
            root = ET.fromstring(sim_xml) if sim_xml else None
            cam = root.find("./CrossAssetModel") if root is not None else None
        except ET.ParseError as exc:
            raise EngineRunError(f"Cannot parse simulation.xml CAM factor layout: {exc}") from exc
        if cam is None:
            return {
                "factor_count": 1,
                "factor_index": 0,
                "factor_labels": [f"IR:{snapshot.config.base_currency.upper()}"],
            }

        unsupported_blocks = (
            "CommodityModels", "EquityModels", "InflationModels", "InflationIndexModels",
            "CreditModels", "CreditStateModels",
        )
        active = [
            name for name in unsupported_blocks
            if (node := cam.find(f"./{name}")) is not None and len(node)
        ]
        if active:
            raise EngineRunError(
                "ore_sobol_direct supports LGM and CrossCcyLGM factors only; "
                f"simulation.xml configures {', '.join(active)}"
            )

        domestic = (cam.findtext("./DomesticCcy") or snapshot.config.base_currency).strip().upper()
        currencies = [
            str(node.text or "").strip().upper()
            for node in cam.findall("./Currencies/Currency")
            if str(node.text or "").strip()
        ]
        if not currencies:
            currencies = [domestic]
        if domestic not in currencies:
            currencies.insert(0, domestic)

        ir_block = cam.find("./InterestRateModels")
        ir_nodes = list(ir_block) if ir_block is not None else []
        if any(node.tag != "LGM" for node in ir_nodes):
            raise EngineRunError("ore_sobol_direct requires one-factor LGM rate components")
        ir_models = {str(node.attrib.get("ccy", "")).strip().upper() for node in ir_nodes}
        if not ir_models:
            raise EngineRunError("ore_sobol_direct requires at least one LGM rate component")
        ir_ccys = [ccy for ccy in currencies if ccy in ir_models or "DEFAULT" in ir_models]

        target_ccy = snapshot.config.base_currency.upper()
        if target_ccy not in ir_ccys:
            raise EngineRunError(f"ore_sobol_direct has no LGM factor for {target_ccy}")
        factor_index = ir_ccys.index(target_ccy)
        if factor_index != 0:
            raise EngineRunError(
                "ore_sobol_direct currently requires the base-currency IR factor to be first "
                "in CrossAssetModel/Currencies"
            )

        fx_block = cam.find("./ForeignExchangeModels")
        fx_nodes = list(fx_block) if fx_block is not None else []
        if any(node.tag != "CrossCcyLGM" for node in fx_nodes):
            raise EngineRunError("ore_sobol_direct requires one-factor CrossCcyLGM FX components")
        fx_models = {str(node.attrib.get("foreignCcy", "")).strip().upper() for node in fx_nodes}
        fx_ccys = [
            ccy for ccy in currencies
            if ccy != domestic and (ccy in fx_models or "DEFAULT" in fx_models)
        ]
        labels = [f"IR:{ccy}" for ccy in ir_ccys] + [f"FX:{ccy}" for ccy in fx_ccys]
        return {"factor_count": len(labels), "factor_index": factor_index, "factor_labels": labels}

    @staticmethod
    def _validate_ore_sobol_direct_scope(
        snapshot: XVASnapshot, inputs: _PythonLgmInputs
    ) -> Dict[str, Any]:
        if inputs.stochastic_fx_pairs and not snapshot.config.xml_buffers.get("simulation.xml"):
            raise EngineRunError(
                "ore_sobol_direct currently supports single-factor IR-only portfolios without a CAM map; "
                "stochastic FX requires CAM factor alignment"
            )
        unsupported = sorted(
            {str(spec.kind) for spec in inputs.trade_specs if spec.kind not in {"IRS", "RateSwap"}}
        )
        if unsupported:
            raise EngineRunError(
                "ore_sobol_direct currently supports base-currency IR portfolios only; "
                f"unsupported trade types: {', '.join(unsupported)}"
            )
        base_currency = snapshot.config.base_currency.upper()
        foreign_rate_ccys = sorted(
            {
                str(spec.ccy).upper()
                for spec in inputs.trade_specs
                if spec.kind in {"IRS", "RateSwap"} and str(spec.ccy).upper() != base_currency
            }
        )
        if foreign_rate_ccys:
            raise EngineRunError(
                "ore_sobol_direct currently supports base-currency IR trades only; "
                f"foreign-currency trades: {', '.join(foreign_rate_ccys)}"
            )
        return PythonLgmAdapter._ore_sobol_direct_factor_layout(snapshot)

    def _is_ore_case_snapshot(self, snapshot: XVASnapshot) -> bool:
        """Return True if the snapshot was loaded from a full ORE directory.

        Checks whether ``source_meta.path`` points to an ``.xml`` file (i.e.,
        an ``ore.xml`` case file), which is the signature of a snapshot created
        by ``XVALoader.from_files``.
        """
        ore_path_txt = getattr(snapshot.config.source_meta, "path", "") or ""
        if not ore_path_txt:
            return False
        ore_path = Path(ore_path_txt)
        return ore_path.suffix.lower() == ".xml"

    def _augment_exposure_grid_with_trade_dates(self, times: np.ndarray, trade_specs: Sequence[_TradeSpec]) -> np.ndarray:
        out = np.asarray(times, dtype=float)
        extras: List[np.ndarray] = []
        for spec in trade_specs:
            if spec.kind == "IRS" and spec.legs is not None:
                legs = spec.legs
                for key in ("fixed_pay_time", "float_pay_time", "float_fixing_time"):
                    vals = np.asarray(legs.get(key, np.array([], dtype=float)), dtype=float)
                    if vals.size == 0:
                        continue
                    extras.append(vals[vals >= 0.0])
            elif spec.kind == "RateSwap" and spec.legs is not None:
                for leg in spec.legs.get("rate_legs", []):
                    for key in ("pay_time", "fixing_time"):
                        vals = np.asarray(leg.get(key, np.array([], dtype=float)), dtype=float)
                        if vals.size == 0:
                            continue
                        extras.append(vals[vals >= 0.0])
            elif spec.kind == "InflationSwap" and isinstance(spec.trade.product, InflationSwap):
                product = spec.trade.product
                if str(product.inflation_type).upper() == "YY":
                    pay_times = self._inflation_mod.inflation_swap_payment_times(
                        float(product.maturity_years),
                        str(product.schedule_tenor or "1Y"),
                    )
                    if pay_times:
                        extras.append(np.asarray(pay_times, dtype=float))
                else:
                    extras.append(np.asarray([max(float(product.maturity_years), 0.0)], dtype=float))
            elif spec.kind == "InflationCapFloor" and isinstance(spec.trade.product, InflationCapFloor):
                extras.append(np.asarray([max(float(spec.trade.product.maturity_years), 0.0)], dtype=float))
            elif spec.kind == "FXForward" and isinstance(spec.trade.product, FXForward):
                extras.append(np.asarray([max(float(spec.trade.product.maturity_years), 0.0)], dtype=float))
            elif spec.kind == "FRA" and isinstance(spec.sticky_state, dict):
                extras.append(
                    np.asarray(
                        [
                            max(float(spec.sticky_state.get("start_time", 0.0)), 0.0),
                            max(float(spec.sticky_state.get("end_time", 0.0)), 0.0),
                        ],
                        dtype=float,
                    )
                )
        if extras:
            out = np.unique(np.concatenate([out, *extras]))
        if out.size == 0 or out[0] > 0.0:
            out = np.unique(np.concatenate([np.array([0.0]), out]))
        return out

    def _build_lgm_rng(
        self,
        seed: int,
        rng_mode: str,
        *,
        steps: int | None = None,
        rng_settings: Mapping[str, Any] | None = None,
    ):
        """Construct the random number generator for LGM path simulation.

        Supports ``"numpy"`` (NumPy default RNG, time-major draw order),
        ``"ore_parity"`` (QuantLib MT Gaussian RNG in ORE path-major order),
        ``"ore_parity_antithetic"`` (QuantLib MT Gaussian RNG with antithetic
        path pairing in ORE path-major order),
        ``"ore_sobol"`` (QuantLib Sobol Gaussian RNG in ORE path-major order),
        and ``"ore_sobol_bridge"`` (QuantLib Sobol Gaussian RNG with
        Brownian-bridge rotation in ORE path-major order). Raises
        :class:`EngineRunError` for any other mode string.
        """
        if rng_mode == "numpy":
            return np.random.default_rng(seed), "time_major"
        if rng_mode == "ore_parity":
            return self._lgm_mod.make_ore_gaussian_rng(seed), "ore_path_major"
        if rng_mode == "ore_parity_antithetic":
            return self._lgm_mod.make_ore_gaussian_rng(seed, sequence_type="MersenneTwisterAntithetic"), "ore_path_major"
        if rng_mode == "ore_sobol":
            return self._lgm_mod.make_ore_gaussian_rng(seed, sequence_type="Sobol"), "ore_path_major"
        if rng_mode == "ore_sobol_bridge":
            return self._lgm_mod.make_ore_gaussian_rng(seed, sequence_type="SobolBrownianBridge"), "ore_path_major"
        if rng_mode == "ore_sobol_direct":
            if steps is None or steps <= 0:
                raise EngineRunError("ore_sobol_direct requires a positive ORE process-grid step count")
            settings = dict(rng_settings or {})
            factor_count = int(settings.get("factor_count", 1))
            factor_index = int(settings.get("factor_index", 0))
            try:
                rng = self._lgm_mod.make_ore_gaussian_rng(
                    seed,
                    sequence_type="SobolBrownianBridge",
                    steps=steps,
                    factors=factor_count,
                    ordering=str(settings.get("ordering", "Steps")),
                    direction_integers=str(settings.get("direction_integers", "JoeKuoD7")),
                )
            except (ImportError, ValueError, AttributeError) as exc:
                raise EngineRunError(f"Cannot construct direct ORE Sobol Brownian generator: {exc}") from exc
            if factor_count == 1 and factor_index == 0:
                return rng, "ore_path_major"
            return _SelectedSobolBrownianFactor(rng, factor_index, steps), "ore_path_major"
        raise EngineRunError(
            "Unsupported PythonLgmAdapter RNG mode "
            f"'{rng_mode}'. Use 'numpy', 'ore_parity', 'ore_parity_antithetic', 'ore_sobol' or "
            "'ore_sobol_bridge' or 'ore_sobol_direct'."
        )

    def _simulate_lgm_paths_cached(
        self,
        snapshot: XVASnapshot,
        inputs: _PythonLgmInputs,
        model: Any,
        n_paths: int,
        rng_mode: str,
    ) -> tuple[np.ndarray, Any | None]:
        cache_key = (
            snapshot.stable_key(),
            int(n_paths),
            str(rng_mode),
        )
        cached = self._lgm_path_cache.get(cache_key)
        if cached is not None:
            return cached
        if rng_mode == "ore_sobol_direct":
            rng_settings = self._python_lgm_rng_settings(snapshot)
            rng_settings.update(self._validate_ore_sobol_direct_scope(snapshot, inputs))
            mandatory_times = self._ore_sobol_mandatory_times(snapshot)
            process_times = self._lgm_mod.build_ore_process_time_grid(
                mandatory_times,
                steps_per_year=int(rng_settings["time_steps_per_year"]),
            )
            if process_times.size < 2:
                raise EngineRunError("ore_sobol_direct produced an empty ORE process grid")
            rng, draw_order = self._build_lgm_rng(
                inputs.seed,
                rng_mode,
                steps=process_times.size - 1,
                rng_settings=rng_settings,
            )
            base_paths = self._lgm_mod.simulate_lgm_measure(
                model,
                process_times,
                n_paths=n_paths,
                rng=rng,
                x0=0.0,
                draw_order=draw_order,
            )
            all_times = np.unique(np.concatenate((process_times, np.asarray(inputs.times, dtype=float))))
            all_paths = self._lgm_mod.extend_lgm_paths_with_conditional_bridge(
                model, process_times, base_paths, all_times, seed=inputs.seed
            )
            x_paths = all_paths[np.searchsorted(all_times, inputs.times), :]
            shared_fx_sim = None
        else:
            if rng_mode == "ore_sobol_bridge" and inputs.stochastic_fx_pairs:
                shared_fx_sim = self._build_shared_fx_simulation(
                    snapshot, inputs, n_paths, rng_mode=rng_mode
                )
                if shared_fx_sim is None:
                    raise EngineRunError(
                        "Configured stochastic FX factors could not be assembled into a shared CAM simulation"
                    )
                x_paths = np.asarray(
                    shared_fx_sim.sim["x"][inputs.model_ccy.upper()], dtype=float
                )
            else:
                rng, draw_order = self._build_lgm_rng(inputs.seed, rng_mode)
                x_paths = self._lgm_mod.simulate_lgm_measure(
                    model,
                    inputs.times,
                    n_paths=n_paths,
                    rng=rng,
                    x0=0.0,
                    draw_order=draw_order,
                )
                shared_fx_sim = self._build_shared_fx_simulation(
                    snapshot, inputs, n_paths, base_x_paths=x_paths, rng_mode=rng_mode
                )
                if shared_fx_sim is not None:
                    shared_base_paths = shared_fx_sim.sim.get("x", {}).get(inputs.model_ccy.upper())
                    if shared_base_paths is not None:
                        x_paths = np.asarray(shared_base_paths, dtype=float)
        if len(self._lgm_path_cache) >= 8:
            self._lgm_path_cache.pop(next(iter(self._lgm_path_cache)))
        self._lgm_path_cache[cache_key] = (x_paths, shared_fx_sim)
        return x_paths, shared_fx_sim

    def _day_counter_from_sim_xml(self, sim_xml: str) -> str:
        """Return ORE's simulation-grid day counter from simulation.xml text."""
        try:
            root = self._simulation_root_from_xml(sim_xml)
            # ORE ScenarioGeneratorData reads Parameters/DayCounter and defaults
            # to Actual/Actual (ISDA). Using A365F here shifted portfolio event
            # times relative to the exposure grid, leaving already-paid coupons
            # alive for one or two extra days.
            raw = (root.findtext("./Parameters/DayCounter") or "ActualActual(ISDA)").strip()
            return self._ore_snapshot_mod._normalize_day_counter_name(raw)
        except Exception:
            return "ActualActual(ISDA)"

    def _curve_from_column(
        self, curve_data: Dict[str, Any], col_name: str
    ) -> Callable[[float], float]:
        """Build a discount-factor curve callable from a *curve_data* column."""
        _, times, dfs = curve_data[col_name]
        return self._ore_snapshot_mod.build_discount_curve_from_discount_pairs(
            list(zip(times, dfs))
        )

    def _build_shared_fx_simulation(
        self,
        snapshot: XVASnapshot,
        inputs: _PythonLgmInputs,
        n_paths: int,
        *,
        base_x_paths: np.ndarray | None = None,
        rng_mode: str = "numpy",
    ) -> _SharedFxSimulation | None:
        available_pairs = tuple(str(pair).upper().replace("-", "/") for pair in inputs.stochastic_fx_pairs)
        pair_maturities: Dict[str, float] = {}
        for spec in inputs.trade_specs:
            if spec.kind == "FXForward" and isinstance(spec.trade.product, FXForward):
                pair = f"{spec.trade.product.pair[:3].upper()}/{spec.trade.product.pair[3:].upper()}"
                pair_maturities[pair] = max(pair_maturities.get(pair, 0.0), float(spec.trade.product.maturity_years))
                continue
            if spec.kind == "IRS" and str(spec.ccy).upper() != inputs.model_ccy.upper():
                pair = _resolve_fx_pair_name(
                    inputs.model_ccy.upper(), str(spec.ccy).upper(), available_pairs
                )
                if pair is None:
                    continue
                legs = spec.legs or {}
                max_pay = max(
                    (
                        float(np.max(np.asarray(legs.get(key, []), dtype=float)))
                        for key in ("fixed_pay_time", "float_pay_time")
                        if np.asarray(legs.get(key, []), dtype=float).size
                    ),
                    default=0.0,
                )
                pair_maturities[pair] = max(pair_maturities.get(pair, 0.0), max_pay)
                continue
            if spec.kind == "CapFloor" and str(spec.ccy).upper() != inputs.model_ccy.upper():
                # ORE's CAM FX factors are oriented foreign/domestic. Market
                # quote orientation may be the inverse (e.g. EUR/USD).
                pair = f"{str(spec.ccy).upper()}/{inputs.model_ccy.upper()}"
                definitions = list((spec.sticky_state or {}).get("definitions") or [])
                if not definitions and (spec.sticky_state or {}).get("definition") is not None:
                    definitions = [spec.sticky_state["definition"]]
                max_pay = max(
                    (float(np.max(np.asarray(definition.pay_time, dtype=float)))
                     for definition in definitions if np.asarray(definition.pay_time, dtype=float).size),
                    default=0.0,
                )
                pair_maturities[pair] = max(pair_maturities.get(pair, 0.0), max_pay)
                continue
            if spec.kind == "Cashflow":
                local_ccy = str(spec.ccy).strip().upper()
                report_ccy = inputs.model_ccy.upper()
                pair = _resolve_fx_pair_name(local_ccy, report_ccy, available_pairs)
                if pair is None:
                    continue
                pay = np.asarray((spec.sticky_state or {}).get("pay_time", []), dtype=float)
                max_pay = float(np.max(pay)) if pay.size else 0.0
                pair_maturities[pair] = max(pair_maturities.get(pair, 0.0), max_pay)
                continue
            if spec.kind != "RateSwap":
                continue
            ccys = _rate_leg_currencies(spec.legs, spec.ccy)
            if len(ccys) != 2:
                continue
            pair = _resolve_fx_pair_name(ccys[0], ccys[1], available_pairs)
            if pair is None:
                continue
            max_pay = 0.0
            for leg in (spec.legs or {}).get("rate_legs", []):
                pay = np.asarray(leg.get("pay_time", []), dtype=float)
                if pay.size:
                    max_pay = max(max_pay, float(np.max(pay)))
            pair_maturities[pair] = max(pair_maturities.get(pair, 0.0), max_pay)
        all_fx_pairs = sorted(pair_maturities)
        configured_pairs = set(inputs.stochastic_fx_pairs)
        fx_pairs = sorted(
            pair for pair in all_fx_pairs
            if pair in configured_pairs or "/".join(reversed(pair.split("/"))) in configured_pairs
        )
        if not fx_pairs:
            return None

        ir_ccys = sorted(
            {
                snapshot.config.base_currency.upper(),
                *[pair.split("/")[0] for pair in fx_pairs],
                *[pair.split("/")[1] for pair in fx_pairs],
            }
        )
        base_ccy = inputs.model_ccy.upper()
        params_by_ccy: Dict[str, Dict[str, object]] = {base_ccy: inputs.lgm_params}
        requested_source = str(
            snapshot.config.params.get(
                "python.lgm_param_source",
                snapshot.config.params.get("lgm_param_source", "auto"),
            )
            or "auto"
        ).strip().lower()
        strict_input_only = str(
            snapshot.config.params.get("python.strict_ore_inputs", "N")
        ).strip().upper() in {"Y", "YES", "TRUE", "1"}
        for ccy in ir_ccys:
            if ccy == base_ccy:
                continue
            ccy_params, ccy_source = self._parse_model_params(
                dict(snapshot.config.xml_buffers), ccy, snapshot
            )
            if (
                self._is_ore_case_snapshot(snapshot)
                and strict_input_only
                and requested_source in {"auto", "python", "ore", "runtime_calibration"}
                and ccy_source != "calibration"
            ):
                raise EngineRunError(
                    f"Cannot calibrate the {ccy} LGM component from input market quotes; "
                    "cross-currency exposure requires a currency-specific model"
                )
            params_by_ccy[ccy] = ccy_params
        ir_params = {
            ccy: self._fx_utils.build_lgm_params(
                alpha=(
                    tuple(float(x) for x in params_by_ccy[ccy]["alpha_times"]),
                    tuple(float(x) for x in params_by_ccy[ccy]["alpha_values"]),
                ),
                kappa=(
                    tuple(float(x) for x in params_by_ccy[ccy]["kappa_times"]),
                    tuple(float(x) for x in params_by_ccy[ccy]["kappa_values"]),
                ),
                shift=float(params_by_ccy[ccy]["shift"]),
                scaling=float(params_by_ccy[ccy]["scaling"]),
            )
            for ccy in ir_ccys
        }
        default_factor_order = tuple(
            [*(f"IR:{ccy}" for ccy in ir_ccys), *(f"FX:{pair}" for pair in fx_pairs)]
        )
        corr_default = self._build_shared_fx_correlation(snapshot, tuple(ir_ccys), tuple(fx_pairs))
        ir_models = None
        fx_vols = {}
        log_s0 = {}
        rd_minus_rf = {}
        sim_xml = snapshot.config.xml_buffers.get("simulation.xml", "")
        try:
            sim_root = ET.fromstring(sim_xml) if sim_xml else None
        except ET.ParseError as exc:
            raise EngineRunError(f"Cannot parse simulation.xml FX calibration grid: {exc}") from exc
        for pair in fx_pairs:
            pair6 = pair.replace("/", "")
            max_maturity = max(float(pair_maturities.get(pair, 0.0)), 1.0 / 365.25)
            foreign, _ = pair.split("/", 1)
            model_node = None
            if sim_root is not None:
                fx_models = sim_root.find("./CrossAssetModel/ForeignExchangeModels")
                if fx_models is not None:
                    model_node = fx_models.find(f"./CrossCcyLGM[@foreignCcy='{foreign}']")
                    if model_node is None:
                        model_node = fx_models.find("./CrossCcyLGM[@foreignCcy='default']")
            raw_grid = (
                model_node.findtext("./Sigma/TimeGrid")
                if model_node is not None
                else None
            )
            sigma_grid = tuple(
                float(token)
                for token in str(raw_grid or "").replace(",", " ").split()
            )
            market_key = pair6 if pair6 in inputs.fx_vols else pair6[3:] + pair6[:3]
            atm_quotes = inputs.fx_vols.get(market_key, ())
            calibrate = (
                model_node is not None
                and (model_node.findtext("./Sigma/Calibrate") or "Y").strip().upper()
                in {"Y", "YES", "TRUE", "1"}
            )
            calibration_type = (
                (model_node.findtext("./CalibrationType") or "Bootstrap").strip().lower()
                if model_node is not None else "none"
            )
            sigma_type = (
                (model_node.findtext("./Sigma/ParamType") or "Piecewise").strip().lower()
                if model_node is not None else "piecewise"
            )
            try:
                if not calibrate:
                    raw_values = model_node.findtext("./Sigma/InitialValue") if model_node is not None else None
                    if not raw_values and strict_input_only:
                        raise ValueError("uncalibrated FX sigma has no configured InitialValue")
                    sigma_values = tuple(
                        float(token) for token in re.split(r"[\s,]+", (raw_values or "0.1").strip()) if token
                    )
                    if sigma_type == "constant":
                        sigma_times = ()
                        if len(sigma_values) != 1:
                            raise ValueError("constant FX sigma requires exactly one InitialValue")
                    else:
                        if not sigma_grid and strict_input_only:
                            raise ValueError("uncalibrated piecewise FX sigma has no configured TimeGrid")
                        if len(sigma_values) != len(sigma_grid) + 1:
                            raise ValueError("configured FX sigma values do not match TimeGrid")
                        sigma_times = sigma_grid
                    fx_vols[pair] = (sigma_times, sigma_values)
                elif not atm_quotes:
                    if strict_input_only:
                        raise ValueError(f"no raw ATM FX volatility quotes for configured CAM factor {pair}")
                    fallback_vol = _fx_vol_for_trade(inputs, pair6, max_maturity, default=0.15)
                    fx_vols[pair] = (tuple(), (float(fallback_vol),))
                else:
                    if calibration_type == "bootstrap" and sigma_type == "piecewise":
                        if ir_models is None:
                            ir_models = {
                                ccy: self._lgm_mod.LGM1F(params) for ccy, params in ir_params.items()
                            }
                        raw_expiries = model_node.findtext("./CalibrationOptions/Expiries") or ""
                        expiry_tokens = tuple(
                            token for token in re.split(r"[\s,]+", raw_expiries.strip()) if token
                        )
                        if not expiry_tokens:
                            raise ValueError("FX bootstrap has no CalibrationOptions/Expiries")
                        ql = self._lgm_mod._load_quantlib()
                        asof = ql.DateParser.parseISO(str(snapshot.config.asof)[:10])
                        dc = ql.Actual365Fixed()
                        expiry_times = []
                        for token in expiry_tokens:
                            expiry_date = (
                                ql.DateParser.parseISO(token)
                                if re.fullmatch(r"\d{4}-\d{2}-\d{2}", token)
                                else asof + ql.Period(token)
                            )
                            expiry_times.append(float(dc.yearFraction(asof, expiry_date)))
                        foreign, domestic = pair.split("/", 1)
                        indices = {label: i for i, label in enumerate(default_factor_order)}
                        fx_index = indices[f"FX:{pair}"]
                        initial_tokens = re.split(
                            r"[\s,]+", (model_node.findtext("./Sigma/InitialValue") or "").strip()
                        )
                        initial_tokens = [token for token in initial_tokens if token]
                        if not initial_tokens:
                            if strict_input_only:
                                raise ValueError("FX bootstrap has no configured sigma InitialValue")
                            initial_tokens = ["0.1"]
                        sigma_times, sigma_values = _calibrate_cclgm_fx_sigma_from_atm_quotes(
                            atm_quotes,
                            expiry_times,
                            ir_models[domestic],
                            ir_models[foreign],
                            rho_dom_foreign=float(
                                corr_default[indices[f"IR:{domestic}"], indices[f"IR:{foreign}"]]
                            ),
                            rho_dom_fx=float(corr_default[indices[f"IR:{domestic}"], fx_index]),
                            rho_foreign_fx=float(corr_default[indices[f"IR:{foreign}"], fx_index]),
                            initial_sigma=float(initial_tokens[0]),
                        )
                    elif strict_input_only:
                        raise ValueError(
                            "input-only FX calibration supports Bootstrap with Piecewise sigma"
                        )
                    else:
                        sigma_times, sigma_values = _piecewise_fx_sigma_from_atm_quotes(
                            atm_quotes, sigma_grid
                        )
                    fx_vols[pair] = (sigma_times, sigma_values)
            except ValueError as exc:
                if strict_input_only:
                    raise EngineRunError(
                        f"Cannot build input-only FX sigma curve for {pair}: {exc}"
                    ) from exc
                fallback_vol = _fx_vol_for_trade(inputs, pair6, max_maturity, default=0.15)
                fx_vols[pair] = (tuple(), (float(fallback_vol),))
            spot = max(_spot_from_quotes(pair6, inputs, default=1.0), 1.0e-12)
            log_s0[pair] = float(np.log(spot))
            rd_minus_rf[pair] = _fx_carry_for_pair(pair, inputs, horizon=max_maturity)

        base_factor = f"IR:{base_ccy}"
        direct_ore_sobol = rng_mode == "ore_sobol_bridge" and base_x_paths is None
        ore_factor_indices: Dict[str, int] = {}
        if direct_ore_sobol:
            layout = self._ore_sobol_direct_factor_layout(snapshot)
            raw_factor_labels = tuple(str(label) for label in layout["factor_labels"])
            mapped_labels: List[str] = []
            for raw_index, raw_label in enumerate(raw_factor_labels):
                if raw_label.startswith("IR:"):
                    mapped_label = raw_label
                elif raw_label.startswith("FX:"):
                    foreign = raw_label.split(":", 1)[1].strip().upper()
                    mapped_pair = f"{foreign}/{base_ccy}"
                    mapped_label = f"FX:{mapped_pair}"
                else:
                    continue
                if mapped_label in default_factor_order:
                    if mapped_label in ore_factor_indices:
                        raise EngineRunError(f"Duplicate ORE CAM factor mapping for {mapped_label}")
                    ore_factor_indices[mapped_label] = raw_index
                    mapped_labels.append(mapped_label)
            if set(mapped_labels) != set(default_factor_order):
                missing_labels = sorted(set(default_factor_order).difference(mapped_labels))
                raise EngineRunError(
                    "Cannot map all active Python factors to the ORE CAM Sobol layout: "
                    + ", ".join(missing_labels)
                )
            factor_order = tuple(mapped_labels)
        elif base_x_paths is not None and base_factor in default_factor_order:
            factor_order = (base_factor, *(label for label in default_factor_order if label != base_factor))
        else:
            factor_order = default_factor_order
        corr = corr_default
        if factor_order != default_factor_order:
            permutation = [default_factor_order.index(label) for label in factor_order]
            corr = corr[np.ix_(permutation, permutation)]
        hybrid = self._fx_utils.LgmFxHybrid(
            self._fx_utils.MultiCcyLgmParams(
                ir_params=ir_params,
                fx_vols=fx_vols,
                corr=corr,
                factor_ordering=factor_order,
            )
        )
        rng = np.random.default_rng(inputs.seed + 17)
        normal_draws = None
        if direct_ore_sobol:
            rng_settings = self._python_lgm_rng_settings(snapshot)
            process_times = self._lgm_mod.build_ore_process_time_grid(
                self._ore_sobol_mandatory_times(snapshot),
                steps_per_year=int(rng_settings["time_steps_per_year"]),
            )
            if process_times.shape != np.asarray(inputs.times).shape or not np.allclose(
                process_times, np.asarray(inputs.times, dtype=float), rtol=0.0, atol=1.0e-12
            ):
                raise EngineRunError(
                    "Multi-factor ORE Sobol simulation requires the Python valuation grid to match "
                    "the configured ORE process grid"
                )
            try:
                generator = self._lgm_mod.make_ore_gaussian_rng(
                    inputs.seed,
                    sequence_type="SobolBrownianBridge",
                    steps=len(inputs.times) - 1,
                    factors=int(layout["factor_count"]),
                    ordering=str(rng_settings["ordering"]),
                    direction_integers=str(rng_settings["direction_integers"]),
                )
            except (ImportError, ValueError, AttributeError) as exc:
                raise EngineRunError(f"Cannot construct full-factor ORE Sobol generator: {exc}") from exc
            n_steps = len(inputs.times) - 1
            normal_draws = np.empty((int(n_paths), n_steps, hybrid.n_factors), dtype=float)
            for path_index in range(int(n_paths)):
                full_path = np.asarray(generator.next_path(), dtype=float)
                if full_path.shape != (n_steps, int(layout["factor_count"])):
                    raise EngineRunError(
                        "Full-factor ORE Sobol generator returned an unexpected path shape: "
                        f"{full_path.shape}"
                    )
                for factor_index, label in enumerate(factor_order):
                    normal_draws[path_index, :, factor_index] = full_path[:, ore_factor_indices[label]]
            rng = None
        elif base_x_paths is not None and base_factor in factor_order:
            base_x = np.asarray(base_x_paths, dtype=float)
            expected_shape = (len(inputs.times), int(n_paths))
            if base_x.shape != expected_shape:
                raise EngineRunError(
                    "Base-currency LGM paths do not match the shared FX simulation grid: "
                    f"expected {expected_shape}, got {base_x.shape}"
                )
            if factor_order[0] != base_factor:
                raise EngineRunError(
                    "Shared FX factor ordering must place the base-currency LGM factor first"
                )
            n_steps = len(inputs.times) - 1
            normal_draws = rng.standard_normal((int(n_paths), n_steps, hybrid.n_factors))
            zeta_increments = np.diff(hybrid.ir_models[base_ccy].zeta(inputs.times))
            base_increments = np.diff(base_x, axis=0)
            base_scales = np.sqrt(np.maximum(zeta_increments, 0.0))
            base_normals = np.divide(
                base_increments,
                base_scales[:, None],
                out=np.zeros_like(base_increments),
                where=base_scales[:, None] > 1.0e-15,
            )
            # With the base IR factor first, the Cholesky transform leaves its
            # Brownian shock unchanged. Reusing the primary LGM innovations
            # keeps domestic rates, foreign rates, and FX on the same paths.
            normal_draws[:, :, 0] = base_normals.T
        sim = hybrid.simulate_paths(
            times=inputs.times,
            n_paths=n_paths,
            rng=rng if normal_draws is None else None,
            normal_draws=normal_draws,
            log_s0=log_s0,
            rd_minus_rf=rd_minus_rf,
            cam_domestic_ccy=base_ccy,
            discount_curves=inputs.discount_curves,
        )
        cross_rate_targets = set(all_fx_pairs)
        cross_rate_targets.update(
            f"{base}/{quote}"
            for base in ir_ccys
            for quote in ir_ccys
            if base != quote
        )
        missing_crosses = _add_derived_fx_cross_rates(sim, sorted(cross_rate_targets))
        if strict_input_only and missing_crosses:
            required_forward_pairs = {
                f"{spec.trade.product.pair[:3].upper()}/{spec.trade.product.pair[3:].upper()}"
                for spec in inputs.trade_specs
                if spec.kind == "FXForward" and isinstance(spec.trade.product, FXForward)
            }
            unsupported = sorted(required_forward_pairs.intersection(missing_crosses))
            if unsupported:
                raise EngineRunError(
                    "Cannot build stochastic cross-FX paths from the configured CAM factors for: "
                    + ", ".join(unsupported)
                )
        return _SharedFxSimulation(hybrid=hybrid, sim=sim, pair_keys=tuple(fx_pairs))

    def _build_shared_fx_correlation(
        self,
        snapshot: XVASnapshot,
        ir_ccys: Tuple[str, ...],
        fx_pairs: Tuple[str, ...],
    ) -> np.ndarray:
        labels = [f"IR:{ccy}" for ccy in ir_ccys] + [f"FX:{pair}" for pair in fx_pairs]
        corr = np.eye(len(labels), dtype=float)
        # ORE-backed snapshots often carry the original XML buffers without a
        # normalized RuntimeConfig.  In that case the configured CAM
        # correlations still define the model and must not silently become an
        # identity matrix.
        entries: Sequence[tuple[str, str, float]] = ()
        sim_xml = str(snapshot.config.xml_buffers.get("simulation.xml", ""))
        if sim_xml:
            try:
                root = ET.fromstring(sim_xml)
                xml_entries = []
                for node in root.findall("./CrossAssetModel/InstantaneousCorrelations/Correlation"):
                    left = str(node.attrib.get("factor1", "")).strip()
                    right = str(node.attrib.get("factor2", "")).strip()
                    value_text = str(node.text or "").strip()
                    if left and right and value_text:
                        xml_entries.append((left, right, float(value_text)))
                entries = tuple(xml_entries)
            except (ET.ParseError, TypeError, ValueError) as exc:
                raise EngineRunError(f"Cannot parse CAM correlations from simulation.xml: {exc}") from exc
        if not entries:
            runtime = snapshot.config.runtime
            if runtime is not None:
                entries = getattr(runtime.cross_asset_model, "correlations", ())
        if not entries:
            return corr
        for raw_left, raw_right, raw_value in entries:
            left = self._resolve_cam_factor(str(raw_left), ir_ccys, fx_pairs)
            right = self._resolve_cam_factor(str(raw_right), ir_ccys, fx_pairs)
            if left is None or right is None:
                continue
            li, ls = left
            ri, rs = right
            value = float(raw_value) * float(ls) * float(rs)
            corr[li, ri] = value
            corr[ri, li] = value
        np.fill_diagonal(corr, 1.0)
        return corr

    def _resolve_cam_factor(
        self,
        label: str,
        ir_ccys: Tuple[str, ...],
        fx_pairs: Tuple[str, ...],
    ) -> tuple[int, float] | None:
        txt = str(label).strip().upper()
        if txt.startswith("IR:"):
            ccy = txt.split(":", 1)[1]
            if ccy in ir_ccys:
                return ir_ccys.index(ccy), 1.0
            return None
        if not txt.startswith("FX:"):
            return None
        pair_txt = txt.split(":", 1)[1].replace("-", "/")
        if "/" not in pair_txt and len(pair_txt) == 6:
            pair_txt = pair_txt[:3] + "/" + pair_txt[3:]
        if pair_txt in fx_pairs:
            return len(ir_ccys) + fx_pairs.index(pair_txt), 1.0
        base, quote = pair_txt.split("/", 1)
        rev = f"{quote}/{base}"
        if rev in fx_pairs:
            return len(ir_ccys) + fx_pairs.index(rev), -1.0
        return None

    def _price_fx_forward(
        self,
        trade: Trade,
        inputs: _PythonLgmInputs,
        n_times: int,
        n_paths: int,
        shared_sim: _SharedFxSimulation | None = None,
    ) -> np.ndarray:
        return _lgm_price_fx_forward(
            self,
            trade,
            inputs,
            n_times,
            n_paths,
            shared_sim=shared_sim,
        )

    def _price_fx_forward_deterministic(
        self,
        trade: Trade,
        inputs: _PythonLgmInputs,
        n_times: int,
        n_paths: int,
    ) -> np.ndarray:
        return _lgm_price_fx_forward_deterministic(trade, inputs, n_times, n_paths)

    def _fx_forward_closeout_paths(
        self,
        trade: Trade,
        npv_paths: np.ndarray,
        times: np.ndarray,
        observation_times: np.ndarray,
        closeout_times: np.ndarray,
    ) -> np.ndarray:
        return _fx_forward_closeout_paths(trade, npv_paths, times, observation_times, closeout_times)

    def _build_irs_legs(self, trade: Trade, mapped: MappedInputs, snapshot: XVASnapshot) -> Dict[str, np.ndarray]:
        portfolio_xml = mapped.xml_buffers.get("portfolio.xml", "")
        simulation_xml = mapped.xml_buffers.get("simulation.xml", "")
        cache_key = self._portfolio_cache_key(trade, snapshot, portfolio_xml, simulation_xml)
        cached_legs = self._irs_leg_cache.get(cache_key)
        if cached_legs is not None:
            return cached_legs
        if portfolio_xml:
            asof = self._normalized_asof(snapshot)
            try:
                # Portfolio event times must use the same clock as ORE's
                # simulation/exposure grid. In particular, the default grid
                # clock is Actual/Actual(ISDA), not the curve-node clock.
                time_day_counter = self._day_counter_from_sim_xml(simulation_xml) if simulation_xml else "A365F"
                legs = self._irs_utils.load_swap_legs_from_portfolio_root(
                    self._portfolio_root_from_xml(portfolio_xml),
                    trade.trade_id,
                    asof,
                    time_day_counter=time_day_counter,
                )
                if simulation_xml:
                    try:
                        legs["node_tenors"] = self._simulation_node_tenors_from_xml(simulation_xml)
                        legs["node_tenor_periods"] = self._simulation_node_tenor_periods_from_xml(simulation_xml)
                    except Exception:
                        pass
                self._augment_irs_overnight_metadata_from_portfolio_xml(legs, portfolio_xml, trade.trade_id)
                result = self._apply_historical_fixings_to_legs(snapshot, trade, legs)
                self._irs_leg_cache[cache_key] = result
                return result
            except Exception as exc:
                import warnings as _warnings
                _warnings.warn(
                    f"Failed to load legs from portfolio.xml for trade {trade.trade_id}: {exc}",
                    UserWarning,
                    stacklevel=2,
                )
        result = self._apply_historical_fixings_to_legs(
            snapshot,
            trade,
            lgm_inputs._build_irs_legs_from_trade(trade, snapshot.config.asof),
        )
        self._irs_leg_cache[cache_key] = result
        return result

    def _augment_irs_overnight_metadata_from_portfolio_xml(
        self,
        legs: Dict[str, np.ndarray],
        portfolio_xml: str,
        trade_id: str,
    ) -> None:
        if not portfolio_xml or "float_overnight_indexed" in legs:
            return
        try:
            root = self._portfolio_root_from_xml(portfolio_xml)
        except Exception:
            return
        trade_node = root.find(f"./Trade[@id='{trade_id}']")
        if trade_node is None:
            return
        float_leg = None
        for leg in trade_node.findall(".//SwapData/LegData"):
            if (leg.findtext("./LegType") or "").strip().upper() == "FLOATING":
                float_leg = leg
                break
        if float_leg is None:
            return
        fld = float_leg.find("./FloatingLegData")
        if fld is None:
            return
        index_name = (fld.findtext("./Index") or "").strip().upper()
        overnight_indexed = _forward_index_family(index_name) == "1D"
        legs["float_overnight_indexed"] = overnight_indexed
        legs["float_index"] = index_name
        legs["float_cap"] = float((fld.findtext("./Caps/Cap") or "").strip() or "nan") if (fld.findtext("./Caps/Cap") or "").strip() else None
        legs["float_floor"] = float((fld.findtext("./Floors/Floor") or "").strip() or "nan") if (fld.findtext("./Floors/Floor") or "").strip() else None
        lookback_txt = (fld.findtext("./Lookback") or "").strip()
        rate_cutoff_txt = (fld.findtext("./RateCutoff") or "").strip()
        legs["float_lookback_days"] = int(round(_parse_ore_tenor_to_years(lookback_txt) * 365.0)) if lookback_txt not in {"", "0D", "0d"} else 0
        legs["float_rate_cutoff"] = int(rate_cutoff_txt or "0")
        legs["float_naked_option"] = (fld.findtext("./NakedOption") or "false").strip().lower() == "true"
        legs["float_local_cap_floor"] = (fld.findtext("./LocalCapFloor") or "false").strip().lower() == "true"
        legs["float_apply_observation_shift"] = (fld.findtext("./ApplyObservationShift") or "false").strip().lower() == "true"
        legs["float_is_in_arrears"] = (fld.findtext("./IsInArrears") or "false").strip().lower() == "true"
        legs["float_is_averaged"] = (fld.findtext("./IsAveraged") or "false").strip().lower() == "true"
        legs["float_has_sub_periods"] = (fld.findtext("./HasSubPeriods") or "false").strip().lower() == "true"
        fixing_days = (fld.findtext("./FixingDays") or "").strip()
        legs["float_fixing_days"] = (
            int(fixing_days)
            if fixing_days
            else self._irs_utils._default_ibor_fixing_days(index_name)
        )
        spread = float((fld.findtext("./Spreads/Spread") or "0").strip() or 0.0)
        gearing = float((fld.findtext("./Gearings/Gearing") or "1").strip() or 1.0)
        if "float_spread" not in legs:
            legs["float_spread"] = np.full_like(np.asarray(legs.get("float_accrual", []), dtype=float), spread)
        if "float_gearing" not in legs:
            legs["float_gearing"] = np.full_like(np.asarray(legs.get("float_accrual", []), dtype=float), gearing)

    def _parse_generic_cashflow_schedule(
        self,
        cashflow_node: ET.Element,
        *,
        asof: Any,
        sign: float = 1.0,
    ) -> Optional[Dict[str, np.ndarray]]:
        parse_date = self._irs_utils._parse_yyyymmdd
        time_from_dates = self._irs_utils._time_from_dates
        entries: list[tuple[Any, float]] = []
        for flow_node in cashflow_node.findall("./Cashflow"):
            for amount_node in flow_node.findall("./Amount"):
                pay_date_txt = (amount_node.get("date") or amount_node.get("Date") or "").strip()
                amount_txt = (amount_node.text or "").strip()
                if not pay_date_txt or not amount_txt:
                    continue
                try:
                    entries.append((parse_date(pay_date_txt), float(amount_txt)))
                except Exception:
                    continue
        if not entries:
            payment_date = (
                (cashflow_node.findtext("./PaymentDate") or "").strip()
                or (cashflow_node.findtext("./Date") or "").strip()
            )
            amount_txt = (
                (cashflow_node.findtext("./Amount") or "").strip()
                or (cashflow_node.findtext("./CashflowAmount") or "").strip()
            )
            if payment_date and amount_txt:
                try:
                    entries.append((parse_date(payment_date), float(amount_txt)))
                except Exception:
                    return None
        if not entries:
            return None
        entries.sort(key=lambda item: item[0])
        pay_time = np.asarray([time_from_dates(asof, pay_date, "A365F") for pay_date, _ in entries], dtype=float)
        amount = float(sign) * np.asarray([cash_amount for _, cash_amount in entries], dtype=float)
        live_mask = pay_time >= -1.0e-12
        return {
            "pay_time": pay_time[live_mask].copy(),
            "amount": amount[live_mask].copy(),
        }

    def _build_generic_rate_swap_legs(
        self,
        trade: Trade,
        snapshot: XVASnapshot,
    ) -> Optional[Dict[str, object]]:
        cache_key = self._portfolio_cache_key(trade, snapshot)
        if cache_key in self._generic_rate_swap_legs_cache:
            return self._generic_rate_swap_legs_cache[cache_key]
        xml_cache_key = self._generic_xml_cache_key(trade, snapshot)
        cached_xml_result = self._generic_rate_swap_legs_xml_cache.get(xml_cache_key)
        if cached_xml_result is not None or xml_cache_key in self._generic_rate_swap_legs_xml_cache:
            self._generic_rate_swap_legs_cache[cache_key] = cached_xml_result
            return cached_xml_result
        product = trade.product
        if not isinstance(product, GenericProduct):
            return None
        if str(product.payload.get("trade_type", "")).strip() != "Swap":
            return None
        xml = str(product.payload.get("xml", "")).strip()
        if "<SwapData" not in xml:
            return None
        try:
            trade_root = ET.fromstring("<Trade>{}</Trade>".format(xml))
        except Exception:
            return None
        swap = trade_root.find("./SwapData")
        if swap is None:
            return None
        leg_nodes = swap.findall("./LegData")
        if not leg_nodes:
            return None

        asof = self._irs_utils._parse_yyyymmdd(self._normalized_asof(snapshot))
        parse_date = self._irs_utils._parse_yyyymmdd
        build_schedule = self._irs_utils._build_schedule
        schedule_from_leg = getattr(self._irs_utils, "_schedule_from_leg", None)
        time_from_dates = self._irs_utils._time_from_dates
        year_fraction = self._irs_utils._year_fraction
        advance_business_days = self._irs_utils._advance_business_days
        infer_index_day_counter = self._irs_utils._infer_index_day_counter
        conventions_xml = snapshot.config.xml_buffers.get("conventions.xml", "")

        rate_legs: List[Dict[str, object]] = []
        ccy = None
        for leg in leg_nodes:
            leg_type = (leg.findtext("./LegType") or "").strip()
            leg_type_upper = leg_type.upper()
            if leg_type_upper not in {"FIXED", "FLOATING", "CMS", "CMSSPREAD", "DIGITALCMSSPREAD", "CASHFLOW"}:
                return None
            leg_ccy = (leg.findtext("./Currency") or "").strip().upper() or snapshot.config.base_currency.upper()
            ccy = ccy or leg_ccy
            payer = (leg.findtext("./Payer") or "").strip().lower() == "true"
            sign = -1.0 if payer else 1.0
            if leg_type_upper == "CASHFLOW":
                cashflow = leg.find("./CashflowData")
                if cashflow is None:
                    return None
                parsed_cashflows = self._parse_generic_cashflow_schedule(cashflow, asof=asof, sign=sign)
                if parsed_cashflows is None:
                    return None
                if np.asarray(parsed_cashflows.get("pay_time", []), dtype=float).size == 0:
                    continue
                rate_legs.append(
                    {
                        "kind": "CASHFLOW",
                        "ccy": leg_ccy,
                        "sign": sign,
                        "pay_time": np.asarray(parsed_cashflows["pay_time"], dtype=float),
                        "amount": np.asarray(parsed_cashflows["amount"], dtype=float),
                    }
                )
                continue
            dc = (leg.findtext("./DayCounter") or "A365").strip()
            pay_conv = (leg.findtext("./PaymentConvention") or "F").strip()
            notional_payment_lag = int((leg.findtext("./NotionalPaymentLag") or leg.findtext("./PaymentLag") or "0").strip() or 0)
            notional_initial_exchange = (leg.findtext("./Notionals/Exchanges/NotionalInitialExchange") or "false").strip().lower() == "true"
            notional_final_exchange = (leg.findtext("./Notionals/Exchanges/NotionalFinalExchange") or "false").strip().lower() == "true"
            notional_amort_exchange = (leg.findtext("./Notionals/Exchanges/NotionalAmortizingExchange") or "false").strip().lower() == "true"
            fx_reset_node = leg.find("./Notionals/FXReset")
            fx_reset: Dict[str, object] | None = None
            if fx_reset_node is not None:
                fx_index = (fx_reset_node.findtext("./FXIndex") or "").strip().upper()
                foreign_currency = (fx_reset_node.findtext("./ForeignCurrency") or "").strip().upper()
                fx_convention = self._resolve_fx_index_convention(
                    conventions_xml,
                    fx_index,
                    foreign_currency,
                    leg_ccy,
                )
                fx_reset = {
                    "foreign_currency": foreign_currency,
                    "foreign_amount": float((fx_reset_node.findtext("./ForeignAmount") or "0").strip() or 0.0),
                    "fx_index": fx_index,
                    "fixing_days": int(fx_convention.get("spot_days", 2) or 2),
                    "fixing_calendar": str(fx_convention.get("advance_calendar", "") or f"{foreign_currency},{leg_ccy}"),
                    "points_factor": float(fx_convention.get("points_factor", 10000.0) or 10000.0),
                    "spot_relative": bool(fx_convention.get("spot_relative", True)),
                    "reset_start_date": (fx_reset_node.findtext("./StartDate") or "").strip(),
                }
            rules = leg.find("./ScheduleData/Rules")
            tenor = (rules.findtext("./Tenor") if rules is not None else "") or ""
            cal = (
                (rules.findtext("./Calendar") if rules is not None else None)
                or leg.findtext("./Currency")
                or snapshot.config.base_currency
                or "TARGET"
            ).strip()
            if schedule_from_leg is not None:
                try:
                    s_dates, e_dates, p_dates = schedule_from_leg(leg, pay_convention=pay_conv)
                except Exception:
                    return None
                if notional_payment_lag:
                    adjust_date = getattr(self._irs_utils, "_adjust_date", None)
                    p_dates = np.asarray(
                        [
                            (adjust_date(advance_business_days(d, notional_payment_lag, leg_ccy), pay_conv, leg_ccy) if adjust_date is not None else advance_business_days(d, notional_payment_lag, leg_ccy))
                            for d in e_dates
                        ],
                        dtype=object,
                    )
            else:
                if rules is None:
                    return None
                start = parse_date((rules.findtext("./StartDate") or "").strip())
                end = parse_date((rules.findtext("./EndDate") or "").strip())
                tenor = (rules.findtext("./Tenor") or "").strip()
                conv = (rules.findtext("./Convention") or pay_conv).strip()
                s_dates, e_dates, p_dates = build_schedule(start, end, tenor, cal, conv, pay_convention=pay_conv)
            s_t = np.asarray([time_from_dates(asof, d, "A365F") for d in s_dates], dtype=float)
            e_t = np.asarray([time_from_dates(asof, d, "A365F") for d in e_dates], dtype=float)
            p_t = np.asarray([time_from_dates(asof, d, "A365F") for d in p_dates], dtype=float)
            accr = np.asarray([year_fraction(sd, ed, dc) for sd, ed in zip(s_dates, e_dates)], dtype=float)
            notionals = np.asarray(self._irs_utils.expand_leg_notionals(leg, s_dates, e_dates), dtype=float)
            leg_info: Dict[str, object] = {
                "kind": leg_type_upper,
                "ccy": leg_ccy,
                "notional": notionals,
                "sign": sign,
                "start_time": s_t,
                "end_time": e_t,
                "pay_time": p_t,
                "accrual": accr,
                "schedule_tenor": tenor,
                "calendar": cal,
                "day_counter": dc,
                "notional_payment_lag": notional_payment_lag,
                "notional_initial_exchange": notional_initial_exchange,
                "notional_final_exchange": notional_final_exchange,
                "notional_amortizing_exchange": notional_amort_exchange,
                "fx_reset": fx_reset,
            }
            if leg_type_upper == "FIXED":
                rate = float((leg.findtext("./FixedLegData/Rates/Rate") or "0").strip())
                amount = sign * notionals * rate * accr
                leg_info["fixed_rate"] = np.full_like(accr, rate)
                leg_info["amount"] = amount
            elif leg_type_upper == "FLOATING":
                fld = leg.find("./FloatingLegData")
                if fld is None:
                    return None
                index_name = (fld.findtext("./Index") or "").strip().upper()
                schedule_rule = (rules.findtext("./Rule") or "Forward").strip().upper() if rules is not None else "FORWARD"
                spread_nodes = [node for node in fld.findall("./Spreads/Spread") if (node.text or "").strip()]
                gearing_nodes = [node for node in fld.findall("./Gearings/Gearing") if (node.text or "").strip()]
                spread, _ = self._irs_utils._expand_notional_nodes(spread_nodes, s_dates, default_value=0.0)
                gearing, _ = self._irs_utils._expand_notional_nodes(gearing_nodes, s_dates, default_value=1.0)
                cap_txt = (fld.findtext("./Caps/Cap") or "").strip()
                floor_txt = (fld.findtext("./Floors/Floor") or "").strip()
                fixing_days = int((fld.findtext("./FixingDays") or "2").strip() or 2)
                in_arrears = (fld.findtext("./IsInArrears") or "false").strip().lower() == "true"
                lookback_txt = (fld.findtext("./Lookback") or "").strip()
                rate_cutoff_txt = (fld.findtext("./RateCutoff") or "").strip()
                naked_option = (fld.findtext("./NakedOption") or "false").strip().lower() == "true"
                local_cap_floor = (fld.findtext("./LocalCapFloor") or "false").strip().lower() == "true"
                is_averaged = (fld.findtext("./IsAveraged") or "false").strip().lower() == "true"
                has_sub_periods = (fld.findtext("./HasSubPeriods") or "false").strip().lower() == "true"
                index_dc = infer_index_day_counter(index_name, fallback=dc)
                overnight_indexed = _forward_index_family(index_name) == "1D"
                lookback_days = 0
                if lookback_txt not in {"", "0D", "0d"}:
                    try:
                        lookback_days = int(round(_parse_ore_tenor_to_years(lookback_txt) * 365.0))
                    except Exception:
                        return None
                rate_cutoff = int(rate_cutoff_txt or "0")
                if (lookback_days or rate_cutoff or naked_option or local_cap_floor) and not overnight_indexed:
                    # ORE's overnight indexed cap/floor machinery supports these
                    # fields for overnight indices, but the generic floating-leg
                    # path does not implement them for ibor-style coupons.
                    return None
                leg_info["index_name"] = index_name
                leg_info["schedule_rule"] = schedule_rule
                leg_info["spread"] = np.asarray(spread, dtype=float)
                leg_info["gearing"] = np.asarray(gearing, dtype=float)
                leg_info["cap"] = float(cap_txt) if cap_txt else None
                leg_info["floor"] = float(floor_txt) if floor_txt else None
                leg_info["overnight_indexed"] = overnight_indexed
                leg_info["is_averaged"] = is_averaged
                leg_info["has_sub_periods"] = has_sub_periods
                leg_info["lookback_days"] = lookback_days
                leg_info["rate_cutoff"] = rate_cutoff
                leg_info["apply_observation_shift"] = (fld.findtext("./ApplyObservationShift") or "false").strip().lower() == "true"
                leg_info["local_cap_floor"] = local_cap_floor
                leg_info["naked_option"] = naked_option
                leg_info["is_in_arrears"] = in_arrears
                leg_info["fixing_days"] = fixing_days
                if is_averaged:
                    fix_dates = [
                        self._irs_utils._average_overnight_coupon_fixing_date(
                            sd,
                            ed,
                            calendar=cal,
                            fixing_days=fixing_days,
                            rate_cutoff=rate_cutoff,
                        )
                        for sd, ed in zip(s_dates, e_dates)
                    ]
                else:
                    fix_base_dates = e_dates if in_arrears else s_dates
                    fix_dates = [advance_business_days(d, -fixing_days, cal) for d in fix_base_dates]
                leg_info["fixing_time"] = np.asarray([time_from_dates(asof, fd, "A365F") for fd in fix_dates], dtype=float)
                leg_info["start_date"] = np.asarray([d.isoformat() for d in s_dates], dtype=object)
                leg_info["end_date"] = np.asarray([d.isoformat() for d in e_dates], dtype=object)
                leg_info["pay_date"] = np.asarray([d.isoformat() for d in p_dates], dtype=object)
                leg_info["fixing_date"] = np.asarray([d.isoformat() for d in fix_dates], dtype=object)
                leg_info["index_accrual"] = np.asarray([year_fraction(sd, ed, index_dc) for sd, ed in zip(s_dates, e_dates)], dtype=float)
                leg_info["quoted_coupon"] = np.zeros_like(accr)
            elif leg_type_upper == "CMS":
                fld = leg.find("./CMSLegData")
                if fld is None:
                    return None
                index_name = (fld.findtext("./Index") or "").strip().upper()
                spread_nodes = [node for node in fld.findall("./Spreads/Spread") if (node.text or "").strip()]
                gearing_nodes = [node for node in fld.findall("./Gearings/Gearing") if (node.text or "").strip()]
                spread, _ = self._irs_utils._expand_notional_nodes(spread_nodes, s_dates, default_value=0.0)
                gearing, _ = self._irs_utils._expand_notional_nodes(gearing_nodes, s_dates, default_value=1.0)
                fixing_days = int((fld.findtext("./FixingDays") or "2").strip() or 2)
                in_arrears = (fld.findtext("./IsInArrears") or "false").strip().lower() == "true"
                fix_base_dates = e_dates if in_arrears else s_dates
                fix_dates = [advance_business_days(d, -fixing_days, cal) for d in fix_base_dates]
                leg_info["index_name"] = index_name
                leg_info["spread"] = np.asarray(spread, dtype=float)
                leg_info["gearing"] = np.asarray(gearing, dtype=float)
                leg_info["is_in_arrears"] = in_arrears
                leg_info["fixing_days"] = fixing_days
                leg_info["fixing_time"] = np.asarray([time_from_dates(asof, fd, "A365F") for fd in fix_dates], dtype=float)
                leg_info["quoted_coupon"] = np.zeros_like(accr)
            elif leg_type_upper == "CMSSPREAD":
                fld = leg.find("./CMSSpreadLegData")
                if fld is None:
                    return None
                index1 = (fld.findtext("./Index1") or "").strip().upper()
                index2 = (fld.findtext("./Index2") or "").strip().upper()
                spread_nodes = [node for node in fld.findall("./Spreads/Spread") if (node.text or "").strip()]
                gearing_nodes = [node for node in fld.findall("./Gearings/Gearing") if (node.text or "").strip()]
                spread, _ = self._irs_utils._expand_notional_nodes(spread_nodes, s_dates, default_value=0.0)
                gearing, _ = self._irs_utils._expand_notional_nodes(gearing_nodes, s_dates, default_value=1.0)
                cap_txt = (fld.findtext("./Caps/Cap") or "").strip()
                floor_txt = (fld.findtext("./Floors/Floor") or "").strip()
                fixing_days = int((fld.findtext("./FixingDays") or "2").strip() or 2)
                in_arrears = (fld.findtext("./IsInArrears") or "false").strip().lower() == "true"
                fix_base_dates = e_dates if in_arrears else s_dates
                fix_dates = [advance_business_days(d, -fixing_days, cal) for d in fix_base_dates]
                leg_info["index_name_1"] = index1
                leg_info["index_name_2"] = index2
                leg_info["spread"] = np.asarray(spread, dtype=float)
                leg_info["gearing"] = np.asarray(gearing, dtype=float)
                leg_info["cap"] = float(cap_txt) if cap_txt else None
                leg_info["floor"] = float(floor_txt) if floor_txt else None
                leg_info["naked_option"] = (fld.findtext("./NakedOption") or "false").strip().lower() == "true"
                leg_info["is_in_arrears"] = in_arrears
                leg_info["fixing_days"] = fixing_days
                leg_info["fixing_time"] = np.asarray([time_from_dates(asof, fd, "A365F") for fd in fix_dates], dtype=float)
                leg_info["quoted_coupon"] = np.zeros_like(accr)
            else:
                fld = leg.find("./DigitalCMSSpreadLegData")
                if fld is None:
                    return None
                cms = fld.find("./CMSSpreadLegData")
                if cms is None:
                    return None
                index1 = (cms.findtext("./Index1") or "").strip().upper()
                index2 = (cms.findtext("./Index2") or "").strip().upper()
                spread_nodes = [node for node in cms.findall("./Spreads/Spread") if (node.text or "").strip()]
                gearing_nodes = [node for node in cms.findall("./Gearings/Gearing") if (node.text or "").strip()]
                spread, _ = self._irs_utils._expand_notional_nodes(spread_nodes, s_dates, default_value=0.0)
                gearing, _ = self._irs_utils._expand_notional_nodes(gearing_nodes, s_dates, default_value=1.0)
                fixing_days = int((cms.findtext("./FixingDays") or "2").strip() or 2)
                in_arrears = (cms.findtext("./IsInArrears") or "false").strip().lower() == "true"
                fix_base_dates = e_dates if in_arrears else s_dates
                fix_dates = [advance_business_days(d, -fixing_days, cal) for d in fix_base_dates]
                leg_info["index_name_1"] = index1
                leg_info["index_name_2"] = index2
                leg_info["spread"] = np.asarray(spread, dtype=float)
                leg_info["gearing"] = np.asarray(gearing, dtype=float)
                call_strike_txt = (fld.findtext("./CallStrikes/Strike") or "").strip()
                call_payoff_txt = (fld.findtext("./CallPayoffs/Payoff") or "").strip()
                put_strike_txt = (fld.findtext("./PutStrikes/Strike") or "").strip()
                put_payoff_txt = (fld.findtext("./PutPayoffs/Payoff") or "").strip()
                leg_info["call_strike"] = float(call_strike_txt) if call_strike_txt else math.nan
                leg_info["call_payoff"] = float(call_payoff_txt) if call_payoff_txt else math.nan
                leg_info["put_strike"] = float(put_strike_txt) if put_strike_txt else math.nan
                leg_info["put_payoff"] = float(put_payoff_txt) if put_payoff_txt else math.nan
                leg_info["call_position"] = -1.0 if (fld.findtext("./CallPosition") or "Long").strip().lower() == "short" else 1.0
                leg_info["put_position"] = -1.0 if (fld.findtext("./PutPosition") or "Long").strip().lower() == "short" else 1.0
                leg_info["is_call_atm_included"] = (fld.findtext("./IsCallATMIncluded") or "false").strip().lower() == "true"
                leg_info["is_put_atm_included"] = (fld.findtext("./IsPutATMIncluded") or "false").strip().lower() == "true"
                leg_info["naked_option"] = (cms.findtext("./NakedOption") or "false").strip().lower() == "true"
                leg_info["is_in_arrears"] = in_arrears
                leg_info["fixing_days"] = fixing_days
                leg_info["fixing_time"] = np.asarray([time_from_dates(asof, fd, "A365F") for fd in fix_dates], dtype=float)
                leg_info["quoted_coupon"] = np.zeros_like(accr)
            live_mask = p_t >= -1.0e-12
            if not np.any(live_mask):
                continue
            leg_info = _filter_leg_arrays_by_mask(leg_info, live_mask)
            rate_legs.append(leg_info)

        result = self._apply_historical_fixings_to_generic_rate_legs(
            snapshot,
            {"ccy": ccy or snapshot.config.base_currency.upper(), "rate_legs": rate_legs},
        )
        self._generic_rate_swap_legs_cache[cache_key] = result
        self._generic_rate_swap_legs_xml_cache[xml_cache_key] = result
        return result

    def _build_generic_cashflow_state(
        self,
        trade: Trade,
        snapshot: XVASnapshot,
    ) -> Optional[Dict[str, object]]:
        cache_key = self._portfolio_cache_key(trade, snapshot)
        if cache_key in self._generic_cashflow_state_cache:
            return self._generic_cashflow_state_cache[cache_key]
        xml_cache_key = self._generic_xml_cache_key(trade, snapshot)
        cached_xml_result = self._generic_cashflow_state_xml_cache.get(xml_cache_key)
        if cached_xml_result is not None or xml_cache_key in self._generic_cashflow_state_xml_cache:
            self._generic_cashflow_state_cache[cache_key] = cached_xml_result
            return cached_xml_result
        product = trade.product
        if not isinstance(product, GenericProduct):
            return None
        if str(product.payload.get("trade_type", "")).strip() != "Cashflow":
            return None
        xml = str(product.payload.get("xml", "")).strip()
        if "<CashflowData" not in xml:
            return None
        try:
            trade_root = ET.fromstring(f"<Trade>{xml}</Trade>")
        except Exception:
            return None
        cashflow = trade_root.find("./CashflowData")
        if cashflow is None:
            return None
        ccy = (cashflow.findtext("./Currency") or snapshot.config.base_currency).strip().upper()
        asof = self._irs_utils._parse_yyyymmdd(self._normalized_asof(snapshot))
        cashflow_state = self._parse_generic_cashflow_schedule(cashflow, asof=asof, sign=1.0)
        if cashflow_state is None:
            return None
        result = {
            "ccy": ccy,
            "pay_time": np.asarray(cashflow_state["pay_time"], dtype=float),
            "amount": np.asarray(cashflow_state["amount"], dtype=float),
        }
        self._generic_cashflow_state_cache[cache_key] = result
        self._generic_cashflow_state_xml_cache[xml_cache_key] = result
        return result

    def _build_generic_fra_state(
        self,
        trade: Trade,
        snapshot: XVASnapshot,
    ) -> Optional[Dict[str, object]]:
        cache_key = self._portfolio_cache_key(trade, snapshot)
        if cache_key in self._generic_fra_state_cache:
            return self._generic_fra_state_cache[cache_key]
        xml_cache_key = self._generic_xml_cache_key(trade, snapshot)
        cached_xml_result = self._generic_fra_state_xml_cache.get(xml_cache_key)
        if cached_xml_result is not None or xml_cache_key in self._generic_fra_state_xml_cache:
            self._generic_fra_state_cache[cache_key] = cached_xml_result
            return cached_xml_result
        product = trade.product
        if not isinstance(product, GenericProduct):
            return None
        if str(product.payload.get("trade_type", "")).strip() != "ForwardRateAgreement":
            return None
        xml = str(product.payload.get("xml", "")).strip()
        if "<ForwardRateAgreementData" not in xml:
            return None
        try:
            trade_root = ET.fromstring(f"<Trade>{xml}</Trade>")
        except Exception:
            return None
        data = trade_root.find("./ForwardRateAgreementData")
        if data is None:
            return None
        try:
            asof = self._irs_utils._parse_yyyymmdd(self._normalized_asof(snapshot))
            start_date = self._irs_utils._parse_yyyymmdd((data.findtext("./StartDate") or "").strip())
            end_date = self._irs_utils._parse_yyyymmdd((data.findtext("./EndDate") or "").strip())
            index_name = (data.findtext("./Index") or "").strip().upper()
            day_counter = self._irs_utils._infer_index_day_counter(index_name, fallback="A360")
            result = {
                "ccy": (data.findtext("./Currency") or snapshot.config.base_currency).strip().upper(),
                "index_name": index_name,
                "notional": float((data.findtext("./Notional") or "0").strip() or 0.0),
                "strike": float((data.findtext("./Strike") or "0").strip() or 0.0),
                "position": -1.0 if (data.findtext("./LongShort") or "Long").strip().lower() == "short" else 1.0,
                "start_time": float(self._irs_utils._time_from_dates(asof, start_date, "A365F")),
                "end_time": float(self._irs_utils._time_from_dates(asof, end_date, "A365F")),
                "accrual": float(self._irs_utils._year_fraction(start_date, end_date, day_counter)),
                "day_counter": day_counter,
            }
        except Exception:
            result = None
        self._generic_fra_state_cache[cache_key] = result
        self._generic_fra_state_xml_cache[xml_cache_key] = result
        return result

    def _build_generic_capfloor_state(
        self,
        trade: Trade,
        snapshot: XVASnapshot,
    ) -> Optional[Dict[str, object]]:
        cache_key = self._portfolio_cache_key(trade, snapshot)
        if cache_key in self._generic_capfloor_state_cache:
            return self._generic_capfloor_state_cache[cache_key]
        xml_cache_key = self._generic_xml_cache_key(trade, snapshot)
        cached_xml_result = self._generic_capfloor_state_xml_cache.get(xml_cache_key)
        if cached_xml_result is not None or xml_cache_key in self._generic_capfloor_state_xml_cache:
            result = self._clone_cached_trade_state(cached_xml_result, trade.trade_id)
            self._generic_capfloor_state_cache[cache_key] = result
            return result
        product = trade.product
        if not isinstance(product, GenericProduct):
            return None
        if str(product.payload.get("trade_type", "")).strip() != "CapFloor":
            return None
        xml = str(product.payload.get("xml", "")).strip()
        if "<CapFloorData" not in xml:
            return None
        try:
            trade_root = ET.fromstring(f"<Trade>{xml}</Trade>")
        except Exception:
            return None
        data = trade_root.find("./CapFloorData")
        leg = data.find("./LegData") if data is not None else None
        if data is None or leg is None:
            return None
        if (leg.findtext("./LegType") or "").strip().upper() != "FLOATING":
            return None
        asof = self._irs_utils._parse_yyyymmdd(self._normalized_asof(snapshot))
        parse_date = self._irs_utils._parse_yyyymmdd
        build_schedule = self._irs_utils._build_schedule
        schedule_from_leg = getattr(self._irs_utils, "_schedule_from_leg", None)
        time_from_dates = self._irs_utils._time_from_dates
        year_fraction = self._irs_utils._year_fraction
        advance_business_days = self._irs_utils._advance_business_days
        rules = leg.find("./ScheduleData/Rules")
        fld = leg.find("./FloatingLegData")
        if fld is None:
            return None
        pay_conv = (leg.findtext("./PaymentConvention") or "F").strip()
        tenor = (rules.findtext("./Tenor") if rules is not None else "") or ""
        cal = (
            (rules.findtext("./Calendar") if rules is not None else None)
            or leg.findtext("./Currency")
            or snapshot.config.base_currency
            or "TARGET"
        ).strip()
        if schedule_from_leg is not None:
            try:
                s_dates, e_dates, p_dates = schedule_from_leg(leg, pay_convention=pay_conv)
            except Exception:
                return None
        else:
            if rules is None:
                return None
            start = parse_date((rules.findtext("./StartDate") or "").strip())
            end = parse_date((rules.findtext("./EndDate") or "").strip())
            tenor = (rules.findtext("./Tenor") or "").strip()
            conv = (rules.findtext("./Convention") or pay_conv).strip()
            s_dates, e_dates, p_dates = build_schedule(start, end, tenor, cal, conv, pay_convention=pay_conv)
        dc = (leg.findtext("./DayCounter") or "A365").strip()
        start_t = np.asarray([time_from_dates(asof, d, "A365F") for d in s_dates], dtype=float)
        end_t = np.asarray([time_from_dates(asof, d, "A365F") for d in e_dates], dtype=float)
        pay_t = np.asarray([time_from_dates(asof, d, "A365F") for d in p_dates], dtype=float)
        accr = np.asarray([year_fraction(sd, ed, dc) for sd, ed in zip(s_dates, e_dates)], dtype=float)
        fixing_days = int((fld.findtext("./FixingDays") or "2").strip() or 2)
        in_arrears = (fld.findtext("./IsInArrears") or "false").strip().lower() == "true"
        fixing_base = e_dates if in_arrears else s_dates
        fixing_dates = [advance_business_days(d, -fixing_days, cal) for d in fixing_base]
        fixing_t = np.asarray([time_from_dates(asof, d, "A365F") for d in fixing_dates], dtype=float)
        index_name = (fld.findtext("./Index") or "").strip().upper()
        index_accrual_all = np.asarray(
            [time_from_dates(start_date, end_date, "A360") for start_date, end_date in zip(s_dates, e_dates)],
            dtype=float,
        )
        live = (pay_t >= -1.0e-12) & (end_t >= start_t - 1.0e-12) & (pay_t >= end_t - 1.0e-12)
        if not np.any(live):
            self._generic_capfloor_state_cache[cache_key] = None
            self._generic_capfloor_state_xml_cache[xml_cache_key] = None
            return None
        start_t = start_t[live]
        end_t = end_t[live]
        pay_t = pay_t[live]
        accr = accr[live]
        fixing_t = fixing_t[live]
        index_accrual = index_accrual_all[live]
        notionals = np.asarray(self._irs_utils.expand_leg_notionals(leg, s_dates, e_dates), dtype=float)
        if notionals.size == live.size:
            notionals = notionals[live]
        elif notionals.size != start_t.size:
            if notionals.size >= live.size:
                notionals = notionals[live][: start_t.size]
            else:
                notionals = np.resize(notionals, start_t.size)
        spread_nodes = [node for node in fld.findall("./Spreads/Spread") if (node.text or "").strip()]
        gearing_nodes = [node for node in fld.findall("./Gearings/Gearing") if (node.text or "").strip()]
        spread, _ = self._irs_utils._expand_notional_nodes(spread_nodes, s_dates, default_value=0.0)
        gearing, _ = self._irs_utils._expand_notional_nodes(gearing_nodes, s_dates, default_value=1.0)
        spread = np.asarray(spread, dtype=float)
        gearing = np.asarray(gearing, dtype=float)
        if spread.size == live.size:
            spread = spread[live]
        if gearing.size == live.size:
            gearing = gearing[live]
        cap_text = (data.findtext("./Caps/Cap") or "").strip()
        floor_text = (data.findtext("./Floors/Floor") or "").strip()
        if not cap_text and not floor_text:
            return None
        long_short = (data.findtext("./LongShort") or "Long").strip().lower()
        position = -1.0 if long_short == "short" else 1.0
        ccy = (leg.findtext("./Currency") or snapshot.config.base_currency).strip().upper()
        common_definition = {
            "trade_id": trade.trade_id,
            "ccy": ccy,
            "start_time": start_t,
            "end_time": end_t,
            "pay_time": pay_t,
            "accrual": accr,
            "notional": notionals,
            "gearing": np.asarray(gearing, dtype=float),
            "spread": np.asarray(spread, dtype=float),
            "fixing_time": fixing_t,
            "fixing_date": np.asarray([d.isoformat() for d in fixing_dates], dtype=object)[live],
        }
        definitions = []
        if cap_text:
            definitions.append(
                self._ir_options_mod.CapFloorDef(
                    **common_definition,
                    option_type="cap",
                    strike=np.full_like(accr, float(cap_text)),
                    position=position,
                )
            )
        if floor_text:
            definitions.append(
                self._ir_options_mod.CapFloorDef(
                    **common_definition,
                    option_type="floor",
                    strike=np.full_like(accr, float(floor_text)),
                    # ORE defines a collar as long cap minus long floor.
                    position=-position if cap_text else position,
                )
            )
        definition = definitions[0]
        result = {
            "definition": definition,
            "definitions": definitions,
            "ccy": ccy,
            "index_name": index_name,
            "index_accrual": index_accrual,
        }
        self._generic_capfloor_state_cache[cache_key] = result
        self._generic_capfloor_state_xml_cache[xml_cache_key] = result
        return result

    def _build_generic_swaption_state(
        self,
        trade: Trade,
        snapshot: XVASnapshot,
    ) -> Optional[Dict[str, object]]:
        cache_key = self._portfolio_cache_key(trade, snapshot)
        if cache_key in self._generic_swaption_state_cache:
            return self._generic_swaption_state_cache[cache_key]
        xml_cache_key = self._generic_xml_cache_key(trade, snapshot)
        cached_xml_result = self._generic_swaption_state_xml_cache.get(xml_cache_key)
        if cached_xml_result is not None or xml_cache_key in self._generic_swaption_state_xml_cache:
            result = self._clone_cached_trade_state(cached_xml_result, trade.trade_id)
            self._generic_swaption_state_cache[cache_key] = result
            return result
        product = trade.product
        if not isinstance(product, GenericProduct):
            return None
        if str(product.payload.get("trade_type", "")).strip() != "Swaption":
            return None
        xml = str(product.payload.get("xml", "")).strip()
        if "<SwaptionData" not in xml:
            return None
        try:
            trade_root = ET.fromstring(f"<Trade id=\"{trade.trade_id}\"><TradeType>Swaption</TradeType>{xml}</Trade>")
        except Exception:
            return None
        style = (trade_root.findtext("./SwaptionData/OptionData/Style") or "").strip().lower()
        if style not in {"european", "bermudan"}:
            return None
        premium_records = lgm_inputs._parse_swaption_premium_records(trade_root)
        asof = self._normalized_asof(snapshot)
        fake_root = ET.fromstring(f"<Portfolio>{ET.tostring(trade_root, encoding='unicode')}</Portfolio>")
        try:
            underlying_legs = self._irs_utils.load_swap_legs_from_portfolio_root(fake_root, trade.trade_id, asof)
        except Exception:
            return None
        exercise_nodes = trade_root.findall("./SwaptionData/OptionData/ExerciseDates/ExerciseDate")
        exercise_dates = [
            self._irs_utils._parse_yyyymmdd((node.text or "").strip())
            for node in exercise_nodes
            if (node.text or "").strip()
        ]
        if style == "european" and len(exercise_dates) != 1:
            return None
        if len(exercise_dates) == 0:
            return None
        asof_date = self._irs_utils._parse_yyyymmdd(asof)
        live_exercise_dates = [dt for dt in exercise_dates if dt >= asof_date]
        if style == "european" and len(live_exercise_dates) != 1:
            return None
        if len(live_exercise_dates) == 0:
            return None
        exercise_times = np.asarray(
            [float(self._irs_utils._time_from_dates(asof_date, dt, "A365F")) for dt in live_exercise_dates],
            dtype=float,
        )
        fixed_leg = next((leg for leg in trade_root.findall("./SwaptionData/LegData") if (leg.findtext("./LegType") or "").strip().lower() == "fixed"), None)
        float_index = str(underlying_legs.get("float_index", "")).upper()
        ccy = (
            (fixed_leg.findtext("./Currency") if fixed_leg is not None else None)
            or trade_root.findtext("./SwaptionData/LegData/Currency")
            or snapshot.config.base_currency
        ).strip().upper()
        long_short = (trade_root.findtext("./SwaptionData/OptionData/LongShort") or "Long").strip().lower()
        option_type = (trade_root.findtext("./SwaptionData/OptionData/OptionType") or "Call").strip().lower()
        exercise_sign = 1.0 if option_type == "call" else -1.0
        premium_sign = 1.0 if long_short != "short" else -1.0
        if long_short == "short":
            exercise_sign *= -1.0
        bermudan = self._ir_options_mod.BermudanSwaptionDef(
            trade_id=trade.trade_id,
            exercise_times=exercise_times,
            underlying_legs=underlying_legs,
            exercise_sign=exercise_sign,
            settlement=(trade_root.findtext("./SwaptionData/OptionData/Settlement") or "Physical").strip().lower(),
        )
        notional = float(np.max(np.abs(np.asarray(underlying_legs.get("fixed_notional", [0.0]), dtype=float))))
        result = {
            "definition": bermudan,
            "ccy": ccy,
            "notional": notional,
            "underlying_legs": underlying_legs,
            "index_name": float_index,
            "style": style,
            "premium_records": premium_records,
            "premium_sign": premium_sign,
            "long_short": long_short,
        }
        self._generic_swaption_state_cache[cache_key] = result
        self._generic_swaption_state_xml_cache[xml_cache_key] = result
        return result

    def _build_bermudan_swaption_state(
        self,
        trade: Trade,
        snapshot: XVASnapshot,
        mapped: MappedInputs,
    ) -> Optional[Dict[str, object]]:
        product = trade.product
        if isinstance(product, GenericProduct):
            state = self._build_generic_swaption_state(trade, snapshot)
            if state is not None and str(state.get("style", "")).lower() == "bermudan":
                return state
            return None
        if not isinstance(product, BermudanSwaption):
            return None
        portfolio_xml = mapped.xml_buffers.get("portfolio.xml", "")
        if not portfolio_xml:
            return None
        asof = self._normalized_asof(snapshot)
        try:
            underlying_legs = self._irs_utils.load_swap_legs_from_portfolio_root(
                self._portfolio_root_from_xml(portfolio_xml),
                trade.trade_id,
                asof,
            )
        except Exception:
            return None
        asof_date = self._irs_utils._parse_yyyymmdd(asof)
        live_exercise_dates = []
        for d in product.exercise_dates:
            dt = self._irs_utils._parse_yyyymmdd(d)
            if dt >= asof_date:
                live_exercise_dates.append(dt)
        if len(live_exercise_dates) == 0:
            return None
        exercise_times = np.asarray(
            [float(self._irs_utils._time_from_dates(asof_date, dt, "A365F")) for dt in live_exercise_dates],
            dtype=float,
        )
        option_type = str(getattr(product, "option_type", "Call")).strip().lower()
        exercise_sign = 1.0 if option_type == "call" else -1.0
        if str(product.long_short).strip().lower() == "short":
            exercise_sign *= -1.0
        definition = self._ir_options_mod.BermudanSwaptionDef(
            trade_id=trade.trade_id,
            exercise_times=exercise_times,
            underlying_legs=underlying_legs,
            exercise_sign=exercise_sign,
            settlement=str(product.settlement).strip().lower(),
        )
        notional = float(np.max(np.abs(np.asarray(underlying_legs.get("fixed_notional", [0.0]), dtype=float))))
        return {
            "definition": definition,
            "ccy": str(product.ccy).upper(),
            "notional": notional,
            "underlying_legs": underlying_legs,
            "index_name": str(underlying_legs.get("float_index", "")).upper(),
            "style": "bermudan",
        }

    def _apply_historical_fixings_to_generic_rate_legs(
        self,
        snapshot: XVASnapshot,
        legs: Dict[str, object],
    ) -> Dict[str, object]:
        asof = self._normalized_asof(snapshot)
        fixings = self._fixings_lookup(snapshot)
        for leg in legs.get("rate_legs", []):
            fixing_time = np.asarray(leg.get("fixing_time", []), dtype=float)
            if fixing_time.size == 0:
                continue
            fixed_mask = np.zeros(fixing_time.shape, dtype=bool)
            coupon = np.asarray(leg.get("quoted_coupon", np.zeros(fixing_time.shape)), dtype=float).copy()
            if leg.get("kind") in {"FLOATING", "CMS"}:
                index_name = str(leg.get("index_name", "")).upper()
                if bool(leg.get("overnight_indexed", False)) and not _is_bma_sifma_index(index_name):
                    leg["quoted_coupon"] = coupon
                    leg["is_historically_fixed"] = fixed_mask
                    continue
                for i, ft in enumerate(fixing_time):
                    fixing_date = self._date_from_time_cached(snapshot, float(ft))
                    key = (index_name, fixing_date)
                    if fixing_date <= asof and key in fixings:
                        coupon[i] = fixings[key]
                        fixed_mask[i] = True
            leg["quoted_coupon"] = coupon
            leg["is_historically_fixed"] = fixed_mask
        return legs

    def _apply_historical_fixings_to_legs(
        self, snapshot: XVASnapshot, trade: Trade, legs: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        fix_t = np.asarray(legs.get("float_fixing_time", []), dtype=float)
        if fix_t.size == 0:
            return legs
        asof = self._normalized_asof(snapshot)
        fixings = self._fixings_lookup(snapshot)
        p = trade.product
        assert isinstance(p, IRS)
        index_name = str(legs.get("float_index", trade.additional_fields.get("index", _default_index_for_ccy(p.ccy)))).upper()
        coupons = np.asarray(legs.get("float_coupon", np.zeros_like(fix_t)), dtype=float).copy()
        fixed_mask = np.asarray(legs.get("float_is_historically_fixed", np.zeros(fix_t.shape, dtype=bool)), dtype=bool).copy()
        for i, ft in enumerate(fix_t):
            fixing_date = self._date_from_time_cached(snapshot, float(ft))
            if fixing_date <= asof:
                key = (index_name, fixing_date)
                if key in fixings:
                    coupons[i] = fixings[key]
                    fixed_mask[i] = True
        legs["float_coupon"] = coupons
        legs["float_is_historically_fixed"] = fixed_mask
        return legs

    def _compute_realized_float_coupons(
        self,
        model: Any,
        p0_disc: Callable[[float], float],
        p0_fwd: Callable[[float], float],
        legs: Dict[str, np.ndarray],
        sim_times: np.ndarray,
        x_paths_on_sim_grid: np.ndarray,
        ctx: _PricingContext | None = None,
        ccy: str | None = None,
    ) -> np.ndarray | None:
        s = np.asarray(legs.get("float_start_time", []), dtype=float)
        if s.size == 0:
            return None
        quoted_coupon = np.asarray(legs.get("float_coupon", np.zeros_like(s)), dtype=float)
        fixed_mask = np.asarray(legs.get("float_is_historically_fixed", np.zeros(s.shape, dtype=bool)), dtype=bool)
        fixing_kwargs = {}
        if ctx is not None:
            target_fwd = self._resolve_index_curve(
                ctx.inputs,
                str(ccy or ctx.inputs.model_ccy),
                str(legs.get("float_index", "")),
                simulation=False,
            )
            fixing_kwargs = {
                "fixing_update_times": np.asarray(ctx.inputs.valuation_times, dtype=float),
                "fixing_update_dates": ctx.inputs.observation_dates,
                "asof_date": ctx.inputs.asof,
                "model_day_counter": self._day_counter_from_sim_xml(
                    (ctx.snapshot.config.xml_buffers or {}).get("simulation.xml", "")
                ),
                "target_forward_curve": target_fwd,
            }
            node_grid = self._scenario_node_tenor_grid(legs, ctx.inputs, ctx.snapshot)
            if node_grid is not None:
                coordinates = self._scenario_curve_time_coordinates(
                    legs, ctx.inputs, ctx.snapshot, target_fwd, np.asarray([], dtype=float)
                )
                if coordinates is not None:
                    fixing_kwargs.update({
                        "scenario_node_tenors": node_grid,
                        "scenario_interpolation_tenors": coordinates[0],
                        "scenario_curve_day_counter": getattr(target_fwd, "curve_day_counter", None),
                    })
        out = self._irs_utils.compute_realized_float_coupons(
            model=model,
            p0_disc=p0_disc,
            p0_fwd=p0_fwd,
            legs=legs,
            sim_times=sim_times,
            x_paths_on_sim_grid=x_paths_on_sim_grid,
            **fixing_kwargs,
        )
        if np.any(fixed_mask):
            out[fixed_mask, :] = quoted_coupon[fixed_mask, None]
        return out

    def _validated_grid_indices(
        self,
        inputs: _PythonLgmInputs,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        times = inputs.times
        valuation_times = inputs.valuation_times
        obs_times = inputs.observation_times
        obs_closeout_times = inputs.observation_closeout_times
        valuation_idx = np.searchsorted(times, valuation_times)
        obs_idx = np.searchsorted(times, obs_times)
        obs_closeout_idx = np.searchsorted(times, obs_closeout_times)
        for name, idx, target in (
            ("Observation", obs_idx, obs_times),
            ("Valuation", valuation_idx, valuation_times),
            ("Sticky closeout", obs_closeout_idx, obs_closeout_times),
        ):
            if idx.size != target.size or np.any(idx >= times.size) or np.any(np.abs(times[idx] - target) > 1.0e-10):
                raise EngineRunError(f"{name} times are not aligned with the fixed pricing grid")
        if len(inputs.observation_dates) == obs_times.size:
            obs_dates = list(inputs.observation_dates)
        else:
            obs_dates = [
                (datetime.fromisoformat(inputs.asof).date() + timedelta(days=int(round(float(t) * 365.0)))).isoformat()
                for t in obs_times
            ]
        return valuation_idx, obs_idx, obs_closeout_idx, obs_dates

    def _fail_on_trade_nan(self, spec: _TradeSpec, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=float)
        if not np.isnan(arr).any():
            return
        idx = np.argwhere(np.isnan(arr))[0]
        raise EngineRunError(
            f"NaN detected in native trade pricing for {spec.trade.trade_id} ({spec.kind}) "
            f"at time_index={int(idx[0])}, path_index={int(idx[1])}"
        )

    def _price_trade_paths(
        self,
        spec: _TradeSpec,
        ctx: _PricingContext,
    ) -> tuple[np.ndarray | None, bool]:
        def _freeze_value(value: object) -> object:
            if isinstance(value, Mapping):
                return tuple(sorted((str(k), _freeze_value(v)) for k, v in value.items()))
            if isinstance(value, (list, tuple)):
                return tuple(_freeze_value(v) for v in value)
            try:
                arr = np.asarray(value)
                if arr.ndim > 0:
                    arr = np.ascontiguousarray(arr)
                    if arr.dtype.kind in {"f", "i", "u", "b"}:
                        return arr.shape, arr.dtype.str, arr.tobytes()
                    return arr.shape, arr.dtype.str, tuple(map(str, arr.reshape(-1).tolist()))
            except Exception:
                pass
            if isinstance(value, (str, int, float, bool, type(None))):
                return value
            return str(value)

        trade_cache_key = None
        if spec.kind in {"IRS", "RateSwap"}:
            trade_cache_key = (
                "trade_paths",
                spec.kind,
                spec.ccy,
                float(spec.notional),
                _freeze_value(spec.legs),
                _freeze_value(spec.sticky_state),
                ctx.irs_backend is not None,
                tuple(getattr(ctx.shared_fx_sim, "pair_keys", ()) or ()),
            )
            cached_trade = ctx.trade_value_cache.get(trade_cache_key)
            if cached_trade is not None:
                ctx.last_trade_backend = f"{spec.kind.lower()}-cache"
                ctx.last_trade_backend_detail = "economic-definition"
                return cached_trade
        handlers = {
            "IRS": self._price_trade_irs_paths,
            "RateSwap": self._price_trade_rate_swap_paths,
            "FXForward": self._price_trade_fx_forward_paths,
            "CapFloor": self._price_trade_capfloor_paths,
            "Swaption": self._price_trade_swaption_paths,
            "Cashflow": self._price_trade_cashflow_paths,
            "FRA": self._price_trade_fra_paths,
            "InflationSwap": self._price_trade_inflation_swap_paths,
            "InflationCapFloor": self._price_trade_inflation_capfloor_paths,
        }
        handler = handlers.get(spec.kind)
        if handler is None:
            return None, False
        result = handler(spec, ctx)
        if trade_cache_key is not None:
            ctx.trade_value_cache[trade_cache_key] = result
        return result

    @staticmethod
    def _model_for_currency(ctx: _PricingContext, currency: str) -> Any:
        """Return the calibrated rate model used by a currency's simulated state."""
        ccy = str(currency).strip().upper()
        shared = ctx.shared_fx_sim
        if shared is not None:
            models = getattr(getattr(shared, "hybrid", None), "ir_models", {})
            if ccy in models:
                return models[ccy]
        if ccy != ctx.inputs.model_ccy.upper():
            raise EngineRunError(
                f"No calibrated LGM model or simulated state is available for {ccy}"
            )
        return ctx.model

    @staticmethod
    def _paths_for_currency(ctx: _PricingContext, currency: str) -> np.ndarray:
        """Return the LGM state paths matching a currency-specific rate model."""
        ccy = str(currency).strip().upper()
        shared = ctx.shared_fx_sim
        if shared is not None:
            paths = shared.sim.get("x", {}).get(ccy)
            if paths is not None:
                return np.asarray(paths, dtype=float)
        if ccy != ctx.inputs.model_ccy.upper():
            raise EngineRunError(
                f"No simulated LGM state paths are available for {ccy}"
            )
        return np.asarray(ctx.x_paths, dtype=float)

    def _deterministic_irs_t0_value(
        self, spec: _TradeSpec, ctx: _PricingContext
    ) -> np.ndarray | None:
        """Value a vanilla IRS at asof directly from input curves and fixings.

        The cube's t0 value should be a market valuation, not a Monte Carlo
        estimate of future coupon realizations. This anchors only the first
        valuation row; later exposure dates continue to use simulated paths.
        """
        legs = spec.legs or {}
        if bool(legs.get("float_overnight_indexed", False)):
            return None
        inputs = ctx.inputs
        ccy = str(spec.ccy).upper()
        p_disc = inputs.discount_curves.get(ccy)
        if p_disc is None:
            return None
        index_name = str(
            legs.get("float_index", spec.trade.additional_fields.get("index", _default_index_for_ccy(ccy)))
        )
        p_fwd = self._resolve_index_curve(inputs, ccy, index_name, simulation=False)

        fixed_pay = np.asarray(legs.get("fixed_pay_time", []), dtype=float)
        fixed_amount = np.asarray(legs.get("fixed_amount", []), dtype=float)
        fixed_live = (fixed_pay >= 0.0) & (fixed_pay > 1.0e-12)
        pv = float(
            np.sum(
                fixed_amount[fixed_live]
                * np.asarray([float(p_disc(float(t))) for t in fixed_pay[fixed_live]], dtype=float)
            )
        )

        pay = np.asarray(legs.get("float_pay_time", []), dtype=float)
        start = np.asarray(legs.get("float_start_time", []), dtype=float)
        end = np.asarray(legs.get("float_end_time", []), dtype=float)
        accrual = np.asarray(legs.get("float_accrual", []), dtype=float)
        index_accrual = np.asarray(legs.get("float_index_accrual", accrual), dtype=float)
        notional = np.asarray(legs.get("float_notional", np.ones_like(pay)), dtype=float)
        sign = np.asarray(legs.get("float_sign", np.ones_like(pay)), dtype=float)
        spread = np.asarray(legs.get("float_spread", np.zeros_like(pay)), dtype=float)
        gearing = np.asarray(legs.get("float_gearing", np.ones_like(pay)), dtype=float)
        fixing_time = np.asarray(legs.get("float_fixing_time", start), dtype=float)
        coupon = np.asarray(legs.get("float_coupon", np.zeros_like(pay)), dtype=float)
        fixed_mask = np.asarray(
            legs.get("float_is_historically_fixed", np.zeros_like(pay, dtype=bool)), dtype=bool
        )
        if not pay.size or any(
            arr.size != pay.size
            for arr in (start, end, accrual, index_accrual, notional, sign, spread, gearing, fixing_time, coupon, fixed_mask)
        ):
            return None
        live = (pay >= 0.0) & (pay > 1.0e-12)
        if np.any(live):
            coupon_at_t0 = np.empty(int(np.sum(live)), dtype=float)
            live_indices = np.flatnonzero(live)
            for out_i, i in enumerate(live_indices):
                if fixed_mask[i]:
                    coupon_at_t0[out_i] = float(coupon[i])
                else:
                    tau = float(index_accrual[i])
                    if tau <= 0.0:
                        return None
                    p_start = float(p_fwd(max(0.0, float(start[i]))))
                    p_end = float(p_fwd(float(end[i])))
                    if p_end <= 0.0:
                        return None
                    forward = (p_start / p_end - 1.0) / tau
                    coupon_at_t0[out_i] = float(gearing[i]) * forward + float(spread[i])
            amounts = sign[live] * notional[live] * accrual[live] * coupon_at_t0
            pv += float(
                np.sum(
                    amounts
                    * np.asarray([float(p_disc(float(t))) for t in pay[live]], dtype=float)
                )
            )

        local_values = np.full((1, ctx.n_paths), pv, dtype=float)
        converted = self._convert_path_grid_to_reporting_ccy(
            local_values,
            local_ccy=ccy,
            report_ccy=inputs.model_ccy.upper(),
            inputs=inputs,
            shared_fx_sim=ctx.shared_fx_sim,
        )
        return np.asarray(converted[0], dtype=float)

    def _price_trade_irs_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray, bool]:
        inputs = ctx.inputs
        model = self._model_for_currency(ctx, spec.ccy)
        x_paths = self._paths_for_currency(ctx, spec.ccy)
        p_disc = inputs.discount_curves[spec.ccy]
        legs = spec.legs or {}
        index_name = str(legs.get("float_index", spec.trade.additional_fields.get("index", _default_index_for_ccy(spec.ccy))))
        p_fwd = self._resolve_index_curve(inputs, spec.ccy, index_name)
        realized_coupon = ctx.realized_float_coupon_cache.get(spec.trade.trade_id)
        if realized_coupon is None:
            realized_coupon = self._compute_realized_float_coupons(
                ctx=ctx,
                model=model,
                p0_disc=p_disc,
                p0_fwd=p_fwd,
                legs=legs,
                sim_times=inputs.times,
                x_paths_on_sim_grid=x_paths,
                ccy=spec.ccy,
            )
            if realized_coupon is not None:
                # Sticky closeout contexts share this cache. ORE deliberately
                # skips FixingManager updates on sticky marks, so their locked
                # coupons must remain the values from the valuation context.
                ctx.realized_float_coupon_cache[spec.trade.trade_id] = realized_coupon
        use_exact_overnight = bool(legs.get("float_overnight_indexed", False)) and bool(legs.get("float_is_averaged", False))
        if use_exact_overnight:
            overnight_leg = {
                "kind": "FLOATING",
                "ccy": spec.ccy,
                "notional": np.asarray(legs.get("float_notional", []), dtype=float),
                "sign": np.asarray(legs.get("float_sign", []), dtype=float),
                "start_time": np.asarray(legs.get("float_start_time", []), dtype=float),
                "end_time": np.asarray(legs.get("float_end_time", []), dtype=float),
                "pay_time": np.asarray(legs.get("float_pay_time", []), dtype=float),
                "accrual": np.asarray(legs.get("float_accrual", []), dtype=float),
                "schedule_tenor": "",
                "calendar": "",
                "day_counter": "A365",
                "index_name": str(legs.get("float_index", "")),
                "spread": np.asarray(legs.get("float_spread", []), dtype=float),
                "gearing": np.asarray(legs.get("float_gearing", np.ones_like(np.asarray(legs.get("float_accrual", []), dtype=float))), dtype=float),
                "cap": legs.get("float_cap"),
                "floor": legs.get("float_floor"),
                "overnight_indexed": True,
                "is_averaged": True,
                "has_sub_periods": bool(legs.get("float_has_sub_periods", False)),
                "lookback_days": int(legs.get("float_lookback_days", 0) or 0),
                "rate_cutoff": int(legs.get("float_rate_cutoff", 0) or 0),
                "apply_observation_shift": bool(legs.get("float_apply_observation_shift", False)),
                "local_cap_floor": bool(legs.get("float_local_cap_floor", False)),
                "naked_option": bool(legs.get("float_naked_option", False)),
                "is_in_arrears": bool(legs.get("float_is_in_arrears", False)),
                "fixing_days": int(legs.get("float_fixing_days", 2) or 2),
                "fixing_time": np.asarray(legs.get("float_fixing_time", []), dtype=float),
                "index_accrual": np.asarray(legs.get("float_index_accrual", legs.get("float_accrual", [])), dtype=float),
                "quoted_coupon": np.asarray(legs.get("float_coupon", []), dtype=float),
            }
            vals = np.zeros((ctx.n_times, ctx.n_paths), dtype=float)
            for i, t in enumerate(inputs.times):
                pv = np.zeros((ctx.n_paths,), dtype=float)
                p_t_d = float(p_disc(float(t)))
                pay = np.asarray(legs.get("float_pay_time", []), dtype=float)
                if pay.size > 0:
                    live = (pay >= 0.0) & (pay > float(t) + 1.0e-12)
                    if np.any(live):
                        x_t = x_paths[i, :]
                        disc = model.discount_bond_paths(
                            float(t),
                            pay[live],
                            x_t,
                            p_t_d,
                            np.asarray(self._irs_utils.curve_values(p_disc, pay[live]), dtype=float),
                        )
                        coupons = self._rate_leg_coupon_paths(
                            model,
                            overnight_leg,
                            spec.ccy,
                            inputs,
                            float(t),
                            x_t,
                            snapshot=ctx.snapshot,
                        )[live, :]
                        notionals = np.asarray(legs.get("float_notional", []), dtype=float)[live]
                        accr = np.asarray(legs.get("float_accrual", []), dtype=float)[live]
                        sign = np.asarray(legs.get("float_sign", []), dtype=float)[live]
                        amount = sign[:, None] * notionals[:, None] * accr[:, None] * coupons
                        pv += np.sum(amount * disc, axis=0)
                fixed_pay = np.asarray(legs.get("fixed_pay_time", []), dtype=float)
                if fixed_pay.size > 0:
                    live_fixed = (fixed_pay >= 0.0) & (fixed_pay > float(t) + 1.0e-12)
                    if np.any(live_fixed):
                        x_t = x_paths[i, :]
                        disc = model.discount_bond_paths(
                            float(t),
                            fixed_pay[live_fixed],
                            x_t,
                            p_t_d,
                            np.asarray(self._irs_utils.curve_values(p_disc, fixed_pay[live_fixed]), dtype=float),
                        )
                        amount = np.asarray(legs.get("fixed_amount", []), dtype=float)[live_fixed]
                        pv += np.sum(amount[:, None] * disc, axis=0)
                vals[i, :] = pv
            return self._convert_path_grid_to_reporting_ccy(
                vals,
                local_ccy=spec.ccy,
                report_ccy=inputs.model_ccy,
                inputs=inputs,
                shared_fx_sim=ctx.shared_fx_sim,
            ), spec.ccy.upper() == inputs.model_ccy.upper()
        if ctx.irs_backend is None or bool(legs.get("float_overnight_indexed", False)):
            vals = np.zeros((ctx.n_times, ctx.n_paths), dtype=float)
            for i, t in enumerate(inputs.times):
                overnight_leg = None
                if float(t) <= 1.0e-12 and bool(legs.get("float_overnight_indexed", False)):
                    overnight_leg = {
                        "kind": "FLOATING",
                        "ccy": spec.ccy,
                        "notional": np.asarray(legs.get("float_notional", []), dtype=float),
                        "sign": np.asarray(legs.get("float_sign", []), dtype=float),
                        "start_time": np.asarray(legs.get("float_start_time", []), dtype=float),
                        "end_time": np.asarray(legs.get("float_end_time", []), dtype=float),
                        "pay_time": np.asarray(legs.get("float_pay_time", []), dtype=float),
                        "accrual": np.asarray(legs.get("float_accrual", []), dtype=float),
                        "schedule_tenor": "",
                        "calendar": "",
                        "day_counter": "A365",
                        "index_name": str(legs.get("float_index", "")),
                        "spread": np.asarray(legs.get("float_spread", []), dtype=float),
                        "gearing": np.asarray(legs.get("float_gearing", np.ones_like(np.asarray(legs.get("float_accrual", []), dtype=float))), dtype=float),
                        "cap": legs.get("float_cap"),
                        "floor": legs.get("float_floor"),
                        "overnight_indexed": True,
                        "is_averaged": bool(legs.get("float_is_averaged", False)),
                        "has_sub_periods": bool(legs.get("float_has_sub_periods", False)),
                        "lookback_days": int(legs.get("float_lookback_days", 0) or 0),
                        "rate_cutoff": int(legs.get("float_rate_cutoff", 0) or 0),
                        "apply_observation_shift": bool(legs.get("float_apply_observation_shift", False)),
                        "local_cap_floor": bool(legs.get("float_local_cap_floor", False)),
                        "naked_option": bool(legs.get("float_naked_option", False)),
                        "is_in_arrears": bool(legs.get("float_is_in_arrears", False)),
                        "fixing_days": int(legs.get("float_fixing_days", 2) or 2),
                        "fixing_time": np.zeros_like(np.asarray(legs.get("float_fixing_time", []), dtype=float)),
                        "index_accrual": np.asarray(legs.get("float_index_accrual", legs.get("float_accrual", [])), dtype=float),
                        "quoted_coupon": np.asarray(legs.get("float_coupon", []), dtype=float),
                    }
                    overnight_coupon_paths = None
                    if use_exact_overnight:
                        overnight_coupon_paths = self._rate_leg_coupon_paths(
                            model,
                            overnight_leg,
                            spec.ccy,
                            inputs,
                            float(t),
                            x_paths[i, :],
                            snapshot=ctx.snapshot,
                        )
                    overnight_legs = dict(legs)
                    if use_exact_overnight and overnight_coupon_paths is not None:
                        overnight_legs["float_fixing_time"] = np.asarray(legs.get("float_fixing_time", []), dtype=float)
                        realized_overnight_coupon = np.asarray(overnight_coupon_paths, dtype=float)
                    else:
                        overnight_legs["float_fixing_time"] = np.zeros_like(np.asarray(legs.get("float_fixing_time", []), dtype=float))
                        realized_overnight_coupon = np.asarray(
                            self._rate_leg_coupon_paths(
                                model,
                                overnight_leg,
                                spec.ccy,
                                inputs,
                                float(t),
                                x_paths[0, :],
                                snapshot=ctx.snapshot,
                            ),
                            dtype=float,
                        )
                    vals[i, :] = self._irs_utils.swap_npv_from_ore_legs_dual_curve(
                        model,
                        p_disc,
                        p_fwd,
                        overnight_legs,
                        float(t),
                        x_paths[i, :],
                        realized_float_coupon=realized_overnight_coupon,
                        live_float_coupon=realized_overnight_coupon if use_exact_overnight else None,
                    )
                    continue
                vals[i, :] = self._irs_utils.swap_npv_from_ore_legs_dual_curve(
                    model,
                    p_disc,
                    p_fwd,
                    legs,
                    float(t),
                    x_paths[i, :],
                    realized_float_coupon=realized_coupon,
                    live_float_coupon=realized_coupon if use_exact_overnight else None,
                )
            return self._convert_path_grid_to_reporting_ccy(
                vals,
                local_ccy=spec.ccy,
                report_ccy=inputs.model_ccy,
                inputs=inputs,
                shared_fx_sim=ctx.shared_fx_sim,
            ), spec.ccy.upper() == inputs.model_ccy.upper()
        torch_curve_ctor, torch_pricer, _, torch_device, _, _, _ = ctx.irs_backend
        curve_key = (spec.ccy, index_name)
        curve_state = ctx.irs_curve_cache.get(curve_key)
        if curve_state is None:
            sample_disc = np.unique(
                np.concatenate(
                    (
                        np.asarray([0.0], dtype=float),
                        np.asarray(inputs.times, dtype=float),
                        np.asarray(legs.get("fixed_pay_time", []), dtype=float),
                        np.asarray(legs.get("float_pay_time", []), dtype=float),
                    )
                )
            )
            sample_disc = sample_disc[np.isfinite(sample_disc)]
            sample_disc.sort()
            sample_fwd = np.unique(
                np.concatenate(
                    (
                        sample_disc,
                        np.asarray(legs.get("float_start_time", []), dtype=float),
                        np.asarray(legs.get("float_end_time", []), dtype=float),
                    )
                )
            )
            sample_fwd = sample_fwd[np.isfinite(sample_fwd)]
            sample_fwd.sort()
            curve_state = {
                "disc_curve": torch_curve_ctor(
                    times=sample_disc,
                    dfs=np.asarray([float(p_disc(float(t))) for t in sample_disc], dtype=float),
                    device=torch_device,
                ),
                "fwd_curve": torch_curve_ctor(
                    times=sample_fwd,
                    dfs=np.asarray([float(p_fwd(float(t))) for t in sample_fwd], dtype=float),
                    device=torch_device,
                ),
            }
            ctx.irs_curve_cache[curve_key] = curve_state
        pricing_legs = dict(legs)
        pricing_legs["scenario_fixing_reference_times"] = np.asarray(
            inputs.curve_reference_times
            if inputs.curve_reference_times is not None
            else inputs.times,
            dtype=float,
        )
        node_grid = self._scenario_node_tenor_grid(legs, inputs, ctx.snapshot)
        scenario_fwd_curve = None
        if node_grid is not None:
            pricing_legs["scenario_node_tenor_grid"] = node_grid
            pricing_legs["scenario_discount_node_tenor_grid"] = node_grid
            fwd_query_times = np.unique(
                np.maximum(np.concatenate(
                    (
                        np.asarray(legs.get("float_start_time", []), dtype=float),
                        np.asarray(legs.get("float_end_time", []), dtype=float),
                    )
                ), 0.0)
            )
            disc_query_times = np.unique(
                np.maximum(np.concatenate(
                    (
                        np.asarray(legs.get("fixed_pay_time", []), dtype=float),
                        np.asarray(legs.get("float_pay_time", []), dtype=float),
                    )
                ), 0.0)
            )
            fwd_coordinates = self._scenario_curve_time_coordinates(
                legs, inputs, ctx.snapshot, p_fwd, fwd_query_times
            )
            disc_coordinates = self._scenario_curve_time_coordinates(
                legs, inputs, ctx.snapshot, p_disc, disc_query_times
            )
            if fwd_coordinates is not None:
                pricing_legs["scenario_fwd_interpolation_node_tenors"] = fwd_coordinates[0]
                pricing_legs["scenario_fwd_query_times"] = fwd_query_times
                pricing_legs["scenario_fwd_query_tenors"] = fwd_coordinates[1]
            if disc_coordinates is not None:
                pricing_legs["scenario_disc_interpolation_node_tenors"] = disc_coordinates[0]
                pricing_legs["scenario_disc_query_times"] = disc_query_times
                pricing_legs["scenario_disc_query_tenors"] = disc_coordinates[1]
            # ORE's ModelImpliedYtsFwdFwdCorrected samples the configured target
            # curve first, then ScenarioSimMarket rebuilds a separate log-linear
            # curve from those conditional nodes.  Do not use the already
            # reconstructed simulation curve as the target for that first step.
            target_fwd = self._resolve_index_curve(
                inputs, spec.ccy, index_name, simulation=False
            )
            target_times = np.unique(np.concatenate((
                np.asarray(inputs.times, dtype=float),
                (np.asarray(inputs.times, dtype=float)[:, None]
                 + np.asarray(node_grid, dtype=float)).reshape(-1),
            )))
            target_times = target_times[np.isfinite(target_times) & (target_times >= 0.0)]
            scenario_fwd_curve = torch_curve_ctor(
                times=target_times,
                dfs=np.asarray([float(target_fwd(float(t))) for t in target_times], dtype=float),
                device=torch_device,
            )
        vals = torch_pricer(
            model,
            curve_state["disc_curve"],
                curve_state["fwd_curve"],
                pricing_legs,
                np.asarray(inputs.times, dtype=float),
                x_paths,
                realized_float_coupon=realized_coupon,
                live_float_coupon=realized_coupon if use_exact_overnight else None,
                scenario_fwd_curve=scenario_fwd_curve,
                return_numpy=True,
            )
        return self._convert_path_grid_to_reporting_ccy(
            vals,
            local_ccy=spec.ccy,
            report_ccy=inputs.model_ccy,
            inputs=inputs,
            shared_fx_sim=ctx.shared_fx_sim,
        ), spec.ccy.upper() == inputs.model_ccy.upper()

    def _price_trade_rate_swap_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray, bool]:
        inputs = ctx.inputs
        torch_exclusions = self._torch_rate_swap_exclusion_reasons(spec)
        if ctx.irs_backend is None or torch_exclusions:
            ctx.last_trade_backend = "rateSwap-generic"
            if torch_exclusions:
                ctx.torch_rate_swap_exclusions[spec.trade.trade_id] = torch_exclusions
                ctx.last_trade_backend_detail = "price_generic_rate_swap;torch_excluded=" + ",".join(torch_exclusions)
            else:
                ctx.last_trade_backend_detail = "price_generic_rate_swap"
            return self._price_generic_rate_swap(spec, inputs, ctx.model, ctx.x_paths, ctx.shared_fx_sim, ctx.snapshot), False
        torch_curve_ctor, _, _, torch_device, torch_plain_leg_pricer, _, _ = ctx.irs_backend
        ctx.last_trade_backend = "rateSwap-torch"
        ctx.last_trade_backend_detail = "torch_plain_leg_pricer"
        rate_legs = list((spec.legs or {}).get("rate_legs", []))
        vals = np.zeros((ctx.n_times, ctx.n_paths), dtype=float)
        report_ccy = inputs.model_ccy.upper()
        for leg in rate_legs:
            kind = str(leg.get("kind", "")).upper()
            leg_ccy = str(leg.get("ccy", spec.ccy)).upper()
            leg_model = self._model_for_currency(ctx, leg_ccy)
            leg_x_paths = self._paths_for_currency(ctx, leg_ccy)
            if kind in {"FIXED", "FLOATING"}:
                p_disc = inputs.discount_curves[leg_ccy]
                disc_key = ("disc", leg_ccy)
                disc_curve = ctx.torch_curve_cache.get(disc_key)
                if disc_curve is None:
                    sample_disc = np.unique(
                        np.concatenate(
                            (
                                np.asarray(inputs.times, dtype=float),
                                np.asarray(leg.get("pay_time", []), dtype=float),
                                np.asarray(leg.get("start_time", []), dtype=float),
                                np.asarray(leg.get("end_time", []), dtype=float),
                            )
                        )
                    )
                    sample_disc = sample_disc[np.isfinite(sample_disc)]
                    sample_disc.sort()
                    disc_curve = torch_curve_ctor(
                        times=sample_disc,
                        dfs=np.asarray([float(p_disc(float(t))) for t in sample_disc], dtype=float),
                        device=torch_device,
                    )
                    ctx.torch_curve_cache[disc_key] = disc_curve
                leg_cache_key = self._rate_leg_pricing_cache_key(leg_ccy, leg)
                cached_vals = ctx.torch_rate_leg_value_cache.get(leg_cache_key)
                if cached_vals is not None:
                    vals += cached_vals
                    continue
                fwd_curve = None
                if kind == "FLOATING":
                    index_name = str(leg.get("index_name", ""))
                    fwd_key = ("fwd", index_name.upper())
                    fwd_curve = ctx.torch_curve_cache.get(fwd_key)
                    if fwd_curve is None:
                        curve = self._resolve_index_curve(inputs, leg_ccy, index_name)
                        sample_fwd = np.unique(
                            np.concatenate(
                                (
                                    np.asarray(inputs.times, dtype=float),
                                    np.asarray(leg.get("start_time", []), dtype=float),
                                    np.asarray(leg.get("end_time", []), dtype=float),
                                )
                            )
                        )
                        sample_fwd = sample_fwd[np.isfinite(sample_fwd)]
                        sample_fwd.sort()
                        fwd_curve = torch_curve_ctor(
                            times=sample_fwd,
                            dfs=np.asarray([float(curve(float(t))) for t in sample_fwd], dtype=float),
                            device=torch_device,
                        )
                        ctx.torch_curve_cache[fwd_key] = fwd_curve
                live_coupon_grid = None
                if kind == "FLOATING" and (
                    self._supports_torch_averaged_overnight_rate_leg(leg)
                    or self._supports_torch_plain_overnight_rate_leg(leg)
                ):
                    live_coupon_grid = np.stack(
                        [
                            self._rate_leg_coupon_paths(
                                leg_model,
                                leg,
                                leg_ccy,
                                inputs,
                                float(t_eval),
                                leg_x_paths[i_eval, :],
                                snapshot=ctx.snapshot,
                            )
                            for i_eval, t_eval in enumerate(inputs.times)
                        ],
                        axis=0,
                    )
                leg_vals = torch_plain_leg_pricer(
                    leg_model,
                    disc_curve,
                    leg,
                    np.asarray(inputs.times, dtype=float),
                    leg_x_paths,
                    fwd_curve=fwd_curve,
                    live_coupon_grid=live_coupon_grid,
                    return_numpy=True,
                )
                principal_pay = np.asarray([], dtype=float)
                principal_amount = np.asarray([], dtype=float)
                if bool(leg.get("notional_initial_exchange", False)) or bool(leg.get("notional_final_exchange", False)):
                    start = np.asarray(leg.get("start_time", []), dtype=float)
                    end = np.asarray(leg.get("end_time", []), dtype=float)
                    notionals = np.asarray(leg.get("notional", []), dtype=float)
                    if notionals.ndim == 1 and notionals.size:
                        pay_times: list[float] = []
                        amounts: list[float] = []
                        if bool(leg.get("notional_initial_exchange", False)):
                            pay_times.append(float(start[0]))
                            amounts.append(float(-notionals[0]))
                        for j in range(max(int(notionals.size) - 1, 0)):
                            pay_times.append(float(end[j]))
                            amounts.append(float(notionals[j + 1] - notionals[j]))
                        if bool(leg.get("notional_final_exchange", False)):
                            pay_times.append(float(end[-1]))
                            amounts.append(float(notionals[-1]))
                        if pay_times:
                            principal_pay = np.asarray(pay_times, dtype=float)
                            principal_amount = np.asarray(amounts, dtype=float)
                if principal_pay.size and principal_amount.size:
                    for i, t in enumerate(inputs.times):
                        live_principal = (principal_pay >= 0.0) & (principal_pay > float(t) + 1.0e-12)
                        if not np.any(live_principal):
                            continue
                        x_t = leg_x_paths[i, :]
                        p_t = float(p_disc(float(t)))
                        disc_principal = leg_model.discount_bond_paths(
                            float(t),
                            principal_pay[live_principal],
                            x_t,
                            p_t,
                            np.asarray([float(p_disc(float(T))) for T in principal_pay[live_principal]], dtype=float),
                        )
                        pv = np.sum(principal_amount[live_principal][:, None] * disc_principal, axis=0)
                        leg_vals[i, :] += pv
                leg_vals_report = self._convert_path_grid_to_reporting_ccy(
                    leg_vals,
                    local_ccy=leg_ccy,
                    report_ccy=report_ccy,
                    inputs=inputs,
                    shared_fx_sim=ctx.shared_fx_sim,
                )
                ctx.torch_rate_leg_value_cache[leg_cache_key] = leg_vals_report
                vals += leg_vals_report
                continue
            pay = np.asarray(leg.get("pay_time", []), dtype=float)
            accr = np.asarray(leg.get("accrual", []), dtype=float)
            notionals = np.asarray(leg.get("notional", np.zeros(pay.shape)), dtype=float)
            sign = float(leg.get("sign", 1.0))
            for i, t in enumerate(inputs.times):
                live = (pay >= 0.0) & (pay > float(t) + 1.0e-12)
                if not np.any(live):
                    continue
                x_t = leg_x_paths[i, :]
                p_t = float(p_disc(float(t)))
                disc = leg_model.discount_bond_paths(
                    float(t),
                    pay[live],
                    x_t,
                    p_t,
                    np.asarray([float(p_disc(float(T))) for T in pay[live]], dtype=float),
                )
                coupons = self._rate_leg_coupon_paths_torch(
                    leg_model,
                    leg,
                    spec.ccy,
                    inputs,
                    float(t),
                    x_t,
                    torch_backend=ctx.irs_backend,
                    curve_cache=ctx.torch_curve_cache,
                    snapshot=ctx.snapshot,
                )[live, :]
                amount = sign * notionals[live, None] * accr[live, None] * coupons
                vals[i, :] += np.sum(amount * disc, axis=0)
        return vals, False

    def _price_trade_fx_forward_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray, bool]:
        return self._price_fx_forward(spec.trade, ctx.inputs, ctx.n_times, ctx.n_paths, shared_sim=ctx.shared_fx_sim), False

    def _price_trade_capfloor_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray | None, bool]:
        return _lgm_price_trade_capfloor_paths(self, spec, ctx)

    def _price_swaption_premium_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> np.ndarray | None:
        return _lgm_price_swaption_premium_paths(self, spec, ctx)

    def _price_trade_swaption_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray | None, bool]:
        return _lgm_price_trade_swaption_paths(self, spec, ctx)

    def _price_trade_cashflow_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray | None, bool]:
        return _lgm_price_trade_cashflow_paths(self, spec, ctx)

    def _price_trade_fra_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray | None, bool]:
        return _lgm_price_trade_fra_paths(self, spec, ctx)

    def _price_trade_inflation_swap_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray | None, bool]:
        trade_product = spec.trade.product
        assert isinstance(trade_product, InflationSwap)
        curve_key = (
            str(trade_product.index).upper(),
            "YY" if str(trade_product.inflation_type).upper() == "YY" else "ZC",
        )
        inflation_curve = ctx.inputs.inflation_curves.get(curve_key)
        if inflation_curve is None or str(trade_product.pay_leg).lower() == "float":
            return None, False
        p_disc = ctx.inputs.discount_curves[spec.ccy]
        vals = np.zeros((ctx.n_times, ctx.n_paths), dtype=float)
        if str(trade_product.inflation_type).upper() == "YY":
            payment_times = self._inflation_mod.inflation_swap_payment_times(
                float(trade_product.maturity_years),
                str(trade_product.schedule_tenor or "1Y"),
            )
            profile = np.asarray(
                [
                    self._inflation_mod.price_yoy_swap_at_time(
                        notional=float(trade_product.notional),
                        payment_times=payment_times,
                        fixed_rate=float(trade_product.fixed_rate),
                        inflation_curve=inflation_curve,
                        discount_curve=p_disc,
                        valuation_time=float(t),
                        receive_inflation=True,
                    )
                    for t in ctx.inputs.times
                ],
                dtype=float,
            )
        else:
            profile = np.asarray(
                [
                    self._inflation_mod.price_zero_coupon_cpi_swap_at_time(
                        notional=float(trade_product.notional),
                        maturity_years=float(trade_product.maturity_years),
                        fixed_rate=float(trade_product.fixed_rate),
                        base_cpi=float(trade_product.base_cpi or 100.0),
                        inflation_curve=inflation_curve,
                        discount_curve=p_disc,
                        valuation_time=float(t),
                        receive_inflation=True,
                    )
                    for t in ctx.inputs.times
                ],
                dtype=float,
            )
        vals[:, :] = profile[:, None]
        vals = self._convert_path_grid_to_reporting_ccy(
            vals,
            local_ccy=spec.ccy,
            report_ccy=ctx.inputs.model_ccy,
            inputs=ctx.inputs,
            shared_fx_sim=ctx.shared_fx_sim,
        )
        return vals, False

    def _price_trade_inflation_capfloor_paths(self, spec: _TradeSpec, ctx: _PricingContext) -> tuple[np.ndarray | None, bool]:
        trade_product = spec.trade.product
        assert isinstance(trade_product, InflationCapFloor)
        curve_key = (
            str(trade_product.index).upper(),
            "YY" if str(trade_product.inflation_type).upper() == "YY" else "ZC",
        )
        inflation_curve = ctx.inputs.inflation_curves.get(curve_key)
        if inflation_curve is None:
            return None, False
        p_disc = ctx.inputs.discount_curves[spec.ccy]
        definition = self._inflation_mod.InflationCapFloorDefinition(
            trade_id=spec.trade.trade_id,
            currency=spec.ccy,
            inflation_type=str(trade_product.inflation_type),
            option_type=str(trade_product.option_type),
            index=str(trade_product.index),
            strike=float(trade_product.strike),
            notional=float(trade_product.notional),
            maturity_years=float(trade_product.maturity_years),
            base_cpi=float(trade_product.base_cpi) if trade_product.base_cpi is not None else None,
            observation_lag=trade_product.observation_lag,
            long_short=str(trade_product.long_short),
        )
        profile = np.asarray(
            [
                self._inflation_mod.price_inflation_capfloor_at_time(
                    definition=definition,
                    inflation_curve=inflation_curve,
                    discount_curve=p_disc,
                    valuation_time=float(t),
                )
                for t in ctx.inputs.times
            ],
            dtype=float,
        )
        vals = np.zeros((ctx.n_times, ctx.n_paths), dtype=float)
        vals[:, :] = profile[:, None]
        vals = self._convert_path_grid_to_reporting_ccy(
            vals,
            local_ccy=spec.ccy,
            report_ccy=ctx.inputs.model_ccy,
            inputs=ctx.inputs,
            shared_fx_sim=ctx.shared_fx_sim,
        )
        return vals, False

    def _resolve_index_curve(
        self,
        inputs: _PythonLgmInputs,
        ccy: str,
        index_name: str,
        *,
        simulation: bool = True,
    ) -> Callable[[float], float]:
        key = str(index_name).strip().upper()
        if key in {"USD-SIFMA-1W", "USD-SIFMA-7D"}:
            key = "USD-SIFMA"
        elif key in {"USD-BMA-1W", "USD-BMA-7D"}:
            key = "USD-BMA"
        family = _forward_index_family(key, inputs.swap_index_forward_tenors)
        if simulation and key and key in inputs.simulation_forward_curves_by_name:
            return inputs.simulation_forward_curves_by_name[key]
        if key and key in inputs.forward_curves_by_name:
            return inputs.forward_curves_by_name[key]
        normalized_key = _normalize_curve_lookup_key(key)
        if normalized_key and normalized_key != key:
            for candidate_name, curve in inputs.forward_curves_by_name.items():
                if _normalize_curve_lookup_key(candidate_name) == normalized_key:
                    return curve
        if _is_bma_sifma_index(key):
            raise EngineRunError(
                f"{key} curve is required but was not built from BMA_SWAP/RATIO market quotes"
            )
        mapped_tenor = inputs.swap_index_forward_tenors.get(key, "")
        if not mapped_tenor and normalized_key:
            for candidate_name, candidate_tenor in inputs.swap_index_forward_tenors.items():
                if _normalize_curve_lookup_key(candidate_name) == normalized_key:
                    mapped_tenor = candidate_tenor
                    break
        mapped_tenor = _normalize_forward_tenor_family(mapped_tenor)
        if mapped_tenor and mapped_tenor in inputs.forward_curves_by_tenor.get(ccy, {}):
            return inputs.forward_curves_by_tenor[ccy][mapped_tenor]
        tenor_match = re.search(r"(\d+[YMWD])$", key)
        if tenor_match:
            tenor = _normalize_forward_tenor_family(tenor_match.group(1).upper())
            if tenor in inputs.forward_curves_by_tenor.get(ccy, {}):
                return inputs.forward_curves_by_tenor[ccy][tenor]
        if family == "1D":
            overnight_curves = inputs.forward_curves_by_tenor.get(ccy, {})
            overnight_curve = overnight_curves.get("1D") or overnight_curves.get("0D")
            if overnight_curve is not None:
                return overnight_curve
            return inputs.discount_curves[ccy]
        return inputs.forward_curves.get(ccy, inputs.discount_curves[ccy])

    def _par_swap_rate_paths(
        self,
        model: Any,
        curve: Callable[[float], float],
        t: float,
        x_t: np.ndarray,
        start: float,
        tenor_years: float,
    ) -> np.ndarray:
        effective_start = max(float(start), float(t))
        maturity = effective_start + max(float(tenor_years), 1.0e-8)
        pay_times = np.arange(effective_start + 1.0, maturity + 1.0e-10, 1.0)
        if pay_times.size == 0 or pay_times[-1] < maturity - 1.0e-10:
            pay_times = np.append(pay_times, maturity)
        curve_values = self._irs_utils.curve_values
        if float(t) <= 1.0e-12 and np.ptp(np.asarray(x_t, dtype=float)) <= 1.0e-14:
            cache_key = (
                id(curve),
                round(float(t), 12),
                round(float(effective_start), 12),
                round(float(tenor_years), 12),
                int(np.asarray(x_t, dtype=float).size),
            )
            cached = self._par_swap_deterministic_cache.get(cache_key)
            if cached is not None:
                return cached
            pay_dfs = np.asarray(curve_values(curve, pay_times), dtype=float)
            p_start = float(curve(effective_start))
            p_end = float(curve(float(maturity)))
            annuity = 0.0
            prev = effective_start
            for pay, pay_df in zip(pay_times, pay_dfs):
                tau = max(float(pay) - prev, 1.0e-8)
                annuity += tau * float(pay_df)
                prev = float(pay)
            annuity = annuity if abs(annuity) >= 1.0e-12 else 1.0e-12
            par_rate = (p_start - p_end) / annuity
            out = np.full_like(np.asarray(x_t, dtype=float), par_rate, dtype=float)
            self._par_swap_deterministic_cache[cache_key] = out
            return out
        p_t = float(curve(t))
        terminal_times = np.asarray([effective_start, float(maturity)], dtype=float)
        terminal_dfs = np.asarray(curve_values(curve, terminal_times), dtype=float)
        p_start = model.discount_bond(t, effective_start, x_t, p_t, float(terminal_dfs[0]))
        p_end = model.discount_bond(t, float(maturity), x_t, p_t, float(terminal_dfs[1]))
        annuity = np.zeros_like(x_t, dtype=float)
        prev = effective_start
        pay_dfs = np.asarray(curve_values(curve, pay_times), dtype=float)
        for pay, pay_df in zip(pay_times, pay_dfs):
            tau = max(float(pay) - prev, 1.0e-8)
            annuity += tau * model.discount_bond(t, float(pay), x_t, p_t, float(pay_df))
            prev = float(pay)
        annuity = np.where(np.abs(annuity) < 1.0e-12, 1.0e-12, annuity)
        return (p_start - p_end) / annuity

    def _interp_scalar_curve(self, points: Sequence[Tuple[float, float]], x: float) -> float:
        if not points:
            return 0.0
        pts = sorted((float(t), float(v)) for t, v in points)
        return float(
            self._irs_utils.interpolate_linear_flat(
                float(x),
                np.asarray([t for t, _ in pts], dtype=float),
                np.asarray([v for _, v in pts], dtype=float),
            )
        )

    def _finite_optional_rate(self, value: Optional[float]) -> Optional[float]:
        if value is None:
            return None
        try:
            rate = float(value)
        except Exception:
            return None
        return rate if math.isfinite(rate) else None

    def _normal_pdf(self, x: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * np.square(x)) / math.sqrt(2.0 * math.pi)

    def _normal_cdf(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))

    def _normal_option_rate(self, forward: np.ndarray, strike: float, stddev: np.ndarray, *, is_call: bool) -> np.ndarray:
        stddev_safe = np.maximum(np.asarray(stddev, dtype=float), 1.0e-12)
        fwd = np.asarray(forward, dtype=float)
        k = float(strike)
        d = (fwd - k) / stddev_safe
        if is_call:
            value = (fwd - k) * self._normal_cdf(d) + stddev_safe * self._normal_pdf(d)
            intrinsic = np.maximum(fwd - k, 0.0)
        else:
            value = (k - fwd) * self._normal_cdf(-d) + stddev_safe * self._normal_pdf(d)
            intrinsic = np.maximum(k - fwd, 0.0)
        return np.where(np.asarray(stddev, dtype=float) <= 1.0e-12, intrinsic, value)

    def _capfloor_normal_vol(self, snapshot: XVASnapshot, *, ccy: str, expiry_time: float, strike: float) -> float:
        """Interpolate a normal cap/floor vol from market quotes.

        The legacy ORE examples store cap/floor normal vols in ``marketdata.csv``
        using keys of the form ``CAPFLOOR/RATE_NVOL/<CCY>/<EXPIRY>/.../<STRIKE>``.
        This helper extracts that grid and uses a simple bilinear interpolation
        with flat extrapolation.
        """

        key = (snapshot.market.raw_quotes, ccy.upper())
        grid = self._capfloor_vol_cache.get(key)
        if grid is None:
            points: dict[float, dict[float, float]] = {}
            for quote in snapshot.market.raw_quotes:
                raw_key = str(getattr(quote, "key", "")).strip().upper()
                if not raw_key.startswith(f"CAPFLOOR/RATE_NVOL/{ccy.upper()}/"):
                    continue
                parts = raw_key.split("/")
                if len(parts) < 8:
                    continue
                expiry_txt = parts[3]
                strike_txt = parts[-1]
                try:
                    expiry = float(_parse_ore_tenor_to_years(expiry_txt))
                    strike_value = float(strike_txt)
                    vol = float(getattr(quote, "value", 0.0))
                except Exception:
                    continue
                points.setdefault(expiry, {})[strike_value] = vol
            expiries = sorted(points)
            strikes = sorted({s for row in points.values() for s in row})
            matrix = np.full((len(expiries), len(strikes)), np.nan, dtype=float)
            for i, expiry in enumerate(expiries):
                row = points.get(expiry, {})
                for j, strike_value in enumerate(strikes):
                    if strike_value in row:
                        matrix[i, j] = row[strike_value]
            grid = {"expiries": np.asarray(expiries, dtype=float), "strikes": np.asarray(strikes, dtype=float), "matrix": matrix}
            self._capfloor_vol_cache[key] = grid

        expiries = np.asarray(grid["expiries"], dtype=float)
        strikes = np.asarray(grid["strikes"], dtype=float)
        matrix = np.asarray(grid["matrix"], dtype=float)
        if expiries.size == 0 or strikes.size == 0:
            return 0.01

        t = float(expiry_time)
        k = float(strike)
        t = float(np.clip(t, expiries[0], expiries[-1]))
        k = float(np.clip(k, strikes[0], strikes[-1]))

        def _interp_row(i: int) -> float:
            row = matrix[i, :]
            mask = np.isfinite(row)
            if not np.any(mask):
                return float(np.nanmean(matrix[np.isfinite(matrix)])) if np.any(np.isfinite(matrix)) else 0.01
            return float(np.interp(k, strikes[mask], row[mask], left=row[mask][0], right=row[mask][-1]))

        if expiries.size == 1:
            return _interp_row(0)
        hi = int(np.searchsorted(expiries, t, side="right"))
        hi = min(max(hi, 1), expiries.size - 1)
        lo = hi - 1
        v_lo = _interp_row(lo)
        v_hi = _interp_row(hi)
        t_lo = float(expiries[lo])
        t_hi = float(expiries[hi])
        if abs(t_hi - t_lo) <= 1.0e-12:
            return v_lo
        w = (t - t_lo) / (t_hi - t_lo)
        return float((1.0 - w) * v_lo + w * v_hi)

    def _cmsspread_vol_inputs(
        self,
        inputs: _PythonLgmInputs,
        ccy: str,
        idx1: str,
        idx2: str,
        fixing_time: float,
    ) -> Tuple[float, float, float]:
        tenor1 = re.search(r"(\d+[YMWD])$", idx1.upper())
        tenor2 = re.search(r"(\d+[YMWD])$", idx2.upper())
        vol1 = self._interp_scalar_curve(inputs.swaption_normal_vols.get((ccy, tenor1.group(1) if tenor1 else ""), []), fixing_time)
        vol2 = self._interp_scalar_curve(inputs.swaption_normal_vols.get((ccy, tenor2.group(1) if tenor2 else ""), []), fixing_time)
        corr = self._interp_scalar_curve(inputs.cms_correlations.get(tuple(sorted((idx1.upper(), idx2.upper()))), []), fixing_time)
        return float(vol1), float(vol2), float(max(min(corr, 0.9999), -0.9999))

    def _cmsspread_coupon_rate(
        self,
        inputs: _PythonLgmInputs,
        *,
        ccy: str,
        idx1: str,
        idx2: str,
        fixing_time: float,
        raw_coupon: np.ndarray,
        cap: Optional[float] = None,
        floor: Optional[float] = None,
    ) -> np.ndarray:
        base = np.asarray(raw_coupon, dtype=float)
        if fixing_time <= 1.0e-12:
            return self._capped_floored_rate(base, cap=cap, floor=floor)
        vol1, vol2, corr = self._cmsspread_vol_inputs(inputs, ccy, idx1, idx2, fixing_time)
        spread_vol = math.sqrt(max(vol1 * vol1 + vol2 * vol2 - 2.0 * corr * vol1 * vol2, 0.0))
        stddev = np.full_like(base, spread_vol * math.sqrt(max(float(fixing_time), 0.0)))
        out = base.copy()
        if floor is not None:
            out = out + self._normal_option_rate(base, float(floor), stddev, is_call=False)
        if cap is not None:
            out = out - self._normal_option_rate(base, float(cap), stddev, is_call=True)
        return out

    def _static_ql_cms_rate(
        self,
        inputs: _PythonLgmInputs,
        *,
        asof: str,
        ccy: str,
        index_name: str,
        start_time: float,
        end_time: float,
        pay_time: float,
        fixing_days: int,
        day_counter_name: str,
        in_arrears: bool,
    ) -> Optional[float]:
        try:
            import QuantLib as ql
        except Exception:
            return None
        def _curve_handle(curve: Callable[[float], float]) -> Any:
            grid = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0]
            dates = [eval_date]
            dfs = [1.0]
            for t in grid[1:]:
                dates.append(eval_date + int(round(365.25 * t)))
                dfs.append(max(float(curve(t)), 1.0e-10))
            return ql.YieldTermStructureHandle(ql.DiscountCurve(dates, dfs, ql.Actual365Fixed()))

        def _ql_day_counter(name: str) -> Any:
            norm = str(name).strip().upper()
            if norm in {"A360", "ACT/360"}:
                return ql.Actual360()
            if norm in {"30/360", "30E/360"}:
                return ql.Thirty360(ql.Thirty360.BondBasis)
            return ql.Actual365Fixed()
        tenor_match = re.search(r"(\d+[YMWD])$", index_name.upper())
        if ccy.upper() != "EUR" or tenor_match is None:
            return None
        tenor = tenor_match.group(1)
        vol_points = inputs.swaption_normal_vols.get((ccy.upper(), tenor), [])
        if not vol_points:
            return None
        eval_date = ql.DateParser.parseISO(_normalize_asof_date(asof))
        ql.Settings.instance().evaluationDate = eval_date
        def _ql_date_from_time(t: float) -> Any:
            return ql.DateParser.parseISO(_date_from_time(_normalize_asof_date(asof), float(t)))

        disc = _curve_handle(inputs.discount_curves[ccy.upper()])
        fwd = _curve_handle(self._resolve_index_curve(inputs, ccy.upper(), index_name))
        vol = max(self._interp_scalar_curve(vol_points, max(float(start_time), 1.0e-8)), 1.0e-8)
        vol_ts = ql.SwaptionVolatilityStructureHandle(
            ql.ConstantSwaptionVolatility(0, ql.TARGET(), ql.ModifiedFollowing, vol, ql.Actual365Fixed(), ql.Normal)
        )
        cms_pricer = ql.LinearTsrPricer(vol_ts, ql.QuoteHandle(ql.SimpleQuote(0.0)), disc)
        swap_index = ql.EuriborSwapIsdaFixA(ql.Period(tenor), fwd, disc)
        coupon = ql.CmsCoupon(
            _ql_date_from_time(pay_time),
            1.0,
            _ql_date_from_time(start_time),
            _ql_date_from_time(end_time),
            int(fixing_days),
            swap_index,
            1.0,
            0.0,
            _ql_date_from_time(start_time),
            _ql_date_from_time(end_time),
            _ql_day_counter(day_counter_name),
            bool(in_arrears),
        )
        coupon.setPricer(cms_pricer)
        return float(coupon.rate())

    def _static_ql_cmsspread_rate(
        self,
        inputs: _PythonLgmInputs,
        *,
        asof: str,
        ccy: str,
        idx1: str,
        idx2: str,
        start_time: float,
        end_time: float,
        pay_time: float,
        fixing_days: int,
        day_counter_name: str,
        in_arrears: bool,
        gearing: float,
        spread: float,
        cap: Optional[float] = None,
        floor: Optional[float] = None,
    ) -> Optional[float]:
        try:
            import QuantLib as ql
        except Exception:
            return None

        def _curve_handle(curve: Callable[[float], float]) -> Any:
            grid = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0]
            dates = [eval_date]
            dfs = [1.0]
            for t in grid[1:]:
                dates.append(eval_date + int(round(365.25 * t)))
                dfs.append(max(float(curve(t)), 1.0e-10))
            return ql.YieldTermStructureHandle(ql.DiscountCurve(dates, dfs, ql.Actual365Fixed()))

        def _ql_day_counter(name: str) -> Any:
            norm = str(name).strip().upper()
            if norm in {"A360", "ACT/360"}:
                return ql.Actual360()
            if norm in {"30/360", "30E/360"}:
                return ql.Thirty360(ql.Thirty360.BondBasis)
            return ql.Actual365Fixed()

        tenor1 = re.search(r"(\d+[YMWD])$", idx1.upper())
        tenor2 = re.search(r"(\d+[YMWD])$", idx2.upper())
        if ccy.upper() != "EUR" or tenor1 is None or tenor2 is None:
            return None
        vol1, vol2, corr = self._cmsspread_vol_inputs(inputs, ccy, idx1, idx2, max(float(start_time), 1.0e-8))
        avg_vol = max(0.5 * (abs(vol1) + abs(vol2)), 1.0e-8)
        eval_date = ql.DateParser.parseISO(_normalize_asof_date(asof))
        ql.Settings.instance().evaluationDate = eval_date

        def _ql_date_from_time(t: float) -> Any:
            return ql.DateParser.parseISO(_date_from_time(_normalize_asof_date(asof), float(t)))

        disc = _curve_handle(inputs.discount_curves[ccy.upper()])
        fwd1 = _curve_handle(self._resolve_index_curve(inputs, ccy.upper(), idx1))
        fwd2 = _curve_handle(self._resolve_index_curve(inputs, ccy.upper(), idx2))
        vol_ts = ql.SwaptionVolatilityStructureHandle(
            ql.ConstantSwaptionVolatility(0, ql.TARGET(), ql.ModifiedFollowing, avg_vol, ql.Actual365Fixed(), ql.Normal)
        )
        cms_pricer = ql.LinearTsrPricer(vol_ts, ql.QuoteHandle(ql.SimpleQuote(0.0)), disc)
        swap_index1 = ql.EuriborSwapIsdaFixA(ql.Period(tenor1.group(1)), fwd1, disc)
        swap_index2 = ql.EuriborSwapIsdaFixA(ql.Period(tenor2.group(1)), fwd2, disc)
        spread_index = ql.SwapSpreadIndex(f"{idx1}-{idx2}", swap_index1, swap_index2)
        spread_pricer = ql.LognormalCmsSpreadPricer(
            cms_pricer,
            ql.QuoteHandle(ql.SimpleQuote(float(corr))),
            disc,
            16,
        )
        coupon_args = (
            _ql_date_from_time(pay_time),
            1.0,
            _ql_date_from_time(start_time),
            _ql_date_from_time(end_time),
            int(fixing_days),
            spread_index,
            float(gearing),
            float(spread),
        )
        common_tail = (
            _ql_date_from_time(start_time),
            _ql_date_from_time(end_time),
            _ql_day_counter(day_counter_name),
            bool(in_arrears),
        )
        if cap is not None or floor is not None:
            coupon = ql.CappedFlooredCmsSpreadCoupon(
                *coupon_args,
                ql.nullDouble() if cap is None else float(cap),
                ql.nullDouble() if floor is None else float(floor),
                *common_tail,
            )
        else:
            coupon = ql.CmsSpreadCoupon(*coupon_args, *common_tail)
        coupon.setPricer(spread_pricer)
        return float(coupon.rate())

    def _capped_floored_rate(
        self,
        raw_rate: np.ndarray,
        cap: Optional[float] = None,
        floor: Optional[float] = None,
    ) -> np.ndarray:
        return _lgm_capped_floored_rate(raw_rate, cap=cap, floor=floor)

    def _digital_option_rate(
        self,
        raw_rate: np.ndarray,
        strike: float,
        payoff: float,
        *,
        is_call: bool,
        long_short: float,
        fixed_mode: bool,
        atm_included: bool,
        capped_rate_fn: Optional[Callable[[float, float], np.ndarray]] = None,
    ) -> np.ndarray:
        return _lgm_digital_option_rate(
            raw_rate,
            strike,
            payoff,
            is_call=is_call,
            long_short=long_short,
            fixed_mode=fixed_mode,
            atm_included=atm_included,
            capped_rate_fn=capped_rate_fn,
        )

    def _rate_leg_coupon_paths(
        self,
        model: Any,
        leg: Dict[str, object],
        ccy: str,
        inputs: _PythonLgmInputs,
        t: float,
        x_t: np.ndarray,
        snapshot: XVASnapshot | None = None,
    ) -> np.ndarray:
        x_arr = np.asarray(x_t, dtype=float)
        cache_key = (
            self._rate_leg_pricing_cache_key(ccy, leg),
            round(float(t), 12),
            int(x_arr.ctypes.data),
            int(x_arr.size),
        )
        cached = self._coupon_path_cache.get(cache_key)
        if cached is not None:
            return cached
        kind = str(leg.get("kind", "")).upper()
        start = np.asarray(leg.get("start_time", []), dtype=float)
        end = np.asarray(leg.get("end_time", []), dtype=float)
        fixing = np.asarray(leg.get("fixing_time", start), dtype=float)
        quoted = np.asarray(leg.get("quoted_coupon", np.zeros(start.shape)), dtype=float)
        fixed_mask = np.asarray(leg.get("is_historically_fixed", np.zeros(start.shape, dtype=bool)), dtype=bool)
        spread = np.asarray(leg.get("spread", np.zeros(start.shape)), dtype=float)
        gearing = np.asarray(leg.get("gearing", np.ones(start.shape)), dtype=float)
        coupons = np.zeros((start.size, x_arr.size), dtype=float)

        if (
            bool(leg.get("overnight_indexed", False))
            and not _is_bma_sifma_index(str(leg.get("index_name", "")))
            and snapshot is not None
        ):
            from pythonore.compute.overnight_capfloor_shim import price_average_overnight_coupon_paths, price_overnight_capfloor_coupon_paths

            if bool(leg.get("is_averaged", False)):
                coupons = price_average_overnight_coupon_paths(
                    self,
                    model=model,
                    inputs=inputs,
                    leg=leg,
                    ccy=ccy,
                    t=t,
                    x_t=x_arr,
                    snapshot=snapshot,
                )
            else:
                coupons = price_overnight_capfloor_coupon_paths(
                    self, inputs=inputs, leg=leg, ccy=ccy, t=t, x_t=x_arr, snapshot=snapshot
                )
            fixed_rows = fixed_mask
            if np.any(fixed_rows):
                coupons[fixed_rows, :] = quoted[fixed_rows, None]
            self._coupon_path_cache[cache_key] = coupons
            return coupons
        for i in range(start.size):
            if fixed_mask[i] or fixing[i] <= t + 1.0e-12:
                base = np.full(x_arr.shape, quoted[i], dtype=float)
            elif kind == "FLOATING":
                curve = self._resolve_index_curve(inputs, ccy, str(leg.get("index_name", "")))
                p_t = float(curve(t))
                effective_start = max(float(start[i]), float(t))
                leg_dfs = np.asarray(self._irs_utils.curve_values(curve, np.asarray([effective_start, float(end[i])], dtype=float)), dtype=float)
                p_s = model.discount_bond(t, effective_start, x_arr, p_t, float(leg_dfs[0]))
                p_e = model.discount_bond(t, float(end[i]), x_arr, p_t, float(leg_dfs[1]))
                tau = float(np.asarray(leg.get("index_accrual", leg["accrual"]), dtype=float)[i])
                base = (p_s / p_e - 1.0) / max(tau, 1.0e-8)
            elif kind == "CMS":
                index_name = str(leg.get("index_name", ""))
                curve = self._resolve_index_curve(inputs, ccy, index_name)
                tenor_match = re.search(r"(\d+[YMWD])$", index_name.upper())
                tenor_years = _parse_ore_tenor_to_years(tenor_match.group(1)) if tenor_match else 10.0
                ql_rate = None
                if t <= 1.0e-12:
                    ql_rate = self._static_ql_cms_rate(
                        inputs,
                        asof=inputs.asof,
                        ccy=ccy,
                        index_name=index_name,
                        start_time=float(start[i]),
                        end_time=float(end[i]),
                        pay_time=float(np.asarray(leg.get("pay_time", end), dtype=float)[i]),
                        fixing_days=int(leg.get("fixing_days", 2)),
                        day_counter_name=str(leg.get("day_counter", "A365")),
                        in_arrears=bool(leg.get("is_in_arrears", False)),
                    )
                base = np.full(x_arr.shape, ql_rate, dtype=float) if ql_rate is not None else self._par_swap_rate_paths(model, curve, t, x_arr, float(start[i]), tenor_years)
            elif kind in {"CMSSPREAD", "DIGITALCMSSPREAD"}:
                idx1 = str(leg.get("index_name_1", ""))
                idx2 = str(leg.get("index_name_2", ""))
                curve1 = self._resolve_index_curve(inputs, ccy, idx1)
                curve2 = self._resolve_index_curve(inputs, ccy, idx2)
                tenor1 = re.search(r"(\d+[YMWD])$", idx1.upper())
                tenor2 = re.search(r"(\d+[YMWD])$", idx2.upper())
                ql_rate1 = ql_rate2 = None
                if kind == "DIGITALCMSSPREAD" and t <= 1.0e-12:
                    pay_time = float(np.asarray(leg.get("pay_time", end), dtype=float)[i])
                    fixing_days = int(leg.get("fixing_days", 2))
                    dc_name = str(leg.get("day_counter", "A365"))
                    in_arrears = bool(leg.get("is_in_arrears", False))
                    ql_rate1 = self._static_ql_cms_rate(
                        inputs,
                        asof=inputs.asof,
                        ccy=ccy,
                        index_name=idx1,
                        start_time=float(start[i]),
                        end_time=float(end[i]),
                        pay_time=pay_time,
                        fixing_days=fixing_days,
                        day_counter_name=dc_name,
                        in_arrears=in_arrears,
                    )
                    ql_rate2 = self._static_ql_cms_rate(
                        inputs,
                        asof=inputs.asof,
                        ccy=ccy,
                        index_name=idx2,
                        start_time=float(start[i]),
                        end_time=float(end[i]),
                        pay_time=pay_time,
                        fixing_days=fixing_days,
                        day_counter_name=dc_name,
                        in_arrears=in_arrears,
                    )
                rate1 = np.full(x_arr.shape, ql_rate1, dtype=float) if ql_rate1 is not None else self._par_swap_rate_paths(model, curve1, t, x_arr, float(start[i]), _parse_ore_tenor_to_years(tenor1.group(1)) if tenor1 else 10.0)
                rate2 = np.full(x_arr.shape, ql_rate2, dtype=float) if ql_rate2 is not None else self._par_swap_rate_paths(model, curve2, t, x_arr, float(start[i]), _parse_ore_tenor_to_years(tenor2.group(1)) if tenor2 else 2.0)
                base = rate1 - rate2
            else:
                base = np.zeros_like(x_arr, dtype=float)

            raw_coupon = gearing[i] * base + spread[i]
            coupon = raw_coupon
            if kind == "CMSSPREAD":
                cap = leg.get("cap")
                floor = leg.get("floor")
                ql_rate = None
                if not (fixed_mask[i] or fixing[i] <= t + 1.0e-12) and t <= 1.0e-12:
                    ql_rate = self._finite_optional_rate(
                        self._static_ql_cmsspread_rate(
                            inputs,
                            asof=inputs.asof,
                            ccy=ccy,
                            idx1=str(leg.get("index_name_1", "")),
                            idx2=str(leg.get("index_name_2", "")),
                            start_time=float(start[i]),
                            end_time=float(end[i]),
                            pay_time=float(np.asarray(leg.get("pay_time", end), dtype=float)[i]),
                            fixing_days=int(leg.get("fixing_days", 2)),
                            day_counter_name=str(leg.get("day_counter", "A365")),
                            in_arrears=bool(leg.get("is_in_arrears", False)),
                            gearing=float(gearing[i]),
                            spread=float(spread[i]),
                            cap=float(cap) if cap is not None else None,
                            floor=float(floor) if floor is not None else None,
                        )
                    )
                if ql_rate is not None:
                    coupon = np.full_like(raw_coupon, ql_rate, dtype=float)
                elif fixed_mask[i] or fixing[i] <= t + 1.0e-12:
                    coupon = self._capped_floored_rate(raw_coupon, cap=float(cap) if cap is not None else None, floor=float(floor) if floor is not None else None)
                else:
                    coupon = self._cmsspread_coupon_rate(
                        inputs,
                        ccy=ccy,
                        idx1=str(leg.get("index_name_1", "")),
                        idx2=str(leg.get("index_name_2", "")),
                        fixing_time=float(fixing[i]),
                        raw_coupon=raw_coupon,
                        cap=float(cap) if cap is not None else None,
                        floor=float(floor) if floor is not None else None,
                    )
                if not np.all(np.isfinite(coupon)):
                    coupon = self._capped_floored_rate(
                        raw_coupon,
                        cap=float(cap) if cap is not None else None,
                        floor=float(floor) if floor is not None else None,
                    )
            elif kind == "DIGITALCMSSPREAD":
                fixed_mode = bool(fixed_mask[i] or fixing[i] <= t + 1.0e-12)
                ql_raw = None
                ql_capped_rate_fn = None
                if not fixed_mode and t <= 1.0e-12:
                    idx1 = str(leg.get("index_name_1", ""))
                    idx2 = str(leg.get("index_name_2", ""))
                    pay_time = float(np.asarray(leg.get("pay_time", end), dtype=float)[i])
                    fixing_days = int(leg.get("fixing_days", 2))
                    dc_name = str(leg.get("day_counter", "A365"))
                    in_arrears = bool(leg.get("is_in_arrears", False))
                    ql_raw = self._finite_optional_rate(
                        self._static_ql_cmsspread_rate(
                            inputs,
                            asof=inputs.asof,
                            ccy=ccy,
                            idx1=idx1,
                            idx2=idx2,
                            start_time=float(start[i]),
                            end_time=float(end[i]),
                            pay_time=pay_time,
                            fixing_days=fixing_days,
                            day_counter_name=dc_name,
                            in_arrears=in_arrears,
                            gearing=float(gearing[i]),
                            spread=float(spread[i]),
                        )
                    )
                    if ql_raw is not None:
                        ql_capped_rate_fn = lambda cap, floor, idx1_=idx1, idx2_=idx2, pt=pay_time, fd=fixing_days, dc_=dc_name, ia=in_arrears, raw=raw_coupon: np.full_like(
                            raw,
                            self._finite_optional_rate(
                                self._static_ql_cmsspread_rate(
                                    inputs,
                                    asof=inputs.asof,
                                    ccy=ccy,
                                    idx1=idx1_,
                                    idx2=idx2_,
                                    start_time=float(start[i]),
                                    end_time=float(end[i]),
                                    pay_time=pt,
                                    fixing_days=fd,
                                    day_counter_name=dc_,
                                    in_arrears=ia,
                                    gearing=float(gearing[i]),
                                    spread=float(spread[i]),
                                    cap=None if math.isnan(cap) else float(cap),
                                    floor=None if math.isnan(floor) else float(floor),
                                )
                            ),
                            dtype=float,
                        )
                if bool(leg.get("naked_option", False)):
                    coupon = np.zeros_like(raw_coupon, dtype=float)
                elif ql_raw is not None:
                    coupon = np.full_like(raw_coupon, ql_raw, dtype=float)
                capped_rate_fn = None
                if ql_capped_rate_fn is not None:
                    capped_rate_fn = ql_capped_rate_fn
                elif not fixed_mode:
                    idx1 = str(leg.get("index_name_1", ""))
                    idx2 = str(leg.get("index_name_2", ""))
                    fixing_time = float(fixing[i])
                    capped_rate_fn = lambda cap, floor, raw=raw_coupon, ccy_=ccy, idx1_=idx1, idx2_=idx2, ft=fixing_time: self._cmsspread_coupon_rate(
                        inputs,
                        ccy=ccy_,
                        idx1=idx1_,
                        idx2=idx2_,
                        fixing_time=ft,
                        raw_coupon=raw,
                        cap=None if math.isnan(cap) else float(cap),
                        floor=None if math.isnan(floor) else float(floor),
                    )
                coupon = coupon + self._digital_option_rate(
                    raw_coupon,
                    float(leg.get("call_strike", float("nan"))),
                    float(leg.get("call_payoff", float("nan"))),
                    is_call=True,
                    long_short=float(leg.get("call_position", 1.0)),
                    fixed_mode=fixed_mode,
                    atm_included=bool(leg.get("is_call_atm_included", False)),
                    capped_rate_fn=capped_rate_fn,
                )
                coupon = coupon + self._digital_option_rate(
                    raw_coupon,
                    float(leg.get("put_strike", float("nan"))),
                    float(leg.get("put_payoff", float("nan"))),
                    is_call=False,
                    long_short=float(leg.get("put_position", 1.0)),
                    fixed_mode=fixed_mode,
                    atm_included=bool(leg.get("is_put_atm_included", False)),
                    capped_rate_fn=capped_rate_fn,
                )
                if not np.all(np.isfinite(coupon)):
                    coupon = np.zeros_like(raw_coupon, dtype=float) if bool(leg.get("naked_option", False)) else raw_coupon.copy()
                    coupon = coupon + self._digital_option_rate(
                        raw_coupon,
                        float(leg.get("call_strike", float("nan"))),
                        float(leg.get("call_payoff", float("nan"))),
                        is_call=True,
                        long_short=float(leg.get("call_position", 1.0)),
                        fixed_mode=True,
                        atm_included=bool(leg.get("is_call_atm_included", False)),
                    )
                    coupon = coupon + self._digital_option_rate(
                        raw_coupon,
                        float(leg.get("put_strike", float("nan"))),
                        float(leg.get("put_payoff", float("nan"))),
                        is_call=False,
                        long_short=float(leg.get("put_position", 1.0)),
                        fixed_mode=True,
                        atm_included=bool(leg.get("is_put_atm_included", False)),
                    )
            if not np.all(np.isfinite(coupon)):
                fallback = float(quoted[i]) if np.isfinite(quoted[i]) else 0.0
                coupon = np.where(np.isfinite(coupon), coupon, fallback)
            coupons[i, :] = coupon
        self._coupon_path_cache[cache_key] = coupons
        return coupons

    def _price_generic_rate_swap(
        self,
        spec: _TradeSpec,
        inputs: _PythonLgmInputs,
        model: Any,
        x_paths: np.ndarray,
        shared_fx_sim: _SharedFxSimulation | None = None,
        snapshot: XVASnapshot | None = None,
    ) -> np.ndarray:
        legs_payload = spec.legs or {}
        rate_legs = list(legs_payload.get("rate_legs", []))
        n_times = int(inputs.times.size)
        n_paths = int(x_paths.shape[1])
        report_ccy = inputs.model_ccy.upper()
        multi_ccy = len(_rate_leg_currencies(legs_payload, spec.ccy)) > 1
        asof_dt = self._irs_utils._parse_yyyymmdd(inputs.asof)
        fixings = self._fixings_lookup(snapshot) if snapshot is not None else {}
        vals = np.zeros((n_times, n_paths), dtype=float)
        frozen_coupon_paths: Dict[int, np.ndarray] = {}

        def _fx_pair_from_index(fx_index: str, foreign_ccy: str, leg_ccy: str) -> str | None:
            txt = str(fx_index or "").strip().upper().replace("-", "/")
            parts = [p for p in txt.split("/") if p]
            if len(parts) >= 3 and parts[0] == "FX":
                return f"{parts[-2]}/{parts[-1]}"
            if foreign_ccy and leg_ccy:
                return f"{foreign_ccy.upper()}/{leg_ccy.upper()}"
            return None

        def _spot_at_time(paths: np.ndarray, t_fix: float) -> np.ndarray:
            times = np.asarray(inputs.times, dtype=float)
            if paths.ndim != 2 or paths.shape[0] == 0:
                return np.zeros((n_paths,), dtype=float)
            if t_fix <= times[0]:
                out = np.asarray(paths[0, :], dtype=float)
            elif t_fix >= times[-1]:
                out = np.asarray(paths[-1, :], dtype=float)
            else:
                hi = int(np.searchsorted(times, float(t_fix), side="right"))
                hi = min(max(hi, 1), times.size - 1)
                lo = hi - 1
                w = (float(t_fix) - float(times[lo])) / max(float(times[hi] - times[lo]), 1.0e-12)
                out = (1.0 - w) * np.asarray(paths[lo, :], dtype=float) + w * np.asarray(paths[hi, :], dtype=float)
            if np.all(np.isfinite(out)):
                return out
            return np.full((n_paths,), 1.0, dtype=float)

        for leg_idx, leg in enumerate(rate_legs):
            kind = str(leg.get("kind", "")).upper()
            if kind not in {"CMS", "CMSSPREAD", "DIGITALCMSSPREAD"}:
                continue
            leg_ccy = str(leg.get("ccy", spec.ccy)).strip().upper() or spec.ccy
            if shared_fx_sim is not None and leg_ccy in shared_fx_sim.sim.get("x", {}):
                leg_x_paths = np.asarray(shared_fx_sim.sim["x"][leg_ccy], dtype=float)
            else:
                leg_x_paths = x_paths
            leg_model = (
                shared_fx_sim.hybrid.ir_models.get(leg_ccy, model)
                if shared_fx_sim is not None
                else model
            )
            frozen_coupon_paths[leg_idx] = self._rate_leg_coupon_paths(
                leg_model,
                leg,
                leg_ccy,
                inputs,
                0.0,
                leg_x_paths[0, :],
                snapshot=snapshot,
            )
        for i, t in enumerate(inputs.times):
            pv = np.zeros((n_paths,), dtype=float)
            for leg_idx, leg in enumerate(rate_legs):
                kind = str(leg.get("kind", "")).upper()
                leg_ccy = str(leg.get("ccy", spec.ccy)).strip().upper() or spec.ccy
                p_disc = inputs.discount_curves[leg_ccy]
                if shared_fx_sim is not None and leg_ccy in shared_fx_sim.sim.get("x", {}):
                    leg_x_t = np.asarray(shared_fx_sim.sim["x"][leg_ccy][i, :], dtype=float)
                else:
                    leg_x_t = x_paths[i, :]
                leg_model = (
                    shared_fx_sim.hybrid.ir_models.get(leg_ccy, model)
                    if shared_fx_sim is not None
                    else model
                )
                pay = np.asarray(leg.get("pay_time", []), dtype=float)
                start = np.asarray(leg.get("start_time", []), dtype=float)
                end = np.asarray(leg.get("end_time", []), dtype=float)
                accr = np.asarray(leg.get("accrual", []), dtype=float)
                live = (pay >= 0.0) & (pay > float(t) + 1.0e-12)
                if not np.any(live):
                    continue
                pay_live = pay[live]
                p_t = float(p_disc(float(t)))
                disc = leg_model.discount_bond_paths(
                    float(t),
                    pay_live,
                    leg_x_t,
                    p_t,
                    np.asarray(self._irs_utils.curve_values(p_disc, pay_live), dtype=float),
                )
                if kind == "CASHFLOW":
                    amount = np.asarray(leg.get("amount", np.zeros(pay.shape)), dtype=float)[live]
                    if float(t) <= 1.0e-12 and report_ccy == inputs.model_ccy.upper() and "pv_base" in leg:
                        pv_base = np.asarray(leg.get("pv_base", np.zeros(pay.shape)), dtype=float)[live]
                        pv += np.full((n_paths,), float(np.sum(pv_base)), dtype=float)
                        continue
                    leg_pv = np.sum(amount[:, None] * disc, axis=0)
                    pv += self._convert_amount_to_reporting_ccy(
                        leg_pv,
                        local_ccy=leg_ccy,
                        report_ccy=report_ccy,
                        inputs=inputs,
                        shared_fx_sim=shared_fx_sim,
                        time_index=i,
                    )
                    continue
                if kind == "FIXED":
                    amount = np.asarray(leg.get("amount", np.zeros(pay.shape)), dtype=float)[live]
                    leg_pv = np.sum(amount[:, None] * disc, axis=0)
                    pv += self._convert_amount_to_reporting_ccy(
                        leg_pv,
                        local_ccy=leg_ccy,
                        report_ccy=report_ccy,
                        inputs=inputs,
                        shared_fx_sim=shared_fx_sim,
                        time_index=i,
                    )
                    continue
                notionals = np.asarray(leg.get("notional", np.zeros(pay.shape)), dtype=float)
                fx_reset = leg.get("fx_reset")
                sign = float(leg.get("sign", 1.0))
                notional_initial_exchange = bool(leg.get("notional_initial_exchange", False))
                notional_final_exchange = bool(leg.get("notional_final_exchange", False))
                notional_amort_exchange = bool(
                    leg.get("notional_amortizing_exchange", leg.get("notional_amort_exchange", False))
                )
                principal_pay = np.asarray([], dtype=float)
                principal_amount = np.asarray([], dtype=float)
                if isinstance(fx_reset, dict):
                    foreign_amount = float(fx_reset.get("foreign_amount", 0.0))
                    fx_index = str(fx_reset.get("fx_index", "")).strip().upper()
                    foreign_ccy = str(fx_reset.get("foreign_currency", "")).strip().upper()
                    fx_pair = _fx_pair_from_index(fx_index, foreign_ccy, leg_ccy)
                    spot0 = _spot_from_quotes(foreign_ccy + leg_ccy, inputs, default=1.0)
                    p_dom_fx = inputs.discount_curves.get(leg_ccy)
                    p_for_fx = inputs.discount_curves.get(foreign_ccy)
                    fx_forward_nodes = []
                    if fx_pair is not None:
                        direct_pair = fx_pair.replace("/", "").upper()
                        inverse_pair = "".join(reversed([direct_pair[:3], direct_pair[3:]])) if len(direct_pair) == 6 else ""
                        fx_forward_nodes = list(inputs.fx_forwards.get(direct_pair, []))
                        if not fx_forward_nodes and inverse_pair:
                            fx_forward_nodes = list(inputs.fx_forwards.get(inverse_pair, []))
                    fx_paths = None
                    inverted = False
                    if shared_fx_sim is not None and fx_pair is not None:
                        sim_s = shared_fx_sim.sim.get("s", {})
                        if fx_pair in sim_s:
                            fx_paths = np.asarray(sim_s[fx_pair], dtype=float)
                        else:
                            base, quote = fx_pair.split("/", 1)
                            inv = f"{quote}/{base}"
                            if inv in sim_s:
                                fx_paths = np.asarray(sim_s[inv], dtype=float)
                                inverted = True
                    if foreign_amount != 0.0:
                        coupon_notionals = np.empty((pay.size, n_paths), dtype=float)
                        fx_fixing_days = int(fx_reset.get("fixing_days", 2) or 2)
                        fx_fixing_calendar = str(fx_reset.get("fixing_calendar", "") or leg.get("calendar", leg_ccy))
                        fx_points_factor = float(fx_reset.get("points_factor", 10000.0) or 10000.0)
                        for j in range(pay.size):
                            if j == 0 and notionals.ndim == 1 and notionals.size:
                                coupon_notionals[j, :] = float(notionals[0])
                                continue
                            start_date = self._irs_utils._parse_yyyymmdd(self._date_from_time_cached(snapshot, float(start[j]))) if snapshot is not None else asof_dt
                            fix_date = self._irs_utils._advance_business_days(start_date, -fx_fixing_days, fx_fixing_calendar)
                            key = (fx_index, fix_date.isoformat())
                            if key in fixings:
                                fx_value = float(fixings[key])
                                if inverted:
                                    fx_value = 1.0 / max(fx_value, 1.0e-12)
                                coupon_notionals[j, :] = foreign_amount * fx_value
                                continue
                            if fix_date <= asof_dt and fx_paths is None:
                                pair6 = f"{foreign_ccy}{leg_ccy}"
                                fx_value = _spot_from_quotes(pair6, inputs, default=1.0)
                                if inverted:
                                    fx_value = 1.0 / max(float(fx_value), 1.0e-12)
                                coupon_notionals[j, :] = foreign_amount * float(fx_value)
                            else:
                                if fx_paths is not None:
                                    fix_t = float(self._irs_utils._time_from_dates(asof_dt, fix_date, "A365F"))
                                    fx_value = _spot_at_time(fx_paths, fix_t)
                                    fx_value = np.asarray(fx_value, dtype=float)
                                    if not np.all(np.isfinite(fx_value)):
                                        fx_value = np.full_like(fx_value, spot0)
                                    if inverted:
                                        fx_value = 1.0 / np.maximum(fx_value, 1.0e-12)
                                    coupon_notionals[j, :] = foreign_amount * fx_value
                                elif fx_forward_nodes:
                                    fix_t = float(self._irs_utils._time_from_dates(asof_dt, fix_date, "A365F"))
                                    nodes = sorted((float(tn), float(points)) for tn, points in fx_forward_nodes if np.isfinite(float(tn)) and np.isfinite(float(points)))
                                    node_t = np.asarray([tn for tn, _ in nodes], dtype=float)
                                    node_p = np.asarray([points for _, points in nodes], dtype=float)
                                    points = float(np.interp(max(fix_t, 0.0), node_t, node_p))
                                    fx_value = spot0 + points / max(fx_points_factor, 1.0e-12)
                                    if inverted:
                                        fx_value = 1.0 / max(float(fx_value), 1.0e-12)
                                    coupon_notionals[j, :] = foreign_amount * float(fx_value)
                                else:
                                    if p_dom_fx is not None and p_for_fx is not None:
                                        fix_t = float(self._irs_utils._time_from_dates(asof_dt, fix_date, "A365F"))
                                        df_dom = max(float(p_dom_fx(fix_t)), 1.0e-12)
                                        df_for = max(float(p_for_fx(fix_t)), 1.0e-12)
                                        fx_value = spot0 * df_for / df_dom
                                    else:
                                        fx_value = spot0
                                    if inverted:
                                        fx_value = 1.0 / max(float(fx_value), 1.0e-12)
                                    coupon_notionals[j, :] = foreign_amount * float(fx_value)
                        if pay.size:
                            principal_times: list[float] = []
                            principal_amounts: list[np.ndarray] = []
                            include_initial_period = True
                            if snapshot is not None and start.size:
                                include_initial_period = self._irs_utils._parse_yyyymmdd(
                                    self._date_from_time_cached(snapshot, float(start[0]))
                                ) >= asof_dt
                            for j in range(pay.size):
                                amount_j = np.asarray(coupon_notionals[j], dtype=float)
                                if j == 0:
                                    if include_initial_period and notional_initial_exchange:
                                        principal_times.append(float(start[0]))
                                        principal_amounts.append(-sign * amount_j)
                                    if pay.size > 1:
                                        amount_next = np.asarray(coupon_notionals[j + 1], dtype=float)
                                        principal_times.append(float(end[0]))
                                        principal_amounts.append(sign * amount_j)
                                        principal_times.append(float(end[0]))
                                        principal_amounts.append(-sign * amount_next)
                                    elif notional_final_exchange:
                                        principal_times.append(float(end[0]))
                                        principal_amounts.append(sign * amount_j)
                                else:
                                    if j < pay.size - 1:
                                        amount_next = np.asarray(coupon_notionals[j + 1], dtype=float)
                                        principal_times.append(float(end[j]))
                                        principal_amounts.append(sign * amount_j)
                                        principal_times.append(float(end[j]))
                                        principal_amounts.append(-sign * amount_next)
                                    elif notional_final_exchange:
                                        principal_times.append(float(end[j]))
                                        principal_amounts.append(sign * amount_j)
                            if principal_times:
                                principal_pay = np.asarray(principal_times, dtype=float)
                                principal_amount = np.asarray(principal_amounts, dtype=float)
                        notionals = coupon_notionals
                elif pay.size and notionals.size:
                    principal_times = []
                    principal_amounts = []
                    include_initial_period = True
                    if snapshot is not None and start.size:
                        include_initial_period = self._irs_utils._parse_yyyymmdd(
                            self._date_from_time_cached(snapshot, float(start[0]))
                        ) >= asof_dt
                    if include_initial_period and notional_initial_exchange:
                        principal_times.append(float(start[0]))
                        principal_amounts.append(-sign * float(notionals[0]))
                    if notional_amort_exchange and notionals.size > 1:
                        for j in range(notionals.size - 1):
                            principal_times.append(float(end[j]))
                            principal_amounts.append(sign * float(notionals[j]))
                            principal_times.append(float(end[j]))
                            principal_amounts.append(-sign * float(notionals[j + 1]))
                    if notional_final_exchange:
                        principal_times.append(float(end[min(end.size - 1, notionals.size - 1)]))
                        principal_amounts.append(sign * float(notionals[-1]))
                    if principal_times:
                        principal_pay = np.asarray(principal_times, dtype=float)
                        principal_amount = np.asarray(principal_amounts, dtype=float)
                if float(t) > 1.0e-12 and leg_idx in frozen_coupon_paths:
                    coupons = frozen_coupon_paths[leg_idx][live, :]
                else:
                    coupons = self._rate_leg_coupon_paths(leg_model, leg, leg_ccy, inputs, float(t), leg_x_t, snapshot=snapshot)[live, :]
                if not np.all(np.isfinite(coupons)):
                    quoted = np.asarray(leg.get("quoted_coupon", np.zeros(pay.shape)), dtype=float)[live]
                    coupons = np.where(np.isfinite(coupons), coupons, quoted[:, None])
                if notionals.ndim == 1:
                    amount = sign * notionals[live, None] * accr[live, None] * coupons
                else:
                    amount = sign * notionals[live, :] * accr[live, None] * coupons
                leg_pv = np.sum(amount * disc, axis=0)
                pv += self._convert_amount_to_reporting_ccy(
                    leg_pv,
                    local_ccy=leg_ccy,
                    report_ccy=report_ccy,
                    inputs=inputs,
                    shared_fx_sim=shared_fx_sim,
                    time_index=i,
                )
                if principal_pay.size and principal_amount.size:
                    live_principal = (principal_pay >= 0.0) & (principal_pay > float(t) + 1.0e-12)
                    if np.any(live_principal):
                        disc_principal = leg_model.discount_bond_paths(
                            float(t),
                            principal_pay[live_principal],
                            leg_x_t,
                            p_t,
                            np.asarray(self._irs_utils.curve_values(p_disc, principal_pay[live_principal]), dtype=float),
                        )
                        principal_vals = principal_amount[live_principal]
                        if principal_vals.ndim == 1:
                            leg_pv = np.sum(principal_vals[:, None] * disc_principal, axis=0)
                        else:
                            leg_pv = np.sum(principal_vals * disc_principal, axis=0)
                        pv += self._convert_amount_to_reporting_ccy(
                            leg_pv,
                            local_ccy=leg_ccy,
                            report_ccy=report_ccy,
                            inputs=inputs,
                            shared_fx_sim=shared_fx_sim,
                            time_index=i,
                        )
            vals[i, :] = pv
        return vals

    def _convert_amount_to_reporting_ccy(
        self,
        amount: np.ndarray,
        *,
        local_ccy: str,
        report_ccy: str,
        inputs: _PythonLgmInputs,
        shared_fx_sim: _SharedFxSimulation | None,
        time_index: int,
    ) -> np.ndarray:
        local = str(local_ccy).upper()
        report = str(report_ccy).upper()
        values = np.asarray(amount, dtype=float)
        if local == report:
            return values
        fallback_spot = _today_spot_from_quotes(local + report, inputs, default=0.0)
        if shared_fx_sim is not None:
            direct = f"{local}/{report}"
            inverse = f"{report}/{local}"
            if direct in shared_fx_sim.sim.get("s", {}):
                spot_path = np.asarray(shared_fx_sim.sim["s"][direct][time_index, :], dtype=float)
                if np.all(np.isfinite(spot_path)):
                    return values * spot_path
                if fallback_spot > 0.0:
                    return values * float(fallback_spot)
                return values
            if inverse in shared_fx_sim.sim.get("s", {}):
                spot_path = np.asarray(shared_fx_sim.sim["s"][inverse][time_index, :], dtype=float)
                if np.all(np.isfinite(spot_path)):
                    return values / np.maximum(spot_path, 1.0e-12)
                if fallback_spot > 0.0:
                    return values * float(fallback_spot)
                return values
        if fallback_spot > 0.0:
            return values * fallback_spot
        inverse = _today_spot_from_quotes(report + local, inputs, default=0.0)
        if inverse > 0.0:
            return values / max(inverse, 1.0e-12)
        return values

    def _convert_path_grid_to_reporting_ccy(
        self,
        values: np.ndarray,
        *,
        local_ccy: str,
        report_ccy: str,
        inputs: _PythonLgmInputs,
        shared_fx_sim: _SharedFxSimulation | None,
    ) -> np.ndarray:
        local = str(local_ccy).upper()
        report = str(report_ccy).upper()
        out = np.asarray(values, dtype=float)
        if local == report or out.size == 0:
            return out
        converted = np.empty_like(out)
        for i in range(out.shape[0]):
            converted[i, :] = self._convert_amount_to_reporting_ccy(
                out[i, :],
                local_ccy=local,
                report_ccy=report,
                inputs=inputs,
                shared_fx_sim=shared_fx_sim,
                time_index=i,
            )
        return converted

    @staticmethod
    def _amc_lsmc_features_at(
        time_index: int,
        x_paths: np.ndarray,
        shared_fx_sim: _SharedFxSimulation | None,
    ) -> tuple[tuple[str, ...], tuple[np.ndarray, ...]]:
        """Return the simulated rate/FX state vector used by portfolio AMC."""
        names: list[str] = []
        columns: list[np.ndarray] = []
        if shared_fx_sim is not None:
            sim = shared_fx_sim.sim
            for ccy, values in sorted((sim.get("x") or {}).items()):
                arr = np.asarray(values, dtype=float)
                if arr.ndim == 2 and time_index < arr.shape[0]:
                    names.append(f"IR:{str(ccy).upper()}")
                    columns.append(arr[time_index, :])
            for pair, values in sorted((sim.get("log_s") or {}).items()):
                arr = np.asarray(values, dtype=float)
                if arr.ndim == 2 and time_index < arr.shape[0]:
                    names.append(f"FX:{str(pair).upper()}:LOG_SPOT")
                    columns.append(arr[time_index, :])
        # The main LGM simulation drives single-currency IRS pricing. Keep it
        # alongside the shared multi-currency factors, which use a separate
        # simulation stream in the current Python runtime.
        main = np.asarray(x_paths, dtype=float)
        if main.ndim == 2 and time_index < main.shape[0]:
            names.insert(0, "IR:MAIN_LGM")
            columns.insert(0, main[time_index, :])
        return tuple(names), tuple(columns)

    @staticmethod
    def _subset_shared_fx_simulation(
        shared_fx_sim: _SharedFxSimulation | None,
        path_indices: np.ndarray,
    ) -> _SharedFxSimulation | None:
        if shared_fx_sim is None:
            return None
        sim = dict(shared_fx_sim.sim)
        for section in ("x", "log_s", "s"):
            states = sim.get(section)
            if not isinstance(states, Mapping):
                continue
            sliced: dict[str, np.ndarray] = {}
            for key, values in states.items():
                array = np.asarray(values, dtype=float)
                sliced[str(key)] = (
                    array[:, path_indices]
                    if array.ndim == 2
                    else array
                )
            sim[section] = sliced
        return _SharedFxSimulation(
            hybrid=shared_fx_sim.hybrid,
            sim=sim,
            pair_keys=shared_fx_sim.pair_keys,
        )

    def _assemble_result(
        self,
        run_id: str,
        snapshot: XVASnapshot,
        inputs: _PythonLgmInputs,
        model: Any,
        x_paths: np.ndarray,
        npv_by_trade: Dict[str, np.ndarray],
        fallback: XVAResult | None,
        fallback_trades: List[Trade],
        unsupported: List[Trade],
        shared_fx_sim: _SharedFxSimulation | None = None,
        pv_total_precomputed: float | None = None,
        npv_cube_payload_precomputed: Dict[str, Dict[str, object]] | None = None,
        exposure_profiles_by_trade_precomputed: Dict[str, Dict[str, object]] | None = None,
        ns_valuation_paths_precomputed: Dict[str, np.ndarray] | None = None,
        ns_closeout_paths_precomputed: Dict[str, np.ndarray] | None = None,
        ns_collateral_input_paths_precomputed: Dict[str, np.ndarray] | None = None,
        trade_default_npv_paths_precomputed: Dict[str, np.ndarray] | None = None,
        trade_allocation_default_npv_paths_precomputed: Dict[str, np.ndarray] | None = None,
        trade_closeout_npv_paths_precomputed: Dict[str, np.ndarray] | None = None,
        xva_deflated_by_ns_precomputed: Dict[str, bool] | None = None,
        amc_lsmc_train_x_paths: np.ndarray | None = None,
        amc_lsmc_train_shared_fx_sim: _SharedFxSimulation | None = None,
    ) -> XVAResult:
        times = inputs.times
        valuation_times = inputs.valuation_times
        obs_times = inputs.observation_times
        obs_closeout_times = inputs.observation_closeout_times
        valuation_idx, obs_idx, obs_closeout_idx, obs_dates = self._validated_grid_indices(inputs)
        df_base = inputs.discount_curves[snapshot.config.base_currency.upper()]
        df_vec = np.asarray([df_base(float(t)) for t in times], dtype=float)
        obs_df_vec = df_vec[obs_idx]
        ns_valuation_paths: Dict[str, np.ndarray] = dict(ns_valuation_paths_precomputed or {})
        ns_closeout_paths: Dict[str, np.ndarray] = dict(ns_closeout_paths_precomputed or {})
        ns_collateral_input_paths: Dict[str, np.ndarray] = dict(ns_collateral_input_paths_precomputed or {})
        trade_default_npv_paths: Dict[str, np.ndarray] = dict(trade_default_npv_paths_precomputed or {})
        trade_allocation_default_npv_paths: Dict[str, np.ndarray] = dict(
            trade_allocation_default_npv_paths_precomputed or {}
        )
        trade_closeout_npv_paths: Dict[str, np.ndarray] = dict(trade_closeout_npv_paths_precomputed or {})
        xva_deflated_by_ns: Dict[str, bool] = dict(xva_deflated_by_ns_precomputed or {})
        pv_total = float(pv_total_precomputed or 0.0)
        npv_cube_payload: Dict[str, Dict[str, object]] = dict(npv_cube_payload_precomputed or {})
        exposure_cube_payload: Dict[str, Dict[str, object]] = {}
        exposure_profiles_by_trade: Dict[str, Dict[str, object]] = dict(exposure_profiles_by_trade_precomputed or {})
        exposure_profiles_by_netting_set: Dict[str, Dict[str, object]] = {}
        pfe_quantile = _pfe_quantile(snapshot)
        store_exposure_paths = str(
            snapshot.config.params.get("python.store_npv_cube_paths", "N")
        ).strip().upper() in {"Y", "YES", "TRUE", "1"}
        use_flow_amounts_t0 = str(snapshot.config.params.get("python.use_ore_flow_amounts_t0", "N")).strip().upper() in {"Y", "YES", "TRUE", "1"}
        base_numeraire_paths: np.ndarray | None = None

        if not ns_valuation_paths_precomputed or not ns_closeout_paths_precomputed:
            for spec in inputs.trade_specs:
                v = npv_by_trade.get(spec.trade.trade_id)
                if v is None:
                    continue
                if (
                    use_flow_amounts_t0
                    and spec.kind == "IRS"
                    and spec.legs is not None
                    and spec.ccy.upper() == inputs.model_ccy.upper()
                ):
                    p_disc = inputs.discount_curves[spec.ccy]
                    anchored = _price_irs_t0_from_flow_amounts(spec.legs, p_disc)
                    if anchored is not None:
                        pv_total += anchored
                    else:
                        pv_total += float(np.mean(v[valuation_idx[0], :]))
                else:
                    pv_total += float(np.mean(v[valuation_idx[0], :]))
                if base_numeraire_paths is None:
                    base_numeraire_paths = np.stack(
                        [
                            np.asarray(
                                model.numeraire_lgm(float(t), x_paths[i, :], df_base),
                                dtype=float,
                            )
                            for i, t in enumerate(times)
                        ],
                        axis=0,
                    )
                v_xva = v / base_numeraire_paths
                ns = spec.trade.netting_set
                v_xva_val = v_xva[obs_idx, :]
                if spec.kind == "FXForward":
                    closeout_npv_raw = self._fx_forward_closeout_paths(
                        spec.trade,
                        v,
                        times,
                        obs_times,
                        obs_closeout_times,
                    )
                else:
                    closeout_npv_raw = v[obs_closeout_idx, :]
                v_xva_obs = normalize_ore_closeout_paths(
                    closeout_npv_raw, base_numeraire_paths[obs_idx, :]
                )
                trade_default_npv_paths[spec.trade.trade_id] = v_xva_val
                trade_allocation_default_npv_paths[spec.trade.trade_id] = v[obs_idx, :]
                trade_closeout_npv_paths[spec.trade.trade_id] = v_xva_obs
                trade_profile = build_ore_exposure_profile_from_paths(
                    spec.trade.trade_id,
                    obs_dates,
                    obs_times.tolist(),
                    v_xva_val,
                    v_xva_obs,
                    discount_factors=obs_df_vec.tolist(),
                    closeout_times=obs_closeout_times.tolist(),
                    pfe_quantile=pfe_quantile,
                    asof_date=inputs.asof,
                )
                ns_valuation_paths[ns] = ns_valuation_paths.get(ns, np.zeros_like(v_xva_val)) + v_xva_val
                ns_closeout_paths[ns] = ns_closeout_paths.get(ns, np.zeros_like(v_xva_obs)) + v_xva_obs
                ns_collateral_input_paths[ns] = ns_collateral_input_paths.get(
                    ns, np.zeros_like(v_xva_val)
                ) + v_xva_val
                xva_deflated_by_ns[ns] = True
                exposure_profiles_by_trade[spec.trade.trade_id] = trade_profile

        amc_lsmc_enabled = str(snapshot.config.params.get("python.amc_lsmc", "N")).strip().upper() in {
            "Y",
            "YES",
            "TRUE",
            "1",
        }
        amc_lsmc_order = 2
        amc_lsmc_ridge = 0.0
        amc_lsmc_factor_names: tuple[str, ...] = ()
        amc_lsmc_fits: tuple[dict[str, Any], ...] = ()
        training_x_paths = amc_lsmc_train_x_paths if amc_lsmc_train_x_paths is not None else x_paths
        training_shared_fx_sim = (
            amc_lsmc_train_shared_fx_sim
            if amc_lsmc_train_x_paths is not None
            else shared_fx_sim
        )
        if amc_lsmc_enabled:
            try:
                amc_lsmc_order = int(snapshot.config.params.get("python.amc_lsmc_order", 2))
                amc_lsmc_ridge = float(snapshot.config.params.get("python.amc_lsmc_ridge", 0.0))
                continuation = LSMCContinuation(
                    amc_lsmc_order,
                    ridge=amc_lsmc_ridge,
                )
            except (TypeError, ValueError) as exc:
                raise EngineRunError(f"Invalid Python AMC LSMC settings: {exc}") from exc

            feature_cache: dict[int, tuple[tuple[str, ...], tuple[np.ndarray, ...]]] = {}
            training_feature_cache: dict[int, tuple[tuple[str, ...], tuple[np.ndarray, ...]]] = {}

            def _features(index: int) -> tuple[tuple[str, ...], tuple[np.ndarray, ...]]:
                cached = feature_cache.get(int(index))
                if cached is None:
                    cached = self._amc_lsmc_features_at(int(index), x_paths, shared_fx_sim)
                    feature_cache[int(index)] = cached
                return cached

            def _training_features(index: int) -> tuple[tuple[str, ...], tuple[np.ndarray, ...]]:
                cached = training_feature_cache.get(int(index))
                if cached is None:
                    cached = self._amc_lsmc_features_at(
                        int(index), training_x_paths, training_shared_fx_sim
                    )
                    training_feature_cache[int(index)] = cached
                return cached

            for ns in sorted(ns_valuation_paths):
                training_valuation_paths = np.asarray(ns_valuation_paths[ns], dtype=float)
                training_closeout_paths = np.asarray(ns_closeout_paths[ns], dtype=float)
                if training_valuation_paths.ndim != 2 or training_valuation_paths.shape[0] != obs_idx.size:
                    raise EngineRunError(
                        f"Cannot apply Python AMC LSMC to netting set {ns}: "
                        "training valuation path grid does not match observation dates"
                    )
                if training_closeout_paths.ndim != 2 or training_closeout_paths.shape[0] != obs_closeout_idx.size:
                    raise EngineRunError(
                        f"Cannot apply Python AMC LSMC to netting set {ns}: "
                        "training closeout path grid does not match closeout dates"
                    )
                if training_valuation_paths.shape[1] != training_x_paths.shape[1]:
                    raise EngineRunError(
                        f"Cannot apply Python AMC LSMC to netting set {ns}: "
                        "training valuation paths do not match training states"
                    )
                if training_closeout_paths.shape[1] != training_x_paths.shape[1]:
                    raise EngineRunError(
                        f"Cannot apply Python AMC LSMC to netting set {ns}: "
                        "training closeout paths do not match training states"
                    )
                valuation_paths = np.empty(
                    (obs_idx.size, x_paths.shape[1]), dtype=float
                )
                closeout_paths = np.empty(
                    (obs_closeout_idx.size, x_paths.shape[1]), dtype=float
                )
                for row, time_index in enumerate(obs_idx):
                    factor_names, prediction_factors = _features(int(time_index))
                    train_factor_names, training_factors = _training_features(int(time_index))
                    if train_factor_names != factor_names:
                        raise EngineRunError(
                            "Python AMC LSMC training and valuation factor layouts differ"
                        )
                    if not amc_lsmc_factor_names:
                        amc_lsmc_factor_names = factor_names
                    valuation_paths[row, :] = continuation.fit_predict(
                        f"{ns}:valuation",
                        training_valuation_paths[row, :],
                        training_factors,
                        prediction_factors,
                        float(obs_times[row]),
                        n_training_paths=training_x_paths.shape[1],
                        n_prediction_paths=valuation_paths.shape[1],
                    )
                for row, time_index in enumerate(obs_closeout_idx):
                    factor_names, prediction_factors = _features(int(time_index))
                    train_factor_names, training_factors = _training_features(int(time_index))
                    if train_factor_names != factor_names:
                        raise EngineRunError(
                            "Python AMC LSMC training and valuation factor layouts differ"
                        )
                    if not amc_lsmc_factor_names:
                        amc_lsmc_factor_names = factor_names
                    closeout_paths[row, :] = continuation.fit_predict(
                        f"{ns}:closeout",
                        training_closeout_paths[row, :],
                        training_factors,
                        prediction_factors,
                        float(obs_closeout_times[row]),
                        n_training_paths=training_x_paths.shape[1],
                        n_prediction_paths=closeout_paths.shape[1],
                    )
                ns_valuation_paths[ns] = valuation_paths
                ns_closeout_paths[ns] = closeout_paths
            amc_lsmc_fits = continuation.diagnostics

        epe_by_ns_paths: Dict[str, np.ndarray] = {}
        ene_by_ns_paths: Dict[str, np.ndarray] = {}
        valuation_epe_by_ns_paths: Dict[str, np.ndarray] = {}
        valuation_ene_by_ns_paths: Dict[str, np.ndarray] = {}
        collateral_paths_by_ns: Dict[str, np.ndarray] = {}
        runtime_xva = snapshot.config.runtime.xva_analytic if snapshot.config.runtime is not None else None
        exposure_profiles_use_closeout = str(
            snapshot.config.params.get("xva.exposureProfilesUseCloseOutValues", "N")
        ).strip().upper() in {"Y", "YES", "TRUE", "1"}
        calc_type = (
            runtime_xva.collateral_calculation_type
            if runtime_xva is not None
            else snapshot.config.params.get("xva.calculationType", "Symmetric")
        )
        no_lag = str(calc_type or "Symmetric").strip().lower() == "nolag"
        for ns, valuation_paths in ns_valuation_paths.items():
            closeout_paths = ns_closeout_paths[ns]
            # ORE builds collateral account paths from the default-date cube
            # cells, which already include FX conversion and numeraire division.
            collateral_input_paths = ns_collateral_input_paths.get(ns, valuation_paths)
            collateral_paths = _estimate_vm_collateral_paths(
                snapshot,
                ns,
                collateral_input_paths,
                inputs=inputs,
                shared_fx_sim=shared_fx_sim,
                converter=self._convert_path_grid_to_reporting_ccy,
            )
            collateral_paths_by_ns[ns] = collateral_paths
            valuation_paths_net = valuation_paths - collateral_paths
            closeout_paths_net = closeout_paths - collateral_paths
            ns_config = snapshot.netting.netting_sets.get(ns)
            use_closeout_for_ns = exposure_profiles_use_closeout or bool(
                ns_config is not None and ns_config.active_csa and no_lag
            )
            if not use_closeout_for_ns:
                closeout_paths_net = valuation_paths_net.copy()
            # The time-zero row in ORE exposure reports always uses today's
            # cube NPV; closeout values begin at the first future observation.
            if closeout_paths_net.shape[0] and valuation_paths_net.shape[0]:
                closeout_paths_net[0, :] = valuation_paths_net[0, :]
            valuation_epe_by_ns_paths[ns] = np.mean(np.maximum(valuation_paths_net, 0.0), axis=1)
            valuation_ene_by_ns_paths[ns] = np.mean(np.maximum(-valuation_paths_net, 0.0), axis=1)
            epe_by_ns_paths[ns] = np.mean(np.maximum(closeout_paths_net, 0.0), axis=1)
            ene_by_ns_paths[ns] = np.mean(np.maximum(-closeout_paths_net, 0.0), axis=1)
            exposure_profiles_by_netting_set[ns] = build_ore_exposure_profile_from_paths(
                ns,
                obs_dates,
                obs_times.tolist(),
                valuation_paths_net,
                closeout_paths_net,
                discount_factors=obs_df_vec.tolist(),
                closeout_times=obs_closeout_times.tolist(),
                expected_collateral=np.mean(collateral_paths, axis=1).tolist(),
                pfe_quantile=pfe_quantile,
                asof_date=inputs.asof,
            )

        exposure_by_ns = {ns: float(np.max(vals)) for ns, vals in epe_by_ns_paths.items()}
        xva_by_metric: Dict[str, float] = {}
        metric_set = set(snapshot.config.analytics)
        config_params = snapshot.config.params
        # Native ORE's XvaCalculator computes DVA when an own default name is
        # configured and funding adjustments when the corresponding funding
        # curves are available. The XML metric flags control which analytics
        # are requested, but do not suppress these populated report fields.
        dva_configured = bool(
            (runtime_xva and runtime_xva.dva_name)
            or str(config_params.get("xva.dvaName", "")).strip()
        )

        cva_total = 0.0
        dva_total = 0.0
        fba_total = 0.0
        fca_total = 0.0
        mva_total = 0.0
        xva_by_netting_set: Dict[str, Dict[str, float]] = {}
        own_name = _own_name_from_runtime(snapshot).upper()
        borrow_spread, lend_spread = _effective_funding_spreads(snapshot, inputs, own_name)
        funding_ois_curve = inputs.xva_discount_curve or df_base
        funding_ois_df = np.asarray([funding_ois_curve(float(t)) for t in times], dtype=float)
        obs_funding_ois_df = funding_ois_df[obs_idx]
        funding_borrow_df = (
            np.asarray([inputs.funding_borrow_curve(float(t)) for t in times], dtype=float)
            if inputs.funding_borrow_curve is not None
            else None
        )
        obs_funding_borrow_df = funding_borrow_df[obs_idx] if funding_borrow_df is not None else None
        funding_lend_df = (
            np.asarray([inputs.funding_lend_curve(float(t)) for t in times], dtype=float)
            if inputs.funding_lend_curve is not None
            else None
        )
        obs_funding_lend_df = funding_lend_df[obs_idx] if funding_lend_df is not None else None
        funding_names_configured = bool(
            (runtime_xva and (runtime_xva.fva_borrowing_curve or runtime_xva.fva_lending_curve))
            or str(config_params.get("xva.fvaBorrowingCurve", "")).strip()
            or str(config_params.get("xva.fvaLendingCurve", "")).strip()
        )
        fva_configured = bool(
            funding_names_configured
            and (obs_funding_borrow_df is not None or obs_funding_lend_df is not None)
        )
        xva_allocation_method = (
            str(runtime_xva.exposure_allocation_method or "None").strip()
            if runtime_xva is not None
            else str(config_params.get("xva.allocationMethod", "None")).strip()
        ) or "None"
        marginal_allocation_limit = (
            float(runtime_xva.marginal_allocation_limit)
            if runtime_xva is not None
            else float(config_params.get("xva.marginalAllocationLimit", 1.0))
        )
        exposure_profiles_use_closeout = str(
            config_params.get("xva.exposureProfilesUseCloseOutValues", "N")
        ).strip().upper() in {"Y", "YES", "TRUE", "1"}
        if xva_allocation_method.lower() not in {"none", "marginal"}:
            raise EngineRunError(
                "Python XVA report supports allocationMethod None or Marginal; "
                f"received {xva_allocation_method!r}"
            )
        if (
            xva_allocation_method.lower() == "marginal"
            and inputs.mpor.enabled
            and not inputs.mpor.sticky
        ):
            raise EngineRunError(
                "Python Marginal XVA allocation currently supports sticky-date MPOR or no MPOR; "
                "actual-date MPOR cashflow allocation is unsupported"
            )
        trade_xva_by_id: Dict[str, Dict[str, float]] = {}
        allocated_xva_by_id: Dict[str, Dict[str, float]] = {}

        def _trade_xva_metrics(
            epe_values: np.ndarray,
            ene_values: np.ndarray,
            cpty_survival: np.ndarray,
            own_survival: np.ndarray,
            counterparty: str,
        ) -> Dict[str, float]:
            cpty_lgd = 1.0 - float(inputs.recovery_rates.get(counterparty, 0.4))
            own_lgd = 1.0 - float(inputs.recovery_rates.get(own_name, 0.4))
            cva = float(np.sum(epe_values[1:] * np.maximum(cpty_survival[:-1] - cpty_survival[1:], 0.0) * cpty_lgd))
            dva = (
                float(np.sum(ene_values[1:] * np.maximum(own_survival[:-1] - own_survival[1:], 0.0) * own_lgd))
                if "DVA" in metric_set or dva_configured
                else 0.0
            )
            result = {"CVA": cva, "DVA": dva, "FBA": 0.0, "FCA": 0.0,
                      "FBAexOwnSP": 0.0, "FCAexOwnSP": 0.0,
                      "FBAexAllSP": 0.0, "FCAexAllSP": 0.0}
            if obs_funding_borrow_df is not None and obs_funding_ois_df is not None:
                dcf_borrow = (
                    obs_funding_borrow_df[:-1] / obs_funding_borrow_df[1:]
                    - obs_funding_ois_df[:-1] / obs_funding_ois_df[1:]
                )
                epe_interval = epe_values[1:]
                result["FCA"] = float(np.sum(cpty_survival[:-1] * own_survival[:-1] * epe_interval * dcf_borrow))
                result["FCAexOwnSP"] = float(np.sum(cpty_survival[:-1] * epe_interval * dcf_borrow))
                result["FCAexAllSP"] = float(np.sum(epe_interval * dcf_borrow))
            if obs_funding_lend_df is not None and obs_funding_ois_df is not None:
                dcf_lend = (
                    obs_funding_lend_df[:-1] / obs_funding_lend_df[1:]
                    - obs_funding_ois_df[:-1] / obs_funding_ois_df[1:]
                )
                ene_interval = ene_values[1:]
                result["FBA"] = float(np.sum(cpty_survival[:-1] * own_survival[:-1] * ene_interval * dcf_lend))
                result["FBAexOwnSP"] = float(np.sum(cpty_survival[:-1] * ene_interval * dcf_lend))
                result["FBAexAllSP"] = float(np.sum(ene_interval * dcf_lend))
            return result

        for ns, epe_vec in epe_by_ns_paths.items():
            ene_vec = ene_by_ns_paths.get(ns, np.zeros_like(epe_vec))
            cpty = _counterparty_for_netting(snapshot, ns)
            discount_weight = np.ones_like(obs_df_vec) if xva_deflated_by_ns.get(ns, False) else obs_df_vec
            cpty_curve = inputs.survival_curves.get(cpty)
            if cpty_curve is not None:
                q_c = np.asarray([cpty_curve(float(t)) for t in obs_times], dtype=float)
            else:
                q_c = self._irs_utils.survival_probability_from_hazard(
                    obs_times,
                    inputs.hazard_times.get(cpty, np.array([1.0, 5.0])),
                    inputs.hazard_rates.get(cpty, np.array([0.02, 0.02])),
                )
            own_curve = inputs.survival_curves.get(own_name)
            if own_curve is not None:
                own_q = np.asarray([own_curve(float(t)) for t in obs_times], dtype=float)
            else:
                own_q = self._irs_utils.survival_probability_from_hazard(
                    obs_times,
                    inputs.hazard_times.get(own_name, np.array([1.0, 5.0])),
                    inputs.hazard_rates.get(own_name, np.array([0.015, 0.015])),
                )
            dpd_c = np.clip(np.concatenate(([0.0], q_c[:-1] - q_c[1:])), 0.0, None)
            dpd_b = np.clip(np.concatenate(([0.0], own_q[:-1] - own_q[1:])), 0.0, None)
            lgd = 1.0 - float(inputs.recovery_rates.get(cpty, 0.4))
            lgd_own = 1.0 - float(inputs.recovery_rates.get(own_name, 0.4))
            ns_cva = float(np.sum(discount_weight * epe_vec * dpd_c * lgd))
            ns_dva = (
                float(np.sum(discount_weight * ene_vec * dpd_b * lgd_own))
                if "DVA" in metric_set or dva_configured
                else 0.0
            )
            cva_total += ns_cva
            dva_total += ns_dva
            ns_fba = 0.0
            ns_fca = 0.0
            ns_fba_ex_own_sp = 0.0
            ns_fca_ex_own_sp = 0.0
            ns_fba_ex_all_sp = 0.0
            ns_fca_ex_all_sp = 0.0
            dt = np.diff(obs_times, prepend=0.0)
            if fva_configured and obs_funding_borrow_df is not None and obs_funding_lend_df is not None:
                surv_joint = q_c[:-1] * own_q[:-1]
                surv_counterparty = q_c[:-1]
                dcf_borrow = obs_funding_borrow_df[:-1] / obs_funding_borrow_df[1:] - obs_funding_ois_df[:-1] / obs_funding_ois_df[1:]
                dcf_lend = obs_funding_lend_df[:-1] / obs_funding_lend_df[1:] - obs_funding_ois_df[:-1] / obs_funding_ois_df[1:]
                epe_interval = epe_vec[1:]
                ene_interval = ene_vec[1:]
                ns_fca = float(np.sum(surv_joint * epe_interval * dcf_borrow))
                ns_fba = float(np.sum(surv_joint * ene_interval * dcf_lend))
                ns_fca_ex_own_sp = float(np.sum(surv_counterparty * epe_interval * dcf_borrow))
                ns_fba_ex_own_sp = float(np.sum(surv_counterparty * ene_interval * dcf_lend))
                ns_fca_ex_all_sp = float(np.sum(epe_interval * dcf_borrow))
                ns_fba_ex_all_sp = float(np.sum(ene_interval * dcf_lend))
            elif fva_configured:
                # Exposures are already in the base numeraire, so the spread-only
                # approximation must not apply a second discount factor.
                ns_fba = float(np.sum(ene_vec * dt * lend_spread))
                ns_fca = float(np.sum(epe_vec * dt * borrow_spread))
                ns_fba_ex_own_sp = ns_fba
                ns_fca_ex_own_sp = ns_fca
                ns_fba_ex_all_sp = ns_fba
                ns_fca_ex_all_sp = ns_fca
            fba_total += ns_fba
            fca_total += ns_fca
            # Use a liability-side IM funding proxy with negative sign to align
            # with ORE report convention direction.
            ns_mva = float(-np.sum(ene_vec * dt * 0.00012)) if "MVA" in metric_set else 0.0
            mva_total += ns_mva
            xva_by_netting_set[ns] = {
                "CVA": ns_cva, "DVA": ns_dva, "FBA": ns_fba,
                "FCA": ns_fca,
                "FBAexOwnSP": ns_fba_ex_own_sp,
                "FCAexOwnSP": ns_fca_ex_own_sp,
                "FBAexAllSP": ns_fba_ex_all_sp,
                "FCAexAllSP": ns_fca_ex_all_sp,
                "MVA": ns_mva,
                # ORE's ExpectedCollateral report uses the t0 netting NPV
                # (its EAB convention), independently of the simulated VM.
                "t0_npv": float(np.mean(ns_valuation_paths[ns][0, :])),
            }

            trade_specs_in_ns = [
                spec for spec in inputs.trade_specs if spec.trade.netting_set == ns
            ]
            trade_default_by_id = {
                spec.trade.trade_id: trade_allocation_default_npv_paths[spec.trade.trade_id]
                for spec in trade_specs_in_ns
                if spec.trade.trade_id in trade_allocation_default_npv_paths
            }
            allocated_profiles: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
                trade_id: (np.zeros_like(epe_vec), np.zeros_like(ene_vec))
                for trade_id in trade_default_by_id
            }
            if xva_allocation_method.lower() == "marginal" and trade_default_by_id:
                ns_config = snapshot.netting.netting_sets.get(ns)
                calc_type = (
                    str(runtime_xva.collateral_calculation_type or "Symmetric").upper()
                    if runtime_xva is not None
                    else str(config_params.get("xva.calculationType", "Symmetric")).upper()
                )
                use_closeout_data = bool(
                    ((ns_config is not None and ns_config.active_csa) or exposure_profiles_use_closeout)
                    and calc_type == "NOLAG"
                )
                netting_data = ns_closeout_paths[ns] if use_closeout_data else ns_valuation_paths[ns]
                collateral_data = collateral_paths_by_ns.get(ns, np.zeros_like(netting_data))
                allocated_profiles = marginal_allocate_trade_exposure_profiles(
                    netting_data,
                    collateral_data,
                    trade_default_by_id,
                    marginal_allocation_limit,
                )

            for spec in trade_specs_in_ns:
                trade_id = spec.trade.trade_id
                default_paths = trade_default_npv_paths.get(trade_id)
                closeout_trade_paths = trade_closeout_npv_paths.get(trade_id)
                if default_paths is None or closeout_trade_paths is None:
                    continue
                selected_paths = closeout_trade_paths if exposure_profiles_use_closeout else default_paths
                trade_epe = np.mean(np.maximum(selected_paths, 0.0), axis=1)
                trade_ene = np.mean(np.maximum(-selected_paths, 0.0), axis=1)
                trade_cpty = _counterparty_for_netting(snapshot, ns)
                trade_cpty_curve = inputs.survival_curves.get(trade_cpty)
                if trade_cpty_curve is not None:
                    trade_q_c = np.asarray([trade_cpty_curve(float(t)) for t in obs_times], dtype=float)
                else:
                    trade_q_c = self._irs_utils.survival_probability_from_hazard(
                        obs_times,
                        inputs.hazard_times.get(trade_cpty, np.array([1.0, 5.0])),
                        inputs.hazard_rates.get(trade_cpty, np.array([0.02, 0.02])),
                    )
                trade_xva = _trade_xva_metrics(trade_epe, trade_ene, trade_q_c, own_q, trade_cpty)
                profile_for_basel = build_ore_exposure_profile_from_paths(
                    trade_id,
                    obs_dates,
                    obs_times.tolist(),
                    selected_paths,
                    selected_paths,
                    discount_factors=obs_df_vec.tolist(),
                    closeout_times=obs_times.tolist(),
                    pfe_quantile=pfe_quantile,
                    asof_date=inputs.asof,
                )
                trade_xva["BaselEPE"] = one_year_profile_value(
                    profile_for_basel, "time_weighted_basel_epe", asof_date=inputs.asof
                )
                trade_xva["BaselEEPE"] = one_year_profile_value(
                    profile_for_basel, "time_weighted_basel_eepe", asof_date=inputs.asof
                )
                trade_xva_by_id[trade_id] = trade_xva
                allocated_epe, allocated_ene = allocated_profiles.get(
                    trade_id, (np.zeros_like(epe_vec), np.zeros_like(ene_vec))
                )
                allocated_xva = _trade_xva_metrics(
                    allocated_epe, allocated_ene, trade_q_c, own_q, trade_cpty
                )
                allocated_xva_by_id[trade_id] = {
                    "AllocatedCVA": allocated_xva["CVA"],
                    "AllocatedDVA": allocated_xva["DVA"],
                }
            exposure_cube_payload[ns] = {
                "times": obs_times.tolist(),
                "closeout_times": obs_closeout_times.tolist(),
                "valuation_epe": valuation_epe_by_ns_paths.get(ns, np.zeros_like(epe_vec)).tolist(),
                "valuation_ene": valuation_ene_by_ns_paths.get(ns, np.zeros_like(ene_vec)).tolist(),
                "closeout_epe": epe_vec.tolist(),
                "closeout_ene": ene_vec.tolist(),
                "pfe": exposure_profiles_by_netting_set.get(ns, {}).get("pfe", []),
                "basel_ee": exposure_profiles_by_netting_set.get(ns, {}).get("basel_ee", []),
                "basel_eee": exposure_profiles_by_netting_set.get(ns, {}).get("basel_eee", []),
                "time_weighted_basel_epe": exposure_profiles_by_netting_set.get(ns, {}).get("time_weighted_basel_epe", []),
                "time_weighted_basel_eepe": exposure_profiles_by_netting_set.get(ns, {}).get("time_weighted_basel_eepe", []),
            }
            if store_exposure_paths:
                # Keep pathwise netted exposure only on explicit diagnostic
                # requests. This enables paired Monte Carlo comparisons with
                # ORE raw/net cubes without imposing the memory cost on normal
                # production runs.
                exposure_cube_payload[ns]["valuation_paths"] = valuation_paths_net.tolist()
                exposure_cube_payload[ns]["closeout_paths"] = closeout_paths_net.tolist()
                exposure_cube_payload[ns]["paths_are_numeraire_deflated"] = bool(
                    xva_deflated_by_ns.get(ns, False)
                )

        if "CVA" in metric_set:
            xva_by_metric["CVA"] = cva_total
        if "DVA" in metric_set or dva_configured:
            # ORE reports DVA as a positive adjustment component.
            xva_by_metric["DVA"] = dva_total
        if fva_configured:
            xva_by_metric["FVA"] = fba_total + fca_total
            xva_by_metric["FBA"] = fba_total
            xva_by_metric["FCA"] = fca_total
        if "MVA" in metric_set:
            xva_by_metric["MVA"] = mva_total

        exposure_report_rows = []
        for ns, peak_epe in exposure_by_ns.items():
            profile = exposure_profiles_by_netting_set.get(ns, {})
            pfe_series = np.asarray(profile.get("pfe", []), dtype=float)
            closeout_epe_series = np.asarray(profile.get("closeout_epe", []), dtype=float)
            peak_idx = int(np.argmax(closeout_epe_series)) if closeout_epe_series.size else 0
            peak_pfe = float(pfe_series[peak_idx]) if pfe_series.size > peak_idx else 0.0
            exposure_report_rows.append(
                {
                    "NettingSetId": ns,
                    "EPE": peak_epe,
                    "PFE": peak_pfe,
                    "BaselEPE": one_year_profile_value(profile, "time_weighted_basel_epe", asof_date=inputs.asof),
                    "BaselEEPE": one_year_profile_value(profile, "time_weighted_basel_eepe", asof_date=inputs.asof),
                }
            )
        reports = {
            "xva": [{"Metric": k, "Value": v} for k, v in xva_by_metric.items()],
            "exposure": exposure_report_rows,
        }
        cubes = {
            "npv_cube": CubeAccessor(name="npv_cube", payload=npv_cube_payload),
            "exposure_cube": CubeAccessor(name="exposure_cube", payload=exposure_cube_payload),
        }

        if fallback is not None:
            pv_total += fallback.pv_total
            for k, v in fallback.exposure_by_netting_set.items():
                exposure_by_ns[k] = exposure_by_ns.get(k, 0.0) + float(v)
            for k, v in fallback.xva_by_metric.items():
                xva_by_metric[k] = xva_by_metric.get(k, 0.0) + float(v)
            reports.update(fallback.reports)
            cubes.update(fallback.cubes)
            trade_xva_by_id.update(dict(fallback.metadata.get("xva_by_trade", {})))
            allocated_xva_by_id.update(dict(fallback.metadata.get("allocated_xva_by_trade", {})))

        total_notional = sum(lgm_inputs._trade_notional(t) for t in snapshot.portfolio.trades) or 1.0
        py_notional = sum(lgm_inputs._trade_notional(s.trade) for s in inputs.trade_specs if s.trade.trade_id in npv_by_trade)
        fallback_notional = sum(lgm_inputs._trade_notional(t) for t in fallback_trades)

        metadata = {
            "engine": "python-lgm",
            "fallback_mode": "hybrid" if self.fallback_to_swig else "native_only",
            "using_fallback_swig": fallback is not None,
            "coverage": {
                "python_trades": len(npv_by_trade),
                "fallback_trades": len(fallback_trades),
                "unsupported": [f"{t.trade_id}:{t.trade_type}" for t in unsupported],
                "requires_swig": [f"{t.trade_id}:{t.trade_type}" for t in fallback_trades],
                "python_notional_pct": float(py_notional / total_notional),
                "fallback_notional_pct": float(fallback_notional / total_notional),
            },
            "input_provenance": dict(inputs.input_provenance),
            "input_fallbacks": list(inputs.input_fallbacks),
            "using_fallback_inputs": bool(inputs.input_fallbacks),
            "model_currency": inputs.model_ccy,
            "grid_size": int(times.size),
            "valuation_grid_size": int(valuation_times.size),
            "observation_grid_size": int(obs_times.size),
            "closeout_grid_size": int(np.unique(inputs.observation_closeout_times).size),
            "path_count": int(snapshot.config.num_paths),
            "amc_lsmc": {
                "enabled": bool(amc_lsmc_enabled),
                "fit_mode": "train_holdout" if amc_lsmc_enabled else "direct_pathwise",
                "scope": "netting_set_valuation_and_closeout",
                "regression_order": int(amc_lsmc_order),
                "ridge": float(amc_lsmc_ridge),
                "training_split_seed": int(inputs.seed) + 104729 if amc_lsmc_enabled else None,
                "training_path_count": (
                    int(training_x_paths.shape[1]) if amc_lsmc_enabled else 0
                ),
                "valuation_path_count": int(x_paths.shape[1]) if amc_lsmc_enabled else 0,
                "training_fraction": (
                    float(training_x_paths.shape[1])
                    / float(training_x_paths.shape[1] + x_paths.shape[1])
                    if amc_lsmc_enabled
                    else None
                ),
                "factor_names": list(amc_lsmc_factor_names),
                "fit_count": len(amc_lsmc_fits),
                "fits": list(amc_lsmc_fits),
            },
            "pfe_quantile": float(pfe_quantile),
            "mpor_enabled": bool(inputs.mpor.enabled),
            "mpor_days": int(inputs.mpor.mpor_days),
            "mpor_mode": "sticky",
            "mpor_source": inputs.mpor.source,
            "xva_by_netting_set": xva_by_netting_set,
            "xva_by_trade": trade_xva_by_id,
            "allocated_xva_by_trade": allocated_xva_by_id,
            "xva_allocation_method": xva_allocation_method,
        }
        cmsspread_trades = [
            spec.trade.trade_id
            for spec in inputs.trade_specs
            if spec.kind == "RateSwap"
            and spec.legs is not None
            and any(
                str(leg.get("kind", "")).upper() in {"CMS", "CMSSPREAD", "DIGITALCMSSPREAD"}
                for leg in spec.legs.get("rate_legs", [])
            )
        ]
        if cmsspread_trades:
            metadata["cmsspread_profile_mode"] = "frozen_input_native"
            metadata["cmsspread_profile_trades"] = cmsspread_trades
        if fallback is not None:
            metadata["fallback_adapter"] = "ore-swig"

        return XVAResult(
            run_id=run_id,
            pv_total=pv_total,
            xva_total=xva_total_from_metrics(xva_by_metric),
            xva_by_metric=xva_by_metric,
            exposure_by_netting_set=exposure_by_ns,
            exposure_profiles_by_netting_set=exposure_profiles_by_netting_set,
            exposure_profiles_by_trade=exposure_profiles_by_trade,
            reports=reports,
            cubes=cubes,
            metadata=metadata,
        )


_TENOR_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)([YMWD])$", re.IGNORECASE)
_PERIOD_PART_RE = re.compile(r"([0-9]+(?:\\.[0-9]+)?)([YMWD])", re.IGNORECASE)


@contextlib.contextmanager
def _tmp_xml_path(xml_text: str):
    """Write *xml_text* to a temp file, yield the file path, and delete on exit."""
    fd, path = tempfile.mkstemp(suffix=".xml")
    try:
        os.write(fd, xml_text.encode("utf-8"))
        os.close(fd)
        yield path
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _parse_tenor_to_years(value: str) -> float:
    txt = str(value or "").strip().upper()
    return _parse_tenor_to_years_cached(txt)


@lru_cache(maxsize=16384)
def _parse_tenor_to_years_cached(txt: str) -> float:
    m = _TENOR_RE.match(txt)
    if m is None:
        parts = _PERIOD_PART_RE.findall(txt)
        if not parts or "".join(a + b for a, b in parts).upper() != txt.upper():
            raise ValueError(f"unsupported tenor '{txt}'")
        total = 0.0
        for n_txt, u_txt in parts:
            n = float(n_txt)
            u = u_txt.upper()
            if u == "Y":
                total += n
            elif u == "M":
                total += n / 12.0
            elif u == "W":
                total += n / 52.0
            else:
                total += n / 365.0
        return total
    n = float(m.group(1))
    u = m.group(2).upper()
    if u == "Y":
        return n
    if u == "M":
        return n / 12.0
    if u == "W":
        return n / 52.0
    return n / 365.0


def _parse_float_grid(text: str | None) -> np.ndarray:
    txt = (text or "").strip()
    if not txt:
        return np.array([], dtype=float)
    return np.asarray([float(x.strip()) for x in txt.split(",") if x.strip()], dtype=float)


def _active_dim_mode(snapshot: XVASnapshot) -> str | None:
    runtime = snapshot.config.runtime
    if runtime is None or runtime.xva_analytic is None:
        return None
    return runtime.xva_analytic.dim_model


def _pfe_quantile(snapshot: XVASnapshot) -> float:
    runtime = snapshot.config.runtime
    quantile = 0.95
    if runtime is not None and runtime.xva_analytic is not None:
        quantile = float(getattr(runtime.xva_analytic, "pfe_quantile", quantile))
    return min(max(quantile, 0.0), 1.0)


def _configured_output_dir(snapshot: XVASnapshot) -> Path | None:
    configured = str(snapshot.config.params.get("outputPath", "")).strip()
    if not configured:
        return None
    path = Path(configured)
    if path.is_absolute():
        return path
    ore_xml_path = snapshot.source_meta.get("config")
    if ore_xml_path and ore_xml_path.path and ore_xml_path.path.endswith(".xml"):
        ore_path = Path(ore_xml_path.path)
        return (ore_path.parent.parent / path).resolve()
    return Path.cwd() / path


def _read_csv_report(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def _normalize_asof_date(asof: str) -> str:
    s = asof.strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s


def _date_from_time(asof: str, t: float) -> str:
    base = datetime.strptime(_normalize_asof_date(asof), "%Y-%m-%d").date()
    return (base + timedelta(days=int(round(float(t) * 365.25)))).isoformat()


def _parse_lgm_params_from_xml_node(node: ET.Element, source_label: str) -> dict:
    """Extract LGM parameters from an already-located LGM XML node."""
    vol_node = node.find("./Volatility")
    rev_node = node.find("./Reversion")
    trans_node = node.find("./ParameterTransformation")
    if vol_node is None or rev_node is None or trans_node is None:
        raise EngineRunError(
            f"{source_label} LGM node missing Volatility/Reversion/ParameterTransformation"
        )
    return {
        "alpha_times": _parse_float_grid(vol_node.findtext("./TimeGrid")),
        "alpha_values": _parse_float_grid(vol_node.findtext("./InitialValue")),
        "kappa_times": _parse_float_grid(rev_node.findtext("./TimeGrid")),
        "kappa_values": _parse_float_grid(rev_node.findtext("./InitialValue")),
        # ORE's ShiftHorizon is not the same object as the additive H(t) shift
        # used by the Python LGM kernel. Feeding it through materially breaks
        # parity on calibrated Bermudan cases.
        "shift": 0.0,
        "scaling": float((trans_node.findtext("./Scaling") or "1").strip()),
    }


def _parse_lgm_params_from_simulation_xml_text(xml_text: str, ccy_key: str = "EUR") -> Dict[str, object]:
    root = ET.fromstring(xml_text)
    models = root.find("./CrossAssetModel/InterestRateModels")
    if models is None:
        raise EngineRunError("simulation.xml missing CrossAssetModel/InterestRateModels")
    node = models.find(f"./LGM[@ccy='{ccy_key}']")
    if node is None:
        node = models.find("./LGM[@ccy='default']")
    if node is None:
        raise EngineRunError(f"simulation.xml missing LGM node for {ccy_key}")
    return _parse_lgm_params_from_xml_node(node, "simulation.xml")


def _parse_lgm_params_from_calibration_xml_text(xml_text: str, ccy_key: str = "EUR") -> Dict[str, object]:
    root = ET.fromstring(xml_text)
    models = root.find("./InterestRateModels")
    if models is None:
        raise EngineRunError("calibration.xml missing InterestRateModels")
    node = models.find(f"./LGM[@key='{ccy_key}']")
    if node is None:
        node = models.find(f"./LGM[@ccy='{ccy_key}']")
    if node is None:
        raise EngineRunError(f"calibration.xml missing LGM node for {ccy_key}")
    return _parse_lgm_params_from_xml_node(node, "calibration.xml")


def _parse_exposure_times_from_simulation_xml_text(xml_text: str) -> np.ndarray:
    root = ET.fromstring(xml_text)
    vals: List[float] = [0.0]
    grid_txt = root.findtext("./Parameters/Grid")
    if grid_txt:
        g = [x.strip() for x in grid_txt.split(",") if x.strip()]
        if len(g) == 2:
            try:
                n = int(float(g[0]))
                step = _parse_tenor_to_years(g[1])
                if n > 0 and step > 0:
                    vals.extend([i * step for i in range(1, n + 1)])
            except Exception:
                pass
    arr = np.asarray(sorted(set(float(x) for x in vals if x >= 0.0)), dtype=float)
    return arr


def _parse_ore_exposure_date_grid_from_simulation_xml_text(
    xml_text: str,
    asof: str,
    irs_utils: Any,
) -> tuple[np.ndarray, Tuple[str, ...]] | None:
    root = ET.fromstring(xml_text)
    grid_txt = root.findtext("./Parameters/Grid")
    if not grid_txt:
        return None
    grid_parts = [x.strip() for x in grid_txt.split(",") if x.strip()]
    repeating_grid: tuple[int, int, str] | None = None
    if len(grid_parts) == 2:
        try:
            n = int(float(grid_parts[0]))
            amount, unit = irs_utils._parse_tenor_value_unit(grid_parts[1])
            if n > 0 and amount > 0:
                repeating_grid = (n, amount, unit)
        except Exception:
            pass
    if not grid_parts:
        return None

    calendar_name = (root.findtext("./Parameters/Calendar") or "TARGET").strip() or "TARGET"
    ql = irs_utils.ql
    if ql is None:
        raise RuntimeError("QuantLib is required to reproduce ORE exposure-grid calendars")

    # ORE's parseCalendar() treats comma-separated names as a JointCalendar
    # with JoinHolidays. Build that calendar here instead of using the lighter
    # schedule helper, whose USD alias and holiday rules are not identical to
    # ORE's simulation-grid rules.
    supported_calendar_names = {
        "TARGET", "EUR", "USD", "US", "UNITEDSTATES", "USNY", "US-GOVERNMENTBOND",
        "GBP", "GB", "UK", "UNITEDKINGDOM", "LONDON", "CHF", "SWITZERLAND",
        "JPY", "JP", "JAPAN", "CAD", "CANADA", "SEK", "SWEDEN", "AUD", "AUSTRALIA",
        "NZD", "NEWZEALAND", "US-NYSE", "XNYS",
    }

    def parse_calendar(name: str):
        value = name.strip()
        upper = value.upper()
        if upper.startswith("JOINHOLIDAYS(") or upper.startswith("JOINBUSINESSDAYS("):
            inner = value[value.find("(") + 1 : value.rfind(")")]
            names = [part.strip() for part in inner.split(",") if part.strip()]
        elif "," in value:
            names = [part.strip() for part in value.split(",") if part.strip()]
        else:
            names = []
        if names:
            calendars = [parse_calendar(part) for part in names]
            return ql.JointCalendar(calendars)
        if upper not in supported_calendar_names:
            raise ValueError(f"unsupported ORE exposure-grid calendar '{value}'")
        if upper in {"USD", "US", "UNITEDSTATES"}:
            return ql.UnitedStates(ql.UnitedStates.Settlement)
        if upper == "USNY":
            return ql.UnitedStates(ql.UnitedStates.Settlement)
        if upper == "US-GOVERNMENTBOND":
            return ql.UnitedStates(ql.UnitedStates.GovernmentBond)
        if upper in {"US-NYSE", "XNYS"}:
            return ql.UnitedStates(ql.UnitedStates.NYSE)
        if upper in {"GBP", "GB", "UK", "UNITEDKINGDOM", "LONDON"}:
            return ql.UnitedKingdom()
        if upper in {"CHF", "SWITZERLAND"}:
            return ql.Switzerland()
        if upper in {"JPY", "JP", "JAPAN"}:
            return ql.Japan()
        if upper in {"CAD", "CANADA"}:
            return ql.Canada()
        if upper in {"SEK", "SWEDEN"}:
            return ql.Sweden()
        if upper in {"AUD", "AUSTRALIA"}:
            return ql.Australia()
        if upper in {"NZD", "NEWZEALAND"}:
            return ql.NewZealand()
        return ql.TARGET()

    grid_calendar = parse_calendar(calendar_name)
    asof_dt = irs_utils._parse_yyyymmdd(_normalize_asof_date(asof))
    ql_asof = irs_utils._ql_date_from_py(asof_dt)
    dates: list[date] = [asof_dt]
    periods = []
    if repeating_grid is not None:
        n, amount, unit = repeating_grid
        ql_unit = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[unit]
        periods = [ql.Period(amount * i, ql_unit) for i in range(1, n + 1)]
    else:
        for token in grid_parts:
            components = list(re.finditer(r"(\d+)\s*([DWMY])", token.upper().replace(" ", "")))
            compact = token.upper().replace(" ", "")
            if not components or "".join(match.group(0) for match in components) != compact:
                return None
            period = ql.Period(0, ql.Days)
            units = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}
            for component in components:
                period += ql.Period(int(component.group(1)), units[component.group(2)])
            periods.append(period)
    for period in periods:
        if period.units() == ql.Days:
            adjusted = grid_calendar.adjust(ql_asof + period, ql.Following)
        else:
            adjusted = grid_calendar.advance(ql_asof, period, ql.Following, False)
        dates.append(date(int(adjusted.year()), int(adjusted.month()), int(adjusted.dayOfMonth())))

    unique_dates: list[date] = []
    seen: set[date] = set()
    for d in dates:
        if d not in seen:
            unique_dates.append(d)
            seen.add(d)
    day_counter = (root.findtext("./Parameters/DayCounter") or "ActualActual(ISDA)").strip()
    times = np.asarray(
        [irs_utils._time_from_dates(asof_dt, d, day_counter) for d in unique_dates],
        dtype=float,
    )
    return times, tuple(d.isoformat() for d in unique_dates)


def _parse_stochastic_fx_pairs_from_simulation_xml_text(
    xml_text: str,
    *,
    model_ccy: str,
    trade_specs: Sequence[_TradeSpec],
) -> Tuple[str, ...]:
    def trade_fx_pairs() -> set[str]:
        pairs: set[str] = {
            f"{spec.trade.product.pair[:3].upper()}/{spec.trade.product.pair[3:].upper()}"
            for spec in trade_specs
            if spec.kind == "FXForward" and isinstance(spec.trade.product, FXForward)
        }
        for spec in trade_specs:
            if spec.kind == "IRS" and str(spec.ccy).upper() != str(model_ccy).upper():
                pairs.add(f"{str(model_ccy).upper()}/{str(spec.ccy).upper()}")
                continue
            if spec.kind == "CapFloor" and str(spec.ccy).upper() != str(model_ccy).upper():
                pairs.add(f"{str(spec.ccy).upper()}/{str(model_ccy).upper()}")
                continue
            if spec.kind != "RateSwap":
                continue
            ccys = _rate_leg_currencies(spec.legs, spec.ccy)
            if len(ccys) == 2:
                pairs.add(f"{ccys[0]}/{ccys[1]}")
        return pairs

    if not xml_text.strip():
        return tuple(sorted(trade_fx_pairs()))
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return ()
    market_pair_nodes = root.findall("./Market/FxVolatilities/CurrencyPairs/CurrencyPair")
    market_pairs = {
        str(node.text or "").strip().upper().replace("-", "/")
        for node in market_pair_nodes
        if str(node.text or "").strip()
    }
    normalized_market_pairs = set()
    for item in market_pairs:
        if "/" in item:
            normalized_market_pairs.add(item)
        elif len(item) == 6:
            normalized_market_pairs.add(f"{item[:3]}/{item[3:]}")
    if normalized_market_pairs:
        out = []
        for pair in trade_fx_pairs():
            base, quote = pair.split("/")
            resolved = _resolve_fx_pair_name(base, quote, normalized_market_pairs)
            if resolved in normalized_market_pairs:
                out.append(resolved)
        return tuple(sorted(set(out)))
    domestic = str(
        root.findtext("./CrossAssetModel/DomesticCcy")
        or model_ccy
    ).strip().upper()
    foreign_nodes = root.findall("./CrossAssetModel/ForeignExchangeModels/CrossCcyLGM")
    if not foreign_nodes:
        return tuple(sorted(trade_fx_pairs()))
    supported_foreigns = {
        str(node.attrib.get("foreignCcy") or "").strip().upper()
        for node in foreign_nodes
        if str(node.attrib.get("foreignCcy") or "").strip()
    }
    has_default = "DEFAULT" in supported_foreigns
    explicit_foreigns = {ccy for ccy in supported_foreigns if ccy != "DEFAULT"}
    out = []
    for pair in trade_fx_pairs():
        base, quote = pair.split("/")
        if base == domestic and (quote in explicit_foreigns or (has_default and quote != domestic)):
            out.append(f"{base}/{quote}")
        elif quote == domestic and (base in explicit_foreigns or (has_default and base != domestic)):
            out.append(f"{base}/{quote}")
    return tuple(sorted(set(out)))


def _build_sticky_closeout_times(times: np.ndarray, mpor_years: float) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        return t.copy()
    mpor = float(mpor_years)
    if mpor <= 1.0e-15:
        return t.copy()
    return np.minimum(t + mpor, float(t[-1]))


def _build_ore_calendar_closeout_times(
    times: np.ndarray,
    dates: Sequence[str],
    asof: str,
    period_text: str,
    mpor_years: float,
    simulation_xml: str,
    irs_utils: Any,
) -> np.ndarray:
    """Map sticky MPOR closeout dates using ORE's configured calendar rule."""
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        return t.copy()
    if not period_text:
        return _build_sticky_closeout_times(t, mpor_years)
    if len(dates) != t.size:
        raise EngineRunError("MPOR calendar mapping requires one ORE date per valuation time")
    ql = irs_utils.ql
    if ql is None:
        raise EngineRunError("QuantLib is required to apply ORE calendar-based MPOR dates")
    match = re.fullmatch(r"\s*(\d+)\s*([DWMY])\s*", str(period_text).upper())
    if match is None:
        raise EngineRunError(f"Unsupported ORE MPOR period '{period_text}'")
    amount = int(match.group(1))
    unit = {"D": ql.Days, "W": ql.Weeks, "M": ql.Months, "Y": ql.Years}[match.group(2)]
    try:
        sim_root = ET.fromstring(simulation_xml) if simulation_xml else None
        params = sim_root.find("./Parameters") if sim_root is not None else None
        calendar_text = (params.findtext("./Calendar") if params is not None else "") or "TARGET"
        names = [part.strip() for part in calendar_text.split(",") if part.strip()]
        calendar_map = {
            "EUR": lambda: ql.TARGET(),
            "TARGET": lambda: ql.TARGET(),
            "USD": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
            "US": lambda: ql.UnitedStates(ql.UnitedStates.Settlement),
            "GBP": lambda: ql.UnitedKingdom(ql.UnitedKingdom.Settlement),
            "GB": lambda: ql.UnitedKingdom(ql.UnitedKingdom.Settlement),
            "CHF": lambda: ql.Switzerland(),
            "JPY": lambda: ql.Japan(),
        }
        calendars = [calendar_map[name.upper()]() for name in names]
        if not calendars:
            calendars = [ql.TARGET()]
        grid_calendar = calendars[0]
        for cal in calendars[1:]:
            grid_calendar = ql.JointCalendar(grid_calendar, cal)
        day_counter = (params.findtext("./DayCounter") if params is not None else "") or "ActualActual(ISDA)"
        asof_date = irs_utils._parse_yyyymmdd(_normalize_asof_date(asof))
        ql_period = ql.Period(amount, unit)
        closeout_dates = []
        for iso_date in dates:
            py_date = irs_utils._parse_yyyymmdd(str(iso_date).replace("-", ""))
            ql_date = irs_utils._ql_date_from_py(py_date)
            closeout = grid_calendar.adjust(ql_date + ql_period, ql.Following) if match.group(2) == "D" else grid_calendar.advance(ql_date, ql_period, ql.Following, False)
            closeout_py = date(int(closeout.year()), int(closeout.month()), int(closeout.dayOfMonth()))
            closeout_dates.append(irs_utils._time_from_dates(asof_date, closeout_py, day_counter))
        return np.asarray(closeout_dates, dtype=float)
    except EngineRunError:
        raise
    except Exception as exc:
        raise EngineRunError(f"Failed to construct ORE calendar MPOR dates: {exc}") from exc


def _parse_zero_quote_time(token: str, asof_date: str | None, day_counter: str = "A365F") -> float | None:
    return _parse_zero_quote_time_cached(str(token).strip(), _normalize_asof_date(asof_date or ""), day_counter)


@lru_cache(maxsize=16384)
def _parse_zero_quote_time_cached(token: str, asof_date: str, day_counter: str) -> float | None:
    if not asof_date:
        return None
    try:
        from pythonore.io import ore_snapshot as ore_snapshot_io

        anchor = datetime.fromisoformat(asof_date).date()
        if re.fullmatch(r"\d{8}", token):
            pillar = datetime.strptime(token, "%Y%m%d").date()
        else:
            pillar = datetime.fromisoformat(token).date()
    except Exception:
        return None
    yf = ore_snapshot_io._year_fraction_from_day_counter(anchor, pillar, day_counter)
    if yf <= 0.0:
        return None
    return float(yf)


def _scan_market_quotes(raw_quotes: Sequence[Any]) -> Tuple[Dict[str, object], ...]:
    key = tuple((str(q.key), float(q.value)) for q in raw_quotes)
    cached = getattr(_scan_market_quotes, "_cache", None)
    if cached is None:
        cached = {}
        setattr(_scan_market_quotes, "_cache", cached)
    result = cached.get(key)
    if result is not None:
        return result
    result = tuple({"key": str(q.key), "value": float(q.value)} for q in raw_quotes)
    cached[key] = result
    return result


def _parse_market_overlay(raw_quotes: Sequence[Any], asof_date: str | None = None) -> Dict[str, Any]:
    cache_key = (_normalize_asof_date(asof_date or ""), tuple((str(q.key).strip().upper(), float(q.value)) for q in raw_quotes))
    cached = getattr(_parse_market_overlay, "_cache", None)
    if cached is None:
        cached = {}
        setattr(_parse_market_overlay, "_cache", cached)
    overlay = cached.get(cache_key)
    if overlay is not None:
        return overlay
    zero: Dict[str, List[Tuple[float, float]]] = {}
    named_zero: Dict[str, List[Tuple[float, float]]] = {}
    fwd: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    fwd_by_index: Dict[str, Dict[str, List[Tuple[float, float]]]] = {}
    bma_ratio: Dict[str, List[Tuple[float, float]]] = {}
    fx: Dict[str, float] = {}
    fx_forward: Dict[str, List[Tuple[float, float]]] = {}
    fx_vol: Dict[str, List[Tuple[float, float]]] = {}
    swaption_normal_vols: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    cms_correlations: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    hazard: Dict[str, List[Tuple[float, float]]] = {}
    recovery: Dict[str, float] = {}
    cds_spreads: Dict[str, List[Tuple[float, float]]] = {}
    parse_tenor = _parse_tenor_to_years
    parse_zero_time = _parse_zero_quote_time
    for q in raw_quotes:
        key = str(q.key).strip()
        up = key.upper()
        val = float(q.value)
        parts = up.split("/")
        p0 = parts[0] if len(parts) > 0 else ""
        p1 = parts[1] if len(parts) > 1 else ""
        if len(parts) >= 4 and p0 == "FX" and p1 == "RATE":
            fx[parts[2] + parts[3]] = val
            continue
        if len(parts) >= 5 and p0 == "FXFWD" and p1 == "RATE":
            pair = parts[2] + parts[3]
            tenor = parts[4]
            try:
                if tenor in {"ON", "TN", "SN"}:
                    t = {"ON": 1.0, "TN": 2.0, "SN": 2.0}[tenor] / 365.0
                else:
                    t = parse_tenor(tenor)
            except Exception:
                continue
            fx_forward.setdefault(pair, []).append((t, val))
            continue
        if len(parts) >= 3 and p0 == "FX":
            fx[parts[1] + parts[2]] = val
            continue
        if len(parts) >= 6 and p0 == "FX_OPTION" and p1 == "RATE_LNVOL":
            ccy1 = parts[2]
            ccy2 = parts[3]
            tenor = parts[4]
            strike = parts[5]
            if strike != "ATM":
                continue
            try:
                t = parse_tenor(tenor)
            except Exception:
                continue
            fx_vol.setdefault(ccy1 + ccy2, []).append((t, val))
            continue
        if len(parts) >= 6 and p0 == "SWAPTION" and p1 == "RATE_NVOL":
            ccy = parts[2]
            expiry = parts[3]
            swap_tenor = parts[4]
            strike = parts[5]
            if strike != "ATM":
                continue
            try:
                t = parse_tenor(expiry)
            except Exception:
                continue
            swaption_normal_vols.setdefault((ccy, swap_tenor), []).append((t, val))
            continue
        if len(parts) >= 6 and p0 == "CORRELATION" and p1 == "RATE":
            idx1 = parts[2]
            idx2 = parts[3]
            expiry = parts[4]
            strike = parts[5]
            if strike != "ATM":
                continue
            try:
                t = parse_tenor(expiry)
            except Exception:
                continue
            cms_correlations.setdefault(tuple(sorted((idx1, idx2))), []).append((t, val))
            continue
        if len(parts) >= 4 and p0 == "ZERO" and p1 == "RATE":
            ccy = parts[2]
            tenor = parts[3]
            curve_name = None
            day_counter = "A365F"
            if len(parts) >= 6:
                curve_name = parts[3]
                if len(parts) >= 7:
                    day_counter = parts[-2]
                tenor = parts[-1]
            try:
                t = parse_tenor(tenor)
            except Exception:
                t = parse_zero_time(tenor, asof_date, day_counter=day_counter)
                if t is None:
                    continue
            if curve_name is not None:
                named_zero.setdefault(curve_name, []).append((t, val))
            else:
                zero.setdefault(ccy, []).append((t, val))
            continue
        if len(parts) >= 6 and p0 == "IR_SWAP" and p1 == "RATE":
            ccy = parts[2]
            idx_name = parts[4].upper()
            if _is_bma_sifma_index(idx_name) or (len(parts) > 3 and _is_bma_sifma_index(parts[3])):
                continue
            idx_tenor = idx_name.split("-")[-1].upper()
            tenor = parts[-1]
            try:
                t = parse_tenor(tenor)
            except Exception:
                continue
            if 0.0 < t <= 80.0:
                if idx_tenor in ("1D", "ON", "O/N"):
                    zero.setdefault(ccy, []).append((t, val))
                else:
                    fwd_by_index.setdefault(ccy, {}).setdefault(idx_name, []).append((t, val))
                    fwd.setdefault(ccy, {}).setdefault(idx_tenor, []).append((t, val))
            continue
        if len(parts) >= 5 and p0 == "BMA_SWAP" and p1 == "RATIO":
            ccy = parts[2]
            tenor = parts[-1]
            try:
                t = parse_tenor(tenor)
            except Exception:
                continue
            if 0.0 < t <= 80.0:
                bma_ratio.setdefault(ccy, []).append((t, val))
            continue
        if len(parts) >= 5 and p0 == "MM" and p1 == "RATE":
            ccy = parts[2]
            idx_name = parts[4].upper()
            if _is_bma_sifma_index(idx_name) or (len(parts) > 3 and _is_bma_sifma_index(parts[3])):
                continue
            idx_tenor = idx_name.split("-")[-1].upper()
            tenor = parts[-1]
            try:
                t = parse_tenor(tenor)
            except Exception:
                continue
            if 0.0 < t <= 10.0:
                if idx_tenor in ("1D", "ON", "O/N"):
                    zero.setdefault(ccy, []).append((t, val))
                else:
                    fwd_by_index.setdefault(ccy, {}).setdefault(idx_name, []).append((t, val))
                    fwd.setdefault(ccy, {}).setdefault(idx_tenor, []).append((t, val))
            continue
        if len(parts) >= 6 and p0 == "HAZARD_RATE":
            cpty = parts[2]
            tenor = parts[-1]
            try:
                t = parse_tenor(tenor)
            except Exception:
                continue
            hazard.setdefault(cpty, []).append((t, val))
            continue
        if len(parts) >= 6 and p0 == "CDS" and p1 == "CREDIT_SPREAD":
            cpty = parts[2]
            tenor = parts[-1]
            try:
                t = parse_tenor(tenor)
            except Exception:
                continue
            cds_spreads.setdefault(cpty, []).append((t, val))
            continue
        if len(parts) >= 5 and p0 == "RECOVERY_RATE":
            cpty = parts[2]
            recovery[cpty] = val
            continue
    for cpty, spreads in cds_spreads.items():
        if cpty in hazard:
            continue
        rec = float(recovery.get(cpty, 0.4))
        lgd = max(1.0 - rec, 1.0e-6)
        hazard[cpty] = [(t, max(float(spread) / lgd, 0.0)) for t, spread in spreads]
    overlay = {
        "zero": zero,
        "named_zero": named_zero,
        "fwd": fwd,
        "fwd_by_index": fwd_by_index,
        "bma_ratio": bma_ratio,
        "fx": fx,
        "fx_forward": fx_forward,
        "fx_vol": fx_vol,
        "swaption_normal_vols": swaption_normal_vols,
        "cms_correlations": cms_correlations,
        "hazard": hazard,
        "cds_spreads": cds_spreads,
        "recovery": recovery,
    }
    cached[cache_key] = overlay
    return overlay


def _default_index_for_ccy(ccy: str) -> str:
    c = ccy.upper()
    if c == "USD":
        return "USD-LIBOR-3M"
    if c == "GBP":
        return "GBP-LIBOR-3M"
    if c == "CHF":
        return "CHF-LIBOR-3M"
    if c == "JPY":
        return "JPY-LIBOR-3M"
    return "EUR-EURIBOR-3M"


def _price_irs_t0_from_flow_amounts(
    legs: Mapping[str, np.ndarray],
    p_disc: Callable[[float], float],
) -> float | None:
    fixed_pay = np.asarray(legs.get("fixed_pay_time", []), dtype=float)
    fixed_amount = np.asarray(legs.get("fixed_amount", []), dtype=float)
    float_pay = np.asarray(legs.get("float_pay_time", []), dtype=float)
    float_amount = np.asarray(legs.get("float_amount", []), dtype=float)
    if fixed_pay.size != fixed_amount.size or float_pay.size != float_amount.size:
        return None
    if fixed_pay.size == 0 and float_pay.size == 0:
        return None
    pv = 0.0
    if fixed_pay.size:
        pv += float(np.sum(fixed_amount * np.fromiter((float(p_disc(float(t))) for t in fixed_pay), dtype=float, count=fixed_pay.size)))
    if float_pay.size:
        pv += float(np.sum(float_amount * np.fromiter((float(p_disc(float(t))) for t in float_pay), dtype=float, count=float_pay.size)))
    return pv


def _load_ore_t0_npv_for_reporting_ccy(
    snapshot: XVASnapshot,
    *,
    trade_id: str,
    report_ccy: str,
) -> float | None:
    ore_path_txt = getattr(snapshot.config.source_meta, "path", "") or ""
    if not ore_path_txt:
        return None
    ore_path = Path(ore_path_txt).resolve()
    if ore_path.suffix.lower() != ".xml" or not ore_path.exists():
        return None
    npv_csv = (ore_path.parent.parent / snapshot.config.params.get("outputPath", "Output") / "npv.csv").resolve()
    if not npv_csv.exists():
        return None
    report = str(report_ccy).strip().upper()
    try:
        with npv_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            trade_key = "TradeId" if reader.fieldnames and "TradeId" in reader.fieldnames else "#TradeId"
            for row in reader:
                if (row.get(trade_key) or "").strip() != trade_id:
                    continue
                npv_ccy = (row.get("NpvCurrency") or row.get("NPVCurrency") or "").strip().upper()
                base_ccy = (row.get("BaseCurrency") or "").strip().upper()
                if report and base_ccy == report:
                    value = (row.get("NPV(Base)") or row.get("NPV Base") or "").strip()
                    if value:
                        return float(value)
                if report and npv_ccy == report:
                    value = (row.get("NPV") or row.get("npv") or "").strip()
                    if value:
                        return float(value)
                value = (row.get("NPV(Base)") or row.get("NPV Base") or row.get("NPV") or row.get("npv") or "").strip()
                return float(value) if value else None
    except Exception:
        return None
    return None


def _counterparty_for_netting(snapshot: XVASnapshot, netting_set: str) -> str:
    for t in snapshot.portfolio.trades:
        if t.netting_set == netting_set:
            return t.counterparty
    return netting_set


def normalize_ore_closeout_paths(
    raw_closeout_npv_paths: np.ndarray,
    valuation_date_numeraire_paths: np.ndarray,
) -> np.ndarray:
    """Normalize closeout-date marks by ORE's valuation-date numeraire."""
    raw = np.asarray(raw_closeout_npv_paths, dtype=float)
    numeraire = np.asarray(valuation_date_numeraire_paths, dtype=float)
    if raw.ndim != 2 or numeraire.shape != raw.shape:
        raise ValueError("closeout NPVs and valuation-date numeraires must share (dates, paths) shape")
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(numeraire)):
        raise ValueError("closeout NPVs and numeraires must be finite")
    if np.any(numeraire <= 0.0):
        raise ValueError("valuation-date numeraires must be positive")
    return raw / numeraire


def marginal_allocate_trade_exposure_profiles(
    netting_path_values: np.ndarray,
    collateral_balance_paths: np.ndarray,
    trade_default_npv_paths: Mapping[str, np.ndarray],
    marginal_allocation_limit: float,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Apply ORE's pathwise Marginal allocation and average EPE/ENE by date.

    ORE allocates the collateral-adjusted netting exposure using default-date
    trade NPVs. A zero collateral balance uses trade NPV directly; a netting
    value within the configured limit splits exposure equally by trade count.
    The returned arrays are (allocated EPE, allocated ENE), each indexed by
    observation date.
    """
    netting = np.asarray(netting_path_values, dtype=float)
    collateral = np.asarray(collateral_balance_paths, dtype=float)
    limit = float(marginal_allocation_limit)
    if netting.ndim != 2 or collateral.shape != netting.shape:
        raise ValueError("netting and collateral paths must share (dates, paths) shape")
    if not np.isfinite(limit) or limit <= 0.0:
        raise ValueError("marginal allocation limit must be finite and positive")
    if not trade_default_npv_paths:
        raise ValueError("marginal allocation requires at least one trade")
    trades = {
        str(trade_id): np.asarray(values, dtype=float)
        for trade_id, values in trade_default_npv_paths.items()
    }
    if any(values.shape != netting.shape for values in trades.values()):
        raise ValueError("trade default NPV paths must match netting path shape")
    if not np.all(np.isfinite(netting)) or not np.all(np.isfinite(collateral)):
        raise ValueError("netting and collateral paths must be finite")
    if any(not np.all(np.isfinite(values)) for values in trades.values()):
        raise ValueError("trade default NPV paths must be finite")

    exposure = netting - collateral
    zero_balance = collateral == 0.0
    small_netting = np.abs(netting) <= limit
    allocated: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    trade_count = len(trades)
    for trade_id, trade_npv in trades.items():
        amount = np.empty_like(netting)
        amount[zero_balance] = trade_npv[zero_balance]
        equal_split = ~zero_balance & small_netting
        amount[equal_split] = exposure[equal_split] / trade_count
        proportional = ~zero_balance & ~small_netting
        amount[proportional] = (
            exposure[proportional] * trade_npv[proportional] / netting[proportional]
        )
        epe_paths = np.where(exposure > 0.0, amount, 0.0)
        ene_paths = np.where(exposure > 0.0, 0.0, -amount)
        allocated[trade_id] = (
            np.mean(epe_paths, axis=1),
            np.mean(ene_paths, axis=1),
        )
    return allocated


def _netting_set_collateral_end_time(inputs: _PythonLgmInputs, netting_set: str) -> float | None:
    """Approximate ORE's ``min(portfolio maturity, grid end) + MPOR`` time."""
    payment_times: list[float] = []
    for spec in inputs.trade_specs:
        if str(spec.trade.netting_set) != str(netting_set):
            continue
        trade_payment_times: list[float] = []
        legs = spec.legs or {}
        for key in ("fixed_pay_time", "float_pay_time", "pay_time"):
            values = np.asarray(legs.get(key, []), dtype=float)
            trade_payment_times.extend(float(x) for x in values[np.isfinite(values)] if x >= 0.0)
        for rate_leg in legs.get("rate_legs", ()):
            values = np.asarray(rate_leg.get("pay_time", []), dtype=float)
            trade_payment_times.extend(float(x) for x in values[np.isfinite(values)] if x >= 0.0)
        sticky = spec.sticky_state or {}
        values = np.asarray(sticky.get("pay_time", []), dtype=float)
        trade_payment_times.extend(float(x) for x in values[np.isfinite(values)] if x >= 0.0)
        if trade_payment_times:
            payment_times.extend(trade_payment_times)
        else:
            product_maturity = getattr(spec.trade.product, "maturity_years", None)
            if product_maturity is not None and np.isfinite(float(product_maturity)):
                payment_times.append(max(float(product_maturity), 0.0))
    if not payment_times or not np.asarray(inputs.valuation_times).size:
        return None
    portfolio_maturity = min(max(payment_times), float(np.max(inputs.valuation_times)))
    return portfolio_maturity + max(float(inputs.mpor.mpor_years), 0.0)


def _zero_collateral_after_account_close(
    collateral_paths: np.ndarray, observation_times: Sequence[float], end_time: float | None
) -> np.ndarray:
    """ORE closes the CSA account one day after portfolio maturity plus MPOR."""
    result = np.asarray(collateral_paths, dtype=float).copy()
    if end_time is None:
        return result
    times = np.asarray(observation_times, dtype=float)
    if result.ndim < 2 or result.shape[0] != times.size:
        raise ValueError("collateral paths and observation times must share their date axis")
    close_time = float(end_time) + 1.0 / 365.25
    result[times >= close_time - 1.0e-12, ...] = 0.0
    return result


def _estimate_vm_collateral_paths(
    snapshot: XVASnapshot,
    netting_set: str,
    valuation_paths: np.ndarray,
    *,
    inputs: _PythonLgmInputs | None = None,
    shared_fx_sim: _SharedFxSimulation | None = None,
    converter: Callable[..., np.ndarray] | None = None,
) -> np.ndarray:
    ns_cfg = snapshot.netting.netting_sets.get(netting_set)
    if ns_cfg is None or not bool(ns_cfg.active_csa):
        return np.zeros_like(valuation_paths)

    report_ccy = str(snapshot.config.base_currency or "").upper()
    csa_ccy = str(ns_cfg.csa_currency or report_ccy).upper()
    paths_for_call = np.asarray(valuation_paths, dtype=float)
    if inputs is not None and converter is not None and csa_ccy and report_ccy and csa_ccy != report_ccy:
        paths_for_call = converter(
            paths_for_call,
            local_ccy=report_ccy,
            report_ccy=csa_ccy,
            inputs=inputs,
            shared_fx_sim=shared_fx_sim,
        )

    threshold_recv = float(ns_cfg.threshold_receive or 0.0)
    threshold_pay = float(ns_cfg.threshold_pay or 0.0)
    mta_recv = max(float(ns_cfg.mta_receive or 0.0), 0.0)
    mta_pay = max(float(ns_cfg.mta_pay or 0.0), 0.0)

    vm_balance = 0.0
    balance_ccy = csa_ccy
    collateral = None
    for balance in snapshot.collateral.balances:
        if balance.netting_set_id == netting_set:
            vm_balance = float(balance.variation_margin)
            balance_ccy = str(balance.currency or csa_ccy).upper()
            if inputs is not None and converter is not None and balance_ccy and csa_ccy and balance_ccy != csa_ccy:
                collateral = converter(
                    np.full_like(paths_for_call, vm_balance, dtype=float),
                    local_ccy=balance_ccy,
                    report_ccy=csa_ccy,
                    inputs=inputs,
                    shared_fx_sim=shared_fx_sim,
                )
            break
    if collateral is None:
        collateral = np.full_like(paths_for_call, vm_balance, dtype=float)

    collateral = np.where(paths_for_call > (threshold_recv + mta_recv), paths_for_call - threshold_recv, collateral)
    collateral = np.where(paths_for_call < -(threshold_pay + mta_pay), paths_for_call + threshold_pay, collateral)
    # ORE does not issue a margin call at the valuation instant. Its t0
    # exposure uses only the collateral balance already present; the first
    # threshold-driven VM transfer applies on a later margin date.
    initial_vm = np.full_like(paths_for_call, vm_balance, dtype=float)
    if inputs is not None and converter is not None and balance_ccy and csa_ccy and balance_ccy != csa_ccy:
        initial_vm = converter(
            initial_vm,
            local_ccy=balance_ccy,
            report_ccy=csa_ccy,
            inputs=inputs,
            shared_fx_sim=shared_fx_sim,
        )
    if collateral.ndim >= 2 and collateral.shape[0] and initial_vm.shape[0]:
        collateral[0, :] = initial_vm[0, :]
    if inputs is not None and converter is not None and csa_ccy and report_ccy and csa_ccy != report_ccy:
        result = converter(
            collateral,
            local_ccy=csa_ccy,
            report_ccy=report_ccy,
            inputs=inputs,
            shared_fx_sim=shared_fx_sim,
        )
        initial_report = converter(
            initial_vm,
            local_ccy=csa_ccy,
            report_ccy=report_ccy,
            inputs=inputs,
            shared_fx_sim=shared_fx_sim,
        )
        if result.ndim >= 2 and result.shape[0] and initial_report.shape[0]:
            result[0, :] = initial_report[0, :]
        return _zero_collateral_after_account_close(
            result,
            inputs.observation_times,
            _netting_set_collateral_end_time(inputs, netting_set),
        ) if inputs is not None else result
    if inputs is not None:
        return _zero_collateral_after_account_close(
            collateral,
            inputs.observation_times,
            _netting_set_collateral_end_time(inputs, netting_set),
        )
    return collateral


def _own_name_from_runtime(snapshot: XVASnapshot) -> str:
    runtime = snapshot.config.runtime
    if runtime is None:
        return "BANK"
    xva = runtime.xva_analytic
    if xva.dva_name:
        return str(xva.dva_name)
    if runtime.counterparties.ids:
        return str(runtime.counterparties.ids[0])
    return "BANK"


def _effective_funding_spreads(snapshot: XVASnapshot, inputs: _PythonLgmInputs, own_name: str) -> Tuple[float, float]:
    own = own_name.upper()
    runtime = snapshot.config.runtime
    ccy = snapshot.config.base_currency.upper()
    borrow_curve = runtime.xva_analytic.fva_borrowing_curve if runtime is not None else None
    lend_curve = runtime.xva_analytic.fva_lending_curve if runtime is not None else None

    # Prefer explicit market funding spread quotes if present.
    m_borrow = _market_yield_spread(snapshot, ccy, str(borrow_curve) if borrow_curve else None)
    m_lend = _market_yield_spread(snapshot, ccy, str(lend_curve) if lend_curve else None)
    if m_borrow is not None or m_lend is not None:
        b = float(m_borrow if m_borrow is not None else 0.0)
        l = float(m_lend if m_lend is not None else 0.0)
        return b, l

    hz = inputs.hazard_rates.get(own)
    rec = float(inputs.recovery_rates.get(own, 0.4))
    hazard_avg = float(np.mean(hz)) if hz is not None and hz.size > 0 else 0.015
    # Approximate own funding spread from credit intensity and LGD.
    borrow = max(0.0005, hazard_avg * max(1.0 - rec, 0.05))
    # Lending benefit usually lower magnitude than borrowing cost in fallback mode.
    lend = 0.5 * borrow

    if runtime is not None:
        xva = runtime.xva_analytic
        # If dedicated funding curve handles are configured, widen spreads modestly.
        # The 1.5× scalar is a conservative liability-side funding premium:
        # own-name CDS spread alone understates the all-in funding cost because
        # it excludes bid/offer and liquidity components.
        if xva.fva_borrowing_curve:
            borrow *= 1.5
        if xva.fva_lending_curve:
            lend *= 1.5
    return borrow, lend


def _market_yield_spread(snapshot: XVASnapshot, ccy: str, curve_name: str | None) -> float | None:
    if not curve_name:
        return None
    target = f"ZERO/YIELD_SPREAD/{ccy}/{curve_name.upper()}/"
    vals: List[float] = []
    for q in snapshot.market.raw_quotes:
        k = str(q.key).upper()
        if k.startswith(target):
            try:
                vals.append(float(q.value))
            except Exception:
                pass
    if not vals:
        return None
    return float(np.mean(vals))


def _curve_family_from_source_column(source_column: str) -> str:
    txt = str(source_column).strip().upper()
    if not txt:
        return ""
    for tenor in ("ON", "O/N", "1D", "1W", "1M", "3M", "6M", "12M"):
        if txt.endswith(f"-{tenor}") or txt.endswith(tenor):
            return tenor
    if any(tag in txt for tag in ("EONIA", "FEDFUNDS", "SONIA", "TOIS", "TONAR")):
        return "1D"
    return ""


def _zero_rate_from_curve(curve: Callable[[float], float], t: float) -> float:
    tt = max(float(t), 1.0e-8)
    return float(-np.log(max(float(curve(tt)), 1.0e-18)) / tt)


def _build_zero_rate_shocked_curve(
    base_curve: Callable[[float], float],
    node_times: Sequence[float],
    node_shifts: Sequence[float],
) -> Callable[[float], float]:
    return lgm_market._build_zero_rate_shocked_curve(base_curve, node_times, node_shifts)


def _apply_curve_node_shocks(
    snapshot: XVASnapshot,
    discount_curves: Dict[str, Callable[[float], float]],
    forward_curves: Dict[str, Callable[[float], float]],
    forward_curves_by_tenor: Dict[str, Dict[str, Callable[[float], float]]],
    forward_curves_by_name: Dict[str, Callable[[float], float]],
    xva_discount_curve: Optional[Callable[[float], float]],
) -> Tuple[
    Dict[str, Callable[[float], float]],
    Dict[str, Callable[[float], float]],
    Dict[str, Dict[str, Callable[[float], float]]],
    Dict[str, Callable[[float], float]],
    Optional[Callable[[float], float]],
]:
    return lgm_market._apply_curve_node_shocks(
        snapshot,
        discount_curves,
        forward_curves,
        forward_curves_by_tenor,
        forward_curves_by_name,
        xva_discount_curve,
    )


def _quote_matches_discount_curve(
    key: str,
    ccy: str,
    source_column: str,
    fallback_family: str = "",
) -> bool:
    parts = str(key).strip().upper().split("/")
    if len(parts) < 3 or parts[2] != ccy.upper():
        return False
    family = _curve_family_from_source_column(source_column)
    if not family:
        family = str(fallback_family).strip().upper()
    if parts[0] == "ZERO" and parts[1] == "RATE":
        if len(parts) == 4:
            return True
        if len(parts) >= 6:
            return parts[3] == family or family in {"", "1D", "ON", "O/N"}
        return False
    if parts[0] == "MM" and parts[1] == "RATE":
        return True
    if parts[0] == "IR_SWAP" and parts[1] == "RATE":
        index_tenor = parts[4] if len(parts) > 5 else ""
        if family in ("", "1D", "ON", "O/N"):
            return index_tenor in ("1D", "ON", "O/N")
        return index_tenor == family
    if parts[0] == "FRA" and parts[1] == "RATE":
        return family not in ("", "1D", "ON", "O/N") and len(parts) > 4 and parts[-1] == family
    return False


def _quote_matches_forward_curve(key: str, ccy: str, tenor: str, index_name: str = "") -> bool:
    parts = str(key).strip().upper().split("/")
    if len(parts) < 3 or parts[2] != ccy.upper():
        return False
    family = _normalize_forward_tenor_family(tenor)
    exact_index = _normalize_curve_lookup_key(index_name)
    if _is_bma_sifma_index(exact_index):
        return False
    if parts[0] == "ZERO" and parts[1] == "RATE":
        if exact_index:
            return len(parts) >= 6 and _index_name_matches_quote_token(parts[3], exact_index, ccy)
        if family == "1D":
            return True
        if len(parts) == 4:
            return False
        if len(parts) >= 6:
            return _normalize_forward_tenor_family(parts[3]) == family
        return False
    if parts[0] == "MM" and parts[1] == "RATE":
        if exact_index:
            return len(parts) >= 6 and _index_name_matches_quote_token(parts[3], exact_index, ccy)
        return True
    if parts[0] == "IR_SWAP" and parts[1] == "RATE":
        if exact_index:
            return len(parts) > 5 and _index_name_matches_quote_token(parts[3], exact_index, ccy)
        return len(parts) > 5 and _normalize_forward_tenor_family(parts[4]) == family
    if parts[0] == "FRA" and parts[1] == "RATE":
        if exact_index:
            return len(parts) > 4 and _index_name_matches_quote_token(parts[3], exact_index, ccy)
        return len(parts) > 4 and _normalize_forward_tenor_family(parts[-1]) == family
    return False


def _parse_ore_tenor_to_years(tenor: str) -> float:
    txt = str(tenor).strip().upper()
    match = re.match(r"^(\d+)([YMWD])$", txt)
    if match is None:
        return 0.0
    value = float(match.group(1))
    unit = match.group(2)
    if unit == "Y":
        return value
    if unit == "M":
        return value / 12.0
    if unit == "W":
        return value / 52.0
    return value / 365.0


def classify_portfolio_support(
    snapshot: XVASnapshot,
    *,
    fallback_to_swig: bool = False,
) -> Dict[str, Any]:
    """Public preflight helper for native-vs-SWIG support classification."""
    return PythonLgmAdapter(fallback_to_swig=fallback_to_swig).classify_portfolio_support(snapshot)
