"""Reusable IRS/XVA helpers for LGM notebook examples.

This module is the main adapter between ORE artefacts and the lightweight Python
pricing routines in this directory.  Its responsibilities are deliberately practical:

- read ORE-style XML / CSV inputs such as portfolio, curves, flows and simulation cfg
- reconstruct coupon schedules / leg arrays in a compact NumPy-friendly form
- price swaps pathwise with the same sign and leg conventions used by ORE exports
- derive exposure and default inputs that can be compared against ORE profile output

Most comments below explain those conventions, especially where the code is making a
small modelling approximation so that ORE inputs can still be reused.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

import csv
import math
from datetime import date, datetime, timedelta
import re
import weakref
import xml.etree.ElementTree as ET
import numpy as np

try:  # QuantLib is available in the main runtime and test environment.
    import QuantLib as ql
except Exception:  # pragma: no cover - keep a fallback for lightweight tooling.
    ql = None


_TIME_YEAR_BASIS = 365.25
_ARRAY_CACHE_MAX_ITEMS = 256
_SCHEDULE_ALIGNMENT_TOLERANCE_DAYS = 7
_PORTFOLIO_TRADE_LOOKUP_CACHE: dict[int, tuple[ET.Element, dict[str, ET.Element]]] = {}
_SWAP_LEG_CACHE: dict[int, tuple[ET.Element, dict[tuple[str, str, str], Dict[str, np.ndarray]]]] = {}
_CURVE_VALUES_CACHE: dict[tuple[int, tuple[tuple[int, ...], bytes]], tuple[weakref.ReferenceType[object], np.ndarray]] = {}
_PORTFOLIO_AGGREGATION_CACHE: dict[tuple[object, ...], Dict[str, Dict[str, np.ndarray] | np.ndarray]] = {}


def _array_cache_key(arr: np.ndarray) -> tuple[tuple[int, ...], bytes]:
    arr64 = np.ascontiguousarray(np.asarray(arr, dtype=float))
    return arr64.shape, arr64.tobytes()


def _cache_array_value(
    cache: dict[tuple[tuple[int, ...], bytes], np.ndarray],
    arr: np.ndarray,
    value_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    key = _array_cache_key(arr)
    cached = cache.get(key)
    if cached is not None:
        return cached
    out = np.asarray(value_fn(np.asarray(arr, dtype=float)), dtype=float)
    if len(cache) >= _ARRAY_CACHE_MAX_ITEMS:
        cache.pop(next(iter(cache)))
    cache[key] = out
    return out


def _days_in_year(year: int) -> int:
    return 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365


@lru_cache(maxsize=65536)
def _year_fraction_actual_actual(start: date, end: date) -> float:
    if end == start:
        return 0.0
    sign = 1.0
    if end < start:
        start, end = end, start
        sign = -1.0

    total = 0.0
    cur = start
    while cur.year < end.year:
        year_end = date(cur.year + 1, 1, 1)
        total += (year_end - cur).days / _days_in_year(cur.year)
        cur = year_end
    total += (end - cur).days / _days_in_year(cur.year)
    return sign * total


def _time_from_dates(start: date, end: date, day_counter: str) -> float:
    return _time_from_dates_cached(start, end, (day_counter or "A365F").strip().upper())


@lru_cache(maxsize=65536)
def _time_from_dates_cached(start: date, end: date, dc: str) -> float:
    if dc in ("A360", "ACT/360", "ACTUAL/360", "ACTUAL360"):
        return (end - start).days / 360.0
    if dc in ("A365F", "A365", "ACT/365(FIXED)", "ACTUAL/365(FIXED)", "ACTUAL365FIXED"):
        return (end - start).days / 365.0
    if dc in (
        "AAISDA",
        "ACTUALACTUAL(ISDA)",
        "ACT/ACT(ISDA)",
        "ACTUALACTUALISDA",
        "ACT/ACT",
        "ACTUAL/ACTUAL",
        "ACTUALACTUAL",
        "ACT",
    ):
        return _year_fraction_actual_actual(start, end)
    if dc in ("30/360", "30E/360", "30E/360E", "30E/360.ISDA", "30E/360 ICMA", "30E/360.ICMA"):
        d1 = min(start.day, 30)
        d2 = min(end.day, 30) if d1 == 30 else end.day
        if dc in ("30E/360", "30E/360E", "30E/360.ISDA", "30E/360 ICMA", "30E/360.ICMA"):
            return ((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)) / 360.0
        return ((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)) / 360.0
    return _year_fraction_actual_actual(start, end)


def _infer_index_day_counter(index_name: str, fallback: str = "A365F") -> str:
    name = (index_name or "").strip().upper()
    if "SOFR" in name:
        return "ACT/ACT"
    if "FEDFUNDS" in name or "FED FUNDS" in name or "FED-FUNDS" in name:
        return "A360"
    if "USD-LIBOR" in name or "EUR-EURIBOR" in name or "EONIA" in name or "ESTR" in name or "ESTER" in name:
        return "A360"
    if "GBP-LIBOR" in name or "SONIA" in name or "CAD-CDOR" in name or "CAD-CORRA" in name:
        return "A365"
    return fallback


def _default_ibor_fixing_days(index_name: str) -> int:
    """Return the standard fixing lag for the supported IBOR index families.

    ORE/QuantLib's GBPLibor index fixes on its value date (zero fixing days),
    while EURIBOR and USD LIBOR use two business days. Portfolio XML can
    override this through FloatingLegData/FixingDays.
    """
    name = (index_name or "").strip().upper()
    if name.startswith("GBP-LIBOR-"):
        return 0
    if name.startswith("EUR-EURIBOR-") or name.startswith("USD-LIBOR-"):
        return 2
    return 2


def _normalize_curve_name(text: str) -> str:
    token = re.sub(r"\s+", "", str(text or "").strip().upper())
    token = token.replace("O/N", "ON")
    token = token.replace("ESTER", "ESTR")
    return token


def _apply_amortization_rule(current: float, initial: float, amort_type: str, value: float) -> float:
    kind = (amort_type or "").strip().upper()
    if kind in {"RELATIVETOPREVIOUSNOTIONAL", "RELATIVETOPREVIOUS"}:
        return current * (1.0 - value)
    if kind in {"RELATIVETOINITIALNOTIONAL", "RELATIVETOINITIAL"}:
        return initial * (1.0 - value)
    if kind in {"FIXEDAMOUNT", "ABSOLUTE"}:
        return current - value
    raise ValueError(f"unsupported amortization type '{amort_type}'")


def expand_leg_notionals(
    leg: ET.Element,
    start_dates: Sequence[date],
    end_dates: Sequence[date],
) -> np.ndarray:
    """Expand ORE leg notionals to one value per accrual period.

    Supports:
    - one `<Notional>` per coupon period
    - a single initial `<Notional>` plus `<Amortizations>`
    - dated `<Notional>` nodes where later notionals carry `StartDate` / `startDate`
    - piecewise per-period notionals on the same boundary pattern as spreads / gearings
    """
    n_periods = len(start_dates)
    if n_periods == 0:
        return np.asarray([], dtype=float)
    notional_nodes = [
        node
        for node in leg.findall("./Notionals/Notional")
        if (node.text or "").strip()
    ]
    if not notional_nodes:
        return np.zeros(n_periods, dtype=float)

    base_notionals, reset_mask = _expand_notional_nodes(notional_nodes, start_dates, default_value=0.0)
    amort_nodes = list(leg.findall("./Amortizations/AmortizationData"))
    if not amort_nodes:
        return base_notionals

    schedule_starts = list(start_dates)
    schedule_ends = list(end_dates)
    events_by_index: dict[int, list[tuple[date, str, float, bool]]] = {}
    initial = float(base_notionals[0])
    for node in amort_nodes:
        amort_type = (node.findtext("./Type") or "FixedAmount").strip()
        value = float((node.findtext("./Value") or "0").strip() or 0.0)
        allow_underflow = (node.findtext("./Underflow") or "false").strip().lower() == "true"
        for event_date in _amortization_event_dates(node, schedule_starts[0], schedule_ends[-1]):
            target_idx = _align_event_date_to_period_index(event_date, schedule_starts)
            if target_idx is None:
                continue
            events_by_index.setdefault(target_idx, []).append((event_date, amort_type, value, allow_underflow))

    notionals = np.empty(n_periods, dtype=float)
    current = initial
    for i, _ in enumerate(zip(start_dates, end_dates)):
        if i > 0 and reset_mask[i]:
            current = float(base_notionals[i])
        for _, amort_type, value, allow_underflow in sorted(events_by_index.get(i, []), key=lambda item: item[0]):
            current = _apply_amortization_rule(current, initial, amort_type, value)
            if not allow_underflow:
                current = max(current, 0.0)
        notionals[i] = current
    return notionals


def _expand_notional_nodes(
    nodes: Sequence[ET.Element],
    period_starts: Sequence[date],
    default_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    parsed: list[tuple[int, date | None, float]] = []
    for order, node in enumerate(nodes):
        text = (node.text or "").strip()
        if not text:
            continue
        parsed.append((order, _optional_start_date(node), float(text)))
    if not parsed:
        n = len(period_starts)
        return np.full(n, float(default_value), dtype=float), np.zeros(n, dtype=bool)
    if len(parsed) == len(period_starts) and all(start is None for _, start, _ in parsed):
        return (
            np.asarray([value for _, _, value in parsed], dtype=float),
            np.zeros(len(period_starts), dtype=bool),
        )
    if len(parsed) > 1 and all(start is None for _, start, _ in parsed):
        raise ValueError(
            f"expected one notional, one per coupon, or dated notionals; got {len(parsed)} undated nodes"
        )

    out = np.empty(len(period_starts), dtype=float)
    reset = np.zeros(len(period_starts), dtype=bool)
    undated = [value for _, start, value in parsed if start is None]
    current = float(undated[0]) if undated else float(default_value)
    reset_values: dict[int, float] = {}
    dated = sorted(
        ((start, order, value) for order, start, value in parsed if start is not None),
        key=lambda item: (item[0], item[1]),
    )
    for start, _, value in dated:
        target_idx = _align_event_date_to_period_index(start, period_starts)
        if target_idx is None:
            continue
        reset_values[target_idx] = float(value)
    for i, _ in enumerate(period_starts):
        if i in reset_values:
            current = reset_values[i]
            reset[i] = True
        out[i] = current
    return out, reset


def _align_event_date_to_period_index(
    event_date: date,
    period_starts: Sequence[date],
    tolerance_days: int = _SCHEDULE_ALIGNMENT_TOLERANCE_DAYS,
) -> int | None:
    if len(period_starts) == 0:
        return None
    starts = list(period_starts)
    best_idx = min(range(len(starts)), key=lambda idx: abs((starts[idx] - event_date).days))
    best_diff = abs((starts[best_idx] - event_date).days)
    if best_diff <= max(int(tolerance_days), 0):
        return best_idx
    for idx, sched_start in enumerate(starts):
        if sched_start >= event_date:
            return idx
    return None


def _portfolio_trade_lookup(portfolio_root: ET.Element) -> dict[str, ET.Element]:
    key = id(portfolio_root)
    cached = _PORTFOLIO_TRADE_LOOKUP_CACHE.get(key)
    if cached is not None and cached[0] is portfolio_root:
        return cached[1]
    lookup: dict[str, ET.Element] = {}
    for trade in portfolio_root.findall("./Trade"):
        trade_id = (trade.attrib.get("id", "") or "").strip()
        if trade_id:
            lookup[trade_id] = trade
    _PORTFOLIO_TRADE_LOOKUP_CACHE[key] = (portfolio_root, lookup)
    return lookup


def _portfolio_swap_leg_cache(
    portfolio_root: ET.Element,
) -> dict[tuple[str, str, str], Dict[str, np.ndarray]]:
    key = id(portfolio_root)
    cached = _SWAP_LEG_CACHE.get(key)
    if cached is not None:
        cached_root, lookup = cached
        if cached_root is portfolio_root:
            return lookup
    lookup: dict[tuple[str, str, str], Dict[str, np.ndarray]] = {}
    _SWAP_LEG_CACHE[key] = (portfolio_root, lookup)
    return lookup


def _optional_start_date(node: ET.Element) -> date | None:
    txt = (
        node.findtext("./StartDate")
        or node.attrib.get("startDate")
        or node.attrib.get("StartDate")
        or node.attrib.get("startdate")
        or ""
    ).strip()
    if not txt:
        return None
    return _parse_yyyymmdd(txt)


def _optional_date_text(node: ET.Element) -> date | None:
    txt = (node.text or "").strip()
    if not txt:
        return None
    return _parse_yyyymmdd(txt)


def _optional_int_text(text: str | None, default: int = 0) -> int:
    txt = (text or "").strip()
    if not txt:
        return default
    return int(float(txt))


def interpolate_linear_flat(
    x: np.ndarray | Sequence[float] | float,
    xp: np.ndarray | Sequence[float],
    fp: np.ndarray | Sequence[float],
) -> np.ndarray | float:
    """Linear interpolation with flat extrapolation using searchsorted.

    Unlike ``np.interp`` this is explicit about vectorisation and is reused across
    the native XVA path so interpolation behavior stays consistent.
    """
    xp_arr = np.asarray(xp, dtype=float)
    fp_arr = np.asarray(fp, dtype=float)
    if xp_arr.ndim != 1 or fp_arr.ndim != 1 or xp_arr.size != fp_arr.size:
        raise ValueError("xp and fp must be one-dimensional with matching size")
    if xp_arr.size == 0:
        raise ValueError("xp must not be empty")
    if np.any(np.diff(xp_arr) <= 0.0):
        raise ValueError("xp must be strictly increasing")

    x_arr = np.asarray(x, dtype=float)
    scalar = x_arr.ndim == 0
    flat = np.atleast_1d(x_arr).astype(float, copy=False)
    out = np.empty_like(flat, dtype=float)

    left = flat <= xp_arr[0]
    right = flat >= xp_arr[-1]
    mid = ~(left | right)
    out[left] = fp_arr[0]
    out[right] = fp_arr[-1]
    if np.any(mid):
        xm = flat[mid]
        idx = np.searchsorted(xp_arr, xm, side="right")
        idx = np.clip(idx, 1, xp_arr.size - 1)
        x0 = xp_arr[idx - 1]
        x1 = xp_arr[idx]
        y0 = fp_arr[idx - 1]
        y1 = fp_arr[idx]
        w = (xm - x0) / np.maximum(x1 - x0, 1.0e-12)
        out[mid] = y0 + w * (y1 - y0)
    if scalar:
        return float(out[0])
    return out.reshape(x_arr.shape)


def curve_values(
    curve: Callable[[float], float],
    times: np.ndarray | Sequence[float] | float,
) -> np.ndarray | float:
    values_fn = getattr(curve, "values", None)
    if callable(values_fn):
        return values_fn(times)
    t_arr = np.asarray(times, dtype=float)
    if t_arr.ndim == 0:
        return float(curve(float(t_arr)))
    flat = t_arr.reshape(-1)
    try:
        curve_ref = weakref.ref(curve)
    except TypeError:
        out = np.fromiter((float(curve(float(t))) for t in flat), dtype=float, count=flat.size)
        return out.reshape(t_arr.shape)
    key = (id(curve), _array_cache_key(flat))
    cached = _CURVE_VALUES_CACHE.get(key)
    if cached is not None:
        cached_ref, cached_out = cached
        if cached_ref() is curve:
            return cached_out.reshape(t_arr.shape)
    out = np.fromiter((float(curve(float(t))) for t in flat), dtype=float, count=flat.size)
    if len(_CURVE_VALUES_CACHE) >= _ARRAY_CACHE_MAX_ITEMS:
        _CURVE_VALUES_CACHE.pop(next(iter(_CURVE_VALUES_CACHE)))
    _CURVE_VALUES_CACHE[key] = (curve_ref, out)
    return out.reshape(t_arr.shape)


class _ZeroRateDiscountCurve:
    def __init__(self, times: np.ndarray, rates: np.ndarray, compounding: str) -> None:
        self.times = np.asarray(times, dtype=float)
        self.rates = np.asarray(rates, dtype=float)
        self.compounding = compounding
        self._cache: dict[float, float] = {}
        self._vector_cache: dict[tuple[tuple[int, ...], bytes], np.ndarray] = {}

    def _zero_rates(self, t: np.ndarray | Sequence[float] | float) -> np.ndarray | float:
        return interpolate_linear_flat(t, self.times, self.rates)

    def values(self, t: np.ndarray | Sequence[float] | float) -> np.ndarray | float:
        t_arr = np.asarray(t, dtype=float)
        if t_arr.ndim > 0:
            return _cache_array_value(self._vector_cache, t_arr, self._values_uncached)
        return float(np.asarray(self._values_uncached(t_arr), dtype=float))

    def _values_uncached(self, t_arr: np.ndarray) -> np.ndarray:
        zero = np.asarray(self._zero_rates(t_arr), dtype=float)
        if self.compounding == "continuous":
            out = np.exp(-zero * t_arr)
        elif self.compounding == "simple":
            out = 1.0 / (1.0 + zero * t_arr)
        else:  # pragma: no cover
            raise ValueError("compounding must be either 'continuous' or 'simple'")
        return np.asarray(out, dtype=float)

    def __call__(self, t: float) -> float:
        key = float(t)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        out = float(self.values(key))
        self._cache[key] = out
        return out


class _DiscountFactorCurve:
    def __init__(self, times: np.ndarray, dfs: np.ndarray) -> None:
        self.times = np.asarray(times, dtype=float)
        self.dfs = np.asarray(dfs, dtype=float)
        self.log_dfs = np.log(self.dfs)
        self.left_slope = (self.log_dfs[1] - self.log_dfs[0]) / max(self.times[1] - self.times[0], 1.0e-12)
        self.right_slope = (self.log_dfs[-1] - self.log_dfs[-2]) / max(self.times[-1] - self.times[-2], 1.0e-12)
        self._cache: dict[float, float] = {}
        self._vector_cache: dict[tuple[tuple[int, ...], bytes], np.ndarray] = {}

    def values(self, t: np.ndarray | Sequence[float] | float) -> np.ndarray | float:
        t_arr = np.asarray(t, dtype=float)
        if t_arr.ndim > 0:
            return _cache_array_value(self._vector_cache, t_arr, self._values_uncached)
        return float(np.asarray(self._values_uncached(t_arr), dtype=float))

    def _values_uncached(self, t_arr: np.ndarray) -> np.ndarray:
        scalar = t_arr.ndim == 0
        flat = np.atleast_1d(t_arr).astype(float, copy=False)
        out = np.empty_like(flat, dtype=float)
        left = flat <= self.times[0]
        right = flat >= self.times[-1]
        mid = ~(left | right)
        if np.any(left):
            vals = flat[left]
            left_out = np.exp(self.log_dfs[0] + (vals - self.times[0]) * self.left_slope)
            left_out = np.where(vals <= 1.0e-14, 1.0, left_out)
            out[left] = left_out
        if np.any(right):
            vals = flat[right]
            out[right] = np.exp(self.log_dfs[-1] + (vals - self.times[-1]) * self.right_slope)
        if np.any(mid):
            out[mid] = np.exp(interpolate_linear_flat(flat[mid], self.times, self.log_dfs))
        return out[0] if scalar else out.reshape(t_arr.shape)

    def __call__(self, t: float) -> float:
        key = float(t)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        out = float(self.values(key))
        self._cache[key] = out
        return out


def interpolate_path_grid(
    sim_times: np.ndarray,
    path_values: np.ndarray,
    query_times: np.ndarray | Sequence[float] | float,
) -> np.ndarray:
    """Interpolate a path grid [n_times, n_paths] to arbitrary query times."""
    t = np.asarray(sim_times, dtype=float)
    paths = np.asarray(path_values, dtype=float)
    if t.ndim != 1:
        raise ValueError("sim_times must be one-dimensional")
    if paths.ndim != 2 or paths.shape[0] != t.size:
        raise ValueError("path_values must be 2D with first dimension matching sim_times")
    q = np.asarray(query_times, dtype=float)
    flat_q = np.atleast_1d(q).astype(float, copy=False)
    out = np.empty((flat_q.size, paths.shape[1]), dtype=float)

    left = flat_q <= t[0]
    right = flat_q >= t[-1]
    mid = ~(left | right)
    out[left, :] = paths[0, :]
    out[right, :] = paths[-1, :]
    if np.any(mid):
        qm = flat_q[mid]
        idx = np.searchsorted(t, qm, side="right")
        idx = np.clip(idx, 1, t.size - 1)
        t0 = t[idx - 1]
        t1 = t[idx]
        w = ((qm - t0) / np.maximum(t1 - t0, 1.0e-12))[:, None]
        out[mid, :] = paths[idx - 1, :] + w * (paths[idx, :] - paths[idx - 1, :])
    if q.ndim == 0:
        return out[0:1, :]
    return out.reshape(q.shape + (paths.shape[1],))


def build_discount_curve_from_zero_rate_pairs(
    rate_pairs: Sequence[Tuple[float, float]],
    compounding: str = "continuous",
) -> Callable[[float], float]:
    """Build discount factor function p0(t) from (time, zero_rate) pairs.

    Uses linear interpolation in zero rates and flat extrapolation at both ends.
    """
    if len(rate_pairs) < 2:
        raise ValueError("rate_pairs must contain at least two (time, rate) points")

    arr = np.asarray(rate_pairs, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("rate_pairs must be a sequence of (time, rate) pairs")

    times = arr[:, 0]
    rates = arr[:, 1]

    if np.any(times < 0.0):
        raise ValueError("curve times must be non-negative")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("curve times must be strictly increasing")

    if compounding not in {"continuous", "simple"}:
        raise ValueError("compounding must be either 'continuous' or 'simple'")
    return _ZeroRateDiscountCurve(times, rates, compounding)


def build_discount_curve_from_discount_pairs(
    discount_pairs: Sequence[Tuple[float, float]],
) -> Callable[[float], float]:
    """Build discount function p0(t) from (time, discount_factor) pairs."""
    if len(discount_pairs) < 2:
        raise ValueError("discount_pairs must contain at least two points")

    arr = np.asarray(discount_pairs, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("discount_pairs must be a sequence of (time, discount) pairs")

    times = arr[:, 0]
    dfs = arr[:, 1]
    if np.any(times < 0.0):
        raise ValueError("discount curve times must be non-negative")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("discount curve times must be strictly increasing")
    if np.any(dfs <= 0.0):
        raise ValueError("discount factors must be strictly positive")
    return _DiscountFactorCurve(times, dfs)


def build_swap_schedules(trade_def: Dict) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build fixed and floating schedules from an ORE-like swap definition.

    This is a simplified helper for toy trades where the ORE trade definition is
    already normalised into year-fraction times.
    """
    maturity = float(trade_def["SwapData"]["End"])
    fixed_leg = trade_def["SwapData"]["LegData"][0]

    front_stub = float(fixed_leg.get("FrontStub", 0.0))
    if front_stub > 0.0:
        fixed_dates = np.concatenate((np.array([front_stub]), np.arange(front_stub + 0.5, maturity + 1e-12, 0.5)))
    else:
        fixed_dates = np.arange(0.5, maturity + 1e-12, 0.5)

    float_dates = np.arange(0.25, maturity + 1e-12, 0.25)
    return fixed_dates, float_dates, maturity


@lru_cache(maxsize=4096)
def _parse_yyyymmdd(s: str) -> date:
    txt = s.strip()
    if "-" in txt:
        return datetime.strptime(txt, "%Y-%m-%d").date()
    return datetime.strptime(txt, "%Y%m%d").date()


def _add_months(d: date, months: int) -> date:
    y = d.year + (d.month - 1 + months) // 12
    m = (d.month - 1 + months) % 12 + 1
    mdays = [31, 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    day = min(d.day, mdays[m - 1])
    return date(y, m, day)


def _amortization_event_dates(node: ET.Element, schedule_start: date, schedule_end: date) -> list[date]:
    start_txt = (
        node.findtext("./StartDate")
        or node.attrib.get("startDate")
        or node.attrib.get("StartDate")
        or node.attrib.get("startdate")
        or ""
    ).strip()
    start = _parse_yyyymmdd(start_txt) if start_txt else schedule_start
    end_txt = (node.findtext("./EndDate") or "").strip()
    end_limit = _parse_yyyymmdd(end_txt) if end_txt else schedule_end
    frequency_txt = (node.findtext("./Frequency") or "").strip()
    if not frequency_txt:
        return [start]
    try:
        amount, unit = _parse_tenor_value_unit(frequency_txt)
    except Exception:
        return [start]
    if amount <= 0:
        return [start]
    out: list[date] = []
    current = start
    limit = min(end_limit, schedule_end)
    while current <= limit:
        out.append(current)
        nxt = _shift_date_by_tenor(current, amount, unit)
        if nxt <= current:
            break
        current = nxt
    return out


def _easter_sunday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _is_target_holiday(d: date) -> bool:
    if d.weekday() >= 5:
        return True
    if (d.month, d.day) in ((1, 1), (5, 1), (12, 25), (12, 26)):
        return True
    es = _easter_sunday(d.year)
    if d == es - timedelta(days=2) or d == es + timedelta(days=1):
        return True
    return False


def _is_uk_holiday(d: date) -> bool:
    """UK settlement/exchange holidays used by QuantLib's UnitedKingdom calendar."""
    weekday = d.weekday()
    if weekday >= 5:
        return True
    # New Year's Day, moved to Monday when it falls on a weekend.
    if (d.month, d.day) == (1, 1) or (d.month, d.day) in ((1, 2), (1, 3)) and weekday == 0:
        return True
    easter = _easter_sunday(d.year)
    if d in (easter - timedelta(days=2), easter + timedelta(days=1)):
        return True
    # Early May bank holiday, including the VE Day substitutions.
    if d.month == 5 and ((d.day <= 7 and weekday == 0 and d.year != 1995 and d.year != 2020)
                         or (d.day == 8 and d.year in (1995, 2020, 2023))):
        return True
    # Spring bank holiday and Jubilee substitutions.
    if d.year not in (2002, 2012, 2022) and d.month == 5 and d.day >= 25 and weekday == 0:
        return True
    if (d.year, d.month, d.day) in {
        (2002, 6, 3), (2002, 6, 4), (2012, 6, 4), (2012, 6, 5),
        (2022, 6, 2), (2022, 6, 3),
        (2011, 4, 29), (2022, 9, 19),
    }:
        return True
    if d.month == 8 and d.day >= 25 and weekday == 0:
        return True
    # Christmas and Boxing Day, including their Monday/Tuesday substitutes.
    if (d.month, d.day) in ((12, 25), (12, 26)):
        return True
    if d.month == 12 and d.day in (27, 28) and weekday in (0, 1):
        return True
    return (d.year, d.month, d.day) == (1999, 12, 31)


def _observed_fixed_holiday(d: date, month: int, day: int) -> bool:
    actual = date(d.year, month, day)
    observed = actual
    if actual.weekday() == 5:
        observed = actual - timedelta(days=1)
    elif actual.weekday() == 6:
        observed = actual + timedelta(days=1)
    return d == observed


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    while d.weekday() != weekday:
        d += timedelta(days=1)
    return d + timedelta(days=7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        d = date(year, 12, 31)
    else:
        d = date(year, month + 1, 1) - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d


def _is_us_holiday(d: date) -> bool:
    if _observed_fixed_holiday(d, 1, 1):
        return True
    if d == _nth_weekday(d.year, 1, 0, 3):
        return True
    if d == _nth_weekday(d.year, 2, 0, 3):
        return True
    if d == _last_weekday(d.year, 5, 0):
        return True
    if _observed_fixed_holiday(d, 6, 19):
        return True
    if _observed_fixed_holiday(d, 7, 4):
        return True
    if d == _nth_weekday(d.year, 9, 0, 1):
        return True
    if d == _nth_weekday(d.year, 10, 0, 2):
        return True
    if _observed_fixed_holiday(d, 11, 11):
        return True
    if d == _nth_weekday(d.year, 11, 3, 4):
        return True
    if _observed_fixed_holiday(d, 12, 25):
        return True
    return False


def _calendar_tokens(calendar: str) -> list[str]:
    toks = [x.strip().upper() for x in (calendar or "TARGET").split(",") if x.strip()]
    return toks if toks else ["TARGET"]


def _is_business_day(d: date, calendar: str) -> bool:
    if d.weekday() >= 5:
        return False
    for c in _calendar_tokens(calendar):
        if c == "TARGET" and _is_target_holiday(d):
            return False
        if c in {"US", "USD", "USNY", "NYSE", "US-GOVERNMENTBOND"} and _is_us_holiday(d):
            return False
        if c in {"UK", "UNITEDKINGDOM", "LONDON", "LSE", "LONDON STOCK EXCHANGE", "GBP"} and _is_uk_holiday(d):
            return False
    return True


def _adjust_date(d: date, convention: str, calendar: str) -> date:
    c = (convention or "F").upper()
    if c in ("U", "UNADJUSTED"):
        return d
    if _is_business_day(d, calendar):
        return d
    if c in ("F", "FOLLOWING", "MF", "MODIFIEDFOLLOWING"):
        x = d
        while not _is_business_day(x, calendar):
            x += timedelta(days=1)
        if c in ("MF", "MODIFIEDFOLLOWING") and x.month != d.month:
            x = d
            while not _is_business_day(x, calendar):
                x -= timedelta(days=1)
        return x
    if c in ("P", "PRECEDING"):
        x = d
        while not _is_business_day(x, calendar):
            x -= timedelta(days=1)
        return x
    return d


def _advance_business_days(d: date, n: int, calendar: str) -> date:
    if n == 0:
        return d
    step = 1 if n > 0 else -1
    remaining = abs(n)
    x = d
    while remaining > 0:
        x += timedelta(days=step)
        if _is_business_day(x, calendar):
            remaining -= 1
    return x


def _average_overnight_coupon_fixing_date(
    start_date: date,
    end_date: date,
    *,
    calendar: str,
    fixing_days: int,
    rate_cutoff: int = 0,
) -> date:
    """Return a coupon-level fixing date for an averaged overnight period.

    The averaged overnight coupon becomes known only after the last relevant
    daily fixing in the period. We approximate that by walking the business-day
    schedule inside the coupon window and selecting the last included fixing,
    then applying the coupon fixing lag.
    """
    if end_date < start_date:
        start_date, end_date = end_date, start_date
    business_dates: list[date] = []
    cur = start_date
    while cur <= end_date:
        if _is_business_day(cur, calendar):
            business_dates.append(cur)
        cur += timedelta(days=1)
    if not business_dates:
        return _advance_business_days(end_date, -fixing_days, calendar)
    last_idx = max(0, len(business_dates) - 2 - max(int(rate_cutoff), 0))
    fixing_anchor = business_dates[last_idx]
    return _advance_business_days(fixing_anchor, -fixing_days, calendar)


def _year_fraction(start: date, end: date, day_counter: str) -> float:
    return _year_fraction_cached(start, end, (day_counter or "").upper().replace(" ", ""))


def _thirty360_us_day_count(start: date, end: date) -> int:
    """Return the day count used by QuantLib/ORE's Thirty360::USA."""
    d1, d2 = start.day, end.day
    start_feb_end = start.month == 2 and (start + timedelta(days=1)).month != 2
    end_feb_end = end.month == 2 and (end + timedelta(days=1)).month != 2
    if start_feb_end:
        if end_feb_end:
            d2 = 30
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1


@lru_cache(maxsize=65536)
def _year_fraction_cached(start: date, end: date, dc: str) -> float:
    if dc in ("A360", "ACT/360", "ACTUAL/360", "ACTUAL360"):
        return (end - start).days / 360.0
    if dc in ("A365", "A365F", "ACT/365", "ACT/365(FIXED)", "ACTUAL/365", "ACTUAL/365(FIXED)", "ACTUAL365FIXED"):
        return (end - start).days / 365.0
    if dc in ("ACT/ACT", "ACT/ACT(ISDA)", "AAISDA", "ACTUAL/ACTUAL", "ACTUALACTUAL", "ACTUALACTUAL(ISDA)", "ACT"):
        return _year_fraction_actual_actual(start, end)
    if dc == "T360":
        return _thirty360_us_day_count(start, end) / 360.0
    if dc in ("30/360", "30E/360", "30E/360E", "30E/360.ISDA", "30E/360 ICMA", "30E/360.ICMA"):
        d1 = min(start.day, 30)
        d2 = min(end.day, 30) if d1 == 30 else end.day
        return ((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)) / 360.0
    # fallback
    return (end - start).days / 365.0


def _parse_tenor_to_months(tenor: str) -> int:
    tenor = tenor.strip().upper()
    m = re.match(r"^(\d+)([MY])$", tenor)
    if m is None:
        raise ValueError(f"unsupported tenor '{tenor}'")
    n = int(m.group(1))
    return n * 12 if m.group(2) == "Y" else n


def _parse_tenor_value_unit(tenor: str) -> tuple[int, str]:
    tenor = tenor.strip().upper()
    m = re.match(r"^(\d+)([DWMY])$", tenor)
    if m is None:
        raise ValueError(f"unsupported tenor '{tenor}'")
    return int(m.group(1)), m.group(2)


def _shift_date_by_tenor(d: date, amount: int, unit: str) -> date:
    if amount == 0:
        return d
    if unit == "D":
        return d + timedelta(days=amount)
    if unit == "W":
        return d + timedelta(days=7 * amount)
    if unit == "M":
        return _add_months(d, amount)
    return _add_months(d, 12 * amount)


def _ql_date_from_py(d: date):
    if ql is None:
        raise RuntimeError("QuantLib is required for ORE-style schedule generation")
    return ql.Date(int(d.day), int(d.month), int(d.year))


def _ql_calendar_from_name(name: str):
    if ql is None:
        raise RuntimeError("QuantLib is required for ORE-style schedule generation")

    norm = str(name or "").strip()
    if not norm:
        return ql.TARGET()
    if norm.startswith("JoinHolidays(") or norm.startswith("JoinBusinessDays("):
        rule = ql.JoinHolidays if norm.startswith("JoinHolidays(") else ql.JoinBusinessDays
        inner = norm[norm.find("(") + 1 : norm.rfind(")")]
        toks = [tok.strip() for tok in inner.split(",") if tok.strip()]
        if not toks:
            return ql.TARGET()
        calendars = [_ql_calendar_from_name(tok) for tok in toks]
        cal = calendars[0]
        for other in calendars[1:]:
            cal = ql.JointCalendar(cal, other, rule)
        return cal

    key = norm.upper()
    if key in {"TARGET", "EUR"}:
        return ql.TARGET()
    if key in {"GBP", "GB", "UK", "UNITEDKINGDOM", "LONDON"}:
        return ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    if key in {"USD", "US", "UNITEDSTATES"}:
        return ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    if key in {"US-NYSE", "XNYS"}:
        return ql.UnitedStates(ql.UnitedStates.NYSE)
    if key in {"JPY", "JP", "JAPAN"}:
        return ql.Japan()
    if key in {"CHF", "SWITZERLAND"}:
        return ql.Switzerland()
    if key in {"CAD", "CANADA"}:
        return ql.Canada()
    if key in {"SEK", "SWEDEN"}:
        return ql.Sweden()
    if key in {"AUD", "AUSTRALIA"}:
        return ql.Australia()
    if key in {"NZD", "NEWZEALAND"}:
        return ql.NewZealand()
    return ql.TARGET()


def _ql_business_convention(name: str):
    if ql is None:
        raise RuntimeError("QuantLib is required for ORE-style schedule generation")
    key = str(name or "").strip().upper()
    return {
        "F": ql.Following,
        "FOLLOWING": ql.Following,
        "MF": ql.ModifiedFollowing,
        "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
        "P": ql.Preceding,
        "PRECEDING": ql.Preceding,
        "U": ql.Unadjusted,
        "UNADJUSTED": ql.Unadjusted,
    }.get(key, ql.Following)


def _ql_date_generation_rule(name: str):
    if ql is None:
        raise RuntimeError("QuantLib is required for ORE-style schedule generation")
    key = str(name or "").strip().upper()
    return {
        "FORWARD": ql.DateGeneration.Forward,
        "BACKWARD": ql.DateGeneration.Backward,
    }.get(key, ql.DateGeneration.Forward)


def parse_tenor_to_years(tenor: str) -> float:
    tenor = tenor.strip().upper()
    components = re.findall(r"(\d+(?:\.\d+)?)([YMWD])", tenor)
    if not components or "".join(value + unit for value, unit in components) != tenor:
        raise ValueError(f"unsupported tenor '{tenor}'")
    scale = {"Y": 1.0, "M": 1.0 / 12.0, "W": 1.0 / 52.0, "D": 1.0 / 365.0}
    return sum(float(value) * scale[unit] for value, unit in components)


def load_simulation_yield_tenors_from_root(root: ET.Element) -> np.ndarray:
    ten = root.findtext("./Market/YieldCurves/Configuration/Tenors")
    if ten is None:
        raise ValueError("simulation xml missing Market/YieldCurves/Configuration/Tenors")
    vals = [parse_tenor_to_years(x.strip()) for x in ten.split(",") if x.strip()]
    arr = np.asarray(sorted(vals), dtype=float)
    if arr.size == 0:
        raise ValueError("no yield tenors parsed from simulation xml")
    return arr


def load_simulation_yield_tenors(simulation_xml: str) -> np.ndarray:
    root = ET.parse(simulation_xml).getroot()
    return load_simulation_yield_tenors_from_root(root)


def _build_schedule(
    start: date,
    end: date,
    tenor: str,
    calendar: str,
    convention: str,
    pay_convention: Optional[str] = None,
    term_convention: Optional[str] = None,
    end_of_month: bool = False,
    payment_lag: int = 0,
    rule: str = "Forward",
    first_date: date | None = None,
    last_date: date | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Build coupon period boundaries from the same ingredients ORE stores in
    # ``ScheduleData/Rules``. When QuantLib is available we defer to its schedule
    # construction so termination convention, first/last stubs, and end-of-month
    # behavior all match the native implementation.
    amount, unit = _parse_tenor_value_unit(tenor)
    if amount <= 0:
        raise ValueError(f"unsupported tenor '{tenor}'")
    if ql is not None:
        ql_unit = {
            "D": ql.Days,
            "W": ql.Weeks,
            "M": ql.Months,
            "Y": ql.Years,
        }[unit]
        sched = ql.Schedule(
            _ql_date_from_py(start),
            _ql_date_from_py(end),
            ql.Period(amount, ql_unit),
            _ql_calendar_from_name(calendar),
            _ql_business_convention(convention),
            _ql_business_convention(term_convention or convention),
            _ql_date_generation_rule(rule),
            bool(end_of_month),
            _ql_date_from_py(first_date) if first_date is not None else ql.Date(),
            _ql_date_from_py(last_date) if last_date is not None else ql.Date(),
        )
        boundaries = [date(int(d.year()), int(d.month()), int(d.dayOfMonth())) for d in sched]
        if len(boundaries) < 2:
            raise ValueError("degenerate schedule")
        adjusted = boundaries
        starts = adjusted[:-1]
        ends = adjusted[1:]
        pay = []
        for d in boundaries[1:]:
            pay_date = d
            if payment_lag:
                pay_date = _advance_business_days(pay_date, payment_lag, calendar)
            pay.append(_adjust_date(pay_date, pay_convention or convention, calendar))
        return np.asarray(starts, dtype=object), np.asarray(ends, dtype=object), np.asarray(pay, dtype=object)

    amount, unit = _parse_tenor_value_unit(tenor)
    rule_name = (rule or "Forward").strip().upper()
    boundaries: list[date]
    if rule_name == "BACKWARD":
        boundaries = [end]
        cur = last_date if last_date is not None else end
        if cur != end:
            boundaries.append(cur)
        while cur > start:
            prev = _shift_date_by_tenor(cur, -amount, unit)
            if first_date is not None and prev < first_date:
                if boundaries[-1] != first_date:
                    boundaries.append(first_date)
                if boundaries[-1] != start:
                    boundaries.append(start)
                break
            if prev <= start:
                if boundaries[-1] != start:
                    boundaries.append(start)
                break
            boundaries.append(prev)
            cur = prev
        boundaries = list(reversed(boundaries))
    else:
        boundaries = [start]
        cur = first_date if first_date is not None else start
        if first_date is not None and first_date > start:
            boundaries.append(first_date)
            cur = first_date
        while cur < end:
            nxt = _shift_date_by_tenor(cur, amount, unit)
            if last_date is not None and last_date > cur and nxt > last_date:
                boundaries.append(last_date)
                break
            if nxt >= end:
                if boundaries[-1] != end:
                    boundaries.append(end)
                break
            boundaries.append(nxt)
            cur = nxt
    if boundaries[-1] != end:
        boundaries.append(end)
    adjusted = [_adjust_date(d, convention, calendar) for d in boundaries]
    if adjusted:
        adjusted[-1] = _adjust_date(adjusted[-1], term_convention or convention, calendar)
    starts = adjusted[:-1]
    ends = adjusted[1:]
    pay = []
    for d in boundaries[1:]:
        pay_date = d
        if payment_lag:
            pay_date = _advance_business_days(pay_date, payment_lag, calendar)
        pay.append(_adjust_date(pay_date, pay_convention or convention, calendar))
    return np.asarray(starts, dtype=object), np.asarray(ends, dtype=object), pay


def _schedule_from_leg(
    leg: ET.Element,
    pay_convention: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rules = leg.find("./ScheduleData/Rules")
    payment_lag = _optional_int_text(leg.findtext("./PaymentLag"), default=0)
    explicit_dates = [
        _parse_yyyymmdd((node.text or "").strip())
        for node in leg.findall("./ScheduleData/Dates//Date")
        if (node.text or "").strip()
    ]
    if len(explicit_dates) >= 2:
        starts = explicit_dates[:-1]
        ends = explicit_dates[1:]
        pay = []
        calendar = (rules.findtext("./Calendar") if rules is not None else None) or "TARGET"
        convention = (rules.findtext("./Convention") if rules is not None else None) or pay_convention or "F"
        for d in ends:
            pay_date = d
            if payment_lag:
                pay_date = _advance_business_days(pay_date, payment_lag, calendar)
            pay.append(_adjust_date(pay_date, pay_convention or convention, calendar))
        return (
            np.asarray(starts, dtype=object),
            np.asarray(ends, dtype=object),
            np.asarray(pay, dtype=object),
        )
    if explicit_dates:
        raise ValueError("explicit ScheduleData/Dates requires at least two dates")

    if rules is None:
        raise ValueError("missing ScheduleData/Rules")
    start = _parse_yyyymmdd((rules.findtext("./StartDate") or "").strip())
    end = _parse_yyyymmdd((rules.findtext("./EndDate") or "").strip())
    tenor = (rules.findtext("./Tenor") or "").strip()
    cal = (rules.findtext("./Calendar") or "TARGET").strip()
    convention = (rules.findtext("./Convention") or pay_convention or "F").strip()
    term_convention = (rules.findtext("./TermConvention") or convention).strip()
    end_of_month_txt = (rules.findtext("./EndOfMonth") or "").strip().lower()
    end_of_month = end_of_month_txt in {"y", "yes", "true", "1"}
    first_date = _optional_date_text(rules.find("./FirstDate")) if rules.find("./FirstDate") is not None else None
    last_date = _optional_date_text(rules.find("./LastDate")) if rules.find("./LastDate") is not None else None
    rule = (rules.findtext("./Rule") or "Forward").strip()
    return _schedule_from_leg_cached(
        start,
        end,
        tenor,
        cal,
        convention,
        pay_convention or convention,
        term_convention,
        end_of_month,
        payment_lag,
        rule,
        first_date,
        last_date,
    )


@lru_cache(maxsize=16384)
def _schedule_from_leg_cached(
    start: date,
    end: date,
    tenor: str,
    calendar: str,
    convention: str,
    pay_convention: str,
    term_convention: str,
    end_of_month: bool,
    payment_lag: int,
    rule: str,
    first_date: date | None,
    last_date: date | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _build_schedule(
        start,
        end,
        tenor,
        calendar,
        convention,
        pay_convention=pay_convention,
        term_convention=term_convention,
        end_of_month=end_of_month,
        payment_lag=payment_lag,
        rule=rule,
        first_date=first_date,
        last_date=last_date,
    )


def build_irregular_exposure_grid(maturity: float) -> np.ndarray:
    """Monthly to 2Y, quarterly to 5Y, semiannual thereafter.

    This is a useful stand-in when an explicit ORE simulation grid is not being read
    from XML.  It is denser near the front where exposure profiles move fastest.
    """
    grid_1 = np.arange(0.0, 2.0 + 1e-12, 1.0 / 12.0)
    grid_2 = np.arange(2.25, min(5.0, maturity) + 1e-12, 0.25)
    grid_3 = np.arange(5.5, maturity + 1e-12, 0.5) if maturity > 5.0 else np.array([], dtype=float)
    return np.unique(np.concatenate((grid_1, grid_2, grid_3)))


def load_ore_exposure_times(exposure_trade_csv: str) -> np.ndarray:
    """Load exposure times from ORE's exposure_trade_*.csv file."""
    data = np.genfromtxt(exposure_trade_csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
    return np.asarray(data["Time"], dtype=float)


def load_ore_exposure_profile(exposure_trade_csv: str) -> Dict[str, np.ndarray]:
    """Load ORE exposure trade profile with robust column handling.

    ORE has historically emitted either ``TradeId`` or ``#TradeId`` depending on the
    report writer; this helper accepts either so notebook code does not care.
    """
    rows = []
    with open(exposure_trade_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"exposure file '{exposure_trade_csv}' is empty")

    trade_key = "TradeId" if "TradeId" in rows[0] else "#TradeId"
    return {
        "trade_id": np.asarray([r.get(trade_key, "") for r in rows], dtype=object),
        "date": np.asarray([r["Date"] for r in rows], dtype=object),
        "time": np.asarray([float(r["Time"]) for r in rows], dtype=float),
        "epe": np.asarray([float(r["EPE"]) for r in rows], dtype=float),
        "ene": np.asarray([float(r["ENE"]) for r in rows], dtype=float),
    }


def load_ore_discount_pairs_from_curves(
    curves_csv: str,
    discount_column: str = "EUR-EONIA",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load (time, discount) pairs from ORE curves.csv.

    The returned arrays are immediately usable with ``build_discount_curve_from_discount_pairs``.
    """
    data = load_ore_discount_pairs_by_columns(curves_csv, [discount_column])
    return data[discount_column]


def load_ore_discount_pairs_by_columns(
    curves_csv: str,
    discount_columns: Sequence[str],
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load discount-factor pillars for multiple curves.csv columns in one pass.

    This helper is designed for multi-currency extraction workflows where several
    currencies may map to the same or different curves.csv columns.
    """
    columns = [c for c in discount_columns if c]
    if not columns:
        raise ValueError("discount_columns must contain at least one column name")

    requested = list(dict.fromkeys(columns))
    rows = []
    with open(curves_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError("curves.csv appears empty")
    if "Date" not in rows[0]:
        raise ValueError("curves.csv missing Date column")
    available_columns = [str(name) for name in rows[0].keys() if name is not None]
    normalized_columns = {
        _normalize_curve_name(column): column
        for column in available_columns
    }
    resolved_columns: Dict[str, str] = {}
    missing: list[str] = []
    for requested_name in requested:
        actual = normalized_columns.get(_normalize_curve_name(requested_name))
        if actual is None:
            missing.append(requested_name)
            continue
        resolved_columns[requested_name] = actual
    if missing:
        raise ValueError(f"curves.csv missing requested discount columns: {missing}")

    d0 = datetime.strptime(rows[0]["Date"], "%Y-%m-%d")
    times = []
    for r in rows:
        d = datetime.strptime(r["Date"], "%Y-%m-%d")
        times.append((d - d0).days / 365.0)

    times_arr = np.asarray(times, dtype=float)
    uniq_t, idx = np.unique(times_arr, return_index=True)

    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for c in requested:
        actual_column = resolved_columns[c]
        dfs_arr = np.asarray([float(r[actual_column]) for r in rows], dtype=float)
        uniq_df = dfs_arr[idx].copy()
        if uniq_t[0] > 1.0e-12:
            t = np.insert(uniq_t, 0, 0.0)
            df = np.insert(uniq_df, 0, 1.0)
        else:
            t = uniq_t.copy()
            df = uniq_df
            if t[0] == 0.0:
                df[0] = 1.0
        out[c] = (t, df)
    return out


def load_ore_legs_from_flows(
    flows_csv: str,
    trade_id: str = "Swap_20",
    asof_date: Optional[str] = None,
    time_day_counter: str = "ActualActual(ISDA)",
    index_day_counter: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Parse ORE flows.csv and return fixed/floating leg cashflow definitions in year-fraction times.

    Returned keys:
      fixed_pay_time, fixed_accrual, fixed_rate, fixed_notional, fixed_sign
      float_pay_time, float_start_time, float_end_time, float_accrual, float_spread, float_notional, float_sign

    This is the most direct route from ORE cashflow reports into the swap pricers in
    this module. The key subtlety is that the *leg* payer/receiver orientation is
    constant even when coupon rates go negative. We therefore infer a constant leg
    sign from ``Amount / Coupon`` where possible instead of taking ``sign(Amount)``
    row-by-row, which would flip signs incorrectly on negative-rate coupons.
    """
    rows = []
    with open(flows_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        trade_key = "TradeId" if reader.fieldnames and "TradeId" in reader.fieldnames else "#TradeId"
        for row in reader:
            if row.get(trade_key, "") == trade_id and row["FlowType"].startswith("Interest"):
                rows.append(row)

    if not rows:
        raise ValueError(f"no interest cashflows for trade_id='{trade_id}' found in {flows_csv}")

    if asof_date is None:
        # Fallback for stand-alone use; parity scripts should pass the true ORE as-of date.
        asof = min(_parse_yyyymmdd(r["AccrualStartDate"]) for r in rows)
    else:
        asof = _parse_yyyymmdd(asof_date)

    def to_time(date_str: str) -> float:
        d = _parse_yyyymmdd(date_str)
        return _time_from_dates(asof, d, time_day_counter)

    def _has_real_value(value: str) -> bool:
        txt = (value or "").strip()
        return bool(txt) and txt.upper() not in {"#N/A", "N/A", "NA"}

    leg_groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        leg_groups.setdefault(row["LegNo"], []).append(row)
    if len(leg_groups) != 2:
        raise ValueError("could not split fixed/floating legs from flows.csv")

    leg_items = sorted(leg_groups.items(), key=lambda item: item[0])

    def _leg_has_fixings(leg_rows: list[dict[str, str]]) -> bool:
        for candidate in ("FixingDate", "fixingDate"):
            if candidate in leg_rows[0]:
                return any(_has_real_value(r.get(candidate, "")) for r in leg_rows)
        return False

    fixing_flags = [(leg_no, _leg_has_fixings(leg_rows)) for leg_no, leg_rows in leg_items]
    if sum(1 for _, has_fixings in fixing_flags if has_fixings) == 1:
        floating_leg_no = next(leg_no for leg_no, has_fixings in fixing_flags if has_fixings)
        fixed_leg_no = next(leg_no for leg_no, has_fixings in fixing_flags if not has_fixings)
    else:
        fixed_leg_no = leg_items[0][0]
        floating_leg_no = leg_items[1][0]

    fixed = list(leg_groups[fixed_leg_no])
    floating = list(leg_groups[floating_leg_no])

    # sort by pay date
    fixed.sort(key=lambda r: r["PayDate"])
    floating.sort(key=lambda r: r["PayDate"])

    out: Dict[str, np.ndarray] = {}

    def infer_leg_sign(rows: list[dict[str, str]]) -> float:
        signed = []
        for r in rows:
            amt = float(r["Amount"])
            cpn_txt = r.get("Coupon", "")
            try:
                cpn = float(cpn_txt)
            except Exception:
                cpn = 0.0
            if abs(cpn) > 1.0e-14:
                signed.append(np.sign(amt / cpn))
        if signed:
            s = float(np.sign(np.median(np.asarray(signed, dtype=float))))
            return s if abs(s) > 0.0 else 1.0
        nonzero_amt = [np.sign(float(r["Amount"])) for r in rows if abs(float(r["Amount"])) > 1.0e-14]
        if nonzero_amt:
            s = float(np.sign(np.median(np.asarray(nonzero_amt, dtype=float))))
            return s if abs(s) > 0.0 else 1.0
        return 1.0

    fixed_leg_sign = infer_leg_sign(fixed)
    float_leg_sign = infer_leg_sign(floating)

    out["fixed_pay_time"] = np.asarray([to_time(r["PayDate"]) for r in fixed], dtype=float)
    out["fixed_start_time"] = np.asarray([to_time(r["AccrualStartDate"]) for r in fixed], dtype=float)
    out["fixed_end_time"] = np.asarray([to_time(r["AccrualEndDate"]) for r in fixed], dtype=float)
    out["fixed_accrual"] = np.asarray([float(r["Accrual"]) for r in fixed], dtype=float)
    out["fixed_rate"] = np.asarray([float(r["Coupon"]) for r in fixed], dtype=float)
    out["fixed_notional"] = np.asarray([float(r["Notional"]) for r in fixed], dtype=float)
    out["fixed_sign"] = np.full(len(fixed), fixed_leg_sign, dtype=float)
    out["fixed_amount"] = np.asarray([float(r["Amount"]) for r in fixed], dtype=float)

    out["float_pay_time"] = np.asarray([to_time(r["PayDate"]) for r in floating], dtype=float)
    out["float_start_time"] = np.asarray([to_time(r["AccrualStartDate"]) for r in floating], dtype=float)
    out["float_end_time"] = np.asarray([to_time(r["AccrualEndDate"]) for r in floating], dtype=float)
    out["float_accrual"] = np.asarray([float(r["Accrual"]) for r in floating], dtype=float)
    idx_dc = index_day_counter or "flows_accrual"
    if index_day_counter is None:
        # flows.csv already carries the coupon accrual used by ORE to compute the
        # exported floating coupon. Reusing it avoids introducing a synthetic
        # coupon-vs-index basis mismatch when the true floating index convention is
        # not available in the flow report.
        out["float_index_accrual"] = np.asarray([float(r["Accrual"]) for r in floating], dtype=float)
    else:
        out["float_index_accrual"] = np.asarray(
            [
                _time_from_dates(
                    _parse_yyyymmdd(r["AccrualStartDate"]),
                    _parse_yyyymmdd(r["AccrualEndDate"]),
                    idx_dc,
                )
                for r in floating
            ],
            dtype=float,
        )
    out["float_notional"] = np.asarray([float(r["Notional"]) for r in floating], dtype=float)
    out["float_sign"] = np.full(len(floating), float_leg_sign, dtype=float)
    out["float_coupon"] = np.asarray([float(r["Coupon"]) for r in floating], dtype=float)
    out["float_amount"] = np.asarray([float(r["Amount"]) for r in floating], dtype=float)
    out["ore_replay"] = True
    # Flow exports typically contain the all-in projected coupon rather than a clean
    # decomposition into index forward + spread.  Start with zero spread and let a
    # later calibration helper infer the spread if the user wants dual-curve parity.
    out["float_spread"] = np.zeros_like(out["float_accrual"])
    # Prefer explicit fixing dates from flows.csv when present. Falling back to the
    # accrual start silently shifts coupons on conventions with fixing lags.
    fixing_key = None
    for candidate in ("FixingDate", "fixingDate"):
        if candidate in floating[0]:
            fixing_key = candidate
            break
    if fixing_key is not None and all(_has_real_value(r.get(fixing_key, "")) for r in floating):
        out["float_fixing_time"] = np.asarray([to_time(r[fixing_key]) for r in floating], dtype=float)
        out["float_fixing_source"] = "flows_fixing_date"
    else:
        out["float_fixing_time"] = np.asarray(out["float_start_time"], dtype=float)
        out["float_fixing_source"] = "accrual_start_fallback"
    out["float_index_day_counter"] = idx_dc

    return out


def load_trade_cashflows_from_flows(
    flows_csv: str,
    trade_id: str = "Swap_20",
    asof_date: Optional[str] = None,
    time_day_counter: str = "ActualActual(ISDA)",
) -> Dict[str, object]:
    """Parse all ORE cashflows for a trade into cashflow legs grouped by currency.

    This is useful for multi-currency swaps where the ORE ``flows.csv`` already
    contains the exact coupon and notional rows we want to replay in Python.
    """
    rows = []
    with open(flows_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        trade_key = "TradeId" if reader.fieldnames and "TradeId" in reader.fieldnames else "#TradeId"
        for row in reader:
            if row.get(trade_key, "") == trade_id:
                rows.append(row)

    if not rows:
        raise ValueError(f"no cashflows for trade_id='{trade_id}' found in {flows_csv}")

    if asof_date is None:
        asof = min(_parse_yyyymmdd(r["PayDate"]) for r in rows if _has_real_value(r.get("PayDate", "")))
    else:
        asof = _parse_yyyymmdd(asof_date)

    def to_time(date_str: str) -> float:
        d = _parse_yyyymmdd(date_str)
        return _time_from_dates(asof, d, time_day_counter)

    def _has_real_value(value: str) -> bool:
        txt = (value or "").strip()
        return bool(txt) and txt.upper() not in {"#N/A", "N/A", "NA"}

    buckets: Dict[str, list[tuple[float, float, float]]] = {}
    for row in rows:
        pay_date = (row.get("PayDate") or "").strip()
        amount_txt = (row.get("Amount") or "").strip()
        ccy = (row.get("Currency") or "").strip().upper()
        flow_type = (row.get("FlowType") or "").strip().upper()
        if not pay_date or not amount_txt or not ccy:
            continue
        if flow_type not in {"INTEREST", "INTERESTPROJECTED", "NOTIONAL", "NOTIONALPROJECTED"}:
            continue
        try:
            pay_time = to_time(pay_date)
            amount = float(amount_txt)
        except Exception:
            continue
        if pay_time < -1.0e-12:
            continue
        pv_base_txt = (
            (row.get("PresentValue(Base)") or "").strip()
            or (row.get("PresentValue(BaseCurrency)") or "").strip()
            or (row.get("PresentValue") or "").strip()
        )
        try:
            pv_base = float(pv_base_txt) if pv_base_txt else amount
        except Exception:
            pv_base = amount
        buckets.setdefault(ccy, []).append((pay_time, amount, pv_base))

    cashflow_legs: list[dict[str, object]] = []
    for ccy, entries in sorted(buckets.items()):
        entries.sort(key=lambda item: item[0])
        cashflow_legs.append(
            {
                "kind": "CASHFLOW",
                "ccy": ccy,
                "pay_time": np.asarray([t for t, _, _ in entries], dtype=float),
                "amount": np.asarray([a for _, a, _ in entries], dtype=float),
                "pv_base": np.asarray([pv for _, _, pv in entries], dtype=float),
            }
        )
    return {"ccy": (rows[0].get("BaseCurrency") or "").strip().upper(), "rate_legs": cashflow_legs}


def load_swap_legs_from_portfolio_root(
    root: ET.Element,
    trade_id: str,
    asof_date: str,
    time_day_counter: str = "ActualActual(ISDA)",
) -> Dict[str, np.ndarray]:
    """Build swap legs from ORE trade definition (no flows.csv dependency).

    This reconstructs the same leg arrays from the portfolio XML itself, which is
    useful when flow reports are unavailable or when a schedule needs to be rebuilt
    from the canonical ORE trade description.
    """
    cache = _portfolio_swap_leg_cache(root)
    cache_key = (trade_id, asof_date, time_day_counter)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    trade = _portfolio_trade_lookup(root).get(trade_id)
    if trade is None:
        raise ValueError(f"trade '{trade_id}' not found in portfolio XML")
    trade_type = (trade.findtext("./TradeType") or "").strip()
    if trade_type == "Swap":
        swap = trade.find("./SwapData")
    elif trade_type == "Swaption":
        swap = trade.find("./SwaptionData")
    else:
        raise ValueError("only Swap and Swaption trade types are supported")

    legs_xml = swap.findall("./LegData") if swap is not None else []
    if len(legs_xml) != 2:
        raise ValueError("expected exactly 2 legs in swap trade")

    asof = _parse_yyyymmdd(asof_date)

    fixed_parts: Dict[str, list[np.ndarray]] = {
        "fixed_pay_time": [],
        "fixed_start_time": [],
        "fixed_end_time": [],
        "fixed_accrual": [],
        "fixed_rate": [],
        "fixed_notional": [],
        "fixed_sign": [],
        "fixed_amount": [],
    }
    float_parts: Dict[str, list[np.ndarray]] = {
        "float_pay_time": [],
        "float_start_time": [],
        "float_end_time": [],
        "float_accrual": [],
        "float_notional": [],
        "float_sign": [],
        "float_gearing": [],
        "float_spread": [],
        "float_coupon": [],
        "float_amount": [],
        "float_fixing_time": [],
        "float_is_averaged": [],
    }
    float_index_values: list[str] = []
    float_index_tenor_values: list[str] = []
    float_index_day_counter_values: list[str] = []
    float_fixing_source_values: list[str] = []
    float_index_accrual_parts: list[np.ndarray] = []
    float_fixing_date_values: list[np.ndarray] = []
    float_index_names_by_leg: list[str] = []
    float_leg_index_parts: list[np.ndarray] = []
    fixed_fx_reset_by_leg: list[dict[str, object] | None] = []
    float_fx_reset_by_leg: list[dict[str, object] | None] = []
    float_leg_count = 0
    fixed_leg_count = 0
    for lx in legs_xml:
        ltype = (lx.findtext("./LegType") or "").strip()
        payer = (lx.findtext("./Payer") or "").strip().lower() == "true"
        # ORE convention: Payer=true means we pay this leg (outflow); Payer=false means we receive (inflow).
        sign = -1.0 if payer else 1.0
        dc = (lx.findtext("./DayCounter") or "A365").strip()
        pay_conv = (lx.findtext("./PaymentConvention") or "F").strip()
        rules = lx.find("./ScheduleData/Rules")
        cal = (
            (rules.findtext("./Calendar") if rules is not None else None)
            or (lx.findtext("./Currency") or "")
            or "TARGET"
        ).strip()
        fx_reset_node = lx.find("./Notionals/FXReset")
        fx_reset: dict[str, object] | None = None
        if fx_reset_node is not None:
            fx_reset = {
                "foreign_currency": (fx_reset_node.findtext("./ForeignCurrency") or "").strip().upper(),
                "foreign_amount": float((fx_reset_node.findtext("./ForeignAmount") or "0").strip() or 0.0),
                "fx_index": (fx_reset_node.findtext("./FXIndex") or "").strip().upper(),
                "fixing_days": int((fx_reset_node.findtext("./FixingDays") or "2").strip() or 2),
                "reset_start_date": (fx_reset_node.findtext("./StartDate") or "").strip(),
            }
        s_dates, e_dates, p_dates = _schedule_from_leg(lx, pay_convention=pay_conv)
        s_t = np.asarray([_time_from_dates(asof, d, time_day_counter) for d in s_dates], dtype=float)
        e_t = np.asarray([_time_from_dates(asof, d, time_day_counter) for d in e_dates], dtype=float)
        p_t = np.asarray([_time_from_dates(asof, d, time_day_counter) for d in p_dates], dtype=float)
        accr = np.asarray([_year_fraction(sd, ed, dc) for sd, ed in zip(s_dates, e_dates)], dtype=float)
        notionals = expand_leg_notionals(lx, s_dates, e_dates)

        if ltype == "Fixed":
            rate = float((lx.findtext("./FixedLegData/Rates/Rate") or "0").strip())
            fixed_parts["fixed_start_time"].append(np.asarray(s_t, dtype=float))
            fixed_parts["fixed_end_time"].append(np.asarray(e_t, dtype=float))
            fixed_parts["fixed_pay_time"].append(np.asarray(p_t, dtype=float))
            fixed_parts["fixed_accrual"].append(np.asarray(accr, dtype=float))
            fixed_parts["fixed_rate"].append(np.full_like(accr, rate))
            fixed_parts["fixed_notional"].append(np.asarray(notionals, dtype=float))
            fixed_parts["fixed_sign"].append(np.full_like(accr, sign))
            fixed_parts["fixed_amount"].append(sign * np.asarray(notionals, dtype=float) * rate * accr)
            fixed_fx_reset_by_leg.append(fx_reset)
            fixed_leg_count += 1
        elif ltype == "Floating":
            float_index = (lx.findtext("./FloatingLegData/Index") or "").strip().upper()
            fixing_days_text = (lx.findtext("./FloatingLegData/FixingDays") or "").strip()
            fixing_days = (
                int(fixing_days_text)
                if fixing_days_text
                else _default_ibor_fixing_days(float_index)
            )
            float_index_tenor = float_index.split("-")[-1].upper() if "-" in float_index else ""
            is_averaged = (lx.findtext("./FloatingLegData/IsAveraged") or "false").strip().lower() == "true"
            index_dc = _infer_index_day_counter(float_index, fallback=dc)
            float_parts["float_pay_time"].append(np.asarray(p_t, dtype=float))
            float_parts["float_start_time"].append(np.asarray(s_t, dtype=float))
            float_parts["float_end_time"].append(np.asarray(e_t, dtype=float))
            float_parts["float_accrual"].append(np.asarray(accr, dtype=float))
            float_index_accrual = np.asarray(
                [_year_fraction(sd, ed, index_dc) for sd, ed in zip(s_dates, e_dates)],
                dtype=float,
            )
            float_index_accrual_parts.append(float_index_accrual)
            float_parts["float_notional"].append(np.asarray(notionals, dtype=float))
            float_parts["float_sign"].append(np.full_like(accr, sign))
            spread_nodes = [node for node in lx.findall("./FloatingLegData/Spreads/Spread") if (node.text or "").strip()]
            gearing_nodes = [node for node in lx.findall("./FloatingLegData/Gearings/Gearing") if (node.text or "").strip()]
            spreads, _ = _expand_notional_nodes(spread_nodes, s_dates, default_value=0.0)
            gearings, _ = _expand_notional_nodes(gearing_nodes, s_dates, default_value=1.0)
            float_parts["float_gearing"].append(np.asarray(gearings, dtype=float))
            float_parts["float_spread"].append(np.asarray(spreads, dtype=float))
            float_parts["float_coupon"].append(np.zeros_like(accr))
            float_parts["float_amount"].append(np.zeros_like(accr))
            float_leg_index_parts.append(np.full(accr.shape, float_leg_count, dtype=int))
            float_fx_reset_by_leg.append(fx_reset)
            if is_averaged:
                fix_dates = np.asarray(
                    [
                        _average_overnight_coupon_fixing_date(
                            sd,
                            ed,
                            calendar=cal,
                            fixing_days=fixing_days,
                        )
                        for sd, ed in zip(s_dates, e_dates)
                    ],
                    dtype=object,
                )
                float_fixing_date_values.append(fix_dates.copy())
                float_fixing_source_values.append("average_coupon_fixing_date")
            else:
                fix_dates = np.asarray([_advance_business_days(sd, -fixing_days, cal) for sd in s_dates], dtype=object)
                float_fixing_date_values.append(fix_dates.copy())
            float_parts["float_fixing_time"].append(
                np.asarray([_time_from_dates(asof, fd, time_day_counter) for fd in fix_dates], dtype=float)
            )
            float_parts["float_is_averaged"].append(np.full_like(accr, is_averaged, dtype=bool))
            float_index_values.append(float_index)
            float_index_tenor_values.append(float_index_tenor)
            float_index_day_counter_values.append(index_dc)
            if not is_averaged:
                float_fixing_source_values.append("portfolio_fixing_days")
            float_index_names_by_leg.append(float_index)
            float_leg_count += 1
        else:
            raise ValueError(f"unsupported leg type '{ltype}'")

    if fixed_leg_count == 0 and float_leg_count == 0:
        raise ValueError("swap trade contains no fixed or floating legs")

    def _stack(parts: list[np.ndarray], *, dtype: Any = float) -> np.ndarray:
        arrays = [np.asarray(part, dtype=dtype).reshape(-1) for part in parts if np.asarray(part).size > 0]
        if not arrays:
            return np.asarray([], dtype=dtype)
        if len(arrays) == 1:
            return arrays[0].copy()
        return np.concatenate(arrays)

    out: Dict[str, np.ndarray] = {}
    for key, parts in fixed_parts.items():
        out[key] = _stack(parts, dtype=float)
    for key, parts in float_parts.items():
        out[key] = _stack(parts, dtype=float if key != "float_is_averaged" else bool)
    out["float_leg_index"] = _stack(float_leg_index_parts, dtype=int)
    out["fixed_fx_reset_by_leg"] = np.asarray(fixed_fx_reset_by_leg, dtype=object)
    out["float_fx_reset_by_leg"] = np.asarray(float_fx_reset_by_leg, dtype=object)

    if out["fixed_pay_time"].size > 1:
        fixed_order = np.argsort(out["fixed_pay_time"], kind="mergesort")
        for key in fixed_parts:
            out[key] = out[key][fixed_order]

    out["float_index_accrual"] = _stack(float_index_accrual_parts, dtype=float)
    out["float_index"] = float_index_values[0] if float_index_values else ""
    out["float_index_tenor"] = float_index_tenor_values[0] if float_index_tenor_values else ""
    out["float_index_day_counter"] = float_index_day_counter_values[0] if float_index_day_counter_values else "A365"
    out["float_fixing_source"] = float_fixing_source_values[0] if len(set(float_fixing_source_values)) <= 1 else "mixed"
    if float_fixing_date_values:
        out["float_fixing_date"] = _stack(float_fixing_date_values, dtype=object)
    out["float_index_by_leg"] = np.asarray(float_index_names_by_leg, dtype=object)

    if out["float_start_time"].size:
        # Keep every unpaid coupon. A floating period can have started before
        # asof while its payment remains in the future; its fixing is already
        # known, but the cashflow is still part of today's swap value.
        keep = out["float_pay_time"] >= 0.0
        if not np.all(keep):
            for key in float_parts:
                out[key] = np.asarray(out[key])[keep]
            out["float_leg_index"] = np.asarray(out["float_leg_index"], dtype=int)[keep]
            out["float_index_accrual"] = np.asarray(out["float_index_accrual"], dtype=float)[keep]
            if "float_fixing_date" in out:
                out["float_fixing_date"] = np.asarray(out["float_fixing_date"], dtype=object)[keep]
            for key in ("float_index", "float_index_tenor", "float_index_day_counter", "float_fixing_source"):
                if key in out:
                    out[key] = out[key]
    out["float_leg0_count"] = np.asarray(
        [int(np.count_nonzero(np.asarray(out["float_leg_index"], dtype=int) == 0))],
        dtype=int,
    )
    out["fixed_leg_count"] = np.asarray([fixed_leg_count], dtype=int)
    out["float_leg_count"] = np.asarray([float_leg_count], dtype=int)
    cache[cache_key] = out
    return out


def load_swap_legs_from_portfolio(
    portfolio_xml: str,
    trade_id: str,
    asof_date: str,
    time_day_counter: str = "ActualActual(ISDA)",
) -> Dict[str, np.ndarray]:
    root = ET.parse(portfolio_xml).getroot()
    return load_swap_legs_from_portfolio_root(
        root,
        trade_id=trade_id,
        asof_date=asof_date,
        time_day_counter=time_day_counter,
    )


def remaining_schedule(dates: np.ndarray, t: float) -> np.ndarray:
    return dates[dates > t + 1e-12]


def accruals_from_dates(rem_dates: np.ndarray, t: float) -> np.ndarray:
    if rem_dates.size == 0:
        return rem_dates
    prev = np.concatenate(([t], rem_dates[:-1]))
    return rem_dates - prev


def forward_simple_from_discounts(p_start: np.ndarray, p_end: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return (p_start / p_end - 1.0) / tau


def _remaining_schedule_from_index(dates: np.ndarray, t: float) -> np.ndarray:
    start = int(np.searchsorted(dates, t + 1.0e-12, side="right"))
    return dates[start:]


def _discount_bond_block(model, p0, t: float, maturities: np.ndarray, x_t: np.ndarray, p_t: float) -> np.ndarray:
    if maturities.size == 0:
        return np.empty((0, x_t.size), dtype=float)
    mats = np.asarray(maturities, dtype=float)
    out = np.ones((mats.size, x_t.size), dtype=float)
    live = mats > float(t) + 1.0e-12
    if not np.any(live):
        return out
    live_mats = mats[live]
    p_T = np.asarray(curve_values(p0, live_mats), dtype=float)
    out[live, :] = model.discount_bond_paths(t, live_mats, x_t, p_t, p_T)
    return out


def payer_swap_npv_at_time(model, p0, fixed_dates, float_dates, t, x_t, fixed_rate, trade_def):
    """Payer fixed IRS value = floating leg PV - fixed leg PV.

    This is the minimal single-curve identity used in older notebook examples before
    the more explicit ORE-leg-array valuation helpers were added.
    """
    notional_fixed = trade_def["SwapData"]["LegData"][0]["Notional"]
    notional_float = trade_def["SwapData"]["LegData"][1]["Notional"]
    x = np.asarray(x_t, dtype=float)

    rem_fixed = _remaining_schedule_from_index(fixed_dates, t)
    rem_float = _remaining_schedule_from_index(float_dates, t)

    if rem_fixed.size == 0 and rem_float.size == 0:
        return np.zeros_like(x, dtype=float)

    p_t = p0(t)

    fixed_leg_pv = np.zeros_like(x, dtype=float)
    if rem_fixed.size > 0:
        p_t_T_fixed = _discount_bond_block(model, p0, t, rem_fixed, x, p_t)
        tau_fixed = accruals_from_dates(rem_fixed, t)
        fixed_leg_pv = notional_fixed * fixed_rate * (tau_fixed @ p_t_T_fixed)

    float_leg_pv = np.zeros_like(x, dtype=float)
    if rem_float.size > 0:
        p_t_T_float = _discount_bond_block(model, p0, t, rem_float, x, p_t)
        p_start = np.empty_like(p_t_T_float)
        p_start[0, :] = 1.0
        if p_t_T_float.shape[0] > 1:
            p_start[1:, :] = p_t_T_float[:-1, :]
        float_leg_pv = notional_float * np.sum(p_start - p_t_T_float, axis=0)

    return float_leg_pv - fixed_leg_pv


def swap_npv_from_ore_legs(model, p0, legs: Dict[str, np.ndarray], t: float, x_t: np.ndarray) -> np.ndarray:
    """Pathwise swap NPV from ORE-like leg arrays parsed from flows.csv.

    The leg arrays are assumed to follow ORE's cashflow sign convention, so the
    function can just sum discounted fixed and floating cashflows from the netting
    set perspective.
    """
    x = np.asarray(x_t, dtype=float)
    pv = np.zeros_like(x, dtype=float)
    p_t = p0(t)

    # Fixed leg
    mask_f = (legs["fixed_pay_time"] >= 0.0) & (legs["fixed_pay_time"] > t + 1e-12)
    if np.any(mask_f):
        pay = legs["fixed_pay_time"][mask_f]
        disc = _discount_bond_block(model, p0, t, pay, x, p_t)
        cash = legs["fixed_amount"][mask_f]
        pv += np.sum(cash[:, None] * disc, axis=0)

    # Floating coupons are handled in the same buckets practitioners use when
    # reconciling against ORE cashflows:
    # future periods still need projection, current periods are already fixed, and
    # past periods have dropped out.
    # 1) Not yet started: model projected forward.
    mask_future = (
        (legs["float_pay_time"] >= 0.0)
        & (legs["float_pay_time"] > t + 1e-12)
        & (legs["float_start_time"] >= t - 1e-12)
    )
    if np.any(mask_future):
        s = legs["float_start_time"][mask_future]
        e = legs["float_end_time"][mask_future]
        pay = legs["float_pay_time"][mask_future]
        tau = legs["float_accrual"][mask_future]
        index_tau = np.asarray(legs.get("float_index_accrual", legs["float_accrual"])[mask_future], dtype=float)
        n = legs["float_notional"][mask_future]
        sign = legs["float_sign"][mask_future]
        spread = np.nan_to_num(legs["float_spread"][mask_future], nan=0.0, posinf=0.0, neginf=0.0)

        p_ts = _discount_bond_block(model, p0, t, s, x, p_t)
        p_te = _discount_bond_block(model, p0, t, e, x, p_t)
        p_tp = _discount_bond_block(model, p0, t, pay, x, p_t)
        fwd = np.nan_to_num((p_ts / p_te - 1.0) / index_tau[:, None], nan=0.0, posinf=0.0, neginf=0.0)
        cash = sign[:, None] * n[:, None] * (fwd + spread[:, None]) * tau[:, None]
        pv += np.sum(cash * p_tp, axis=0)

    # 2) In accrual period: treat coupon as already fixed and discount deterministic cashflow.
    mask_in_period = (
        (legs["float_pay_time"] >= 0.0)
        & (legs["float_pay_time"] > t + 1e-12)
        & (legs["float_start_time"] < t - 1e-12)
        & (legs["float_end_time"] >= t - 1e-12)
    )
    if np.any(mask_in_period):
        pay = legs["float_pay_time"][mask_in_period]
        amount = legs["float_amount"][mask_in_period]
        p_tp = _discount_bond_block(model, p0, t, pay, x, p_t)
        pv += np.sum(amount[:, None] * p_tp, axis=0)

    return pv


def swap_npv_from_ore_legs_dual_curve(
    model,
    p0_disc,
    p0_fwd,
    legs: Dict[str, np.ndarray],
    t: float,
    x_t: np.ndarray,
    realized_float_coupon: Optional[np.ndarray] = None,
    live_float_coupon: Optional[np.ndarray] = None,
    use_node_interpolation: bool = False,
    exercise_into_whole_periods: bool = False,
    deterministic_fixings_cutoff: Optional[float] = None,
) -> np.ndarray:
    """Pathwise swap NPV with discounting on p0_disc and forwarding on p0_fwd.

    Discounting always uses ``p0_disc``. Forward coupon projection applies the same
    LGM state directly to ``p0_fwd`` as an input term structure:
      P_f(t,T;x_t) = model.discount_bond(t,T,x_t,p0_fwd(t),p0_fwd(T))

    This is closer to ORE's ``LgmVectorised::fixing()`` than the older deterministic
    basis-ratio transport approximation, where the forwarding curve was reconstructed
    from the discounting state.  For floating coupons the gearing multiplies the
    forward component only; the spread remains additive.

    ``use_node_interpolation`` keeps the older "simulate node tenors, then interpolate
    discount factors" workflow available for diagnostics.  Exact discount-bond
    evaluation is the default because it is materially closer to ORE XVA exposure
    profiles than the node interpolation shortcut on the benchmark parity cases.
    """
    x = np.asarray(x_t, dtype=float)
    pv = np.zeros_like(x, dtype=float)
    p_t_d = p0_disc(t)

    node_tenors = np.asarray(legs.get("node_tenors", np.array([], dtype=float)), dtype=float)
    # At t=0 we know the exact initial curves, so interpolating off simulation nodes
    # only introduces approximation error. This was the main source of the large
    # t0 parity gap against ORE for swap cashflows.
    use_nodes = bool(use_node_interpolation) and node_tenors.size > 0 and t > 1.0e-14
    grid = t + node_tenors if use_nodes else np.array([], dtype=float)
    p_nodes_d = None
    logp = None
    slope = None
    disc_block_cache: dict[tuple[tuple[int, ...], bytes], np.ndarray] = {}
    fwd_curve_cache: dict[tuple[tuple[int, ...], bytes], np.ndarray] = {}
    if use_nodes:
        # Some ORE workflows expose simulation node tenors rather than requiring bond
        # evaluation at every maturity.  When available, interpolate in log-discount
        # space off those nodes to mimic the "read simulated curve nodes" workflow.
        p_nodes_d = _discount_bond_block(model, p0_disc, t, grid, x, p_t_d)
        logp = np.log(np.clip(p_nodes_d, 1.0e-18, None))
        slope = (logp[-1] - logp[-2]) / max(grid[-1] - grid[-2], 1.0e-12)

    def interp_from_nodes_batch(T: np.ndarray) -> np.ndarray:
        maturities = np.asarray(T, dtype=float)
        if maturities.ndim != 1:
            raise ValueError("maturities must be one-dimensional")
        if maturities.size == 0:
            return np.empty((0, x.size), dtype=float)
        if not use_nodes:
            return _cache_array_value(
                disc_block_cache,
                maturities,
                lambda arr: _discount_bond_block(model, p0_disc, t, arr, x, p_t_d),
            )

        out = np.empty((maturities.size, x.size), dtype=float)
        immediate = maturities <= t + 1.0e-14
        if np.any(immediate):
            out[immediate, :] = 1.0

        exact_short = (~immediate) & (maturities <= grid[0])
        if np.any(exact_short):
            out[exact_short, :] = _discount_bond_block(model, p0_disc, t, maturities[exact_short], x, p_t_d)

        extrap = maturities >= grid[-1]
        extrap &= ~immediate
        extrap &= ~exact_short
        if np.any(extrap):
            out[extrap, :] = np.exp(logp[-1][None, :] + (maturities[extrap] - grid[-1])[:, None] * slope[None, :])

        interior = ~(immediate | exact_short | extrap)
        if np.any(interior):
            mids = maturities[interior]
            j = np.searchsorted(grid, mids, side="right")
            left = j - 1
            denom = np.maximum(grid[j] - grid[left], 1.0e-12)
            w = (mids - grid[left]) / denom
            out[interior, :] = np.exp((1.0 - w)[:, None] * logp[left, :] + w[:, None] * logp[j, :])

        return out

    p_t_f = float(p0_fwd(t))

    def forward_bond_batch(T: np.ndarray) -> np.ndarray:
        maturities = np.asarray(T, dtype=float)
        if maturities.ndim != 1:
            raise ValueError("maturities must be one-dimensional")
        if maturities.size == 0:
            return np.empty((0, x.size), dtype=float)
        p_T_f = _cache_array_value(
            fwd_curve_cache,
            maturities,
            lambda arr: np.asarray(curve_values(p0_fwd, arr), dtype=float),
        )
        return model.discount_bond_paths(t, maturities, x, p_t_f, p_T_f)

    if exercise_into_whole_periods:
        fixed_start = np.asarray(legs.get("fixed_start_time", np.full_like(legs["fixed_pay_time"], -1.0)), dtype=float)
        mask_f = fixed_start >= t - 1.0e-12
    else:
        # For generic swap valuation a coupon remains alive until its payment date,
        # even after the accrual period has started.
        mask_f = (legs["fixed_pay_time"] >= 0.0) & (legs["fixed_pay_time"] > t + 1.0e-12)
    if np.any(mask_f):
        pay = legs["fixed_pay_time"][mask_f]
        disc = interp_from_nodes_batch(pay)
        cash = legs["fixed_amount"][mask_f]
        pv += np.sum(cash[:, None] * disc, axis=0)

    fix_t = np.asarray(legs.get("float_fixing_time", legs["float_start_time"]), dtype=float)
    pay_all = legs["float_pay_time"]
    if exercise_into_whole_periods:
        live = legs["float_start_time"] >= t - 1.0e-12
    else:
        live = (pay_all >= 0.0) & (pay_all > t + 1.0e-12)
    if np.any(live):
        s = legs["float_start_time"][live]
        e = legs["float_end_time"][live]
        pay = pay_all[live]
        tau = legs["float_accrual"][live]
        index_tau = np.asarray(legs.get("float_index_accrual", legs["float_accrual"])[live], dtype=float)
        n = legs["float_notional"][live]
        sign = legs["float_sign"][live]
        gearing = np.asarray(legs.get("float_gearing", np.ones_like(legs["float_accrual"])), dtype=float)[live]
        spread = np.nan_to_num(legs["float_spread"][live], nan=0.0, posinf=0.0, neginf=0.0)
        if deterministic_fixings_cutoff is None:
            fixed = fix_t[live] <= t + 1.0e-12
        else:
            fixed = fix_t[live] <= float(deterministic_fixings_cutoff) + 1.0e-12

        p_tp_d = interp_from_nodes_batch(pay)
        amount = np.zeros((pay.size, x.size), dtype=float)

        if bool(legs.get("ore_replay", False)) and "float_amount" in legs:
            replay_amount = np.asarray(legs["float_amount"][live], dtype=float)
            amount[:] = np.tile(replay_amount[:, None], (1, x.size))
            pv += np.sum(amount * p_tp_d, axis=0)
            return pv

        # Fixed coupons: fixing already known, only discounting remains.
        if np.any(fixed):
            if "float_amount" in legs and realized_float_coupon is None:
                fixed_amount = np.asarray(legs["float_amount"][live][fixed], dtype=float)
                amount[fixed, :] = np.tile(fixed_amount[:, None], (1, x_t.size))
            else:
                if realized_float_coupon is not None:
                    coupon_fix = realized_float_coupon[live][fixed]
                else:
                    coupon_fix = np.tile(legs["float_coupon"][live][fixed][:, None], (1, x_t.size))
                coupon_fix = np.nan_to_num(coupon_fix, nan=0.0, posinf=0.0, neginf=0.0)
                amount[fixed, :] = sign[fixed, None] * n[fixed, None] * coupon_fix * tau[fixed, None]

        # Unfixed coupons: project with the forwarding curve, discount with the
        # discounting curve, exactly as in an OIS-discounted ORE setup.
        if np.any(~fixed):
            s2 = s[~fixed]
            e2 = e[~fixed]
            tau2 = tau[~fixed]
            index_tau2 = index_tau[~fixed]
            n2 = n[~fixed]
            sign2 = sign[~fixed]
            spread2 = spread[~fixed]
            if bool(np.asarray(legs.get("float_is_averaged", False), dtype=bool).any()) and live_float_coupon is not None:
                live_coupon = np.asarray(live_float_coupon, dtype=float)
                if live_coupon.shape[0] != s.size:
                    raise ValueError("live_float_coupon must match coupon array shape")
                amount[~fixed, :] = sign2[:, None] * n2[:, None] * np.nan_to_num(
                    live_coupon[~fixed], nan=0.0, posinf=0.0, neginf=0.0
                ) * tau2[:, None]
            else:
                s2_eff = np.maximum(s2, float(t))
                p_ts_f2 = forward_bond_batch(s2_eff)
                p_te_f2 = forward_bond_batch(e2)
                if bool(np.asarray(legs.get("float_is_averaged", False), dtype=bool).any()):
                    fwd2 = np.nan_to_num(
                        np.log(np.clip(p_ts_f2 / p_te_f2, 1.0e-18, None)) / index_tau2[:, None],
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                else:
                    fwd2 = np.nan_to_num((p_ts_f2 / p_te_f2 - 1.0) / index_tau2[:, None], nan=0.0, posinf=0.0, neginf=0.0)
                amount[~fixed, :] = sign2[:, None] * n2[:, None] * (gearing[~fixed][:, None] * fwd2 + spread2[:, None]) * tau2[:, None]

        pv += np.sum(amount * p_tp_d, axis=0)

    return pv


def compute_realized_float_coupons(
    model,
    p0_disc,
    p0_fwd,
    legs: Dict[str, np.ndarray],
    sim_times: np.ndarray,
    x_paths_on_sim_grid: np.ndarray,
    *,
    fixing_update_times: np.ndarray | None = None,
    fixing_update_dates: Sequence[str] | None = None,
    asof_date: str | None = None,
    model_day_counter: str = "A365F",
    target_forward_curve: Callable[[float], float] | None = None,
    scenario_node_tenors: np.ndarray | None = None,
    scenario_interpolation_tenors: np.ndarray | None = None,
    scenario_curve_day_counter: str | None = None,
) -> np.ndarray:
    """Pathwise full floating coupon (forward+spread) locked at each fixing time.

    This belongs in the core helper module because it is required for parity with
    ORE whenever coupons are already fixed at a given exposure date.  Using static
    quoted coupons can materially bias the floating leg and therefore EPE/ENE.
    """
    s = np.asarray(legs["float_start_time"], dtype=float)
    e = np.asarray(legs["float_end_time"], dtype=float)
    tau = np.asarray(legs["float_accrual"], dtype=float)
    index_tau = np.asarray(legs.get("float_index_accrual", legs["float_accrual"]), dtype=float)
    spr = np.asarray(legs["float_spread"], dtype=float)
    fix_t = np.asarray(legs.get("float_fixing_time", s), dtype=float)
    pay_t = np.asarray(legs.get("float_pay_time", e), dtype=float)
    notional = np.asarray(legs.get("float_notional", np.ones_like(s)), dtype=float)
    sign = np.asarray(legs.get("float_sign", np.ones_like(s)), dtype=float)
    quoted_coupon = np.asarray(legs.get("float_coupon", np.zeros_like(s)), dtype=float)
    is_averaged = bool(np.asarray(legs.get("float_is_averaged", False), dtype=bool).any())

    update_times = None if fixing_update_times is None else np.asarray(fixing_update_times, dtype=float)
    update_dates = None if fixing_update_dates is None else tuple(str(x) for x in fixing_update_dates)
    index = None
    if update_times is not None or update_dates is not None:
        if update_times is None or update_dates is None or update_times.shape != (len(update_dates),):
            raise ValueError("fixing update dates and times must be provided with matching lengths")
        if asof_date is None:
            raise ValueError("asof_date is required when applying ORE fixing updates")
        index_name = str(legs.get("float_index", "")).strip().upper()
        tenor = str(legs.get("float_index_tenor", "")).strip().upper()
        period = ql.Period(tenor) if ql is not None and tenor else None
        if period is not None and index_name.startswith("GBP-LIBOR-"):
            index = ql.GBPLibor(period)
        elif period is not None and index_name.startswith("USD-LIBOR-"):
            index = ql.USDLibor(period)
        elif period is not None and index_name.startswith("EUR-EURIBOR-"):
            index = ql.Euribor(period)
    fixing_dates = np.asarray(legs.get("float_fixing_date", []), dtype=object)

    n_cf = s.size
    n_paths = x_paths_on_sim_grid.shape[1]
    out = np.zeros((n_cf, n_paths), dtype=float)

    for i in range(n_cf):
        if tau[i] <= 0.0 or index_tau[i] <= 0.0:
            out[i, :] = quoted_coupon[i]
            continue
        ft = float(fix_t[i])
        g = float(np.asarray(legs.get("float_gearing", np.ones_like(s)), dtype=float)[i])
        if ft <= 1.0e-12:
            ps = float(p0_fwd(max(0.0, float(s[i]))))
            pe = float(p0_fwd(float(e[i])))
            if is_averaged:
                fwd = math.log(max(ps / pe, 1.0e-18)) / float(index_tau[i])
            else:
                fwd = (ps / pe - 1.0) / float(index_tau[i])
            out[i, :] = g * fwd + float(spr[i])
            continue
        fixing_time = ft
        start_time = max(float(s[i]), ft)
        end_time = float(e[i])
        accrual_time = float(index_tau[i])
        fixing_date = str(fixing_dates[i]) if fixing_dates.size == n_cf else ""
        fixing_curve = p0_fwd
        if index is not None and fixing_date and ft > 1.0e-12:
            fixing_ql_date = _ql_date_from_py(_parse_yyyymmdd(fixing_date))
            update_index = None
            for j, update_date in enumerate(update_dates or ()):
                current_fixing_date = index.fixingCalendar().adjust(
                    _ql_date_from_py(_parse_yyyymmdd(update_date)), ql.Following
                )
                if current_fixing_date > fixing_ql_date:
                    update_index = j
                    break
            if update_index is not None:
                update_ql_date = _ql_date_from_py(_parse_yyyymmdd(update_dates[update_index]))
                current_fixing_date = index.fixingCalendar().adjust(update_ql_date, ql.Following)
                value_date = index.valueDate(current_fixing_date)
                maturity_date = index.maturityDate(value_date)
                asof = _parse_yyyymmdd(asof_date)
                fixing_time = float(update_times[update_index])
                start_time = _time_from_dates(
                    asof, date(value_date.year(), value_date.month(), value_date.dayOfMonth()), model_day_counter
                )
                end_time = _time_from_dates(
                    asof, date(maturity_date.year(), maturity_date.month(), maturity_date.dayOfMonth()), model_day_counter
                )
                accrual_time = float(index.dayCounter().yearFraction(value_date, maturity_date))
                if target_forward_curve is not None:
                    fixing_curve = target_forward_curve

        x_fix = interpolate_path_grid(sim_times, x_paths_on_sim_grid, fixing_time)[0, :]
        p_ft_f = float(fixing_curve(fixing_time))
        s_eff = max(start_time, fixing_time)
        if (scenario_node_tenors is not None and scenario_interpolation_tenors is not None
                and scenario_curve_day_counter and index is not None and update_index is not None):
            # FixingManager requests the index on the *updated scenario market*.
            # That market rebuilds a log-linear curve from simulated tenor-node
            # quotes; querying the model-implied target directly biases locked
            # coupons whenever the fixing period falls between those nodes.
            process_index = int(np.searchsorted(sim_times, fixing_time))
            if (process_index >= len(sim_times)
                    or abs(float(sim_times[process_index]) - fixing_time) > 1.0e-10):
                raise ValueError("fixing update date is not on the scenario process grid")
            node_offsets = np.asarray(scenario_node_tenors[process_index], dtype=float)
            knots = np.concatenate(([0.0], np.asarray(scenario_interpolation_tenors, dtype=float)))
            node_maturities = fixing_time + node_offsets
            node_dfs = np.stack([
                np.asarray(model.discount_bond(
                    fixing_time, float(t), x_fix, p_ft_f, float(fixing_curve(float(t)))
                ), dtype=float)
                for t in node_maturities
            ])
            log_dfs = np.vstack((np.zeros((1, n_paths)), np.log(np.maximum(node_dfs, 1.0e-18))))

            def scenario_df(query_date: date) -> np.ndarray:
                offset = max(0.0, _year_fraction(
                    date(update_ql_date.year(), update_ql_date.month(), update_ql_date.dayOfMonth()),
                    query_date, scenario_curve_day_counter,
                ))
                right = min(max(int(np.searchsorted(knots, offset, side="right")), 1), len(knots) - 1)
                left = right - 1
                weight = (offset - knots[left]) / (knots[right] - knots[left])
                return np.exp(log_dfs[left] + weight * (log_dfs[right] - log_dfs[left]))

            value_py = date(value_date.year(), value_date.month(), value_date.dayOfMonth())
            maturity_py = date(maturity_date.year(), maturity_date.month(), maturity_date.dayOfMonth())
            p_t_s_f = scenario_df(value_py)
            p_t_e_f = scenario_df(maturity_py)
        else:
            p_t_s_f = model.discount_bond(fixing_time, s_eff, x_fix, p_ft_f, float(fixing_curve(s_eff)))
            p_t_e_f = model.discount_bond(fixing_time, end_time, x_fix, p_ft_f, float(fixing_curve(end_time)))
        if is_averaged:
            fwd_path = np.log(np.clip(p_t_s_f / p_t_e_f, 1.0e-18, None)) / accrual_time
        else:
            fwd_path = (p_t_s_f / p_t_e_f - 1.0) / accrual_time
        out[i, :] = g * fwd_path + float(spr[i])
    return out


def calibrate_float_spreads_from_coupon(
    legs: Dict[str, np.ndarray],
    p0_fwd: Callable[[float], float],
    t0: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Return a copy of legs with float_spread inferred from flow coupons at t0.

    For each future coupon i:
      spread_i = coupon_i - gearing_i * (P_f(t0,s_i)/P_f(t0,e_i)-1)/tau_i

    This is useful when ORE has exported an all-in coupon but the Python pricer wants
    a clean explicit spread component for dual-curve revaluation.
    """
    out = {k: np.array(v, copy=True) for k, v in legs.items()}
    spread = np.array(out.get("float_spread", np.zeros_like(out["float_accrual"])), copy=True, dtype=float)
    coupons = np.asarray(out.get("float_coupon", np.zeros_like(out["float_accrual"])), dtype=float)
    gearing = np.asarray(out.get("float_gearing", np.ones_like(out["float_accrual"])), dtype=float)
    out["float_coupon"] = coupons.copy()

    for i in range(spread.size):
        s = float(out["float_start_time"][i])
        e = float(out["float_end_time"][i])
        tau = float(out["float_accrual"][i])
        index_tau = float(np.asarray(out.get("float_index_accrual", out["float_accrual"]), dtype=float)[i])
        if e <= t0 + 1e-12 or tau <= 0.0 or index_tau <= 0.0:
            continue
        ps = float(p0_fwd(max(t0, s)))
        pe = float(p0_fwd(e))
        if not np.isfinite(ps) or not np.isfinite(pe) or pe == 0.0:
            continue
        fwd0 = (ps / pe - 1.0) / index_tau
        if not np.isfinite(fwd0):
            continue
        coupon_i = float(coupons[i])
        if np.isfinite(coupon_i) and abs(coupon_i) > 0.0:
            spread[i] = coupon_i - float(gearing[i]) * fwd0
        if not np.isfinite(spread[i]):
            spread[i] = 0.0
        out["float_coupon"][i] = float(gearing[i]) * fwd0 + spread[i]

    out["float_spread"] = spread
    return out


def apply_parallel_float_spread_shift_to_match_npv(
    legs: Dict[str, np.ndarray],
    p0_disc: Callable[[float], float],
    target_npv: float,
    t0: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Return a copy of legs with a parallel spread shift so t0 PV matches target_npv.

    In reconciliation exercises this is a practical way to absorb small convention or
    curve-construction differences relative to ORE into a single deterministic spread
    adjustment.
    """
    out = {k: np.array(v, copy=True) for k, v in legs.items()}

    node_tenors = np.asarray(out.get("node_tenors", np.array([], dtype=float)), dtype=float)

    def df_pay(T: float) -> float:
        if node_tenors.size == 0:
            return float(p0_disc(T))
        grid = t0 + node_tenors
        vals = np.asarray([p0_disc(t) for t in grid], dtype=float)
        if T <= t0 + 1.0e-14:
            return 1.0
        if T <= grid[0]:
            return float(p0_disc(T))
        logv = np.log(np.clip(vals, 1.0e-18, None))
        if T >= grid[-1]:
            t1, t2 = grid[-2], grid[-1]
            slope = (logv[-1] - logv[-2]) / max(t2 - t1, 1.0e-12)
            return float(np.exp(logv[-1] + slope * (T - t2)))
        j = int(np.searchsorted(grid, T, side="right"))
        t1, t2 = grid[j - 1], grid[j]
        w = (T - t1) / max(t2 - t1, 1.0e-12)
        return float(np.exp((1.0 - w) * logv[j - 1] + w * logv[j]))

    # Rebuild a deterministic t0 PV from the current leg setup, then solve the
    # one-dimensional shift that makes the helper trade line up with the target PV.
    mask_f = out["fixed_pay_time"] > t0 + 1e-12
    pv_fixed = float(np.sum(out["fixed_amount"][mask_f] * np.array([df_pay(T) for T in out["fixed_pay_time"][mask_f]])))

    mask_l = out["float_pay_time"] > t0 + 1e-12
    if not np.any(mask_l):
        return out

    s = out["float_start_time"][mask_l]
    e = out["float_end_time"][mask_l]
    tau = out["float_accrual"][mask_l]
    sign = out["float_sign"][mask_l]
    n = out["float_notional"][mask_l]
    spr = out["float_spread"][mask_l]
    df_pay_arr = np.array([df_pay(T) for T in out["float_pay_time"][mask_l]])

    fwd = np.array([(p0_disc(si) / p0_disc(ei) - 1.0) / ti for si, ei, ti in zip(s, e, tau)], dtype=float)
    pv_float = float(np.sum(sign * n * (fwd + spr) * tau * df_pay_arr))
    pv_curr = pv_fixed + pv_float

    denom = float(np.sum(sign * n * tau * df_pay_arr))
    if abs(denom) < 1.0e-16:
        return out

    shift = (target_npv - pv_curr) / denom
    out["float_spread"][mask_l] = out["float_spread"][mask_l] + shift
    return out


def par_rate_from_trade(model, p0, fixed_dates, float_dates, trade_def) -> float:
    x0_vec = np.array([0.0])
    notional_fixed = trade_def["SwapData"]["LegData"][0]["Notional"]
    pv01_0 = notional_fixed * np.sum(accruals_from_dates(fixed_dates, 0.0) * np.array([p0(T) for T in fixed_dates]))
    float_pv_0 = payer_swap_npv_at_time(model, p0, fixed_dates, float_dates, 0.0, x0_vec, 0.0, trade_def)[0]
    return float(float_pv_0 / pv01_0)


def parse_lgm_params_from_simulation_xml(simulation_xml: str, ccy_key: str = "EUR") -> Dict[str, object]:
    """Extract LGM parameterization from an ORE simulation config.

    This reads the same calibration template data ORE uses before calibration, not
    necessarily the final calibrated parameters.
    """
    root = ET.parse(simulation_xml).getroot()
    models = root.find("./CrossAssetModel/InterestRateModels")
    if models is None:
        raise ValueError("simulation xml is missing CrossAssetModel/InterestRateModels")

    node = models.find(f"./LGM[@ccy='{ccy_key}']")
    if node is None:
        node = models.find("./LGM[@ccy='default']")
    if node is None:
        raise ValueError(f"no LGM node found for ccy '{ccy_key}' or 'default'")

    vol_node = node.find("./Volatility")
    rev_node = node.find("./Reversion")
    trans_node = node.find("./ParameterTransformation")
    if vol_node is None or rev_node is None or trans_node is None:
        raise ValueError("LGM node is missing Volatility/Reversion/ParameterTransformation blocks")

    def parse_grid(txt: Optional[str]) -> np.ndarray:
        txt = (txt or "").strip()
        if not txt:
            return np.array([], dtype=float)
        return np.asarray([float(x.strip()) for x in txt.split(",") if x.strip()], dtype=float)

    alpha_times = parse_grid(vol_node.findtext("./TimeGrid"))
    alpha_vals = parse_grid(vol_node.findtext("./InitialValue"))
    kappa_times = parse_grid(rev_node.findtext("./TimeGrid"))
    kappa_vals = parse_grid(rev_node.findtext("./InitialValue"))
    # ORE's ``ShiftHorizon`` is a calibration-basket configuration parameter, not
    # an additive shift to the LGM bond-loading function H(t). The lightweight
    # Python LGM kernel only supports the latter concept, so keep it at zero here.
    shift = 0.0
    scaling = float((trans_node.findtext("./Scaling") or "1").strip())

    calibrate_vol = (vol_node.findtext("./Calibrate") or "N").strip().upper() == "Y"
    calibrate_kappa = (rev_node.findtext("./Calibrate") or "N").strip().upper() == "Y"

    return {
        "alpha_times": alpha_times,
        "alpha_values": alpha_vals,
        "kappa_times": kappa_times,
        "kappa_values": kappa_vals,
        "shift": shift,
        "scaling": scaling,
        "calibrate_vol": calibrate_vol,
        "calibrate_kappa": calibrate_kappa,
    }


def parse_lgm_params_from_calibration_xml(calibration_xml: str, ccy_key: str = "EUR") -> Dict[str, object]:
    """Extract calibrated LGM parameters from ORE calibration.xml (CrossAssetModelData).

    Use this when you want the post-calibration numbers produced by ORE rather than
    the starting configuration from the simulation XML.
    """
    root = ET.parse(calibration_xml).getroot()
    models = root.find("./InterestRateModels")
    if models is None:
        raise ValueError("calibration.xml is missing InterestRateModels")

    node = models.find(f"./LGM[@key='{ccy_key}']")
    if node is None:
        # Some files may still use ccy attribute.
        node = models.find(f"./LGM[@ccy='{ccy_key}']")
    if node is None:
        raise ValueError(f"no LGM node found for key '{ccy_key}' in calibration xml")

    vol_node = node.find("./Volatility")
    rev_node = node.find("./Reversion")
    trans_node = node.find("./ParameterTransformation")
    if vol_node is None or rev_node is None or trans_node is None:
        raise ValueError("LGM node is missing Volatility/Reversion/ParameterTransformation blocks")

    def parse_grid(txt: Optional[str]) -> np.ndarray:
        txt = (txt or "").strip()
        if not txt:
            return np.array([], dtype=float)
        return np.asarray([float(x.strip()) for x in txt.split(",") if x.strip()], dtype=float)

    alpha_times = parse_grid(vol_node.findtext("./TimeGrid"))
    alpha_vals = parse_grid(vol_node.findtext("./InitialValue"))
    kappa_times = parse_grid(rev_node.findtext("./TimeGrid"))
    kappa_vals = parse_grid(rev_node.findtext("./InitialValue"))
    # ``ShiftHorizon`` in ORE calibration output is not the same object as the
    # additive H(t) shift used by the Python kernel, so do not feed it through.
    shift = 0.0
    scaling = float((trans_node.findtext("./Scaling") or "1").strip())

    return {
        "alpha_times": alpha_times,
        "alpha_values": alpha_vals,
        "kappa_times": kappa_times,
        "kappa_values": kappa_vals,
        "shift": shift,
        "scaling": scaling,
        "calibrate_vol": False,
        "calibrate_kappa": False,
    }


_TENOR_RE = re.compile(r"^([0-9]+)([YMWD])$")


def _tenor_to_years(tenor: str) -> float:
    m = _TENOR_RE.match(tenor.strip().upper())
    if m is None:
        raise ValueError(f"unsupported tenor '{tenor}'")
    n = float(m.group(1))
    unit = m.group(2)
    if unit == "Y":
        return n
    if unit == "M":
        return n / 12.0
    if unit == "W":
        return n / 52.0
    return n / 365.0


def load_ore_default_curve_inputs(
    todaysmarket_xml: str,
    market_data_file: str,
    cpty_name: str = "CPTY_A",
) -> Dict[str, object]:
    """Load hazard/recovery inputs for a named counterparty from ORE market data files.

    This parses the ORE market-data naming convention for default curves and returns
    arrays suitable for the lightweight survival-probability helper below.
    """
    tm_root = ET.parse(todaysmarket_xml).getroot()
    dcurves = tm_root.find("./DefaultCurves[@id='default']")
    if dcurves is None:
        raise ValueError("todaysmarket.xml missing DefaultCurves id='default'")
    mapping = {n.attrib.get("name", ""): (n.text or "").strip() for n in dcurves.findall("./DefaultCurve")}
    if cpty_name not in mapping:
        raise ValueError(f"default curve mapping for '{cpty_name}' not found in todaysmarket.xml")

    dc_handle = mapping[cpty_name]
    dc = dc_handle.split("/")
    if len(dc) < 3:
        raise ValueError(f"unexpected default curve handle '{dc_handle}'")

    ccy = str(dc[1]).strip().upper() or None
    suffix = str(dc[-1]).strip()
    aliases = []
    seniority_hint = None
    tier_hint = None

    def _append_alias(value: Optional[str]) -> None:
        text = str(value or "").strip()
        if text and text not in aliases:
            aliases.append(text)

    canonical_ref_name = suffix
    if suffix.startswith("RED:"):
        canonical_ref_name = suffix[len("RED:") :]
    _append_alias(canonical_ref_name)
    _append_alias(suffix)

    legacy = re.match(r"(.+)_([A-Z0-9_]+)_([A-Z]{3})$", suffix)
    if legacy is not None:
        canonical_ref_name = legacy.group(1)
        _append_alias(legacy.group(1))
        seniority_hint = legacy.group(2)
        ccy = legacy.group(3)

    if "|" in suffix:
        parts = [x.strip() for x in suffix.split("|")]
        if len(parts) >= 3:
            ref_token = parts[0]
            if ref_token.startswith("RED:"):
                ref_token = ref_token[len("RED:") :]
            canonical_ref_name = ref_token
            _append_alias(ref_token)
            seniority_hint = parts[1] or seniority_hint
            ccy = (parts[2] or ccy or "").upper() or ccy
            if len(parts) >= 4:
                tier_hint = parts[3] or tier_hint

    ref_name = canonical_ref_name

    def _match_credit_key(parts: list[str], *, want_tenor: bool) -> tuple[bool, Optional[str], Optional[str], Optional[str], Optional[float]]:
        if not parts:
            return False, None, None, None, None
        tenor = None
        body = parts
        if want_tenor:
            if len(parts) < 2:
                return False, None, None, None, None
            tenor = _tenor_to_years(parts[-1])
            body = parts[:-1]
        if not body:
            return False, None, None, None, tenor
        ref_token = body[0]
        if ref_token not in aliases:
            return False, None, None, None, tenor
        tail = body[1:]
        if ccy is not None and ccy not in [x.upper() for x in tail]:
            return False, None, None, None, tenor
        if seniority_hint is not None and seniority_hint not in [x.upper() for x in tail]:
            return False, None, None, None, tenor
        if tier_hint is not None and tier_hint not in [x.upper() for x in tail]:
            return False, None, None, None, tenor
        return True, seniority_hint, ccy, tier_hint, tenor

    hazard_points = []
    cds_points = []
    recovery = None
    matched_seniority = seniority_hint
    matched_tier = tier_hint
    matched_ccy = ccy
    with open(market_data_file, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) < 3:
                continue
            key = toks[1]
            val = float(toks[2])
            key_parts = key.split("/")
            if key_parts[:2] == ["RECOVERY_RATE", "RATE"]:
                ok, sen, ccy_match, tier, _ = _match_credit_key(key_parts[2:], want_tenor=False)
                if not ok:
                    continue
                recovery = val
                matched_seniority = sen or matched_seniority
                matched_ccy = ccy_match or matched_ccy
                matched_tier = tier or matched_tier
            elif key_parts[:2] == ["HAZARD_RATE", "RATE"]:
                ok, sen, ccy_match, tier, tenor = _match_credit_key(key_parts[2:], want_tenor=True)
                if ok and tenor is not None:
                    hazard_points.append((tenor, val))
                    matched_seniority = sen or matched_seniority
                    matched_ccy = ccy_match or matched_ccy
                    matched_tier = tier or matched_tier
            elif key_parts[:2] == ["CDS", "CREDIT_SPREAD"]:
                ok, sen, ccy_match, tier, tenor = _match_credit_key(key_parts[2:], want_tenor=True)
                if ok and tenor is not None:
                    cds_points.append((tenor, val))
                    matched_seniority = sen or matched_seniority
                    matched_ccy = ccy_match or matched_ccy
                    matched_tier = tier or matched_tier

    if recovery is None:
        raise ValueError(
            f"recovery not found for default curve handle '{dc_handle}' using aliases {aliases}"
        )
    if not hazard_points and cds_points:
        # ORE builds a default term structure from CDS spreads plus recovery.
        # For the lightweight Python path we use the same first-order flat-hazard
        # approximation per pillar: lambda ~= spread / LGD.
        lgd = max(1.0 - float(recovery), 1.0e-12)
        hazard_points = sorted((t, s / lgd) for t, s in cds_points)
    if not hazard_points:
        raise ValueError(
            f"hazard curve points not found for default curve handle '{dc_handle}' using aliases {aliases}"
        )
    hazard_points = sorted(hazard_points, key=lambda p: p[0])
    times = np.asarray([p[0] for p in hazard_points], dtype=float)
    hazard = np.asarray([p[1] for p in hazard_points], dtype=float)
    return {
        "counterparty": cpty_name,
        "curve_handle": dc_handle,
        "reference_name": ref_name,
        "seniority": matched_seniority,
        "ccy": matched_ccy,
        "tier": matched_tier,
        "recovery": float(recovery),
        "hazard_times": times,
        "hazard_rates": hazard,
    }


def survival_probability_from_hazard(
    times: np.ndarray,
    hazard_times: np.ndarray,
    hazard_rates: np.ndarray,
) -> np.ndarray:
    """Piecewise-flat hazard survival probabilities at requested times.

    ORE default curves are typically represented as pillar tenors with piecewise-flat
    hazards between pillars; this helper reproduces that simple survival construction.
    """
    t = np.asarray(times, dtype=float)
    if np.any(t < 0.0):
        raise ValueError("times must be non-negative")
    if np.any(np.diff(hazard_times) < 0.0):
        raise ValueError("hazard_times must be non-decreasing")
    if hazard_times.size != hazard_rates.size:
        raise ValueError("hazard_times and hazard_rates must have same size")
    if hazard_times.size == 0:
        raise ValueError("hazard curve is empty")

    knots = np.concatenate(([0.0], hazard_times))
    lambdas = np.asarray(hazard_rates, dtype=float)
    out = np.empty_like(t)
    for i, x in enumerate(t):
        acc = 0.0
        for j in range(lambdas.size):
            a = knots[j]
            b = min(x, knots[j + 1])
            if b > a:
                acc += lambdas[j] * (b - a)
            if x <= knots[j + 1]:
                break
        if x > knots[-1]:
            acc += lambdas[-1] * (x - knots[-1])
        out[i] = np.exp(-acc)
    return out


def average_hazard_from_survival_probabilities(
    node_times: np.ndarray,
    survival_probabilities: np.ndarray,
) -> np.ndarray:
    """Return ORE-style averaged hazards h(t) = -log(S(t)) / t at node times."""
    times = np.asarray(node_times, dtype=float)
    surv = np.asarray(survival_probabilities, dtype=float)
    if times.ndim != 1 or surv.ndim != 1 or times.size != surv.size:
        raise ValueError("node_times and survival_probabilities must be 1D arrays of equal size")
    if times.size == 0:
        raise ValueError("survival curve is empty")
    if np.any(times <= 0.0):
        raise ValueError("node_times must be strictly positive")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("node_times must be strictly increasing")
    if np.any(surv <= 0.0) or np.any(surv > 1.0):
        raise ValueError("survival probabilities must be in (0, 1]")
    return -np.log(np.clip(surv, 1.0e-18, 1.0)) / times


def survival_probabilities_from_average_hazard(
    node_times: np.ndarray,
    average_hazard_rates: np.ndarray,
) -> np.ndarray:
    """Return survival nodes S(t) = exp(-h(t) * t) from averaged hazards."""
    times = np.asarray(node_times, dtype=float)
    hazards = np.asarray(average_hazard_rates, dtype=float)
    if times.ndim != 1 or hazards.ndim != 1 or times.size != hazards.size:
        raise ValueError("node_times and average_hazard_rates must be 1D arrays of equal size")
    if np.any(times <= 0.0):
        raise ValueError("node_times must be strictly positive")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("node_times must be strictly increasing")
    return np.exp(-hazards * times)


def build_survival_probability_curve_from_nodes(
    node_times: np.ndarray,
    survival_probabilities: np.ndarray,
    extrapolation: str = "flat_zero",
) -> Callable[[float], float]:
    """Build an ORE-style survival curve from survival nodes.

    ORE scenario credit curves are represented as SurvivalProbabilityCurve<LogLinear>
    in scenario sim market. This helper reproduces that behavior:
    - loglinear interpolation in survival probability between nodes
    - `flat_zero`: constant averaged hazard beyond the last node
    - `flat_fwd`: constant forward hazard beyond the last interval
    """
    times = np.asarray(node_times, dtype=float)
    surv = np.asarray(survival_probabilities, dtype=float)
    if times.ndim != 1 or surv.ndim != 1 or times.size != surv.size:
        raise ValueError("node_times and survival_probabilities must be 1D arrays of equal size")
    if times.size == 0:
        raise ValueError("survival curve is empty")
    if np.any(times <= 0.0):
        raise ValueError("node_times must be strictly positive")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("node_times must be strictly increasing")
    if np.any(surv <= 0.0) or np.any(surv > 1.0):
        raise ValueError("survival probabilities must be in (0, 1]")

    log_surv = np.log(np.clip(surv, 1.0e-18, 1.0))
    avg_hazard = average_hazard_from_survival_probabilities(times, surv)
    if times.size > 1:
        last_fwd_hazard = -(log_surv[-1] - log_surv[-2]) / max(times[-1] - times[-2], 1.0e-12)
    else:
        last_fwd_hazard = avg_hazard[-1]
    mode = str(extrapolation).strip().lower()

    def curve(t: float) -> float:
        tt = max(float(t), 0.0)
        if tt <= 1.0e-12:
            return 1.0
        if tt <= times[0]:
            return float(np.exp(-avg_hazard[0] * tt))
        if tt < times[-1]:
            return float(np.exp(interpolate_linear_flat(tt, times, log_surv)))
        if mode == "flat_fwd":
            return float(np.exp(log_surv[-1] - last_fwd_hazard * (tt - times[-1])))
        return float(np.exp(-avg_hazard[-1] * tt))

    return curve


def aggregate_exposure_profile_from_npv_paths(npv_paths: np.ndarray) -> Dict[str, np.ndarray]:
    """Return EE/EPE/ENE profiles from pathwise NPV matrix [n_times, n_paths].

    The ENE convention here is positive magnitude:
      ENE(t) = E[max(-V(t), 0)].
    """
    v = np.asarray(npv_paths, dtype=float)
    if v.ndim != 2:
        raise ValueError("npv_paths must be 2D [n_times, n_paths]")
    return {
        "ee": np.mean(v, axis=1),
        "epe": np.mean(np.maximum(v, 0.0), axis=1),
        "ene": np.mean(np.maximum(-v, 0.0), axis=1),
    }


def deflate_lgm_npv_paths(
    model,
    p0_disc: Callable[[float], float],
    times: np.ndarray,
    x_paths: np.ndarray,
    npv_paths: np.ndarray,
) -> np.ndarray:
    """Return ORE-style numeraire-deflated LGM NPVs on a common simulation grid.

    ORE's XVA cube stores base-ccy NPVs divided by the simulation numeraire. This
    helper applies the same transformation to raw Python LGM NPVs:

      deflated_npv(t) = npv(t) / N(t)

    where ``N(t)`` is the LGM numeraire under ``p0_disc``.
    """
    t = np.asarray(times, dtype=float)
    x = np.asarray(x_paths, dtype=float)
    v = np.asarray(npv_paths, dtype=float)
    if t.ndim != 1:
        raise ValueError("times must be one-dimensional")
    if x.ndim != 2 or v.ndim != 2:
        raise ValueError("x_paths and npv_paths must be 2D [n_times, n_paths]")
    if x.shape != v.shape:
        raise ValueError("x_paths and npv_paths must have the same shape")
    if x.shape[0] != t.size:
        raise ValueError("times length must match the first dimension of x_paths/npv_paths")

    out = np.empty_like(v, dtype=float)
    for i, ti in enumerate(t):
        out[i, :] = v[i, :] / model.numeraire_lgm(float(ti), x[i, :], p0_disc)
    return out


def compute_xva_from_exposure_profile(
    times: np.ndarray,
    epe: np.ndarray,
    ene: np.ndarray,
    discount: np.ndarray,
    survival_cpty: np.ndarray,
    survival_own: np.ndarray,
    recovery_cpty: float = 0.40,
    recovery_own: float = 0.40,
    funding_spread: float = 0.0,
    exposure_discounting: str = "discount_curve",
    funding_discount_borrow: Optional[np.ndarray] = None,
    funding_discount_lend: Optional[np.ndarray] = None,
    funding_discount_ois: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray | float]:
    """Compute unilateral CVA/DVA/FVA and incremental terms on one exposure grid."""
    t = np.asarray(times, dtype=float)
    epe_arr = np.asarray(epe, dtype=float)
    ene_arr = np.asarray(ene, dtype=float)
    df = np.asarray(discount, dtype=float)
    q_c = np.asarray(survival_cpty, dtype=float)
    q_b = np.asarray(survival_own, dtype=float)

    if not (t.shape == epe_arr.shape == ene_arr.shape == df.shape == q_c.shape == q_b.shape):
        raise ValueError("times/epe/ene/discount/survivals must share the same 1D shape")
    if t.ndim != 1:
        raise ValueError("times must be one-dimensional")
    if t.size < 2:
        raise ValueError("need at least two time points")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be strictly increasing")

    mode = str(exposure_discounting).strip().lower()
    if mode not in ("discount_curve", "numeraire_deflated"):
        raise ValueError("exposure_discounting must be 'discount_curve' or 'numeraire_deflated'")

    lgd_c = 1.0 - float(recovery_cpty)
    lgd_b = 1.0 - float(recovery_own)
    f_spread = float(funding_spread)

    dt = np.diff(t)
    dpd_c = np.zeros_like(t)
    dpd_b = np.zeros_like(t)
    dpd_c[1:] = np.clip(q_c[:-1] - q_c[1:], 0.0, None)
    dpd_b[1:] = np.clip(q_b[:-1] - q_b[1:], 0.0, None)

    discount_weight = df if mode == "discount_curve" else np.ones_like(df)

    cva_terms = np.zeros_like(t)
    dva_terms = np.zeros_like(t)
    fva_terms = np.zeros_like(t)
    fba_terms = np.zeros_like(t)
    fca_terms = np.zeros_like(t)
    cva_terms[1:] = lgd_c * discount_weight[1:] * epe_arr[1:] * dpd_c[1:]
    dva_terms[1:] = lgd_b * discount_weight[1:] * ene_arr[1:] * dpd_b[1:]
    if funding_discount_borrow is not None or funding_discount_lend is not None or funding_discount_ois is not None:
        if funding_discount_borrow is None or funding_discount_lend is None or funding_discount_ois is None:
            raise ValueError(
                "funding_discount_borrow, funding_discount_lend and funding_discount_ois must be provided together"
            )
        df_b = np.asarray(funding_discount_borrow, dtype=float)
        df_l = np.asarray(funding_discount_lend, dtype=float)
        df_o = np.asarray(funding_discount_ois, dtype=float)
        if not (df_b.shape == df_l.shape == df_o.shape == t.shape):
            raise ValueError("funding discount arrays must share the same 1D shape as times")
        surv_joint = q_c[:-1] * q_b[:-1]
        dcf_borrow = df_b[:-1] / df_b[1:] - df_o[:-1] / df_o[1:]
        dcf_lend = df_l[:-1] / df_l[1:] - df_o[:-1] / df_o[1:]
        fca_terms[1:] = surv_joint * epe_arr[1:] * dcf_borrow
        fba_terms[1:] = surv_joint * ene_arr[1:] * dcf_lend
        fva_terms = fba_terms + fca_terms
    else:
        fva_terms[1:] = f_spread * discount_weight[1:] * epe_arr[1:] * dt

    cva = float(np.sum(cva_terms))
    dva = float(np.sum(dva_terms))
    fba = float(np.sum(fba_terms))
    fca = float(np.sum(fca_terms))
    fva = float(np.sum(fva_terms))
    return {
        "dt": dt,
        "dpd_cpty": dpd_c,
        "dpd_own": dpd_b,
        "cva_terms": cva_terms,
        "dva_terms": dva_terms,
        "fba_terms": fba_terms,
        "fca_terms": fca_terms,
        "fva_terms": fva_terms,
        "cva": cva,
        "dva": dva,
        "fba": fba,
        "fca": fca,
        "fva": fva,
        "xva_total": float(cva - dva + fva),
    }


def compute_xva_from_npv_paths(
    times: np.ndarray,
    npv_paths: np.ndarray,
    discount: np.ndarray,
    survival_cpty: np.ndarray,
    survival_own: np.ndarray,
    recovery_cpty: float = 0.40,
    recovery_own: float = 0.40,
    funding_spread: float = 0.0,
    exposure_discounting: str = "discount_curve",
    funding_discount_borrow: Optional[np.ndarray] = None,
    funding_discount_lend: Optional[np.ndarray] = None,
    funding_discount_ois: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray | float]:
    """Compute EE/EPE/ENE and XVA stack from one pathwise netting set matrix."""
    exp = aggregate_exposure_profile_from_npv_paths(npv_paths)
    xva = compute_xva_from_exposure_profile(
        times=times,
        epe=exp["epe"],
        ene=exp["ene"],
        discount=discount,
        survival_cpty=survival_cpty,
        survival_own=survival_own,
        recovery_cpty=recovery_cpty,
        recovery_own=recovery_own,
        funding_spread=funding_spread,
        exposure_discounting=exposure_discounting,
        funding_discount_borrow=funding_discount_borrow,
        funding_discount_lend=funding_discount_lend,
        funding_discount_ois=funding_discount_ois,
    )
    return {**exp, **xva}


def aggregate_portfolio_npv_paths(
    npv_paths_by_trade: Mapping[str, np.ndarray],
    trade_to_netting_set: Optional[Mapping[str, str]] = None,
) -> Dict[str, Dict[str, np.ndarray] | np.ndarray]:
    """Aggregate trade path matrices into netting-set matrices and total portfolio."""
    if not npv_paths_by_trade:
        raise ValueError("npv_paths_by_trade must not be empty")

    cache_key = (
        tuple(
            sorted(
                (trade_id, id(mat), np.asarray(mat).shape)
                for trade_id, mat in npv_paths_by_trade.items()
            )
        ),
        tuple(sorted(trade_to_netting_set.items())) if trade_to_netting_set is not None else None,
    )
    cached = _PORTFOLIO_AGGREGATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    ref_shape: Optional[Tuple[int, int]] = None
    by_ns: Dict[str, np.ndarray] = {}
    for trade_id, mat in npv_paths_by_trade.items():
        arr = np.asarray(mat, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"trade '{trade_id}' path matrix must be 2D [n_times, n_paths]")
        if ref_shape is None:
            ref_shape = arr.shape
        elif arr.shape != ref_shape:
            raise ValueError(f"trade '{trade_id}' has shape {arr.shape}, expected {ref_shape}")

        ns = "PORTFOLIO"
        if trade_to_netting_set is not None:
            ns = str(trade_to_netting_set.get(trade_id, "PORTFOLIO"))

        if ns not in by_ns:
            by_ns[ns] = np.zeros_like(arr)
        by_ns[ns] += arr

    portfolio = np.zeros(ref_shape, dtype=float)  # type: ignore[arg-type]
    for arr in by_ns.values():
        portfolio += arr
    out = {"by_netting_set": by_ns, "portfolio": portfolio}
    if len(_PORTFOLIO_AGGREGATION_CACHE) >= _ARRAY_CACHE_MAX_ITEMS:
        _PORTFOLIO_AGGREGATION_CACHE.pop(next(iter(_PORTFOLIO_AGGREGATION_CACHE)))
    _PORTFOLIO_AGGREGATION_CACHE[cache_key] = out
    return out


def compute_portfolio_xva_from_trade_paths(
    times: np.ndarray,
    npv_paths_by_trade: Mapping[str, np.ndarray],
    discount: np.ndarray,
    survival_cpty: np.ndarray,
    survival_own: np.ndarray,
    recovery_cpty: float = 0.40,
    recovery_own: float = 0.40,
    funding_spread: float = 0.0,
    trade_to_netting_set: Optional[Mapping[str, str]] = None,
) -> Dict[str, object]:
    """Compute netting-set and portfolio XVA from trade-level path matrices."""
    agg = aggregate_portfolio_npv_paths(npv_paths_by_trade, trade_to_netting_set=trade_to_netting_set)
    by_ns = agg["by_netting_set"]
    if not isinstance(by_ns, dict):
        raise ValueError("internal aggregation error: expected netting-set mapping")

    ns_out: Dict[str, Dict[str, np.ndarray | float]] = {}
    cva_sum = 0.0
    dva_sum = 0.0
    fva_sum = 0.0
    for ns, mat in by_ns.items():
        pack = compute_xva_from_npv_paths(
            times=times,
            npv_paths=mat,
            discount=discount,
            survival_cpty=survival_cpty,
            survival_own=survival_own,
            recovery_cpty=recovery_cpty,
            recovery_own=recovery_own,
            funding_spread=funding_spread,
        )
        ns_out[ns] = pack
        cva_sum += float(pack["cva"])
        dva_sum += float(pack["dva"])
        fva_sum += float(pack["fva"])

    portfolio_paths = np.asarray(agg["portfolio"], dtype=float)
    portfolio_pack = compute_xva_from_npv_paths(
        times=times,
        npv_paths=portfolio_paths,
        discount=discount,
        survival_cpty=survival_cpty,
        survival_own=survival_own,
        recovery_cpty=recovery_cpty,
        recovery_own=recovery_own,
        funding_spread=funding_spread,
    )
    return {
        "by_netting_set": ns_out,
        "portfolio": portfolio_pack,
        "sum_by_netting_set": {
            "cva": cva_sum,
            "dva": dva_sum,
            "fva": fva_sum,
            "xva_total": float(cva_sum - dva_sum + fva_sum),
        },
    }
