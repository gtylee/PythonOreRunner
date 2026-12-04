"""Small, deterministic helpers for comparing AAD rows with native ORE risk rows.

The comparison deliberately consumes exported rows instead of loading ORE's
Output directory. AAD and native runs can therefore be generated independently
and retained as ordinary CSV artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Mapping


@dataclass(frozen=True)
class RiskComparison:
    factor: str
    aad: float
    native: float
    absolute_difference: float
    relative_difference: float
    same_sign: bool


def compare_factor_rows(
    aad_rows: Iterable[tuple[str, float]],
    native_rows: Iterable[tuple[str, float]],
    *,
    factor_map: Mapping[str, str] | None = None,
    relative_floor: float = 1.0,
) -> list[RiskComparison]:
    """Match signed risk values by factor and return absolute/relative errors.

    ``factor_map`` maps AAD factor names to native ORE factor names when the
    tools use different labels. Relative error is scaled by ``max(abs(native),
    relative_floor)`` so small Greeks remain interpretable.
    """
    if not isfinite(relative_floor) or relative_floor <= 0.0:
        raise ValueError("relative_floor must be finite and positive")
    aad = _unique_values(aad_rows, "AAD")
    native = _unique_values(native_rows, "native ORE")
    aliases = dict(factor_map or {})
    out: list[RiskComparison] = []
    missing: list[str] = []
    for factor, value in aad.items():
        native_factor = aliases.get(factor, factor)
        if native_factor not in native:
            missing.append(f"{factor} -> {native_factor}")
            continue
        reference = native[native_factor]
        difference = value - reference
        out.append(
            RiskComparison(
                factor=factor,
                aad=value,
                native=reference,
                absolute_difference=abs(difference),
                relative_difference=abs(difference) / max(abs(reference), relative_floor),
                same_sign=(value == 0.0 or reference == 0.0 or (value > 0) == (reference > 0)),
            )
        )
    if missing:
        raise ValueError("native ORE factors missing for: " + ", ".join(missing))
    return out


def _unique_values(rows: Iterable[tuple[str, float]], label: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for factor, raw_value in rows:
        factor = str(factor).strip()
        value = float(raw_value)
        if not factor or not isfinite(value):
            raise ValueError(f"{label} rows need non-empty factors and finite values")
        if factor in values:
            raise ValueError(f"duplicate {label} factor: {factor}")
        values[factor] = value
    if not values:
        raise ValueError(f"no {label} risk rows were supplied")
    return values


__all__ = ["RiskComparison", "compare_factor_rows"]
