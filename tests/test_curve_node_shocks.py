from __future__ import annotations

import math

import pytest

from pythonore.runtime.lgm.market import _build_zero_rate_shocked_curve


def _nonlinear_discount_curve(time: float) -> float:
    t = max(float(time), 0.0)
    # Two zero-rate regimes make accidental sparse-node curve reconstruction
    # visible between the 1Y and 5Y sensitivity tenors.
    zero_rate = 0.02 if t <= 2.0 else 0.04
    return math.exp(-t * zero_rate)


def test_zero_rate_shock_preserves_base_curve_when_shifts_are_zero():
    shocked = _build_zero_rate_shocked_curve(_nonlinear_discount_curve, [1.0, 5.0], [0.0, 0.0])

    for time in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0):
        assert shocked(time) == pytest.approx(_nonlinear_discount_curve(time), abs=1.0e-14)


def test_zero_rate_shock_interpolates_the_bump_without_rebuilding_base_curve():
    shift = 1.0e-4
    shocked = _build_zero_rate_shocked_curve(
        _nonlinear_discount_curve, [1.0, 5.0], [shift, 0.0]
    )

    # At 3Y the zero-rate shock is halfway between the 1Y and 5Y buckets.
    expected = _nonlinear_discount_curve(3.0) * math.exp(-3.0 * shift * 0.5)
    assert shocked(3.0) == pytest.approx(expected, rel=0.0, abs=1.0e-14)
