from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from pythonore.runtime.lgm.market import _apply_curve_node_shocks, _build_zero_rate_shocked_curve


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

    # ORE interpolates the shifted discount factors in log space between
    # the sensitivity pillars. The 3Y log-discount shock is halfway between
    # the 1Y and 5Y shocks.
    expected = _nonlinear_discount_curve(3.0) * math.exp(-shift * 0.5)
    assert shocked(3.0) == pytest.approx(expected, rel=0.0, abs=1.0e-14)


def test_zero_rate_shock_extrapolates_the_last_log_discount_segment():
    shift = 1.0e-4
    shocked = _build_zero_rate_shocked_curve(
        _nonlinear_discount_curve, [1.0, 5.0], [shift, 0.0]
    )

    # The 1Y shock tapers to zero at 5Y, then ORE's flat-forward
    # extrapolation continues the last log-discount segment beyond 5Y.
    expected = _nonlinear_discount_curve(7.0) * math.exp(shift * 0.5)
    assert shocked(7.0) == pytest.approx(expected, rel=0.0, abs=1.0e-14)


def test_single_zero_rate_node_is_a_parallel_shift():
    shift = 1.0e-4
    shocked = _build_zero_rate_shocked_curve(_nonlinear_discount_curve, [1.0], [shift])

    for time in (0.5, 1.0, 3.0, 7.0):
        expected = _nonlinear_discount_curve(time) * math.exp(-time * shift)
        assert shocked(time) == pytest.approx(expected, rel=0.0, abs=1.0e-14)


def test_named_forward_curve_shock_does_not_bump_same_tenor_curve():
    euribor = lambda time: math.exp(-0.02 * max(float(time), 0.0))
    libor = lambda time: math.exp(-0.03 * max(float(time), 0.0))
    snapshot = SimpleNamespace(
        config=SimpleNamespace(
            base_currency="EUR",
            params={
                "python.curve_node_shocks": {
                    "forward_by_name": {
                        "EUR-EURIBOR-6M": {
                            "node_times": [1.0, 5.0],
                            "node_shifts": [1.0e-4, 0.0],
                        }
                    }
                }
            },
        )
    )

    _, _, by_tenor, by_name, _ = _apply_curve_node_shocks(
        snapshot,
        discount_curves={},
        forward_curves={"EUR": euribor},
        forward_curves_by_tenor={"EUR": {"6M": euribor}},
        forward_curves_by_name={"EUR-EURIBOR-6M": euribor, "EUR-LIBOR-6M": libor},
        xva_discount_curve=None,
    )

    assert by_name["EUR-EURIBOR-6M"](1.0) == pytest.approx(euribor(1.0) * math.exp(-1.0e-4))
    assert by_name["EUR-LIBOR-6M"] is libor
    assert by_tenor["EUR"]["6M"](1.0) == pytest.approx(euribor(1.0) * math.exp(-1.0e-4))
