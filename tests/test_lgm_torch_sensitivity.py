"""Independent central-bump checks for the torch AAD swap-risk kernel."""
import numpy as np
import pytest

from pythonore.compute.lgm import LGM1F, LGMParams, simulate_lgm_measure
from pythonore.compute.lgm_torch_sensitivity import (
    SwapRiskTrade,
    portfolio_curve_dv01_torch,
    swap_curve_dv01_torch,
)
from pythonore.compute.lgm_torch_xva import TorchDiscountCurve
from pythonore.compute.irs_xva_utils import (
    build_discount_curve_from_discount_pairs,
    compute_realized_float_coupons,
    compute_xva_from_npv_paths,
    deflate_lgm_npv_paths,
    swap_npv_from_ore_legs_dual_curve,
)

torch = pytest.importorskip("torch")


@pytest.fixture
def swap():
    model = LGM1F(LGMParams(alpha_times=(), alpha_values=(0.015,), kappa_times=(), kappa_values=(0.02,)))
    pay = np.array([0.20, 0.70, 1.20])
    legs = {
        "fixed_pay_time": pay, "fixed_amount": np.full(3, -13000.0),
        "float_pay_time": pay, "float_start_time": pay - 0.5, "float_end_time": pay,
        "float_fixing_time": np.array([-0.32, 0.18, 0.68]),
        "float_accrual": np.full(3, 0.5), "float_index_accrual": np.full(3, 0.51),
        "float_coupon": np.array([0.022, 0.023, 0.024]), "float_spread": np.full(3, 0.001),
        "float_sign": np.ones(3), "float_notional": np.full(3, 1_000_000.0),
    }
    disc_times = np.array([0.0, 0.4, 1.2])
    fwd_times = np.array([0.0, 0.5, 1.3, 2.0])
    curves = [
        TorchDiscountCurve(disc_times, np.exp(-0.02 * disc_times)),
        TorchDiscountCurve(fwd_times, np.exp(-0.028 * fwd_times)),
    ]
    times = np.array([0.0, 0.29, 0.54, 0.72, 0.96, 1.2])
    return model, legs, curves, times


def _numpy_value(model, legs, curves, times, metric, states, sim_times):
    discount, forward = [
        build_discount_curve_from_discount_pairs(list(zip(nodes, dfs)))
        for nodes, dfs in curves
    ]
    if metric == "NPV":
        return swap_npv_from_ore_legs_dual_curve(model, discount, forward, legs, 0.0, np.zeros(1))[0]
    coupons = compute_realized_float_coupons(model, discount, forward, legs, sim_times, states)
    known = legs["float_fixing_time"] <= 0
    coupons[known] = legs["float_coupon"][known, None]
    x = states[np.searchsorted(sim_times, times)]
    pv = np.stack([
        swap_npv_from_ore_legs_dual_curve(model, discount, forward, legs, t, row, coupons)
        for t, row in zip(times, x)
    ])
    deflated = deflate_lgm_npv_paths(model, discount, times, x, pv)
    return compute_xva_from_npv_paths(
        times, deflated, np.ones_like(times), np.exp(-0.02 * times), np.ones_like(times),
        exposure_discounting="numeraire_deflated",
    )["cva"]


@pytest.mark.parametrize("metric", ["NPV", "CVA"])
def test_curve_node_dv01_matches_central_bumps(swap, metric):
    model, legs, curves, times = swap
    paths = 37
    seed = 91
    sim_times = np.union1d(times, legs["float_fixing_time"][1:])
    states = simulate_lgm_measure(model, sim_times, paths, rng=np.random.default_rng(seed))
    settings = dict(
        metric=metric, exposure_times=times,
        survival_cpty=np.exp(-0.02 * times), n_paths=paths, seed=seed,
    )
    with torch.inference_mode():
        risk = swap_curve_dv01_torch(model, *curves, legs, **settings, path_batch_size=11)
    single_batch = swap_curve_dv01_torch(model, *curves, legs, **settings, path_batch_size=paths)
    np.testing.assert_allclose(risk.value, single_batch.value, atol=1e-11)
    base = [(curve.times, curve.dfs) for curve in curves]

    def value(curve_data):
        return _numpy_value(model, legs, curve_data, times, metric, states, sim_times)

    np.testing.assert_allclose(risk.value, value(base), rtol=1e-12, atol=1e-9)
    for buckets, single_buckets in zip(
        (risk.discount_dv01, risk.forward_dv01),
        (single_batch.discount_dv01, single_batch.forward_dv01),
    ):
        np.testing.assert_allclose(buckets, single_buckets, atol=1e-12)
    for curve_index, (dv01, (nodes, dfs)) in enumerate(zip(
        (risk.discount_dv01, risk.forward_dv01), base,
    )):
        h = 1e-6
        central = []
        for shock in np.eye(len(nodes)) * h:
            up, down = base.copy(), base.copy()
            up[curve_index] = (nodes, dfs * np.exp(-nodes * shock))
            down[curve_index] = (nodes, dfs * np.exp(nodes * shock))
            central.append((value(up) - value(down)) * 1e-4 / (2 * h))
        np.testing.assert_allclose(dv01, central, rtol=1e-7, atol=1e-7)
        assert dv01[0] == 0.0
    assert risk.forward_dv01[-1] == 0.0


def test_portfolio_aad_nets_trades_before_positive_exposure(swap):
    model, legs, (discount, forward), times = swap
    opposite = dict(legs, fixed_amount=-legs["fixed_amount"], float_sign=-legs["float_sign"])
    curves = {"OIS": discount, "IBOR": forward}
    credit = (np.exp(-0.02 * times), 0.4)
    settings = dict(
        metric="CVA", exposure_times=times, credit={"A": credit, "B": credit},
        n_paths=37, seed=91, path_batch_size=11,
    )
    net = portfolio_curve_dv01_torch(
        model, curves, "OIS",
        [SwapRiskTrade(legs, "IBOR", "A"), SwapRiskTrade(opposite, "IBOR", "A")],
        **settings,
    )
    assert net.value == 0.0
    for buckets in net.dv01.values():
        np.testing.assert_array_equal(buckets, 0.0)

    split = portfolio_curve_dv01_torch(
        model, curves, "OIS",
        [SwapRiskTrade(legs, "IBOR", "A"), SwapRiskTrade(opposite, "IBOR", "B")],
        **settings,
    )
    long = portfolio_curve_dv01_torch(
        model, curves, "OIS", [SwapRiskTrade(legs, "IBOR", "A")], **settings,
    )
    short = portfolio_curve_dv01_torch(
        model, curves, "OIS", [SwapRiskTrade(opposite, "IBOR", "B")], **settings,
    )
    assert split.value == pytest.approx(long.value + short.value)
    for name in curves:
        np.testing.assert_allclose(split.dv01[name], long.dv01[name] + short.dv01[name], atol=1e-12)
