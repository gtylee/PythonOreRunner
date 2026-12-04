import unittest

import numpy as np

from py_ore_tools.lgm import LGM1F, LGMParams
from ore_curve_fit_parity.interpolation import build_cubic_discount_interpolator, build_log_linear_discount_interpolator

try:
    import torch
except ImportError:  # pragma: no cover - torch-specific tests skip without torch
    torch = None

if torch is not None:
    from py_ore_tools.lgm_torch import TorchLGM1F, simulate_lgm_measure_torch
    from py_ore_tools.lgm_torch_xva import TorchDiscountCurve, _scenario_curve_discount_grid_torch, _scenario_curve_discount_torch, capfloor_npv_paths_torch, discount_bond_paths_torch, swap_npv_from_ore_legs_dual_curve_torch, swap_npv_paths_from_ore_legs_dual_curve_torch
    from py_ore_tools.lgm_ir_options import CapFloorDef, capfloor_npv_paths


@unittest.skipIf(torch is None, "torch is required for torch LGM tests")
class TestTorchLGM(unittest.TestCase):
    def setUp(self):
        self.params = LGMParams(
            alpha_times=(1.0, 3.0),
            alpha_values=(0.015, 0.02, 0.012),
            kappa_times=(2.0,),
            kappa_values=(0.03, 0.025),
            shift=0.0,
            scaling=1.0,
        )
        self.np_model = LGM1F(self.params)
        self.torch_model = TorchLGM1F(self.params)

    def test_torch_model_matches_numpy_analytics(self):
        times = np.array([0.0, 0.25, 1.0, 2.5, 5.0], dtype=float)
        self.assertTrue(np.allclose(self.torch_model.zeta(times), self.np_model.zeta(times)))
        self.assertTrue(np.allclose(self.torch_model.H(times), self.np_model.H(times)))
        self.assertTrue(np.allclose(self.torch_model.Hprime(times), self.np_model.Hprime(times)))

    def test_torch_model_tensor_outputs(self):
        times_t = torch.tensor([0.0, 0.25, 1.0, 2.5, 5.0], dtype=torch.float64)
        zeta_t = self.torch_model.zeta(times_t)
        h_t = self.torch_model.H(times_t)
        hp_t = self.torch_model.Hprime(times_t)
        self.assertIsInstance(zeta_t, torch.Tensor)
        self.assertTrue(torch.allclose(zeta_t, torch.as_tensor(self.np_model.zeta(times_t.numpy()), dtype=times_t.dtype)))
        self.assertTrue(torch.allclose(h_t, torch.as_tensor(self.np_model.H(times_t.numpy()), dtype=times_t.dtype)))
        self.assertTrue(torch.allclose(hp_t, torch.as_tensor(self.np_model.Hprime(times_t.numpy()), dtype=times_t.dtype)))

    def test_simulate_lgm_measure_torch_matches_numpy_for_shared_draws(self):
        times = np.array([0.0, 0.5, 1.0, 2.0, 5.0], dtype=float)
        draws = np.random.default_rng(7).standard_normal((times.size - 1, 16))

        zeta_grid = np.asarray(self.np_model.zeta(times), dtype=float)
        step_scales = np.sqrt(np.maximum(np.diff(zeta_grid), 0.0))
        expected = np.empty((times.size, draws.shape[1]), dtype=float)
        expected[0, :] = 0.0
        expected[1:, :] = np.cumsum(step_scales[:, None] * draws, axis=0)

        actual = simulate_lgm_measure_torch(
            self.torch_model,
            times,
            draws.shape[1],
            normal_draws=draws,
            return_numpy=True,
        )
        self.assertTrue(np.allclose(actual, expected))

    def test_simulate_lgm_measure_torch_antithetic_pairs_cancel(self):
        times = np.array([0.0, 0.5, 1.0, 2.0], dtype=float)
        actual = simulate_lgm_measure_torch(
            self.torch_model,
            times,
            8,
            rng=np.random.default_rng(7),
            return_numpy=True,
            antithetic=True,
        )
        self.assertTrue(np.allclose(actual[:, :4] + actual[:, 4:], 0.0, atol=1.0e-12))

    def test_torch_discount_curve_matches_numpy_loglinear_and_cubic(self):
        times = np.array([0.0, 5.0, 10.0, 20.0], dtype=float)
        dfs = np.array([1.0, 0.93, 0.84, 0.68], dtype=float)

        loglinear_np = build_log_linear_discount_interpolator(times.tolist(), dfs.tolist())
        cubic_np = build_cubic_discount_interpolator(times.tolist(), dfs.tolist())
        loglinear_torch = TorchDiscountCurve(times, dfs, interpolation="loglinear")
        cubic_torch = TorchDiscountCurve(times, dfs, interpolation="cubic")

        for t in [0.0, 2.5, 12.0, 30.0]:
            self.assertAlmostEqual(float(loglinear_torch.discount(t)), float(loglinear_np(t)), places=12)
            self.assertAlmostEqual(float(cubic_torch.discount(t)), float(cubic_np(t)), places=12)

        self.assertNotAlmostEqual(float(loglinear_torch.discount(30.0)), float(cubic_torch.discount(30.0)), places=8)

    def test_scenario_forward_curve_uses_loglinear_tenor_nodes_off_grid(self):
        curve = TorchDiscountCurve(
            np.array([0.0, 1.0, 2.0], dtype=float),
            np.array([1.0, 0.97, 0.93], dtype=float),
        )
        t = 0.20
        x = torch.tensor([-0.002, 0.0, 0.003], dtype=torch.float64)
        tenors = np.array([0.25, 0.5055555555555555], dtype=float)
        target = torch.tensor([t + 0.175, t + 0.42777777777777776], dtype=torch.float64)

        actual = _scenario_curve_discount_torch(self.torch_model, curve, t, x, target, tenors)
        node_times = torch.tensor(t + tenors, dtype=torch.float64)
        node_df = discount_bond_paths_torch(
            self.torch_model,
            t,
            node_times,
            x,
            curve.discount(t),
            curve.discount(node_times),
        )
        all_times = torch.cat((torch.tensor([t], dtype=torch.float64), node_times))
        all_log_df = torch.cat((torch.zeros((1, x.numel()), dtype=torch.float64), torch.log(node_df)), dim=0)
        expected_rows = []
        for maturity in target:
            right = int(torch.searchsorted(all_times, maturity, right=True).item())
            left = right - 1
            weight = (maturity - all_times[left]) / (all_times[right] - all_times[left])
            expected_rows.append(torch.exp(all_log_df[left] + weight * (all_log_df[right] - all_log_df[left])))
        expected = torch.stack(expected_rows)
        self.assertTrue(torch.allclose(actual, expected, atol=1.0e-13, rtol=1.0e-13))
        direct = discount_bond_paths_torch(
            self.torch_model,
            t,
            target,
            x,
            curve.discount(t),
            curve.discount(target),
        )
        self.assertGreater(float(torch.max(torch.abs(actual - direct))), 1.0e-8)

        eval_times = np.array([0.1, 0.2], dtype=float)
        path_states = torch.stack((x, x + 0.001))
        maturities = np.array([0.275, 0.5277777777777778], dtype=float)
        tenor_grid = np.vstack((tenors * 0.98, tenors))
        grid_actual = _scenario_curve_discount_grid_torch(
            self.torch_model, curve, eval_times, path_states, maturities, tenor_grid
        )
        grid_expected = torch.stack(
            [
                _scenario_curve_discount_torch(
                    self.torch_model,
                    curve,
                    float(t),
                    path_states[i],
                    maturities,
                    tenor_grid[i],
                )
                for i, t in enumerate(eval_times)
            ]
        )
        self.assertTrue(torch.allclose(grid_actual, grid_expected, atol=1.0e-13, rtol=1.0e-13))

        # ORE uses simulation-clock tenors to generate node quotes, but the
        # rebuilt curve's interpolation knots use its own fixed curve clock.
        one_t = np.array([0.2])
        one_x = x.reshape(1, -1)
        node_model_tenors = np.array([0.25, 0.5])
        node_curve_tenors = np.array([0.3, 0.6])
        query_curve_tenors = np.array([[0.45]])
        actual_split_clock = _scenario_curve_discount_grid_torch(
            self.torch_model,
            curve,
            one_t,
            one_x,
            np.array([0.65]),
            node_model_tenors,
            interpolation_node_tenors=node_curve_tenors,
            maturity_interpolation_tenors=query_curve_tenors,
        )
        node_values = discount_bond_paths_torch(
            self.torch_model,
            float(one_t[0]),
            float(one_t[0]) + node_model_tenors,
            x,
            curve.discount(float(one_t[0])),
            curve.discount(float(one_t[0]) + node_model_tenors),
        )
        expected_split_clock = torch.exp(
            0.5 * (torch.log(node_values[0]) + torch.log(node_values[1]))
        )
        self.assertTrue(
            torch.allclose(actual_split_clock[0, 0], expected_split_clock, atol=1.0e-13, rtol=1.0e-13)
        )

        legs = {
            "fixed_pay_time": np.array([], dtype=float),
            "fixed_amount": np.array([], dtype=float),
            "float_start_time": np.array([0.375], dtype=float),
            "float_end_time": np.array([0.6277777777777778], dtype=float),
            "float_pay_time": np.array([0.70], dtype=float),
            "float_accrual": np.array([0.25277777777777777], dtype=float),
            "float_index_accrual": np.array([0.25277777777777777], dtype=float),
            "float_notional": np.array([1_000_000.0], dtype=float),
            "float_sign": np.array([1.0], dtype=float),
            "float_spread": np.array([0.0], dtype=float),
            "float_coupon": np.array([0.0], dtype=float),
            "float_fixing_time": np.array([0.30], dtype=float),
            "node_tenors": tenors,
        }
        eval_times = np.array([0.0, 0.2], dtype=float)
        path_states = torch.stack((x, x + 0.001))
        vector_pv = swap_npv_paths_from_ore_legs_dual_curve_torch(
            self.torch_model, curve, curve, legs, eval_times, path_states, return_numpy=False
        )
        scalar_pv = torch.stack(
            [
                swap_npv_from_ore_legs_dual_curve_torch(
                    self.torch_model,
                    curve,
                    curve,
                    legs,
                    float(t),
                    path_states[i],
                    return_numpy=False,
                )
                for i, t in enumerate(eval_times)
            ]
        )
        self.assertTrue(torch.allclose(vector_pv, scalar_pv, atol=1.0e-10, rtol=1.0e-12))

    def test_swap_discounting_can_use_loglinear_scenario_tenor_nodes(self):
        curve = TorchDiscountCurve(
            np.array([0.0, 1.0, 2.0], dtype=float),
            np.array([1.0, 0.97, 0.93], dtype=float),
        )
        eval_times = np.array([0.2], dtype=float)
        states = torch.tensor([[-0.002, 0.0, 0.003]], dtype=torch.float64)
        pay_time = np.array([0.6277777777777778], dtype=float)
        node_tenors = np.array([0.25, 0.5055555555555555], dtype=float)
        legs = {
            "fixed_pay_time": np.array([], dtype=float),
            "fixed_start_time": np.array([], dtype=float),
            "fixed_end_time": np.array([], dtype=float),
            "fixed_amount": np.array([], dtype=float),
            "float_start_time": np.array([0.1], dtype=float),
            "float_end_time": np.array([0.4], dtype=float),
            "float_pay_time": pay_time,
            "float_accrual": np.array([0.25], dtype=float),
            "float_index_accrual": np.array([0.25], dtype=float),
            "float_notional": np.array([1_000_000.0], dtype=float),
            "float_sign": np.array([1.0], dtype=float),
            "float_spread": np.array([0.0], dtype=float),
            "float_coupon": np.array([0.01], dtype=float),
            "float_fixing_time": np.array([0.1], dtype=float),
            "scenario_discount_node_tenor_grid": node_tenors,
        }
        actual = swap_npv_paths_from_ore_legs_dual_curve_torch(
            self.torch_model, curve, curve, legs, eval_times, states, return_numpy=True
        )
        expected_discount = _scenario_curve_discount_grid_torch(
            self.torch_model, curve, eval_times, states, pay_time, node_tenors
        )
        expected = expected_discount[:, 0, :] * 2_500.0
        self.assertTrue(np.allclose(actual, expected.numpy(), atol=1.0e-10, rtol=1.0e-12))

        direct = swap_npv_paths_from_ore_legs_dual_curve_torch(
            self.torch_model,
            curve,
            curve,
            {key: value for key, value in legs.items() if key != "scenario_discount_node_tenor_grid"},
            eval_times,
            states,
            return_numpy=True,
        )
        self.assertGreater(float(np.max(np.abs(actual - direct))), 1.0e-8)

    def test_swap_forward_scenario_nodes_use_separate_target_curve(self):
        simulation_curve = TorchDiscountCurve(
            np.array([0.0, 1.0, 2.0], dtype=float),
            np.array([1.0, 0.97, 0.93], dtype=float),
        )
        target_curve = TorchDiscountCurve(
            np.array([0.0, 1.0, 2.0], dtype=float),
            np.array([1.0, 0.99, 0.975], dtype=float),
        )
        eval_times = np.array([0.0, 0.2], dtype=float)
        states = torch.tensor([[0.0, 0.0], [-0.002, 0.003]], dtype=torch.float64)
        node_tenors = np.array([0.25, 0.5, 1.0], dtype=float)
        legs = {
            "fixed_pay_time": np.array([], dtype=float),
            "fixed_amount": np.array([], dtype=float),
            "float_start_time": np.array([0.3], dtype=float),
            "float_end_time": np.array([0.6], dtype=float),
            "float_pay_time": np.array([0.7], dtype=float),
            "float_accrual": np.array([0.3], dtype=float),
            "float_index_accrual": np.array([0.3], dtype=float),
            "float_notional": np.array([1_000_000.0], dtype=float),
            "float_sign": np.array([1.0], dtype=float),
            "float_spread": np.array([0.0], dtype=float),
            "float_coupon": np.array([0.0], dtype=float),
            "float_fixing_time": np.array([0.3], dtype=float),
            "scenario_node_tenor_grid": node_tenors,
        }
        common = (self.torch_model, simulation_curve, simulation_curve, legs, eval_times, states)
        actual = swap_npv_paths_from_ore_legs_dual_curve_torch(
            *common, scenario_fwd_curve=target_curve, return_numpy=False
        )
        expected_target_grid = _scenario_curve_discount_grid_torch(
            self.torch_model, target_curve, eval_times, states, np.array([0.3, 0.6]), node_tenors
        )
        expected_simulation_grid = _scenario_curve_discount_grid_torch(
            self.torch_model, simulation_curve, eval_times, states, np.array([0.3, 0.6]), node_tenors
        )
        expected_target_forward = (
            expected_target_grid[1, 0, :] / expected_target_grid[1, 1, :] - 1.0
        ) / 0.3
        expected_simulation_forward = (
            expected_simulation_grid[1, 0, :] / expected_simulation_grid[1, 1, :] - 1.0
        ) / 0.3
        discount_to_pay = discount_bond_paths_torch(
            self.torch_model,
            0.2,
            np.array([0.7]),
            states[1],
            simulation_curve.discount(0.2).reshape(1),
            simulation_curve.discount(0.7).reshape(1),
        )[0]
        expected_target_pv = expected_target_forward * 1_000_000.0 * 0.3 * discount_to_pay
        self.assertTrue(torch.allclose(actual[1], expected_target_pv, atol=1.0e-8, rtol=1.0e-12))
        self.assertGreater(float(torch.max(torch.abs(expected_target_forward - expected_simulation_forward))), 1.0e-5)
        without_target = swap_npv_paths_from_ore_legs_dual_curve_torch(
            *common, return_numpy=False
        )
        self.assertTrue(torch.allclose(actual[0], without_target[0], atol=1.0e-10, rtol=1.0e-12))
        self.assertGreater(float(torch.max(torch.abs(actual[1] - without_target[1]))), 1.0e-3)

    def test_torch_swap_npv_uses_explicit_live_coupons_for_averaged_overnight_legs(self):
        disc_curve = TorchDiscountCurve(np.array([0.0, 1.0], dtype=float), np.array([1.0, 0.98], dtype=float))
        fwd_curve = TorchDiscountCurve(np.array([0.0, 1.0], dtype=float), np.array([1.0, 0.99], dtype=float))
        legs = {
            "fixed_pay_time": np.array([], dtype=float),
            "fixed_start_time": np.array([], dtype=float),
            "fixed_end_time": np.array([], dtype=float),
            "fixed_amount": np.array([], dtype=float),
            "float_start_time": np.array([0.10], dtype=float),
            "float_end_time": np.array([0.40], dtype=float),
            "float_pay_time": np.array([0.50], dtype=float),
            "float_accrual": np.array([0.30], dtype=float),
            "float_index_accrual": np.array([0.30], dtype=float),
            "float_notional": np.array([100.0], dtype=float),
            "float_sign": np.array([1.0], dtype=float),
            "float_spread": np.array([0.0], dtype=float),
            "float_coupon": np.array([0.0], dtype=float),
            "float_fixing_time": np.array([0.60], dtype=float),
            "float_is_averaged": np.array([True], dtype=bool),
        }
        live_coupon = np.array([[0.123]], dtype=float)
        pv = swap_npv_from_ore_legs_dual_curve_torch(
            self.torch_model,
            disc_curve,
            fwd_curve,
            legs,
            0.0,
            np.zeros(1, dtype=float),
            realized_float_coupon=live_coupon,
            live_float_coupon=live_coupon,
            return_numpy=True,
        )
        expected = 100.0 * 0.30 * 0.123 * float(disc_curve.discount(0.50))
        self.assertEqual(pv.shape, (1,))
        self.assertAlmostEqual(float(pv[0]), expected, places=12)

    def test_capfloor_paths_precompute_unique_fixings_once(self):
        disc_curve = TorchDiscountCurve(np.array([0.0, 0.5, 1.0], dtype=float), np.array([1.0, 0.99, 0.98], dtype=float))
        fwd_curve = TorchDiscountCurve(np.array([0.0, 0.5, 1.0], dtype=float), np.array([1.0, 0.992, 0.985], dtype=float))
        capfloor = CapFloorDef(
            trade_id="CF1",
            ccy="USD",
            option_type="cap",
            start_time=np.array([0.10, 0.10], dtype=float),
            end_time=np.array([0.40, 0.50], dtype=float),
            pay_time=np.array([0.55, 0.60], dtype=float),
            accrual=np.array([0.30, 0.40], dtype=float),
            notional=np.array([100.0, 100.0], dtype=float),
            strike=np.array([0.02, 0.02], dtype=float),
            gearing=np.array([1.0, 1.0], dtype=float),
            spread=np.array([0.0, 0.0], dtype=float),
            fixing_time=np.array([0.25, 0.25], dtype=float),
            fixing_date=np.array(["2025-01-15", "2025-01-15"], dtype=object),
        )
        times = np.array([0.0, 0.5, 1.0], dtype=float)
        x_paths = np.zeros((times.size, 2), dtype=float)
        call_counter_np = {"count": 0}
        call_counter_torch = {"count": 0}

        from py_ore_tools import lgm_ir_options as lgm_ir_options_mod
        from py_ore_tools import lgm_torch_xva as lgm_torch_xva_mod

        original_np_interp = lgm_ir_options_mod.interpolate_path_grid
        original_torch_interp = lgm_torch_xva_mod.interpolate_path_grid

        def _counting_interp_np(*args, **kwargs):
            call_counter_np["count"] += 1
            return original_np_interp(*args, **kwargs)

        def _counting_interp_torch(*args, **kwargs):
            call_counter_torch["count"] += 1
            return original_np_interp(*args, **kwargs)

        try:
            lgm_ir_options_mod.interpolate_path_grid = _counting_interp_np
            pv_np = capfloor_npv_paths(
                self.np_model,
                disc_curve.discount,
                fwd_curve.discount,
                capfloor,
                times,
                x_paths,
                lock_fixings=True,
            )
            lgm_torch_xva_mod.interpolate_path_grid = _counting_interp_torch
            pv_torch = capfloor_npv_paths_torch(
                self.torch_model,
                disc_curve,
                fwd_curve,
                capfloor,
                times,
                x_paths,
                lock_fixings=True,
                return_numpy=True,
            )
        finally:
            lgm_ir_options_mod.interpolate_path_grid = original_np_interp
            lgm_torch_xva_mod.interpolate_path_grid = original_torch_interp

        self.assertEqual(call_counter_np["count"], 1)
        self.assertEqual(call_counter_torch["count"], 1)
        self.assertTrue(np.allclose(pv_np, pv_torch))

    def test_capfloor_paths_accept_mps_tensor_inputs(self):
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            self.skipTest("mps backend is not available")
        model = TorchLGM1F(self.params, device="mps")
        disc_curve = TorchDiscountCurve(
            np.array([0.0, 0.5, 1.0], dtype=float),
            np.array([1.0, 0.99, 0.98], dtype=float),
            device="mps",
        )
        fwd_curve = TorchDiscountCurve(
            np.array([0.0, 0.5, 1.0], dtype=float),
            np.array([1.0, 0.992, 0.985], dtype=float),
            device="mps",
        )
        capfloor = CapFloorDef(
            trade_id="CF_MPS",
            ccy="USD",
            option_type="cap",
            start_time=np.array([0.10], dtype=float),
            end_time=np.array([0.50], dtype=float),
            pay_time=np.array([0.60], dtype=float),
            accrual=np.array([0.40], dtype=float),
            notional=np.array([100.0], dtype=float),
            strike=np.array([0.02], dtype=float),
            gearing=np.array([1.0], dtype=float),
            spread=np.array([0.0], dtype=float),
            fixing_time=np.array([0.0], dtype=float),
        )
        times = np.array([0.0, 0.5, 1.0], dtype=float)
        x_paths = torch.zeros((times.size, 2), dtype=disc_curve.dtype, device=disc_curve.device_obj)

        pv = capfloor_npv_paths_torch(
            model,
            disc_curve,
            fwd_curve,
            capfloor,
            times,
            x_paths,
            lock_fixings=True,
            return_numpy=True,
        )

        self.assertIsInstance(pv, np.ndarray)
        self.assertEqual(pv.shape, (times.size, 2))
        self.assertTrue(np.all(np.isfinite(pv)))

    def test_swap_tensorizer_ignores_string_metadata(self):
        from py_ore_tools.lgm_torch_xva import _tensorize_legs

        legs = {
            "float_pay_time": np.asarray([1.0], dtype=float),
            "float_index": "USD-LIBOR-3M",
            "float_index_by_leg": np.asarray(["USD-LIBOR-3M"], dtype=object),
        }
        out = _tensorize_legs(legs, device="cpu", dtype=torch.float64)
        self.assertIn("float_pay_time", out)
        self.assertNotIn("float_index", out)
        self.assertNotIn("float_index_by_leg", out)


if __name__ == "__main__":
    unittest.main()
