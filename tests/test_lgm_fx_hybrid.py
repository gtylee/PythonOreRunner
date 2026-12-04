import unittest

import numpy as np

from py_ore_tools.lgm import LGMParams
from py_ore_tools.lgm_fx_hybrid import (
    LgmFxHybrid,
    MultiCcyLgmParams,
    _instantaneous_forward_from_discount_curve,
)
from py_ore_tools.lgm_fx_xva_utils import (
    FxForwardDef,
    aggregate_exposure_profile,
    build_lgm_params,
    build_two_ccy_hybrid,
    cva_terms_from_profile,
    fx_forward_npv,
    fx_forward_npv_torch,
    run_fx_forward_profile_xva,
)


class TestLgmFxHybrid(unittest.TestCase):
    def _make_model(self, corr_12: float = 0.0):
        eur = LGMParams(alpha_times=(1.0,), alpha_values=(0.01, 0.01), kappa_times=(), kappa_values=(0.03,))
        usd = LGMParams(alpha_times=(1.0,), alpha_values=(0.012, 0.012), kappa_times=(), kappa_values=(0.02,))
        corr = np.array(
            [
                [1.0, 0.0, corr_12],
                [0.0, 1.0, corr_12],
                [corr_12, corr_12, 1.0],
            ],
            dtype=float,
        )
        return LgmFxHybrid(
            MultiCcyLgmParams(
                ir_params={"EUR": eur, "USD": usd},
                fx_vols={"EUR/USD": (tuple(), (0.15,))},
                corr=corr,
            )
        )

    def test_simulation_shapes(self):
        m = self._make_model(0.1)
        t = np.array([0.0, 0.25, 1.0, 2.0])
        out = m.simulate_paths(t, 256, rng=np.random.default_rng(7), log_s0={"EUR/USD": np.log(1.1)})
        self.assertEqual(out["x"]["EUR"].shape, (4, 256))
        self.assertEqual(out["x"]["USD"].shape, (4, 256))
        self.assertEqual(out["s"]["EUR/USD"].shape, (4, 256))
        self.assertTrue(np.all(out["s"]["EUR/USD"] > 0.0))

    def test_cam_lgm_measure_transition_integrates_state_process_drift_terms(self):
        eur = LGMParams(
            alpha_times=(1.0,), alpha_values=(0.01, 0.01),
            kappa_times=(), kappa_values=(0.1,), shift=1.0,
        )
        usd = LGMParams(
            alpha_times=(1.0,), alpha_values=(0.02, 0.02),
            kappa_times=(), kappa_values=(0.1,), shift=1.0,
        )
        corr = np.array(
            [[1.0, 0.3, 0.2], [0.3, 1.0, 0.4], [0.2, 0.4, 1.0]],
            dtype=float,
        )
        model = LgmFxHybrid(
            MultiCcyLgmParams(
                ir_params={"EUR": eur, "USD": usd},
                fx_vols={"USD/EUR": (tuple(), (0.15,))},
                corr=corr,
            )
        )
        dt = 1.0e-4
        rate_curves = {
            "EUR": lambda t: np.exp(-0.03 * t),
            "USD": lambda t: np.exp(-0.02 * t),
        }
        out = model.simulate_paths(
            (0.0, dt),
            1,
            normal_draws=np.zeros((1, 1, 3)),
            log_s0={"USD/EUR": np.log(0.9)},
            cam_domestic_ccy="EUR",
            discount_curves=rate_curves,
        )

        mid = 0.5 * dt
        eur_model = model.ir_models["EUR"]
        usd_model = model.ir_models["USD"]
        alpha_eur = float(eur_model.alpha(mid))
        alpha_usd = float(usd_model.alpha(mid))
        sigma_fx = 0.15
        expected_usd_drift = (
            -float(usd_model.H(mid)) * alpha_usd**2
            + float(eur_model.H(mid)) * alpha_eur * alpha_usd * 0.3
            - sigma_fx * alpha_usd * 0.4
        )
        expected_fx_drift = (
            0.03 - 0.02 - 0.5 * sigma_fx**2
            + float(eur_model.H(mid)) * alpha_eur * sigma_fx * 0.2
            + float(eur_model.zeta(mid)) * float(eur_model.Hprime(mid)) * float(eur_model.H(mid))
            - float(usd_model.zeta(mid)) * float(usd_model.Hprime(mid)) * float(usd_model.H(mid))
        )
        np.testing.assert_allclose(
            out["x"]["USD"][1, 0], expected_usd_drift * dt, rtol=0.0, atol=1.0e-12
        )
        np.testing.assert_allclose(
            out["log_s"]["USD/EUR"][1, 0] - np.log(0.9),
            expected_fx_drift * dt - 0.5 * expected_usd_drift * dt**2,
            rtol=0.0,
            atol=1.0e-12,
        )

    def test_instantaneous_forward_handles_calendar_snapped_discount_curves(self):
        curve_day = 1.0 / 365.25
        rate = 0.008
        curve = lambda t: np.exp(-rate * round(float(t) / curve_day) * curve_day)

        forward = _instantaneous_forward_from_discount_curve(curve, 14.0 / 366.0)

        self.assertAlmostEqual(forward, rate, places=6)

    def test_simulation_antithetic_ir_pairs_cancel(self):
        m = self._make_model(0.1)
        t = np.array([0.0, 0.25, 1.0, 2.0])
        out = m.simulate_paths(t, 8, rng=np.random.default_rng(7), log_s0={"EUR/USD": np.log(1.1)}, antithetic=True)
        self.assertTrue(np.allclose(out["x"]["EUR"][:, :4] + out["x"]["EUR"][:, 4:], 0.0, atol=1.0e-12))
        self.assertTrue(np.allclose(out["x"]["USD"][:, :4] + out["x"]["USD"][:, 4:], 0.0, atol=1.0e-12))

    def test_explicit_factor_ordering_preserves_labeled_paths(self):
        eur = LGMParams(alpha_times=(1.0,), alpha_values=(0.01, 0.01), kappa_times=(), kappa_values=(0.03,))
        usd = LGMParams(alpha_times=(1.0,), alpha_values=(0.012, 0.012), kappa_times=(), kappa_values=(0.02,))
        fx_vols = {"EUR/USD": (tuple(), (0.15,))}
        corr = np.eye(3)
        default_labels = ("IR:EUR", "IR:USD", "FX:EUR/USD")
        permutation = [2, 1, 0]
        ordered_labels = tuple(default_labels[index] for index in permutation)
        default_model = LgmFxHybrid(
            MultiCcyLgmParams({"EUR": eur, "USD": usd}, fx_vols, corr)
        )
        ordered_model = LgmFxHybrid(
            MultiCcyLgmParams(
                {"EUR": eur, "USD": usd},
                fx_vols,
                corr[np.ix_(permutation, permutation)],
                factor_ordering=ordered_labels,
            )
        )
        times = np.array([0.0, 0.5, 1.0])
        n_paths = 8
        draws = np.random.default_rng(19).standard_normal((n_paths, 2, 3))
        default = default_model.simulate_paths(times, n_paths, normal_draws=draws)
        ordered = ordered_model.simulate_paths(
            times, n_paths, normal_draws=draws[:, :, permutation]
        )
        self.assertEqual(tuple(ordered_model.factor_ordering()), ordered_labels)
        for ccy in ("EUR", "USD"):
            self.assertTrue(np.allclose(default["x"][ccy], ordered["x"][ccy]))
        self.assertTrue(np.allclose(default["s"]["EUR/USD"], ordered["s"]["EUR/USD"]))

    def test_fx_forward_identity(self):
        m = self._make_model(0.0)
        s = np.array([1.20, 1.30])
        p_d = np.array([0.95, 0.93])
        p_f = np.array([0.97, 0.94])
        f = m.fx_forward("EUR/USD", 0.5, 2.0, s, p_d, p_f)
        self.assertTrue(np.allclose(f, s * p_f / p_d))

    def test_fx_forward_npv_at_strike(self):
        m = self._make_model(0.0)
        fx = FxForwardDef("T1", "EUR/USD", notional_base=1_000_000, strike=1.10, maturity=1.0)
        x = np.zeros(1000)
        s = np.full(1000, 1.10)
        p0 = lambda t: float(np.exp(-0.02 * t))
        npv = fx_forward_npv(m, fx, 0.0, s, x, x, p0, p0)
        self.assertLess(abs(float(np.mean(npv))), 1.0e-10)

    def test_fx_forward_is_settled_at_maturity_on_numpy_and_torch_paths(self):
        import torch

        model = self._make_model(0.0)
        fx = FxForwardDef("T1", "EUR/USD", notional_base=1_000_000, strike=1.10, maturity=1.0)
        x = np.zeros(8)
        s = np.full(8, 1.25)
        p0 = lambda t: float(np.exp(-0.02 * t))

        numpy_npv = fx_forward_npv(model, fx, 1.0, s, x, x, p0, p0)
        torch_npv = fx_forward_npv_torch(
            model,
            fx,
            1.0,
            torch.as_tensor(s),
            torch.as_tensor(x),
            torch.as_tensor(x),
            p0,
            p0,
        )

        self.assertTrue(np.array_equal(numpy_npv, np.zeros_like(s)))
        self.assertTrue(torch.equal(torch_npv, torch.zeros_like(torch_npv)))

    def test_cva_terms(self):
        t = np.array([0.0, 1.0, 2.0])
        epe = np.array([0.0, 100.0, 100.0])
        df = np.array([1.0, 0.98, 0.95])
        q = np.array([1.0, 0.99, 0.97])
        out = cva_terms_from_profile(t, epe, df, q, recovery=0.4)
        expected = 0.6 * (100.0 * 0.98 * 0.01 + 100.0 * 0.95 * 0.02)
        self.assertAlmostEqual(float(out["cva"][0]), expected, places=12)

    def test_exposure_aggregation(self):
        x = np.array([[1.0, -2.0, 3.0], [-1.0, -2.0, 1.0]], dtype=float)
        out = aggregate_exposure_profile(x)
        self.assertTrue(np.allclose(out["ee"], np.array([2.0 / 3.0, -2.0 / 3.0])))
        self.assertTrue(np.allclose(out["epe"], np.array([4.0 / 3.0, 1.0 / 3.0])))
        self.assertTrue(np.allclose(out["ene"], np.array([-2.0 / 3.0, -1.0])))

    def test_build_param_and_hybrid_convenience(self):
        p = build_lgm_params(alpha={"times": (1.0,), "values": (0.01, 0.015)}, kappa=0.03)
        self.assertEqual(p.alpha_values, (0.01, 0.015))
        m = build_two_ccy_hybrid(
            pair="EUR/USD",
            ir_specs={"EUR": {"alpha": 0.01, "kappa": 0.03}, "USD": {"alpha": 0.012, "kappa": 0.02}},
            fx_vol=0.15,
        )
        self.assertEqual(set(m.ir_models.keys()), {"EUR", "USD"})

    def test_fx_profile_xva_runner(self):
        out = run_fx_forward_profile_xva(
            name="FXFWD_TEST",
            pair="EUR/USD",
            maturity=1.0,
            spot0=1.1,
            strike=1.12,
            notional_base=1_000_000,
            dom_zero_rate=[(0.0, 0.03), (5.0, 0.03)],
            for_zero_rate=[(0.0, 0.02), (5.0, 0.02)],
            fx_vol=0.12,
            n_paths=256,
            seed=17,
        )
        self.assertEqual(out["npv_paths"].shape[0], out["times"].shape[0])
        self.assertEqual(out["npv_paths"].shape[1], 256)
        self.assertTrue(np.isfinite(out["cva"]))


if __name__ == "__main__":
    unittest.main()
