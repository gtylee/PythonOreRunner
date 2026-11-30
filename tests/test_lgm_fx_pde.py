import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from pythonore.compute.lgm_fx_pde import LgmFxPDEConfig, price_lgm_fx_forward_pde_aad
from pythonore.compute.lgm_fx_pde_ore import load_lgm_fx_pde_ore_case, run_lgm_fx_pde_ore_case

try:
    import torch  # noqa: F401
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch is required for the LGM FX PDE/AAD tests")
class TestLgmFxPDE(unittest.TestCase):
    def test_piecewise_model_schedule_aad_matches_central_bump(self):
        config = LgmFxPDEConfig(
            maturity=1.0,
            time_steps=45,
            grid_domestic=7,
            grid_foreign=7,
            grid_fx=15,
            alpha_domestic_times=(0.4,),
            alpha_domestic_values=(0.01, 0.02),
            fx_vol_times=(0.5,),
            fx_vol_values=(0.10, 0.15),
        )
        aad = price_lgm_fx_forward_pde_aad(config)
        bump = 1.0e-4
        up_values = (config.fx_vol_values[0] + bump, config.fx_vol_values[1])
        dn_values = (config.fx_vol_values[0] - bump, config.fx_vol_values[1])
        up = price_lgm_fx_forward_pde_aad(
            replace(config, fx_vol_values=up_values), calculate_aad=False
        )
        dn = price_lgm_fx_forward_pde_aad(
            replace(config, fx_vol_values=dn_values), calculate_aad=False
        )
        finite_difference = (up["CVA"] - dn["CVA"]) / (2.0 * bump)
        derivative = aad["AAD"]["CVA"]["fx_vol_values"][0]
        self.assertAlmostEqual(derivative, finite_difference, delta=max(abs(finite_difference) * 2.0e-3, 1.0e-4))

    def test_discrete_maturity_default_jump_uses_terminal_exposure(self):
        config = LgmFxPDEConfig(
            pair="EUR/USD",
            spot=1.20,
            strike=1.00,
            notional_base=1_000_000.0,
            maturity=1.0,
            domestic_rate=0.0,
            foreign_rate=0.0,
            alpha_domestic=0.0,
            alpha_foreign=0.0,
            fx_vol=0.0,
            counterparty_hazard=0.0,
            own_hazard=0.0,
            funding_spread=0.0,
            exposure_times=(0.0, 1.0),
            counterparty_survival=(1.0, 0.90),
            grid_domestic=5,
            grid_foreign=5,
            grid_fx=15,
            time_steps=80,
        )
        result = price_lgm_fx_forward_pde_aad(config)
        self.assertAlmostEqual(result["CVA"], 12_000.0, delta=150.0)
        self.assertLess(result["AAD"]["CVA"]["counterparty_survival"][0], 0.0)

    def test_funding_curve_ratios_create_fca_and_aad(self):
        config = LgmFxPDEConfig(
            pair="EUR/USD",
            spot=1.20,
            strike=1.00,
            notional_base=1_000_000.0,
            maturity=1.0,
            counterparty_hazard=0.0,
            own_hazard=0.0,
            exposure_times=(0.0, 0.5, 1.0),
            counterparty_survival=(1.0, 1.0, 1.0),
            domestic_curve_times=(0.0, 0.5, 1.0),
            domestic_curve_dfs=(1.0, 0.99, 0.98),
            funding_borrow_curve_times=(0.0, 0.5, 1.0),
            funding_borrow_curve_dfs=(1.0, 0.98, 0.95),
            grid_domestic=5,
            grid_foreign=5,
            grid_fx=15,
            time_steps=50,
        )
        result = price_lgm_fx_forward_pde_aad(config)
        self.assertGreater(result["FCA"], 0.0)
        self.assertGreater(result["AAD"]["FCA"]["funding_borrow_curve_dfs"][0], 0.0)
        self.assertAlmostEqual(result["FBA"], 0.0, places=8)

    def test_aad_and_repricing_share_the_same_discrete_solver(self):
        config = LgmFxPDEConfig(
            time_steps=40,
            grid_domestic=5,
            grid_foreign=5,
            grid_fx=15,
        )
        aad = price_lgm_fx_forward_pde_aad(config)
        repriced = price_lgm_fx_forward_pde_aad(config, calculate_aad=False)
        for metric in ("NPV", "CVA", "DVA", "FCA", "FBA", "XVA"):
            self.assertAlmostEqual(aad[metric], repriced[metric], places=10)
        self.assertEqual(repriced["AAD"], {})
        self.assertLess(repriced["explicit_stability_number"], repriced["explicit_stability_limit"])

    def test_reverse_position_flips_signed_npv(self):
        config = LgmFxPDEConfig(
            time_steps=40,
            grid_domestic=5,
            grid_foreign=5,
            grid_fx=15,
        )
        long = price_lgm_fx_forward_pde_aad(config, calculate_aad=False)
        short = price_lgm_fx_forward_pde_aad(
            replace(config, position_sign=-1.0), calculate_aad=False
        )
        self.assertAlmostEqual(short["NPV"], -long["NPV"], places=8)

    def test_non_psd_correlation_matrix_is_rejected(self):
        config = LgmFxPDEConfig(
            corr_domestic_foreign=0.9,
            corr_domestic_fx=0.9,
            corr_foreign_fx=-0.9,
        )
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            price_lgm_fx_forward_pde_aad(config)

    def test_ore_case_uses_flow_discount_nodes_and_disabled_xva_flags(self):
        case = Path(__file__).resolve().parent / "fixtures/lgm_fx_pde_ore"
        config, reference = load_lgm_fx_pde_ore_case(case)
        self.assertEqual((config.grid_domestic, config.grid_foreign, config.grid_fx), (21, 21, 61))
        self.assertEqual(config.time_steps, 450)
        maturity_index = config.domestic_curve_times.index(config.maturity)
        self.assertAlmostEqual(config.domestic_curve_dfs[maturity_index], 0.9908572728, places=10)
        self.assertEqual(config.own_hazard, 0.0)
        self.assertEqual(config.funding_spread, 0.0)
        self.assertFalse(reference["dva_enabled"])
        self.assertFalse(reference["fva_enabled"])

    def test_ore_case_cva_and_npv_parity(self):
        case = Path(__file__).resolve().parent / "fixtures/lgm_fx_pde_ore"
        result = run_lgm_fx_pde_ore_case(case)
        self.assertLess(abs(result["cva_rel_diff_vs_ore"]), 0.02)
        self.assertLess(abs(result["npv_rel_diff_vs_ore"]), 2.0e-5)
        self.assertEqual(result["DVA"], 0.0)
        self.assertEqual(result["FVA"], 0.0)


if __name__ == "__main__":
    unittest.main()
