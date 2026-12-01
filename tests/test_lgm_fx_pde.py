import gzip
import shutil
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pythonore.compute.lgm_fx_pde import (
    LgmFxPDEConfig,
    _positive_part_fx_cell_average,
    price_lgm_fx_forward_pde_aad,
)
from pythonore.compute.lgm_fx_pde_ore import (
    _load_numeraire_reinstated_exposure_profile,
    _model_year_fraction,
    _ore_trade_npv,
    compare_lgm_fx_pde_exposure_profiles,
    load_lgm_fx_pde_ore_case,
    run_lgm_fx_pde_ore_case,
)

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

    def test_hagan_alpha_aad_matches_central_bump(self):
        config = LgmFxPDEConfig(
            maturity=0.8,
            time_steps=45,
            grid_domestic=7,
            grid_foreign=7,
            grid_fx=15,
            alpha_domestic_times=(0.4,),
            alpha_domestic_values=(0.01, 0.02),
            alpha_domestic_hagan=True,
            average_fx_exposure_source=True,
        )
        aad = price_lgm_fx_forward_pde_aad(config)
        bump = 1.0e-5
        up = price_lgm_fx_forward_pde_aad(
            replace(
                config,
                alpha_domestic_values=(
                    config.alpha_domestic_values[0] + bump,
                    config.alpha_domestic_values[1],
                ),
            ),
            calculate_aad=False,
        )
        down = price_lgm_fx_forward_pde_aad(
            replace(
                config,
                alpha_domestic_values=(
                    config.alpha_domestic_values[0] - bump,
                    config.alpha_domestic_values[1],
                ),
            ),
            calculate_aad=False,
        )
        finite_difference = (up["CVA"] - down["CVA"]) / (2.0 * bump)
        derivative = aad["AAD"]["CVA"]["alpha_domestic_values"][0]
        self.assertAlmostEqual(
            derivative,
            finite_difference,
            delta=max(abs(finite_difference) * 2.0e-3, 1.0e-4),
        )

    def test_fx_cell_average_integrates_linear_positive_part(self):
        values = torch.tensor([[[-1.0, 1.0, 3.0]]], dtype=torch.float64)
        averaged = _positive_part_fx_cell_average(torch, values)
        np.testing.assert_allclose(averaged.numpy(), [[[0.0, 1.0, 2.5]]], atol=1.0e-12)

    def test_exposure_profile_reports_positive_and_negative_values(self):
        config = LgmFxPDEConfig(
            spot=1.08,
            strike=1.10,
            notional_base=1_000.0,
            maturity=1.0,
            domestic_rate=0.0,
            foreign_rate=0.0,
            alpha_domestic=0.0,
            alpha_foreign=0.0,
            kappa_domestic=0.0,
            kappa_foreign=0.0,
            fx_vol=0.0,
            corr_domestic_foreign=0.0,
            corr_domestic_fx=0.0,
            corr_foreign_fx=0.0,
            compute_cva=False,
            compute_dva=False,
            compute_fva=False,
            exposure_times=(0.0, 0.5, 1.0),
            time_steps=10,
            grid_domestic=5,
            grid_foreign=5,
            grid_fx=9,
        )
        long_position = price_lgm_fx_forward_pde_aad(config, calculate_aad=False)
        short_position = price_lgm_fx_forward_pde_aad(
            replace(config, position_sign=-1.0), calculate_aad=False
        )
        self.assertEqual(
            [row["time"] for row in long_position["exposure_profile"]], [0.0, 0.5, 1.0]
        )
        for row in long_position["exposure_profile"]:
            self.assertAlmostEqual(row["EPE"], 0.0, places=8)
            self.assertAlmostEqual(row["ENE"], 20.0, places=8)
        for row in short_position["exposure_profile"]:
            self.assertAlmostEqual(row["EPE"], 20.0, places=8)
            self.assertAlmostEqual(row["ENE"], 0.0, places=8)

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

    def test_continuous_hazard_uses_exact_survival_decrement_and_aad(self):
        config = LgmFxPDEConfig(
            pair="EUR/USD",
            spot=1.20,
            strike=1.00,
            notional_base=100.0,
            maturity=1.0,
            domestic_rate=0.0,
            foreign_rate=0.0,
            alpha_domestic=0.0,
            alpha_foreign=0.0,
            fx_vol=0.0,
            counterparty_hazard=0.20,
            own_hazard=0.0,
            counterparty_recovery=0.40,
            funding_spread=0.0,
            compute_dva=False,
            compute_fva=False,
            grid_domestic=5,
            grid_foreign=5,
            grid_fx=15,
            time_steps=40,
            average_fx_exposure_source=False,
        )
        result = price_lgm_fx_forward_pde_aad(config)
        exposure = config.notional_base * (config.spot - config.strike)
        expected_cva = exposure * (1.0 - config.counterparty_recovery) * (
            1.0 - np.exp(-config.counterparty_hazard * config.maturity)
        )
        expected_hazard_derivative = (
            exposure
            * (1.0 - config.counterparty_recovery)
            * config.maturity
            * np.exp(-config.counterparty_hazard * config.maturity)
        )
        self.assertAlmostEqual(result["CVA"], expected_cva, places=10)
        self.assertAlmostEqual(
            result["AAD"]["CVA"]["counterparty_hazard"],
            expected_hazard_derivative,
            places=9,
        )
        short_config = replace(
            config,
            position_sign=-1.0,
            counterparty_hazard=0.0,
            own_hazard=0.20,
            compute_cva=False,
            compute_dva=True,
        )
        short_result = price_lgm_fx_forward_pde_aad(short_config)
        expected_dva = exposure * (1.0 - short_config.own_recovery) * (
            1.0 - np.exp(-short_config.own_hazard * short_config.maturity)
        )
        expected_own_hazard_derivative = (
            exposure
            * (1.0 - short_config.own_recovery)
            * short_config.maturity
            * np.exp(-short_config.own_hazard * short_config.maturity)
        )
        self.assertAlmostEqual(short_result["DVA"], expected_dva, places=10)
        self.assertAlmostEqual(
            short_result["AAD"]["DVA"]["own_hazard"],
            expected_own_hazard_derivative,
            places=9,
        )

    def test_unused_vector_aad_preserves_shape_and_scalars_stay_scalar(self):
        config = LgmFxPDEConfig(
            maturity=1.0,
            exposure_times=(0.0, 1.0),
            counterparty_survival=(1.0, 0.97),
            compute_dva=False,
            compute_fva=False,
            time_steps=40,
            grid_domestic=5,
            grid_foreign=5,
            grid_fx=15,
        )
        result = price_lgm_fx_forward_pde_aad(config)
        self.assertEqual(result["AAD"]["NPV"]["counterparty_survival"], [0.0])
        self.assertIsInstance(result["AAD"]["NPV"]["counterparty_hazard"], float)
        self.assertEqual(result["AAD"]["DVA"]["own_hazard"], 0.0)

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

    def test_shifted_fx_grid_interpolates_at_initial_moneyness(self):
        config = LgmFxPDEConfig(
            spot=1.20,
            strike=1.00,
            maturity=1.0,
            domestic_rate=0.0,
            foreign_rate=0.0,
            alpha_domestic=0.0,
            alpha_foreign=0.0,
            fx_vol=0.0,
            counterparty_hazard=0.0,
            own_hazard=0.0,
            funding_spread=0.0,
            grid_domestic=5,
            grid_foreign=5,
            grid_fx=15,
            log_fx_width=0.70,
            log_fx_grid_shift=0.02,
            time_steps=40,
        )
        result = price_lgm_fx_forward_pde_aad(config, calculate_aad=False)
        spacing = 2.0 * config.log_fx_width / (config.grid_fx - 1)
        position = (config.log_fx_width - config.log_fx_grid_shift) / spacing
        lower = int(np.floor(position))
        weight = position - lower
        left = -config.log_fx_width + config.log_fx_grid_shift + lower * spacing
        right = left + spacing
        expected = config.notional_base * (
            config.spot * ((1.0 - weight) * np.exp(left) + weight * np.exp(right))
            - config.strike
        )
        self.assertAlmostEqual(result["NPV"], expected, places=8)
        self.assertEqual(result["log_fx_grid_shift"], config.log_fx_grid_shift)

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
        self.assertAlmostEqual(config.maturity, 1.066015420315892, places=12)
        self.assertAlmostEqual(config.exposure_times[1], 0.2459016393442623, places=12)
        self.assertEqual(reference["model_day_counter"], "Actual/Actual (ISDA)")
        self.assertEqual(reference["lgm_volatility_types"], {"USD": "Hagan", "GBP": "Hagan"})
        self.assertEqual(reference["lgm_reversion_types"], {"USD": "HullWhite", "GBP": "HullWhite"})
        self.assertEqual(reference["ore_simulation_measure"], "LGM")
        self.assertEqual(
            reference["python_exposure_measure"], "domestic risk-neutral (bank-account)"
        )
        self.assertTrue(config.alpha_domestic_hagan)
        self.assertTrue(config.alpha_foreign_hagan)
        self.assertAlmostEqual(config.alpha_domestic_values[0], 0.01, places=12)
        maturity_index = config.domestic_curve_times.index(config.maturity)
        self.assertAlmostEqual(config.domestic_curve_dfs[maturity_index], 0.9908572728, places=10)
        self.assertEqual(config.own_hazard, 0.0)
        self.assertEqual(config.funding_spread, 0.0)
        self.assertFalse(reference["dva_enabled"])
        self.assertFalse(reference["fva_enabled"])

    def test_ore_actual_actual_day_count_matches_scenario_grid(self):
        self.assertAlmostEqual(
            _model_year_fraction("2016-02-05", "2017-03-01", "Actual/Actual (ISDA)"),
            1.066015420315892,
            places=12,
        )

    def test_ore_npv_uses_requested_base_currency_when_trade_currency_differs(self):
        with TemporaryDirectory() as temp_dir:
            npv_csv = Path(temp_dir) / "npv.csv"
            npv_csv.write_text(
                "#TradeId,NPV,NpvCurrency,NPV(Base),BaseCurrency\n"
                "FXFWD, -1383456.916150,GBP,-1929383.098295,USD\n",
                encoding="utf-8",
            )
            self.assertAlmostEqual(
                _ore_trade_npv(npv_csv, "FXFWD", base_currency="USD"),
                -1929383.098295,
                places=8,
            )

    def test_ore_exposure_profile_reinstates_pathwise_numeraire(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_cube = root / "rawcube.csv"
            raw_cube.write_text(
                "#Id,NettingSet,DateIndex,Date,Sample,Depth,Value\n"
                "FXFWD,NS,0,2016-02-05,0,0,-100.0\n"
                "FXFWD,NS,1,2016-05-05,1,0,-80.0\n"
                "FXFWD,NS,1,2016-05-05,1,1,50000.0\n"
                "FXFWD,NS,1,2016-05-05,2,0,30.0\n",
                encoding="utf-8",
            )
            scenario_data = root / "scenariodata.csv.gz"
            scenario_data.write_text(
                "# dimDates   : 1\n"
                "# dimSamples : 2\n"
                "# keys       : 1\n"
                "# 2,\n"
                "#date,sample,key,value\n"
                "1,0,0,1.1\n"
                "1,1,0,1.2\n",
                encoding="utf-8",
            )
            profile = _load_numeraire_reinstated_exposure_profile(
                raw_cube,
                scenario_data,
                "FXFWD",
                ["2016-02-05", "2016-05-05"],
                [0, 1],
            )
            self.assertIsNotNone(profile)
            assert profile is not None
            self.assertEqual(profile["reported_epe"], [0.0, 15.0])
            self.assertEqual(profile["reported_ene"], [100.0, 40.0])
            self.assertEqual(profile["value_epe"], [0.0, 18.0])
            self.assertEqual(profile["value_ene"], [100.0, 44.0])

            compressed_scenario_data = root / "scenariodata-compressed.csv.gz"
            with gzip.open(compressed_scenario_data, "wt", encoding="utf-8") as stream:
                stream.write(
                    "# dimDates   : 1\n"
                    "# dimSamples : 2\n"
                    "# keys       : 1\n"
                    "# 2,\n"
                    "#date,sample,key,value\n"
                    "1,0,0,1.1\n"
                    "1,1,0,1.2\n"
                )
            compressed_profile = _load_numeraire_reinstated_exposure_profile(
                raw_cube,
                compressed_scenario_data,
                "FXFWD",
                ["2016-02-05", "2016-05-05"],
                [0, 1],
            )
            self.assertEqual(compressed_profile, profile)

            with raw_cube.open("a", encoding="utf-8") as stream:
                stream.write("FXFWD,NS,1,2016-05-05,2,0,30.0\n")
            with self.assertRaisesRegex(ValueError, "unique and increasing"):
                _load_numeraire_reinstated_exposure_profile(
                    raw_cube,
                    scenario_data,
                    "FXFWD",
                    ["2016-02-05", "2016-05-05"],
                    [0, 1],
                )

    def test_exposure_comparison_does_not_mix_numeraire_and_currency_values(self):
        comparison = compare_lgm_fx_pde_exposure_profiles(
            [{"time": 0.5, "EPE": 20.0, "ENE": 100.0}],
            {
                "model_times": [0.5],
                "ore_dates": ["2020-07-01"],
                "ore_epe": [10.0],
                "ore_ene": [200.0],
                "ore_profile_value_convention": "numeraire-deflated ORE report",
            },
        )
        self.assertEqual(len(comparison), 1)
        self.assertTrue(comparison[0]["matched_ore_date"])
        self.assertFalse(comparison[0]["comparison_available"])
        self.assertEqual(comparison[0]["ore_report_epe"], 10.0)
        self.assertNotIn("epe_abs_diff", comparison[0])

    def test_pathwise_reinstatement_does_not_hide_measure_mismatch(self):
        profile = [{"time": 0.5, "EPE": 20.0, "ENE": 100.0}]
        reference = {
            "model_times": [0.5],
            "ore_dates": ["2020-07-01"],
            "ore_epe": [10.0],
            "ore_ene": [200.0],
            "ore_value_epe": [18.0],
            "ore_value_ene": [90.0],
            "ore_profile_value_convention": "currency values reinstated pathwise",
            "ore_simulation_measure": "LGM",
            "python_exposure_measure": "domestic risk-neutral (bank-account)",
        }
        comparison = compare_lgm_fx_pde_exposure_profiles(profile, reference)
        self.assertFalse(comparison[0]["comparison_available"])
        self.assertEqual(comparison[0]["ore_value_epe"], 18.0)
        self.assertIn("measure mismatch", comparison[0]["comparison_reason"])
        self.assertNotIn("epe_abs_diff", comparison[0])

        reference["ore_simulation_measure"] = "BA"
        aligned = compare_lgm_fx_pde_exposure_profiles(profile, reference)
        self.assertTrue(aligned[0]["comparison_available"])
        self.assertEqual(aligned[0]["epe_abs_diff"], 2.0)

    def test_own_survival_is_loaded_for_fva_when_dva_is_disabled(self):
        case = Path(__file__).resolve().parent / "fixtures/lgm_fx_pde_ore"
        with TemporaryDirectory() as temp_dir:
            temp_case = Path(temp_dir) / "case"
            shutil.copytree(case, temp_case)
            ore_xml = temp_case / "Input/ore.xml"
            tree = ET.parse(ore_xml)
            xva = tree.find("./Analytics/Analytic[@type='xva']")
            assert xva is not None
            params = {node.get("name"): node for node in xva.findall("./Parameter")}
            params["dva"].text = "N"
            params["fva"].text = "Y"
            ET.SubElement(xva, "Parameter", name="dvaName").text = "CPTY_A"
            tree.write(ore_xml, encoding="utf-8", xml_declaration=True)

            config, reference = load_lgm_fx_pde_ore_case(temp_case)

        self.assertFalse(reference["dva_enabled"])
        self.assertTrue(reference["fva_enabled"])
        self.assertEqual(reference["dva_name"], "CPTY_A")
        self.assertEqual(len(config.own_survival), len(config.exposure_times))
        self.assertGreater(config.own_survival[-1], 0.0)

    def test_ore_case_cva_and_npv_parity(self):
        case = Path(__file__).resolve().parent / "fixtures/lgm_fx_pde_ore"
        result = run_lgm_fx_pde_ore_case(case)
        self.assertLess(abs(result["cva_rel_diff_vs_ore"]), 0.02)
        self.assertLess(abs(result["npv_rel_diff_vs_ore"]), 2.0e-5)
        self.assertEqual(
            len(result["exposure_profile"]), len(result["exposure_profile_comparison"])
        )
        self.assertTrue(
            all(row["matched_ore_date"] for row in result["exposure_profile_comparison"])
        )
        self.assertTrue(
            all(not row["comparison_available"] for row in result["exposure_profile_comparison"])
        )
        self.assertEqual(result["DVA"], 0.0)
        self.assertEqual(result["FVA"], 0.0)


if __name__ == "__main__":
    unittest.main()
