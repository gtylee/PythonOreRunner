import unittest
import tempfile
import csv
from pathlib import Path

import numpy as np

from pythonore.runtime.runtime_impl import (
    _apply_cube_npv_overlay,
    _apply_cube_npv_overlay_to_depth_zero,
)
from pythonore.workflows.ore_snapshot_cli import _python_cube_npv_overlay_setting
from pythonore.workflows.ore_snapshot_cli import _write_ore_compatible_reports


class TestRuntimeCubeNpvOverlay(unittest.TestCase):
    def test_cli_reads_ore_overlay_setting_and_defaults_to_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = Path(tmp) / "ore.xml"
            xml.write_text(
                "<ORE><Analytics><Analytic type='simulation'>"
                "<Parameter name='active'>Y</Parameter>"
                "</Analytic></Analytics></ORE>",
                encoding="utf-8",
            )
            self.assertEqual(_python_cube_npv_overlay_setting(xml), "N")

            xml.write_text(
                "<ORE><Analytics><Analytic type='simulation'>"
                "<Parameter name='cubeNpvOverlay'>Y</Parameter>"
                "</Analytic></Analytics></ORE>",
                encoding="utf-8",
            )
            self.assertEqual(_python_cube_npv_overlay_setting(xml), "Y")

            xml.write_text(
                "<ORE><Analytics><Analytic type='simulation'>"
                "<Parameter name='cubeNpvOverlay'>maybe</Parameter>"
                "</Analytic></Analytics></ORE>",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "values Y or N"):
                _python_cube_npv_overlay_setting(xml)

    def test_portfolio_report_writes_each_trade_exposure_profile(self):
        profile = {
            "dates": ["2026-01-01", "2026-02-01"],
            "times": [0.0, 0.084932],
            "valuation_epe": [100.0, 90.0],
            "valuation_ene": [0.0, 20.0],
            "valuation_pfe": [100.0, 180.0],
            "closeout_epe": [100.0, 120.0],
            "closeout_ene": [0.0, 10.0],
            "pfe": [100.0, 300.0],
            "basel_ee": [100.0, 121.0],
            "basel_eee": [100.0, 121.0],
            "time_weighted_basel_epe": [100.0, 110.0],
            "time_weighted_basel_eepe": [100.0, 110.0],
        }
        summary = {
            "ore_xml": "",
            "diagnostics": {"python_trade_exposure_profiles": {"IRS_1": profile}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _write_ore_compatible_reports(output_dir, summary)
            with (output_dir / "exposure_trade_IRS_1.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                self.assertEqual(reader.fieldnames[0], "#TradeId")
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["AllocatedEPE"], "#N/A")
            self.assertEqual(rows[1]["EPE"], "90")
            self.assertEqual(rows[1]["ENE"], "20")
            self.assertEqual(rows[1]["PFE"], "180")

    def test_active_csa_netting_uses_closeout_but_trade_report_uses_default_mark(self):
        profile = {
            "dates": ["2026-01-01", "2026-02-01"],
            "times": [0.0, 0.084932],
            "valuation_epe": [100.0, 90.0],
            "valuation_ene": [0.0, 20.0],
            "valuation_pfe": [100.0, 180.0],
            "closeout_epe": [100.0, 120.0],
            "closeout_ene": [0.0, 10.0],
            "pfe": [100.0, 300.0],
            "expected_collateral": [0.0, 0.0],
            "basel_ee": [100.0, 121.0],
            "basel_eee": [100.0, 121.0],
            "time_weighted_basel_epe": [100.0, 110.0],
            "time_weighted_basel_eepe": [100.0, 110.0],
        }
        summary = {
            "ore_xml": "",
            "diagnostics": {
                "python_trade_exposure_profiles": {"IRS_1": profile},
                "python_exposure_profiles_by_netting_set": {"NS1": profile},
                "python_active_csa_netting_sets": ["NS1"],
                "python_xva_calculation_type": "NoLag",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _write_ore_compatible_reports(output_dir, summary)
            with (output_dir / "exposure_trade_IRS_1.csv").open(newline="") as handle:
                trade_rows = list(csv.DictReader(handle))
            with (output_dir / "exposure_nettingset_NS1.csv").open(newline="") as handle:
                netting_rows = list(csv.DictReader(handle))
        self.assertEqual(trade_rows[1]["EPE"], "90")
        self.assertEqual(netting_rows[1]["EPE"], "120.00")

    def test_active_csa_symmetric_netting_uses_default_mark(self):
        profile = {
            "dates": ["2026-01-01", "2026-02-01"],
            "times": [0.0, 0.084932],
            "valuation_epe": [100.0, 90.0],
            "valuation_ene": [0.0, 20.0],
            "valuation_pfe": [100.0, 180.0],
            "closeout_epe": [100.0, 120.0],
            "closeout_ene": [0.0, 10.0],
            "pfe": [100.0, 300.0],
            "expected_collateral": [0.0, 0.0],
            "basel_ee": [100.0, 121.0],
            "basel_eee": [100.0, 121.0],
            "time_weighted_basel_epe": [100.0, 110.0],
            "time_weighted_basel_eepe": [100.0, 110.0],
        }
        summary = {
            "ore_xml": "",
            "diagnostics": {
                "python_exposure_profiles_by_netting_set": {"NS1": profile},
                "python_active_csa_netting_sets": ["NS1"],
                "python_xva_calculation_type": "Symmetric",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _write_ore_compatible_reports(output_dir, summary)
            with (output_dir / "exposure_nettingset_NS1.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(rows[1]["EPE"], "90.00")

    def test_overlay_adds_pricing_minus_cube_t0_to_every_date(self):
        paths = np.asarray(
            [
                [90.0, 210.0],
                [100.0, 220.0],
                [110.0, 230.0],
            ]
        )

        result = _apply_cube_npv_overlay(
            paths,
            t0_index=0,
            pricing_t0_value=np.asarray([100.0, 200.0]),
        )

        np.testing.assert_allclose(result, [[100.0, 200.0], [110.0, 210.0], [120.0, 220.0]])
        self.assertIs(result, paths)

    def test_overlay_changes_default_depth_but_preserves_closeout_depth(self):
        default_paths = np.asarray(
            [
                [90.0, 210.0],
                [100.0, 220.0],
                [110.0, 230.0],
            ]
        )
        closeout_paths = np.asarray([[80.0, 190.0], [95.0, 205.0]])

        adjusted_default, preserved_closeout = _apply_cube_npv_overlay_to_depth_zero(
            default_paths,
            closeout_paths,
            t0_index=0,
            pricing_t0_value=np.asarray([100.0, 200.0]),
        )

        np.testing.assert_allclose(
            adjusted_default,
            [[100.0, 200.0], [110.0, 210.0], [120.0, 220.0]],
        )
        np.testing.assert_array_equal(preserved_closeout, closeout_paths)
        self.assertIs(adjusted_default, default_paths)
        self.assertIsNot(preserved_closeout, closeout_paths)

    def test_overlay_accepts_scalar_pricing_value_and_checks_shape(self):
        paths = np.asarray([[1.0, 1.0], [2.0, 3.0]])
        _apply_cube_npv_overlay(paths, t0_index=0, pricing_t0_value=3.0)
        np.testing.assert_allclose(paths, [[3.0, 3.0], [4.0, 5.0]])

        with self.assertRaisesRegex(ValueError, "one value per NPV cube path"):
            _apply_cube_npv_overlay(
                np.zeros((2, 3)), t0_index=0, pricing_t0_value=np.zeros(2)
            )


if __name__ == "__main__":
    unittest.main()
