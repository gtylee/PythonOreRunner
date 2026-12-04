import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pythonore.benchmarks.aad_native_compare import compare_factor_rows
from scripts.compare.run_native_ore_quote_bumps import _bumped_market_data


class CompareFactorRowsTests(unittest.TestCase):
    def test_matches_factors_and_reports_signed_and_scaled_differences(self):
        rows = compare_factor_rows(
            [("discount:1Y", 10.5), ("forward:1Y", -19.0)],
            [("DiscountCurve/EUR/0/1Y", 10.0), ("IndexCurve/EUR-EURIBOR-6M/0/1Y", -20.0)],
            factor_map={
                "discount:1Y": "DiscountCurve/EUR/0/1Y",
                "forward:1Y": "IndexCurve/EUR-EURIBOR-6M/0/1Y",
            },
            relative_floor=1.0,
        )
        self.assertEqual([row.same_sign for row in rows], [True, True])
        self.assertEqual([row.absolute_difference for row in rows], [0.5, 1.0])
        self.assertEqual([row.relative_difference for row in rows], [0.05, 0.05])

    def test_rejects_missing_native_factors_instead_of_silently_dropping_risk(self):
        with self.assertRaisesRegex(ValueError, "native ORE factors missing"):
            compare_factor_rows([("1Y", 2.0)], [("2Y", 3.0)])

    def test_rejects_duplicate_factors(self):
        with self.assertRaisesRegex(ValueError, "duplicate AAD factor"):
            compare_factor_rows([("1Y", 1.0), ("1Y", 2.0)], [("1Y", 1.5)])

    def test_native_quote_bump_changes_only_the_requested_quote(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "market.txt"
            destination = Path(temporary) / "bumped.txt"
            source.write_text(
                "20160205 IR_SWAP/RATE/EUR/2D/1D/1Y -0.003134\n"
                "20160205 FX/RATE/EUR/USD 1.100000\n",
                encoding="utf-8",
            )
            changed = _bumped_market_data(
                source, destination, "IR_SWAP/RATE/EUR/2D/1D/1Y", 0.0001
            )
            self.assertEqual(changed, 1)
            self.assertIn("IR_SWAP/RATE/EUR/2D/1D/1Y -0.003034", destination.read_text())
            self.assertIn("FX/RATE/EUR/USD 1.100000", destination.read_text())


if __name__ == "__main__":
    unittest.main()
