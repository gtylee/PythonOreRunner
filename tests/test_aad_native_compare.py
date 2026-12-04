import unittest

from pythonore.benchmarks.aad_native_compare import compare_factor_rows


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


if __name__ == "__main__":
    unittest.main()
