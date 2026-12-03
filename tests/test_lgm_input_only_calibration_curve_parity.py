import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

try:
    import QuantLib as ql
except Exception:  # pragma: no cover - optional dependency
    ql = None

from pythonore.compute.lgm_calibration import build_lgm_swaption_basket, calibrate_lgm_currency
from pythonore.compute import irs_xva_utils
from pythonore.io import ore_snapshot
from pythonore.io.loader import XVALoader
from pythonore.mapping.mapper import map_snapshot
from pythonore.runtime.runtime_impl import PythonLgmAdapter


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_ORE_XML = REPO_ROOT / "Examples" / "ExposureWithCollateral" / "Input" / "ore.xml"

# The independently generated native ORE calibration log reports these 11
# helper market values for each currency. Values are rounded as printed by ORE.
ORE_HELPER_MARKET_VALUES = {
    "EUR": [
        0.0817834, 0.108506, 0.125273, 0.134201, 0.139857, 0.145842,
        0.143893, 0.139113, 0.127305, 0.0967285, 0.0507733,
    ],
    "USD": [
        0.0815615, 0.107179, 0.120822, 0.129075, 0.134738, 0.139032,
        0.129764, 0.121563, 0.103219, 0.0724996, 0.0371023,
    ],
    "GBP": [
        0.0876236, 0.115829, 0.131364, 0.142577, 0.146883, 0.146266,
        0.140470, 0.130070, 0.109140, 0.0768463, 0.0427032,
    ],
}

# Hagan alpha rows from the independent ORE calibration report. These are
# reported at each calibration expiry just before the piecewise boundary.
ORE_HAGAN_ALPHA_VALUES = {
    "EUR": [
        0.0121795, 0.0119468, 0.0118862, 0.0110916, 0.0111041, 0.0116776,
        0.0125519, 0.0139778, 0.0156419, 0.0181743, 0.0177149,
    ],
    "USD": [
        0.0137191, 0.0133843, 0.0126702, 0.0125064, 0.0129345, 0.0131551,
        0.0122065, 0.0134528, 0.0125873, 0.0153664, 0.0164329,
    ],
    "GBP": [
        0.0138932, 0.0136826, 0.0130734, 0.0135457, 0.0122669, 0.0115459,
        0.0130816, 0.0123411, 0.0112167, 0.0144444, 0.0194710,
    ],
}


@unittest.skipIf(ql is None, "QuantLib is required for LGM input-only calibration")
class TestLgmInputOnlyCalibrationCurveParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not EXAMPLE_ORE_XML.exists():
            raise unittest.SkipTest("ExposureWithCollateral input example is unavailable")
        root = ore_snapshot.ET.parse(EXAMPLE_ORE_XML).getroot()
        setup = {
            node.attrib.get("name", ""): (node.text or "").strip()
            for node in root.findall("./Setup/Parameter")
        }
        cls.paths = {
            key: ore_snapshot._resolve_ore_path(setup[key], EXAMPLE_ORE_XML.parent)
            for key in (
                "marketDataFile",
                "curveConfigFile",
                "conventionsFile",
                "marketConfigFile",
            )
        }
        cls.asof_date = setup["asofDate"]
        cls.simulation_xml_path = ore_snapshot._resolve_ore_path(
            "simulation.xml", EXAMPLE_ORE_XML.parent
        )

    def test_ore_helpers_use_active_curves_and_swap_index_conventions(self):
        self.assertEqual(
            ore_snapshot._swap_index_calibration_specs_from_conventions(
                self.paths["conventionsFile"]
            )["USD-CMS-30Y"]["fixed_leg_tenor"],
            "6M",
        )
        self.assertEqual(
            ore_snapshot._swap_index_calibration_specs_from_conventions(
                self.paths["conventionsFile"]
            )["GBP-CMS-30Y"]["fixed_leg_tenor"],
            "6M",
        )
        self.assertEqual(
            ore_snapshot._swap_index_calibration_specs_from_conventions(
                self.paths["conventionsFile"]
            )["GBP-CMS-1Y"]["fixed_leg_tenor"],
            "1Y",
        )

        for ccy, expected_values in ORE_HELPER_MARKET_VALUES.items():
            with self.subTest(currency=ccy):
                config, market_inputs = ore_snapshot._build_python_lgm_market_inputs(
                    ore_xml_path=EXAMPLE_ORE_XML,
                    todaysmarket_xml_path=self.paths["marketConfigFile"],
                    market_data_path=self.paths["marketDataFile"],
                    curve_config_path=self.paths["curveConfigFile"],
                    conventions_path=self.paths["conventionsFile"],
                    simulation_xml_path=self.simulation_xml_path,
                    ccy_key=ccy,
                )
                expected_fixed_tenor = "6M" if ccy in {"USD", "GBP"} else "1Y"
                self.assertEqual(
                    str(market_inputs.swap_index.fixedLegTenor()), expected_fixed_tenor
                )
                basket = build_lgm_swaption_basket(config, market_inputs)
                self.assertEqual(len(basket), 11)
                actual_values = [float(instrument.helper.marketValue()) for instrument in basket]
                self.assertEqual(len(actual_values), len(expected_values))
                for index, (actual, expected) in enumerate(zip(actual_values, expected_values)):
                    with self.subTest(currency=ccy, swaption=index):
                        # ORE's DEBUG calibration report prints six significant
                        # digits; allow its display rounding only.
                        self.assertAlmostEqual(actual, expected, delta=2.0e-6)

                result = calibrate_lgm_currency(config, market_inputs)
                self.assertTrue(result.valid)
                self.assertEqual(len(result.points), 11)
                self.assertLess(
                    max(abs(point.market_value - point.model_value) for point in result.points),
                    1.0e-7,
                )
                for index, (actual, expected) in enumerate(
                    zip(result.volatility.values, ORE_HAGAN_ALPHA_VALUES[ccy])
                ):
                    with self.subTest(currency=ccy, alpha_bucket=index):
                        # ORE's debug report rounds alpha to six significant
                        # digits; this also verifies the GSR-to-Hagan mapping.
                        self.assertAlmostEqual(actual, expected, delta=1.0e-4)

    def test_market_quote_dates_are_normalized_for_asof_validation(self):
        quotes_by_date = ore_snapshot._load_ore_csv_keys_by_date(
            self.paths["marketDataFile"]
        )
        self.assertGreater(len(quotes_by_date[self.asof_date]), 1000)

    def test_input_only_runtime_uses_configured_eur_ois_curve(self):
        snapshot = XVALoader.from_files(
            str(EXAMPLE_ORE_XML.parent), ore_file=EXAMPLE_ORE_XML.name
        )
        params = dict(snapshot.config.params)
        params.update(
            {
                "python.strict_ore_inputs": "Y",
                "python.curve_fit_mode": "ore_fit",
                "python.use_ore_output_curves": "N",
            }
        )
        snapshot = replace(
            snapshot, config=replace(snapshot.config, params=params)
        )
        adapter = PythonLgmAdapter(fallback_to_swig=False)
        adapter._ensure_py_lgm_imports()
        trade_specs, _, _ = adapter._classify_portfolio_trades(
            snapshot, map_snapshot(snapshot)
        )
        runtime_curves = adapter._fit_curves_from_market_quotes(
            snapshot, trade_specs
        )
        self.assertIsNotNone(runtime_curves)

        xml = snapshot.config.xml_buffers
        configured_curves = ore_snapshot.fit_configured_curves_from_quote_inputs(
            snapshot.config.asof,
            snapshot.market.raw_quotes,
            xml["todaysmarket.xml"],
            xml["curveconfig.xml"],
            configuration_id="xois_eur",
            currencies=["EUR", "GBP", "USD"],
            forward_tenors={"EUR": ["3M"], "GBP": ["6M"], "USD": ["3M"]},
            conventions_xml=xml.get("conventions.xml", ""),
        )
        for time in (0.25, 1.0, 5.0):
            with self.subTest(time=time):
                actual = runtime_curves.discount_curves["EUR"](time)
                expected = configured_curves["discount_curves"]["EUR"](time)
                self.assertAlmostEqual(actual, expected, delta=1.0e-10)

    def test_swap_event_times_and_accruals_match_ore_exposure_clock(self):
        snapshot = XVALoader.from_files(
            str(EXAMPLE_ORE_XML.parent), ore_file=EXAMPLE_ORE_XML.name
        )
        adapter = PythonLgmAdapter(fallback_to_swig=False)
        adapter._ensure_py_lgm_imports()
        xml = snapshot.config.xml_buffers
        model_day_counter = adapter._day_counter_from_sim_xml(xml["simulation.xml"])
        self.assertEqual(model_day_counter, "ActualActual(ISDA)")

        trade_specs, _, _ = adapter._classify_portfolio_trades(
            snapshot, map_snapshot(snapshot)
        )
        swap = next(spec for spec in trade_specs if spec.trade.trade_id == "Swap_2")
        legs = swap.legs
        pay_date_time = irs_xva_utils._time_from_dates(
            date(2016, 2, 5), date(2024, 9, 5), model_day_counter
        )
        coupon_idx = int(
            abs(legs["fixed_pay_time"] - pay_date_time).argmin()
        )
        self.assertAlmostEqual(legs["fixed_pay_time"][coupon_idx], pay_date_time, places=12)
        self.assertAlmostEqual(legs["fixed_accrual"][coupon_idx], 1.0, places=12)
        self.assertAlmostEqual(legs["fixed_amount"][coupon_idx], 300_000.0, places=8)

        _, observation_times, observation_dates, _ = adapter._build_exposure_grid(
            snapshot, xml
        )
        observation_idx = observation_dates.index("2024-09-06")
        self.assertLess(
            legs["fixed_pay_time"][coupon_idx], observation_times[observation_idx]
        )


if __name__ == "__main__":
    unittest.main()
