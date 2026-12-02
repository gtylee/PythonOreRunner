from math import isclose
from types import SimpleNamespace
from unittest.mock import patch

from pythonore.domain.dataclasses import MarketQuote
from pythonore.runtime.sensitivity import (
    OreSnapshotPythonLgmSensitivityComparator,
    PythonSensitivityEntry,
    normalize_ore_factor,
    normalize_raw_quote_key,
)


def test_ore_sensitivity_rows_are_summed_by_factor_across_netting_sets(tmp_path):
    sensitivity_file = tmp_path / "xva_zero_sensitivity_cva.csv"
    sensitivity_file.write_text(
        "#NettingSetId,TradeId,IsPar,Factor_1,ShiftSize_1,Factor_2,ShiftSize_2,Currency,Base XVA,Delta,Gamma\n"
        "NS_A,,false,DiscountCurve/EUR/1/5Y,0.0001,,0,EUR,10,4,0\n"
        "NS_B,,false,DiscountCurve/EUR/1/5Y,0.0001,,0,EUR,20,-3,0\n",
        encoding="utf-8",
    )
    comparator = OreSnapshotPythonLgmSensitivityComparator(engine=SimpleNamespace())
    python_entry = PythonSensitivityEntry(
        raw_quote_key="EUR 5Y",
        normalized_factor="zero:EUR:5Y",
        ore_factor="DiscountCurve/EUR/1/5Y",
        shift_size=0.0001,
        base_value=0.0,
        base_metric_value=0.0,
        bumped_up_metric_value=1.0,
        bumped_down_metric_value=-1.0,
        delta=1.0,
    )
    with patch.object(comparator, "compute_python_sensitivities", return_value=[python_entry]):
        result = comparator.compare(object(), metric="CVA", output_dir=tmp_path)

    comparison = result["comparisons"][0]
    assert comparison.ore_delta == 1.0
    assert comparison.python_delta == 1.0
    assert comparison.netting_set_ids == ("NS_A", "NS_B")


def test_fx_spot_factor_uses_market_quote_orientation_and_bump_units():
    assert normalize_ore_factor("FXSpot/USDEUR/0/spot") == "fx:EURUSD"
    assert normalize_raw_quote_key("FX/RATE/EUR/USD") == "fx:EURUSD"

    comparator = OreSnapshotPythonLgmSensitivityComparator.__new__(OreSnapshotPythonLgmSensitivityComparator)
    raw_spot = 1.132337
    inverse_shift = 0.008831
    up, down = comparator._bumped_quote_values(
        [MarketQuote(date="2016-02-05", key="FX/RATE/EUR/USD", value=raw_spot)],
        normalized_factor="fx:EURUSD",
        shift_size=inverse_shift,
        bump_mode="inverse_fx_spot",
    )
    assert isclose(1.0 / up[0], 1.0 / raw_spot + inverse_shift)
    assert isclose(1.0 / down[0], 1.0 / raw_spot - inverse_shift)


def test_ore_index_curve_factor_keeps_full_curve_identity():
    euribor = normalize_ore_factor("IndexCurve/EUR-EURIBOR-6M/0/5Y")
    libor = normalize_ore_factor("IndexCurve/EUR-LIBOR-6M/0/5Y")

    assert euribor == "fwd:EUR:EURIBOR-6M:5Y"
    assert libor == "fwd:EUR:LIBOR-6M:5Y"
    assert euribor != libor
    assert normalize_raw_quote_key("IR_SWAP/RATE/EUR/2D/EUR-EURIBOR-6M/5Y") == euribor


def test_comparator_keeps_same_tenor_index_curves_as_separate_risks(tmp_path):
    sensitivity_file = tmp_path / "xva_zero_sensitivity_cva.csv"
    sensitivity_file.write_text(
        "#NettingSetId,TradeId,IsPar,Factor_1,ShiftSize_1,Factor_2,ShiftSize_2,Currency,Base XVA,Delta,Gamma\n"
        "NS_A,,false,IndexCurve/EUR-EURIBOR-6M/0/5Y,0.0001,,0,EUR,10,4,0\n"
        "NS_A,,false,IndexCurve/EUR-LIBOR-6M/0/5Y,0.0001,,0,EUR,20,-3,0\n",
        encoding="utf-8",
    )
    comparator = OreSnapshotPythonLgmSensitivityComparator(engine=SimpleNamespace())
    python_entries = [
        PythonSensitivityEntry(
            raw_quote_key="EURIBOR 5Y",
            normalized_factor="fwd:EUR:EURIBOR-6M:5Y",
            ore_factor="IndexCurve/EUR-EURIBOR-6M/0/5Y",
            shift_size=1.0e-4,
            base_value=0.0,
            base_metric_value=0.0,
            bumped_up_metric_value=4.0,
            bumped_down_metric_value=0.0,
            delta=4.0,
        ),
        PythonSensitivityEntry(
            raw_quote_key="LIBOR 5Y",
            normalized_factor="fwd:EUR:LIBOR-6M:5Y",
            ore_factor="IndexCurve/EUR-LIBOR-6M/0/5Y",
            shift_size=1.0e-4,
            base_value=0.0,
            base_metric_value=0.0,
            bumped_up_metric_value=-3.0,
            bumped_down_metric_value=0.0,
            delta=-3.0,
        ),
    ]
    with patch.object(comparator, "compute_python_sensitivities", return_value=python_entries):
        result = comparator.compare(object(), metric="CVA", output_dir=tmp_path)

    assert len(result["comparisons"]) == 2
    by_factor = {entry.normalized_factor: entry.ore_delta for entry in result["comparisons"]}
    assert by_factor == {
        "fwd:EUR:EURIBOR-6M:5Y": 4.0,
        "fwd:EUR:LIBOR-6M:5Y": -3.0,
    }
