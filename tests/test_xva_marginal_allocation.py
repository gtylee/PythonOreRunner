import numpy as np
import pytest

from pythonore.runtime.runtime_impl import marginal_allocate_trade_exposure_profiles
from scripts.run_mixed_rates_fx_xva_diagnostic import _compare_trade_xva_rows


def test_marginal_allocation_uses_default_trade_npvs_when_balance_is_zero():
    netting = np.array([[80.0, -50.0]])
    collateral = np.zeros_like(netting)
    trades = {
        "A": np.array([[100.0, 20.0]]),
        "B": np.array([[-20.0, -70.0]]),
    }

    allocated = marginal_allocate_trade_exposure_profiles(netting, collateral, trades, 1.0)

    np.testing.assert_allclose(allocated["A"][0], [50.0])
    np.testing.assert_allclose(allocated["B"][0], [-10.0])
    np.testing.assert_allclose(allocated["A"][1], [-10.0])
    np.testing.assert_allclose(allocated["B"][1], [35.0])
    np.testing.assert_allclose(allocated["A"][0] + allocated["B"][0], [40.0])
    np.testing.assert_allclose(allocated["A"][1] + allocated["B"][1], [25.0])


def test_marginal_allocation_uses_proportional_and_equal_split_branches():
    netting = np.array([[80.0, 0.25]])
    collateral = np.array([[30.0, 0.05]])
    trades = {
        "A": np.array([[60.0, 10.0]]),
        "B": np.array([[20.0, -9.75]]),
    }

    allocated = marginal_allocate_trade_exposure_profiles(netting, collateral, trades, 1.0)

    np.testing.assert_allclose(allocated["A"][0], [18.8])
    np.testing.assert_allclose(allocated["B"][0], [6.3])
    np.testing.assert_allclose(allocated["A"][0] + allocated["B"][0], [25.1])


def test_trade_xva_comparator_keys_netting_set_and_trade_and_reports_allocations():
    py_rows = [
        {"#TradeId": "", "NettingSetId": "NS1", "CVA": "10", "AllocatedCVA": "10"},
        {"#TradeId": "T1", "NettingSetId": "NS1", "CVA": "4", "AllocatedCVA": "3"},
        {"#TradeId": "T1", "NettingSetId": "NS2", "CVA": "5", "AllocatedCVA": "4"},
    ]
    ore_rows = [
        {"#TradeId": "", "NettingSetId": "NS1", "CVA": "9", "AllocatedCVA": "9"},
        {"#TradeId": "T1", "NettingSetId": "NS1", "CVA": "3", "AllocatedCVA": "2"},
        {"#TradeId": "T1", "NettingSetId": "NS2", "CVA": "6", "AllocatedCVA": "5"},
    ]

    result = _compare_trade_xva_rows(py_rows, ore_rows)

    assert result["common_trade_row_count"] == 2
    assert result["by_trade"]["NS1/T1"]["CVA"]["absolute_difference"] == 1.0
    assert result["by_trade"]["NS2/T1"]["CVA"]["absolute_difference"] == 1.0
    assert result["allocation_row_sums"]["python"]["NS1"]["AllocatedCVA"] == {
        "trade_row_sum": 3.0,
        "aggregate_row": 10.0,
        "difference": -7.0,
    }


@pytest.mark.parametrize(
    "netting,collateral,trades,limit",
    [
        (np.ones(2), np.ones(2), {"A": np.ones((1, 2))}, 1.0),
        (np.ones((1, 2)), np.ones((1, 2)), {}, 1.0),
        (np.ones((1, 2)), np.ones((1, 2)), {"A": np.ones((1, 2))}, 0.0),
        (np.ones((1, 2)), np.ones((1, 2)), {"A": np.ones((2, 2))}, 1.0),
    ],
)
def test_marginal_allocation_rejects_invalid_shapes_and_limits(netting, collateral, trades, limit):
    with pytest.raises(ValueError):
        marginal_allocate_trade_exposure_profiles(netting, collateral, trades, limit)
