import numpy as np
import pytest

from pythonore.runtime.runtime_impl import (
    _netting_set_collateral_end_time,
    _zero_collateral_after_account_close,
    marginal_allocate_trade_exposure_profiles,
    normalize_ore_closeout_paths,
)
from scripts.run_mixed_rates_fx_xva_diagnostic import (
    _compare_collateral_numeraire_paths,
    _compare_trade_xva_rows,
)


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


def test_closeout_values_use_valuation_date_numeraire():
    closeout = np.array([[120.0, 240.0], [150.0, 300.0]])
    valuation_numeraire = np.array([[1.0, 2.0], [1.5, 3.0]])

    adjusted = normalize_ore_closeout_paths(closeout, valuation_numeraire)

    np.testing.assert_allclose(adjusted, [[120.0, 120.0], [100.0, 100.0]])
    with pytest.raises(ValueError, match="must share"):
        normalize_ore_closeout_paths(closeout, np.ones((1, 2)))


def test_csa_account_closes_after_portfolio_maturity_plus_mpor():
    from types import SimpleNamespace

    inputs = SimpleNamespace(
        trade_specs=[
            SimpleNamespace(
                trade=SimpleNamespace(netting_set="NS1", product=None),
                legs={"float_pay_time": np.array([1.0, 2.5])},
                sticky_state=None,
            )
        ],
        valuation_times=np.array([0.0, 3.0]),
        mpor=SimpleNamespace(mpor_years=0.1),
    )
    end_time = _netting_set_collateral_end_time(inputs, "NS1")
    assert end_time == 2.6

    times = np.array([0.0, 2.6, 2.6 + 1.0 / 365.25, 2.7])
    collateral = np.full((times.size, 2), 100.0)
    closed = _zero_collateral_after_account_close(collateral, times, end_time)

    np.testing.assert_allclose(closed[:2], 100.0)
    np.testing.assert_allclose(closed[2:], 0.0)


def test_scheduled_cashflows_override_product_maturity_metadata_for_csa_close():
    from types import SimpleNamespace

    inputs = SimpleNamespace(
        trade_specs=[
            SimpleNamespace(
                trade=SimpleNamespace(
                    netting_set="NS1",
                    product=SimpleNamespace(maturity_years=9.530458590006845),
                ),
                legs={"fixed_pay_time": np.array([8.71038251, 8.737704918032787])},
                sticky_state=None,
            )
        ],
        valuation_times=np.array([0.0, 10.0]),
        mpor=SimpleNamespace(mpor_years=0.038329911019849415),
    )

    end_time = _netting_set_collateral_end_time(inputs, "NS1")

    assert end_time == pytest.approx(8.737704918032787 + 0.038329911019849415)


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


def test_collateral_diagnostic_separates_numeraire_marks_and_net_exposure(tmp_path):
    python_artifacts = tmp_path / "python"
    ore_output = tmp_path / "ore"
    python_artifacts.mkdir()
    ore_output.mkdir()
    (python_artifacts / "summary.json").write_text(
        __import__("json").dumps(
            {
                "diagnostics": {
                    "python_npv_cube_paths": {
                        "T1": {
                            "dates": ["2020-01-01", "2020-01-02"],
                            "npv_paths": [[100.0, 100.0], [100.0, 100.0]],
                            "npv_xva_paths": [[100.0, 100.0], [100 / 1.1, 100 / 1.2]],
                            "closeout_npv_xva_paths": [[100.0, 100.0], [120.0, 120.0]],
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (ore_output / "scenariodata.csv.gz").write_text(
        "# keys : 1\n# 2,\n#date,sample,key,value\n1,0,0,1.1\n1,1,0,1.2\n",
        encoding="utf-8",
    )
    (ore_output / "rawcube.csv").write_text(
        "#Id,NettingSet,DateIndex,Date,Sample,Depth,Value\n"
        "T1,CPTY_A,1,2020-01-02,1,0,100\n"
        "T1,CPTY_A,1,2020-01-02,2,0,100\n"
        "T1,CPTY_A,1,2020-01-02,1,1,132\n"
        "T1,CPTY_A,1,2020-01-02,2,1,144\n",
        encoding="utf-8",
    )
    (ore_output / "netcube.csv").write_text(
        "#Id,NettingSet,DateIndex,Date,Sample,Depth,Value\n"
        "CPTY_A,,1,2020-01-02,1,0,20\n"
        "CPTY_A,,1,2020-01-02,2,0,20\n",
        encoding="utf-8",
    )

    result = _compare_collateral_numeraire_paths(python_artifacts, ore_output)

    assert result["available"]
    first = result["dates"][0]
    assert first["python_vs_ore_numeraire"]["rmse"] < 1.0e-12
    assert first["python_vs_ore_default_mark"]["rmse"] == 0.0
    assert first["python_vs_ore_collateral_balance"]["rmse"] < 1.0e-12
    assert first["python_vs_ore_closeout_value"]["rmse"] < 1.0e-12
    assert first["python_vs_ore_net_exposure"]["rmse"] < 1.0e-12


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
