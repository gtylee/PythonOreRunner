from __future__ import annotations

import importlib.util
from pathlib import Path


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/diagnostics/trace_python_closeout_coupons.py"
_SPEC = importlib.util.spec_from_file_location("trace_python_closeout_coupons", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_DIAG = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DIAG)


def _python_row(leg_kind: str, sign: float, flow_index: int, path_index: int = 0) -> dict:
    return {
        "trade_id": "Swap_1",
        "path_index": path_index,
        "observation_date": "2016-02-19",
        "closeout_date": "2016-03-04",
        "leg_index": 0 if leg_kind == "FIXED" else 1,
        "flow_index": flow_index,
        "leg_kind": leg_kind,
        "leg_sign": sign,
        "pay_date": "2016-09-05",
        "accrual_start_date": "2016-03-07",
        "accrual_end_date": "2016-09-05",
        "fixing_date": "2016-03-03" if leg_kind == "FLOATING" else None,
        "coupon_rate": 0.01 if leg_kind == "FLOATING" else None,
        "cashflow_amount_signed": sign * 100.0,
        "discount_factor": 0.99,
        "fx_to_report": 1.0,
        "valuation_numeraire": 1.0,
        "normalized_report_pv": sign * 99.0,
    }


def _ore_row(leg_index: int, flow_index: int, amount: float, sample: int | None = None) -> dict:
    return {
        "trade_id": "Swap_1",
        "sample": sample,
        "observation_date": "2016-02-19",
        "closeout_date": "2016-03-04",
        "leg_index": leg_index,
        "flow_index": flow_index,
        "pay_date": "2016-09-05",
        "accrual_start": "2016-03-07",
        "accrual_end": "2016-09-05",
        "fixing_date": "2016-03-03" if leg_index == 1 else None,
        "amount": amount,
        "rate": 0.01,
        "df": 0.99,
    }


def test_trace_pairs_by_coupon_dates_not_filtered_array_index() -> None:
    python = [_python_row("FLOATING", -1.0, 7)]
    ore = [_ore_row(1, 19, 100.0)]
    marks = {
        ("Swap_1", "2016-02-19", "2016-03-04"): {
            "fx_to_eur": 1.0,
            "numeraire": 1.0,
            "npv_normalized": -99.0,
        }
    }

    result = _DIAG._compare_traces(python, ore, marks)

    assert result["matched_coupon_rows"] == 1
    assert result["coupon_comparisons"][0]["flow_index_python"] == 7
    assert result["coupon_comparisons"][0]["flow_index_ore"] == 19


def test_trace_reapplies_leg_direction_to_native_unsigned_coupon_amount() -> None:
    python = [_python_row("FIXED", -1.0, 7)]
    ore = [_ore_row(0, 7, 100.0)]
    marks = {
        ("Swap_1", "2016-02-19", "2016-03-04"): {
            "fx_to_eur": 1.0,
            "numeraire": 1.0,
            "npv_normalized": -99.0,
        }
    }

    result = _DIAG._compare_traces(python, ore, marks)

    assert result["coupon_comparisons"][0]["ore_amount_signed"] == -100.0
    assert result["coupon_comparisons"][0]["amount_gap"] == 0.0


def test_trace_does_not_pair_different_path_indices() -> None:
    python = [_python_row("FLOATING", -1.0, 7, path_index=127)]
    ore = [_ore_row(1, 19, 100.0, sample=0)]
    marks = {
        ("Swap_1", "2016-02-19", "2016-03-04", 0): {
            "sample": 0,
            "fx_to_eur": 1.0,
            "numeraire": 1.0,
            "npv_normalized": -99.0,
        }
    }

    result = _DIAG._compare_traces(python, ore, marks, path_index=127)

    assert result["matched_coupon_rows"] == 0
    assert result["ore_trade_marks"] == 0
    assert result["native_sample_matched"] is False
    assert result["available_ore_sample_indices"] == [0]


def test_trace_fails_closed_when_native_sample_id_is_missing() -> None:
    python = [_python_row("FLOATING", -1.0, 7, path_index=127)]
    ore = [_ore_row(1, 19, 100.0)]
    marks = {
        ("Swap_1", "2016-02-19", "2016-03-04"): {
            "fx_to_eur": 1.0,
            "numeraire": 1.0,
            "npv_normalized": -99.0,
        }
    }

    result = _DIAG._compare_traces(python, ore, marks, path_index=127)

    assert result["matched_coupon_rows"] == 0
    assert result["native_sample_matched"] is False


def test_trace_pairs_same_zero_based_path_index() -> None:
    python = [_python_row("FLOATING", -1.0, 7, path_index=127)]
    ore = [_ore_row(1, 19, 100.0, sample=127)]
    marks = {
        ("Swap_1", "2016-02-19", "2016-03-04", 127): {
            "sample": 127,
            "fx_to_eur": 1.0,
            "numeraire": 1.0,
            "npv_normalized": -99.0,
        }
    }

    result = _DIAG._compare_traces(python, ore, marks, path_index=127)

    assert result["matched_coupon_rows"] == 1
    assert result["native_sample_matched"] is True
    assert result["coupon_comparisons"][0]["amount_gap"] == 0.0
