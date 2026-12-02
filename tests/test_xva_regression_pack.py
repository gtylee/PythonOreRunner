from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

from run_xva_regression_pack import _compare_netting_profiles


def test_netting_profile_comparison_uses_t0_npv_before_mpor_closeout(tmp_path: Path):
    profile_path = tmp_path / "exposure_nettingset_CPTY_A.csv"
    with profile_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["#NettingSet", "Date", "Time", "EPE", "ENE"])
        writer.writerow(["CPTY_A", "2016-02-05", "0.000000", "598.00", "0.00"])
        writer.writerow(["CPTY_A", "2016-04-05", "0.163934", "11.00", "35.00"])

    result = SimpleNamespace(
        exposure_profiles_by_netting_set={
            "CPTY_A": {
                "dates": ["2016-02-05", "2016-04-05"],
                "times": [0.0, 0.163934],
                # The t0 closeout values are from t0 + MPOR. ORE's first
                # exposure row instead reports current t0 NPV.
                "closeout_epe": [100_000.0, 12.0],
                "closeout_ene": [120_000.0, 34.0],
            }
        }
    )

    comparison = _compare_netting_profiles(
        result,
        tmp_path,
        abs_tol=1.0,
        rel_tol=0.0,
        t0_npv_by_netting_set={"CPTY_A": 598.0},
    )

    points = comparison["points"]
    assert [point["python"] for point in points] == [598.0, 0.0, 12.0, 34.0]
    assert [point["python_basis"] for point in points] == [
        "t0_netting_set_npv",
        "t0_netting_set_npv",
        "closeout_profile",
        "closeout_profile",
    ]
    assert all(point["pass"] for point in points)
