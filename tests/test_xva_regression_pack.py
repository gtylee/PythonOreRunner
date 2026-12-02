from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

from run_xva_regression_pack import (
    _compare_netting_profiles,
    _xva_uncertainty_summary,
)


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


def test_xva_uncertainty_keeps_direct_paths_paired_when_correlation_is_strong():
    ore_paths = [1.0, 2.0, 3.0, 4.0]
    python_paths = [1.1, 1.9, 3.2, 3.8]

    result = _xva_uncertainty_summary(ore_paths, python_paths, pairing_requested=True)

    assert result["uncertainty_method"] == "paired"
    assert result["paired_paths"] == 4
    assert result["pathwise_sample_correlation"] > 0.9


def test_xva_uncertainty_downgrades_unmatched_paths_to_independent_error():
    ore_paths = [1.0, 2.0, 3.0, 4.0]
    python_paths = [4.0, 1.0, 4.0, 1.0]

    result = _xva_uncertainty_summary(ore_paths, python_paths, pairing_requested=True)

    assert result["uncertainty_method"] == "unpaired"
    assert result["paired_paths"] == 0
    assert result["pathwise_sample_correlation"] < 0.5
    assert result["unpaired_difference_standard_error"] != result["paired_difference_standard_error"]


def test_netting_profile_comparison_reports_pathwise_uncertainty(tmp_path: Path):
    (tmp_path / "exposure_nettingset_NS.csv").write_text(
        "#NettingSet,Date,Time,EPE,ENE\nNS,2017-01-01,1.000000,5.50,5.00\n",
        encoding="utf-8",
    )
    (tmp_path / "netcube.csv").write_text(
        "#Id,NettingSet,DateIndex,Date,Sample,Depth,Value\n"
        "NS,,1,2017-01-01,0,0,-12\n"
        "NS,,1,2017-01-01,1,0,10\n"
        "NS,,1,2017-01-01,2,0,-8\n"
        "NS,,1,2017-01-01,3,0,12\n",
        encoding="utf-8",
    )
    result = SimpleNamespace(
        exposure_profiles_by_netting_set={
            "NS": {
                "dates": ["2017-01-01"],
                "times": [1.0],
                "closeout_epe": [5.5],
                "closeout_ene": [5.0],
            }
        },
        cubes={
            "exposure_cube": SimpleNamespace(
                payload={"NS": {"closeout_paths": [[-12.0, 10.0, -8.0, 12.0]]}}
            )
        },
    )

    comparison = _compare_netting_profiles(
        result,
        tmp_path,
        abs_tol=0.1,
        rel_tol=0.0,
        pairing_requested=True,
    )

    assert all(point["uncertainty_method"] == "paired" for point in comparison["points"])
    assert all(point["mc_consistent"] for point in comparison["points"])
