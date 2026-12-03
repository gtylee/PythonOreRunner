#!/usr/bin/env python3
"""Run an input-only Python XVA diagnostic against a separate fresh ORE baseline.

This is a gap-measurement tool, not an XVA parity acceptance test. It deliberately
returns success when both engines run and emits their report/schema differences.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE_CASE = ROOT / "Examples" / "ExposureWithCollateral" / "Input"
SHARED_INPUT = ROOT / "Examples" / "Input"


def _prepare_case(case_root: Path, *, output_path: str, paths: int, seed: int) -> Path:
    input_dir = case_root / "Input"
    input_dir.mkdir(parents=True)
    shutil.copytree(SOURCE_CASE, input_dir, dirs_exist_ok=True)
    shared_dir = case_root.parent / "Input"
    if not shared_dir.exists():
        shutil.copytree(SHARED_INPUT, shared_dir)

    ore_xml = input_dir / "ore.xml"
    tree = ET.parse(ore_xml)
    root = tree.getroot()
    output_node = root.find("./Setup/Parameter[@name='outputPath']")
    if output_node is None:
        raise ValueError("ORE setup has no outputPath")
    output_node.text = output_path

    simulation_path = input_dir / "simulation.xml"
    simulation_tree = ET.parse(simulation_path)
    simulation = simulation_tree.getroot()
    samples_node = simulation.find("./Parameters/Samples")
    seed_node = simulation.find("./Parameters/Seed")
    if samples_node is None or seed_node is None:
        raise ValueError("simulation.xml is missing Samples or Seed")
    samples_node.text = str(paths)
    seed_node.text = str(seed)
    simulation_tree.write(simulation_path, encoding="utf-8", xml_declaration=True)

    portfolio_path = input_dir / "portfolio.xml"
    portfolio_tree = ET.parse(portfolio_path)
    portfolio = portfolio_tree.getroot()
    for swap in portfolio.findall("./Trade"):
        for trade_actions in list(swap.findall("./TradeActions")):
            swap.remove(trade_actions)
    trade = ET.SubElement(portfolio, "Trade", {"id": "GBPUSD_FWD_1Y"})
    ET.SubElement(trade, "TradeType").text = "FxForward"
    envelope = ET.SubElement(trade, "Envelope")
    ET.SubElement(envelope, "CounterParty").text = "CPTY_A"
    ET.SubElement(envelope, "NettingSetId").text = "CPTY_A"
    forward = ET.SubElement(trade, "FxForwardData")
    for name, value in (
        ("ValueDate", "2017-02-06"),
        ("BoughtCurrency", "GBP"),
        ("BoughtAmount", "10000000"),
        ("SoldCurrency", "USD"),
        ("SoldAmount", "12850000"),
    ):
        ET.SubElement(forward, name).text = value
    portfolio_tree.write(portfolio_path, encoding="utf-8", xml_declaration=True)
    tree.write(ore_xml, encoding="utf-8", xml_declaration=True)
    return ore_xml


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _number(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "")
    if value in {"", "#N/A", "N/A"}:
        return None
    return float(value)


def _absolute_difference(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return abs(left - right)


def _compare_exposure(python_csv: Path, ore_csv: Path) -> dict[str, Any]:
    py_fields, py_rows = _read_csv(python_csv)
    ore_fields, ore_rows = _read_csv(ore_csv)
    py_by_date = {row["Date"]: row for row in py_rows}
    ore_by_date = {row["Date"]: row for row in ore_rows}
    common_dates = sorted(py_by_date.keys() & ore_by_date.keys())
    python_only_dates = sorted(py_by_date.keys() - ore_by_date.keys())
    ore_only_dates = sorted(ore_by_date.keys() - py_by_date.keys())
    fields = [
        "Time",
        "EPE",
        "ENE",
        "PFE",
        "ExpectedCollateral",
        "BaselEE",
        "BaselEEE",
        "TimeWeightedBaselEPE",
        "TimeWeightedBaselEEPE",
    ]
    diffs = {
        field: [
            abs(float(py_by_date[date][field]) - float(ore_by_date[date][field]))
            for date in common_dates
            if py_by_date[date].get(field) not in {"", "#N/A"}
            and ore_by_date[date].get(field) not in {"", "#N/A"}
        ]
        for field in fields
    }
    return {
        "schema_equal": py_fields == ore_fields,
        "python_rows": len(py_rows),
        "ore_rows": len(ore_rows),
        "common_dates": len(common_dates),
        "python_only_dates": len(python_only_dates),
        "ore_only_dates": len(ore_only_dates),
        "python_only_date_examples": python_only_dates[:5],
        "ore_only_date_examples": ore_only_dates[:5],
        "t0_epe_python": _number(py_by_date[common_dates[0]], "EPE") if common_dates else None,
        "t0_epe_ore": _number(ore_by_date[common_dates[0]], "EPE") if common_dates else None,
        "max_abs_difference_by_field": {
            field: max(values) if values else None for field, values in diffs.items()
        },
    }


def _compare_trade_exposures(python_artifacts: Path, ore_output: Path) -> dict[str, Any]:
    summary = json.loads((python_artifacts / "summary.json").read_text(encoding="utf-8"))
    profiles = dict(summary.get("diagnostics", {}).get("python_trade_exposure_profiles", {}))
    metrics = (
        "Time",
        "EPE",
        "ENE",
        "PFE",
        "BaselEE",
        "BaselEEE",
        "TimeWeightedBaselEPE",
        "TimeWeightedBaselEEPE",
    )
    comparisons: dict[str, Any] = {}
    for trade_id in sorted(profiles):
        py_path = python_artifacts / f"exposure_trade_{trade_id}.csv"
        ore_path = ore_output / f"exposure_trade_{trade_id}.csv"
        if not py_path.is_file() or not ore_path.is_file():
            comparisons[trade_id] = {
                "available": False,
                "python_report": py_path.is_file(),
                "ore_report": ore_path.is_file(),
            }
            continue
        py_fields, py_rows = _read_csv(py_path)
        ore_fields, ore_rows = _read_csv(ore_path)
        py_by_date = {row["Date"]: row for row in py_rows}
        ore_by_date = {row["Date"]: row for row in ore_rows}
        dates = sorted(py_by_date.keys() & ore_by_date.keys())
        diff_values: dict[str, list[float]] = {field: [] for field in metrics}
        for day in dates:
            for field in metrics:
                py_value = _number(py_by_date[day], field)
                ore_value = _number(ore_by_date[day], field)
                if py_value is not None and ore_value is not None:
                    diff_values[field].append(abs(py_value - ore_value))
        comparisons[trade_id] = {
            "available": True,
            "schema_equal": py_fields == ore_fields,
            "python_rows": len(py_rows),
            "ore_rows": len(ore_rows),
            "common_dates": len(dates),
            "python_only_dates": len(py_by_date.keys() - ore_by_date.keys()),
            "ore_only_dates": len(ore_by_date.keys() - py_by_date.keys()),
            "t0_epe_python": _number(py_by_date[dates[0]], "EPE") if dates else None,
            "t0_epe_ore": _number(ore_by_date[dates[0]], "EPE") if dates else None,
            "max_abs_difference_by_field": {
                field: max(values) if values else None for field, values in diff_values.items()
            },
        }
    return {
        "trade_count": len(profiles),
        "trades": comparisons,
    }


def _build_diagnostic(python_artifacts: Path, ore_output: Path) -> dict[str, Any]:
    py_npv_path = python_artifacts / "npv.csv"
    ore_npv_path = ore_output / "npv.csv"
    py_xva_path = python_artifacts / "xva.csv"
    ore_xva_path = ore_output / "xva.csv"
    py_npv_fields, py_npv_rows = _read_csv(py_npv_path)
    ore_npv_fields, ore_npv_rows = _read_csv(ore_npv_path)
    py_xva_fields, py_xva_rows = _read_csv(py_xva_path)
    ore_xva_fields, ore_xva_rows = _read_csv(ore_xva_path)
    if not py_npv_rows or not ore_npv_rows or not py_xva_rows or not ore_xva_rows:
        raise RuntimeError("one engine produced an empty NPV or XVA report")

    py_npv_base = _number(py_npv_rows[0], "NPV(Base)")
    ore_npv_base = sum(_number(row, "NPV(Base)") or 0.0 for row in ore_npv_rows)
    summary = json.loads((python_artifacts / "summary.json").read_text(encoding="utf-8"))
    python_trade_npv = dict(summary.get("diagnostics", {}).get("python_trade_t0_npv_base", {}))
    ore_trade_npv = {
        str(row.get("#TradeId") or row.get("TradeId") or ""): _number(row, "NPV(Base)")
        for row in ore_npv_rows
    }
    # Compare native ORE's simulation-generated cube at t0 with its independent
    # pricing report. ORE can optionally apply cubeNpvOverlay; without it these
    # values are intentionally allowed to differ.
    ore_rawcube_path = ore_output / "rawcube.csv"
    ore_rawcube_t0: dict[str, float] = {}
    if ore_rawcube_path.is_file():
        _, rawcube_rows = _read_csv(ore_rawcube_path)
        ore_rawcube_t0 = {
            str(row.get("#Id") or row.get("Id") or ""): float(row["Value"])
            for row in rawcube_rows
            if row.get("DateIndex") == "0" and row.get("Depth") == "0"
        }
    py_xva_total = py_xva_rows[0]
    ore_xva_total = ore_xva_rows[0]
    xva_fields = ("CVA", "DVA", "FBA", "FCA", "BaselEPE", "BaselEEPE")

    py_exposure = python_artifacts / "exposure_nettingset_CPTY_A.csv"
    ore_exposure = ore_output / "exposure_nettingset_CPTY_A.csv"
    result = {
        "diagnostic_only": True,
        "parity_acceptance": False,
        "python_ore_outputs_used_at_runtime": False,
        "npv": {
            "schema_equal": py_npv_fields == ore_npv_fields,
            "python_rows": len(py_npv_rows),
            "ore_rows": len(ore_npv_rows),
            "python_portfolio_npv_base": py_npv_base,
            "ore_sum_trade_npv_base": ore_npv_base,
            "absolute_difference": _absolute_difference(py_npv_base, ore_npv_base),
            "by_trade": {
                trade_id: {
                    "python_base": float(value),
                    "ore_base": ore_trade_npv.get(trade_id),
                    "absolute_difference": _absolute_difference(
                        float(value), ore_trade_npv.get(trade_id)
                    ),
                }
                for trade_id, value in sorted(python_trade_npv.items())
            },
            "ore_simulation_cube_t0_by_trade": {
                trade_id: {
                    "ore_pricing_npv_base": ore_trade_npv.get(trade_id),
                    "ore_simulation_cube_t0_base": cube_value,
                    "simulation_minus_pricing": (
                        None if ore_trade_npv.get(trade_id) is None
                        else cube_value - ore_trade_npv[trade_id]
                    ),
                }
                for trade_id, cube_value in sorted(ore_rawcube_t0.items())
            },
        },
        "xva": {
            "schema_equal": py_xva_fields == ore_xva_fields,
            "python_rows": len(py_xva_rows),
            "ore_rows": len(ore_xva_rows),
            "aggregate_fields": {
                field: {
                    "python": _number(py_xva_total, field),
                    "ore": _number(ore_xva_total, field),
                    "absolute_difference": _absolute_difference(
                        _number(py_xva_total, field), _number(ore_xva_total, field)
                    ),
                }
                for field in xva_fields
            },
        },
        "netting_set_exposure": _compare_exposure(py_exposure, ore_exposure),
        "trade_exposure": _compare_trade_exposures(python_artifacts, ore_output),
    }
    for metric in ("CVA", "DVA", "FBA", "FCA"):
        py_value = result["xva"]["aggregate_fields"][metric]["python"]
        ore_value = result["xva"]["aggregate_fields"][metric]["ore"]
        result["xva"]["aggregate_fields"][metric]["relative_difference"] = (
            None if ore_value in {None, 0.0} else abs(py_value - ore_value) / abs(ore_value)
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore-exe", required=True, help="path to the native ORE executable")
    parser.add_argument("--python-exe", default=sys.executable, help="Python interpreter for the PythonORE CLI")
    parser.add_argument("--paths", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--work-dir", type=Path, help="keep inputs and reports here; must be empty or absent")
    args = parser.parse_args()
    ore_exe = Path(args.ore_exe).resolve()
    if not ore_exe.is_file():
        parser.error(f"ORE executable does not exist: {ore_exe}")
    if args.paths < 2:
        parser.error("--paths must be at least 2")

    temp_context: Any = None
    if args.work_dir is None:
        temp_context = tempfile.TemporaryDirectory(prefix="pythonore-mixed-xva-diagnostic-")
        work_root = Path(temp_context.name)
    else:
        work_root = args.work_dir.resolve()
        if work_root.exists() and any(work_root.iterdir()):
            parser.error(f"--work-dir must be empty: {work_root}")
        work_root.mkdir(parents=True, exist_ok=True)

    try:
        python_case = work_root / "python" / "Examples" / "ExposureWithCollateral"
        ore_case = work_root / "ore" / "Examples" / "ExposureWithCollateral"
        python_xml = _prepare_case(python_case, output_path="Output/python-only", paths=args.paths, seed=args.seed)
        ore_xml = _prepare_case(ore_case, output_path="Output/fresh-ore", paths=args.paths, seed=args.seed)
        python_setup_output = python_case / "Output"
        if python_setup_output.exists():
            raise AssertionError("Python input-only run started with an output directory")

        env = os.environ.copy()
        source_path = str(ROOT / "src")
        env["PYTHONPATH"] = source_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        python_artifact_root = python_case / "Artifacts"
        python_command = [
            args.python_exe,
            "-m",
            "pythonore.apps.ore_snapshot_cli",
            str(python_xml),
            "--price",
            "--xva",
            "--engine",
            "python",
            "--paths",
            str(args.paths),
            "--seed",
            str(args.seed),
            "--xva-mode",
            "ore",
            "--rng",
            "ore_sobol_bridge",
            "--output-root",
            str(python_artifact_root),
        ]
        python_run = subprocess.run(python_command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
        if python_run.returncode != 0:
            raise RuntimeError(f"PythonORE failed:\n{python_run.stdout}\n{python_run.stderr}")
        if python_setup_output.exists():
            raise AssertionError("PythonORE created an ORE Setup/outputPath tree")
        python_summary = python_artifact_root / "ExposureWithCollateral" / "summary.json"
        summary = json.loads(python_summary.read_text(encoding="utf-8"))
        if summary.get("parity_status") != "not_compared" or summary.get("pass_all") is not None:
            raise AssertionError("Python-only run must make no embedded ORE parity claim")
        if summary.get("diagnostics", {}).get("ore_output_artifacts_used_by_runtime") is not False:
            raise AssertionError("Python runtime diagnostics did not confirm input-only execution")

        # Only now run ORE, in a different case tree that the Python process
        # could not inspect.
        ore_run = subprocess.run(
            [str(ore_exe), "Input/ore.xml"], cwd=ore_case, capture_output=True, text=True, check=False
        )
        if ore_run.returncode:
            raise RuntimeError(f"fresh ORE failed:\n{ore_run.stdout}\n{ore_run.stderr}")

        ore_output = ore_case / "Output" / "fresh-ore"
        result = _build_diagnostic(
            python_artifact_root / "ExposureWithCollateral",
            ore_output,
        )
        result["paths"] = args.paths
        result["seed"] = args.seed
        result["rng"] = "ore_sobol_bridge"
        result["python_cli_return_code"] = python_run.returncode
        result["python_runtime_summary"] = str(python_summary)
        print(json.dumps(result, indent=2, sort_keys=True))
    finally:
        if temp_context is not None:
            temp_context.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
