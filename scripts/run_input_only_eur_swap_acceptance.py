#!/usr/bin/env python3
"""Run a clean-room EUR swap with PythonORE and compare to a fresh ORE run."""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "Examples" / "MinimalSetup" / "Input"
NUMERIC_FIELDS = {"MaturityTime", "NPV", "NPV(Base)", "Notional", "Notional(Base)"}
CASHFLOW_NUMERIC_FIELDS = {
    "CashflowNo", "LegNo", "Amount", "Coupon", "Accrual", "AccruedAmount", "fixingValue",
    "Notional", "DiscountFactor", "PresentValue", "FXRate(Local-Base)", "PresentValue(Base)",
}


def _prepare_case(case: Path) -> Path:
    case.mkdir(parents=True)
    input_dir = case / "Input"
    shutil.copytree(INPUT, input_dir)
    ore_xml = input_dir / "ore.xml"
    tree = ET.parse(ore_xml)
    root = tree.getroot()
    root.find("./Setup/Parameter[@name='outputPath']").text = "Output"
    for analytic in root.findall("./Analytics/Analytic"):
        active = analytic.find("./Parameter[@name='active']")
        if active is not None:
            active.text = "Y" if analytic.get("type") in {"npv", "cashflow"} else "N"
    tree.write(ore_xml, encoding="utf-8", xml_declaration=True)
    if (case / "Output").exists():
        raise AssertionError("input-only case must start with no output directory")
    return ore_xml


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _compare(actual_path: Path, expected_path: Path, numeric_fields: set[str], label: str) -> tuple[int, float]:
    actual_fields, actual_rows = _read(actual_path)
    expected_fields, expected_rows = _read(expected_path)
    if actual_fields != expected_fields:
        raise AssertionError(f"{label} schema differs: Python={actual_fields}, ORE={expected_fields}")
    if len(actual_rows) != len(expected_rows):
        raise AssertionError(f"{label} row count differs: Python={len(actual_rows)}, ORE={len(expected_rows)}")
    max_diff = 0.0
    numeric_count = 0
    for row_number, (actual, expected) in enumerate(zip(actual_rows, expected_rows), start=1):
        for field in actual_fields:
            if field in numeric_fields and actual[field] not in {"", "#N/A"} and expected[field] not in {"", "#N/A"}:
                difference = abs(float(actual[field]) - float(expected[field]))
                max_diff = max(max_diff, difference)
                numeric_count += 1
                if difference > 1.0e-6:
                    raise AssertionError(f"{label} row {row_number} {field} differs by {difference:g}")
            elif actual[field] != expected[field]:
                raise AssertionError(f"{label} row {row_number} {field} differs: {actual[field]!r} vs {expected[field]!r}")
    print(f"{label}: {len(actual_rows)} rows, schema equal, max numeric difference {max_diff:.3g}")
    return numeric_count, max_diff


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore-exe", required=True, help="path to the native ORE executable")
    args = parser.parse_args()
    ore_exe = Path(args.ore_exe).resolve()
    if not ore_exe.is_file():
        parser.error(f"ORE executable does not exist: {ore_exe}")

    with tempfile.TemporaryDirectory(prefix="pythonore-input-only-eur-swap-") as temp:
        root = Path(temp)
        python_xml = _prepare_case(root / "python")
        python_output = root / "python" / "Output"
        artifacts = root / "python" / "Artifacts"
        env = os.environ.copy()
        src = str(ROOT / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(
            [sys.executable, "-m", "pythonore.apps.ore_snapshot_cli", str(python_xml), "--output-root", str(artifacts)],
            cwd=ROOT, env=env, check=True,
        )
        summary = artifacts / "python" / "summary.json"
        import json
        payload = json.loads(summary.read_text(encoding="utf-8"))
        if payload.get("parity_status") != "not_compared":
            raise AssertionError("Python input-only summary must make no embedded ORE parity claim")
        if sorted(p.name for p in python_output.iterdir()) != ["flows.csv", "npv.csv"]:
            raise AssertionError("Python input-only run must create only the requested reports")

        ore_xml = _prepare_case(root / "ore")
        completed = subprocess.run(
            [str(ore_exe), "Input/ore.xml"], cwd=root / "ore", capture_output=True, text=True, check=False
        )
        if completed.returncode:
            raise RuntimeError(f"fresh ORE failed:\n{completed.stdout}\n{completed.stderr}")
        ore_output = root / "ore" / "Output"
        _compare(python_output / "npv.csv", ore_output / "npv.csv", NUMERIC_FIELDS, "npv.csv")
        _compare(python_output / "flows.csv", ore_output / "flows.csv", CASHFLOW_NUMERIC_FIELDS, "flows.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
