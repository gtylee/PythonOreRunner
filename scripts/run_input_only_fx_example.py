#!/usr/bin/env python3
"""Run the one-trade GBP/USD input-only CLI example; optionally compare fresh ORE."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "Examples" / "InputOnlyFx" / "Input"
SHARED_INPUT = REPO_ROOT / "Examples" / "InputOnlyFx" / "SharedInput"
ABS_TOLERANCE = 10.0


def _copy_case(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    case = root / "case"
    shutil.copytree(TEMPLATE, case / "Input")
    shutil.copytree(SHARED_INPUT, case / "SharedInput")
    return case


def _load_npv(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"expected exactly one trade row in {path}, got {len(rows)}")
    return rows[0]


def _find_ore_executable(explicit: str | None) -> Path | None:
    candidates = [explicit, os.environ.get("ORE_EXE")]
    engine_root = os.environ.get("ENGINE_REPO_ROOT")
    if engine_root:
        build_dir = Path(engine_root) / "build"
        candidates.append(str(build_dir / "App" / "ore"))
        candidates.extend(str(path) for path in build_dir.glob("*/App/ore"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-ore", action="store_true", help="run ORE in a separate fresh directory and compare NPV")
    parser.add_argument("--ore-exe", help="ORE executable (otherwise use ORE_EXE or ENGINE_REPO_ROOT)")
    args = parser.parse_args()
    ore_exe = _find_ore_executable(args.ore_exe) if args.compare_ore else None
    if args.compare_ore and ore_exe is None:
        parser.error("--compare-ore needs --ore-exe, ORE_EXE, or ENGINE_REPO_ROOT")

    with tempfile.TemporaryDirectory(prefix="pythonore-input-only-fx-") as tmp:
        root = Path(tmp)
        python_case = _copy_case(root / "python")
        python_xml = python_case / "Input" / "ore.xml"
        command = [
            sys.executable,
            "-m",
            "pythonore.apps.ore_snapshot_cli",
            str(python_xml),
            "--output-root",
            str(python_case / "PythonArtifacts"),
        ]
        env = os.environ.copy()
        src_path = str(REPO_ROOT / "src")
        env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)
        python_npv_path = python_case / "Output" / "npv.csv"
        python_row = _load_npv(python_npv_path)
        summary = json.loads((python_case / "PythonArtifacts" / "case" / "summary.json").read_text(encoding="utf-8"))
        if summary.get("parity_status") != "not_compared":
            raise AssertionError("the Python run must be input-only and carry no in-process parity claim")
        print(f"Python input-only NPV (USD): {float(python_row['NPV']):.6f}")
        print(f"Python base NPV (USD): {float(python_row['NPV(Base)']):.6f}")

        if ore_exe is not None:
            ore_case = _copy_case(root / "ore")
            ore_xml = ore_case / "Input" / "ore.xml"
            completed = subprocess.run(
                [str(ore_exe), str(ore_xml)],
                cwd=ore_case,
                text=True,
                capture_output=True,
                check=False,
            )
            if completed.returncode:
                raise RuntimeError(f"fresh ORE baseline failed ({completed.returncode}):\n{completed.stderr}\n{completed.stdout}")
            ore_row = _load_npv(ore_case / "Output" / "npv.csv")
            ore_value = float(ore_row["NPV"])
            py_value = float(python_row["NPV"])
            abs_diff = abs(py_value - ore_value)
            print(f"Fresh ORE NPV (USD): {ore_value:.6f}")
            print(f"Absolute difference (USD): {abs_diff:.6f}; tolerance: {ABS_TOLERANCE:.2f}")
            if abs_diff > ABS_TOLERANCE:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
