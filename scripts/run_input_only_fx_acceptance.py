#!/usr/bin/env python3
"""Compare clean-room Python FX NPV reports with fresh ORE baselines."""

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
FIXTURE = ROOT / "Examples" / "InputOnlyFx"
REFERENCES = FIXTURE / "OreReference"
REPORT_FIELDS = [
    "#TradeId", "TradeType", "Maturity", "MaturityTime", "NPV", "NpvCurrency",
    "NPV(Base)", "BaseCurrency", "Notional", "NotionalCurrency", "Notional(Base)",
    "NettingSet", "CounterParty",
]

CASES = (
    ("3m", "2016-05-05", "GBP", "gbpusd_3m_gbp_npv.csv"),
    ("3m", "2016-05-05", "USD", "gbpusd_3m_usd_npv.csv"),
    ("1y", "2017-02-06", "GBP", "gbpusd_1y_gbp_npv.csv"),
    ("1y", "2017-02-06", "USD", "gbpusd_1y_usd_npv.csv"),
    ("5y", "2021-02-05", "GBP", "gbpusd_5y_gbp_npv.csv"),
    ("5y", "2021-02-05", "USD", "gbpusd_5y_usd_npv.csv"),
)


def _read_report(path: Path) -> tuple[list[str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if len(rows) != 1:
            raise AssertionError(f"expected one report row in {path}, got {len(rows)}")
        return list(reader.fieldnames or []), rows[0]


def _make_case(parent: Path, name: str, *, tenor: str, value_date: str, direction: str) -> Path:
    case = parent / name
    case.mkdir(parents=True)
    shutil.copytree(FIXTURE / "Input", case / "Input")
    shutil.copytree(FIXTURE / "SharedInput", case / "SharedInput")
    portfolio_path = case / "Input" / "portfolio.xml"
    tree = ET.parse(portfolio_path)
    trade = tree.getroot().find("./Trade")
    if trade is None:
        raise ValueError("fixture portfolio has no FX forward")
    trade_id = f"FXFWD_GBPUSD_{tenor}_{direction}"
    trade.set("id", trade_id)
    data = trade.find("./FxForwardData")
    if data is None:
        raise ValueError("fixture trade has no FxForwardData")
    data.find("./ValueDate").text = value_date
    if direction == "GBP":
        data.find("./BoughtCurrency").text = "GBP"
        data.find("./BoughtAmount").text = "10000000"
        data.find("./SoldCurrency").text = "USD"
        data.find("./SoldAmount").text = "12850000"
    else:
        data.find("./BoughtCurrency").text = "USD"
        data.find("./BoughtAmount").text = "12850000"
        data.find("./SoldCurrency").text = "GBP"
        data.find("./SoldAmount").text = "10000000"
    tree.write(portfolio_path, encoding="utf-8", xml_declaration=True)
    if (case / "Output").exists():
        raise AssertionError("clean-room output directory already exists")
    return case


def _run_python(case: Path) -> Path:
    ore_xml = case / "Input" / "ore.xml"
    env = os.environ.copy()
    src_path = str(ROOT / "src")
    env["PYTHONPATH"] = src_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    artifacts = case / "PythonArtifacts"
    subprocess.run(
        [
            sys.executable, "-m", "pythonore.apps.ore_snapshot_cli", str(ore_xml),
            "--output-root", str(artifacts),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    summary = artifacts / case.name / "summary.json"
    if not summary.is_file():
        raise FileNotFoundError(summary)
    import json

    payload = json.loads(summary.read_text(encoding="utf-8"))
    if payload.get("parity_status") != "not_compared":
        raise AssertionError("Python input-only run unexpectedly claimed ORE parity")
    generated = sorted(path.name for path in (case / "Output").iterdir() if path.is_file())
    if generated != ["npv.csv"]:
        raise AssertionError(f"Python generated {generated}; expected only npv.csv")
    return case / "Output" / "npv.csv"


def _run_fresh_ore(case: Path, ore_exe: Path) -> Path:
    completed = subprocess.run(
        [str(ore_exe), "Input/ore.xml"],
        cwd=case,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"fresh ORE failed in {case}:\n{completed.stdout}\n{completed.stderr}")
    return case / "Output" / "npv.csv"


def _compare(actual_path: Path, expected_path: Path, label: str) -> None:
    actual_header, actual = _read_report(actual_path)
    expected_header, expected = _read_report(expected_path)
    if actual_header != REPORT_FIELDS or actual_header != expected_header:
        raise AssertionError(f"{label} report schema differs: Python={actual_header}, ORE={expected_header}")
    if actual.keys() != expected.keys():
        raise AssertionError(f"{label} report columns differ")
    for field in REPORT_FIELDS:
        difference = abs(float(actual[field]) - float(expected[field])) if field in {
            "MaturityTime", "NPV", "NPV(Base)", "Notional", "Notional(Base)"
        } else 0.0
        tolerance = {
            "MaturityTime": 1.0e-6,
            "NPV": 10.0,
            "NPV(Base)": 10.0,
            "Notional": 0.01,
            "Notional(Base)": 0.01,
        }.get(field)
        if tolerance is None:
            if actual[field] != expected[field]:
                raise AssertionError(f"{label} {field} differs: {actual[field]!r} vs {expected[field]!r}")
        elif difference > tolerance:
            raise AssertionError(f"{label} {field} differs by {difference:g}; tolerance {tolerance:g}")
    print(f"{label}: Python NPV {actual['NPV']} {actual['NpvCurrency']}; ORE {expected['NPV']}; schema OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-ore", help="run an independent ORE baseline for every matrix case")
    args = parser.parse_args()
    ore_exe = Path(args.fresh_ore).resolve() if args.fresh_ore else None
    if ore_exe is not None and not ore_exe.is_file():
        parser.error(f"ORE executable does not exist: {ore_exe}")

    with tempfile.TemporaryDirectory(prefix="pythonore-fx-acceptance-") as temp:
        root = Path(temp)
        for tenor, value_date, direction, reference in CASES:
            label = f"gbpusd_{tenor}_{direction.lower()}"
            python_case = _make_case(root, label, tenor=tenor, value_date=value_date, direction=direction)
            python_report = _run_python(python_case)
            if ore_exe is not None:
                ore_case = _make_case(root, f"{label}_ore", tenor=tenor, value_date=value_date, direction=direction)
                ore_report = _run_fresh_ore(ore_case, ore_exe)
            else:
                ore_report = REFERENCES / reference
            _compare(python_report, ore_report, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
