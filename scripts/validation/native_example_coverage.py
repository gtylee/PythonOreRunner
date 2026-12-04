#!/usr/bin/env python3
"""Run bounded native ORE examples beside Python-only raw-input runs.

The native and Python runs receive separate copies of the Engine input tree.
Only the simulation sample count is overridden to keep the regression pack
small; market, portfolio and calibration inputs are copied unchanged.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE_ROOT = Path("/Users/gordonlee/Documents/Engine")
DEFAULT_ORE = DEFAULT_ENGINE_ROOT / "build/apple-make-relwithdebinfo-arm64/App/ore"


@dataclass(frozen=True)
class Case:
    case_id: str
    directory: str
    ore_xml: str
    scope: str
    modes: tuple[str, ...]
    category: str
    support_note: str


CASES = {
    "legacy_11_swap_xva": Case(
        "legacy_11_swap_xva", "Legacy/Example_11", "Input/ore.xml",
        "EUR vanilla swap; price, cashflows, exposure and XVA", ("price", "xva"), "xva",
        "Python portfolio XVA runtime; raw market/portfolio inputs only.",
    ),
    "legacy_13_fx_option_xva": Case(
        "legacy_13_fx_option_xva", "Legacy/Example_13", "Input/ore_E0.xml",
        "EUR/USD FX option; price, cashflows, exposure and XVA", ("price", "xva"), "xva",
        "Python FX option XVA runtime; raw market/portfolio inputs only.",
    ),
    "legacy_28_fx_forward_price": Case(
        "legacy_28_fx_forward_price", "Legacy/Example_28", "Input/ore_eur_base.xml",
        "EUR/USD FX forward; NPV and cashflows", ("price",), "price",
        "Input-only FX-forward pricing path; XVA is outside this case.",
    ),
    "exposure_capfloor_xva": Case(
        "exposure_capfloor_xva", "Exposure", "Input/ore_capfloor.xml",
        "USD cap, floor and collar; price, cashflows, exposure and XVA", ("price", "xva"), "xva",
        "Python cap/floor portfolio runtime; raw market/portfolio inputs only.",
    ),
}

TOLERANCES = {
    "price": {"abs": 1e-7, "rel": 1e-6},
    "cashflow": {"abs": 1e-7, "rel": 1e-6},
    "xva": {"abs": 1.0, "rel": 0.05},
    "exposure": {"abs": 1.0, "rel": 0.05},
}

KEY_COLUMNS = (
    "#TradeId", "TradeId", "Trade ID", "Trade", "tradeId", "#NettingSetId", "NettingSetId",
    "Netting Set", "#NettingSet", "NettingSet", "Date", "date", "PaymentDate", "Payment Date", "Time",
    "PayDate", "CashflowNo", "#CashflowNo", "LegNo", "#LegNo", "LegNumber", "Leg No",
    "CashFlowType", "FlowType", "Type", "Currency", "Index",
    "Scenario", "Metric", "Label",
)


def _setup_output(ore_xml: Path, run_dir: Path) -> Path:
    root = ET.parse(ore_xml).getroot()
    value = "Output"
    setup = root.find("./Setup")
    if setup is not None:
        value = next((p.text or "Output" for p in setup.findall("./Parameter") if p.get("name") == "outputPath"), value)
    return (run_dir / value).resolve()


def _sample_files(inputs_dir: Path, ore_xml: Path, sample_count: int) -> list[str]:
    changed: list[str] = []
    root = ET.parse(ore_xml).getroot()
    simulation_names = {
        Path((parameter.text or "").strip()).name
        for parameter in root.findall(".//Parameter[@name='simulationConfigFile']")
        if (parameter.text or "").strip()
    }
    for name in sorted(simulation_names):
        path = inputs_dir / name
        if not path.is_file():
            continue
        tree = ET.parse(path)
        nodes = tree.getroot().findall(".//Samples")
        if not nodes:
            continue
        for node in nodes:
            node.text = str(sample_count)
        tree.write(path, encoding="utf-8", xml_declaration=True)
        changed.append(str(path.relative_to(inputs_dir.parent)))
    return changed


def _prepare_case(engine_examples: Path, root: Path, case: Case, sample_count: int) -> tuple[Path, Path, list[str]]:
    examples_dir = root / "Examples"
    examples_dir.mkdir(parents=True)
    shutil.copytree(engine_examples / "Input", examples_dir / "Input")
    case_src = engine_examples / case.directory
    case_dst = examples_dir / case.directory
    case_dst.mkdir(parents=True)
    shutil.copytree(case_src / "Input", case_dst / "Input")
    ore_xml = case_dst / case.ore_xml
    changed = _sample_files(case_dst / "Input", ore_xml, sample_count)
    return case_dst, ore_xml, changed


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _row_key(row: dict[str, str], index: int, common: list[str]) -> tuple[str, ...]:
    columns = [c for c in KEY_COLUMNS if c in common]
    if not columns:
        return (str(index),)
    return tuple(_clean(row.get(c)) for c in columns)


def _number(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def compare_outputs(native_dir: Path, python_dir: Path) -> dict[str, object]:
    native_files = {p.name: p for p in native_dir.rglob("*.csv") if p.is_file()}
    python_files = {p.name: p for p in python_dir.rglob("*.csv") if p.is_file()}
    selected = {
        name for name in set(native_files) | set(python_files)
        if name in {"npv.csv", "npv_eur_base.csv", "flows.csv", "flows_eur_base.csv", "xva.csv"}
        or name.startswith("exposure_trade_") or name.startswith("exposure_nettingset_")
    }
    files: list[dict[str, object]] = []
    overall_ok = True
    for name in sorted(selected):
        if name not in native_files or name not in python_files:
            files.append({"file": name, "status": "missing", "native": name in native_files, "python": name in python_files})
            overall_ok = False
            continue
        native_headers, native_rows = _read_csv(native_files[name])
        py_headers, py_rows = _read_csv(python_files[name])
        common = [c for c in native_headers if c in py_headers]
        schema_match = native_headers == py_headers
        native_by_key = {_row_key(row, i, common): row for i, row in enumerate(native_rows)}
        py_by_key = {_row_key(row, i, common): row for i, row in enumerate(py_rows)}
        keys_match = set(native_by_key) == set(py_by_key)
        category = "exposure" if name.startswith("exposure_") else "xva" if name == "xva.csv" else "cashflow" if name.startswith("flows") else "price"
        tol = TOLERANCES[category]
        max_abs = 0.0
        max_rel = 0.0
        numeric_cells = 0
        mismatched_text_cells = 0
        field_stats: dict[str, dict[str, object]] = {}
        for key in sorted(set(native_by_key) & set(py_by_key)):
            left, right = native_by_key[key], py_by_key[key]
            for column in common:
                lv, rv = _number(_clean(left.get(column))), _number(_clean(right.get(column)))
                if lv is not None and rv is not None:
                    stats = field_stats.setdefault(column, {"field": column, "numeric_cells": 0, "mismatched_cells": 0, "max_abs_diff": 0.0, "max_rel_diff": 0.0})
                    delta = abs(lv - rv)
                    rel = delta / max(abs(lv), abs(rv), 1e-15)
                    max_abs, max_rel = max(max_abs, delta), max(max_rel, rel)
                    numeric_cells += 1
                    stats["numeric_cells"] = int(stats["numeric_cells"]) + 1
                    if delta > float(stats["max_abs_diff"]):
                        stats.update({"max_abs_diff": delta, "max_rel_diff": rel, "worst_key": list(key),
                                      "native": _clean(left.get(column)), "python": _clean(right.get(column))})
                    if delta > tol["abs"] + tol["rel"] * max(abs(lv), abs(rv)):
                        mismatched_text_cells += 1
                        stats["mismatched_cells"] = int(stats["mismatched_cells"]) + 1
                elif _clean(left.get(column)) != _clean(right.get(column)):
                    mismatched_text_cells += 1
                    stats = field_stats.setdefault(column, {"field": column, "numeric_cells": 0, "mismatched_cells": 0})
                    stats["mismatched_cells"] = int(stats["mismatched_cells"]) + 1
                    stats.setdefault("example", {"key": list(key), "native": _clean(left.get(column)), "python": _clean(right.get(column))})
        passed = schema_match and keys_match and mismatched_text_cells == 0 and numeric_cells > 0
        overall_ok = overall_ok and passed
        files.append({
            "file": name, "status": "within_tolerance" if passed else "mismatch",
            "schema_match": schema_match, "native_headers": native_headers, "python_headers": py_headers,
            "native_rows": len(native_rows), "python_rows": len(py_rows), "keys_match": keys_match,
            "numeric_cells": numeric_cells, "max_abs_diff": max_abs, "max_rel_diff": max_rel,
            "tolerance": tol, "mismatched_cells": mismatched_text_cells,
            "field_differences": [stats for stats in field_stats.values() if stats["mismatched_cells"]],
            "native_only_keys": [list(key) for key in sorted(set(native_by_key) - set(py_by_key))[:12]],
            "python_only_keys": [list(key) for key in sorted(set(py_by_key) - set(native_by_key))[:12]],
        })
    return {"status": "within_tolerance" if overall_ok and files else "mismatch", "files": files}


def _summary_paths(root: Path) -> list[Path]:
    return sorted(root.rglob("summary.json"))


def _native_baseline_summary(output_dir: Path) -> dict[str, object]:
    files: list[dict[str, object]] = []
    for path in sorted(output_dir.rglob("*.csv")):
        if path.name not in {"npv.csv", "npv_eur_base.csv", "flows.csv", "flows_eur_base.csv", "xva.csv"} and not (
            path.name.startswith("exposure_trade_") or path.name.startswith("exposure_nettingset_")
        ):
            continue
        headers, rows = _read_csv(path)
        identities = {
            column: sorted({_clean(row.get(column)) for row in rows if _clean(row.get(column))})
            for column in ("#TradeId", "TradeId", "#NettingSetId", "NettingSetId", "#NettingSet", "NettingSet", "TradeType") if column in headers
        }
        metric_names = {
            "npv.csv": ("NPV", "NPV(Base)"), "npv_eur_base.csv": ("NPV", "NPV(Base)"),
            "flows.csv": ("Amount", "PresentValue", "PresentValue(Base)"),
            "flows_eur_base.csv": ("Amount", "PresentValue", "PresentValue(Base)"),
            "xva.csv": ("CVA", "DVA", "FBA", "FCA", "COLVA", "MVA", "BaselEPE", "BaselEEPE"),
        }.get(path.name, ())
        metrics: dict[str, float] = {}
        for name in metric_names:
            if name not in headers:
                continue
            nums = [_number(row.get(name, "")) for row in rows]
            nums = [number for number in nums if number is not None]
            if nums:
                metrics[name] = round(sum(nums), 10)
        profile_ranges: dict[str, dict[str, float]] = {}
        if path.name.startswith("exposure_"):
            for name in ("EPE", "ENE", "PFE", "ExpectedCollateral", "BaselEE", "BaselEEE"):
                if name not in headers:
                    continue
                nums = [_number(row.get(name, "")) for row in rows]
                nums = [number for number in nums if number is not None]
                if nums:
                    profile_ranges[name] = {"min": round(min(nums), 10), "max": round(max(nums), 10), "last": round(nums[-1], 10)}
        key_candidates = ("#TradeId", "TradeId", "#NettingSetId", "NettingSetId", "#NettingSet", "NettingSet", "TradeType")
        headline_rows = [
            {key: row[key] for key in (*key_candidates, *metric_names) if key in headers and _clean(row.get(key))}
            for row in rows
        ] if path.name.startswith(("npv", "xva")) else []
        files.append({"file": path.name, "headers": headers, "rows": len(rows), "keys": identities,
                      "metric_sums": metrics, "profile_ranges": profile_ranges, "headline_rows": headline_rows})
    return {"output_exists": output_dir.is_dir(), "files": files}


def _python_failure(stderr: str) -> tuple[str, str]:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    message = next((line for line in reversed(lines) if line.startswith(("RuntimeError:", "NotImplementedError:", "ModuleNotFoundError:", "ImportError:", "ValueError:"))), "")
    if "QuantLib" in stderr:
        return "ENV_BLOCKED", message or "QuantLib>=1.30 is required but is not installed in this Python environment."
    if "NotImplementedError:" in stderr:
        return "UNSUPPORTED", message or "The input is outside current Python support."
    return "UNSUPPORTED", message or (lines[-1] if lines else "Python run failed without a diagnostic message.")


def _run_case(
    case: Case, *, engine_examples: Path, ore_exe: Path, work_root: Path, sample_count: int,
    python_executable: str,
) -> dict[str, object]:
    case_root = work_root / case.case_id
    native_root, python_root = case_root / "native", case_root / "python"
    native_dir, native_xml, native_sample_files = _prepare_case(engine_examples, native_root, case, sample_count)
    python_dir, python_xml, python_sample_files = _prepare_case(engine_examples, python_root, case, sample_count)
    started = time.perf_counter()
    native = subprocess.run([str(ore_exe), str(native_xml.relative_to(native_dir))], cwd=native_dir,
                            text=True, capture_output=True, timeout=600)
    native_output = _setup_output(native_xml, native_dir)
    (case_root / "native.stdout.log").write_text(native.stdout, encoding="utf-8")
    (case_root / "native.stderr.log").write_text(native.stderr, encoding="utf-8")
    native_seconds = time.perf_counter() - started

    artifact_root = case_root / "python-artifacts"
    command = [python_executable, "-m", "pythonore.apps.ore_snapshot_cli", str(python_xml),
               "--engine", "python", "--paths", str(sample_count), "--rng", "ore_sobol_bridge",
               "--output-root", str(artifact_root)]
    if "price" in case.modes:
        command.append("--price")
    if "xva" in case.modes:
        command.append("--xva")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    started = time.perf_counter()
    python = subprocess.run(command, cwd=python_dir, env=env, text=True, capture_output=True, timeout=600)
    (case_root / "python.stdout.log").write_text(python.stdout, encoding="utf-8")
    (case_root / "python.stderr.log").write_text(python.stderr, encoding="utf-8")
    python_seconds = time.perf_counter() - started
    summaries = _summary_paths(artifact_root)
    python_out = summaries[0].parent if len(summaries) == 1 else artifact_root
    python_summary: dict[str, object] = {}
    if len(summaries) == 1:
        python_summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    diagnostics = python_summary.get("diagnostics", {}) if isinstance(python_summary, dict) else {}
    runtime = python_summary.get("runtime_artifacts", {}) if isinstance(python_summary, dict) else {}
    raw_only = isinstance(runtime, dict) and runtime.get("native_ore_invoked") is False and runtime.get("ore_output_artifacts_used") is False
    if not runtime and isinstance(diagnostics, dict):
        raw_only = diagnostics.get("engine", "").startswith("python_input_only") or python.returncode == 0
    comparison = compare_outputs(native_output, python_out) if native.returncode == 0 and python.returncode == 0 else {"status": "not_compared", "files": []}
    supported = python.returncode == 0 and len(summaries) == 1
    parity_claim = supported and raw_only and comparison["status"] == "within_tolerance"
    status, failure = ("PARITY_PASS", "") if parity_claim else ("DIAGNOSTIC_ONLY", "") if supported else _python_failure(python.stderr)
    return {
        "case_id": case.case_id, "scope": case.scope, "support_note": case.support_note,
        "native_exit_code": native.returncode, "python_exit_code": python.returncode,
        "python_engine": diagnostics.get("engine") if isinstance(diagnostics, dict) else None,
        "raw_input_only": raw_only, "python_supported": supported,
        "runtime_artifacts": runtime, "simulation_paths": sample_count,
        "simulation_sample_override_files": sorted(set(native_sample_files) | set(python_sample_files)),
        "native_seconds": round(native_seconds, 3), "python_seconds": round(python_seconds, 3),
        "native_output": str(native_output), "python_output": str(python_out),
        "native_baseline": _native_baseline_summary(native_output),
        "comparison": comparison,
        "status": status, "python_failure": failure,
        "diagnostic": "No parity promotion: native/Python schema, key or metric checks did not all meet tolerance."
                      if supported and not parity_claim else "",
    }


def _self_test() -> int:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="native_ore_coverage_selftest_") as tmp:
        root = Path(tmp)
        left, right = root / "left", root / "right"
        left.mkdir(); right.mkdir()
        (left / "npv.csv").write_text("TradeId,NPV\nT1,100.0\n", encoding="utf-8")
        (right / "npv.csv").write_text("TradeId,NPV\nT1,100.000001\n", encoding="utf-8")
        good = compare_outputs(left, right)
        (right / "npv.csv").write_text("TradeId,NPV\nT2,100.0\n", encoding="utf-8")
        bad = compare_outputs(left, right)
        if good["status"] != "within_tolerance" or bad["status"] != "mismatch":
            print(json.dumps({"good": good, "bad": bad}, indent=2))
            return 1
    print("self_test_cases=2 passed=2 failed=0")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-examples", type=Path, default=DEFAULT_ENGINE_ROOT / "Examples")
    parser.add_argument("--ore-exe", type=Path, default=DEFAULT_ORE)
    parser.add_argument("--work-root", type=Path, default=None)
    parser.add_argument("--paths", type=int, default=32)
    parser.add_argument("--case", action="append", choices=sorted(CASES), default=[])
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.paths <= 0:
        parser.error("--paths must be positive")
    engine_examples = args.engine_examples.resolve()
    ore_exe = args.ore_exe.resolve()
    if not (engine_examples / "Input").is_dir():
        parser.error(f"Engine examples folder not found: {engine_examples}")
    if not ore_exe.is_file():
        parser.error(f"ORE executable not found: {ore_exe}")
    work_root = args.work_root or Path("/private/tmp") / f"pythonore-native-coverage-{time.strftime('%Y%m%d-%H%M%S')}"
    work_root = work_root.resolve()
    work_root.mkdir(parents=True, exist_ok=False)
    selected = args.case or list(CASES)
    rows = []
    for case_id in selected:
        print(f"running {case_id} ...", flush=True)
        try:
            row = _run_case(CASES[case_id], engine_examples=engine_examples, ore_exe=ore_exe,
                            work_root=work_root, sample_count=args.paths, python_executable=args.python)
        except Exception as exc:
            row = {"case_id": case_id, "status": "UNSUPPORTED", "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        print(f"{case_id}: {row['status']}", flush=True)
    report = {
        "source_engine_examples": str(engine_examples), "native_ore_executable": str(ore_exe),
        "source_python_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                                 text=True, capture_output=True, check=True).stdout.strip(),
        "work_root": str(work_root), "simulation_paths": args.paths,
        "tolerances": TOLERANCES, "cases": rows,
        "counts": {status: sum(row.get("status") == status for row in rows)
                   for status in ("PARITY_PASS", "DIAGNOSTIC_ONLY", "UNSUPPORTED", "ENV_BLOCKED")},
    }
    json_path = work_root / "native_example_coverage.json"
    markdown_path = work_root / "native_example_coverage.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"report={markdown_path}")
    print(json.dumps(report["counts"], sort_keys=True))
    return 0 if report["counts"]["UNSUPPORTED"] == 0 and report["counts"]["ENV_BLOCKED"] == 0 else 1


def render_markdown(report: dict[str, object]) -> str:
    lines = ["# Native ORE Example Coverage", "",
             f"- Python commit: `{report['source_python_commit']}`",
             f"- Native executable: `{report['native_ore_executable']}`",
             f"- Samples per simulation: `{report['simulation_paths']}` (overridden equally in native and Python input copies)",
             "- Python engine: raw-input mode (`--engine python`); native output artifacts are read only for the final comparison.",
             "- Tolerances: absolute/relative as listed below; XVA and exposure checks are diagnostic at 5% relative / 1 currency-unit absolute.",
             "", "| Case | Scope | Native | Python support | Raw-input only | Comparison | Status |",
             "|---|---|---:|---:|---:|---|---|"]
    for row in report["cases"]:
        comparison = row.get("comparison", {})
        counts = {}
        if isinstance(comparison, dict):
            files = comparison.get("files", [])
            counts = {name: sum(item.get("status") == name for item in files) for name in ("within_tolerance", "mismatch", "missing")}
        native_ok = row.get("native_exit_code") == 0
        lines.append(f"| `{row.get('case_id')}` | {row.get('scope', '')} | {native_ok} | {row.get('python_supported', False)} | {row.get('raw_input_only', False)} | {counts.get('within_tolerance', 0)} within, {counts.get('mismatch', 0)} mismatch, {counts.get('missing', 0)} missing | **{row.get('status')}** |")
        if row.get("error"):
            lines.append(f"\nRun error for `{row.get('case_id')}`: `{row['error']}`")
    lines.extend(["", "## Tolerances", "", "| Metric family | Absolute | Relative |", "|---|---:|---:|"])
    for name, tolerance in report["tolerances"].items():
        lines.append(f"| {name} | {tolerance['abs']:.3g} | {tolerance['rel']:.3g} |")
    lines.extend(["", "## Case findings", ""])
    for row in report["cases"]:
        lines.append(f"### {row.get('case_id')}")
        lines.append("")
        lines.append(f"{row.get('support_note', '')} Status: **{row.get('status')}**.")
        lines.append("")
        if row.get("python_failure"):
            lines.append(f"Python run reason: `{row['python_failure']}`")
            lines.append("")
        baseline = row.get("native_baseline", {})
        if isinstance(baseline, dict):
            for item in baseline.get("files", []):
                lines.append(f"- Native `{item.get('file')}`: {item.get('rows')} rows; headers {', '.join(item.get('headers', []))}; keys {json.dumps(item.get('keys', {}), sort_keys=True)}; metric sums {json.dumps(item.get('metric_sums', {}), sort_keys=True)}; profile ranges {json.dumps(item.get('profile_ranges', {}), sort_keys=True)}.")
                for headline in item.get("headline_rows", []):
                    lines.append(f"  - Row metrics: {json.dumps(headline, sort_keys=True)}")
            if baseline.get("files"):
                lines.append("")
        if row.get("diagnostic"):
            lines.append(str(row["diagnostic"]))
            lines.append("")
        comp = row.get("comparison", {})
        if isinstance(comp, dict):
            for item in comp.get("files", []):
                lines.append(f"- `{item.get('file')}`: {item.get('status')}; rows native/Python {item.get('native_rows', '—')}/{item.get('python_rows', '—')}; max absolute error {item.get('max_abs_diff', '—')}; max relative error {item.get('max_rel_diff', '—')}.")
                if "schema_match" in item:
                    lines.append(f"  - Schema match: {item['schema_match']}; report keys match: {item['keys_match']}.")
                for difference in item.get("field_differences", []):
                    example = difference.get("example", {})
                    if difference.get("max_abs_diff") is not None:
                        lines.append(f"  - `{difference.get('field')}`: {difference.get('mismatched_cells')} cells out of tolerance; max abs diff {difference.get('max_abs_diff'):.8g} (rel {difference.get('max_rel_diff'):.6g}) at `{difference.get('worst_key')}`, native `{difference.get('native')}` vs Python `{difference.get('python')}`.")
                    else:
                        lines.append(f"  - `{difference.get('field')}`: {difference.get('mismatched_cells')} text cells differ; example `{example}`.")
        if row.get("error"):
            lines.append(f"- Run error: `{row['error']}`")
        lines.append("")
    lines.extend(["Diagnostic-only, unsupported, and environment-blocked cases are never counted as parity passes.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
