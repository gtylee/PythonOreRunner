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
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE_CASE = ROOT / "Examples" / "ExposureWithCollateral" / "Input"
SHARED_INPUT = ROOT / "Examples" / "Input"


def _prepare_case(
    case_root: Path, *, output_path: str, paths: int, seed: int,
    source_input: Path = SOURCE_CASE, store_npv_cube_paths: bool = False
) -> Path:
    input_dir = case_root / "Input"
    input_dir.mkdir(parents=True)
    shutil.copytree(source_input, input_dir, dirs_exist_ok=True)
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
    if store_npv_cube_paths:
        setup = root.find("./Setup")
        ET.SubElement(setup, "Parameter", {"name": "python.store_npv_cube_paths"}).text = "Y"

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
    if not any(node.get("id") == "GBPUSD_FWD_1Y" for node in portfolio.findall("./Trade")):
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


def _xva_report_row_keys(rows: list[dict[str, str]]) -> set[tuple[str, str]]:
    return {
        (
            str(row.get("NettingSetId") or "").strip(),
            str(row.get("#TradeId") or row.get("TradeId") or "").strip(),
        )
        for row in rows
    }


def _ore_xva_allocation_method(ore_output: Path) -> str | None:
    """Read the allocation method from the native baseline's input XML."""
    ore_xml = ore_output.parent.parent / "Input" / "ore.xml"
    if not ore_xml.is_file():
        return None
    root = ET.parse(ore_xml).getroot()
    value = root.findtext(
        "./Analytics/Analytic[@type='xva']/Parameter[@name='allocationMethod']"
    )
    return value.strip() if value and value.strip() else "None"


def _compare_trade_xva_rows(
    python_rows: list[dict[str, str]], ore_rows: list[dict[str, str]]
) -> dict[str, Any]:
    fields = (
        "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP",
        "FBAexAllSP", "FCAexAllSP", "AllocatedCVA", "AllocatedDVA",
        "BaselEPE", "BaselEEPE",
    )

    def _key(row: dict[str, str]) -> tuple[str, str]:
        return (
            str(row.get("NettingSetId") or "").strip(),
            str(row.get("#TradeId") or row.get("TradeId") or "").strip(),
        )

    py_by_key = {_key(row): row for row in python_rows if _key(row)[1]}
    ore_by_key = {_key(row): row for row in ore_rows if _key(row)[1]}
    common = sorted(set(py_by_key) & set(ore_by_key))
    comparisons = {}
    for ns_id, trade_id in common:
        py_row = py_by_key[(ns_id, trade_id)]
        ore_row = ore_by_key[(ns_id, trade_id)]
        comparisons[f"{ns_id}/{trade_id}"] = {
            field: {
                "python": _number(py_row, field),
                "ore": _number(ore_row, field),
                "absolute_difference": _absolute_difference(
                    _number(py_row, field), _number(ore_row, field)
                ),
            }
            for field in fields
        }

    def _allocation_sums(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        netting_sets = sorted({key[0] for key in map(_key, rows) if key[0]})
        for ns_id in netting_sets:
            aggregate = next((r for r in rows if _key(r) == (ns_id, "")), None)
            trade_rows = [r for r in rows if _key(r)[0] == ns_id and _key(r)[1]]
            if aggregate is None:
                continue
            out[ns_id] = {}
            for field in ("AllocatedCVA", "AllocatedDVA"):
                total = sum(float(_number(r, field) or 0.0) for r in trade_rows)
                aggregate_value = _number(aggregate, field)
                out[ns_id][field] = {
                    "trade_row_sum": total,
                    "aggregate_row": aggregate_value,
                    "difference": (
                        None if aggregate_value is None else total - aggregate_value
                    ),
                }
        return out

    return {
        "common_trade_row_count": len(common),
        "python_only_trade_keys": sorted(set(py_by_key) - set(ore_by_key)),
        "ore_only_trade_keys": sorted(set(ore_by_key) - set(py_by_key)),
        "by_trade": comparisons,
        "allocation_row_sums": {
            "python": _allocation_sums(python_rows),
            "ore": _allocation_sums(ore_rows),
        },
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
    # ORE's first row is the netting-set aggregate (blank TradeId), followed by
    # trade rows with standalone XVA plus separately allocated CVA/DVA fields.
    # Python currently emits the netting-set row only.
    ore_xva_total = next(
        (row for row in ore_xva_rows if not str(row.get("#TradeId") or row.get("TradeId") or "").strip()),
        ore_xva_rows[0],
    )
    py_xva_keys = _xva_report_row_keys(py_xva_rows)
    ore_xva_keys = _xva_report_row_keys(ore_xva_rows)
    xva_fields = (
        "CVA", "DVA", "FBA", "FCA", "FBAexOwnSP", "FCAexOwnSP",
        "FBAexAllSP", "FCAexAllSP", "BaselEPE", "BaselEEPE",
    )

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
            "row_coverage_complete": py_xva_keys == ore_xva_keys,
            "python_row_keys": sorted(py_xva_keys),
            "ore_only_row_keys": sorted(ore_xva_keys - py_xva_keys),
            "python_only_row_keys": sorted(py_xva_keys - ore_xva_keys),
            "ore_allocation_method": _ore_xva_allocation_method(ore_output),
            "native_trade_rows_include": [
                "standalone CVA/DVA/FBA/FCA and survival variants",
                "AllocatedCVA/AllocatedDVA from allocated exposure profiles",
            ],
            "python_trade_rows_present": any(trade_id for _, trade_id in py_xva_keys),
            "trade_row_comparison": _compare_trade_xva_rows(py_xva_rows, ore_xva_rows),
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
        "paired_path_comparison": _compare_paired_cube_paths(python_artifacts, ore_output),
        "collateral_numeraire_comparison": _compare_collateral_numeraire_paths(
            python_artifacts, ore_output
        ),
    }
    for metric in ("CVA", "DVA", "FBA", "FCA"):
        py_value = result["xva"]["aggregate_fields"][metric]["python"]
        ore_value = result["xva"]["aggregate_fields"][metric]["ore"]
        result["xva"]["aggregate_fields"][metric]["relative_difference"] = (
            None if ore_value in {None, 0.0} else abs(py_value - ore_value) / abs(ore_value)
        )
    return result


def _compare_paired_cube_paths(python_artifacts: Path, ore_output: Path) -> dict[str, Any]:
    """Compare opt-in Python closeout path vectors with the matching ORE rawcube depth."""
    summary = json.loads((python_artifacts / "summary.json").read_text(encoding="utf-8"))
    py_payloads = dict(summary.get("diagnostics", {}).get("python_npv_cube_paths", {}))
    rawcube_path = ore_output / "rawcube.csv"
    if not py_payloads or not rawcube_path.is_file():
        return {"available": False, "python_path_payloads": bool(py_payloads), "ore_rawcube": rawcube_path.is_file()}
    input_dir = ore_output.parent.parent / "Input"
    ore_xml = input_dir / "ore.xml"
    csa_file = "netting.xml"
    if ore_xml.is_file():
        ore_root = ET.parse(ore_xml).getroot()
        configured_csa = ore_root.findtext("./Analytics/Analytic[@type='xva']/Parameter[@name='csaFile']")
        if configured_csa and configured_csa.strip():
            csa_file = configured_csa.strip()
    netting_path = input_dir / csa_file
    active_csa = False
    if netting_path.is_file():
        netting_root = ET.parse(netting_path).getroot()
        active_csa = any(
            (node.findtext("./ActiveCSAFlag") or "false").strip().lower() == "true"
            for node in netting_root.findall("./NettingSet")
        )
    simulation_xml = input_dir / "simulation.xml"
    closeout_lag = ""
    if simulation_xml.is_file():
        sim_root = ET.parse(simulation_xml).getroot()
        closeout_lag = (sim_root.findtext("./Parameters/CloseOutLag") or "").strip()
    depth = 1 if active_csa and closeout_lag else 0
    grouped: dict[tuple[str, str, str], list[tuple[int, str, float]]] = {}
    with rawcube_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (
                str(row.get("#Id") or row.get("Id") or ""),
                str(row.get("Date") or ""),
                str(row.get("Depth") or "0"),
            )
            try:
                grouped.setdefault(key, []).append((
                    int(row.get("Sample", "0")),
                    str(row.get("DateIndex", "")),
                    float(row["Value"]),
                ))
            except (KeyError, ValueError):
                continue
    # With close-out lag, ORE stores the close-out NPV multiplied by the
    # valuation-date numeraire. Match NettedExposureCalculator's report value
    # by dividing rawcube depth 1 by that same-date numeraire.
    numeraire_by_date_sample: dict[tuple[str, str], float] = {}
    scenario_data = ore_output / "scenariodata.csv.gz"
    if depth == 1 and scenario_data.is_file():
        lines = scenario_data.read_text(encoding="utf-8").splitlines()
        numeraire_key = None
        key_index = 0
        data_lines = []
        for line in lines:
            if line.startswith("#date,"):
                data_lines.append(line[1:])
            elif line.startswith("# "):
                match = re.match(r"#\s*(\d+),", line)
                if match and int(match.group(1)) == 2:
                    numeraire_key = key_index
                if match:
                    key_index += 1
            elif line and not line.startswith("#"):
                data_lines.append(line)
        if numeraire_key is not None:
            for row in csv.DictReader(data_lines):
                if row.get("key") == str(numeraire_key):
                    try:
                        numeraire_by_date_sample[(str(row["date"]), str(row["sample"]))] = float(row["value"])
                    except (KeyError, ValueError):
                        continue

    ore_paths: dict[tuple[str, str, str], np.ndarray] = {}
    for key, values in grouped.items():
        ordered = sorted(values)
        normalized = []
        for sample, date_index, value in ordered:
            if depth == 1 and numeraire_by_date_sample:
                numeraire = numeraire_by_date_sample.get((date_index, str(sample - 1)))
                if numeraire is None or abs(numeraire) <= 1.0e-14:
                    normalized = []
                    break
                value /= numeraire
            normalized.append(value)
        if normalized:
            ore_paths[key] = np.asarray(normalized, dtype=float)

    def _summarize_path_pair(day: str, python: np.ndarray, native: np.ndarray) -> dict[str, Any]:
        diff = python - native
        correlation = (
            float(np.corrcoef(python, native)[0, 1])
            if python.size > 1 and np.std(python) > 0.0 and np.std(native) > 0.0
            else None
        )
        return {
            "date": str(day),
            "paths": int(python.size),
            "mean_bias": float(np.mean(diff)),
            "rmse": float(np.sqrt(np.mean(diff * diff))),
            "max_abs_difference": float(np.max(np.abs(diff))),
            "correlation": correlation,
        }
    comparisons: dict[str, Any] = {}
    for trade_id, payload in sorted(py_payloads.items()):
        dates = list(payload.get("closeout_dates") or [])
        methods = {
            "closeout_date_value": payload.get("closeout_npv_xva_paths"),
            "valuation_date_with_closeout_state": payload.get("sticky_closeout_npv_paths"),
        }
        method_results = {}
        for method, raw_matrix in methods.items():
            matrix = np.asarray(raw_matrix or [], dtype=float)
            points = []
            if matrix.ndim == 2:
                for index, day in enumerate(dates):
                    if index >= matrix.shape[0]:
                        break
                    native = ore_paths.get((trade_id, str(day), str(depth)))
                    python = matrix[index, :]
                    if native is None or native.size != python.size or not python.size:
                        continue
                    points.append(_summarize_path_pair(str(day), python, native))
            method_results[method] = {
                "paired_dates": len(points),
                "first_date": points[0] if points else None,
                "worst_rmse": max(points, key=lambda point: point["rmse"]) if points else None,
                "max_rmse": max((point["rmse"] for point in points), default=None),
            }
        comparisons[trade_id] = {
            "python_dates": len(dates),
            "native_numeraire_adjusted": bool(depth == 1 and numeraire_by_date_sample),
            "methods": method_results,
        }
    return {
        "available": True,
        "depth": depth,
        "active_csa": active_csa,
        "closeout_lag": closeout_lag or None,
        "native_closeout_mark_normalization": "rawcube / valuation_date_numeraire" if depth == 1 else "rawcube NPV",
        "trades": comparisons,
    }


def _compare_collateral_numeraire_paths(
    python_artifacts: Path, ore_output: Path
) -> dict[str, Any]:
    """Decompose early sticky-MPOR exposure into marks, numeraire and VM.

    For zero-threshold/zero-MTA EUR collateral, the ORE net cube stores
    closeout NPV divided by the valuation-date numeraire, less the settled VM
    balance. ORE's collateral helper builds VM from raw default-date NPVs.
    """
    summary = json.loads((python_artifacts / "summary.json").read_text(encoding="utf-8"))
    payloads = dict(summary.get("diagnostics", {}).get("python_npv_cube_paths", {}))
    rawcube_path = ore_output / "rawcube.csv"
    netcube_path = ore_output / "netcube.csv"
    scenario_path = ore_output / "scenariodata.csv.gz"
    if not payloads or not all(p.is_file() for p in (rawcube_path, netcube_path, scenario_path)):
        return {"available": False}

    metadata = []
    scenario_lines = scenario_path.read_text(encoding="utf-8").splitlines()
    csv_lines = []
    for line in scenario_lines:
        if line.startswith("#date,"):
            csv_lines.append(line[1:])
        elif line.startswith("# "):
            spec = line[2:]
            if re.match(r"\d+,", spec):
                metadata.append(spec)
        elif line and not line.startswith("#"):
            csv_lines.append(line)
    numeraire_key = next(
        (
            ordinal
            for ordinal, spec in enumerate(metadata)
            if spec.split(",", 1)[0].strip() == "2"
            and not spec.split(",", 1)[1].strip()
        ),
        None,
    )
    if numeraire_key is None:
        return {"available": False, "reason": "native numeraire key absent"}
    scenario_rows = list(csv.DictReader(csv_lines))
    numeraires = {
        (int(row["date"]), int(row["sample"])): float(row["value"])
        for row in scenario_rows
        if row.get("key") == str(numeraire_key)
    }
    raw_values = {
        (
            str(row.get("#Id") or row.get("Id") or ""),
            int(row["DateIndex"]),
            int(row["Sample"]),
            int(row["Depth"]),
        ): float(row["Value"])
        for row in _read_csv(rawcube_path)[1]
    }
    net_values = {
        (
            str(row.get("#Id") or row.get("Id") or ""),
            int(row["DateIndex"]),
            int(row["Sample"]),
        ): float(row["Value"])
        for row in _read_csv(netcube_path)[1]
    }
    trade_ids = sorted(payloads)
    n_paths = min(
        (len(payloads[trade].get("npv_paths", [[]])[0]) for trade in trade_ids),
        default=0,
    )
    if not n_paths:
        return {"available": False, "reason": "Python paired cube paths absent"}
    python_collateral_report = python_artifacts / "exposure_nettingset_CPTY_A.csv"
    python_report_collateral = {}
    if python_collateral_report.is_file():
        _, exposure_rows = _read_csv(python_collateral_report)
        python_report_collateral = {
            str(row.get("Date") or ""): _number(row, "ExpectedCollateral")
            for row in exposure_rows
        }

    def _stats(python: np.ndarray, native: np.ndarray) -> dict[str, float | None]:
        diff = python - native
        corr = (
            float(np.corrcoef(python, native)[0, 1])
            if python.size > 1 and np.std(python) > 0.0 and np.std(native) > 0.0
            else None
        )
        return {
            "mean_bias": float(np.mean(diff)),
            "rmse": float(np.sqrt(np.mean(diff * diff))),
            "max_abs_difference": float(np.max(np.abs(diff))),
            "correlation": corr,
        }

    date_results = []
    for date_index in range(1, min(4, len(payloads[trade_ids[0]].get("dates", [])))):
        date = str(payloads[trade_ids[0]]["dates"][date_index])
        native_numeraire = np.asarray(
            [numeraires[(date_index, path)] for path in range(n_paths)], dtype=float
        )
        native_default = np.zeros(n_paths, dtype=float)
        native_closeout = np.zeros(n_paths, dtype=float)
        python_default = np.zeros(n_paths, dtype=float)
        python_closeout = np.zeros(n_paths, dtype=float)
        per_trade_default = {}
        for trade_id in trade_ids:
            trade_payload = payloads[trade_id]
            py_default_trade = np.asarray(trade_payload["npv_paths"][date_index], dtype=float)[:n_paths]
            native_default_trade = np.asarray(
                [raw_values[(trade_id, date_index, path + 1, 0)] for path in range(n_paths)],
                dtype=float,
            )
            py_closeout_trade = np.asarray(
                trade_payload["closeout_npv_xva_paths"][date_index], dtype=float
            )[:n_paths]
            native_closeout_trade = np.asarray(
                [
                    raw_values[(trade_id, date_index, path + 1, 1)] / native_numeraire[path]
                    for path in range(n_paths)
                ],
                dtype=float,
            )
            python_default += py_default_trade
            native_default += native_default_trade
            python_closeout += py_closeout_trade
            native_closeout += native_closeout_trade
            per_trade_default[trade_id] = _stats(py_default_trade, native_default_trade)

        native_net_exposure = np.asarray(
            [net_values[("CPTY_A", date_index, path + 1)] for path in range(n_paths)],
            dtype=float,
        )
        native_collateral = native_closeout - native_net_exposure
        # This fixture has zero thresholds, MTA, IA and collateral spreads. ORE's
        # daily NoLag margin calls therefore settle the raw default-date NPV.
        python_collateral = python_default
        date_results.append(
            {
                "date_index": date_index,
                "date": date,
                "python_vs_ore_numeraire": _stats(
                    np.asarray(
                        [
                            payloads[trade_ids[0]]["npv_paths"][date_index][path]
                            / payloads[trade_ids[0]]["npv_xva_paths"][date_index][path]
                            for path in range(n_paths)
                        ],
                        dtype=float,
                    ),
                    native_numeraire,
                ),
                "python_vs_ore_default_mark": _stats(python_default, native_default),
                "python_vs_ore_collateral_balance": _stats(
                    python_collateral, native_collateral
                ),
                "python_report_vs_raw_default_collateral_mean": {
                    "report_expected_collateral": python_report_collateral.get(date),
                    "raw_default_npv_mean": float(np.mean(python_default)),
                    "absolute_difference": (
                        None
                        if python_report_collateral.get(date) is None
                        else abs(
                            float(python_report_collateral[date])
                            - float(np.mean(python_default))
                        )
                    ),
                },
                "python_vs_ore_closeout_value": _stats(python_closeout, native_closeout),
                "python_vs_ore_net_exposure": _stats(
                    python_closeout - python_collateral, native_net_exposure
                ),
                "python_default_mark_bias_by_trade": per_trade_default,
            }
        )
    return {
        "available": bool(date_results),
        "date_mapping": "Python observation index equals ORE cube DateIndex; ORE Sample=Python path+1",
        "ore_closeout_measure": "rawcube depth 1 / valuation-date numeraire",
        "ore_vm_measure": "raw default-date netting NPV; daily NoLag calls; zero-threshold fixture",
        "sticky_mpor_cashflows": "none incorporated by ORE NettedExposureCalculator",
        "dates": date_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore-exe", required=True, help="path to the native ORE executable")
    parser.add_argument("--python-exe", default=sys.executable, help="Python interpreter for the PythonORE CLI")
    parser.add_argument("--paths", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paired-paths", action="store_true", help="store and compare pathwise closeout marks; use <=128 paths")
    parser.add_argument("--input-dir", type=Path, default=SOURCE_CASE, help="raw ORE Input directory to clone into both isolated runs")
    parser.add_argument("--work-dir", type=Path, help="keep inputs and reports here; must be empty or absent")
    args = parser.parse_args()
    ore_exe = Path(args.ore_exe).resolve()
    if not ore_exe.is_file():
        parser.error(f"ORE executable does not exist: {ore_exe}")
    source_input = args.input_dir.resolve()
    if not (source_input / "ore.xml").is_file():
        parser.error(f"--input-dir must contain ore.xml: {source_input}")
    if args.paths < 2:
        parser.error("--paths must be at least 2")
    if args.paired_paths and args.paths > 128:
        parser.error("--paired-paths is limited to 128 paths to cap diagnostic memory use")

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
        python_xml = _prepare_case(
            python_case,
            output_path="Output/python-only",
            paths=args.paths,
            seed=args.seed,
            source_input=source_input,
            store_npv_cube_paths=args.paired_paths,
        )
        ore_xml = _prepare_case(
            ore_case, output_path="Output/fresh-ore", paths=args.paths, seed=args.seed,
            source_input=source_input,
        )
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
