#!/usr/bin/env python3
"""Run isolated native ORE base/up/down valuations for one raw market quote."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET


def _bumped_market_data(source: Path, destination: Path, quote_key: str, bump: float) -> int:
    changed = 0
    output: list[str] = []
    for line in source.read_text(encoding="utf-8").splitlines(keepends=True):
        parts = line.split()
        if len(parts) >= 3 and parts[1] == quote_key:
            parts[-1] = format(float(parts[-1]) + bump, ".15g")
            line = " ".join(parts) + ("\n" if line.endswith("\n") else "")
            changed += 1
        output.append(line)
    if not changed:
        raise ValueError(f"market quote not found: {quote_key}")
    destination.write_text("".join(output), encoding="utf-8")
    return changed


def _npv_value(path: Path, trade_id: str) -> float:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row.get("#TradeId", row.get("TradeId", "")) == trade_id:
                raw = row.get("NPV(Base)") or row.get("NPV")
                if raw is None:
                    raise ValueError("ORE NPV CSV has neither NPV(Base) nor NPV")
                return float(raw)
    raise ValueError(f"trade {trade_id} was not found in {path}")


def run_quote_bumps(
    *, ore_bin: Path, case_root: Path, ore_file: str, trade_id: str,
    quote_key: str, shift: float, output_root: Path,
) -> tuple[list[dict[str, float | str]], Path]:
    input_root = case_root / "Input"
    source_ore = input_root / ore_file
    tree = ET.parse(source_ore)
    root = tree.getroot()
    setup = root.find("./Setup")
    if setup is None:
        raise ValueError("ORE XML has no Setup block")
    params = {node.get("name"): node for node in setup.findall("./Parameter")}
    market_ref = params.get("marketDataFile")
    if market_ref is None or not (market_ref.text or "").strip():
        raise ValueError("ORE XML has no marketDataFile parameter")
    market_source = Path((market_ref.text or "").strip())
    if not market_source.is_absolute():
        candidates = (input_root / market_source, case_root / market_source)
        market_source = next((p for p in candidates if p.exists()), candidates[0])
    if not market_source.is_file():
        raise FileNotFoundError(market_source)

    rows: list[dict[str, float | str]] = []
    for label, bump in (("base", 0.0), ("up", shift), ("down", -shift)):
        run_root = output_root / label
        if run_root.exists():
            raise FileExistsError(run_root)
        run_input = run_root / "Input"
        run_input.mkdir(parents=True)
        shutil.copytree(input_root, run_input, dirs_exist_ok=True)
        run_market = run_input / market_source.name
        shutil.copy2(market_source, run_market)
        if bump:
            _bumped_market_data(market_source, run_market, quote_key, bump)

        run_tree = ET.parse(run_input / ore_file)
        run_root_xml = run_tree.getroot()
        run_setup = run_root_xml.find("./Setup")
        run_params = {node.get("name"): node for node in run_setup.findall("./Parameter")}
        run_params["inputPath"].text = "Input"
        run_params["outputPath"].text = "Output"
        run_params["marketDataFile"].text = str(run_market)
        run_tree.write(run_input / ore_file, encoding="utf-8", xml_declaration=True)
        (run_root / "Output").mkdir()

        started = time.perf_counter()
        proc = subprocess.run(
            [str(ore_bin), str(run_input / ore_file)],
            cwd=run_root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        elapsed = time.perf_counter() - started
        if proc.returncode:
            raise RuntimeError(f"ORE {label} run failed ({proc.returncode}):\n{proc.stdout[-4000:]}")
        npv_file = run_root_xml.find("./Analytics/Analytic[@type='npv']")
        filename = "npv.csv"
        if npv_file is not None:
            for node in npv_file.findall("./Parameter"):
                if node.get("name") == "outputFileName" and node.text:
                    filename = node.text.strip()
        scenario_value = _npv_value(run_root / "Output" / filename, trade_id)
        rows.append({
            "scenario": label, "factor": quote_key,
            "shift": bump, "npv": scenario_value,
            "pnl_vs_base": 0.0 if label == "base" else "",
            "seconds": elapsed,
        })

    base, up, down = (float(row["npv"]) for row in rows)
    for row in rows[1:]:
        row["pnl_vs_base"] = float(row["npv"]) - base
    rows.append({
        "scenario": "central_difference", "factor": quote_key,
        "shift": shift, "npv": (up - down) / 2.0,
        "pnl_vs_base": (up - down) / 2.0,
        "seconds": sum(float(row["seconds"]) for row in rows),
    })
    report = output_root / "quote_bump_results.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("scenario", "factor", "shift", "npv", "pnl_vs_base", "seconds"))
        writer.writeheader()
        writer.writerows(rows)
    return rows, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore-bin", required=True, type=Path)
    parser.add_argument("--case-root", required=True, type=Path, help="Copied case directory containing Input/")
    parser.add_argument("--ore-file", required=True, help="ORE XML filename inside Input/")
    parser.add_argument("--trade-id", required=True)
    parser.add_argument("--quote-key", required=True)
    parser.add_argument("--shift", required=True, type=float)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    rows, report = run_quote_bumps(
        ore_bin=args.ore_bin.resolve(), case_root=args.case_root.resolve(),
        ore_file=args.ore_file, trade_id=args.trade_id, quote_key=args.quote_key,
        shift=args.shift, output_root=args.output_root.resolve(),
    )
    for row in rows:
        print(f"{row['scenario']}: NPV={row['npv']:.12g}; seconds={row['seconds']:.4f}")
    print(f"report={report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
