#!/usr/bin/env python3
"""Export run_case_sensitivities output for comparison with native ORE CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from pythonore.runtime.case_sensitivity import run_case_sensitivities


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ore-xml", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metric", choices=("NPV", "CVA"), default="NPV")
    parser.add_argument("--method", choices=("aad", "auto", "quote-bump"), default="aad")
    parser.add_argument("--trade-id")
    parser.add_argument("--netting-set")
    parser.add_argument("--quote-key", action="append", help="market quote to bump; repeat for multiple keys")
    parser.add_argument("--paths", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shift", type=float, default=1.0e-4)
    parser.add_argument(
        "--sum-curve-nodes", action="store_true",
        help="sum AAD node DV01s per curve; use only when native ORE has one parallel curve bucket",
    )
    args = parser.parse_args()

    result = run_case_sensitivities(
        args.ore_xml,
        metric=args.metric,
        method=args.method,
        trade_id=args.trade_id,
        netting_set=args.netting_set,
        quote_keys=args.quote_key,
        paths=args.paths,
        seed=args.seed,
        shift=args.shift,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = result.rows
    if args.sum_curve_nodes:
        if result.method != "aad" or any(time is None for _, time, _ in rows):
            raise ValueError("--sum-curve-nodes requires AAD curve-node rows")
        totals: dict[str, float] = {}
        for name, _, value in rows:
            totals[str(name)] = totals.get(str(name), 0.0) + float(value)
        rows = [(name, None, value) for name, value in totals.items()]
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("factor", "value", "method"))
        for name, time, value in rows:
            factor = str(name) if time is None else f"{name}@{float(time):.10g}"
            writer.writerow((factor, float(value), result.method))
    print(f"method={result.method}; metric={result.metric}; value={result.value:.12g}; rows={len(rows)}")
    if result.reason:
        print(f"reason={result.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
