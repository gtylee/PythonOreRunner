#!/usr/bin/env python3
"""Compare exported PyTorch AAD rows with native ORE sensitivity.csv rows.

AAD input schema: factor,value,method (method must be ``aad`` for every row).
Native input is ORE's standard sensitivity.csv; optionally filter by trade id.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from pythonore.benchmarks.aad_native_compare import compare_factor_rows


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aad-csv", required=True, type=Path)
    parser.add_argument("--ore-csv", required=True, type=Path)
    parser.add_argument("--trade-id", help="Filter native ORE rows to this trade")
    parser.add_argument("--factor-map", type=Path, help="JSON object mapping AAD factors to ORE factors")
    parser.add_argument("--relative-floor", type=float, default=1.0)
    return parser.parse_args()


def _read_aad(path: Path) -> list[tuple[str, float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"factor", "value", "method"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("AAD CSV must have factor,value,method columns")
        rows = list(reader)
    if not rows:
        raise ValueError("AAD CSV has no data rows")
    methods = {str(row["method"]).strip().lower() for row in rows}
    if methods != {"aad"}:
        raise ValueError(
            "input is not an AAD-only result (methods: " + ", ".join(sorted(methods)) + ")"
        )
    return [(row["factor"], float(row["value"])) for row in rows]


def _read_ore(path: Path, trade_id: str | None) -> list[tuple[str, float]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"Factor_1", "Delta"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("native ORE CSV must contain Factor_1 and Delta columns")
        rows = [
            (row["Factor_1"], float(row["Delta"]))
            for row in reader
            if row.get("Factor_1") and (trade_id is None or row.get("#TradeId", row.get("TradeId")) == trade_id)
        ]
    if not rows:
        raise ValueError("no matching native ORE sensitivity rows")
    return rows


def main() -> int:
    args = _args()
    factor_map = json.loads(args.factor_map.read_text(encoding="utf-8")) if args.factor_map else None
    if factor_map is not None and not isinstance(factor_map, dict):
        raise ValueError("factor map must be a JSON object")
    comparisons = compare_factor_rows(
        _read_aad(args.aad_csv), _read_ore(args.ore_csv, args.trade_id),
        factor_map=factor_map, relative_floor=args.relative_floor,
    )
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("factor", "method", "aad", "native_ore", "same_sign", "absolute_difference", "relative_difference"))
    for row in comparisons:
        writer.writerow((row.factor, "aad", row.aad, row.native, row.same_sign, row.absolute_difference, row.relative_difference))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
