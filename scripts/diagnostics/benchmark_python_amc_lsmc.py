#!/usr/bin/env python3
"""Compare Python LGM direct pathwise XVA with portfolio LSMC regression.

Both modes use the same simulated paths. Direct mode prices every path. LSMC
mode prices a training subset and applies the fitted netting-set surfaces to
separate valuation paths, so the benchmark measures a held-out AMC estimate
against full direct pathwise XVA.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for source_root in (REPO_ROOT, REPO_ROOT / "src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from pythonore.io.loader import XVALoader
from pythonore.runtime.runtime import PythonLgmAdapter, XVAEngine


def _run_config(
    snapshot: Any,
    *,
    paths: int,
    rng: str,
    lsmc: bool,
    order: int,
    ridge: float,
    train_fraction: float,
):
    params = {
        **snapshot.config.params,
        "python.lgm_rng_mode": rng,
        "python.torch_device": "numpy",
        "python.progress": "N",
        "python.amc_lsmc": "Y" if lsmc else "N",
        "python.amc_lsmc_order": order,
        "python.amc_lsmc_ridge": ridge,
        "python.amc_lsmc_train_fraction": train_fraction,
    }
    configured = replace(
        snapshot,
        config=replace(snapshot.config, num_paths=paths, params=params),
    )
    engine = XVAEngine(adapter=PythonLgmAdapter(fallback_to_swig=False))
    return configured, engine


def _run_once(configured: Any, engine: XVAEngine) -> tuple[Any, float]:
    start = time.perf_counter()
    result = engine.create_session(configured).run(return_cubes=False)
    return result, time.perf_counter() - start


def _summary(result: Any) -> dict[str, Any]:
    lsmc = result.metadata.get("amc_lsmc", {})
    fits = lsmc.get("fits", [])
    rmses = [float(row["rmse"]) for row in fits if row.get("rmse") is not None]
    return {
        "pv_total": float(result.pv_total),
        "xva_by_metric": {str(k): float(v) for k, v in result.xva_by_metric.items()},
        "exposure_by_netting_set": {
            str(k): float(v) for k, v in result.exposure_by_netting_set.items()
        },
        "lsmc_fit_count": int(lsmc.get("fit_count", 0)),
        "lsmc_mean_fit_rmse": statistics.fmean(rmses) if rmses else None,
        "lsmc_max_fit_rmse": max(rmses) if rmses else None,
        "lsmc_factor_names": list(lsmc.get("factor_names", [])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=REPO_ROOT / "Examples/Generated/USD_AllRatesProductsSnapshot_20PerType/Input",
        help="ORE Input directory (defaults to the generated USD rates mix)",
    )
    parser.add_argument("--ore-file", default="ore.xml")
    parser.add_argument("--paths", type=int, default=1024)
    parser.add_argument("--rng", choices=("numpy", "ore_parity", "ore_sobol_bridge"), default="numpy")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=0.0)
    parser.add_argument("--train-fraction", type=float, default=0.25)
    parser.add_argument("--output", type=Path, help="Optional JSON output path; existing files are not overwritten")
    args = parser.parse_args()

    if args.paths < 2 or args.warmups < 0 or args.repeats < 1:
        parser.error("--paths must be at least 2, --warmups non-negative, and --repeats positive")
    if args.order < 0 or args.ridge < 0.0 or not 0.0 < args.train_fraction < 1.0:
        parser.error("--order and --ridge must be non-negative; --train-fraction must be between 0 and 1")
    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        parser.error(f"Input directory does not exist: {input_dir}")

    source = XVALoader.from_files(str(input_dir), ore_file=args.ore_file)
    direct_snapshot, direct_engine = _run_config(
        source,
        paths=args.paths,
        rng=args.rng,
        lsmc=False,
        order=args.order,
        ridge=args.ridge,
        train_fraction=args.train_fraction,
    )
    lsmc_snapshot, lsmc_engine = _run_config(
        source,
        paths=args.paths,
        rng=args.rng,
        lsmc=True,
        order=args.order,
        ridge=args.ridge,
        train_fraction=args.train_fraction,
    )

    for _ in range(args.warmups):
        _run_once(direct_snapshot, direct_engine)
        _run_once(lsmc_snapshot, lsmc_engine)

    elapsed = {"direct": [], "lsmc": []}
    direct_result = lsmc_result = None
    for _ in range(args.repeats):
        direct_result, direct_seconds = _run_once(direct_snapshot, direct_engine)
        lsmc_result, lsmc_seconds = _run_once(lsmc_snapshot, lsmc_engine)
        elapsed["direct"].append(direct_seconds)
        elapsed["lsmc"].append(lsmc_seconds)

    assert direct_result is not None and lsmc_result is not None
    direct_summary = _summary(direct_result)
    lsmc_summary = _summary(lsmc_result)
    metric_diffs = {}
    for metric in sorted(set(direct_summary["xva_by_metric"]) | set(lsmc_summary["xva_by_metric"])):
        direct_value = direct_summary["xva_by_metric"].get(metric, 0.0)
        lsmc_value = lsmc_summary["xva_by_metric"].get(metric, 0.0)
        metric_diffs[metric] = {
            "direct": direct_value,
            "lsmc": lsmc_value,
            "absolute_difference": lsmc_value - direct_value,
            "relative_difference_pct": (
                100.0 * (lsmc_value - direct_value) / abs(direct_value)
                if abs(direct_value) > 1.0e-14
                else None
            ),
        }

    direct_median = statistics.median(elapsed["direct"])
    lsmc_median = statistics.median(elapsed["lsmc"])
    report = {
        "case_input_dir": str(input_dir),
        "trade_count": len(source.portfolio.trades),
        "paths": args.paths,
        "rng": args.rng,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "regression_order": args.order,
        "ridge": args.ridge,
        "training_path_count": max(2, min(int(round(args.paths * args.train_fraction)), args.paths - 2)),
        "valuation_path_count": args.paths - max(2, min(int(round(args.paths * args.train_fraction)), args.paths - 2)),
        "timing_seconds": {
            "direct_samples": elapsed["direct"],
            "lsmc_samples": elapsed["lsmc"],
            "direct_median": direct_median,
            "lsmc_median": lsmc_median,
            "lsmc_over_direct": lsmc_median / direct_median if direct_median > 0 else None,
            "direct_speedup_over_lsmc": direct_median / lsmc_median if lsmc_median > 0 else None,
        },
        "direct": direct_summary,
        "lsmc": lsmc_summary,
        "pv_total_difference": lsmc_summary["pv_total"] - direct_summary["pv_total"],
        "xva_metric_differences": metric_diffs,
        "timing_scope": "warm runs; direct prices all paths, LSMC prices the training subset and regresses held-out paths",
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(rendered + "\n")
        print(f"JSON: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
