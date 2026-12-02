#!/usr/bin/env python3
"""Compare Python's raw-quote curves with the corresponding ORE output curves."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from dataclasses import replace

from pythonore.io.loader import XVALoader
from pythonore.mapping.mapper import map_snapshot
from pythonore.runtime.runtime import PythonLgmAdapter


CASE_NAMES = ("one_swap", "offsetting_swaps", "swap_plus_fx_forward", "collateral_mpor")
PILLARS_YEARS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


def _curve_samples(ore_curve, raw_curve) -> list[dict[str, float]]:
    samples = []
    for years in PILLARS_YEARS:
        ore_df = float(ore_curve(years))
        raw_df = float(raw_curve(years))
        ore_zero = -math.log(max(ore_df, 1.0e-15)) / years
        raw_zero = -math.log(max(raw_df, 1.0e-15)) / years
        samples.append(
            {
                "years": years,
                "ore_df": ore_df,
                "raw_quote_df": raw_df,
                "df_diff": raw_df - ore_df,
                "ore_zero_rate": ore_zero,
                "raw_quote_zero_rate": raw_zero,
                "zero_rate_diff_bp": (raw_zero - ore_zero) * 10000.0,
            }
        )
    return samples


def _curve_report(snapshot, adapter: PythonLgmAdapter, case: str) -> dict[str, object]:
    mapped = map_snapshot(snapshot)
    inputs = {}
    for name, use_ore_curves in (("ore_output", "Y"), ("raw_quotes", "N")):
        configured = replace(
            snapshot,
            config=replace(
                snapshot.config,
                params={
                    **snapshot.config.params,
                    "python.curve_fit_mode": "ore_fit",
                    "python.use_ore_output_curves": use_ore_curves,
                },
            ),
        )
        inputs[name] = adapter._extract_inputs(configured, mapped)

    ore, raw = inputs["ore_output"], inputs["raw_quotes"]
    discount = {}
    for ccy in sorted(set(ore.discount_curves) | set(raw.discount_curves)):
        ore_curve = ore.discount_curves.get(ccy)
        raw_curve = raw.discount_curves.get(ccy)
        item: dict[str, object] = {
            "ore_available": ore_curve is not None,
            "raw_quote_available": raw_curve is not None,
        }
        if ore_curve is not None and raw_curve is not None:
            samples = _curve_samples(ore_curve, raw_curve)
            item["samples"] = samples
            item["max_abs_zero_rate_diff_bp"] = max(abs(row["zero_rate_diff_bp"]) for row in samples)
        discount[ccy] = item

    forward = {}
    ore_names = {str(name).upper(): curve for name, curve in ore.forward_curves_by_name.items()}
    raw_names = {str(name).upper(): curve for name, curve in raw.forward_curves_by_name.items()}
    for name in sorted(set(ore_names) | set(raw_names)):
        ore_curve, raw_curve = ore_names.get(name), raw_names.get(name)
        item = {"ore_available": ore_curve is not None, "raw_quote_available": raw_curve is not None}
        if ore_curve is not None and raw_curve is not None:
            samples = _curve_samples(ore_curve, raw_curve)
            item["samples"] = samples
            item["max_abs_zero_rate_diff_bp"] = max(abs(row["zero_rate_diff_bp"]) for row in samples)
        elif ore_curve is not None:
            ccy = name.split("-", 1)[0]
            candidates = sorted(
                key for key in raw_names
                if key.startswith(ccy + "-") or key.startswith(ccy + ":")
            )
            item["raw_quote_curve_candidates_for_currency"] = candidates
        forward[name] = item

    def _paired_curve(label: str, ore_curve, raw_curve):
        if ore_curve is None and raw_curve is None:
            return None
        result: dict[str, object] = {"ore_available": ore_curve is not None, "raw_quote_available": raw_curve is not None}
        if ore_curve is not None and raw_curve is not None:
            samples = _curve_samples(ore_curve, raw_curve)
            result["samples"] = samples
            result["max_abs_zero_rate_diff_bp"] = max(abs(row["zero_rate_diff_bp"]) for row in samples)
        return result

    funding = {
        key: value
        for key, value in (
            (
                "borrow",
                _paired_curve("borrow", ore.funding_borrow_curve, raw.funding_borrow_curve),
            ),
            (
                "lend",
                _paired_curve("lend", ore.funding_lend_curve, raw.funding_lend_curve),
            ),
        )
        if value is not None
    }
    credit = {}
    for name in sorted(set(ore.survival_curves) | set(raw.survival_curves)):
        credit[name] = _paired_curve(
            name,
            ore.survival_curves.get(name),
            raw.survival_curves.get(name),
        )

    fx_forwards = [
        {
            "trade_id": trade.trade_id,
            "value_date": trade.product.value_date,
            "payment_date": trade.product.payment_date,
            "maturity_years": float(trade.product.maturity_years),
        }
        for trade in snapshot.portfolio.trades
        if getattr(trade.product, "product_type", "") == "FXForward"
    ]
    return {
        "case": case,
        "asof": snapshot.config.asof,
        "provenance": {
            "ore_output": dict(ore.input_provenance),
            "raw_quotes": dict(raw.input_provenance),
        },
        "pillars_years": list(PILLARS_YEARS),
        "discount_curves": discount,
        "forward_curves": forward,
        "funding_curves": funding,
        "credit_curves": credit,
        "fx_forwards": fx_forwards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases-dir",
        type=Path,
        default=Path("parity_artifacts/ore_portfolio_regression/cases"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("parity_artifacts/ore_portfolio_regression/curve_diagnostics_latest"),
    )
    args = parser.parse_args()

    adapter = PythonLgmAdapter(fallback_to_swig=False)
    adapter._ensure_py_lgm_imports()
    reports = []
    for case in CASE_NAMES:
        input_dir = args.cases_dir / case / "Input"
        snapshot = XVALoader.from_files(str(input_dir), ore_file="ore.xml")
        reports.append(_curve_report(snapshot, adapter, case))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "curve_diagnostics.json"
    report_path.write_text(json.dumps(reports, indent=2, sort_keys=True), encoding="utf-8")

    rows = []
    for report in reports:
        for ccy, curve in report["discount_curves"].items():
            rows.append(
                {
                    "case": report["case"],
                    "curve_type": "discount",
                    "curve": ccy,
                    "ore_available": curve["ore_available"],
                    "raw_quote_available": curve["raw_quote_available"],
                    "max_abs_zero_rate_diff_bp": curve.get("max_abs_zero_rate_diff_bp"),
                    "raw_quote_curve_candidates": "",
                }
            )
        for name, curve in report["forward_curves"].items():
            rows.append(
                {
                    "case": report["case"],
                    "curve_type": "forward",
                    "curve": name,
                    "ore_available": curve["ore_available"],
                    "raw_quote_available": curve["raw_quote_available"],
                    "max_abs_zero_rate_diff_bp": curve.get("max_abs_zero_rate_diff_bp"),
                    "raw_quote_curve_candidates": ";".join(curve.get("raw_quote_curve_candidates_for_currency", [])),
                }
            )
    with (args.output_dir / "curve_diagnostics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} curve rows to {args.output_dir}")
    for report in reports:
        missing = [name for name, curve in report["forward_curves"].items() if curve["ore_available"] and not curve["raw_quote_available"]]
        largest = [
            (ccy, curve.get("max_abs_zero_rate_diff_bp"))
            for ccy, curve in report["discount_curves"].items()
            if curve.get("max_abs_zero_rate_diff_bp") is not None
        ]
        print(f"{report['case']}: missing raw forward curves={missing}; discount max bp={largest}")


if __name__ == "__main__":
    main()
