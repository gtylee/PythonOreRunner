#!/usr/bin/env python3
"""Capture Python coupon PV components at the configured sticky-MPOR dates.

This is an offline diagnostic wrapper around the normal PythonORE CLI. It uses
``sys.settrace`` to observe the existing swap pricer's local arrays; it does
not modify or replace runtime pricing. An optional ORE stderr file is read
only after the Python run has finished, for a separate paired comparison.
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

_ORE_TRADE = re.compile(
    r"ORE_DIAG trade=(?P<trade>\S+) eval=(?P<eval>\d{4}-\d\d-\d\d) "
    r"grid=(?P<grid>\d{4}-\d\d-\d\d).*?npv_local=(?P<npv_local>[-+0-9.eE]+) "
    r"fx_to_eur=(?P<fx>[-+0-9.eE]+).*?npv_normalized=(?P<npv_normalized>[-+0-9.eE]+) "
    r"numeraire=(?P<numeraire>[-+0-9.eE]+) ccy=(?P<ccy>\S+)"
)
_ORE_FLOW = re.compile(
    r"ORE_DIAG_FLOW leg=(?P<leg>\d+) index=(?P<index>\d+) date=(?P<pay_date>\d{4}-\d\d-\d\d) "
    r"amount=(?P<amount>\S+).*?accrual_start=(?P<accrual_start>\d{4}-\d\d-\d\d) "
    r"accrual_end=(?P<accrual_end>\d{4}-\d\d-\d\d).*?(?:fixing_date=(?P<fixing_date>\d{4}-\d\d-\d\d))?"
    r"(?: fixing=(?P<fixing>\S+))?(?: rate=(?P<rate>\S+))?(?: df=(?P<df>\S+))?$"
)


def _float_or_none(value: Any) -> float | None:
    if value is None or value in {"", "expired_not_queried", "historical_not_queried", "unavailable"}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_date(pricer: Any, snapshot: Any, t: float) -> str:
    return str(pricer._date_from_time_cached(snapshot, float(t)))


def _capture_coupon_rows(path_index: int, allowed_trades: set[str], leg_indices: dict[tuple[str, str], int]):
    from pythonore.compute import irs_xva_utils

    method = irs_xva_utils.swap_npv_from_ore_legs_dual_curve
    source, first_line = inspect.getsourcelines(method)
    fixed_capture_lines = {
        first_line + offset for offset, line in enumerate(source)
        if "pv += np.sum(cash[:, None] * disc, axis=0)" in line
    }
    float_capture_lines = {
        first_line + offset for offset, line in enumerate(source)
        if "pv += np.sum(amount * p_tp_d, axis=0)" in line
    }
    capture_lines = fixed_capture_lines | float_capture_lines
    rows: list[dict[str, Any]] = []
    pricer_code = method.__code__

    def trace(frame, event, arg):
        if event == "call":
            if frame.f_code is pricer_code:
                frame.f_trace_lines = True
                return trace
            return None
        if event != "line" or frame.f_lineno not in capture_lines:
            return trace
        local = frame.f_locals
        try:
            caller = frame.f_back
            if caller is None or caller.f_code.co_name != "_price_trade_irs_paths":
                return trace
            caller_local = caller.f_locals
            spec = caller_local["spec"]
            trade_id = str(spec.trade.trade_id)
            if trade_id not in allowed_trades:
                return trace
            pricer = caller_local["self"]
            ctx = caller_local["ctx"]
            snapshot = ctx.snapshot
            inputs = ctx.inputs
            time_value = float(local["t"])
            closeout_date = _as_date(pricer, snapshot, time_value)
            legs = local["legs"]
            is_fixed_leg = frame.f_lineno in fixed_capture_lines
            if is_fixed_leg:
                live = np.asarray(local["mask_f"], dtype=bool)
                flow_indices = np.flatnonzero(live)
                pay_all = np.asarray(legs["fixed_pay_time"], dtype=float)
                pay = pay_all[live]
                start_all = np.asarray(legs.get("fixed_start_time", pay_all), dtype=float)
                end_all = np.asarray(legs.get("fixed_end_time", pay_all), dtype=float)
                start, end = start_all[live], end_all[live]
                fixing = None
                fixing_dates = np.asarray([], dtype=object)
                accrual = np.asarray(legs.get("fixed_accrual", np.zeros_like(pay_all)), dtype=float)[live]
                discount_path = np.asarray(local["disc"], dtype=float)[:, path_index]
                amount_path = np.asarray(local["cash"], dtype=float)
                leg_kind = "FIXED"
                coupon_path = None
                index_name = ""
            else:
                live = np.asarray(local["live"], dtype=bool)
                flow_indices = np.flatnonzero(live)
                pay_all = np.asarray(legs["float_pay_time"], dtype=float)
                pay = pay_all[live]
                start_all = np.asarray(legs["float_start_time"], dtype=float)
                end_all = np.asarray(legs["float_end_time"], dtype=float)
                start, end = start_all[live], end_all[live]
                fixing_all = np.asarray(legs.get("float_fixing_time", start_all), dtype=float)
                fixing = fixing_all[live]
                fixing_dates = np.asarray(legs.get("float_fixing_date", []), dtype=object)
                accrual = np.asarray(legs["float_accrual"], dtype=float)[live]
                discount_path = np.asarray(local["p_tp_d"], dtype=float)[:, path_index]
                amount_path = np.asarray(local["amount"], dtype=float)[:, path_index]
                leg_kind = "FLOATING"
                coupon_rate_matrix = np.zeros_like(np.asarray(local["amount"], dtype=float))
                n = np.asarray(legs["float_notional"], dtype=float)[live]
                sign = np.asarray(legs["float_sign"], dtype=float)[live]
                tau = np.asarray(legs["float_accrual"], dtype=float)[live]
                denom = sign * n * tau
                np.divide(np.asarray(local["amount"], dtype=float), denom[:, None], out=coupon_rate_matrix, where=np.abs(denom[:, None]) > 1.0e-14)
                coupon_path = coupon_rate_matrix[:, path_index]
                index_name = str(spec.legs.get("float_index", ""))

            time_index = int(caller_local["i"])
            report_ccy = str(inputs.model_ccy).upper()
            leg_ccy = str(spec.ccy).upper()
            shared_fx = ctx.shared_fx_sim
            fx_factor = 1.0
            if leg_ccy != report_ccy and shared_fx is not None:
                pair = f"{leg_ccy}/{report_ccy}"
                inverse = f"{report_ccy}/{leg_ccy}"
                sims = shared_fx.sim.get("s", {})
                if pair in sims:
                    fx_factor = float(np.asarray(sims[pair])[time_index, path_index])
                elif inverse in sims:
                    fx_factor = 1.0 / float(np.asarray(sims[inverse])[time_index, path_index])

            observation_times = np.asarray(inputs.observation_times, dtype=float)
            closeout_times = np.asarray(inputs.observation_closeout_times, dtype=float)
            pairs = [
                (float(obs_t), float(co_t))
                for obs_t, co_t in zip(observation_times, closeout_times)
                if abs(float(co_t) - time_value) < 1.0e-10
            ]
            if not pairs:
                return trace
            observation_time = pairs[0][0]
            observation_grid_index = int(np.argmin(np.abs(np.asarray(inputs.observation_times, dtype=float) - observation_time)))
            if len(inputs.observation_dates) == len(inputs.observation_times):
                observation_date = str(inputs.observation_dates[observation_grid_index])
            else:
                observation_date = _as_date(pricer, snapshot, observation_time)
            reference_times = getattr(inputs, "curve_reference_times", None)
            if reference_times is None:
                reference_times = inputs.times
            reference_times = np.asarray(reference_times, dtype=float)
            obs_index = int(np.searchsorted(reference_times, observation_time))
            # Sticky-date revaluation overwrites the state at obs_index with
            # the closeout state. Keep only that calculation; the regular
            # closeout-date call is the other branch of the same valuation.
            if time_index != obs_index:
                return trace
            base_numeraire = None
            ancestor = caller
            while ancestor is not None:
                candidate = ancestor.f_locals.get("base_numeraire_paths")
                if candidate is not None:
                    base_numeraire = float(np.asarray(candidate, dtype=float)[obs_index, path_index])
                    break
                ancestor = ancestor.f_back
            if base_numeraire is None:
                raise RuntimeError("could not locate the runner's valuation-date numeraire paths")
            for row_index, flow_index in enumerate(flow_indices):
                signed_amount = float(amount_path[row_index])
                coupon_rate = float(coupon_path[row_index]) if coupon_path is not None else None
                flow_sign = float(np.copysign(1.0, signed_amount)) if leg_kind == "FIXED" and signed_amount != 0.0 else float(np.asarray(legs.get("float_sign", [1.0]))[flow_index])
                local_pv = signed_amount * float(discount_path[row_index])
                rows.append(
                    {
                        "trade_id": trade_id,
                        "observation_date": observation_date,
                        "closeout_date": closeout_date,
                        "observation_time": observation_time,
                        "observation_index": observation_grid_index,
                        "closeout_time": time_value,
                        "path_index": path_index,
                        "leg_index": leg_indices[(trade_id, leg_kind)],
                        "leg_currency": leg_ccy,
                        "report_currency": report_ccy,
                        "leg_kind": leg_kind,
                        "index_name": index_name,
                        "flow_index": int(flow_index),
                        "pay_date": _as_date(pricer, snapshot, float(pay[row_index])),
                        "accrual_start_date": _as_date(pricer, snapshot, float(start[row_index])),
                        "accrual_end_date": _as_date(pricer, snapshot, float(end[row_index])),
                        "fixing_date": (
                            str(fixing_dates[flow_index]) if fixing is not None and fixing_dates.size > flow_index
                            else _as_date(pricer, snapshot, float(fixing[row_index]))
                            if fixing is not None else None
                        ),
                        "accrual": float(accrual[row_index]),
                        "leg_sign": flow_sign,
                        "coupon_rate": coupon_rate,
                        "cashflow_amount_signed": signed_amount,
                        "discount_factor": float(discount_path[row_index]),
                        "fx_to_report": fx_factor,
                        "valuation_numeraire": base_numeraire,
                        "local_pv": local_pv,
                        "report_pv": local_pv * fx_factor,
                        "normalized_report_pv": local_pv * fx_factor / base_numeraire,
                    }
                )
        except Exception as exc:  # keep an incomplete trace explicit in its output
            rows.append({"trace_error": f"{type(exc).__name__}: {exc}", "line": frame.f_lineno})
        return trace

    return trace, rows


def _read_ore_trace(path: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    flows: list[dict[str, Any]] = []
    marks: dict[tuple[str, str, str], dict[str, Any]] = {}
    current: dict[str, Any] | None = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _ORE_TRADE.search(line)
        if match:
            current = match.groupdict()
            key = (current["trade"], current["eval"], current["grid"])
            marks[key] = {
                **current,
                "npv_local": float(current["npv_local"]),
                "fx_to_eur": float(current["fx"]),
                "npv_normalized": float(current["npv_normalized"]),
                "numeraire": float(current["numeraire"]),
            }
            continue
        flow_match = _ORE_FLOW.search(line)
        if flow_match and current is not None:
            row = flow_match.groupdict()
            row.update({"trade_id": current["trade"], "observation_date": current["eval"], "closeout_date": current["grid"]})
            row["leg_index"] = int(row.pop("leg"))
            row["flow_index"] = int(row.pop("index"))
            for field in ("amount", "fixing", "rate", "df"):
                row[field] = _float_or_none(row[field])
            flows.append(row)
    return flows, marks


def _compare_traces(
    python_rows: list[dict[str, Any]], ore_flows: list[dict[str, Any]], ore_marks: dict[tuple[str, str, str], dict[str, Any]]
) -> dict[str, Any]:
    # Python has already removed paid floating coupons, so its local array
    # offset is not ORE's schedule index. Align by trade/date/leg and accrual
    # period instead.
    ore_closeout_by_observation: dict[tuple[str, str], str] = {}
    for trade, observation, closeout in ore_marks:
        ore_closeout_by_observation[(trade, observation)] = closeout

    def key(r):
        trade, observation = r.get("trade_id"), r.get("observation_date")
        closeout = ore_closeout_by_observation.get((trade, observation))
        if closeout is None:
            return None
        return (trade, observation, closeout,
                r.get("leg_index"), r.get("pay_date"), r.get("accrual_start_date"),
                r.get("accrual_end_date"))

    py_by_key = {k: r for r in python_rows if "trade_id" in r for k in (key(r),) if k is not None}
    ore_by_key = {
        (r.get("trade_id"), r.get("observation_date"), r.get("closeout_date"),
         r.get("leg_index"), r.get("pay_date"), r.get("accrual_start"), r.get("accrual_end")): r
        for r in ore_flows
    }
    comparisons = []
    for key in sorted(py_by_key.keys() & ore_by_key.keys()):
        py, ore = py_by_key[key], ore_by_key[key]
        ore_amount = ore.get("amount")
        ore_df = ore.get("df")
        if ore_amount is None or ore_df is None:
            continue
        # The native diagnostic reports coupon amount before payer direction
        # for both leg types (the floating index rate itself can be negative).
        # Apply the payer/receiver sign from the portfolio XML in both cases.
        sign = float(py["leg_sign"])
        ore_signed_amount = sign * float(ore_amount)
        ore_fx = ore_marks[(key[0], key[1], key[2])]["fx_to_eur"]
        ore_numeraire = ore_marks[(key[0], key[1], key[2])]["numeraire"]
        ore_normalized_pv = ore_signed_amount * float(ore_df) * ore_fx / ore_numeraire
        comparisons.append(
            {
                "trade_id": key[0],
                "observation_date": key[1],
                "closeout_date": key[2],
                "leg_index": key[3],
                "flow_index_python": py["flow_index"],
                "flow_index_ore": ore["flow_index"],
                "pay_date_python": py["pay_date"],
                "pay_date_ore": ore["pay_date"],
                "accrual_start_date_python": py["accrual_start_date"],
                "accrual_start_date_ore": ore["accrual_start"],
                "accrual_end_date_python": py["accrual_end_date"],
                "accrual_end_date_ore": ore["accrual_end"],
                "fixing_date_python": py["fixing_date"],
                "fixing_date_ore": ore.get("fixing_date"),
                "python_coupon_rate": py["coupon_rate"],
                "ore_coupon_rate": ore.get("rate"),
                "python_amount_signed": py["cashflow_amount_signed"],
                "ore_amount_signed": ore_signed_amount,
                "python_discount_factor": py["discount_factor"],
                "ore_discount_factor": ore_df,
                "python_fx_to_report": py["fx_to_report"],
                "ore_fx_to_eur": ore_fx,
                "python_numeraire": py["valuation_numeraire"],
                "ore_numeraire": ore_numeraire,
                "python_normalized_pv": py["normalized_report_pv"],
                "ore_normalized_pv": ore_normalized_pv,
                "normalized_pv_gap": py["normalized_report_pv"] - ore_normalized_pv,
                "amount_gap": py["cashflow_amount_signed"] - ore_signed_amount,
                "discount_factor_gap": py["discount_factor"] - float(ore_df),
                "dates_match": py["pay_date"] == ore["pay_date"] and py["fixing_date"] == ore.get("fixing_date"),
            }
        )
    # Coupon PVs should sum to the full normalized trade mark. Report this
    # conservation check by date so omissions (e.g. principal flows) are visible.
    sums: dict[str, Any] = {}
    for row in python_rows:
        if "trade_id" not in row:
            continue
        native_closeout = ore_closeout_by_observation.get((row["trade_id"], row["observation_date"]))
        if native_closeout is None:
            continue
        key = (row["trade_id"], row["observation_date"], native_closeout)
        out = sums.setdefault("|".join(key), {"trade_id": key[0], "observation_date": key[1], "closeout_date": key[2], "python_coupon_pv_sum": 0.0})
        out["python_coupon_pv_sum"] += float(row["normalized_report_pv"])
    for key, out in sums.items():
        mark = ore_marks.get((out["trade_id"], out["observation_date"], out["closeout_date"]))
        out["ore_normalized_trade_mark"] = mark["npv_normalized"] if mark else None
        out["python_coupon_sum_minus_ore_trade_mark"] = (
            out["python_coupon_pv_sum"] - mark["npv_normalized"] if mark else None
        )
    pv_gaps = [abs(r["normalized_pv_gap"]) for r in comparisons]
    amount_gaps = [abs(r["amount_gap"]) for r in comparisons]
    discount_gaps = [abs(r["discount_factor_gap"]) for r in comparisons]
    return {
        "python_coupon_rows": len(python_rows),
        "matched_coupon_rows": len(comparisons),
        "unmatched_python_coupon_rows": len(python_rows) - len(comparisons),
        "ore_trade_marks": len(ore_marks),
        "max_abs_normalized_coupon_pv_gap": max(pv_gaps) if pv_gaps else None,
        "max_abs_cashflow_amount_gap": max(amount_gaps) if amount_gaps else None,
        "max_abs_discount_factor_gap": max(discount_gaps) if discount_gaps else None,
        "trade_mark_conservation": list(sums.values()),
        "coupon_comparisons": comparisons,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ore_xml", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--trace-output", type=Path, required=True)
    parser.add_argument("--ore-stderr", type=Path)
    parser.add_argument("--paths", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--path-index", type=int, default=0)
    parser.add_argument("--trade-id", action="append", dest="trade_ids", default=[])
    args = parser.parse_args(argv)
    if args.path_index < 0 or args.path_index >= args.paths:
        parser.error("path-index must be inside the simulated path range")

    import pythonore.workflows.ore_snapshot_cli as cli

    allowed = set(args.trade_ids or ("Swap_1", "Swap_2", "Swap_3"))
    setup = ET.parse(args.ore_xml).getroot()
    setup_params = {n.get("name"): (n.text or "").strip() for n in setup.findall(".//Setup/Parameter")}
    portfolio_path = (args.ore_xml.parent / setup_params.get("portfolioFile", "portfolio.xml")).resolve()
    portfolio_root = ET.parse(portfolio_path).getroot()
    leg_indices: dict[tuple[str, str], int] = {}
    for trade in portfolio_root.findall(".//Trade"):
        trade_id = (trade.get("id") or trade.findtext("./TradeId") or "").strip()
        if trade_id not in allowed:
            continue
        swap = trade.find("./TradeType")
        trade_data = trade.find("./SwapData") if (swap.text if swap is not None else "") == "Swap" else trade.find("./SwaptionData")
        for index, leg in enumerate(trade_data.findall("./LegData") if trade_data is not None else []):
            kind = (leg.findtext("./LegType") or "").strip().upper()
            if kind in {"FIXED", "FLOATING"}:
                key = (trade_id, kind)
                if key in leg_indices:
                    raise ValueError(f"multiple {kind} legs for {trade_id} are not supported by this diagnostic")
                leg_indices[key] = index
    trace, rows = _capture_coupon_rows(args.path_index, allowed, leg_indices)
    cli_args = [
        str(args.ore_xml.resolve()), "--price", "--xva", "--engine", "python",
        "--paths", str(args.paths), "--seed", str(args.seed), "--xva-mode", "ore",
        "--rng", "ore_sobol_bridge", "--output-root", str(args.output_root.resolve()),
    ]
    sys.settrace(trace)
    threading.settrace(trace)
    try:
        result = cli.main(cli_args)
    finally:
        sys.settrace(None)
        threading.settrace(None)
    args.trace_output.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"python_rows": rows, "python_row_count": len(rows)}
    if args.ore_stderr:
        ore_flows, ore_marks = _read_ore_trace(args.ore_stderr)
        summary["comparison"] = _compare_traces(rows, ore_flows, ore_marks)
    args.trace_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} Python coupon trace rows to {args.trace_output}")
    if "comparison" in summary:
        comp = summary["comparison"]
        print(
            "Matched coupon rows: {matched_coupon_rows}; max normalized PV gap: {max_abs_normalized_coupon_pv_gap}; "
            "max amount gap: {max_abs_cashflow_amount_gap}; max DF gap: {max_abs_discount_factor_gap}".format(**comp)
        )
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
