#!/usr/bin/env python3
"""Run a small cross-case Python-vs-ORE XVA regression pack.

This is a lightweight sanity pack for the current LGM/XVA parity path. It reuses
the OreSnapshot loader and the same pathwise revaluation logic as
``example_ore_snapshot.py``, but drives multiple preselected ORE cases and writes
compact machine-readable results.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = THIS_DIR / "src"
if _SRC_ROOT.exists():
    _src_text = str(_SRC_ROOT)
    if _src_text not in sys.path:
        sys.path.insert(0, _src_text)

from pythonore.workflows.ore_snapshot_cli import _simulate_with_fixing_grid
from native_xva_interface import XVALoader, XVAEngine, PythonLgmAdapter
from pythonore.mapping.mapper import map_snapshot
from pythonore.runtime.sensitivity import OreSnapshotPythonLgmSensitivityComparator
from pythonore.runtime.exceptions import EngineRunError
from py_ore_tools.irs_xva_utils import (
    compute_realized_float_coupons,
    compute_xva_from_exposure_profile,
    deflate_lgm_npv_paths,
    survival_probability_from_hazard,
    swap_npv_from_ore_legs_dual_curve,
)
from py_ore_tools.lgm import make_ore_gaussian_rng
from py_ore_tools.ore_snapshot import load_from_ore_xml

REPO_ROOT = THIS_DIR
ARTIFACT_ROOT = REPO_ROOT / "parity_artifacts"


def _repo_file(*parts: str) -> str:
    return str((REPO_ROOT.joinpath(*parts)).resolve())


@dataclass(frozen=True)
class CaseDef:
    name: str
    ore_xml: Optional[str] = None
    case_type: str = "irs_snapshot"
    summary_json: Optional[str] = None


DEFAULT_CASES: tuple[CaseDef, ...] = (
    CaseDef("measure_lgm", _repo_file("Examples", "Exposure", "Input", "ore_measure_lgm.xml")),
    CaseDef("measure_lgm_fixed", _repo_file("Examples", "Exposure", "Input", "ore_measure_lgm_fixed.xml")),
    CaseDef("measure_lgm_with_calibration", _repo_file("Examples", "Exposure", "Input", "ore_measure_lgm_with_calibration.xml")),
    CaseDef(
        "flat_eur_5y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_EUR_5Y_A", "Input", "ore.xml"),
    ),
    CaseDef(
        "flat_eur_5y_b",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_EUR_5Y_B", "Input", "ore.xml"),
    ),
    CaseDef(
        "flat_eur_10y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_EUR_10Y_A", "Input", "ore.xml"),
    ),
    CaseDef(
        "flat_eur_10y_b",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_EUR_10Y_B", "Input", "ore.xml"),
    ),
    CaseDef(
        "full_eur_5y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "full_EUR_5Y_A", "Input", "ore.xml"),
    ),
    CaseDef(
        "full_eur_10y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "full_EUR_10Y_A", "Input", "ore.xml"),
    ),
    CaseDef(
        "flat_usd_5y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_USD_5Y_A", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "flat_usd_5y_b",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_USD_5Y_B", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "flat_usd_10y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_USD_10Y_A", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "flat_usd_10y_b",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_USD_10Y_B", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "full_usd_5y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "full_USD_5Y_A", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "full_usd_10y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "full_USD_10Y_A", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "flat_gbp_5y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_GBP_5Y_A", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "flat_gbp_5y_b",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_GBP_5Y_B", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "flat_gbp_10y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_GBP_10Y_A", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "flat_gbp_10y_b",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "flat_GBP_10Y_B", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "full_gbp_5y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "full_GBP_5Y_A", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "full_gbp_10y_a",
        _repo_file("parity_artifacts", "multiccy_benchmark_final", "cases", "full_GBP_10Y_A", "Input", "ore.xml"),
        case_type="native_ore_case",
    ),
    CaseDef(
        "fxfwd_gbpusd_1y",
        case_type="artifact_summary",
        summary_json=_repo_file(
            "parity_artifacts", "fxfwd_ore_xva_benchmark", "FXFWD_GBPUSD_1Y", "python_compare",
            "FXFWD_GBPUSD_1Y_summary.json"
        ),
    ),
    CaseDef(
        "fxfwd_usdcad_2y",
        case_type="artifact_summary",
        summary_json=_repo_file(
            "parity_artifacts", "fxfwd_ore_xva_benchmark", "FXFWD_USDCAD_2Y", "python_compare",
            "FXFWD_USDCAD_2Y_summary.json"
        ),
    ),
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a small cross-case XVA parity regression pack.")
    p.add_argument("--paths", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=ARTIFACT_ROOT / "xva_regression_pack_latest",
    )
    p.add_argument(
        "--cases",
        nargs="*",
        default=[c.name for c in DEFAULT_CASES],
        help="Subset of case names to run. Defaults to the built-in pack.",
    )
    p.add_argument("--max-cva-rel", type=float, default=0.05)
    p.add_argument("--max-dva-rel", type=float, default=0.05)
    p.add_argument("--max-fba-rel", type=float, default=0.05)
    p.add_argument("--max-fca-rel", type=float, default=0.05)
    p.add_argument("--npv-abs-tol", type=float, default=5.0)
    p.add_argument("--npv-rel-tol", type=float, default=0.001)
    p.add_argument("--profile-abs-tol", type=float, default=1000.0)
    p.add_argument("--profile-rel-tol", type=float, default=0.05)
    p.add_argument("--xva-abs-tol", type=float, default=10.0)
    p.add_argument("--risk-abs-tol", type=float, default=10.0)
    p.add_argument("--risk-rel-tol", type=float, default=0.10)
    p.add_argument(
        "--curve-sources",
        nargs="+",
        choices=("ore_output", "raw_quotes"),
        default=("ore_output", "raw_quotes"),
        help="Run native ORE cases with ORE-built curves and curves fitted from raw quotes.",
    )
    return p.parse_args()


def _case_map() -> dict[str, CaseDef]:
    cases = {c.name: c for c in DEFAULT_CASES}
    generated_root = ARTIFACT_ROOT / "ore_portfolio_regression" / "cases"
    for ore_xml in sorted(generated_root.glob("*/Input/ore.xml")):
        cases[ore_xml.parents[1].name] = CaseDef(
            ore_xml.parents[1].name,
            str(ore_xml),
            case_type="native_ore_case",
        )
    return cases


def _safe_rel(py: float, ore: float) -> Optional[float]:
    denom = max(abs(float(ore)), 1.0)
    return abs(float(py) - float(ore)) / denom


def _clean_inactive_metric_fields(row: dict[str, object]) -> dict[str, object]:
    metric_map = {
        "cva": bool(row.get("metric_active_cva", True)),
        "dva": bool(row.get("metric_active_dva", True)),
        "fba": bool(row.get("metric_active_fba", True)),
        "fca": bool(row.get("metric_active_fca", True)),
    }
    for metric, active in metric_map.items():
        if active:
            continue
        row[f"ore_{metric}"] = None
        row[f"py_{metric}"] = None
        row[f"{metric}_rel_diff"] = None
    return row


def _fmt_pct(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.2f}%"


def _write_markdown_summary(path: Path, summary: dict[str, object]) -> None:
    rows = list(summary.get("rows", []))
    lines: list[str] = []
    lines.append("# XVA Regression Pack Summary")
    lines.append("")
    lines.append(f"- Paths: `{summary['paths']}`")
    lines.append(f"- Seed: `{summary['seed']}`")
    lines.append(f"- Cases run: `{summary['cases_ok']}`")
    lines.append(f"- Passes: `{summary['passes_all']}`")
    lines.append(f"- Failures: `{summary['cases_failed']}`")
    lines.append("")
    lines.append("## Thresholds")
    lines.append("")
    thresholds = summary.get("thresholds", {})
    lines.append(f"- CVA: `{_fmt_pct(thresholds.get('max_cva_rel'))}`")
    lines.append(f"- DVA: `{_fmt_pct(thresholds.get('max_dva_rel'))}`")
    lines.append(f"- FBA: `{_fmt_pct(thresholds.get('max_fba_rel'))}`")
    lines.append(f"- FCA: `{_fmt_pct(thresholds.get('max_fca_rel'))}`")
    lines.append(f"- NPV: `€{thresholds.get('npv_abs_tol', 0.0):g} + {thresholds.get('npv_rel_tol', 0.0):.2%}`")
    lines.append(
        f"- Exposure profile: `€{thresholds.get('profile_abs_tol', 0.0):g} + "
        f"{thresholds.get('profile_rel_tol', 0.0):.2%}`"
    )
    lines.append(f"- XVA 95% band: `€{thresholds.get('xva_abs_tol', 0.0):g}` currency floor")
    lines.append("")
    lines.append("## Comparison method")
    lines.append("")
    lines.append("- `ore_output` uses ORE-built market curves to isolate pricing and exposure differences.")
    lines.append("- Both curve modes compare signed XVA sensitivities by factor and tenor; `raw_quotes` also exposes curve-build differences.")
    lines.append("- EPE/ENE points are aligned by model time within three days; missing dates fail coverage.")
    lines.append("- At t0, EPE/ENE use the Python netting-set NPV; later points use MPOR closeout exposures.")
    lines.append("- Base-currency IR-only ORE cases use direct Sobol paths when supported; other books keep the bridge/FX generator.")
    lines.append("- Exposure points include per-date pathwise uncertainty diagnostics; hard pass flags continue to use the configured currency tolerance.")
    lines.append("- XVA uncertainty is labeled paired only when direct-path XVA contributions have at least 0.5 sample correlation; otherwise the report uses independent standard errors.")
    lines.append("- XVA passes require pathwise estimates to reproduce their reports within their Monte Carlo bands, then compare the estimate difference using the labeled uncertainty method.")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Case | Curves | RNG | XVA uncertainty | Total NPV abs diff | Trade NPV pass / max diff | EPE/ENE tolerance; MC-consistent | Signed risk | CVA | DVA | FBA | FCA | Pass |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in rows:
        profile_points = int(row.get("netting_profile_points", 0) or 0)
        profile_pass = int(row.get("netting_profile_points_pass", 0) or 0)
        profile_mc_consistent = int(row.get("netting_profile_mc_consistent_points", 0) or 0)
        profile_mc_diagnostics = int(row.get("netting_profile_mc_diagnostic_points", 0) or 0)
        risk_rows = list(row.get("risk_comparison", []))
        risk_pass = sum(bool(item.get("pass")) for item in risk_rows)
        risk_text = f"{risk_pass}/{len(risk_rows)}" if risk_rows else "n/a"
        trade_rows = list(dict(row.get("trade_npv_comparison", {})).values())
        trade_pass = sum(bool(item.get("pass")) for item in trade_rows)
        trade_max_diff = max((float(item.get("abs_diff", 0.0)) for item in trade_rows), default=0.0)
        trade_text = f"{trade_pass}/{len(trade_rows)}; €{trade_max_diff:,.2f} max"
        uncertainty_modes = sorted({
            str(item.get("uncertainty_method"))
            for item in dict(row.get("paired_xva_uncertainty", {})).values()
            if item.get("uncertainty_method")
        })
        uncertainty_text = ", ".join(uncertainty_modes) if uncertainty_modes else "n/a"
        metric_text = {
            metric: f"{_fmt_pct(row.get(f'{metric}_rel_diff'))} {'✓' if row.get(f'pass_{metric}') else '✗'}"
            for metric in ("cva", "dva", "fba", "fca")
        }
        lines.append(
            f"| `{row['case']}` | `{row.get('curve_source', 'raw_quotes')}` | "
            f"`{row.get('python_lgm_rng_mode', 'n/a')}` | {uncertainty_text} | "
            f"€{float(row.get('t0_npv_abs_diff', 0.0) or 0.0):,.2f} | {trade_text} | "
            f"{profile_pass}/{profile_points}; {profile_mc_consistent}/{profile_mc_diagnostics} MC-consistent | "
            f"{risk_text} | {metric_text['cva']} | "
            f"{metric_text['dva']} | {metric_text['fba']} | {metric_text['fca']} | "
            f"{'Yes' if row.get('pass_all') else 'No'} |"
        )
    failures = list(summary.get("failures", []))
    if failures:
        lines.append("")
        lines.append("## Failures")
        lines.append("")
        for failure in failures:
            lines.append(f"- `{failure.get('case')}`: {failure.get('error')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_irs_snapshot_case(case: CaseDef, paths: int, seed: int) -> dict[str, object]:
    snap = load_from_ore_xml(case.ore_xml)
    model = snap.build_model()
    use_ore_rng = case.name.startswith("measure_lgm")
    rng = make_ore_gaussian_rng(seed) if use_ore_rng else np.random.default_rng(seed)
    x, x_all, sim_times, _, _ = _simulate_with_fixing_grid(
        model=model,
        exposure_times=snap.exposure_model_times,
        fixing_times=np.asarray(snap.legs.get("float_fixing_time", []), dtype=float),
        n_paths=paths,
        rng=rng,
        draw_order="ore_path_major" if use_ore_rng else "time_major",
    )
    realized_coupon = compute_realized_float_coupons(
        model=model,
        p0_disc=snap.p0_disc,
        p0_fwd=snap.p0_fwd,
        legs=snap.legs,
        sim_times=sim_times,
        x_paths_on_sim_grid=x_all,
    )

    npv = np.zeros((snap.exposure_model_times.size, paths), dtype=float)
    for i, t in enumerate(snap.exposure_model_times):
        npv[i, :] = swap_npv_from_ore_legs_dual_curve(
            model,
            snap.p0_disc,
            snap.p0_fwd,
            snap.legs,
            float(t),
            x[i, :],
            realized_float_coupon=realized_coupon,
        )

    npv_xva = deflate_lgm_npv_paths(
        model=model,
        p0_disc=snap.p0_disc,
        times=snap.exposure_model_times,
        x_paths=x,
        npv_paths=npv,
    )
    epe = np.mean(np.maximum(npv_xva, 0.0), axis=1)
    ene = np.mean(np.maximum(-npv_xva, 0.0), axis=1)
    times = snap.exposure_model_times
    q_c = snap.survival_probability(times)
    q_b = survival_probability_from_hazard(times, snap.own_hazard_times, snap.own_hazard_rates)
    df_ois = np.asarray([snap.p0_xva_disc(float(t)) for t in times], dtype=float)
    funding_kwargs = {}
    if snap.p0_borrow is not None and snap.p0_lend is not None:
        funding_kwargs = {
            "funding_discount_borrow": np.asarray([snap.p0_borrow(float(t)) for t in times], dtype=float),
            "funding_discount_lend": np.asarray([snap.p0_lend(float(t)) for t in times], dtype=float),
            "funding_discount_ois": df_ois,
        }

    pack = compute_xva_from_exposure_profile(
        times=times,
        epe=epe,
        ene=ene,
        discount=df_ois,
        survival_cpty=q_c,
        survival_own=q_b,
        recovery_cpty=snap.recovery,
        recovery_own=float(snap.own_recovery),
        exposure_discounting="numeraire_deflated",
        **funding_kwargs,
    )

    py_cva = float(pack["cva"])
    py_dva = float(pack["dva"])
    py_fba = float(pack.get("fba", 0.0))
    py_fca = float(pack.get("fca", 0.0))
    row = {
        "case": case.name,
        "case_type": case.case_type,
        "ore_xml": str(Path(case.ore_xml).resolve()),
        "trade_id": snap.trade_id,
        "domestic_ccy": snap.domestic_ccy,
        "paths": paths,
        "seed": seed,
        "ore_cva": snap.ore_cva,
        "py_cva": py_cva,
        "cva_rel_diff": _safe_rel(py_cva, snap.ore_cva),
        "ore_dva": snap.ore_dva,
        "py_dva": py_dva,
        "dva_rel_diff": _safe_rel(py_dva, snap.ore_dva),
        "ore_fba": snap.ore_fba,
        "py_fba": py_fba,
        "fba_rel_diff": _safe_rel(py_fba, snap.ore_fba),
        "ore_fca": snap.ore_fca,
        "py_fca": py_fca,
        "fca_rel_diff": _safe_rel(py_fca, snap.ore_fca),
        "ore_t0_npv": snap.ore_t0_npv,
        "py_t0_npv": float(np.mean(npv[0, :])),
        "t0_npv_abs_diff": abs(float(np.mean(npv[0, :])) - snap.ore_t0_npv),
        "epe_rel_median": float(np.median(np.abs(epe - snap.ore_epe) / np.maximum(np.abs(snap.ore_epe), 1.0))),
        "ene_rel_median": float(np.median(np.abs(ene - snap.ore_ene) / np.maximum(np.abs(snap.ore_ene), 1.0))),
        "metric_active_cva": True,
        "metric_active_dva": abs(float(snap.ore_dva)) > 1.0e-12,
        "metric_active_fba": abs(float(snap.ore_fba)) > 1.0e-12,
        "metric_active_fca": abs(float(snap.ore_fca)) > 1.0e-12,
    }
    return _clean_inactive_metric_fields(row)


def _run_artifact_summary_case(case: CaseDef, paths: int, seed: int) -> dict[str, object]:
    summary_path = Path(case.summary_json).resolve()
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    ore_cva = float(data["ore_cva"])
    py_cva = float(data["py_cva"])
    ore_dva = float(data.get("ore_dva", 0.0))
    py_dva = float(data.get("py_dva", 0.0))
    ore_fba = float(data.get("ore_fba", 0.0))
    py_fba = float(data.get("py_fba", 0.0))
    ore_fca = float(data.get("ore_fca", 0.0))
    py_fca = float(data.get("py_fca", 0.0))
    ore_t0_npv = float(data.get("ore_t0_npv", data.get("ore_npv0", 0.0)))
    py_t0_npv = float(data.get("py_t0_npv", data.get("py_npv0", 0.0)))

    row = {
        "case": case.name,
        "case_type": case.case_type,
        "ore_xml": str(Path(data["ore_input_xml"]).resolve()) if "ore_input_xml" in data else None,
        "trade_id": data.get("trade_id", case.name),
        "domestic_ccy": data.get("domestic_ccy", ""),
        "paths": int(data.get("n_paths", paths)),
        "seed": int(data.get("seed", seed)),
        "ore_cva": ore_cva,
        "py_cva": py_cva,
        "cva_rel_diff": _safe_rel(py_cva, ore_cva),
        "ore_dva": ore_dva,
        "py_dva": py_dva,
        "dva_rel_diff": _safe_rel(py_dva, ore_dva),
        "ore_fba": ore_fba,
        "py_fba": py_fba,
        "fba_rel_diff": _safe_rel(py_fba, ore_fba),
        "ore_fca": ore_fca,
        "py_fca": py_fca,
        "fca_rel_diff": _safe_rel(py_fca, ore_fca),
        "ore_t0_npv": ore_t0_npv,
        "py_t0_npv": py_t0_npv,
        "t0_npv_abs_diff": abs(py_t0_npv - ore_t0_npv),
        "epe_rel_median": float(data.get("epe_rel_diff_median", 0.0)),
        "ene_rel_median": float(data.get("ene_rel_diff_median", 0.0)),
        "source_summary_json": str(summary_path),
        "metric_active_cva": True,
        "metric_active_dva": "ore_dva" in data or "py_dva" in data,
        "metric_active_fba": "ore_fba" in data or "py_fba" in data,
        "metric_active_fca": "ore_fca" in data or "py_fca" in data,
    }
    return _clean_inactive_metric_fields(row)


def _read_ore_xva_row(output_dir: Path) -> dict[str, float]:
    path = output_dir / "xva.csv"
    if not path.exists():
        candidates = sorted(output_dir.glob("XVA_xva_*.csv"))
        path = candidates[0] if candidates else path
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader((line.lstrip("#") for line in f if line.strip())))
    summary_rows = [row for row in rows if not (row.get("TradeId") or "").strip()]
    if not summary_rows:
        return {}
    portfolio_rows = [row for row in summary_rows if not (row.get("NettingSetId") or "").strip()]
    selected = portfolio_rows if portfolio_rows else summary_rows
    if len(selected) == 1:
        return {metric: float(selected[0].get(metric, 0.0) or 0.0) for metric in ("CVA", "DVA", "FBA", "FCA")}
    return {
        metric: sum(float(row.get(metric, 0.0) or 0.0) for row in selected)
        for metric in ("CVA", "DVA", "FBA", "FCA")
    }


def _read_ore_npv_summary(output_dir: Path) -> dict[str, object]:
    path = output_dir / "npv.csv"
    if not path.exists():
        return {"total": 0.0, "by_trade": {}}
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader((line.lstrip("#") for line in f if line.strip())))
    if not rows:
        return {"total": 0.0, "by_trade": {}}
    value_key = "NPV(Base)" if "NPV(Base)" in rows[0] else "NPV"
    by_trade = {
        str(row.get("TradeId") or "").strip(): float(row.get(value_key, 0.0) or 0.0)
        for row in rows
        if str(row.get("TradeId") or "").strip()
    }
    total_rows = [row for row in rows if not str(row.get("TradeId") or "").strip()]
    portfolio_rows = [row for row in total_rows if not str(row.get("NettingSetId") or "").strip()]
    total = (
        float(portfolio_rows[0].get(value_key, 0.0) or 0.0)
        if portfolio_rows
        else float(sum(float(row.get(value_key, 0.0) or 0.0) for row in total_rows))
        if total_rows
        else float(sum(by_trade.values()))
    )
    return {"total": total, "by_trade": by_trade}


def _read_ore_netting_profiles(output_dir: Path) -> dict[str, dict[str, dict[str, object]]]:
    profiles: dict[str, dict[str, dict[str, object]]] = {}
    paths = sorted(output_dir.glob("exposure_nettingset_*.csv"))
    paths.extend(sorted(output_dir.glob("XVA_exposure_nettingset_*.csv")))
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            rows = list(csv.DictReader((line.lstrip("#") for line in handle if line.strip())))
        for row in rows:
            netting_set = str(row.get("NettingSet") or row.get("NettingSetId") or "").strip()
            date = str(row.get("Date") or "").strip()
            if not netting_set or not date:
                continue
            profiles.setdefault(netting_set, {})[date] = {
                "time": float(row.get("Time", 0.0) or 0.0),
                "epe": float(row.get("EPE", 0.0) or 0.0),
                "ene": float(row.get("ENE", 0.0) or 0.0),
            }
    return profiles


def _align_profile_dates(py_dates, py_times, ore_profile, tolerance_days: float = 3.0):
    """Pair Python and ORE profile points by model time, allowing calendar roll differences."""
    unmatched_ore = set(ore_profile)
    matches = []
    unmatched_python = []
    max_time_gap = float(tolerance_days) / 365.25
    py_time_values = list(py_times) if py_times is not None else []
    for index, py_date in enumerate(py_dates):
        target_time = float(py_time_values[index]) if index < len(py_time_values) else None
        if target_time is None:
            ore_date = str(py_date) if str(py_date) in unmatched_ore else None
            time_gap = 0.0 if ore_date is not None else float("inf")
        else:
            candidates = [
                (abs(float(ore_profile[date]["time"]) - target_time), date)
                for date in unmatched_ore
            ]
            time_gap, ore_date = min(candidates, default=(float("inf"), None))
            if time_gap > max_time_gap:
                ore_date = None
        if ore_date is None:
            unmatched_python.append(str(py_date))
            continue
        unmatched_ore.remove(ore_date)
        matches.append({
            "python_index": index,
            "python_date": str(py_date),
            "ore_date": ore_date,
            "python_time": target_time,
            "ore_time": float(ore_profile[ore_date]["time"]),
            "time_gap_days": float(time_gap) * 365.25,
        })
    return matches, unmatched_python, sorted(unmatched_ore)


def _compare_netting_profiles(
    result,
    output_dir: Path,
    abs_tol: float,
    rel_tol: float,
    *,
    t0_npv_by_netting_set: dict[str, float] | None = None,
    pairing_requested: bool = False,
):
    ore_profiles = _read_ore_netting_profiles(output_dir)
    pointwise = []
    coverage = {}
    py_profiles = result.exposure_profiles_by_netting_set
    exposure_cube = getattr(result, "cubes", {}).get("exposure_cube")
    py_exposure_payload = exposure_cube.payload if exposure_cube is not None else {}
    for netting_set in sorted(set(py_profiles) | set(ore_profiles)):
        py_profile = py_profiles.get(netting_set, {})
        py_dates = [str(value) for value in py_profile.get("dates", [])]
        py_times = py_profile.get("times", [])
        py_epe = py_profile.get("closeout_epe", [])
        py_ene = py_profile.get("closeout_ene", [])
        ore_profile = ore_profiles.get(netting_set, {})
        ore_paths_by_date = _read_ore_netcube_paths(output_dir, netting_set)
        py_paths = np.asarray(
            py_exposure_payload.get(netting_set, {}).get("closeout_paths", []), dtype=float
        )
        py_date_set = set(py_dates)
        ore_date_set = set(ore_profile)
        matches, unmatched_python, unmatched_ore = _align_profile_dates(py_dates, py_times, ore_profile)
        coverage[netting_set] = {
            "python_dates": len(py_date_set),
            "ore_dates": len(ore_date_set),
            "matched_dates": len(matches),
            "missing_from_ore": unmatched_python,
            "missing_from_python": unmatched_ore,
            "max_time_gap_days": max((item["time_gap_days"] for item in matches), default=None),
            "complete": bool(py_date_set) and not unmatched_python and not unmatched_ore,
        }
        for match in matches:
            index = int(match["python_index"])
            ore_row = ore_profile[match["ore_date"]]
            if ore_row is None or index >= len(py_epe) or index >= len(py_ene):
                continue
            python_basis = "closeout_profile"
            python_epe = float(py_epe[index])
            python_ene = float(py_ene[index])
            if (
                t0_npv_by_netting_set is not None
                and netting_set in t0_npv_by_netting_set
                and abs(float(match["python_time"] or 0.0)) <= 1.0e-12
                and abs(float(ore_row["time"])) <= 1.0e-12
            ):
                # ORE reports the current netting-set PV at t0. The first
                # simulated closeout point is t0 + MPOR, so comparing it with
                # ORE's t0 row mixes two different exposure dates.
                t0_npv = float(t0_npv_by_netting_set[netting_set])
                python_epe = max(t0_npv, 0.0)
                python_ene = max(-t0_npv, 0.0)
                python_basis = "t0_netting_set_npv"
            for metric, py_value in (("epe", python_epe), ("ene", python_ene)):
                ore_value = float(ore_row[metric])
                diff = py_value - ore_value
                tolerance = float(abs_tol) + float(rel_tol) * abs(ore_value)
                point = {
                    "netting_set_id": netting_set,
                    "date": match["ore_date"],
                    "ore_date": match["ore_date"],
                    "python_date": match["python_date"],
                    "time_gap_days": match["time_gap_days"],
                    "time": float(ore_row["time"]),
                    "metric": metric.upper(),
                    "ore": ore_value,
                    "python": py_value,
                    "python_basis": python_basis,
                    "signed_diff": diff,
                    "abs_diff": abs(diff),
                    "tolerance": tolerance,
                    "pass": abs(diff) <= tolerance,
                    "mc_consistent": None,
                }
                ore_path_values = ore_paths_by_date.get(str(match["ore_date"]))
                if (
                    python_basis == "closeout_profile"
                    and py_paths.ndim == 2
                    and index < py_paths.shape[0]
                    and ore_path_values is not None
                    and ore_path_values.size == py_paths.shape[1]
                ):
                    ore_exposure = (
                        np.maximum(ore_path_values, 0.0)
                        if metric == "epe"
                        else np.maximum(-ore_path_values, 0.0)
                    )
                    python_exposure = (
                        np.maximum(py_paths[index], 0.0)
                        if metric == "epe"
                        else np.maximum(-py_paths[index], 0.0)
                    )
                    uncertainty = _xva_uncertainty_summary(
                        ore_exposure,
                        python_exposure,
                        pairing_requested=pairing_requested,
                    )
                    difference_se = (
                        float(uncertainty["paired_difference_standard_error"])
                        if uncertainty["uncertainty_method"] == "paired"
                        else float(uncertainty["unpaired_difference_standard_error"])
                    )
                    point.update({
                        "uncertainty_method": uncertainty["uncertainty_method"],
                        "pathwise_sample_correlation": uncertainty["pathwise_sample_correlation"],
                        "mc_difference_standard_error": difference_se,
                        "mc_difference_95ci": [
                            float(diff - 1.96 * difference_se),
                            float(diff + 1.96 * difference_se),
                        ],
                        "mc_consistent": abs(diff) <= tolerance + 1.96 * difference_se,
                    })
                pointwise.append(point)
    return {
        "points": pointwise,
        "coverage_by_netting_set": coverage,
        "expected_point_count": 2 * sum(int(item["matched_dates"]) for item in coverage.values()),
    }


def _read_ore_netcube_paths(output_dir: Path, netting_set: str) -> dict[str, np.ndarray]:
    path = output_dir / "netcube.csv"
    if not path.exists():
        return {}
    grouped: dict[str, dict[int, float]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        rows = csv.DictReader((line.lstrip("#") for line in handle if line.strip()))
        for row in rows:
            row_id = str(row.get("Id") or "").strip()
            row_ns = str(row.get("NettingSet") or "").strip()
            if netting_set not in {row_id, row_ns}:
                continue
            date = str(row.get("Date") or "").strip()
            if not date:
                continue
            try:
                sample = int(row.get("Sample", 0) or 0)
                grouped.setdefault(date, {})[sample] = float(row.get("Value", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
    return {
        date: np.asarray([value for _, value in sorted(samples.items())], dtype=float)
        for date, samples in grouped.items()
    }


def _xva_uncertainty_summary(
    ore_path_values: np.ndarray,
    python_path_values: np.ndarray,
    *,
    pairing_requested: bool,
) -> dict[str, object]:
    """Summarize paired or independent pathwise uncertainty for one XVA metric."""
    ore_values = np.asarray(ore_path_values, dtype=float).reshape(-1)
    python_values = np.asarray(python_path_values, dtype=float).reshape(-1)
    if ore_values.size != python_values.size or ore_values.size == 0:
        raise ValueError("ORE and Python XVA path arrays must be non-empty and have equal length")

    n = int(ore_values.size)
    ore_se = float(np.std(ore_values, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    python_se = float(np.std(python_values, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    difference = python_values - ore_values
    paired_se = float(np.std(difference, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    correlation: float | None = None
    if n > 1 and float(np.std(ore_values)) > 0.0 and float(np.std(python_values)) > 0.0:
        correlation = float(np.corrcoef(ore_values, python_values)[0, 1])
        if not np.isfinite(correlation):
            correlation = None

    # The current deterministic Sobol bridge run does not preserve ORE sample
    # order. Do not present its path-index difference as a paired estimate.
    # Direct ORE Sobol paths are only accepted as paired when their realized
    # metric contributions also show material positive pathwise correlation.
    paired = bool(pairing_requested and correlation is not None and correlation >= 0.5)
    method = "paired" if paired else "unpaired"
    return {
        "uncertainty_method": method,
        "pathwise_sample_correlation": correlation,
        "paired_paths": n if paired else 0,
        "paired_difference_mean": float(np.mean(difference)),
        "paired_difference_standard_error": paired_se,
        "paired_difference_95ci": [
            float(np.mean(difference) - 1.96 * paired_se),
            float(np.mean(difference) + 1.96 * paired_se),
        ],
        "unpaired_difference_standard_error": float(np.hypot(ore_se, python_se)),
        "ore_pathwise_estimate": float(np.mean(ore_values)),
        "ore_pathwise_standard_error": ore_se,
        "python_pathwise_estimate": float(np.mean(python_values)),
        "python_pathwise_standard_error": python_se,
    }


def _paired_xva_uncertainty(
    snapshot, result, adapter, output_dir: Path, *, pairing_requested: bool
) -> dict[str, dict[str, object]]:
    """Estimate pathwise XVA uncertainty, retaining pairing only when verified."""
    if not result.cubes.get("exposure_cube"):
        return {}
    exposure_cube = result.cubes["exposure_cube"].payload
    if not any("closeout_paths" in payload for payload in exposure_cube.values()):
        return {}

    from pythonore.runtime.runtime_impl import (
        _counterparty_for_netting,
        _effective_funding_spreads,
        _own_name_from_runtime,
    )

    py_inputs = adapter._extract_inputs(snapshot, map_snapshot(snapshot))
    ore_snapshot = replace(
        snapshot,
        config=replace(
            snapshot.config,
            params={**snapshot.config.params, "python.use_ore_output_curves": "Y"},
        ),
    )
    ore_inputs = adapter._extract_inputs(ore_snapshot, map_snapshot(ore_snapshot))
    py_times = np.asarray(py_inputs.observation_times, dtype=float)
    ore_times = np.asarray(ore_inputs.observation_times, dtype=float)
    own_name = _own_name_from_runtime(snapshot).upper()

    def survival(inputs, times: np.ndarray, name: str) -> np.ndarray:
        curve = inputs.survival_curves.get(name.upper())
        if curve is not None:
            return np.asarray([float(curve(float(t))) for t in times], dtype=float)
        return survival_probability_from_hazard(
            times,
            inputs.hazard_times.get(name.upper(), np.asarray([1.0, 5.0])),
            inputs.hazard_rates.get(name.upper(), np.asarray([0.02, 0.02])),
        )

    paired: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {name: [] for name in ("CVA", "DVA", "FBA", "FCA")}
    for netting_set, payload in exposure_cube.items():
        py_paths = np.asarray(payload.get("closeout_paths", []), dtype=float)
        if py_paths.ndim != 2 or py_paths.shape[1] < 2:
            continue
        netting_profile = result.exposure_profiles_by_netting_set.get(netting_set, {})
        dates = [str(value) for value in netting_profile.get("dates", [])]
        profile_times = netting_profile.get("times", [])
        if len(dates) != py_paths.shape[0]:
            continue
        ore_by_date = _read_ore_netcube_paths(output_dir, netting_set)
        ore_profile = _read_ore_netting_profiles(output_dir).get(netting_set, {})
        aligned, _, _ = _align_profile_dates(dates, profile_times, ore_profile)
        shared = [
            (int(item["python_index"]), str(item["python_date"]), str(item["ore_date"]))
            for item in aligned
            if str(item["ore_date"]) in ore_by_date
        ]
        if not shared:
            continue
        ore_paths, py_selected = [], []
        py_selected_times, ore_selected_times = [], []
        for index, py_date, ore_date in shared:
            ore_row = ore_by_date[ore_date]
            if ore_row.size == 1:
                ore_row = np.repeat(ore_row, py_paths.shape[1])
            if ore_row.size != py_paths.shape[1]:
                continue
            ore_paths.append(ore_row)
            py_selected.append(py_paths[index, :])
            py_selected_times.append(float(profile_times[index]) if index < len(profile_times) else float(py_times[index]))
            ore_selected_times.append(float(ore_profile[ore_date]["time"]))
        if len(py_selected_times) < 2:
            continue
        ore_mat = np.asarray(ore_paths, dtype=float)
        py_mat = np.asarray(py_selected, dtype=float)
        py_selected_times_arr = np.asarray(py_selected_times, dtype=float)
        ore_selected_times_arr = np.asarray(ore_selected_times, dtype=float)
        py_indices = np.asarray([
            min(range(len(py_times)), key=lambda j: abs(float(py_times[j]) - t))
            for t in py_selected_times_arr
        ])
        ore_indices = np.asarray([
            min(range(len(ore_times)), key=lambda j: abs(float(ore_times[j]) - t))
            for t in ore_selected_times_arr
        ])
        py_disc_curve = py_inputs.xva_discount_curve or py_inputs.discount_curves[snapshot.config.base_currency.upper()]
        py_df = np.asarray([float(py_disc_curve(float(t))) for t in py_selected_times_arr], dtype=float)
        # ORE's exported netcube paths are already expressed in the XVA
        # reporting numeraire.  Applying the ORE discount curve here would
        # discount those path values a second time and bias paired CVA/DVA
        # estimates low (the Python cube carries an explicit deflation flag).
        ore_df = np.ones_like(ore_selected_times_arr, dtype=float)
        cpty_name = _counterparty_for_netting(snapshot, netting_set)
        q_c_ore = survival(ore_inputs, ore_times, cpty_name)[ore_indices]
        q_b_ore = survival(ore_inputs, ore_times, own_name)[ore_indices]
        q_c_py = survival(py_inputs, py_times, cpty_name)[py_indices]
        q_b_py = survival(py_inputs, py_times, own_name)[py_indices]
        dpd_c_ore = np.clip(np.r_[0.0, q_c_ore[:-1] - q_c_ore[1:]], 0.0, None)
        dpd_b_ore = np.clip(np.r_[0.0, q_b_ore[:-1] - q_b_ore[1:]], 0.0, None)
        dpd_c_py = np.clip(np.r_[0.0, q_c_py[:-1] - q_c_py[1:]], 0.0, None)
        dpd_b_py = np.clip(np.r_[0.0, q_b_py[:-1] - q_b_py[1:]], 0.0, None)
        py_deflated = bool(payload.get("paths_are_numeraire_deflated", False))
        py_disc = np.ones_like(py_df) if py_deflated else py_df
        recovery_c_ore = float(ore_inputs.recovery_rates.get(cpty_name, 0.4))
        recovery_b_ore = float(ore_inputs.recovery_rates.get(own_name, 0.4))
        recovery_c_py = float(py_inputs.recovery_rates.get(cpty_name, 0.4))
        recovery_b_py = float(py_inputs.recovery_rates.get(own_name, 0.4))
        ore_cva = np.sum(np.maximum(ore_mat, 0.0) * (ore_df * dpd_c_ore * (1.0 - recovery_c_ore))[:, None], axis=0)
        py_cva = np.sum(np.maximum(py_mat, 0.0) * (py_disc * dpd_c_py * (1.0 - recovery_c_py))[:, None], axis=0)
        ore_dva = np.sum(np.maximum(-ore_mat, 0.0) * (ore_df * dpd_b_ore * (1.0 - recovery_b_ore))[:, None], axis=0)
        py_dva = np.sum(np.maximum(-py_mat, 0.0) * (py_disc * dpd_b_py * (1.0 - recovery_b_py))[:, None], axis=0)
        paired["CVA"].append((ore_cva, py_cva))
        paired["DVA"].append((ore_dva, py_dva))

        def funding_path_contributions(mat, deflated, inputs, selected_times, q_c, q_b):
            borrow = inputs.funding_borrow_curve
            lend = inputs.funding_lend_curve
            if borrow is not None and lend is not None:
                borrow_df = np.asarray([borrow(float(t)) for t in selected_times])
                lend_df = np.asarray([lend(float(t)) for t in selected_times])
                ois = inputs.xva_discount_curve or inputs.discount_curves[snapshot.config.base_currency.upper()]
                ois_df = np.asarray([ois(float(t)) for t in selected_times])
                surv_joint = q_c[:-1] * q_b[:-1]
                dcf_borrow = borrow_df[:-1] / borrow_df[1:] - ois_df[:-1] / ois_df[1:]
                dcf_lend = lend_df[:-1] / lend_df[1:] - ois_df[:-1] / ois_df[1:]
                return (
                    np.sum(np.maximum(-mat[1:], 0.0) * (surv_joint * dcf_lend)[:, None], axis=0),
                    np.sum(np.maximum(mat[1:], 0.0) * (surv_joint * dcf_borrow)[:, None], axis=0),
                )
            borrow_spread, lend_spread = _effective_funding_spreads(snapshot, inputs, own_name)
            dt = np.diff(selected_times, prepend=0.0)
            # Match runtime_impl: XVA paths are already in the base numeraire,
            # so the spread-only funding fallback does not apply a second DF.
            fba = np.sum(np.maximum(-mat, 0.0) * (dt * lend_spread)[:, None], axis=0)
            fca = np.sum(np.maximum(mat, 0.0) * (dt * borrow_spread)[:, None], axis=0)
            return fba, fca

        ore_fba, ore_fca = funding_path_contributions(
            ore_mat, False, ore_inputs, ore_selected_times_arr, q_c_ore, q_b_ore
        )
        py_fba, py_fca = funding_path_contributions(
            py_mat, py_deflated, py_inputs, py_selected_times_arr, q_c_py, q_b_py
        )
        paired["FCA"].append((ore_fca, py_fca))
        paired["FBA"].append((ore_fba, py_fba))

    out: dict[str, dict[str, object]] = {}
    for metric, arrays in paired.items():
        if not arrays:
            continue
        ore_paths = sum((pair[0] for pair in arrays), np.zeros_like(arrays[0][0]))
        py_paths = sum((pair[1] for pair in arrays), np.zeros_like(arrays[0][1]))
        out[metric] = _xva_uncertainty_summary(
            ore_paths, py_paths, pairing_requested=pairing_requested
        )
    return out


def _run_native_ore_case(
    case: CaseDef,
    paths: int,
    seed: int,
    profile_abs_tol: float = 1000.0,
    profile_rel_tol: float = 0.05,
    curve_source: str = "raw_quotes",
    risk_abs_tol: float = 10.0,
    risk_rel_tol: float = 0.10,
) -> dict[str, object]:
    ore_xml_path = Path(case.ore_xml).resolve()
    input_dir = ore_xml_path.parent
    snap = XVALoader.from_files(str(input_dir), ore_file=ore_xml_path.name)
    output_dir = (input_dir.parent / snap.config.params.get("outputPath", "Output")).resolve()
    requested_metrics = tuple(snap.config.analytics)
    adapter = PythonLgmAdapter(fallback_to_swig=False)
    rng_mode = "ore_sobol_direct"
    rng_fallback_reason = None
    adapter._ensure_py_lgm_imports()
    try:
        direct_inputs = adapter._extract_inputs(snap, map_snapshot(snap))
        PythonLgmAdapter._validate_ore_sobol_direct_scope(snap, direct_inputs)
    except EngineRunError as exc:
        rng_mode = "ore_sobol_bridge"
        rng_fallback_reason = str(exc)
    snap = replace(
        snap,
        config=replace(
            snap.config,
            analytics=("CVA", "DVA", "FVA", "MVA"),
            num_paths=paths,
            params={
                **snap.config.params,
                "python.lgm_rng_mode": rng_mode,
                "python.curve_fit_mode": "ore_fit",
                "python.use_ore_output_curves": "Y" if curve_source == "ore_output" else "N",
                "python.store_npv_cube_paths": "Y",
            },
        ),
    )
    result = XVAEngine(adapter=adapter).create_session(snap).run(return_cubes=True)
    ore_xva = _read_ore_xva_row(output_dir)
    ore_npv = _read_ore_npv_summary(output_dir)
    missing_xva_metrics = {"CVA", "DVA", "FBA", "FCA"} - set(ore_xva)
    if missing_xva_metrics:
        raise ValueError(f"ORE XVA summary is missing metrics: {', '.join(sorted(missing_xva_metrics))}")
    if snap.portfolio.trades and not ore_npv["by_trade"]:
        raise ValueError("ORE NPV report has no trade-level rows")
    py_npv_by_trade = {
        trade_id: float(payload.get("npv_mean", [0.0])[0])
        for trade_id, payload in result.cubes.get("npv_cube").payload.items()
    } if result.cubes.get("npv_cube") else {}
    py_npv_by_netting_set: dict[str, float] = {}
    for trade in snap.portfolio.trades:
        trade_id = str(trade.trade_id)
        netting_set = str(trade.netting_set or "").strip()
        if trade_id in py_npv_by_trade and netting_set:
            py_npv_by_netting_set[netting_set] = (
                py_npv_by_netting_set.get(netting_set, 0.0) + py_npv_by_trade[trade_id]
            )
    ore_pv = float(ore_npv["total"])
    profile_comparison = _compare_netting_profiles(
        result,
        output_dir,
        abs_tol=profile_abs_tol,
        rel_tol=profile_rel_tol,
        t0_npv_by_netting_set=py_npv_by_netting_set,
        pairing_requested=(rng_mode == "ore_sobol_direct"),
    )
    paired_xva = _paired_xva_uncertainty(
        snap, result, adapter, output_dir, pairing_requested=(rng_mode == "ore_sobol_direct")
    )
    sensitivity_results = {}
    risk_comparison = []
    unmatched_risk_factors = []
    if curve_source in {"ore_output", "raw_quotes"}:
        comparator = OreSnapshotPythonLgmSensitivityComparator(engine=XVAEngine(adapter=adapter))
        for metric in ("CVA", "DVA", "FBA", "FCA"):
            sensitivity = comparator.compare(
                snap,
                metric=metric,
                output_dir=output_dir,
                compute_down_bump=False,
            )
            comparisons = list(sensitivity.get("comparisons", []))
            sensitivity_results[metric] = {
                "ore_rows": len(sensitivity.get("ore", [])),
                "python_rows": len(sensitivity.get("python", [])),
                "comparison_rows": len(comparisons),
                "unmatched_python": list(sensitivity.get("unmatched_python", [])),
                "unmatched_ore": list(sensitivity.get("unmatched_ore", [])),
            }
            unmatched_risk_factors.extend(
                {"metric": metric, "side": side, "factor": factor}
                for side in ("unmatched_python", "unmatched_ore")
                for factor in sensitivity.get(side, [])
            )
            risk_comparison.extend(
                {
                    "metric": metric,
                    "factor": entry.normalized_factor,
                    "tenor": entry.normalized_factor.rsplit(":", 1)[-1],
                    "netting_set_ids": list(entry.netting_set_ids),
                    "ore_delta": float(entry.ore_delta),
                    "python_delta": float(entry.python_delta),
                    "signed_diff": float(entry.delta_diff),
                    "tolerance": float(risk_abs_tol) + float(risk_rel_tol) * abs(float(entry.ore_delta)),
                    "pass": abs(float(entry.delta_diff))
                    <= float(risk_abs_tol) + float(risk_rel_tol) * abs(float(entry.ore_delta)),
                }
                for entry in comparisons
            )
    risk_metric_names = ("CVA", "DVA", "FBA", "FCA")
    risk_match_complete = not unmatched_risk_factors and all(
        sensitivity_results.get(metric, {}).get("ore_rows", 0) > 0
        and sensitivity_results.get(metric, {}).get("comparison_rows", 0) > 0
        for metric in risk_metric_names
    )
    row = {
        "case": case.name,
        "case_type": case.case_type,
        "curve_source": curve_source,
        "ore_xml": str(ore_xml_path),
        "trade_id": snap.portfolio.trades[0].trade_id if snap.portfolio.trades else case.name,
        "domestic_ccy": snap.config.base_currency,
        "paths": paths,
        "seed": seed,
        "python_lgm_rng_mode": rng_mode,
        "rng_fallback_reason": rng_fallback_reason,
        "ore_cva": float(ore_xva.get("CVA", 0.0)),
        "py_cva": float(result.xva_by_metric.get("CVA", 0.0)),
        "cva_rel_diff": _safe_rel(float(result.xva_by_metric.get("CVA", 0.0)), float(ore_xva.get("CVA", 0.0))),
        "ore_dva": float(ore_xva.get("DVA", 0.0)),
        "py_dva": float(result.xva_by_metric.get("DVA", 0.0)),
        "dva_rel_diff": _safe_rel(float(result.xva_by_metric.get("DVA", 0.0)), float(ore_xva.get("DVA", 0.0))),
        "ore_fba": float(ore_xva.get("FBA", 0.0)),
        "py_fba": float(result.xva_by_metric.get("FBA", 0.0)),
        "fba_rel_diff": _safe_rel(float(result.xva_by_metric.get("FBA", 0.0)), float(ore_xva.get("FBA", 0.0))),
        "ore_fca": float(ore_xva.get("FCA", 0.0)),
        "py_fca": float(result.xva_by_metric.get("FCA", 0.0)),
        "fca_rel_diff": _safe_rel(float(result.xva_by_metric.get("FCA", 0.0)), float(ore_xva.get("FCA", 0.0))),
        "ore_t0_npv": ore_pv,
        "py_t0_npv": float(result.pv_total),
        "t0_npv_abs_diff": abs(float(result.pv_total) - ore_pv),
        "ore_npv_by_trade": ore_npv["by_trade"],
        "py_npv_by_trade": py_npv_by_trade,
        "trade_npv_abs_diff_by_trade": {
            trade_id: abs(float(value) - float(py_npv_by_trade.get(trade_id, 0.0)))
            for trade_id, value in ore_npv["by_trade"].items()
        },
        "netting_profile_comparison": profile_comparison["points"],
        "netting_profile_coverage_by_netting_set": profile_comparison["coverage_by_netting_set"],
        "netting_profile_dates_complete": bool(profile_comparison["coverage_by_netting_set"])
        and all(item["complete"] for item in profile_comparison["coverage_by_netting_set"].values()),
        "netting_profile_expected_points": int(profile_comparison["expected_point_count"]),
        "netting_profile_values_complete": len(profile_comparison["points"]) == int(profile_comparison["expected_point_count"]),
        "netting_profile_points": len(profile_comparison["points"]),
        "netting_profile_points_pass": sum(bool(point["pass"]) for point in profile_comparison["points"]),
        "netting_profile_mc_consistent_points": sum(
            bool(point.get("mc_consistent")) for point in profile_comparison["points"]
        ),
        "netting_profile_mc_diagnostic_points": sum(
            point.get("mc_consistent") is not None for point in profile_comparison["points"]
        ),
        "risk_comparison": risk_comparison,
        "risk_comparison_count": len(risk_comparison),
        "risk_metric_active": True,
        "sensitivity_results_by_metric": sensitivity_results,
        "unmatched_risk_factors": unmatched_risk_factors,
        "risk_match_complete": risk_match_complete,
        "paired_xva_uncertainty": paired_xva,
        "input_provenance": dict(result.metadata.get("input_provenance", {})),
        "metric_active_cva": True,
        "metric_active_dva": ("DVA" in requested_metrics),
        "metric_active_fba": ("FVA" in requested_metrics) or abs(float(ore_xva.get("FBA", 0.0))) > 1.0e-12,
        "metric_active_fca": ("FVA" in requested_metrics) or abs(float(ore_xva.get("FCA", 0.0))) > 1.0e-12,
    }
    return _clean_inactive_metric_fields(row)


def _run_case(
    case: CaseDef,
    paths: int,
    seed: int,
    profile_abs_tol: float = 1000.0,
    profile_rel_tol: float = 0.05,
    curve_source: str = "raw_quotes",
    risk_abs_tol: float = 10.0,
    risk_rel_tol: float = 0.10,
) -> dict[str, object]:
    if case.case_type == "irs_snapshot":
        return _run_irs_snapshot_case(case, paths=paths, seed=seed)
    if case.case_type == "native_ore_case":
        return _run_native_ore_case(
            case,
            paths=paths,
            seed=seed,
            profile_abs_tol=profile_abs_tol,
            profile_rel_tol=profile_rel_tol,
            curve_source=curve_source,
            risk_abs_tol=risk_abs_tol,
            risk_rel_tol=risk_rel_tol,
        )
    if case.case_type == "artifact_summary":
        return _run_artifact_summary_case(case, paths=paths, seed=seed)
    raise ValueError(f"unsupported case_type '{case.case_type}' for case '{case.name}'")


def main() -> None:
    args = _parse_args()
    case_map = _case_map()
    selected = []
    for name in args.cases:
        if name not in case_map:
            raise ValueError(f"unknown case '{name}', choose from: {', '.join(sorted(case_map))}")
        selected.append(case_map[name])

    rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for case in selected:
        curve_sources = args.curve_sources if case.case_type == "native_ore_case" else ("raw_quotes",)
        for curve_source in curve_sources:
            try:
                row = _run_case(
                    case,
                    paths=args.paths,
                    seed=args.seed,
                    profile_abs_tol=args.profile_abs_tol,
                    profile_rel_tol=args.profile_rel_tol,
                    curve_source=curve_source,
                    risk_abs_tol=args.risk_abs_tol,
                    risk_rel_tol=args.risk_rel_tol,
                )
                npv_tol = args.npv_abs_tol + args.npv_rel_tol * abs(float(row.get("ore_t0_npv", 0.0) or 0.0))
                row["pass_npv_total"] = bool(float(row.get("t0_npv_abs_diff", 0.0) or 0.0) <= npv_tol)
                ore_trades = dict(row.get("ore_npv_by_trade", {}))
                py_trades = dict(row.get("py_npv_by_trade", {}))
                trade_npvs = {
                    trade_id: {
                        "ore": float(ore_value),
                        "python": float(py_trades.get(trade_id, 0.0)),
                        "abs_diff": abs(float(py_trades.get(trade_id, 0.0)) - float(ore_value)),
                        "pass": abs(float(py_trades.get(trade_id, 0.0)) - float(ore_value))
                        <= args.npv_abs_tol + args.npv_rel_tol * abs(float(ore_value)),
                    }
                    for trade_id, ore_value in ore_trades.items()
                }
                row["trade_npv_comparison"] = trade_npvs
                row["trade_npv_missing_python"] = sorted(set(ore_trades) - set(py_trades))
                row["trade_npv_extra_python"] = sorted(set(py_trades) - set(ore_trades))
                row["pass_trade_npv"] = (
                    all(item["pass"] for item in trade_npvs.values())
                    and len(trade_npvs) == len(ore_trades)
                    and not row["trade_npv_missing_python"]
                    and not row["trade_npv_extra_python"]
                )
                profile_points = list(row.get("netting_profile_comparison", []))
                row["pass_netting_profiles"] = bool(
                    profile_points
                    and row.get("netting_profile_dates_complete")
                    and row.get("netting_profile_values_complete")
                    and all(bool(point.get("pass")) for point in profile_points)
                ) if row.get("case_type") == "native_ore_case" else True
                risk_rows = list(row.get("risk_comparison", []))
                row["pass_risk"] = bool(
                    risk_rows
                    and all(bool(risk.get("pass")) for risk in risk_rows)
                    and bool(row.get("risk_match_complete", False))
                ) if row.get("risk_metric_active") else True
                for metric in ("cva", "dva", "fba", "fca"):
                    threshold = float(getattr(args, f"max_{metric}_rel"))
                    active = bool(row.get(f"metric_active_{metric}", True))
                    paired = dict(row.get("paired_xva_uncertainty", {})).get(metric.upper())
                    if not active:
                        row[f"pass_{metric}"] = True
                    elif row.get("case_type") == "native_ore_case":
                        xva_diff = abs(float(row.get(f"py_{metric}", 0.0) or 0.0) - float(row.get(f"ore_{metric}", 0.0) or 0.0))
                        if paired is not None:
                            ore_pathwise_gap = abs(
                                float(paired["ore_pathwise_estimate"]) - float(row.get(f"ore_{metric}", 0.0) or 0.0)
                            )
                            python_pathwise_gap = abs(
                                float(paired["python_pathwise_estimate"]) - float(row.get(f"py_{metric}", 0.0) or 0.0)
                            )
                            ore_alignment_limit = (
                                1.96 * float(paired.get("ore_pathwise_standard_error", 0.0)) + args.xva_abs_tol
                            )
                            python_alignment_limit = (
                                1.96 * float(paired.get("python_pathwise_standard_error", 0.0)) + args.xva_abs_tol
                            )
                            paired["ore_report_abs_diff"] = ore_pathwise_gap
                            paired["python_report_abs_diff"] = python_pathwise_gap
                            paired["ore_report_alignment_limit"] = ore_alignment_limit
                            paired["python_report_alignment_limit"] = python_alignment_limit
                            paired["ore_report_aligned"] = ore_pathwise_gap <= ore_alignment_limit
                            paired["python_report_aligned"] = python_pathwise_gap <= python_alignment_limit
                            reports_aligned = bool(
                                paired["ore_report_aligned"] and paired["python_report_aligned"]
                            )
                            paired["paired_uncertainty_valid"] = bool(
                                paired.get("uncertainty_method") == "paired" and reports_aligned
                            )
                            paired["unpaired_uncertainty_valid"] = bool(
                                paired.get("uncertainty_method") == "unpaired" and reports_aligned
                            )
                        else:
                            paired = None
                        if paired is None:
                            row[f"pass_{metric}"] = False
                        elif paired.get("uncertainty_method") == "paired":
                            row[f"pass_{metric}"] = bool(
                                paired.get("paired_uncertainty_valid", False)
                                and xva_diff <= 1.96 * float(paired["paired_difference_standard_error"])
                                + args.xva_abs_tol
                            )
                        else:
                            row[f"pass_{metric}"] = bool(
                                paired.get("unpaired_uncertainty_valid", False)
                                and xva_diff <= 1.96 * float(paired["unpaired_difference_standard_error"])
                                + args.xva_abs_tol
                            )
                    else:
                        row[f"pass_{metric}"] = bool(float(row.get(f"{metric}_rel_diff", 0.0) or 0.0) <= threshold)
                row["pass_all"] = bool(
                    row["pass_npv_total"]
                    and row["pass_trade_npv"]
                    and row["pass_netting_profiles"]
                    and row["pass_risk"]
                    and row["pass_cva"]
                    and row["pass_dva"]
                    and row["pass_fba"]
                    and row["pass_fca"]
                )
                rows.append(row)
                print(f"{case.name} [{curve_source}]: pass={row['pass_all']}")
            except Exception as exc:
                failures.append({"case": case.name, "curve_source": curve_source, "ore_xml": case.ore_xml, "error": str(exc)})
                print(f"{case.name} [{curve_source}]: ERROR: {exc}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "paths": args.paths,
        "seed": args.seed,
        "thresholds": {
            "max_cva_rel": args.max_cva_rel,
            "max_dva_rel": args.max_dva_rel,
            "max_fba_rel": args.max_fba_rel,
            "max_fca_rel": args.max_fca_rel,
            "npv_abs_tol": args.npv_abs_tol,
            "npv_rel_tol": args.npv_rel_tol,
            "profile_abs_tol": args.profile_abs_tol,
            "profile_rel_tol": args.profile_rel_tol,
            "xva_abs_tol": args.xva_abs_tol,
            "risk_abs_tol": args.risk_abs_tol,
            "risk_rel_tol": args.risk_rel_tol,
        },
        "cases_requested": [c.name for c in selected],
        "cases_ok": len(rows),
        "cases_failed": len(failures),
        "passes_all": sum(1 for r in rows if r["pass_all"]),
        "rows": rows,
        "failures": failures,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _write_markdown_summary(args.output_dir / "summary_pretty.md", summary)

    if rows:
        fieldnames = sorted({k for row in rows for k in row.keys()})
        with open(args.output_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
