"""Portfolio sensitivity with an AAD fast path and quote-bump fallback."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np

from pythonore.compute.lgm_torch_sensitivity import (
    SwapRiskTrade,
    portfolio_curve_dv01_torch,
)
from pythonore.domain.dataclasses import XVASnapshot
from pythonore.io.loader import XVALoader
from pythonore.runtime.core import XVAEngine


@dataclass(frozen=True)
class CaseRisk:
    metric: str
    method: str
    reason: str
    trade_ids: tuple[str, ...]
    value: float
    shift: float
    rows: list[tuple[str, float | None, float]]


class PortfolioValuationError(ValueError):
    """A requested quote bump could not be priced by the Python runner."""


def _vanilla_swap(trade: ET.Element) -> bool:
    """Return whether the current pathwise swap pricer represents this payoff."""
    legs = trade.findall("SwapData/LegData")
    floating = trade.find("SwapData/LegData/FloatingLegData")
    try:
        gearings_ok = floating is not None and all(
            float(node.text or "1") == 1.0 for node in floating.findall("Gearings/Gearing")
        )
    except ValueError:
        gearings_ok = False
    return (
        trade.findtext("TradeType") == "Swap"
        and len(legs) == 2
        and {leg.findtext("LegType") for leg in legs} == {"Fixed", "Floating"}
        and len({leg.findtext("Currency") for leg in legs}) == 1
        and all(part.tag == "LegData" for part in trade.findall("SwapData/*"))
        and not trade.findall("TradeActions/*")
        and not trade.findall("BreakActions/*")
        and floating is not None
        and all(
            node.tag in {"Index", "FixingDays", "Spreads", "IsInArrears", "Gearings", "Caps", "Floors"}
            for node in floating
        )
        and re.search(r"-[1-9]\d*[DWMY]$", floating.findtext("Index", "")) is not None
        and floating.findtext("IsInArrears", "false").strip().lower() not in ("true", "y", "1")
        and not floating.findall("Caps/Cap")
        and not floating.findall("Floors/Floor")
        and gearings_ok
        and all(node.find("FXReset") is None for node in trade.findall("SwapData/LegData/Notionals"))
        and all(
            (flag.text or "").strip().lower() not in ("true", "y", "1")
            for flag in trade.findall(".//Exchanges/*")
        )
        and all(
            leg.find("Indexings") is None and leg.find("NotionalExchanges") is None
            for leg in legs
        )
    )


def _filter_portfolio_xml(xml_text: str, trade_ids: set[str]) -> str:
    root = ET.fromstring(xml_text)
    for trade in list(root.findall("Trade")):
        if trade.get("id") not in trade_ids:
            root.remove(trade)
    return ET.tostring(root, encoding="unicode")


def select_risk_portfolio(
    snapshot: XVASnapshot,
    trade_id: str | None = None,
    netting_set: str | None = None,
) -> XVASnapshot:
    trades = tuple(
        trade for trade in snapshot.portfolio.trades
        if (trade_id is None or trade.trade_id == trade_id)
        and (netting_set is None or trade.netting_set == netting_set)
    )
    if not trades:
        raise ValueError(f"empty portfolio selection (trade={trade_id}, netting_set={netting_set})")
    ids = {trade.trade_id for trade in trades}
    if len(ids) != len(trades):
        raise ValueError("portfolio has duplicate trade identifiers")
    if len(trades) == len(snapshot.portfolio.trades):
        return snapshot
    buffers = dict(snapshot.config.xml_buffers)
    if "portfolio.xml" in buffers:
        buffers["portfolio.xml"] = _filter_portfolio_xml(buffers["portfolio.xml"], ids)
    return replace(
        snapshot,
        portfolio=replace(snapshot.portfolio, trades=trades),
        config=replace(snapshot.config, xml_buffers=buffers),
    )


def _aad_case(source: Path, book: XVASnapshot, metric: str, paths: int, seed: int) -> CaseRisk:
    from pythonore.io.ore_snapshot import load_from_ore_xml
    from pythonore.compute.lgm_torch_xva import TorchDiscountCurve

    snapshots = [load_from_ore_xml(source, trade_id=trade.trade_id) for trade in book.portfolio.trades]
    if not snapshots:
        raise ValueError("empty portfolio selection")
    first = snapshots[0]
    exposure_times = np.unique(np.concatenate(([0.0], *(s.exposure_model_times for s in snapshots))))
    curves = {}
    credit = {}
    trades = []
    for snap in snapshots:
        if snap.domestic_ccy != book.config.base_currency or snap.discount_column != first.discount_column:
            raise ValueError("a common domestic discount curve is required for AAD")
        if metric == "CVA" and (snap.measure.upper() != "LGM" or snap.lgm_params != first.lgm_params):
            raise ValueError("AAD CVA needs a shared LGM simulation under the LGM measure")
        if metric == "CVA" and snap.xva_discount_column != snap.discount_column:
            raise ValueError("AAD CVA requires matching simulation and pricing discount curves")
        for name, times, dfs in (
            (snap.discount_column, snap.curve_times_disc, snap.curve_dfs_disc),
            (snap.forward_column, snap.curve_times_fwd, snap.curve_dfs_fwd),
        ):
            if name in curves:
                existing = curves[name]
                if not np.array_equal(existing.times, times) or not np.array_equal(existing.dfs, dfs):
                    raise ValueError(f"inconsistent snapshot data for shared curve {name}")
            else:
                curves[name] = TorchDiscountCurve(times, dfs)
        if metric == "CVA":
            survival = snap.survival_probability(exposure_times)
            existing_credit = credit.get(snap.netting_set_id)
            if existing_credit is not None:
                old_survival, old_recovery = existing_credit
                if not np.array_equal(old_survival, survival) or old_recovery != snap.recovery:
                    raise ValueError(f"inconsistent credit inputs for netting set {snap.netting_set_id}")
            credit[snap.netting_set_id] = survival, snap.recovery
        trades.append(SwapRiskTrade(snap.legs, snap.forward_column, snap.netting_set_id))

    risk = portfolio_curve_dv01_torch(
        first.build_model(), curves, first.discount_column, trades,
        metric=metric, exposure_times=exposure_times, credit=credit,
        n_paths=paths, seed=seed,
    )
    rows = [
        (name, float(time), float(value))
        for name, values in risk.dv01.items()
        for time, value in zip(curves[name].times, values)
        if time > 0.0
    ]
    return CaseRisk(metric, "aad", "", tuple(s.trade_id for s in snapshots), risk.value, 1.0e-4, rows)


def _simulation_settings(book: XVASnapshot, paths: int, seed: int) -> XVASnapshot:
    buffers = dict(book.config.xml_buffers)
    if "simulation.xml" in buffers:
        sim = ET.fromstring(buffers["simulation.xml"])
        params = sim.find("Parameters")
        if params is None:
            params = ET.SubElement(sim, "Parameters")
        for key, value in (("Samples", paths), ("Seed", seed)):
            setting = params.find(key)
            if setting is None:
                setting = ET.SubElement(params, key)
            setting.text = str(value)
        buffers["simulation.xml"] = ET.tostring(sim, encoding="unicode")
    runtime = book.config.runtime
    if runtime is not None:
        runtime = replace(runtime, simulation=replace(runtime.simulation, samples=paths, seed=seed))
    return replace(book, config=replace(book.config, xml_buffers=buffers, runtime=runtime, num_paths=paths))


def _bump_portfolio_quotes(
    book: XVASnapshot,
    metric: str,
    *,
    quote_keys: list[str] | tuple[str, ...] | None,
    shift: float,
) -> tuple[float, dict[str, float]]:
    if not isfinite(shift) or shift <= 0.0:
        raise ValueError("quote shift must be finite and positive")
    asof = book.market.asof.replace("-", "")
    groups: dict[str, list[int]] = {}
    quotes = tuple(
        quote for quote in book.market.raw_quotes
        if quote.date.replace("-", "") == asof
    )
    for index, quote in enumerate(quotes):
        groups.setdefault(quote.key, []).append(index)
    keys = sorted(groups) if quote_keys is None else list(dict.fromkeys(quote_keys))
    if not keys:
        raise ValueError("no as-of market quotes selected for bumping")
    missing = set(keys).difference(groups)
    if missing:
        raise ValueError(f"unknown as-of market quotes: {', '.join(sorted(missing))}")

    engine = XVAEngine.python_lgm_default(fallback_to_swig=True)
    book = replace(book, market=replace(book.market, raw_quotes=quotes))
    try:
        base = engine.prepare_sensitivity_snapshot(
            book,
            curve_fit_mode="ore_fit",
            use_ore_output_curves=False,
            freeze_float_spreads=True,
        )

        def revalue(snapshot: XVASnapshot) -> float:
            metrics = None if metric == "NPV" else [metric]
            result = engine.create_session(snapshot).run(metrics=metrics, return_cubes=False)
            return float(result.pv_total if metric == "NPV" else result.xva_by_metric[metric])

        base_value = revalue(base)
        if not isfinite(base_value):
            raise ValueError("nonfinite base valuation")
    except Exception as exc:
        raise PortfolioValuationError(f"base valuation failed: {exc}") from exc

    changes = {}
    for key in keys:
        values = []
        for direction in (1.0, -1.0):
            bumped = list(base.market.raw_quotes)
            for index in groups[key]:
                original = bumped[index]
                bumped[index] = replace(original, value=original.value + direction * shift)
            scenario = replace(base, market=replace(base.market, raw_quotes=tuple(bumped)))
            try:
                value = revalue(scenario)
                if not isfinite(value):
                    raise ValueError("nonfinite valuation")
            except Exception as exc:
                raise PortfolioValuationError(
                    f"valuation failed for {key} shifted by {direction * shift:+g}: {exc}"
                ) from exc
            values.append(value)
        changes[key] = (values[0] - values[1]) / 2.0
    return base_value, changes


def run_case_sensitivities(
    ore_xml: str | Path,
    *,
    metric: str = "CVA",
    method: str = "auto",
    trade_id: str | None = None,
    netting_set: str | None = None,
    quote_keys: list[str] | tuple[str, ...] | None = None,
    shift: float = 1.0e-4,
    paths: int = 500,
    seed: int = 42,
) -> CaseRisk:
    """Use AAD for supported swap books and quote bumps for other Python products."""
    metric = str(metric).upper()
    if method not in {"aad", "auto", "quote-bump"} or metric not in {"NPV", "CVA"}:
        raise ValueError("expected aad, auto or quote-bump for NPV or CVA")
    if paths <= 0 or seed < 0:
        raise ValueError("paths must be positive and seed must be non-negative")
    source = Path(ore_xml).resolve()
    book = XVALoader.from_files(str(source.parent), ore_file=source.name)
    book = select_risk_portfolio(book, trade_id, netting_set)
    ids = tuple(trade.trade_id for trade in book.portfolio.trades)
    xml_buffer = book.config.xml_buffers.get("portfolio.xml")
    if not xml_buffer:
        raise ValueError("portfolio.xml is required for case sensitivities")
    xml_trades = ET.fromstring(xml_buffer).findall("Trade")
    selected_xml = [trade for trade in xml_trades if trade.get("id") in set(ids)]
    eligible_ids = {trade.get("id") for trade in selected_xml if _vanilla_swap(trade)}
    ineligible = [trade.get("id") for trade in selected_xml if trade.get("id") not in eligible_ids]
    if any(trade.findtext("SwapData/LegData/Currency") != book.config.base_currency
           for trade in selected_xml if trade.get("id") in eligible_ids):
        ineligible.append("non-domestic swap")
    active_csa = any(
        book.netting.netting_sets.get(trade.netting_set)
        and book.netting.netting_sets[trade.netting_set].active_csa
        for trade in book.portfolio.trades
    )

    if method == "quote-bump" or quote_keys is not None or shift != 1.0e-4:
        reason = "input-quote sensitivities requested"
    elif ineligible:
        reason = "outside domestic vanilla-swap AAD coverage: " + ", ".join(map(str, ineligible))
    elif len(eligible_ids) != len(book.portfolio.trades):
        reason = "portfolio contains products outside domestic vanilla-swap AAD coverage"
    elif metric == "CVA" and (active_csa or book.config.mpor.enabled):
        reason = "collateral or margin-period closeout requires portfolio revaluation"
    else:
        try:
            return _aad_case(source, book, metric, paths, seed)
        except (ImportError, FileNotFoundError, ValueError, KeyError) as exc:
            if method == "aad":
                raise
            reason = f"AAD inputs unavailable: {exc}"
    if method == "aad":
        raise ValueError(reason)

    book = _simulation_settings(book, paths, seed)
    if metric == "CVA" and "simulation.xml" not in book.config.xml_buffers:
        raise ValueError("CVA requires a case with simulationConfigFile and XVA inputs")
    try:
        value, changes = _bump_portfolio_quotes(book, metric, quote_keys=quote_keys, shift=shift)
    except PortfolioValuationError:
        raise
    return CaseRisk(
        metric,
        "python-bump",
        reason,
        ids,
        value,
        shift,
        [(key, None, float(change)) for key, change in changes.items()],
    )


__all__ = [
    "CaseRisk",
    "PortfolioValuationError",
    "run_case_sensitivities",
    "select_risk_portfolio",
]
