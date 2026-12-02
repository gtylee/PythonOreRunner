#!/usr/bin/env python3
"""Build four small ORE exposure portfolios for the Python parity pack."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "Examples"
EXPOSURE_INPUT = EXAMPLES / "Exposure" / "Input"
COMMON_INPUT = EXAMPLES / "Input"
OUT = ROOT / "parity_artifacts" / "ore_portfolio_regression"
ORE_DEFAULT = Path("/Users/gordonlee/Documents/Engine/build/apple-make-relwithdebinfo-arm64/App/ore")


def _text(parent: ET.Element, path: str, value: str) -> None:
    node = parent.find(path)
    if node is None:
        raise ValueError(f"missing XML element {path}")
    node.text = value


def _build_portfolio(book: str) -> ET.Element:
    base = ET.parse(EXPOSURE_INPUT / "portfolio_singleswap.xml").getroot()
    swap = base.find("./Trade")
    if swap is None:
        raise ValueError("source single swap portfolio is empty")

    if book == "one_swap":
        return base
    if book == "offsetting_swaps":
        reverse = ET.fromstring(ET.tostring(swap))
        reverse.set("id", "Swap_20_Offset")
        for payer in reverse.findall("./SwapData/LegData/Payer"):
            payer.text = "true" if (payer.text or "").strip().lower() == "false" else "false"
        base.append(reverse)
        return base
    if book == "swap_plus_fx_forward":
        fx = ET.fromstring(
            """<Trade id="FXFWD_EURUSD_10Y">
              <TradeType>FxForward</TradeType><Envelope>
              <CounterParty>CPTY_A</CounterParty><NettingSetId>CPTY_A</NettingSetId>
              <AdditionalFields/></Envelope><FxForwardData>
              <ValueDate>2026-03-01</ValueDate><BoughtCurrency>EUR</BoughtCurrency>
              <BoughtAmount>1000000</BoughtAmount><SoldCurrency>USD</SoldCurrency>
              <SoldAmount>1100000</SoldAmount></FxForwardData></Trade>"""
        )
        base.append(fx)
        return base
    if book == "collateral_mpor":
        return base
    raise ValueError(f"unknown book {book}")


def _build_sensitivity_config(path: Path) -> None:
    tree = ET.parse(EXAMPLES / "XvaRisk" / "Input" / "sensitivity.xml")
    root = tree.getroot()
    keep = {
        "DiscountCurves": ("DiscountCurve", "ccy", {"EUR"}),
        "IndexCurves": ("IndexCurve", "index", {"EUR-EURIBOR-6M"}),
        "CreditCurves": ("CreditCurve", "name", {"CPTY_A"}),
        "FxSpots": ("FxSpot", "ccypair", {"USDEUR", "EURUSD"}),
    }
    for section in list(root):
        if section.tag not in keep:
            root.remove(section)
            continue
        element, attribute, allowed = keep[section.tag]
        for child in list(section):
            if child.tag != element or child.attrib.get(attribute, "").upper() not in allowed:
                section.remove(child)
                continue
            tenors = child.find("./ShiftTenors")
            if tenors is not None:
                tenors.text = "1Y,5Y"
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _prepare_case(book: str, paths: int, seed: int) -> Path:
    case_root = OUT / "cases" / book
    input_dir = case_root / "Input"
    if case_root.exists():
        shutil.rmtree(case_root)
    shutil.copytree(EXPOSURE_INPUT, input_dir)

    common = OUT / "cases" / "Input"
    if not common.exists():
        shutil.copytree(COMMON_INPUT, common)

    portfolio_path = input_dir / "portfolio.xml"
    ET.ElementTree(_build_portfolio(book)).write(portfolio_path, encoding="utf-8", xml_declaration=True)

    netting_path = input_dir / "netting.xml"
    netting_tree = ET.parse(netting_path)
    netting_set = netting_tree.getroot().find("./NettingSet[NettingSetId='CPTY_A']")
    if netting_set is None:
        raise ValueError("CPTY_A netting set was not found")
    if book == "collateral_mpor":
        _text(netting_set, "./ActiveCSAFlag", "true")
        _text(netting_set, "./CSADetails/ThresholdPay", "0")
        _text(netting_set, "./CSADetails/ThresholdReceive", "0")
        _text(netting_set, "./CSADetails/MarginPeriodOfRisk", "2W")
    netting_tree.write(netting_path, encoding="utf-8", xml_declaration=True)

    sim_path = input_dir / "simulation_lgm_fixed.xml"
    sim_tree = ET.parse(sim_path)
    params = sim_tree.getroot().find("./Parameters")
    if params is None:
        raise ValueError("simulation Parameters block was not found")
    _text(params, "./Samples", str(paths))
    _text(params, "./Seed", str(seed))
    _text(params, "./Grid", "121,2M")
    if book == "collateral_mpor":
        closeout = params.find("./CloseOutLag")
        if closeout is None:
            closeout = ET.SubElement(params, "CloseOutLag")
        closeout.text = "2W"
        mpor_mode = params.find("./MporMode")
        if mpor_mode is None:
            mpor_mode = ET.SubElement(params, "MporMode")
        mpor_mode.text = "StickyDate"
    sim_tree.write(sim_path, encoding="utf-8", xml_declaration=True)

    _build_sensitivity_config(input_dir / "sensitivity_regression.xml")
    sensitivity_market_path = input_dir / "xvasensimarket.xml"
    shutil.copy2(EXAMPLES / "XvaRisk" / "Input" / "xvasensimarket.xml", sensitivity_market_path)
    sensitivity_market = ET.parse(sensitivity_market_path)
    market = sensitivity_market.getroot().find("./Market")
    if market is not None:
        currencies = market.find("./Currencies")
        indices = market.find("./Indices")
        if currencies is not None:
            existing = {node.text for node in currencies.findall("./Currency")}
            for ccy in ("GBP", "CHF", "JPY"):
                if ccy not in existing:
                    ET.SubElement(currencies, "Currency").text = ccy
        if indices is not None:
            existing = {node.text for node in indices.findall("./Index")}
            for index in (
                "GBP-LIBOR-3M", "GBP-LIBOR-6M", "GBP-SONIA",
                "CHF-LIBOR-3M", "CHF-LIBOR-6M", "CHF-TOIS", "JPY-LIBOR-6M", "JPY-TONAR"
            ):
                if index not in existing:
                    ET.SubElement(indices, "Index").text = index
        swaption_currencies = market.find("./SwaptionVolatilities/Currencies")
        if swaption_currencies is not None:
            existing = {node.text for node in swaption_currencies.findall("./Currency")}
            for ccy in ("GBP", "CHF", "JPY"):
                if ccy not in existing:
                    ET.SubElement(swaption_currencies, "Currency").text = ccy
        swap_indices = market.find("./SwapIndices")
        if swap_indices is not None:
            for name, index in (
                ("GBP-CMS-1Y", "GBP-SONIA"), ("GBP-CMS-30Y", "GBP-SONIA"),
                ("CHF-CMS-1Y", "CHF-TOIS"), ("CHF-CMS-30Y", "CHF-TOIS"),
                ("JPY-CMS-1Y", "JPY-TONAR"), ("JPY-CMS-30Y", "JPY-TONAR"),
            ):
                if any(node.findtext("./Name") == name for node in swap_indices.findall("./SwapIndex")):
                    continue
                swap_index = ET.SubElement(swap_indices, "SwapIndex")
                ET.SubElement(swap_index, "Name").text = name
                ET.SubElement(swap_index, "DiscountingIndex").text = index
    sensitivity_market.write(sensitivity_market_path, encoding="utf-8", xml_declaration=True)

    ore_path = input_dir / "ore.xml"
    ore_tree = ET.parse(EXPOSURE_INPUT / "ore_measure_lgm_fixed.xml")
    ore_root = ore_tree.getroot()
    setup = ore_root.find("./Setup")
    if setup is None:
        raise ValueError("ORE Setup block was not found")
    _text(setup, "./Parameter[@name='outputPath']", "Output")
    _text(setup, "./Parameter[@name='portfolioFile']", "portfolio.xml")
    xva = ore_root.find("./Analytics/Analytic[@type='xva']")
    if xva is not None:
        _text(xva, "./Parameter[@name='dva']", "Y")
        _text(xva, "./Parameter[@name='fva']", "Y")
        _text(xva, "./Parameter[@name='exposureProfiles']", "Y")
        if book == "collateral_mpor":
            _text(xva, "./Parameter[@name='calculationType']", "NoLag")
    analytics = ore_root.find("./Analytics")
    if analytics is not None:
        sensitivity = ET.SubElement(analytics, "Analytic", {"type": "xvaSensitivity"})
        for name, value in (
            ("active", "Y"),
            ("marketConfigFile", "xvasensimarket.xml"),
            ("sensitivityConfigFile", "sensitivity_regression.xml"),
            ("outputSensitivityThreshold", "0.000001"),
            ("parSensitivity", "Y"),
            ("outputJacobi", "N"),
        ):
            parameter = ET.SubElement(sensitivity, "Parameter", {"name": name})
            parameter.text = value
    ore_tree.write(ore_path, encoding="utf-8", xml_declaration=True)
    return case_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ore-binary", type=Path, default=Path(os.environ.get("ORE_BINARY", ORE_DEFAULT)))
    parser.add_argument("--skip-ore", action="store_true", help="Only regenerate inputs; reuse existing ORE outputs if present.")
    parser.add_argument(
        "--books",
        nargs="+",
        choices=("one_swap", "offsetting_swaps", "swap_plus_fx_forward", "collateral_mpor"),
        default=("one_swap", "offsetting_swaps", "swap_plus_fx_forward", "collateral_mpor"),
    )
    args = parser.parse_args()
    if not args.skip_ore and not args.ore_binary.exists():
        raise FileNotFoundError(f"ORE binary not found: {args.ore_binary}")

    for book in args.books:
        case_root = _prepare_case(book, args.paths, args.seed)
        if not args.skip_ore:
            print(f"Running ORE for {book} ({args.paths} paths)", flush=True)
            subprocess.run(
                [str(args.ore_binary), "Input/ore.xml"],
                cwd=case_root,
                check=True,
                text=True,
                timeout=900,
            )
            output_dir = case_root / "Output"
            if not (output_dir / "xva.csv").exists() and not (output_dir / "XVA_xva_0.csv").exists():
                log_path = case_root / "Output" / "log.txt"
                error_lines = [
                    line for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                    if "category\": \"Error\"" in line or "Failed Analytic" in line
                ] if log_path.exists() else []
                raise RuntimeError("ORE exited without an XVA report: " + " | ".join(error_lines[-3:]))
            if not (output_dir / "xva_zero_sensitivity_cva.csv").exists():
                raise RuntimeError("ORE XVA sensitivity analytic did not produce xva_zero_sensitivity_cva.csv")
        print(f"Prepared {book}: {case_root}")


if __name__ == "__main__":
    main()
