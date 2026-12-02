"""Opt-in parity check for the real ORE-SWIG hybrid fallback path.

Run with ``PYTHONORE_RUN_SWIG_INTEGRATION=1`` in an environment where the ORE
executable and optional ORE-SWIG Python module are available (normally via
``ENGINE_REPO_ROOT`` and ``ORE_SWIG_ROOT``).
"""

from __future__ import annotations

import copy
import csv
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import pytest

from pythonore.io import XVALoader
from pythonore.mapping import map_snapshot
from pythonore.repo_paths import find_ore_bin
from pythonore.runtime import ORESwigAdapter, XVAEngine


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_real_hybrid_case(tmp_path: Path, *, cpty_a_hazard_shift: float = 0.0) -> Path:
    examples_root = tmp_path / "Examples"
    exposure_input = examples_root / "Exposure" / "Input"
    shutil.copytree(REPO_ROOT / "Examples" / "Input", examples_root / "Input")
    shutil.copytree(REPO_ROOT / "Examples" / "Exposure" / "Input", exposure_input)

    if cpty_a_hazard_shift:
        market_data = examples_root / "Input" / "market_20160205.txt"
        lines = market_data.read_text(encoding="utf-8").splitlines()
        bumped = 0
        for index, line in enumerate(lines):
            fields = line.split()
            if len(fields) == 3 and fields[1].startswith("HAZARD_RATE/RATE/CPTY_A/SR/USD/"):
                lines[index] = f"{fields[0]} {fields[1]} {float(fields[2]) + cpty_a_hazard_shift:.8f}"
                bumped += 1
        assert bumped > 0, "No CPTY_A hazard-rate quotes found to bump"
        market_data.write_text("\n".join(lines) + "\n", encoding="utf-8")

    portfolio = ET.parse(exposure_input / "portfolio_equity.xml")
    portfolio_root = portfolio.getroot()
    for trade in list(portfolio_root):
        if trade.get("id") != "EqCall_SP5":
            portfolio_root.remove(trade)

    swap_template = ET.parse(exposure_input / "portfolio_singleswap.xml").getroot()[0]
    for netting_set, trade_id in (
        ("CPTY_A", "IRS_HYBRID_A"),
        ("CPTY_B", "IRS_NATIVE_B"),
    ):
        swap = copy.deepcopy(swap_template)
        swap.set("id", trade_id)
        envelope = swap.find("./Envelope")
        assert envelope is not None
        envelope.find("./CounterParty").text = netting_set
        envelope.find("./NettingSetId").text = netting_set
        portfolio_root.append(swap)
    portfolio.write(exposure_input / "portfolio_hybrid.xml", encoding="utf-8", xml_declaration=True)

    ore = ET.parse(exposure_input / "ore_equity.xml")
    for parameter in ore.findall("./Setup/Parameter"):
        if parameter.get("name") == "portfolioFile":
            parameter.text = "portfolio_hybrid.xml"
        elif parameter.get("name") == "outputPath":
            parameter.text = "Output/hybrid_full"
    ore.write(exposure_input / "ore_hybrid.xml", encoding="utf-8", xml_declaration=True)

    simulation = ET.parse(exposure_input / "simulation.xml")
    simulation.find("./Parameters/Grid").text = "9,3M"
    simulation.find("./Parameters/Samples").text = "64"
    simulation.write(exposure_input / "simulation.xml", encoding="utf-8", xml_declaration=True)
    return exposure_input


def _netting_summary(result, netting_set: str) -> dict[str, object]:
    rows = result.reports.get("xva", [])
    matches = [
        row
        for row in rows
        if not str(row.get("TradeId", "")).strip()
        and str(row.get("NettingSetId", "")).strip() == netting_set
    ]
    assert len(matches) == 1, f"Expected one XVA summary row for {netting_set}; got {matches!r}"
    return matches[0]


def _cli_netting_summary(output_dir: Path, netting_set: str) -> dict[str, str]:
    with (output_dir / "xva.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    matches = [
        row
        for row in rows
        if not row.get("#TradeId", row.get("TradeId", "")).strip()
        and row.get("NettingSetId", "").strip() == netting_set
    ]
    assert len(matches) == 1, f"Expected one CLI XVA summary row for {netting_set}; got {matches!r}"
    return matches[0]


def _run_ore_cli(ore_bin: Path, input_dir: Path) -> Path:
    exposure_dir = input_dir.parent
    cli = subprocess.run(
        [str(ore_bin), "Input/ore_hybrid.xml"],
        cwd=exposure_dir,
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 0, f"ORE CLI failed.\nstdout:\n{cli.stdout}\nstderr:\n{cli.stderr}"
    return exposure_dir / "Output" / "hybrid_full"


@pytest.mark.skipif(
    os.getenv("PYTHONORE_RUN_SWIG_INTEGRATION") != "1",
    reason="set PYTHONORE_RUN_SWIG_INTEGRATION=1 to run the ORE-SWIG integration check",
)
def test_hybrid_fallback_matches_full_ore_for_the_whole_netting_set(tmp_path):
    ore_bin = find_ore_bin()
    if ore_bin is None:
        pytest.skip("ORE executable is unavailable")
    try:
        swig = ORESwigAdapter()
    except Exception as exc:
        pytest.skip(f"ORE-SWIG is unavailable: {exc}")

    input_dir = _make_real_hybrid_case(tmp_path / "base")
    snapshot = XVALoader.from_files(str(input_dir), ore_file="ore_hybrid.xml")
    mapped = map_snapshot(snapshot)
    assert "<CloseOutLag>" not in snapshot.config.xml_buffers["simulation.xml"]
    assert "<CloseOutLag>0W</CloseOutLag>" in mapped.xml_buffers["simulation.xml"]

    cli_output = _run_ore_cli(ore_bin, input_dir)

    # Full CLI and full ORE-SWIG runs use the same authored ORE simulation
    # config. Python's injected 0W MPOR must not change ORE's close-out grid.
    full_ore = swig.run(snapshot, mapped=mapped, run_id="hybrid-netting-full-ore")
    hybrid = XVAEngine.python_lgm_default(fallback_to_swig=True).create_session(snapshot).run(
        return_cubes=False
    )

    cli_a = _cli_netting_summary(cli_output, "CPTY_A")
    full_a = _netting_summary(full_ore, "CPTY_A")
    hybrid_a = _netting_summary(hybrid, "CPTY_A")
    assert full_a["CVA"] == pytest.approx(float(cli_a["CVA"]), abs=0.01)
    assert full_a["BaselEPE"] == pytest.approx(float(cli_a["BaselEPE"]), abs=0.01)
    assert hybrid_a["CVA"] == pytest.approx(full_a["CVA"], rel=1.0e-12, abs=1.0e-8)
    assert hybrid_a["BaselEPE"] == pytest.approx(full_a["BaselEPE"], rel=1.0e-12, abs=1.0e-8)
    assert hybrid.exposure_by_netting_set["CPTY_A"] == pytest.approx(
        full_ore.exposure_by_netting_set["CPTY_A"], rel=1.0e-12, abs=1.0e-8
    )

    with (cli_output / "exposure_nettingset_CPTY_A.csv").open(newline="", encoding="utf-8") as handle:
        cli_profile = list(csv.DictReader(handle))
    swig_profile = full_ore.reports["exposure_nettingset_CPTY_A"]
    assert len(swig_profile) == len(cli_profile)
    for swig_row, cli_row in zip(swig_profile, cli_profile):
        assert swig_row["Time"] == pytest.approx(float(cli_row["Time"]), abs=1.0e-6)
        for column in ("EPE", "ENE", "BaselEE", "TimeWeightedBaselEPE"):
            assert swig_row[column] == pytest.approx(float(cli_row[column]), abs=0.01)

    # A parallel +1 bp hazard bump checks that the SWIG fallback preserves
    # ORE's CVA sensitivity as well as its base value.
    hazard_up_input = _make_real_hybrid_case(tmp_path / "hazard_up", cpty_a_hazard_shift=1.0e-4)
    hazard_up_snapshot = XVALoader.from_files(str(hazard_up_input), ore_file="ore_hybrid.xml")
    hazard_up_cli_output = _run_ore_cli(ore_bin, hazard_up_input)
    hazard_up_hybrid = XVAEngine.python_lgm_default(fallback_to_swig=True).create_session(
        hazard_up_snapshot
    ).run(return_cubes=False)
    cli_hazard_sensi = float(_cli_netting_summary(hazard_up_cli_output, "CPTY_A")["CVA"]) - float(
        cli_a["CVA"]
    )
    hybrid_hazard_sensi = _netting_summary(hazard_up_hybrid, "CPTY_A")["CVA"] - hybrid_a["CVA"]
    assert cli_hazard_sensi > 0.0
    assert hybrid_hazard_sensi == pytest.approx(cli_hazard_sensi, abs=0.02)

    coverage = hybrid.metadata["coverage"]
    assert coverage["python_trades"] == 1
    assert coverage["fallback_trades"] == 2
    assert set(coverage["requires_swig"]) == {
        "EqCall_SP5:EquityOption",
        "IRS_HYBRID_A:Swap",
    }
    assert set(hybrid.exposure_by_netting_set) == {"CPTY_A", "CPTY_B"}
    assert hybrid.metadata["fallback_adapter"] == "ore-swig"
