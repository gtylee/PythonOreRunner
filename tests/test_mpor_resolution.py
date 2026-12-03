from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from pythonore.domain.dataclasses import MporConfig
from pythonore.io.loader import XVALoader
from pythonore.mapping.mapper import _resolve_mpor_config


REPO_ROOT = Path(__file__).resolve().parents[1]


def _exposure_snapshot():
    return XVALoader.from_files(
        str(REPO_ROOT / "Examples" / "ExposureWithCollateral" / "Input"),
        ore_file="ore.xml",
    )


def test_inactive_csa_does_not_apply_netting_set_mpor():
    snapshot = _exposure_snapshot()

    assert not snapshot.netting.netting_sets["CPTY_A"].active_csa
    assert snapshot.netting.netting_sets["CPTY_A"].margin_period_of_risk == "2W"
    assert snapshot.config.mpor == MporConfig()
    assert _resolve_mpor_config(snapshot, dict(snapshot.config.xml_buffers)) == MporConfig()


def test_active_csa_uses_netting_set_mpor_when_simulation_has_no_closeout_lag():
    snapshot = _exposure_snapshot()
    netting_sets = dict(snapshot.netting.netting_sets)
    netting_sets["CPTY_A"] = replace(netting_sets["CPTY_A"], active_csa=True)
    snapshot = replace(
        snapshot,
        netting=replace(snapshot.netting, netting_sets=netting_sets),
        config=replace(snapshot.config, mpor=MporConfig()),
    )

    mpor = _resolve_mpor_config(snapshot, dict(snapshot.config.xml_buffers))

    assert mpor.enabled
    assert mpor.closeout_lag_period == "2W"
    assert mpor.source == "netting:CPTY_A"


def test_simulation_closeout_lag_applies_even_if_csa_is_inactive():
    snapshot = _exposure_snapshot()
    buffers = dict(snapshot.config.xml_buffers)
    buffers["simulation.xml"] = buffers["simulation.xml"].replace(
        "<Parameters>", "<Parameters><CloseOutLag>1M</CloseOutLag>", 1
    )
    snapshot = replace(snapshot, config=replace(snapshot.config, xml_buffers=buffers, mpor=MporConfig()))

    mpor = _resolve_mpor_config(snapshot, buffers)

    assert mpor.enabled
    assert mpor.closeout_lag_period == "1M"
    assert mpor.source == "simulation.xml"
