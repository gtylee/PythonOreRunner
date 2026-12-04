"""ore_snapshot.py — Single-entry-point loader for all ORE inputs needed by the Python LGM.

Reads the ORE XML input chain starting from a single ore.xml file. The
`Setup/portfolioFile` entry in ore.xml resolves the trade portfolio from
portfolio.xml, and the loader then resolves every path, curve-column name,
LGM parameter set, swap leg, and ORE output automatically.  No manual flags
required.

Usage
-----
    from pythonore.io.ore_snapshot import OreSnapshot, load_from_ore_xml

    snap = load_from_ore_xml("/path/to/ore_measure_lgm.xml")
    model = snap.build_model()
    x = simulate_lgm_measure(model, snap.exposure_times, n_paths=5000, rng=np.random.default_rng(42))

XML chain resolved automatically
---------------------------------
  ore.xml
    Setup/asofDate               → snap.asof_date
    Setup/outputPath             → resolves all output CSVs
    Setup/portfolioFile          → portfolio.xml
    Setup/marketConfigFile       → todaysmarket.xml
    Setup/marketDataFile         → market_data.txt
    Markets/simulation           → sim_config_id  (e.g. "libor")
    Analytics/simulation/
      simulationConfigFile       → simulation.xml

  simulation.xml
    DomesticCcy                  → snap.domestic_ccy
    Measure                      → snap.measure
    Seed / Samples               → snap.seed / snap.n_samples
    CrossAssetModel/LGM          → initial (pre-calibration) LGMParams
    Market/YieldCurves/Tenors    → snap.node_tenors (for interpolation)

  todaysmarket.xml
    Configuration[sim_config_id]
      /DiscountingCurvesId       → disc_curves_id
    DiscountingCurves[disc_curves_id]
      /DiscountingCurve[ccy]     → curve_handle   (e.g. "Yield/EUR/EUR6M")
    YieldCurves / IndexFwdCurves
      with text == curve_handle  → snap.discount_column (e.g. "EUR-EURIBOR-6M")

  portfolio.xml
    Trade[trade_id]
      /FloatingLegData/Index     → snap.forward_column
      /Envelope/CounterParty     → snap.counterparty
      /Envelope/NettingSetId     → snap.netting_set_id

  <outputPath>/
    calibration.xml   (if present) → calibrated LGMParams (preferred over simulation.xml)
    todaysmarketcalibration.csv    → supplemental market calibration rows
    curves.csv        → snap.p0_disc, snap.p0_fwd
    exposure_trade_<id>.csv        → snap.exposure_times, ore_epe, ore_ene
    xva.csv                        → snap.ore_cva
    npv.csv                        → snap.ore_t0_npv
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import shutil
import subprocess
import tempfile
import threading
from calendar import monthrange
from collections import defaultdict
from datetime import date, datetime, timedelta
from functools import lru_cache
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
try:
    import QuantLib as ql
except ImportError:  # pragma: no cover - optional at runtime
    ql = None

from pythonore.compute.lgm import LGM1F, LGMParams
from pythonore.compute.lgm_calibration import (
    CurrencyLgmConfig,
    LgmCalibrationError,
    LgmMarketInputs,
    calibrate_lgm_currency,
)
from pythonore.compute.rate_futures import (
    RateFutureModelParams,
    build_rate_future_quote,
    future_forward_rate,
    future_to_fra_rate,
    year_fraction_365,
)
from pythonore.compute.irs_xva_utils import (
    apply_parallel_float_spread_shift_to_match_npv,
    build_discount_curve_from_discount_pairs,
    _normalize_curve_name,
    calibrate_float_spreads_from_coupon,
    load_ore_default_curve_inputs,
    load_ore_discount_pairs_by_columns,
    load_ore_discount_pairs_from_curves,
    load_ore_exposure_profile,
    load_simulation_yield_tenors,
    load_swap_legs_from_portfolio,
    parse_lgm_params_from_calibration_xml,
    parse_lgm_params_from_simulation_xml,
    survival_probability_from_hazard,
)
from pythonore.repo_paths import default_ore_bin

REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = REPO_ROOT
LGMParamSource = str
_RUNTIME_LGM_CALIBRATION_CACHE: dict[tuple[str, ...], dict[str, object]] = {}
_RUNTIME_LGM_CALIBRATION_LOCK = threading.Lock()
_PORTFOLIO_TRADE_LOOKUP_CACHE: dict[int, tuple[ET.Element, Dict[str, ET.Element]]] = {}
_CONVENTIONS_SWAP_INDEX_TENOR_CACHE: dict[str, Dict[str, str]] = {}
_CONVENTIONS_SWAP_INDEX_SPEC_CACHE: dict[str, Dict[str, Dict[str, str]]] = {}


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class OreSnapshot:
    """Structured container for every ORE input the Python LGM needs.

    Created by :func:`load_from_ore_xml`.  Treat as read-only.
    All file-path fields are absolute strings for auditability.
    """

    # --- Provenance ---------------------------------------------------------
    ore_xml_path: str           # absolute path of the ore.xml that was loaded
    asof_date: str              # ISO date string, e.g. "2016-02-05"

    # --- LGM parameters -----------------------------------------------------
    lgm_params: LGMParams       # ready-to-use, possibly from calibration.xml
    alpha_source: str           # "calibration" | "simulation"

    # --- Simulation config --------------------------------------------------
    measure: str                # "LGM" or "BA"
    seed: int
    n_samples: int              # number of ORE simulation paths
    domestic_ccy: str           # e.g. "EUR"
    node_tenors: np.ndarray     # yield-curve node tenors (years) for interp
    model_day_counter: str      # ORE model / curve day counter, e.g. "A365F"
    report_day_counter: str     # ORE exposure report day counter, always ActualActual(ISDA)

    # --- Trade / portfolio --------------------------------------------------
    trade_id: str
    trade_type: str
    counterparty: str
    netting_set_id: str
    legs: Dict                  # output of load_swap_legs_from_portfolio +
    #                              node_tenors injected + float spreads calibrated

    # --- Curve columns & raw data -------------------------------------------
    discount_column: str        # curves.csv column for discounting
    forward_column: str         # curves.csv column for forwarding (float index)
    xva_discount_column: str    # base-currency discount curve under XVA/simulation config
    curve_times_disc: np.ndarray
    curve_dfs_disc: np.ndarray
    curve_times_fwd: np.ndarray
    curve_dfs_fwd: np.ndarray
    curve_times_xva_disc: np.ndarray
    curve_dfs_xva_disc: np.ndarray

    # Callable discount-factor functions (built from the raw arrays above)
    p0_disc: object = dataclasses.field(repr=False)   # Callable[[float], float]
    p0_fwd: object = dataclasses.field(repr=False)    # Callable[[float], float]
    p0_xva_disc: object = dataclasses.field(repr=False)

    # --- ORE output: exposure profile ---------------------------------------
    exposure_times: np.ndarray
    exposure_dates: np.ndarray  # string dates matching exposure_times
    exposure_model_times: np.ndarray
    ore_epe: np.ndarray
    ore_ene: np.ndarray

    # --- ORE output: t0 NPV and XVA ------------------------------------------
    ore_t0_npv: float
    ore_cva: float

    # --- Credit inputs -------------------------------------------------------
    recovery: float
    hazard_times: np.ndarray
    hazard_rates: np.ndarray

    # --- ORE output: DVA / FVA (from xva.csv when present) -------------------
    ore_dva: float = 0.0
    ore_fba: float = 0.0
    ore_fca: float = 0.0
    ore_maturity_date: str = ""
    ore_maturity_time: float = 0.0
    ore_basel_epe: float = 0.0
    ore_basel_eepe: float = 0.0

    # --- Optional funding curves for ORE-style FBA / FCA --------------------
    borrowing_curve_column: Optional[str] = None
    lending_curve_column: Optional[str] = None
    curve_times_borrow: Optional[np.ndarray] = None
    curve_dfs_borrow: Optional[np.ndarray] = None
    curve_times_lend: Optional[np.ndarray] = None
    curve_dfs_lend: Optional[np.ndarray] = None
    p0_borrow: Optional[object] = dataclasses.field(default=None, repr=False)
    p0_lend: Optional[object] = dataclasses.field(default=None, repr=False)
    trade_float_index2: str = ""

    # --- Own (bank) credit for DVA — from market when dvaName is in ore.xml ---
    own_hazard_times: Optional[np.ndarray] = None
    own_hazard_rates: Optional[np.ndarray] = None
    own_recovery: Optional[float] = None

    # --- Provenance / parity audit ------------------------------------------
    leg_source: str = "portfolio"
    requested_xva_metrics: tuple[str, ...] = ()
    own_name: Optional[str] = None
    portfolio_xml_path: Optional[str] = None
    todaysmarket_xml_path: Optional[str] = None
    market_data_path: Optional[str] = None
    simulation_xml_path: Optional[str] = None
    calibration_xml_path: Optional[str] = None
    curves_csv_path: Optional[str] = None
    exposure_csv_path: Optional[str] = None
    xva_csv_path: Optional[str] = None
    npv_csv_path: Optional[str] = None
    flows_csv_path: Optional[str] = None

    # -------------------------------------------------------------------------
    # Convenience methods
    # -------------------------------------------------------------------------

    def build_model(self, alpha_scale: float = 1.0) -> LGM1F:
        """Construct and return a fresh :class:`LGM1F` from the snapshot parameters.

        Parameters
        ----------
        alpha_scale:
            Multiplicative scale applied to all ``alpha_values`` before building
            the model.  Use 1.0 (default) for the raw calibrated parameters.
        """
        if alpha_scale == 1.0:
            return LGM1F(self.lgm_params)
        params = dataclasses.replace(
            self.lgm_params,
            alpha_values=tuple(v * alpha_scale for v in self.lgm_params.alpha_values),
        )
        return LGM1F(params)

    def survival_probability(self, times: np.ndarray) -> np.ndarray:
        """Piecewise-flat hazard survival probabilities at the requested times."""
        return survival_probability_from_hazard(
            times, self.hazard_times, self.hazard_rates
        )

    def discount_factors(self, times: np.ndarray) -> np.ndarray:
        """Convenience wrapper: vectorised P^d(0, t) on the discount curve."""
        return np.asarray([self.p0_disc(float(t)) for t in times], dtype=float)

    def model_time_from_date(self, d: str | date) -> float:
        return _year_fraction_from_day_counter(self.asof_date, d, self.model_day_counter)

    def report_time_from_date(self, d: str | date) -> float:
        return _year_fraction_from_day_counter(self.asof_date, d, self.report_day_counter)

    def to_dict(self) -> Dict[str, object]:
        """JSON-friendly representation of the snapshot.

        Callable curve handles are intentionally omitted because they cannot be
        serialized meaningfully and are reconstructed from the raw curve arrays.
        """

        def _convert(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if dataclasses.is_dataclass(value):
                return {
                    field.name: _convert(getattr(value, field.name))
                    for field in dataclasses.fields(value)
                }
            if isinstance(value, dict):
                return {str(k): _convert(v) for k, v in value.items()}
            if isinstance(value, tuple):
                return [_convert(v) for v in value]
            if isinstance(value, list):
                return [_convert(v) for v in value]
            if isinstance(value, (np.floating, np.integer)):
                return value.item()
            return value

        excluded = {
            "p0_disc",
            "p0_fwd",
            "p0_xva_disc",
            "p0_borrow",
            "p0_lend",
        }
        return {
            field.name: _convert(getattr(self, field.name))
            for field in dataclasses.fields(self)
            if field.name not in excluded
        }

    def parity_completeness_report(self) -> Dict[str, object]:
        """Return a structured audit of parity-critical snapshot inputs.

        The report is intentionally explicit about what is present, what is
        missing, and which XVA components are reasonably comparable from this
        snapshot.
        """
        requested = tuple(self.requested_xva_metrics)
        file_paths = {
            "ore_xml": self.ore_xml_path,
            "portfolio_xml": self.portfolio_xml_path,
            "todaysmarket_xml": self.todaysmarket_xml_path,
            "market_data": self.market_data_path,
            "simulation_xml": self.simulation_xml_path,
            "calibration_xml": self.calibration_xml_path,
            "curves_csv": self.curves_csv_path,
            "exposure_csv": self.exposure_csv_path,
            "xva_csv": self.xva_csv_path,
            "npv_csv": self.npv_csv_path,
            "flows_csv": self.flows_csv_path,
        }
        files_present = {
            key: (bool(path) and Path(str(path)).exists())
            for key, path in file_paths.items()
        }
        is_swap_trade = str(self.trade_type).strip().upper() == "SWAP"
        schedule_ok = bool(self.legs) if not is_swap_trade else bool(
            self.legs and (
                np.size(self.legs.get("fixed_pay_time", []))
                or np.size(self.legs.get("float_pay_time", []))
            )
        )
        trade_ok = bool(self.trade_id and self.trade_type and schedule_ok)
        curve_ok = bool(
            self.discount_column
            and self.forward_column
            and self.curve_times_disc.size > 0
            and self.curve_times_fwd.size > 0
            and len(self.curve_times_disc) == len(self.curve_dfs_disc)
            and len(self.curve_times_fwd) == len(self.curve_dfs_fwd)
        )
        cpty_credit_ok = bool(
            self.hazard_times.size > 0
            and self.hazard_rates.size > 0
            and self.recovery is not None
        )
        own_credit_ok = bool(
            self.own_hazard_times is not None
            and self.own_hazard_rates is not None
            and np.size(self.own_hazard_times) > 0
            and np.size(self.own_hazard_rates) > 0
            and self.own_recovery is not None
        )
        funding_ok = bool(
            self.borrowing_curve_column
            and self.lending_curve_column
            and self.curve_times_borrow is not None
            and self.curve_dfs_borrow is not None
            and self.curve_times_lend is not None
            and self.curve_dfs_lend is not None
        )
        exposure_ok = bool(
            self.exposure_times.size > 1
            and np.all(np.diff(self.exposure_times) > 0.0)
            and len(self.exposure_times) == len(self.exposure_dates) == len(self.exposure_model_times)
        )
        needs_counterparty_credit = bool(
            "CVA" in requested
            or "DVA" in requested
            or abs(float(self.ore_cva)) > 1.0e-12
            or abs(float(self.ore_dva)) > 1.0e-12
        )
        needs_own_credit = bool("DVA" in requested or abs(float(self.ore_dva)) > 1.0e-12)
        needs_funding = bool("FVA" in requested or abs(float(self.ore_fba)) > 1.0e-12 or abs(float(self.ore_fca)) > 1.0e-12)
        needs_exposure = bool(requested or self.exposure_times.size > 0 or self.ore_epe.size > 0 or self.ore_ene.size > 0)
        issues: list[str] = []
        if not trade_ok:
            issues.append("trade/schedule inputs are incomplete")
        if is_swap_trade and self.leg_source != "flows":
            issues.append("legs are not sourced from flows.csv; portfolio-derived schedules may still differ from ORE cashflow signs")
        if not curve_ok:
            issues.append("discount/forward curve extraction is incomplete")
        if needs_counterparty_credit and not cpty_credit_ok:
            issues.append("counterparty hazard/recovery inputs are incomplete")
        if needs_own_credit and not own_credit_ok:
            issues.append("own-name hazard/recovery inputs are incomplete for DVA parity")
        if needs_funding and not funding_ok:
            issues.append("borrowing/lending curve inputs are incomplete for FVA parity")
        if needs_exposure and not exposure_ok:
            issues.append("exposure grid is incomplete or inconsistent")

        comparable_metrics = {
            "NPV": trade_ok and curve_ok and bool(self.npv_csv_path),
            "CVA": trade_ok and curve_ok and cpty_credit_ok and exposure_ok,
            "DVA": trade_ok and curve_ok and cpty_credit_ok and own_credit_ok and exposure_ok,
            "FVA": trade_ok and curve_ok and funding_ok and exposure_ok,
            "MVA": trade_ok and curve_ok and exposure_ok and ("MVA" in requested or False),
        }
        required_metrics = list(requested) if requested else ["NPV"]

        return {
            "summary": {
                "trade_id": self.trade_id,
                "trade_type": self.trade_type,
                "counterparty": self.counterparty,
                "netting_set_id": self.netting_set_id,
                "leg_source": self.leg_source,
                "requested_xva_metrics": list(requested),
                "own_name": self.own_name,
            },
            "conventions": {
                "measure": self.measure,
                "model_day_counter": self.model_day_counter,
                "report_day_counter": self.report_day_counter,
                "seed": self.seed,
                "samples": self.n_samples,
            },
            "trade_setup": {
                "complete": trade_ok,
                "trade_type": self.trade_type,
                "fixed_leg_count": int(np.size(self.legs.get("fixed_pay_time", []))) if self.legs else 0,
                "float_leg_count": int(np.size(self.legs.get("float_pay_time", []))) if self.legs else 0,
            },
            "curve_setup": {
                "complete": curve_ok,
                "discount_column": self.discount_column,
                "forward_column": self.forward_column,
                "xva_discount_column": self.xva_discount_column,
                "borrowing_curve_column": self.borrowing_curve_column,
                "lending_curve_column": self.lending_curve_column,
                "discount_points": int(self.curve_times_disc.size),
                "forward_points": int(self.curve_times_fwd.size),
            },
            "credit_setup": {
                "counterparty_credit_complete": cpty_credit_ok,
                "own_credit_complete": own_credit_ok,
                "counterparty_hazard_points": int(self.hazard_times.size),
                "own_hazard_points": int(np.size(self.own_hazard_times)) if self.own_hazard_times is not None else 0,
                "counterparty_recovery": float(self.recovery),
                "own_recovery": None if self.own_recovery is None else float(self.own_recovery),
            },
            "funding_setup": {
                "complete": funding_ok,
                "ore_fba": float(self.ore_fba),
                "ore_fca": float(self.ore_fca),
            },
            "exposure_setup": {
                "complete": exposure_ok,
                "exposure_points": int(self.exposure_times.size),
                "ore_epe_points": int(self.ore_epe.size),
                "ore_ene_points": int(self.ore_ene.size),
            },
            "comparability": comparable_metrics,
            "files": {
                key: {"path": path, "exists": files_present[key]}
                for key, path in file_paths.items()
            },
            "issues": issues,
            "parity_ready": bool(all(comparable_metrics.get(metric, False) for metric in required_metrics) and not issues),
        }

    def parity_completeness_dataframe(self):
        import pandas as pd

        report = self.parity_completeness_report()
        rows = []
        for section in ("trade_setup", "curve_setup", "credit_setup", "funding_setup", "exposure_setup", "comparability"):
            payload = report.get(section, {})
            for key, value in payload.items():
                rows.append({"section": section, "field": key, "value": value})
        return pd.DataFrame(rows)

    def __repr__(self) -> str:  # keep repr readable even with large arrays
        return (
            f"OreSnapshot("
            f"asof_date={self.asof_date!r}, "
            f"trade_id={self.trade_id!r}, "
            f"trade_type={self.trade_type!r}, "
            f"alpha_source={self.alpha_source!r}, "
            f"measure={self.measure!r}, "
            f"model_day_counter={self.model_day_counter!r}, "
            f"discount_column={self.discount_column!r}, "
            f"forward_column={self.forward_column!r}, "
            f"n_exposure_pts={self.exposure_times.size}, "
            f"ore_cva={self.ore_cva:,.2f}, "
            f"recovery={self.recovery:.2%})"
        )


# ---------------------------------------------------------------------------
# Per-currency discount-factor extraction API
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class CurveDFPayload:
    """Programmatic payload for one currency discount curve."""

    ccy: str
    curve_id: str
    source_column: str
    asof_date: str
    day_counter: str
    times: np.ndarray
    dfs: np.ndarray
    calendar_dates: tuple[str, ...]

    def to_dict(self) -> Dict[str, object]:
        """JSON-friendly representation."""
        return {
            "curve_id": self.curve_id,
            "source_column": self.source_column,
            "asof_date": self.asof_date,
            "day_counter": self.day_counter,
            "times": [float(x) for x in self.times],
            "dfs": [float(x) for x in self.dfs],
            "calendar_dates": list(self.calendar_dates),
        }


_TODAYSMARKET_OBJECT_META: tuple[tuple[str, str, str], ...] = (
    ("YieldCurvesId", "YieldCurves", "YieldCurve"),
    ("DiscountingCurvesId", "DiscountingCurves", "DiscountingCurve"),
    ("IndexForwardingCurvesId", "IndexForwardingCurves", "Index"),
    ("SwapIndexCurvesId", "SwapIndexCurves", "SwapIndex"),
    ("ZeroInflationIndexCurvesId", "ZeroInflationIndexCurves", "ZeroInflationIndexCurve"),
    ("YYInflationIndexCurvesId", "YYInflationIndexCurves", "YYInflationIndexCurve"),
    ("FxSpotsId", "FxSpots", "FxSpot"),
    ("FxVolatilitiesId", "FxVolatilities", "FxVolatility"),
    ("SwaptionVolatilitiesId", "SwaptionVolatilities", "SwaptionVolatility"),
    ("YieldVolatilitiesId", "YieldVolatilities", "YieldVolatility"),
    ("CapFloorVolatilitiesId", "CapFloorVolatilities", "CapFloorVolatility"),
    ("CDSVolatilitiesId", "CDSVolatilities", "CDSVolatility"),
    ("DefaultCurvesId", "DefaultCurves", "DefaultCurve"),
    ("YYInflationCapFloorVolatilitiesId", "YYInflationCapFloorVolatilities", "YYInflationCapFloorVolatility"),
    ("ZeroInflationCapFloorVolatilitiesId", "ZeroInflationCapFloorVolatilities", "ZeroInflationCapFloorVolatility"),
    ("EquityCurvesId", "EquityCurves", "EquityCurve"),
    ("EquityVolatilitiesId", "EquityVolatilities", "EquityVolatility"),
    ("SecuritiesId", "Securities", "Security"),
    ("BaseCorrelationsId", "BaseCorrelations", "BaseCorrelation"),
    ("CommodityCurvesId", "CommodityCurves", "CommodityCurve"),
    ("CommodityVolatilitiesId", "CommodityVolatilities", "CommodityVolatility"),
    ("CorrelationsId", "Correlations", "Correlation"),
)


def _legacy_todaysmarket_section_ids(tm_root: ET.Element) -> set[str]:
    ids: set[str] = set()
    for _, section_tag, _ in _TODAYSMARKET_OBJECT_META:
        for section in tm_root.findall(f"./{section_tag}"):
            section_id = (section.attrib.get("id", "") or "").strip()
            if section_id:
                ids.add(section_id)
    return ids


def _resolve_todaysmarket_section_id(
    tm_root: ET.Element,
    config_id: str,
    config_child: str,
    section_tag: str,
) -> str:
    cfg = tm_root.find(f"./Configuration[@id='{config_id}']")
    if cfg is not None:
        return (cfg.findtext(f"./{config_child}") or "").strip()
    legacy_section = tm_root.find(f"./{section_tag}[@id='{config_id}']")
    if legacy_section is not None:
        return config_id
    return ""

_SPEC_PREFIX_TO_CURVECONFIG_TAGS: dict[str, tuple[str, ...]] = {
    "Yield": ("YieldCurves",),
    "FX": (),
    "FXVolatility": ("FXVolatilities",),
    "SwaptionVolatility": ("SwaptionVolatilities",),
    "YieldVolatility": ("YieldVolatilities",),
    "CapFloorVolatility": ("CapFloorVolatilities",),
    "CDSVolatility": ("CDSVolatilities",),
    "Default": ("DefaultCurves",),
    "Inflation": ("InflationCurves",),
    "InflationCapFloorVolatility": ("InflationCapFloorVolatilities",),
    "Equity": ("EquityCurves",),
    "EquityVolatility": ("EquityVolatilities",),
    "Security": ("Securities",),
    "BaseCorrelation": ("BaseCorrelations",),
    "Commodity": ("CommodityCurves",),
    "CommodityVolatility": ("CommodityVolatilities",),
    "Correlation": ("Correlations",),
}

_FX_DOMINANCE_ORDER: tuple[str, ...] = (
    "XAU", "XAG", "XPT", "XPD",
    "EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "ZAR",
    "MYR", "SGD",
    "DKK", "NOK", "SEK",
    "HKD", "THB", "TWD", "MXN",
    "CNY", "CNH",
    "JPY",
    "IDR", "KRW",
)


def _resolve_ore_path(raw_path: str | Path, base: Path) -> Path:
    raw = Path(str(raw_path).strip())
    if raw.is_absolute():
        return raw.resolve()
    candidates = [
        (base / raw),
        (REPO_ROOT / raw),
        raw,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (base / raw).resolve()


def _resolve_optional_ore_path(raw_path: str | Path | None, base: Path) -> Optional[Path]:
    raw_text = "" if raw_path is None else str(raw_path).strip()
    if not raw_text:
        return None
    return _resolve_ore_path(raw_text, base)


def _resolve_output_ore_path(raw_path: str | Path, run_dir: Path) -> Path:
    raw = Path(str(raw_path).strip())
    if raw.is_absolute():
        return raw.resolve()
    return (run_dir / raw).resolve()


def _resolve_case_dirs(ore_xml_path: str | Path) -> tuple[Path, Path, Path]:
    ore_xml = Path(ore_xml_path).resolve()
    base = ore_xml.parent
    ore_root = ET.parse(ore_xml).getroot()
    setup_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Setup/Parameter")
    }
    run_dir = base.parent
    input_dir = _resolve_ore_path(setup_params.get("inputPath", base.name or "Input"), run_dir)
    return ore_xml, run_dir, input_dir


@lru_cache(maxsize=512)
def _parse_ore_setup_context(ore_xml_path: str) -> dict[str, object]:
    ore_path, run_dir, input_dir = _resolve_case_dirs(ore_xml_path)
    ore_root = ET.parse(ore_path).getroot()
    setup_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Setup/Parameter")
    }
    sim_param = ""
    sim_analytic = ore_root.find("./Analytics/Analytic[@type='simulation']")
    if sim_analytic is not None:
        for node in sim_analytic.findall("./Parameter"):
            if node.attrib.get("name", "") == "simulationConfigFile":
                sim_param = (node.text or "").strip()
                break
    simulation_xml = _resolve_ore_path(sim_param or "simulation.xml", input_dir)
    sim_root = ET.parse(simulation_xml).getroot()
    domestic_ccy = (
        sim_root.findtext("./DomesticCcy")
        or sim_root.findtext("./CrossAssetModel/DomesticCcy")
        or "EUR"
    ).strip()
    return {
        "ore_xml": ore_path,
        "input_dir": input_dir,
        "output_dir": _resolve_output_ore_path(setup_params.get("outputPath", "Output"), run_dir),
        "simulation_xml": simulation_xml,
        "market_data": _resolve_ore_path(setup_params.get("marketDataFile", ""), input_dir),
        "curve_config": _resolve_ore_path(setup_params.get("curveConfigFile", ""), input_dir),
        "conventions": _resolve_ore_path(setup_params.get("conventionsFile", ""), input_dir),
        "todaysmarket": _resolve_ore_path(
            setup_params.get("marketConfigFile", "../../Input/todaysmarket.xml"),
            input_dir,
        ),
        "domestic_ccy": domestic_ccy,
    }


@lru_cache(maxsize=512)
def _simulation_lgm_signature(simulation_xml: str, domestic_ccy: str) -> tuple[str, ...]:
    root = ET.parse(simulation_xml).getroot()
    models = root.find("./CrossAssetModel/InterestRateModels")
    if models is None:
        raise ValueError(f"simulation xml missing InterestRateModels: {simulation_xml}")
    node = models.find(f"./LGM[@ccy='{domestic_ccy}']")
    if node is None:
        node = models.find("./LGM[@ccy='default']")
    if node is None:
        raise ValueError(f"simulation xml missing LGM node for {domestic_ccy}: {simulation_xml}")

    def _txt(path: str) -> str:
        return (node.findtext(path) or "").strip()

    return (
        _txt("./CalibrationType"),
        _txt("./Volatility/Calibrate").upper(),
        _txt("./Volatility/VolatilityType"),
        _txt("./Volatility/ParamType"),
        _txt("./Volatility/TimeGrid"),
        _txt("./Volatility/InitialValue"),
        _txt("./Reversion/Calibrate").upper(),
        _txt("./Reversion/ReversionType"),
        _txt("./Reversion/ParamType"),
        _txt("./Reversion/TimeGrid"),
        _txt("./Reversion/InitialValue"),
        _txt("./CalibrationSwaptions/Expiries"),
        _txt("./CalibrationSwaptions/Terms"),
        _txt("./CalibrationSwaptions/Strikes"),
        _txt("./ParameterTransformation/ShiftHorizon"),
        _txt("./ParameterTransformation/Scaling"),
    )


def _maybe_simulation_lgm_signature(simulation_xml: str, domestic_ccy: str) -> tuple[str, ...] | None:
    try:
        return _simulation_lgm_signature(simulation_xml, domestic_ccy)
    except Exception:
        return None


@lru_cache(maxsize=32)
def _candidate_ore_xmls_with_calibration(search_root: str) -> tuple[str, ...]:
    examples_root = Path(search_root).resolve() / "Examples"
    if not examples_root.exists():
        return ()
    candidates: list[str] = []
    for ore_xml in sorted(examples_root.rglob("ore*.xml")):
        try:
            ctx = _parse_ore_setup_context(str(ore_xml))
        except Exception:
            continue
        if (Path(ctx["output_dir"]) / "calibration.xml").exists():
            candidates.append(str(Path(ctx["ore_xml"]).resolve()))
    return tuple(candidates)


def _candidate_search_roots(ore_xml_path: str | Path) -> tuple[Path, ...]:
    ore_path = Path(ore_xml_path).resolve()
    roots: list[Path] = []
    for parent in ore_path.parents:
        if (parent / "Examples").exists():
            roots.append(parent)
            break
    if PROJECT_ROOT not in roots and (PROJECT_ROOT / "Examples").exists():
        roots.append(PROJECT_ROOT)
    return tuple(roots)


def _canonical_example_resource_id(path: str | Path) -> str:
    resolved = Path(path).resolve()
    for parent in (resolved.parent,) + tuple(resolved.parents):
        if parent.name == "Examples":
            try:
                return resolved.relative_to(parent).as_posix()
            except Exception:
                break
    return str(resolved)


def _fingerprint_path_or_resource(path: str | Path) -> str:
    resolved = Path(path).resolve()
    if resolved.exists() and resolved.is_file():
        try:
            digest = hashlib.sha256()
            with resolved.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    if not chunk:
                        break
                    digest.update(chunk)
            return digest.hexdigest()
        except Exception:
            pass
    return _canonical_example_resource_id(resolved)


def resolve_calibration_xml_path(
    *,
    ore_xml_path: str,
    output_path: str | Path,
    market_data_path: str | Path,
    curve_config_path: str | Path,
    conventions_path: str | Path,
    todaysmarket_xml_path: str | Path,
    simulation_xml_path: str | Path,
    domestic_ccy: str,
) -> Optional[Path]:
    direct = Path(output_path).resolve() / "calibration.xml"
    if direct.exists():
        return direct
    current_key = (
        _fingerprint_path_or_resource(market_data_path),
        _fingerprint_path_or_resource(curve_config_path),
        _fingerprint_path_or_resource(conventions_path),
        _fingerprint_path_or_resource(todaysmarket_xml_path),
        str(domestic_ccy).strip() or "EUR",
        _maybe_simulation_lgm_signature(str(Path(simulation_xml_path).resolve()), str(domestic_ccy).strip() or "EUR"),
    )
    for root in _candidate_search_roots(ore_xml_path):
        for candidate_ore_xml in _candidate_ore_xmls_with_calibration(str(root)):
            if Path(candidate_ore_xml).resolve() == Path(ore_xml_path).resolve():
                continue
            try:
                ctx = _parse_ore_setup_context(candidate_ore_xml)
                candidate_key = (
                    _fingerprint_path_or_resource(ctx["market_data"]),
                    _fingerprint_path_or_resource(ctx["curve_config"]),
                    _fingerprint_path_or_resource(ctx["conventions"]),
                    _fingerprint_path_or_resource(ctx["todaysmarket"]),
                    str(ctx["domestic_ccy"]),
                    _maybe_simulation_lgm_signature(str(Path(ctx["simulation_xml"]).resolve()), str(ctx["domestic_ccy"])),
                )
            except Exception:
                continue
            if candidate_key == current_key:
                calibration_xml = Path(ctx["output_dir"]) / "calibration.xml"
                if calibration_xml.exists():
                    return calibration_xml.resolve()
    return None


@dataclasses.dataclass(frozen=True)
class TodaysMarketCalibrationRow:
    market_object_type: str
    market_object_id: str
    result_id: str
    result_key1: str
    result_key2: str
    result_key3: str
    result_type: str
    result_value: str

    def as_float(self) -> float:
        if str(self.result_type).strip().lower() != "double":
            raise ValueError(
                f"calibration row {self.market_object_type}/{self.market_object_id}/{self.result_id} is not numeric"
            )
        return float(self.result_value)


def load_todaysmarket_calibration_csv(calibration_csv: str | Path) -> list[TodaysMarketCalibrationRow]:
    path = Path(calibration_csv).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"todaysmarketcalibration.csv not found: {path}")
    rows: list[TodaysMarketCalibrationRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return rows
        columns = [str(col).lstrip("#").strip() for col in header]
        for raw in reader:
            if not raw or not any(str(cell).strip() for cell in raw):
                continue
            values = list(raw) + [""] * max(len(columns) - len(raw), 0)
            data = {columns[i]: (values[i] if i < len(values) else "") for i in range(len(columns))}
            rows.append(
                TodaysMarketCalibrationRow(
                    market_object_type=str(data.get("MarketObjectType", "")).strip(),
                    market_object_id=str(data.get("MarketObjectId", "")).strip(),
                    result_id=str(data.get("ResultId", "")).strip(),
                    result_key1=str(data.get("ResultKey1", "")).strip(),
                    result_key2=str(data.get("ResultKey2", "")).strip(),
                    result_key3=str(data.get("ResultKey3", "")).strip(),
                    result_type=str(data.get("ResultType", "")).strip(),
                    result_value=str(data.get("ResultValue", "")).strip(),
                )
            )
    return rows


def group_todaysmarket_calibration_rows(
    rows: list[TodaysMarketCalibrationRow] | tuple[TodaysMarketCalibrationRow, ...],
) -> dict[tuple[str, str], list[TodaysMarketCalibrationRow]]:
    grouped: dict[tuple[str, str], list[TodaysMarketCalibrationRow]] = defaultdict(list)
    for row in rows:
        grouped[(row.market_object_type, row.market_object_id)].append(row)
    return dict(grouped)


def _runtime_calibration_failure_marker(output_path: str | Path) -> Path:
    return Path(output_path).resolve() / "calibration.failed"


def _split_csv_text(text: str | None) -> list[str]:
    return [x.strip() for x in str(text or "").replace("\n", "").split(",") if x.strip()]


def _parse_bool_text(text: str | None, default: bool = False) -> bool:
    if text is None:
        return default
    norm = str(text).strip().upper()
    if norm in {"Y", "YES", "TRUE", "1"}:
        return True
    if norm in {"N", "NO", "FALSE", "0"}:
        return False
    return default


def _ql_calendar_from_name(name: str):
    if ql is None:  # pragma: no cover
        raise ImportError("QuantLib Python bindings are required for Python LGM calibration")
    norm = str(name or "").strip().upper()
    if norm in {"TARGET", "EUR"}:
        return ql.TARGET()
    if norm in {"GBP", "UNITEDKINGDOM", "LONDON"}:
        return ql.UnitedKingdom(ql.UnitedKingdom.Exchange)
    if norm in {"USD", "UNITEDSTATES", "US"}:
        return ql.UnitedStates(ql.UnitedStates.GovernmentBond)
    if norm in {"CHF", "SWITZERLAND"}:
        return ql.Switzerland()
    if norm in {"JPY", "JAPAN"}:
        return ql.Japan()
    return ql.TARGET()


def _ql_bdc_from_name(name: str):
    if ql is None:  # pragma: no cover
        raise ImportError("QuantLib Python bindings are required for Python LGM calibration")
    norm = str(name or "").strip().upper()
    if norm in {"MF", "MODIFIEDFOLLOWING", "MODIFIED FOLLOWING"}:
        return ql.ModifiedFollowing
    if norm in {"PRECEDING"}:
        return ql.Preceding
    if norm in {"MODIFIEDPRECEDING", "MODIFIED PRECEDING"}:
        return ql.ModifiedPreceding
    if norm in {"UNADJUSTED"}:
        return ql.Unadjusted
    return ql.Following


def _ql_day_counter_from_name(name: str):
    if ql is None:  # pragma: no cover
        raise ImportError("QuantLib Python bindings are required for Python LGM calibration")
    norm = str(name or "").strip().upper().replace(" ", "")
    if norm in {"A360", "ACTUAL/360", "ACT/360", "ACTUAL360"}:
        return ql.Actual360()
    if norm in {"A365", "A365F", "ACT/365(FIXED)", "ACTUAL/365(FIXED)", "ACTUAL365FIXED"}:
        return ql.Actual365Fixed()
    if norm in {"30/360", "30E/360"}:
        return ql.Thirty360(ql.Thirty360.BondBasis)
    return ql.Actual365Fixed()


def _ql_currency_from_code(ccy: str):
    if ql is None:  # pragma: no cover
        raise ImportError("QuantLib Python bindings are required for Python LGM calibration")
    code = str(ccy or "").strip().upper()
    if code == "EUR":
        return ql.EURCurrency()
    if code == "USD":
        return ql.USDCurrency()
    if code == "GBP":
        return ql.GBPCurrency()
    if code == "CHF":
        return ql.CHFCurrency()
    if code == "JPY":
        return ql.JPYCurrency()
    raise ValueError(f"Unsupported currency '{ccy}' for Python LGM calibration")


def _ql_ibor_index_for_currency(ccy: str, tenor: str, curve_handle):
    if ql is None:  # pragma: no cover
        raise ImportError("QuantLib Python bindings are required for Python LGM calibration")
    period = ql.Period(str(tenor))
    code = str(ccy or "").strip().upper()
    if code == "EUR":
        return ql.Euribor(period, curve_handle)
    if code == "USD":
        return ql.USDLibor(period, curve_handle)
    if code == "GBP":
        return ql.GBPLibor(period, curve_handle)
    if code == "CHF":
        return ql.CHFLibor(period, curve_handle)
    if code == "JPY":
        return ql.JPYLibor(period, curve_handle)
    raise ValueError(f"Unsupported ibor currency '{ccy}' for Python LGM calibration")


def _build_ql_curve_handle_from_fit(asof_date: str, fit: Dict[str, object]):
    if ql is None:  # pragma: no cover
        raise ImportError("QuantLib Python bindings are required for Python LGM calibration")
    asof = str(asof_date).strip()
    if len(asof) == 8 and asof.isdigit():
        asof = f"{asof[:4]}-{asof[4:6]}-{asof[6:8]}"
    ref = ql.DateParser.parseISO(asof)
    ql.Settings.instance().evaluationDate = ref
    times = [float(x) for x in np.asarray(fit.get("times", []), dtype=float)]
    dfs = [float(x) for x in np.asarray(fit.get("dfs", []), dtype=float)]
    dates = [ref]
    out_dfs = [1.0]
    for t, df in zip(times, dfs):
        if t <= 0.0:
            continue
        qd = ref + int(round(float(t) * 365.0))
        if qd <= dates[-1]:
            continue
        dates.append(qd)
        out_dfs.append(float(df))
    curve = ql.DiscountCurve(dates, out_dfs, ql.Actual365Fixed())
    return ql.YieldTermStructureHandle(curve)


def _swap_index_calibration_specs_from_conventions(
    conventions_path: str | Path,
) -> Dict[str, Dict[str, str]]:
    """Return the swap-index helper conventions used by ORE's LGM builder.

    ORE constructs calibration helpers from the swap index's underlying swap
    convention. In particular, fixed-leg frequency can differ by currency
    (and between the short and long indices), so it must not be inferred from
    a generic annual-swap default.
    """
    path = str(Path(conventions_path).resolve())
    cached = _CONVENTIONS_SWAP_INDEX_SPEC_CACHE.get(path)
    if cached is not None:
        return cached
    root = ET.parse(path).getroot()
    swap_conventions = {}
    for node in root.findall("./Swap"):
        conv_id = (node.findtext("./Id") or "").strip()
        if conv_id:
            swap_conventions[conv_id] = node

    out: Dict[str, Dict[str, str]] = {}
    for node in root.findall("./SwapIndex"):
        index_id = (node.findtext("./Id") or "").strip().upper()
        conv_id = (node.findtext("./Conventions") or "").strip()
        swap = swap_conventions.get(conv_id)
        if not index_id or swap is None:
            continue
        ibor_index = (swap.findtext("./Index") or "").strip().upper()
        match = re.search(r"(\d+[YMWD])$", ibor_index)
        if match is None:
            continue
        frequency = (swap.findtext("./FixedFrequency") or "Annual").strip().upper()
        fixed_leg_tenor = {
            "ANNUAL": "1Y",
            "SEMIANNUAL": "6M",
            "QUARTERLY": "3M",
            "BIMONTHLY": "2M",
            "MONTHLY": "1M",
            "WEEKLY": "1W",
            "DAILY": "1D",
        }.get(frequency)
        if fixed_leg_tenor is None:
            raise NotImplementedError(
                f"unsupported fixed-leg frequency {frequency!r} for swap index {index_id}"
            )
        out[index_id] = {
            "forward_index": ibor_index,
            "forward_tenor": match.group(1).upper(),
            "fixed_leg_tenor": fixed_leg_tenor,
            "fixed_calendar": (swap.findtext("./FixedCalendar") or "").strip(),
            "fixed_convention": (swap.findtext("./FixedConvention") or "Following").strip(),
            "fixed_day_counter": (swap.findtext("./FixedDayCounter") or "Actual/365 (Fixed)").strip(),
            "fixing_calendar": (node.findtext("./FixingCalendar") or "").strip(),
        }
    _CONVENTIONS_SWAP_INDEX_SPEC_CACHE[path] = out
    return out


def _swap_index_forward_tenors_from_conventions(conventions_path: str | Path) -> Dict[str, str]:
    path = str(Path(conventions_path).resolve())
    cached = _CONVENTIONS_SWAP_INDEX_TENOR_CACHE.get(path)
    if cached is not None:
        return cached
    specs = _swap_index_calibration_specs_from_conventions(path)
    out = {index: spec["forward_tenor"] for index, spec in specs.items()}
    _CONVENTIONS_SWAP_INDEX_TENOR_CACHE[path] = out
    return out


def _parse_lgm_calibration_config_from_simulation_xml(
    simulation_xml_path: str | Path,
    *,
    ccy_key: str,
) -> CurrencyLgmConfig | None:
    root = ET.parse(simulation_xml_path).getroot()
    models = root.find("./CrossAssetModel/InterestRateModels")
    if models is None:
        return None
    node = models.find(f"./LGM[@ccy='{ccy_key}']")
    if node is None:
        node = models.find("./LGM[@ccy='default']")
    if node is None:
        return None

    vol_node = node.find("./Volatility")
    rev_node = node.find("./Reversion")
    if vol_node is None or rev_node is None:
        return None

    calibrate_vol = _parse_bool_text(vol_node.findtext("./Calibrate"))
    calibrate_rev = _parse_bool_text(rev_node.findtext("./Calibrate"))
    if not calibrate_vol and not calibrate_rev:
        return None

    expiries = _split_csv_text(node.findtext("./CalibrationSwaptions/Expiries"))
    terms = _split_csv_text(node.findtext("./CalibrationSwaptions/Terms"))
    strikes = _split_csv_text(node.findtext("./CalibrationSwaptions/Strikes"))
    if not expiries or not terms:
        return None
    if not strikes:
        strikes = ["ATM"] * len(expiries)

    cross_asset = root.find("./CrossAssetModel")
    bootstrap_tolerance = 1.0e-3
    if cross_asset is not None:
        try:
            bootstrap_tolerance = float((cross_asset.findtext("./BootstrapTolerance") or "0.001").strip())
        except Exception:
            bootstrap_tolerance = 1.0e-3

    return CurrencyLgmConfig.from_dict(
        str(ccy_key).strip().upper() or "EUR",
        {
            "calibration_type": (node.findtext("./CalibrationType") or "None").strip(),
            "volatility": {
                "calibrate": calibrate_vol,
                "type": (vol_node.findtext("./VolatilityType") or "HullWhite").strip(),
                "param_type": (vol_node.findtext("./ParamType") or "Constant").strip(),
                "time_grid": [float(x) for x in _split_csv_text(vol_node.findtext("./TimeGrid"))],
                "initial_values": [float(x) for x in _split_csv_text(vol_node.findtext("./InitialValue"))],
            },
            "reversion": {
                "calibrate": calibrate_rev,
                "type": (rev_node.findtext("./ReversionType") or "HullWhite").strip(),
                "param_type": (rev_node.findtext("./ParamType") or "Constant").strip(),
                "time_grid": [float(x) for x in _split_csv_text(rev_node.findtext("./TimeGrid"))],
                "initial_values": [float(x) for x in _split_csv_text(rev_node.findtext("./InitialValue"))],
            },
            "calibration_swaptions": {
                "expiries": expiries,
                "terms": terms,
                "strikes": strikes,
            },
            "parameter_transformation": {
                "shift_horizon": float((node.findtext("./ParameterTransformation/ShiftHorizon") or "0").strip() or 0.0),
                "scaling": float((node.findtext("./ParameterTransformation/Scaling") or "1").strip() or 1.0),
            },
            "float_spread_mapping": (node.findtext("./FloatSpreadMapping") or "proRata").strip() or "proRata",
            "reference_calibration_grid": (node.findtext("./ReferenceCalibrationGrid") or "").strip(),
            "bootstrap_tolerance": bootstrap_tolerance,
        },
    )


def _load_lgm_swaption_surface_spec(
    *,
    todaysmarket_xml_path: str | Path,
    curve_config_path: str | Path,
    config_id: str,
    currency: str,
) -> Dict[str, object]:
    tm_root = ET.parse(todaysmarket_xml_path).getroot()
    section_id = _resolve_todaysmarket_section_id(
        tm_root,
        config_id,
        "SwaptionVolatilitiesId",
        "SwaptionVolatilities",
    ) or config_id or "default"
    mapping = tm_root.find(f"./SwaptionVolatilities[@id='{section_id}']")
    if mapping is None:
        mapping = tm_root.find("./SwaptionVolatilities[@id='default']")
    if mapping is None:
        mapping = tm_root.find("./SwaptionVolatilities")
    if mapping is None:
        raise ValueError("todaysmarket.xml missing SwaptionVolatilities")
    handle = mapping.findtext(f"./SwaptionVolatility[@currency='{currency}']")
    if not handle:
        raise ValueError(f"todaysmarket.xml missing swaption volatility mapping for currency '{currency}'")
    curve_id = handle.strip().split("/")[-1]
    cfg_root = ET.parse(curve_config_path).getroot()
    node = next(
        (
            candidate
            for candidate in cfg_root.findall(".//SwaptionVolatility")
            if (candidate.findtext("./CurveId") or "").strip() == curve_id
        ),
        None,
    )
    if node is None:
        raise ValueError(f"curveconfig.xml missing SwaptionVolatility with CurveId '{curve_id}'")
    return {
        "curve_id": curve_id,
        "dimension": (node.findtext("./Dimension") or "ATM").strip(),
        "volatility_type": (node.findtext("./VolatilityType") or "Normal").strip(),
        "day_counter": (node.findtext("./DayCounter") or "Actual/365 (Fixed)").strip(),
        "calendar": (node.findtext("./Calendar") or "TARGET").strip(),
        "business_day_convention": (node.findtext("./BusinessDayConvention") or "Following").strip(),
        "option_tenors": _split_csv_text(node.findtext("./OptionTenors")),
        "swap_tenors": _split_csv_text(node.findtext("./SwapTenors")),
        "short_swap_index_base": (node.findtext("./ShortSwapIndexBase") or "").strip(),
        "swap_index_base": (node.findtext("./SwapIndexBase") or "").strip(),
    }


def _load_lgm_swaption_quotes(
    *,
    market_data_path: str | Path,
    asof_date: str,
    currency: str,
    option_tenors: list[str],
    swap_tenors: list[str],
    volatility_type: str,
) -> np.ndarray:
    quote_kind = "RATE_NVOL" if str(volatility_type).strip().lower() == "normal" else "RATE_LNVOL"
    asof_tokens = _market_data_date_tokens(asof_date)
    prefix = f"SWAPTION/{quote_kind}/{currency}/"
    quotes: Dict[Tuple[str, str], float] = {}
    with open(market_data_path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] not in asof_tokens:
                continue
            key = parts[1]
            if not key.startswith(prefix):
                continue
            tokens = key.split("/")
            if len(tokens) < 6 or tokens[5].strip().upper() != "ATM":
                continue
            quotes[(tokens[3].strip(), tokens[4].strip())] = float(parts[2])
    matrix = np.empty((len(option_tenors), len(swap_tenors)), dtype=float)
    for i, expiry in enumerate(option_tenors):
        for j, term in enumerate(swap_tenors):
            value = quotes.get((expiry, term))
            if value is None:
                raise ValueError(f"missing swaption quote for {currency} {expiry} x {term}")
            matrix[i, j] = float(value)
    return matrix


def _build_python_lgm_market_inputs(
    *,
    ore_xml_path: str | Path,
    todaysmarket_xml_path: str | Path,
    market_data_path: str | Path,
    curve_config_path: str | Path,
    conventions_path: str | Path,
    simulation_xml_path: str | Path,
    ccy_key: str,
) -> Tuple[CurrencyLgmConfig, LgmMarketInputs]:
    if ql is None:  # pragma: no cover
        raise ImportError("QuantLib Python bindings are required for Python LGM calibration")

    ore_root = ET.parse(ore_xml_path).getroot()
    setup_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Setup/Parameter")
    }
    markets_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Markets/Parameter")
    }
    asof_date = (setup_params.get("asofDate", "") or "").strip()
    if not asof_date:
        raise ValueError("ORE setup is missing asofDate")

    config = _parse_lgm_calibration_config_from_simulation_xml(
        simulation_xml_path,
        ccy_key=ccy_key,
    )
    if config is None:
        raise ValueError(f"simulation.xml does not define a Python-calibratable LGM block for {ccy_key}")

    spec = _load_lgm_swaption_surface_spec(
        todaysmarket_xml_path=todaysmarket_xml_path,
        curve_config_path=curve_config_path,
        config_id=markets_params.get("lgmcalibration", "default"),
        currency=ccy_key,
    )
    if str(spec.get("dimension", "ATM")).strip().upper() != "ATM":
        raise NotImplementedError("Python LGM calibration currently supports ATM swaption surfaces only")

    swap_index_specs = _swap_index_calibration_specs_from_conventions(conventions_path)
    long_base = str(spec.get("swap_index_base", "") or "").strip().upper()
    short_base = str(spec.get("short_swap_index_base", "") or "").strip().upper()
    long_spec = swap_index_specs.get(long_base)
    short_spec = swap_index_specs.get(short_base)
    if long_spec is None or short_spec is None:
        missing = [name for name, value in ((long_base, long_spec), (short_base, short_spec)) if value is None]
        raise ValueError(f"conventions.xml is missing LGM swap-index conventions for {missing}")
    long_fwd_tenor = str(long_spec["forward_tenor"])
    short_fwd_tenor = str(short_spec["forward_tenor"])
    long_swap_tenor = (long_base.split("-")[-1] if long_base else "30Y").strip()
    short_swap_tenor = (short_base.split("-")[-1] if short_base else "1Y").strip()

    # Match the market configuration used by ORE's IrModelBuilder. The LGM
    # calibration helpers use the configured swap-index forwarding curves and
    # the discounting curve attached to the long swap index. A generic fit of
    # all quotes by currency silently substitutes different curves (and can
    # materially move the helper ATM forwards and annuities).
    tm_root = ET.parse(todaysmarket_xml_path).getroot()
    calibration_config_id = markets_params.get("lgmcalibration", "default") or "default"
    swap_index_curve_section_id = _resolve_todaysmarket_section_id(
        tm_root,
        calibration_config_id,
        "SwapIndexCurvesId",
        "SwapIndexCurves",
    ) or "default"
    swap_index_curve_section = tm_root.find(
        f"./SwapIndexCurves[@id='{swap_index_curve_section_id}']"
    )
    if swap_index_curve_section is None:
        raise ValueError(
            f"todaysmarket.xml is missing SwapIndexCurves '{swap_index_curve_section_id}'"
        )
    long_swap_curve_node = swap_index_curve_section.find(
        f"./SwapIndex[@name='{long_base}']/Discounting"
    )
    if long_swap_curve_node is None or not (long_swap_curve_node.text or "").strip():
        raise ValueError(f"todaysmarket.xml has no discounting index for {long_base}")
    calibration_discount_index = (long_swap_curve_node.text or "").strip()

    index_curve_section_id = _resolve_todaysmarket_section_id(
        tm_root,
        calibration_config_id,
        "IndexForwardingCurvesId",
        "IndexForwardingCurves",
    ) or "default"
    index_curve_section = tm_root.find(
        f"./IndexForwardingCurves[@id='{index_curve_section_id}']"
    )
    if index_curve_section is None:
        raise ValueError(
            f"todaysmarket.xml is missing IndexForwardingCurves '{index_curve_section_id}'"
        )

    def _mapped_curve_id(index_name: str) -> str:
        node = index_curve_section.find(f"./Index[@name='{index_name}']")
        if node is None or not (node.text or "").strip():
            raise ValueError(
                f"todaysmarket configuration '{calibration_config_id}' has no forwarding curve for {index_name}"
            )
        parts = [part for part in (node.text or "").strip().split("/") if part]
        if len(parts) < 3 or parts[0] != "Yield":
            raise NotImplementedError(
                f"unsupported LGM index curve mapping for {index_name}: {node.text!r}"
            )
        return parts[-1]

    calibration_curve_id = _mapped_curve_id(calibration_discount_index)
    # This bounded Python calibrator bootstraps the active domestic rates
    # curves below. If the swap index's discounting curve is a different curve
    # from the active currency discount curve, reject it rather than silently
    # calibrating against a proxy curve.
    active_discount_section_id = _resolve_todaysmarket_section_id(
        tm_root,
        calibration_config_id,
        "DiscountingCurvesId",
        "DiscountingCurves",
    ) or _resolve_todaysmarket_section_id(
        tm_root,
        calibration_config_id,
        "YieldCurvesId",
        "YieldCurves",
    ) or "default"
    active_discount_section = tm_root.find(
        f"./DiscountingCurves[@id='{active_discount_section_id}']"
    )
    active_discount_node = (
        active_discount_section.find(f"./DiscountingCurve[@currency='{ccy_key.upper()}']")
        if active_discount_section is not None
        else None
    )
    if active_discount_node is None or not (active_discount_node.text or "").strip():
        raise ValueError(
            f"todaysmarket configuration '{calibration_config_id}' has no discounting curve for {ccy_key}"
        )
    active_discount_curve_id = (active_discount_node.text or "").strip().split("/")[-1]
    use_configured_curve_fit = ccy_key.upper() in {"EUR", "USD", "GBP"}
    if use_configured_curve_fit and calibration_curve_id != active_discount_curve_id:
        raise NotImplementedError(
            "Python LGM calibration currently requires the long swap index discounting curve "
            f"({calibration_curve_id}) to match the active {ccy_key} discount curve "
            f"({active_discount_curve_id})"
        )

    # The Python bootstrap consumes only the raw market-data file and active
    # XML configuration. It never consults an ORE curve, calibration, or cube
    # output.
    market_quotes = []
    asof_tokens = _market_data_date_tokens(asof_date)
    with open(market_data_path, "r", encoding="utf-8") as market_file:
        for line in market_file:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] not in asof_tokens:
                continue
            try:
                market_quotes.append({"key": parts[1], "value": float(parts[2])})
            except ValueError:
                continue
    if not market_quotes:
        raise ValueError(f"market data file contains no quotes for as-of date {asof_date}")

    configured_details: Dict[str, Dict[str, object]] = {}
    legacy_forward_curves: Dict[str, object] = {}
    if use_configured_curve_fit:
        configured_curves = fit_configured_curves_from_quote_inputs(
            asof_date,
            market_quotes,
            Path(todaysmarket_xml_path).read_text(encoding="utf-8"),
            Path(curve_config_path).read_text(encoding="utf-8"),
            configuration_id=calibration_config_id,
            currencies=[ccy_key.upper()],
            forward_tenors={ccy_key.upper(): sorted({long_fwd_tenor, short_fwd_tenor})},
            conventions_xml=Path(conventions_path).read_text(encoding="utf-8"),
        )
        configured_details = configured_curves["curve_details"]
        if calibration_curve_id not in configured_details:
            raise NotImplementedError(
                f"configured calibration curve {calibration_curve_id} was not built from raw inputs"
            )
        discount_curve = ql.YieldTermStructureHandle(
            configured_details[calibration_curve_id]["term_structure"]
        )
    else:
        # Preserve the existing calibration route for currencies outside the
        # bounded EUR/USD/GBP input-only curve bootstrap. They remain outside
        # this parity claim and must not be mistaken for configured-curve
        # calibration.
        long_curve_fit = _fit_discount_and_forward_curves_from_market(
            ore_xml_path,
            asof_date=asof_date,
            currency=ccy_key,
            forward_index=f"{ccy_key}-{long_fwd_tenor}",
        )
        short_curve_fit = _fit_discount_and_forward_curves_from_market(
            ore_xml_path,
            asof_date=asof_date,
            currency=ccy_key,
            forward_index=f"{ccy_key}-{short_fwd_tenor}",
        )
        discount_curve = _build_ql_curve_handle_from_fit(
            asof_date, long_curve_fit["discount_fit"]
        )
        legacy_forward_curves = {
            long_fwd_tenor: _build_ql_curve_handle_from_fit(
                asof_date, long_curve_fit["forward_fit"]
            ),
            short_fwd_tenor: _build_ql_curve_handle_from_fit(
                asof_date, short_curve_fit["forward_fit"]
            ),
        }

    def _build_configured_ibor(index_name: str, tenor: str):
        if use_configured_curve_fit:
            expected_family = {
                "EUR": "EUR-EURIBOR-",
                "USD": "USD-LIBOR-",
                "GBP": "GBP-LIBOR-",
            }.get(ccy_key.upper())
            if expected_family is None or not index_name.upper().startswith(expected_family):
                raise NotImplementedError(
                    f"Python input-only LGM calibration does not support forwarding index {index_name}"
                )
            curve_id = _mapped_curve_id(index_name)
            if curve_id not in configured_details:
                raise NotImplementedError(
                    f"configured forwarding curve {curve_id} for {index_name} was not built from raw inputs"
                )
            forward_curve = ql.YieldTermStructureHandle(
                configured_details[curve_id]["term_structure"]
            )
        else:
            forward_curve = legacy_forward_curves.get(tenor)
            if forward_curve is None:
                raise NotImplementedError(
                    f"no legacy forward curve was fitted for {index_name}"
                )
        return _ql_ibor_index_for_currency(ccy_key, tenor, forward_curve)

    def _build_swap_index(index_name: str, index_spec: Mapping[str, str]):
        ibor = _build_configured_ibor(
            str(index_spec["forward_index"]), str(index_spec["forward_tenor"])
        )
        index_tenor = index_name.split("-")[-1]
        fixing_calendar_name = (
            index_spec.get("fixing_calendar") or index_spec.get("fixed_calendar") or ""
        )
        fixing_calendar = (
            _ql_ore_joint_calendar(fixing_calendar_name)
            if use_configured_curve_fit
            else ibor.fixingCalendar()
        )
        return ql.SwapIndex(
            index_name,
            ql.Period(index_tenor),
            ibor.fixingDays(),
            _ql_currency_from_code(ccy_key),
            fixing_calendar,
            ql.Period(str(index_spec["fixed_leg_tenor"])),
            _ql_bdc_from_name(str(index_spec["fixed_convention"])),
            _ql_day_counter_from_name(str(index_spec["fixed_day_counter"])),
            ibor,
            discount_curve,
        )

    option_tenors = list(spec.get("option_tenors", []))
    swap_tenors = list(spec.get("swap_tenors", []))
    quotes = _load_lgm_swaption_quotes(
        market_data_path=market_data_path,
        asof_date=asof_date,
        currency=ccy_key,
        option_tenors=option_tenors,
        swap_tenors=swap_tenors,
        volatility_type=str(spec.get("volatility_type", "Normal")),
    )
    option_periods = ql.PeriodVector()
    for tenor in option_tenors:
        option_periods.push_back(ql.Period(str(tenor)))
    swap_periods = ql.PeriodVector()
    for tenor in swap_tenors:
        swap_periods.push_back(ql.Period(str(tenor)))
    vols = ql.Matrix(quotes.shape[0], quotes.shape[1])
    for i in range(quotes.shape[0]):
        for j in range(quotes.shape[1]):
            vols[i][j] = float(quotes[i, j])
    vol_type = ql.Normal if str(spec.get("volatility_type", "Normal")).strip().lower() == "normal" else ql.ShiftedLognormal
    vol_surface = ql.SwaptionVolatilityMatrix(
        _ql_calendar_from_name(str(spec.get("calendar", "TARGET"))),
        _ql_bdc_from_name(str(spec.get("business_day_convention", "Following"))),
        option_periods,
        swap_periods,
        vols,
        _ql_day_counter_from_name(str(spec.get("day_counter", "Actual/365 (Fixed)"))),
        False,
        vol_type,
    )

    long_swap_index = _build_swap_index(long_base, long_spec)
    short_swap_index = _build_swap_index(short_base, short_spec)

    return config, LgmMarketInputs(
        swaption_vol_surface=ql.SwaptionVolatilityStructureHandle(vol_surface),
        swap_index=long_swap_index,
        short_swap_index=short_swap_index,
        calibration_discount_curve=discount_curve,
        model_discount_curve=discount_curve,
    )


def calibrate_lgm_params_in_python(
    *,
    ore_xml_path: Union[str, Path],
    input_dir: Union[str, Path],
    output_path: Union[str, Path],
    market_data_path: Union[str, Path],
    curve_config_path: Union[str, Path],
    conventions_path: Union[str, Path],
    todaysmarket_xml_path: Union[str, Path],
    simulation_xml_path: Union[str, Path],
    ccy_key: str,
) -> Optional[Dict[str, object]]:
    del input_dir, output_path
    if ql is None:
        return None
    try:
        config, market_inputs = _build_python_lgm_market_inputs(
            ore_xml_path=ore_xml_path,
            todaysmarket_xml_path=todaysmarket_xml_path,
            market_data_path=market_data_path,
            curve_config_path=curve_config_path,
            conventions_path=conventions_path,
            simulation_xml_path=simulation_xml_path,
            ccy_key=ccy_key,
        )
        result = calibrate_lgm_currency(config, market_inputs)
    except (ImportError, NotImplementedError, LgmCalibrationError, ValueError, RuntimeError):
        return None
    return {
        "alpha_times": np.asarray(result.volatility.time_grid, dtype=float),
        "alpha_values": np.asarray(result.volatility.values, dtype=float),
        "kappa_times": np.asarray(result.reversion.time_grid, dtype=float),
        "kappa_values": np.asarray(result.reversion.values, dtype=float),
        "shift": 0.0,
        "scaling": float(config.parameter_transformation.scaling),
    }


def calibrate_lgm_params_via_ore(
    *,
    ore_xml_path: Union[str, Path],
    input_dir: Union[str, Path],
    output_path: Union[str, Path],
    simulation_xml_path: Union[str, Path],
    ccy_key: str,
) -> Optional[Dict[str, object]]:
    ore_bin = default_ore_bin()
    if not ore_bin.exists():
        return None
    ore_xml = Path(ore_xml_path).resolve()
    input_root = Path(input_dir).resolve()
    output_root = Path(output_path).resolve()
    failure_marker = _runtime_calibration_failure_marker(output_root)
    simulation_xml = Path(simulation_xml_path).resolve()
    with tempfile.TemporaryDirectory(prefix="ore_cli_calibration_") as td:
        temp_root = Path(td)
        target = temp_root / ore_xml.name
        tree = ET.parse(ore_xml)
        root = tree.getroot()
        setup = root.find("./Setup")
        if setup is None:
            setup = ET.SubElement(root, "Setup")
        setup_params = {
            (node.attrib.get("name", "") or "").strip(): node
            for node in setup.findall("./Parameter")
        }
        for name, value in (
            ("inputPath", str(input_root)),
            ("outputPath", str((temp_root / "Output").resolve())),
            # Runtime calibration should be invariant to the caller's logging
            # configuration; normalize it so example variants that only differ
            # by log settings resolve the same temporary calibration inputs.
            ("logMask", "31"),
        ):
            node = setup_params.get(name)
            if node is None:
                node = ET.SubElement(setup, "Parameter", {"name": name})
            node.text = value
        analytics = root.find("./Analytics")
        if analytics is None:
            analytics = ET.SubElement(root, "Analytics")
        calibration = analytics.find("./Analytic[@type='calibration']")
        if calibration is None:
            calibration = ET.SubElement(analytics, "Analytic", {"type": "calibration"})
        params = {
            (node.attrib.get("name", "") or "").strip(): node
            for node in calibration.findall("./Parameter")
        }
        for name, value in (
            ("active", "Y"),
            ("configFile", str(simulation_xml)),
            ("outputFile", "calibration.csv"),
        ):
            node = params.get(name)
            if node is None:
                node = ET.SubElement(calibration, "Parameter", {"name": name})
            node.text = value
        tree.write(target, encoding="utf-8", xml_declaration=True)
        cp = subprocess.run(
            [str(ore_bin), str(target)],
            cwd=str(temp_root),
            capture_output=True,
            text=True,
            check=False,
        )
        calibration_xml = temp_root / "Output" / "calibration.xml"
        if cp.returncode != 0 or not calibration_xml.exists():
            try:
                output_root.mkdir(parents=True, exist_ok=True)
                failure_marker.write_text(
                    json.dumps(
                        {
                            "returncode": int(cp.returncode),
                            "reason": "calibration_xml_missing",
                            "stdout_tail": cp.stdout.splitlines()[-20:],
                            "stderr_tail": cp.stderr.splitlines()[-20:],
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
            return None
        try:
            params = parse_lgm_params_from_calibration_xml(str(calibration_xml), ccy_key=ccy_key)
        except Exception:
            try:
                output_root.mkdir(parents=True, exist_ok=True)
                failure_marker.write_text(
                    json.dumps(
                        {
                            "returncode": int(cp.returncode),
                            "reason": "calibration_xml_parse_failed",
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
            return None
        try:
            output_root.mkdir(parents=True, exist_ok=True)
            shutil.copy2(calibration_xml, output_root / "calibration.xml")
            if failure_marker.exists():
                failure_marker.unlink()
        except Exception:
            pass
        return params


def resolve_lgm_params(
    *,
    ore_xml_path: Union[str, Path],
    input_dir: Union[str, Path],
    output_path: Union[str, Path],
    market_data_path: Union[str, Path],
    curve_config_path: Union[str, Path],
    conventions_path: Union[str, Path],
    todaysmarket_xml_path: Union[str, Path],
    simulation_xml_path: Union[str, Path],
    domestic_ccy: str,
    lgm_param_source: LGMParamSource = "auto",
    provided_lgm_params: Optional[Union[LGMParams, Dict[str, object]]] = None,
) -> Tuple[Dict[str, object], str, Optional[Path]]:
    lgm_param_source = str(lgm_param_source or "auto").strip().lower()

    def _coerce_params(payload: Union[LGMParams, Dict[str, object]]) -> Dict[str, object]:
        if isinstance(payload, LGMParams):
            return {
                "alpha_times": np.asarray(payload.alpha_times, dtype=float),
                "alpha_values": np.asarray(payload.alpha_values, dtype=float),
                "kappa_times": np.asarray(payload.kappa_times, dtype=float),
                "kappa_values": np.asarray(payload.kappa_values, dtype=float),
                "shift": float(payload.shift),
                "scaling": float(payload.scaling),
            }
        return {
            "alpha_times": np.asarray(payload.get("alpha_times", []), dtype=float),
            "alpha_values": np.asarray(payload.get("alpha_values", [0.01]), dtype=float),
            "kappa_times": np.asarray(payload.get("kappa_times", []), dtype=float),
            "kappa_values": np.asarray(payload.get("kappa_values", [0.03]), dtype=float),
            "shift": float(payload.get("shift", 0.0)),
            "scaling": float(payload.get("scaling", 1.0)),
        }

    if lgm_param_source in {"provided", "dataclass"}:
        if provided_lgm_params is None:
            raise ValueError("provided_lgm_params is required when lgm_param_source='provided'")
        return _coerce_params(provided_lgm_params), "provided", None

    calibration_xml = resolve_calibration_xml_path(
        ore_xml_path=str(ore_xml_path),
        output_path=output_path,
        market_data_path=market_data_path,
        curve_config_path=curve_config_path,
        conventions_path=conventions_path,
        todaysmarket_xml_path=todaysmarket_xml_path,
        simulation_xml_path=simulation_xml_path,
        domestic_ccy=domestic_ccy,
    )
    if lgm_param_source in {"auto", "calibration", "calibration_xml"} and calibration_xml is not None and calibration_xml.exists():
        try:
            params_dict = parse_lgm_params_from_calibration_xml(
                str(calibration_xml), ccy_key=domestic_ccy
            )
            return params_dict, "calibration", calibration_xml.resolve()
        except Exception:
            if lgm_param_source in {"calibration", "calibration_xml"}:
                raise
    if lgm_param_source in {"auto", "python", "ore", "runtime_calibration"}:
        failure_marker = _runtime_calibration_failure_marker(output_path)
        runtime_cache_key = (
            _fingerprint_path_or_resource(market_data_path),
            _fingerprint_path_or_resource(curve_config_path),
            _fingerprint_path_or_resource(conventions_path),
            _fingerprint_path_or_resource(todaysmarket_xml_path),
            str(domestic_ccy).strip() or "EUR",
            _maybe_simulation_lgm_signature(str(Path(simulation_xml_path).resolve()), str(domestic_ccy).strip() or "EUR"),
        )
        with _RUNTIME_LGM_CALIBRATION_LOCK:
            params_dict = _RUNTIME_LGM_CALIBRATION_CACHE.get(runtime_cache_key)
            if params_dict is None and not failure_marker.exists():
                params_dict = calibrate_lgm_params_in_python(
                    ore_xml_path=ore_xml_path,
                    input_dir=input_dir,
                    output_path=output_path,
                    market_data_path=market_data_path,
                    curve_config_path=curve_config_path,
                    conventions_path=conventions_path,
                    todaysmarket_xml_path=todaysmarket_xml_path,
                    simulation_xml_path=simulation_xml_path,
                    ccy_key=domestic_ccy,
                )
            if params_dict is None and not failure_marker.exists() and lgm_param_source in {"auto", "ore", "runtime_calibration"}:
                params_dict = calibrate_lgm_params_via_ore(
                    ore_xml_path=ore_xml_path,
                    input_dir=input_dir,
                    output_path=output_path,
                    simulation_xml_path=simulation_xml_path,
                    ccy_key=domestic_ccy,
                )
                if params_dict is not None:
                    _RUNTIME_LGM_CALIBRATION_CACHE[runtime_cache_key] = params_dict
        if params_dict is not None:
            return params_dict, "calibration", None
        if lgm_param_source in {"python", "ore", "runtime_calibration"}:
            raise ValueError("ORE runtime calibration failed to produce LGM params")
    if lgm_param_source not in {"auto", "simulation", "simulation_xml"}:
        raise ValueError(f"Unsupported lgm_param_source: {lgm_param_source}")
    params_dict = parse_lgm_params_from_simulation_xml(
        str(simulation_xml_path), ccy_key=domestic_ccy
    )
    return params_dict, "simulation", calibration_xml.resolve() if calibration_xml is not None and calibration_xml.exists() else None


def validate_ore_input_snapshot(
    ore_xml_path: str | Path,
    *,
    include_all_market_configs: bool = False,
    requested_modes: Iterable[str] | None = None,
) -> Dict[str, object]:
    """Preflight validation of ORE input linkages for ore_snapshot-style runs.

    This codifies the common setup checklist:
    - conventions referenced by active curve configs exist
    - quotes referenced by active curve configs exist on asof date
    - curve specs in active todaysmarket sections resolve to real curve configs
    - yield and index curve aliases do not overlap inside the same todaysmarket id
    - requested market configurations in ore.xml exist in todaysmarket.xml
    - FX duplicate/dominance outcomes are surfaced explicitly
    - implyTodaysFixings and any asof-date fixings are surfaced together
    """
    ore_xml, _, input_dir = _resolve_case_dirs(ore_xml_path)
    ore_root = ET.parse(ore_xml).getroot()

    setup_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Setup/Parameter")
    }
    markets_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Markets/Parameter")
    }
    analytics_params: dict[str, dict[str, str]] = {}
    for analytic in ore_root.findall("./Analytics/Analytic"):
        analytic_type = analytic.attrib.get("type", "").strip()
        analytics_params[analytic_type] = {
            n.attrib.get("name", ""): (n.text or "").strip()
            for n in analytic.findall("./Parameter")
        }

    asof_date = setup_params.get("asofDate", "")
    if not asof_date:
        raise ValueError(f"Missing Setup/asofDate in {ore_xml}")

    curveconfig_xml = _resolve_ore_path(setup_params.get("curveConfigFile", "curveconfig.xml"), input_dir)
    conventions_xml = _resolve_ore_path(setup_params.get("conventionsFile", "conventions.xml"), input_dir)
    todaysmarket_xml = _resolve_ore_path(setup_params.get("marketConfigFile", "todaysmarket.xml"), input_dir)
    market_data_file = _resolve_ore_path(setup_params.get("marketDataFile", "market.txt"), input_dir)
    fixing_data_file = _resolve_optional_ore_path(setup_params.get("fixingDataFile", "fixings.txt"), input_dir)
    portfolio_xml = _resolve_optional_ore_path(setup_params.get("portfolioFile", "portfolio.xml"), input_dir)
    imply_todays_fixings = str(setup_params.get("implyTodaysFixings", "N")).strip().upper() in {"Y", "YES", "TRUE"}

    missing_files = [
        str(p)
        for p in (curveconfig_xml, conventions_xml, todaysmarket_xml, market_data_file)
        if not p.exists()
    ]
    if missing_files:
        raise FileNotFoundError(f"Required ORE input files not found: {missing_files}")

    tm_root = ET.parse(todaysmarket_xml).getroot()
    cc_root = ET.parse(curveconfig_xml).getroot()
    conv_root = ET.parse(conventions_xml).getroot()

    available_market_configs = sorted(
        {
            cfg.attrib.get("id", "").strip()
            for cfg in tm_root.findall("./Configuration")
            if cfg.attrib.get("id", "").strip()
        }
    )
    if not available_market_configs:
        available_market_configs = sorted(_legacy_todaysmarket_section_ids(tm_root))
    requested_market_configs = []
    requested_mode_set = {str(x).strip().lower() for x in (requested_modes or []) if str(x).strip()}
    market_param_keys: list[str]
    if requested_mode_set:
        market_param_keys = []
        if "price" in requested_mode_set or "sensi" in requested_mode_set:
            market_param_keys.append("pricing")
        if "xva" in requested_mode_set:
            for key in ("pricing", "simulation"):
                if key not in market_param_keys:
                    market_param_keys.append(key)
    else:
        market_param_keys = list(markets_params.keys())
    for key in market_param_keys:
        value = markets_params.get(key, "").strip()
        if value and value not in requested_market_configs:
            requested_market_configs.append(value)
    curves_cfg = analytics_params.get("curves", {}).get("configuration", "").strip()
    if curves_cfg and curves_cfg not in requested_market_configs:
        requested_market_configs.append(curves_cfg)
    if not requested_market_configs:
        requested_market_configs.append("default")

    missing_requested_market_configs = [
        cfg for cfg in requested_market_configs if cfg not in available_market_configs
    ]
    active_market_configs = (
        available_market_configs if include_all_market_configs else [cfg for cfg in requested_market_configs if cfg in available_market_configs]
    )

    curve_nodes_by_tag: dict[str, dict[str, ET.Element]] = defaultdict(dict)
    for section in list(cc_root):
        section_tag = section.tag
        for curve_node in list(section):
            curve_id = (curve_node.findtext("./CurveId") or "").strip()
            if curve_id:
                curve_nodes_by_tag[section_tag][curve_id] = curve_node

    available_conventions = sorted(
        {
            (node.findtext("./Id") or "").strip()
            for node in list(conv_root)
            if (node.findtext("./Id") or "").strip()
        }
    )
    available_convention_set = set(available_conventions)
    portfolio_path = portfolio_xml if portfolio_xml is not None and portfolio_xml.exists() else None
    relevant_currencies, relevant_indices, relevant_counterparties = _collect_snapshot_relevance(
        portfolio_path,
        analytics_params,
    )
    has_portfolio = portfolio_path is not None

    active_section_ids: dict[str, set[str]] = defaultdict(set)
    missing_section_refs: list[dict[str, str]] = []
    for config_id in active_market_configs:
        for config_child, section_tag, _ in _TODAYSMARKET_OBJECT_META:
            section_id = _resolve_todaysmarket_section_id(
                tm_root,
                config_id,
                config_child,
                section_tag,
            )
            if not section_id:
                continue
            active_section_ids[section_tag].add(section_id)
            if tm_root.find(f"./{section_tag}[@id='{section_id}']") is None:
                missing_section_refs.append(
                    {
                        "configuration": config_id,
                        "section": section_tag,
                        "section_id": section_id,
                    }
                )

    active_curve_ids_by_tag: dict[str, set[str]] = defaultdict(set)
    invalid_curve_specs: list[dict[str, str]] = []
    for _, section_tag, item_tag in _TODAYSMARKET_OBJECT_META:
        for section_id in sorted(active_section_ids.get(section_tag, set())):
            section = tm_root.find(f"./{section_tag}[@id='{section_id}']")
            if section is None:
                continue
            for item in section.findall(f"./{item_tag}"):
                if section_tag == "SwapIndexCurves":
                    continue
                spec = (item.text or "").strip()
                if not spec:
                    continue
                parent_tags, curve_id = _curve_spec_target(spec)
                if parent_tags is None:
                    invalid_curve_specs.append(
                        {
                            "section": section_tag,
                            "section_id": section_id,
                            "item": item_tag,
                            "spec": spec,
                            "reason": "unrecognized curve spec prefix",
                        }
                    )
                    continue
                if not parent_tags:
                    continue
                if curve_id is None:
                    invalid_curve_specs.append(
                        {
                            "section": section_tag,
                            "section_id": section_id,
                            "item": item_tag,
                            "spec": spec,
                            "reason": "could not parse curve id from spec",
                        }
                    )
                    continue
                found = False
                for parent_tag in parent_tags:
                    if curve_id in curve_nodes_by_tag.get(parent_tag, {}):
                        active_curve_ids_by_tag[parent_tag].add(curve_id)
                        found = True
                if not found:
                    invalid_curve_specs.append(
                        {
                            "section": section_tag,
                            "section_id": section_id,
                            "item": item_tag,
                            "spec": spec,
                            "reason": "referenced curve config not found",
                        }
                    )

    quote_scope_curve_ids_by_tag: dict[str, set[str]] = defaultdict(set)
    for section_id in sorted(active_section_ids.get("DiscountingCurves", set())):
        section = tm_root.find(f"./DiscountingCurves[@id='{section_id}']")
        if section is None:
            continue
        selected = [
            node for node in section.findall("./DiscountingCurve")
            if not relevant_currencies or (node.attrib.get("currency", "").strip() in relevant_currencies)
        ]
        for node in selected or section.findall("./DiscountingCurve"):
            spec = (node.text or "").strip()
            parent_tags, curve_id = _curve_spec_target(spec)
            if not parent_tags or curve_id is None:
                continue
            for parent_tag in parent_tags:
                if curve_id in curve_nodes_by_tag.get(parent_tag, {}):
                    quote_scope_curve_ids_by_tag[parent_tag].add(curve_id)
    for section_id in sorted(active_section_ids.get("IndexForwardingCurves", set())):
        section = tm_root.find(f"./IndexForwardingCurves[@id='{section_id}']")
        if section is None:
            continue
        selected = [
            node for node in section.findall("./Index")
            if node.attrib.get("name", "").strip() in relevant_indices
        ]
        if not selected and has_portfolio and not relevant_indices:
            continue
        for node in selected or section.findall("./Index"):
            spec = (node.text or "").strip()
            parent_tags, curve_id = _curve_spec_target(spec)
            if not parent_tags or curve_id is None:
                continue
            for parent_tag in parent_tags:
                if curve_id in curve_nodes_by_tag.get(parent_tag, {}):
                    quote_scope_curve_ids_by_tag[parent_tag].add(curve_id)
    for section_id in sorted(active_section_ids.get("DefaultCurves", set())):
        section = tm_root.find(f"./DefaultCurves[@id='{section_id}']")
        if section is None:
            continue
        selected = [
            node for node in section.findall("./DefaultCurve")
            if node.attrib.get("name", "").strip() in relevant_counterparties
        ]
        if not selected and has_portfolio and not relevant_counterparties:
            continue
        for node in selected:
            spec = (node.text or "").strip()
            parent_tags, curve_id = _curve_spec_target(spec)
            if not parent_tags or curve_id is None:
                continue
            for parent_tag in parent_tags:
                if curve_id in curve_nodes_by_tag.get(parent_tag, {}):
                    quote_scope_curve_ids_by_tag[parent_tag].add(curve_id)
    if not quote_scope_curve_ids_by_tag:
        quote_scope_curve_ids_by_tag = active_curve_ids_by_tag

    used_conventions: set[str] = set()
    required_mandatory_quotes: set[str] = set()
    required_optional_quotes: set[str] = set()
    for section_tag, curve_ids in quote_scope_curve_ids_by_tag.items():
        for curve_id in sorted(curve_ids):
            node = curve_nodes_by_tag.get(section_tag, {}).get(curve_id)
            if node is None:
                continue
            for conv_node in node.findall(".//Conventions"):
                conv_id = (conv_node.text or "").strip()
                if conv_id:
                    used_conventions.add(conv_id)
            for quote_node in node.findall(".//Quotes/Quote"):
                quote = (quote_node.text or "").strip()
                if not quote:
                    continue
                optional = str(quote_node.attrib.get("optional", "")).strip().lower() in {"true", "y", "yes", "1"}
                if optional:
                    required_optional_quotes.add(quote)
                else:
                    required_mandatory_quotes.add(quote)
            for quote_node in node.findall(".//Quotes/CompositeQuote/RateQuote"):
                quote = (quote_node.text or "").strip()
                if quote:
                    required_mandatory_quotes.add(quote)
            for quote_node in node.findall(".//Quotes/CompositeQuote/SpreadQuote"):
                quote = (quote_node.text or "").strip()
                if quote:
                    required_mandatory_quotes.add(quote)

    missing_conventions = sorted(used_conventions - available_convention_set)

    market_quotes_by_date = _load_ore_csv_keys_by_date(market_data_file)
    asof_market_quotes = market_quotes_by_date.get(asof_date, set())
    missing_mandatory_quotes = sorted(required_mandatory_quotes - asof_market_quotes)
    missing_optional_quotes = sorted(required_optional_quotes - asof_market_quotes)

    overlaps: list[dict[str, str]] = []
    yield_ids = {
        section.attrib.get("id", "").strip()
        for section in tm_root.findall("./YieldCurves")
        if section.attrib.get("id", "").strip()
    }
    index_ids = {
        section.attrib.get("id", "").strip()
        for section in tm_root.findall("./IndexForwardingCurves")
        if section.attrib.get("id", "").strip()
    }
    for shared_id in sorted(yield_ids & index_ids):
        y_section = tm_root.find(f"./YieldCurves[@id='{shared_id}']")
        i_section = tm_root.find(f"./IndexForwardingCurves[@id='{shared_id}']")
        if y_section is None or i_section is None:
            continue
        yield_names = {
            node.attrib.get("name", "").strip()
            for node in y_section.findall("./YieldCurve")
            if node.attrib.get("name", "").strip()
        }
        index_names = {
            node.attrib.get("name", "").strip()
            for node in i_section.findall("./Index")
            if node.attrib.get("name", "").strip()
        }
        for name in sorted(yield_names & index_names):
            overlaps.append({"id": shared_id, "name": name})

    fx_pairs_with_both_directions = []
    fx_quote_pairs = sorted(q for q in asof_market_quotes if q.startswith("FX/RATE/"))
    fx_seen: set[tuple[str, str]] = set()
    for key in fx_quote_pairs:
        parts = key.split("/")
        if len(parts) != 4:
            continue
        c1, c2 = parts[2], parts[3]
        canonical = tuple(sorted((c1, c2)))
        if canonical in fx_seen:
            continue
        inverse = f"FX/RATE/{c2}/{c1}"
        if inverse in asof_market_quotes and c1 != c2:
            dominant = _fx_dominance(c1, c2)
            kept = f"FX/RATE/{dominant[:3]}/{dominant[3:]}"
            dropped = inverse if kept == key else key
            fx_pairs_with_both_directions.append(
                {
                    "pair": f"{canonical[0]}/{canonical[1]}",
                    "dominant": dominant,
                    "kept": kept,
                    "dropped": dropped,
                }
            )
            fx_seen.add(canonical)

    today_fixing_count = 0
    if fixing_data_file is not None and fixing_data_file.exists():
        fixing_keys_by_date = _load_ore_csv_keys_by_date(fixing_data_file)
        today_fixing_count = len(fixing_keys_by_date.get(asof_date, set()))

    issues: list[str] = []
    action_items: list[dict[str, object]] = []
    if missing_requested_market_configs:
        issues.append(f"missing todaysmarket configurations: {missing_requested_market_configs}")
        action_items.append(
            {
                "code": "missing_market_configurations",
                "severity": "error",
                "what_failed": "Some market configurations requested by ore.xml are not defined in todaysmarket.xml.",
                "what_to_fix": "Add the missing <Configuration id=\"...\"> blocks to todaysmarket.xml or change the Markets/Parameter values in ore.xml to an existing configuration id.",
                "where_to_fix": [str(ore_xml), str(todaysmarket_xml)],
                "details": missing_requested_market_configs,
            }
        )
    if missing_section_refs:
        issues.append("some active todaysmarket section ids are referenced but not defined")
        action_items.append(
            {
                "code": "missing_todaysmarket_sections",
                "severity": "error",
                "what_failed": "An active configuration points to a todaysmarket section id that does not exist.",
                "what_to_fix": "Create the missing section block in todaysmarket.xml or change the corresponding *Id field in the active configuration to an existing section id.",
                "where_to_fix": [str(todaysmarket_xml)],
                "details": missing_section_refs,
            }
        )
    if invalid_curve_specs:
        issues.append("some active todaysmarket curve specs do not resolve to curve configurations")
        action_items.append(
            {
                "code": "unresolved_curve_specs",
                "severity": "error",
                "what_failed": "Some specs in todaysmarket.xml point to curve ids that are not present in curveconfig.xml.",
                "what_to_fix": "Either add the missing curve configuration to curveconfig.xml or change the spec in todaysmarket.xml so it points at a real CurveId.",
                "where_to_fix": [str(todaysmarket_xml), str(curveconfig_xml)],
                "details": invalid_curve_specs,
            }
        )
    if missing_conventions:
        issues.append("some active curve-config convention ids are missing")
        action_items.append(
            {
                "code": "missing_conventions",
                "severity": "error",
                "what_failed": "Active curve configs reference convention ids that do not exist in conventions.xml.",
                "what_to_fix": "Add these convention ids to conventions.xml or update the <Conventions> fields in curveconfig.xml to use ids that already exist.",
                "where_to_fix": [str(curveconfig_xml), str(conventions_xml)],
                "details": missing_conventions,
            }
        )
    if missing_mandatory_quotes:
        issues.append("some active mandatory curve-config quotes are missing on the asof date")
        action_items.append(
            {
                "code": "missing_mandatory_quotes",
                "severity": "error",
                "what_failed": "The active curve build requests mandatory quote ids that are not present in the market data on the asof date.",
                "what_to_fix": "Add these quote ids for the asof date to the market data file, or change the active curve configuration so it stops requesting them, or mark genuinely optional quotes as optional in curveconfig.xml.",
                "where_to_fix": [str(curveconfig_xml), str(market_data_file)],
                "details": missing_mandatory_quotes[:50],
                "detail_count": len(missing_mandatory_quotes),
            }
        )
    if overlaps:
        issues.append("yield and index curve aliases overlap inside an active todaysmarket id")
        action_items.append(
            {
                "code": "yield_index_alias_overlap",
                "severity": "error",
                "what_failed": "The same alias name is used in both YieldCurves and IndexForwardingCurves for the same todaysmarket id.",
                "what_to_fix": "Rename either the YieldCurve @name or the Index @name in todaysmarket.xml so the alias only appears once per id.",
                "where_to_fix": [str(todaysmarket_xml)],
                "details": overlaps,
            }
        )
    if today_fixing_count > 0 and not imply_todays_fixings:
        issues.append("asof-date fixings are present but implyTodaysFixings is disabled")
        action_items.append(
            {
                "code": "todays_fixings_ignored",
                "severity": "warning",
                "what_failed": "The fixing file contains asof-date fixings, but ORE is configured not to use today's fixings.",
                "what_to_fix": "Set Setup/implyTodaysFixings to Y in ore.xml if those asof-date fixings should be consumed, or remove them from the fixing file if they are not intentional.",
                    "where_to_fix": [
                        str(ore_xml),
                        str(fixing_data_file)
                        if (fixing_data_file is not None and fixing_data_file.exists())
                        else str(ore_xml),
                    ],
                "details": {"asof_date": asof_date, "today_fixing_count": today_fixing_count},
            }
        )
    if fx_pairs_with_both_directions:
        action_items.append(
            {
                "code": "fx_dominance_notice",
                "severity": "info",
                "what_failed": "Both FX directions are present for some pairs, so ORE will keep only the dominant orientation internally.",
                "what_to_fix": "If you want a cleaner input set, keep only the dominant FX direction shown here in the market data file.",
                "where_to_fix": [str(market_data_file)],
                "details": fx_pairs_with_both_directions,
            }
        )

    checks = {
        "market_configurations_exist": not missing_requested_market_configs,
        "referenced_todaysmarket_sections_exist": not missing_section_refs,
        "curve_specs_resolve": not invalid_curve_specs,
        "conventions_exist": not missing_conventions,
        "quotes_exist_for_asof": not missing_mandatory_quotes,
        "yield_index_names_distinct": not overlaps,
    }

    return {
        "summary": {
            "ore_xml_path": str(ore_xml),
            "asof_date": asof_date,
            "selected_market_configs": active_market_configs,
            "market_contexts": dict(markets_params),
        },
        "files": {
            "curveconfig_xml": str(curveconfig_xml),
            "conventions_xml": str(conventions_xml),
            "todaysmarket_xml": str(todaysmarket_xml),
            "market_data_file": str(market_data_file),
            "fixing_data_file": str(fixing_data_file) if (fixing_data_file is not None and fixing_data_file.exists()) else None,
            "portfolio_xml": str(portfolio_xml) if (portfolio_xml is not None and portfolio_xml.exists()) else None,
        },
        "market_configurations": {
            "requested": requested_market_configs,
            "available": available_market_configs,
            "missing_requested": missing_requested_market_configs,
            "valid": not missing_requested_market_configs,
        },
        "todaysmarket_sections": {
            "missing_references": missing_section_refs,
            "valid": not missing_section_refs,
        },
        "curve_specs": {
            "active_curve_ids_by_section": {k: sorted(v) for k, v in sorted(active_curve_ids_by_tag.items())},
            "quote_scope_curve_ids_by_section": {k: sorted(v) for k, v in sorted(quote_scope_curve_ids_by_tag.items())},
            "invalid": invalid_curve_specs,
            "valid": not invalid_curve_specs,
        },
        "conventions": {
            "used_ids": sorted(used_conventions),
            "missing_ids": missing_conventions,
            "valid": not missing_conventions,
        },
        "quotes": {
            "mandatory_required_count": len(required_mandatory_quotes),
            "optional_required_count": len(required_optional_quotes),
            "asof_quote_count": len(asof_market_quotes),
            "missing_mandatory": missing_mandatory_quotes,
            "missing_optional": missing_optional_quotes,
            "valid": not missing_mandatory_quotes,
        },
        "todaysmarket_names": {
            "yield_index_overlaps": overlaps,
            "distinct": not overlaps,
        },
        "fx_dominance": {
            "pairs_with_both_directions": fx_pairs_with_both_directions,
            "pair_count_with_both_directions": len(fx_pairs_with_both_directions),
        },
        "fixings": {
            "imply_todays_fixings": imply_todays_fixings,
            "today_fixing_count": today_fixing_count,
            "potential_issue": bool(today_fixing_count > 0 and not imply_todays_fixings),
        },
        "checks": checks,
        "issues": issues,
        "action_items": action_items,
        "input_links_valid": bool(all(checks.values())),
    }


def ore_input_validation_dataframe(report: Dict[str, object]):
    """Convert ``validate_ore_input_snapshot()`` output into a flat DataFrame."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required for ore_input_validation_dataframe()") from exc

    rows = []
    for section in (
        "market_configurations",
        "todaysmarket_sections",
        "curve_specs",
        "conventions",
        "quotes",
        "todaysmarket_names",
        "fixings",
        "checks",
    ):
        payload = report.get(section, {})
        if isinstance(payload, dict):
            for key, value in payload.items():
                rows.append({"section": section, "field": key, "value": value})
    for idx, item in enumerate(report.get("action_items", [])):
        rows.append({"section": "action_items", "field": f"{idx}:code", "value": item.get("code")})
        rows.append({"section": "action_items", "field": f"{idx}:severity", "value": item.get("severity")})
        rows.append({"section": "action_items", "field": f"{idx}:what_failed", "value": item.get("what_failed")})
        rows.append({"section": "action_items", "field": f"{idx}:what_to_fix", "value": item.get("what_to_fix")})
        rows.append({"section": "action_items", "field": f"{idx}:where_to_fix", "value": item.get("where_to_fix")})
    return pd.DataFrame(rows, columns=["section", "field", "value"])


def validate_xva_snapshot_dataclasses(snapshot) -> Dict[str, object]:
    """Validate an in-memory XVASnapshot-style dataclass object.

    This is intended for snapshots from ``native_xva_interface.dataclasses``
    or compatible in-memory objects with the same attribute layout.
    """
    market = snapshot.market
    fixings = snapshot.fixings
    portfolio = snapshot.portfolio
    config = snapshot.config
    netting = getattr(snapshot, "netting", None)
    collateral = getattr(snapshot, "collateral", None)

    quote_keys = [getattr(q, "key", "") for q in market.raw_quotes]
    quote_key_dates = [(getattr(q, "date", ""), getattr(q, "key", "")) for q in market.raw_quotes]
    quote_duplicate_count = len(quote_key_dates) - len(set(quote_key_dates))

    trade_ids = [t.trade_id for t in portfolio.trades]
    trade_counterparties = {t.counterparty for t in portfolio.trades}
    trade_netting_sets = {t.netting_set for t in portfolio.trades}
    defined_netting_sets = set((netting.netting_sets or {}).keys()) if netting is not None else set()
    collateral_netting_sets = {
        b.netting_set_id for b in (collateral.balances if collateral is not None else ())
    }
    supported_metrics = {"CVA", "DVA", "FVA", "MVA"}
    analytics = tuple(config.analytics)
    invalid_metrics = sorted(m for m in analytics if m not in supported_metrics)
    market_quote_dates = sorted({q.date for q in market.raw_quotes})
    fixing_dates = sorted({p.date for p in fixings.points})

    asof_consistent = market.asof == config.asof
    quote_dates_match_asof = all(q.date == market.asof for q in market.raw_quotes)
    fixing_dates_not_after_asof = all(p.date <= config.asof for p in fixings.points)
    analytics_supported = bool(analytics) and not invalid_metrics
    trade_ids_unique = len(trade_ids) == len(set(trade_ids))
    netting_sets_defined = not trade_netting_sets or trade_netting_sets.issubset(defined_netting_sets) or not defined_netting_sets
    collateral_matches_netting = not collateral_netting_sets or collateral_netting_sets.issubset(
        defined_netting_sets or trade_netting_sets
    )

    issues: list[str] = []
    action_items: list[dict[str, object]] = []
    if not asof_consistent:
        issues.append("market.asof and config.asof do not match")
        action_items.append(
            {
                "code": "asof_mismatch",
                "severity": "error",
                "what_failed": "The market asof date and config asof date do not match.",
                "what_to_fix": "Set snapshot.market.asof and snapshot.config.asof to the same date before running validation or pricing.",
                "where_to_fix": ["snapshot.market.asof", "snapshot.config.asof"],
                "details": {"market_asof": market.asof, "config_asof": config.asof},
            }
        )
    if not quote_dates_match_asof:
        issues.append("some market quotes are not dated on the market asof")
        action_items.append(
            {
                "code": "quote_date_mismatch",
                "severity": "error",
                "what_failed": "Some market quotes carry a date different from snapshot.market.asof.",
                "what_to_fix": "Either restamp those MarketQuote.date values to the snapshot asof or move them into an in-memory snapshot whose asof matches the quote date.",
                "where_to_fix": ["snapshot.market.raw_quotes[*].date"],
                "details": market_quote_dates,
            }
        )
    if quote_duplicate_count > 0:
        issues.append("duplicate market quote (date, key) entries are present")
        action_items.append(
            {
                "code": "duplicate_market_quotes",
                "severity": "error",
                "what_failed": "There are duplicate market quotes with the same (date, key) pair.",
                "what_to_fix": "Deduplicate snapshot.market.raw_quotes so each (date, key) appears once.",
                "where_to_fix": ["snapshot.market.raw_quotes"],
                "details": {"duplicate_count": quote_duplicate_count},
            }
        )
    if not fixing_dates_not_after_asof:
        issues.append("some fixings are dated after the snapshot asof")
        action_items.append(
            {
                "code": "fixings_after_asof",
                "severity": "error",
                "what_failed": "Some fixing dates are later than the snapshot asof date.",
                "what_to_fix": "Remove future fixings or move the snapshot asof forward so the fixings are historical or same-day.",
                "where_to_fix": ["snapshot.fixings.points[*].date", "snapshot.config.asof"],
                "details": fixing_dates,
            }
        )
    if not analytics_supported:
        issues.append("config.analytics contains unsupported metrics or is empty")
        action_items.append(
            {
                "code": "unsupported_analytics",
                "severity": "error",
                "what_failed": "The analytics tuple contains unsupported metric names or no metrics at all for the Python-native runtime.",
                "what_to_fix": "Use only supported Python-native metrics: CVA, DVA, FVA, MVA.",
                "where_to_fix": ["snapshot.config.analytics"],
                "details": {"invalid": invalid_metrics, "requested": list(analytics)},
            }
        )
    if not trade_ids_unique:
        issues.append("portfolio trade ids are not unique")
        action_items.append(
            {
                "code": "duplicate_trade_ids",
                "severity": "error",
                "what_failed": "More than one trade uses the same trade_id.",
                "what_to_fix": "Give each trade a unique trade_id in snapshot.portfolio.trades.",
                "where_to_fix": ["snapshot.portfolio.trades[*].trade_id"],
                "details": trade_ids,
            }
        )
    if not netting_sets_defined and defined_netting_sets:
        issues.append("some trade netting sets are missing from netting config")
        action_items.append(
            {
                "code": "missing_netting_sets",
                "severity": "error",
                "what_failed": "Some trades reference netting sets that are not defined in snapshot.netting.netting_sets.",
                "what_to_fix": "Add the missing NettingSet objects to snapshot.netting.netting_sets or change the trade netting_set values to an existing key.",
                "where_to_fix": ["snapshot.portfolio.trades[*].netting_set", "snapshot.netting.netting_sets"],
                "details": sorted(trade_netting_sets - defined_netting_sets),
            }
        )
    if not collateral_matches_netting:
        issues.append("some collateral balances reference unknown netting sets")
        action_items.append(
            {
                "code": "unknown_collateral_netting_sets",
                "severity": "error",
                "what_failed": "Some collateral balances reference netting sets that do not exist in the snapshot netting/trade set.",
                "what_to_fix": "Change CollateralBalance.netting_set_id to a real trade/netting-set id or add the missing netting set definition.",
                "where_to_fix": ["snapshot.collateral.balances[*].netting_set_id", "snapshot.netting.netting_sets"],
                "details": sorted(collateral_netting_sets - (defined_netting_sets or trade_netting_sets)),
            }
        )

    checks = {
        "asof_consistent": asof_consistent,
        "quote_dates_match_asof": quote_dates_match_asof,
        "fixing_dates_not_after_asof": fixing_dates_not_after_asof,
        "analytics_supported": analytics_supported,
        "trade_ids_unique": trade_ids_unique,
        "netting_sets_defined": netting_sets_defined,
        "collateral_matches_netting": collateral_matches_netting,
    }

    return {
        "summary": {
            "asof": config.asof,
            "base_currency": config.base_currency,
            "source_mode": getattr(getattr(config, "source_meta", None), "origin", "dataclass"),
            "analytics": list(analytics),
            "trade_count": len(portfolio.trades),
            "quote_count": len(market.raw_quotes),
            "fixing_count": len(fixings.points),
            "counterparties": sorted(trade_counterparties),
            "netting_sets": sorted(trade_netting_sets),
        },
        "market": {
            "market_asof": market.asof,
            "config_asof": config.asof,
            "quote_dates": market_quote_dates,
            "quote_duplicate_count": quote_duplicate_count,
            "quote_key_count": len(set(quote_keys)),
        },
        "fixings": {
            "dates": fixing_dates,
            "count": len(fixings.points),
        },
        "portfolio": {
            "trade_ids": trade_ids,
            "counterparties": sorted(trade_counterparties),
            "netting_sets": sorted(trade_netting_sets),
        },
        "netting": {
            "defined_netting_sets": sorted(defined_netting_sets),
            "missing_trade_netting_sets": sorted(trade_netting_sets - defined_netting_sets) if defined_netting_sets else [],
        },
        "collateral": {
            "balance_netting_sets": sorted(collateral_netting_sets),
            "unknown_balance_netting_sets": sorted(collateral_netting_sets - (defined_netting_sets or trade_netting_sets)),
        },
        "analytics": {
            "requested": list(analytics),
            "invalid": invalid_metrics,
        },
        "checks": checks,
        "issues": issues,
        "action_items": action_items,
        "snapshot_valid": bool(all(checks.values()) and not issues),
    }


def xva_snapshot_validation_dataframe(report: Dict[str, object]):
    """Convert ``validate_xva_snapshot_dataclasses()`` output into a flat DataFrame."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required for xva_snapshot_validation_dataframe()") from exc

    rows = []
    for section in ("market", "fixings", "portfolio", "netting", "collateral", "analytics", "checks"):
        payload = report.get(section, {})
        if isinstance(payload, dict):
            for key, value in payload.items():
                rows.append({"section": section, "field": key, "value": value})
    for idx, item in enumerate(report.get("action_items", [])):
        rows.append({"section": "action_items", "field": f"{idx}:code", "value": item.get("code")})
        rows.append({"section": "action_items", "field": f"{idx}:severity", "value": item.get("severity")})
        rows.append({"section": "action_items", "field": f"{idx}:what_failed", "value": item.get("what_failed")})
        rows.append({"section": "action_items", "field": f"{idx}:what_to_fix", "value": item.get("what_to_fix")})
        rows.append({"section": "action_items", "field": f"{idx}:where_to_fix", "value": item.get("where_to_fix")})
    return pd.DataFrame(rows, columns=["section", "field", "value"])


def extract_discount_factors_by_currency(
    ore_xml_path: str | Path,
    configuration_id: Optional[str] = None,
) -> Dict[str, Dict[str, object]]:
    """Extract explicit discount-factor pillars for all configured currencies.

    Returns a JSON-friendly dictionary keyed by currency:
      {
        "USD": {
          "curve_id": "Yield/USD/USD-OIS",
          "source_column": "USD-OIS",
          "asof_date": "2016-02-05",
          "times": [...],
          "dfs": [...],
          "calendar_dates": [...]
        },
        ...
      }
    """
    ore_xml, run_dir, input_dir = _resolve_case_dirs(ore_xml_path)
    ore_root = ET.parse(ore_xml).getroot()
    setup_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Setup/Parameter")
    }

    asof_date = setup_params.get("asofDate", "")
    if not asof_date:
        raise ValueError(f"Missing Setup/asofDate in {ore_xml}")

    output_path = _resolve_output_ore_path(setup_params.get("outputPath", "Output"), run_dir)
    curves_csv = output_path / "curves.csv"
    if not curves_csv.exists():
        raise FileNotFoundError(f"ORE output file not found (run ORE first): {curves_csv}")

    simulation_analytic = ore_root.find("./Analytics/Analytic[@type='simulation']")
    if simulation_analytic is not None:
        simulation_params = {
            n.attrib.get("name", ""): (n.text or "").strip()
            for n in simulation_analytic.findall("./Parameter")
        }
        simulation_xml = _resolve_ore_path(simulation_params.get("simulationConfigFile", "simulation.xml"), input_dir)
        if not simulation_xml.exists():
            raise FileNotFoundError(f"simulation xml not found: {simulation_xml}")
        simulation_root = ET.parse(simulation_xml).getroot()
        model_day_counter = _normalize_day_counter_name(
            (simulation_root.findtext("./DayCounter") or "A365F").strip()
        )
    else:
        model_day_counter = "A365F"

    todaysmarket_rel = setup_params.get("marketConfigFile", "../../Input/todaysmarket.xml")
    todaysmarket_xml = _resolve_ore_path(todaysmarket_rel, input_dir)
    if not todaysmarket_xml.exists():
        raise FileNotFoundError(f"todaysmarket.xml not found: {todaysmarket_xml}")
    tm_root = ET.parse(todaysmarket_xml).getroot()

    if configuration_id is None:
        curves_analytic = ore_root.find("./Analytics/Analytic[@type='curves']")
        if curves_analytic is not None:
            cfg_params = {
                n.attrib.get("name", ""): (n.text or "").strip()
                for n in curves_analytic.findall("./Parameter")
            }
            configuration_id = cfg_params.get("configuration", "default")
        else:
            configuration_id = "default"

    mappings = _resolve_discount_columns_by_currency(tm_root, configuration_id)
    unique_columns = [v["source_column"] for v in mappings.values()]
    curve_data = _load_ore_discount_pairs_by_columns_with_day_counter(
        str(curves_csv), unique_columns, asof_date=asof_date, day_counter=model_day_counter
    )

    result: Dict[str, Dict[str, object]] = {}
    for ccy, meta in sorted(mappings.items()):
        dates, times, dfs = curve_data[meta["source_column"]]
        payload = CurveDFPayload(
            ccy=ccy,
            curve_id=meta["curve_id"],
            source_column=meta["source_column"],
            asof_date=asof_date,
            day_counter=model_day_counter,
            times=times,
            dfs=dfs,
            calendar_dates=dates,
        )
        result[ccy] = payload.to_dict()
    return result


def discount_factors_to_dataframe(
    discount_factors_by_ccy: Dict[str, Dict[str, object]],
):
    """Convert dict payload into a long-form DataFrame.

    Output columns: ccy, curve_id, time, df, asof_date, source_column
    """
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for discount_factors_to_dataframe()"
        ) from exc

    rows = []
    for ccy, payload in discount_factors_by_ccy.items():
        times = payload.get("times", [])
        dfs = payload.get("dfs", [])
        if len(times) != len(dfs):
            raise ValueError(f"times/dfs length mismatch for currency '{ccy}'")
        for t, df in zip(times, dfs):
            rows.append(
                {
                    "ccy": ccy,
                    "curve_id": payload.get("curve_id", ""),
                    "time": float(t),
                    "df": float(df),
                    "asof_date": payload.get("asof_date", ""),
                    "source_column": payload.get("source_column", ""),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=["ccy", "curve_id", "time", "df", "asof_date", "source_column"]
        )
    df = pd.DataFrame(rows)
    return df.sort_values(["ccy", "time"]).reset_index(drop=True)


def dump_discount_factors_json(
    ore_xml_path: str | Path,
    configuration_id: Optional[str] = None,
    indent: int = 2,
) -> str:
    """Convenience helper for CLI/json workflows."""
    payload = extract_discount_factors_by_currency(
        ore_xml_path=ore_xml_path,
        configuration_id=configuration_id,
    )
    return json.dumps(payload, indent=indent, sort_keys=True)


def _curve_spec_target(spec: str) -> tuple[Optional[tuple[str, ...]], Optional[str]]:
    parts = [p.strip() for p in str(spec).split("/") if p.strip()]
    if not parts:
        return None, None
    prefix = parts[0]
    parent_tags = _SPEC_PREFIX_TO_CURVECONFIG_TAGS.get(prefix)
    if parent_tags is None:
        return None, None
    if not parent_tags:
        return parent_tags, None
    if len(parts) < 2:
        return parent_tags, None
    return parent_tags, parts[-1]


def _collect_snapshot_relevance(
    portfolio_xml: Optional[Path],
    analytics_params: dict[str, dict[str, str]],
) -> tuple[set[str], set[str], set[str]]:
    currencies: set[str] = set()
    indices: set[str] = set()
    counterparties: set[str] = set()
    for analytic in analytics_params.values():
        base_ccy = (analytic.get("baseCurrency") or "").strip()
        if base_ccy:
            currencies.add(base_ccy)
        for key in ("cvaName", "dvaName"):
            name = (analytic.get(key) or "").strip()
            if name:
                counterparties.add(name)
    if portfolio_xml is None or not portfolio_xml.exists():
        return currencies, indices, counterparties

    root = ET.parse(portfolio_xml).getroot()
    for node in root.findall(".//Envelope/CounterParty"):
        value = (node.text or "").strip()
        if value:
            counterparties.add(value)
    for node in root.findall(".//FloatingLegData/Index"):
        value = (node.text or "").strip()
        if value:
            indices.add(value)
    for xpath in (
        ".//Currency",
        ".//PayCurrency",
        ".//ReceiveCurrency",
        ".//BoughtCurrency",
        ".//SoldCurrency",
    ):
        for node in root.findall(xpath):
            value = (node.text or "").strip()
            if value and len(value) == 3 and value.isalpha():
                currencies.add(value.upper())
    return currencies, indices, counterparties


def _split_ore_loader_line(line: str) -> list[str]:
    return [tok for tok in re.split(r"[,;\t ]+", line.strip()) if tok]


def _load_ore_csv_keys_by_date(path: Path) -> dict[str, set[str]]:
    by_date: dict[str, set[str]] = defaultdict(set)
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = _split_ore_loader_line(line)
            if len(tokens) < 3:
                continue
            try:
                date_key = _normalize_date_input(tokens[0]).isoformat()
            except ValueError:
                date_key = tokens[0]
            by_date[date_key].add(tokens[1])
    return by_date


def _fx_dominance(ccy1: str, ccy2: str) -> str:
    if ccy1 == ccy2:
        return ccy1 + ccy2
    dominance = list(_FX_DOMINANCE_ORDER)
    try:
        p1 = dominance.index(ccy1)
    except ValueError:
        p1 = None
    try:
        p2 = dominance.index(ccy2)
    except ValueError:
        p2 = None
    if p1 is not None and p2 is not None:
        return ccy1 + ccy2 if p1 < p2 else ccy2 + ccy1
    if p1 is None and p2 is None:
        return ccy1 + ccy2
    if ccy1 == "JPY":
        return ccy2 + ccy1
    if ccy2 == "JPY":
        return ccy1 + ccy2
    return ccy1 + ccy2 if p1 is not None else ccy2 + ccy1


def extract_market_instruments_by_currency(
    ore_xml_path: str | Path,
    instrument_types: tuple[str, ...] = ("ZERO", "MM", "IR_SWAP"),
) -> Dict[str, Dict[str, object]]:
    """Extract ORE market instruments grouped by currency for quick external fitting.

    The output is JSON-friendly and includes instrument-level details.
    """
    _, asof_date, market_data_file, _, _ = _resolve_ore_run_files(ore_xml_path)
    if not market_data_file.exists():
        raise FileNotFoundError(f"market data file not found: {market_data_file}")

    allowed = {x.upper() for x in instrument_types}
    grouped: Dict[str, list[Dict[str, object]]] = defaultdict(list)
    with open(market_data_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) < 3:
                continue
            key = toks[1].strip()
            try:
                quote = float(toks[2])
            except ValueError:
                continue
            parsed = _parse_market_instrument_key(key, asof_date=asof_date)
            if parsed is None:
                continue
            instrument_type = str(parsed["instrument_type"]).upper()
            if instrument_type not in allowed and not (instrument_type.endswith("_FUTURE") and "FUTURE" in allowed):
                continue
            grouped[parsed["ccy"]].append(_build_instrument_record(asof_date, parsed, key, quote))

    out: Dict[str, Dict[str, object]] = {}
    for ccy, instruments in sorted(grouped.items()):
        by_type: Dict[str, int] = {}
        for x in instruments:
            t = str(x["instrument_type"])
            by_type[t] = by_type.get(t, 0) + 1
        out[ccy] = {
            "asof_date": asof_date,
            "instrument_count": len(instruments),
            "instrument_counts_by_type": by_type,
            "instruments": sorted(instruments, key=lambda x: (float(x["maturity"]), str(x["instrument_type"]))),
        }
    return out


def fit_configured_curves_from_quote_inputs(
    asof_date: str,
    market_quotes: Sequence[object],
    todaysmarket_xml: str,
    curveconfig_xml: str,
    *,
    configuration_id: str,
    currencies: Sequence[str],
    forward_tenors: Mapping[str, Sequence[str]] | None = None,
    conventions_xml: str | None = None,
) -> Dict[str, object]:
    """Bootstrap active discount and forwarding curves from raw quotes.

    The bounded native Python implementation supports EUR via the existing
    helper path and the USD1D/USD3M and GBP1D/GBP6M dependency chains. Every
    selected curve follows its CurveId and DiscountCurve references from the
    active ORE market configuration. Unsupported IDs fail explicitly.
    """
    try:
        import QuantLib as ql
    except Exception as exc:
        raise RuntimeError("QuantLib is required for configured ORE curve fitting") from exc

    tm_root = ET.fromstring(todaysmarket_xml)
    cc_root = ET.fromstring(curveconfig_xml)
    cfg = tm_root.find(f"./Configuration[@id='{configuration_id}']")
    if cfg is None:
        raise ValueError(f"todaysmarket configuration '{configuration_id}' not found")
    quote_values: Dict[str, float] = {}
    for quote in market_quotes:
        if isinstance(quote, Mapping):
            key, value = quote.get("key", ""), quote.get("value", 0.0)
        else:
            key, value = getattr(quote, "key", ""), getattr(quote, "value", 0.0)
        quote_values[str(key).strip()] = float(value)

    active_discount_ids: Dict[str, str] = {}
    discount_section_id = (
        cfg.findtext("./DiscountingCurvesId")
        or cfg.findtext("./YieldCurvesId")
        or "default"
    ).strip()
    discount_section = tm_root.find(f"./DiscountingCurves[@id='{discount_section_id}']")
    if discount_section is None:
        raise ValueError(f"discounting curves '{discount_section_id}' not found")
    requested = {str(x).upper() for x in currencies}
    for node in discount_section.findall("./DiscountingCurve"):
        ccy = (node.get("currency") or "").strip().upper()
        if ccy in requested:
            parts = [x for x in (node.text or "").strip().split("/") if x]
            if len(parts) < 3 or parts[0] != "Yield":
                raise ValueError(f"unsupported discount curve mapping for {ccy}: {node.text!r}")
            active_discount_ids[ccy] = parts[-1]
    missing_ccy = requested - set(active_discount_ids)
    if missing_ccy:
        raise ValueError(f"active configuration has no discount curve for {sorted(missing_ccy)}")

    curve_nodes = {
        (node.findtext("./CurveId") or "").strip(): node
        for node in cc_root.findall("./YieldCurves/YieldCurve")
        if (node.findtext("./CurveId") or "").strip()
    }
    selected_ids = set(active_discount_ids.values())
    forward_ids: Dict[tuple[str, str], str] = {}
    fwd_section_id = (
        cfg.findtext("./IndexForwardingCurvesId")
        or cfg.findtext("./YieldCurvesId")
        or "default"
    ).strip()
    fwd_section = tm_root.find(f"./IndexForwardingCurves[@id='{fwd_section_id}']")
    if forward_tenors and fwd_section is not None:
        for node in fwd_section.findall("./Index"):
            name = (node.get("name") or "").strip().upper()
            parts = [x for x in (node.text or "").strip().split("/") if x]
            if len(parts) < 3 or parts[0] != "Yield":
                continue
            for ccy, tenors in forward_tenors.items():
                ccy = str(ccy).upper()
                for tenor in tenors:
                    if name.startswith(ccy + "-") and name.endswith("-" + str(tenor).upper()):
                        forward_ids[(ccy, str(tenor).upper())] = parts[-1]
                        selected_ids.add(parts[-1])
    for ccy, tenors in (forward_tenors or {}).items():
        for tenor in tenors:
            if (str(ccy).upper(), str(tenor).upper()) not in forward_ids:
                raise ValueError(f"no active forwarding curve for {ccy} {tenor}")

    pending_ids = set(selected_ids)
    dependency_tags = (
        "DiscountCurve",
        "ProjectionCurveDomestic",
        "ProjectionCurveForeign",
        "ProjectionCurvePay",
        "ProjectionCurveReceive",
    )
    while True:
        additions: set[str] = set()
        for cid in pending_ids:
            node = curve_nodes.get(cid)
            if node is None:
                continue
            for tag in dependency_tags:
                for dependency_node in node.findall(f"./{tag}") + node.findall(f"./Segments//{tag}"):
                    dependency = (dependency_node.text or "").strip().split("/")[-1]
                    if dependency and dependency != cid and dependency in curve_nodes:
                        additions.add(dependency)
        additions -= pending_ids
        if not additions:
            break
        pending_ids.update(additions)
    missing_ids = pending_ids - set(curve_nodes)
    if missing_ids:
        raise ValueError(f"curveconfig.xml is missing active CurveIds: {sorted(missing_ids)}")

    payloads: Dict[str, Dict[str, object]] = {}
    for curve_id in pending_ids:
        node = curve_nodes[curve_id]
        keys = sorted({(q.text or "").strip() for q in node.findall(".//Quotes/Quote") if (q.text or "").strip()})
        missing = [key for key in keys if key not in quote_values]
        if missing:
            raise ValueError(f"curve {curve_id} is missing configured raw quotes: {missing[:6]}")
        cross_segments: list[Dict[str, object]] = []
        cross_quote_keys: set[str] = set()
        for segment in node.findall("./Segments/CrossCurrency"):
            segment_quotes = [
                {"key": (q.text or "").strip(), "value": quote_values[(q.text or "").strip()]}
                for q in segment.findall("./Quotes/Quote")
                if (q.text or "").strip()
            ]
            cross_quote_keys.update(str(q["key"]) for q in segment_quotes)
            cross_segments.append(
                {
                    "type": (segment.findtext("./Type") or "").strip(),
                    "conventions": (segment.findtext("./Conventions") or "").strip(),
                    "discount_curve_id": (segment.findtext("./DiscountCurve") or "").strip().split("/")[-1],
                    "spot_rate": (segment.findtext("./SpotRate") or "").strip(),
                    "projection_curve_domestic": (segment.findtext("./ProjectionCurveDomestic") or "").strip().split("/")[-1],
                    "projection_curve_foreign": (segment.findtext("./ProjectionCurveForeign") or "").strip().split("/")[-1],
                    "quotes": segment_quotes,
                }
            )
        instruments: list[Dict[str, object]] = []
        unsupported: list[str] = []
        for key in keys:
            if key in cross_quote_keys:
                continue
            parsed = _parse_market_instrument_key(key)
            if parsed is None:
                unsupported.append(key)
            else:
                instruments.append(_build_instrument_record(asof_date, parsed, key, quote_values[key]))
        if unsupported:
            raise NotImplementedError(f"curve {curve_id} uses unsupported quote instruments: {unsupported[:6]}")
        payloads[curve_id] = {
            "curve_id": curve_id,
            "currency": (node.findtext("./Currency") or "").strip().upper(),
            "discount_curve_id": (node.findtext("./DiscountCurve") or "").strip(),
            "interpolation_variable": (node.findtext("./InterpolationVariable") or "Discount").strip(),
            "interpolation_method": (node.findtext("./InterpolationMethod") or "LogLinear").strip(),
            "yield_curve_day_counter": (node.findtext("./YieldCurveDayCounter") or "").strip(),
            "instruments": instruments,
            "node": node,
            "cross_currency_segments": cross_segments,
            "zero_conventions_id": next(
                (
                    (segment.findtext("./Conventions") or "").strip()
                    for segment in node.findall("./Segments/Direct")
                    if (segment.findtext("./Type") or "").strip().lower() == "zero"
                ),
                "",
            ),
        }

    conventions_root = ET.fromstring(conventions_xml) if conventions_xml else None

    year, month, day = (int(x) for x in asof_date.split("-"))
    ref = ql.Date(day, month, year)
    ql.Settings.instance().evaluationDate = ref
    term_structures: Dict[str, object] = {}
    details: Dict[str, Dict[str, object]] = {}
    pending = dict(payloads)
    while pending:
        progressed = False
        for curve_id, payload in list(pending.items()):
            dependency_id = str(payload["discount_curve_id"])
            dependencies = {dependency_id} if dependency_id else set()
            node = payload["node"]
            for tag in dependency_tags:
                for dependency_node in node.findall(f"./{tag}") + node.findall(f"./Segments//{tag}"):
                    dependency = (dependency_node.text or "").strip().split("/")[-1]
                    if dependency and dependency != curve_id and dependency in payloads:
                        dependencies.add(dependency)
            dependencies.discard("")
            dependencies.discard(curve_id)
            if dependencies - set(term_structures):
                continue
            dependency = term_structures.get(dependency_id) if dependency_id and dependency_id != curve_id else None
            zero_instruments = [x for x in payload["instruments"] if str(x["instrument_type"]).upper() == "ZERO"]
            if zero_instruments and len(zero_instruments) != len(payload["instruments"]):
                raise NotImplementedError(f"curve {curve_id} mixes direct ZERO quotes with other helper instruments")
            if len(zero_instruments) == len(payload["instruments"]) and zero_instruments:
                convention = None
                if conventions_root is not None:
                    convention = next(
                        (
                            item for item in conventions_root.findall("./Zero")
                            if (item.findtext("./Id") or "").strip() == payload["zero_conventions_id"]
                        ),
                        None,
                    )
                if convention is None:
                    raise ValueError(f"curve {curve_id} requires its configured Zero convention")
                if (convention.findtext("./TenorBased") or "false").strip().lower() != "true":
                    raise NotImplementedError(f"curve {curve_id} requires tenor-based Zero conventions")
                if str(payload["interpolation_variable"]).lower() != "discount":
                    raise NotImplementedError(f"curve {curve_id} supports Discount interpolation only")
                if str(payload["interpolation_method"]).lower() != "loglinear":
                    raise NotImplementedError(f"curve {curve_id} supports LogLinear interpolation only")
                def _calendar(name: str):
                    normalized = str(name or "TARGET").strip().upper()
                    if normalized == "TARGET":
                        return ql.TARGET()
                    if normalized in {"NULL", "NULLCALENDAR"}:
                        return ql.NullCalendar()
                    raise NotImplementedError(f"curve {curve_id} uses unsupported Zero convention calendar {name}")

                spot_calendar = _calendar(convention.findtext("./SpotCalendar") or convention.findtext("./TenorCalendar") or "TARGET")
                tenor_calendar = _calendar(convention.findtext("./TenorCalendar") or "TARGET")
                day_counter_name = (convention.findtext("./DayCounter") or "A365F").strip().upper()
                day_counter = {
                    "A360": ql.Actual360(),
                    "A365": ql.Actual365Fixed(),
                    "A365F": ql.Actual365Fixed(),
                }.get(day_counter_name)
                if day_counter is None:
                    raise NotImplementedError(f"unsupported zero curve day counter {day_counter_name}")
                spot_lag = int(convention.findtext("./SpotLag") or "0")
                spot = spot_calendar.advance(ref, spot_lag, ql.Days, ql.Following)
                end_of_month = (convention.findtext("./EOM") or "false").strip().lower() == "true"
                dates = [ref]
                dfs = [1.0]
                for instrument in sorted(zero_instruments, key=lambda x: float(x["maturity"])):
                    tenor = str(instrument["tenor"])
                    maturity = tenor_calendar.advance(spot, ql.Period(tenor), ql.Following, end_of_month)
                    tau = float(day_counter.yearFraction(ref, maturity))
                    rate = float(instrument["quote_value"])
                    compounding = (convention.findtext("./Compounding") or "Simple").strip().lower()
                    if compounding == "simple":
                        discount = 1.0 / (1.0 + rate * tau)
                    elif compounding == "continuous":
                        discount = float(np.exp(-rate * tau))
                    else:
                        raise NotImplementedError(f"unsupported zero curve compounding {compounding}")
                    dates.append(maturity)
                    dfs.append(discount)
                curve_day_counter_name = (str(payload["yield_curve_day_counter"]) or day_counter_name).strip().upper()
                curve_day_counter = {
                    "A360": ql.Actual360(),
                    "A365": ql.Actual365Fixed(),
                    "A365F": ql.Actual365Fixed(),
                }.get(curve_day_counter_name)
                if curve_day_counter is None:
                    raise NotImplementedError(f"unsupported curve day counter {curve_day_counter_name}")
                ts = ql.DiscountCurve(dates, dfs, curve_day_counter, tenor_calendar, ql.LogLinear())
            elif payload["cross_currency_segments"]:
                ts = _fit_quantlib_cross_currency_curve(
                    ref,
                    curve_id,
                    payload,
                    quote_values,
                    conventions_root,
                    term_structures,
                )
            elif curve_id in {"EUR3M", "EUR6M"} and dependency is not None:
                ts = _fit_quantlib_eur_projection_curve(
                    ref,
                    curve_id,
                    payload["instruments"],
                    dependency,
                    payload["node"],
                    conventions_root,
                )
            elif any(
                (segment.findtext("./Type") or "").strip().upper() == "OIS"
                for segment in node.findall("./Segments/Simple")
            ):
                ts = _fit_quantlib_configured_ois_curve(
                    ref,
                    curve_id,
                    payload["instruments"],
                    node,
                    conventions_root,
                )
            elif curve_id.startswith("EUR"):
                times, zeros = _fit_quantlib_helper_eur_nodes(asof_date, payload["instruments"])
                dates = [ref + int(round(float(t) * 365.0)) for t in times]
                dfs = [float(np.exp(-float(z) * float(t))) for t, z in zip(times, zeros)]
                ts = ql.DiscountCurve(dates, dfs, ql.Actual365Fixed(), ql.TARGET(), ql.LogLinear())
            else:
                ts = _fit_quantlib_usd_gbp_curve(
                    ref,
                    curve_id,
                    payload["instruments"],
                    dependency,
                    curve_node=payload["node"],
                    conventions_root=conventions_root,
                    term_structures=term_structures,
                )
            ts.enableExtrapolation()
            term_structures[curve_id] = ts
            dates = list(ts.dates())
            times = [float(ts.timeFromReference(d)) for d in dates]
            dfs = [float(ts.discount(d)) for d in dates]
            details[curve_id] = {
                **payload,
                "times": times,
                "dfs": dfs,
                "calendar_dates": [d.ISO() for d in dates],
                "fit_method": "quantlib_configured_curve_helpers",
                "term_structure": ts,
            }
            del pending[curve_id]
            progressed = True
        if not progressed:
            raise ValueError(
                "curve dependency chain is unresolved: "
                + str({key: value["discount_curve_id"] for key, value in pending.items()})
            )

    def _curve(curve_id: str):
        ts = term_structures[curve_id]
        return lambda t, term=ts: float(term.discount(max(float(t), 0.0), True))

    discount_curves = {ccy: _curve(cid) for ccy, cid in active_discount_ids.items()}
    forward_curves_by_tenor: Dict[str, Dict[str, Callable[[float], float]]] = {}
    for (ccy, tenor), cid in forward_ids.items():
        forward_curves_by_tenor.setdefault(ccy, {})[tenor] = _curve(cid)
    forward_curves = {
        ccy: (next(iter(curves.values())) if curves else discount_curves.get(ccy))
        for ccy, curves in forward_curves_by_tenor.items()
    }
    for ccy, curve in discount_curves.items():
        forward_curves.setdefault(ccy, curve)
        forward_curves_by_tenor.setdefault(ccy, {})
    return {
        "discount_curves": discount_curves,
        "forward_curves": forward_curves,
        "forward_curves_by_tenor": forward_curves_by_tenor,
        "curve_details": details,
    }


def fit_configured_default_curves_from_quote_inputs(
    asof_date: str,
    market_quotes: Sequence[object],
    todaysmarket_xml: str,
    curveconfig_xml: str,
    conventions_xml: str,
    yield_curve_term_structures: Mapping[str, object],
    *,
    curve_names: Sequence[str],
) -> Dict[str, Dict[str, object]]:
    """Bootstrap configured SpreadCDS curves from raw quotes and conventions.

    The result is keyed by active Today'sMarket counterparty name. Curve
    handles, quote keys, the discount curve, recovery quote, CDS conventions,
    and hazard day counter all come from the ORE input XML. In particular this
    avoids treating CDS spread / LGD as a flat hazard rate, which does not
    reproduce ORE's CDS-helper bootstrap.

    Only the SpreadCDS helper family is implemented here. Other configured
    default-curve types are left to their existing hazard-rate input path.
    """
    try:
        import QuantLib as ql
    except Exception as exc:  # pragma: no cover - dependency is optional
        raise RuntimeError("QuantLib is required for configured SpreadCDS fitting") from exc

    tm_root = ET.fromstring(todaysmarket_xml)
    cc_root = ET.fromstring(curveconfig_xml)
    conventions_root = ET.fromstring(conventions_xml)
    quote_values: Dict[str, float] = {}
    for quote in market_quotes:
        if isinstance(quote, Mapping):
            key, value = quote.get("key", ""), quote.get("value", 0.0)
        else:
            key, value = getattr(quote, "key", ""), getattr(quote, "value", 0.0)
        quote_values[str(key).strip().upper()] = float(value)

    tm_config_id = "default"
    default_section_id = _resolve_todaysmarket_section_id(
        tm_root, tm_config_id, "DefaultCurvesId", "DefaultCurves"
    ) or "default"
    default_section = tm_root.find(f"./DefaultCurves[@id='{default_section_id}']")
    if default_section is None:
        return {}
    aliases = {
        str(node.get("name", "")).strip().upper():
        str(node.text or "").strip().rstrip("/").split("/")[-1].upper()
        for node in default_section.findall("./DefaultCurve")
        if str(node.get("name", "")).strip() and str(node.text or "").strip()
    }
    requested = {str(name).strip().upper() for name in curve_names if str(name).strip()}
    curve_nodes = {
        (node.findtext("./CurveId") or "").strip().upper(): node
        for node in cc_root.findall("./DefaultCurves/DefaultCurve")
        if (node.findtext("./CurveId") or "").strip()
    }
    conventions = {
        (node.findtext("./Id") or "").strip(): node
        for node in conventions_root.findall("./CDS")
        if (node.findtext("./Id") or "").strip()
    }

    def _day_counter(name: str):
        normalized = str(name or "A365").strip().upper().replace(" ", "")
        if normalized in {"A365", "A365F", "ACTUAL/365", "ACTUAL/365(FIXED)"}:
            return ql.Actual365Fixed()
        if normalized in {"A360", "ACTUAL/360"}:
            return ql.Actual360()
        raise NotImplementedError(f"unsupported SpreadCDS day counter {name!r}")

    def _calendar(name: str):
        normalized = str(name or "").strip().upper().replace(" ", "")
        if normalized in {"WEEKENDSONLY", "WEEKEND"}:
            return ql.WeekendsOnly()
        if normalized in {"TARGET", "EUR"}:
            return ql.TARGET()
        if normalized in {"NULL", "NULLCALENDAR"}:
            return ql.NullCalendar()
        raise NotImplementedError(f"unsupported SpreadCDS calendar {name!r}")

    def _enum(value: str, supported: Mapping[str, object], label: str):
        key = str(value or "").strip().upper().replace(" ", "")
        if key not in supported:
            raise NotImplementedError(f"unsupported SpreadCDS {label} {value!r}")
        return supported[key]

    ref = ql.Date(*reversed([int(x) for x in asof_date.split("-")]))
    ql.Settings.instance().evaluationDate = ref
    result: Dict[str, Dict[str, object]] = {}
    for alias in sorted(requested):
        curve_id = aliases.get(alias)
        node = curve_nodes.get(curve_id or "")
        if node is None or (node.findtext("./Type") or "").strip().upper() != "SPREADCDS":
            continue
        index_term = (node.findtext("./IndexTerm") or "").strip()
        if index_term and ql.Period(index_term).length() != 0:
            raise NotImplementedError(f"configured SpreadCDS index term {index_term!r} is unsupported")
        if node.find("./BootstrapConfig") is not None:
            raise NotImplementedError(
                f"configured SpreadCDS curve {curve_id} has custom bootstrap settings; only ORE defaults are supported"
            )
        convention_id = (node.findtext("./Conventions") or "").strip()
        convention = conventions.get(convention_id)
        if convention is None:
            raise ValueError(f"configured SpreadCDS curve {curve_id} requires CDS convention {convention_id!r}")
        discount_id = (node.findtext("./DiscountCurve") or "").strip().rstrip("/").split("/")[-1].upper()
        discount_curve = yield_curve_term_structures.get(discount_id)
        if discount_curve is None:
            raise ValueError(
                f"configured SpreadCDS curve {curve_id} requires raw-input discount curve {discount_id}"
            )
        recovery_key = (node.findtext("./RecoveryRate") or "").strip().upper()
        if recovery_key not in quote_values:
            raise ValueError(f"configured SpreadCDS curve {curve_id} is missing recovery quote {recovery_key}")
        recovery = float(quote_values[recovery_key])
        quote_nodes = node.findall("./Quotes/Quote")
        if not quote_nodes:
            raise ValueError(f"configured SpreadCDS curve {curve_id} has no credit spread quotes")
        calendar = _calendar(convention.findtext("./Calendar") or "")
        frequency = _enum(
            convention.findtext("./Frequency") or "",
            {
                "ANNUAL": ql.Annual,
                "SEMIANNUAL": ql.Semiannual,
                "QUARTERLY": ql.Quarterly,
                "MONTHLY": ql.Monthly,
            },
            "frequency",
        )
        payment_convention = _enum(
            convention.findtext("./PaymentConvention") or "",
            {
                "FOLLOWING": ql.Following,
                "MODIFIEDFOLLOWING": ql.ModifiedFollowing,
                "PRECEDING": ql.Preceding,
                "MODIFIEDPRECEDING": ql.ModifiedPreceding,
            },
            "payment convention",
        )
        rule = _enum(
            convention.findtext("./Rule") or "",
            {
                "CDS": ql.DateGeneration.CDS,
                "CDS2015": ql.DateGeneration.CDS2015,
            },
            "date rule",
        )
        helper_day_counter = _day_counter(convention.findtext("./DayCounter") or "")
        last_period_day_counter_text = (convention.findtext("./LastPeriodDayCounter") or "").strip()
        last_period_day_counter = _day_counter(last_period_day_counter_text) if last_period_day_counter_text else None
        curve_day_counter = _day_counter(node.findtext("./DayCounter") or "A365")
        start_date_text = (node.findtext("./StartDate") or "").strip()
        start_date = (
            ql.Date(*reversed([int(x) for x in start_date_text.split("-")]))
            if start_date_text
            else ql.Date()
        )
        settlement_days = int(convention.findtext("./SettlementDays") or "0")
        settles_accrual = (convention.findtext("./SettlesAccrual") or "true").strip().lower() == "true"
        pays_at_default = (convention.findtext("./PaysAtDefaultTime") or "true").strip().lower() == "true"
        helpers = []
        for quote_node in quote_nodes:
            quote_key = (quote_node.text or "").strip().upper()
            if not quote_key:
                continue
            spread = quote_values.get(quote_key)
            if spread is None:
                raise ValueError(f"configured SpreadCDS curve {curve_id} is missing raw quote {quote_key}")
            tenor = quote_key.split("/")[-1]
            helper_args = [
                ql.QuoteHandle(ql.SimpleQuote(float(spread))),
                ql.Period(tenor),
                settlement_days,
                calendar,
                frequency,
                payment_convention,
                rule,
                helper_day_counter,
                recovery,
                ql.YieldTermStructureHandle(discount_curve),
                settles_accrual,
                pays_at_default,
                start_date,
            ]
            if last_period_day_counter is not None:
                helper_args.append(last_period_day_counter)
            helpers.append(
                ql.SpreadCdsHelper(*helper_args, model=ql.CreditDefaultSwap.Midpoint)
            )
        if not helpers:
            raise ValueError(f"configured SpreadCDS curve {curve_id} has no usable spread helpers")
        curve = ql.PiecewiseFlatHazardRate(ref, helpers, curve_day_counter)
        curve.enableExtrapolation()
        # Force bootstrap now so unsupported or inconsistent helpers fail
        # during input preparation instead of much later in XVA aggregation.
        dates = list(curve.dates())
        node_times = np.asarray([float(curve.timeFromReference(d)) for d in dates], dtype=float)
        node_hazards = np.asarray(
            [float(curve.hazardRate(max(float(t), 0.0), True)) for t in node_times], dtype=float
        )
        survival = lambda t, term=curve: float(term.survivalProbability(max(float(t), 0.0), True))
        result[alias] = {
            "survival_curve": survival,
            "hazard_times": node_times,
            "hazard_rates": node_hazards,
            "recovery_rate": recovery,
            "term_structure": curve,
            "helpers": tuple(helpers),
        }
    return result


def _ql_ore_joint_calendar(calendar_text: str):
    """Build ORE's JoinHolidays calendar for the bounded currency set."""
    import QuantLib as ql

    tokens = [
        token.strip().upper().replace(" SETTLEMENT", "")
        for token in re.split(r"[,()]", str(calendar_text or ""))
        if token.strip()
    ]
    if not tokens:
        raise ValueError("an explicit calendar is required for configured cross-currency helpers")
    calendars = []
    for token in tokens:
        if token in {"TARGET", "TARGET2", "EUR"}:
            calendars.append(ql.TARGET())
        elif token in {"US", "USA", "UNITEDSTATES"}:
            calendars.append(ql.UnitedStates(ql.UnitedStates.Settlement))
        elif token in {"UK", "GB", "UNITEDKINGDOM"}:
            calendars.append(ql.UnitedKingdom(ql.UnitedKingdom.Settlement))
        elif token in {"CH", "CHF", "SWITZERLAND", "ZURICH", "ZUB"}:
            calendars.append(ql.Switzerland(ql.Switzerland.Settlement))
        elif token in {"JP", "JPY", "JAPAN"}:
            calendars.append(ql.Japan())
        else:
            raise NotImplementedError(f"unsupported ORE calendar token '{token}'")
    calendar = calendars[0]
    for next_calendar in calendars[1:]:
        calendar = ql.JointCalendar(calendar, next_calendar, ql.JoinHolidays)
    return calendar


def _fit_quantlib_eur_projection_curve(ref, curve_id, instruments, dependency, curve_node, conventions_root):
    """Build configured EURIBOR projection curves against EUR OIS discounting."""
    import QuantLib as ql

    tenor_text = "3M" if curve_id == "EUR3M" else "6M"
    projection_handle = ql.RelinkableYieldTermStructureHandle()
    index = ql.Euribor(ql.Period(tenor_text), projection_handle)
    discount_handle = ql.YieldTermStructureHandle(dependency)
    quote = lambda ins: ql.QuoteHandle(ql.SimpleQuote(float(ins["quote_value"])))
    helpers: list[object] = []
    for instrument in instruments:
        key = str(instrument.get("quote_key", "")).strip().upper()
        parts = key.split("/")
        kind = str(instrument.get("instrument_type", "")).upper()
        if kind == "MM" and len(parts) >= 5 and parts[-1] in {"1W", "1M", "2M", "3M", "4M", "5M", "6M"}:
            if curve_id == "EUR6M" and parts[-1] != "6M":
                continue
            fixing = int(parts[3][:-1]) if parts[3].endswith("D") and parts[3][:-1].isdigit() else index.fixingDays()
            helpers.append(
                ql.DepositRateHelper(
                    quote(instrument),
                    ql.Period(parts[-1]),
                    fixing,
                    index.fixingCalendar(),
                    index.businessDayConvention(),
                    index.endOfMonth(),
                    index.dayCounter(),
                )
            )
        elif kind == "FRA" and len(parts) == 5 and parts[-1] == tenor_text:
            helpers.append(ql.FraRateHelper(quote(instrument), ql.Period(parts[3]), index))

    swap_segment = next(
        (segment for segment in curve_node.findall("./Segments/Simple")
         if (segment.findtext("./Type") or "").strip().lower() == "swap"),
        None,
    )
    if swap_segment is None:
        raise NotImplementedError(f"configured EUR projection curve {curve_id} requires a Swap segment")
    convention_id = (swap_segment.findtext("./Conventions") or "").strip()
    convention = next(
        (item for item in conventions_root.findall("./Swap")
         if (item.findtext("./Id") or "").strip() == convention_id),
        None,
    ) if conventions_root is not None else None
    if convention is None:
        raise ValueError(f"configured EUR projection curve {curve_id} requires Swap convention '{convention_id}'")
    if (convention.findtext("./Index") or "").strip().upper() != f"EUR-EURIBOR-{tenor_text}":
        raise NotImplementedError(f"configured EUR projection curve {curve_id} has a different index convention")
    calendar = _ql_ore_joint_calendar(convention.findtext("./FixedCalendar") or "TARGET")
    frequency_name = (convention.findtext("./FixedFrequency") or "Annual").strip().upper()
    frequency = {"ANNUAL": ql.Annual, "SEMIANNUAL": ql.Semiannual, "QUARTERLY": ql.Quarterly}.get(frequency_name)
    if frequency is None:
        raise NotImplementedError(f"unsupported EUR fixed frequency '{frequency_name}'")
    fixed_day_counter = _ql_day_counter_from_name(convention.findtext("./FixedDayCounter") or "30/360")
    bdc_name = (convention.findtext("./FixedConvention") or "MF").strip().upper()
    bdc = {"MF": ql.ModifiedFollowing, "F": ql.Following, "P": ql.Preceding}.get(bdc_name)
    if bdc is None:
        raise NotImplementedError(f"unsupported EUR fixed business-day convention '{bdc_name}'")
    for instrument in sorted(instruments, key=lambda item: float(item.get("maturity") or 0.0)):
        key = str(instrument.get("quote_key", "")).strip().upper()
        parts = key.split("/")
        if str(instrument.get("instrument_type", "")).upper() != "IR_SWAP" or len(parts) < 6 or parts[4] != tenor_text:
            continue
        helpers.append(
            ql.SwapRateHelper(
                quote(instrument),
                ql.Period(parts[-1]),
                calendar,
                frequency,
                bdc,
                fixed_day_counter,
                index,
                ql.QuoteHandle(),
                ql.Period(0, ql.Days),
                discount_handle,
            )
        )
    if not helpers:
        raise ValueError(f"configured EUR projection curve {curve_id} has no supported market helpers")
    curve = ql.PiecewiseLogLinearDiscount(ref, helpers, ql.Actual365Fixed())
    projection_handle.linkTo(curve)
    curve.enableExtrapolation()
    _ = curve.discount(ref + 365)
    errors = [abs(float(helper.quoteError())) for helper in helpers]
    if errors and max(errors) > 1.0e-6:
        raise ValueError(f"configured EUR projection curve {curve_id} failed quote repricing: {max(errors):.6g}")
    return curve


def _ql_configured_ibor_index(index_name: str, curve):
    """Create a supported IBOR index linked to its configured projection curve."""
    import QuantLib as ql

    parts = str(index_name).strip().upper().split("-")
    if len(parts) < 3:
        raise ValueError(f"invalid configured IBOR index '{index_name}'")
    ccy = parts[0]
    tenor = ql.Period(parts[-1])
    handle = ql.YieldTermStructureHandle(curve)
    if ccy == "EUR" and parts[1] == "EURIBOR":
        return ql.Euribor(tenor, handle)
    if ccy == "USD" and parts[1] == "LIBOR":
        return ql.USDLibor(tenor, handle)
    if ccy == "GBP" and parts[1] == "LIBOR":
        return ql.GBPLibor(tenor, handle)
    raise NotImplementedError(f"configured cross-currency index '{index_name}' is unsupported")


def _fit_quantlib_cross_currency_curve(
    ref,
    curve_id: str,
    payload: Dict[str, object],
    quote_values: Mapping[str, float],
    conventions_root,
    term_structures: Mapping[str, object],
):
    """Bootstrap an FX-forward then cross-currency basis discount curve from quotes."""
    import QuantLib as ql

    node = payload["node"]
    curve_ccy = (node.findtext("./Currency") or "").strip().upper()
    if not curve_ccy:
        raise ValueError(f"cross-currency curve {curve_id} has no Currency")
    if (node.findtext("./InterpolationVariable") or "Discount").strip().lower() != "discount":
        raise NotImplementedError(f"cross-currency curve {curve_id} requires Discount interpolation")
    if (node.findtext("./InterpolationMethod") or "LogLinear").strip().lower() != "loglinear":
        raise NotImplementedError(f"cross-currency curve {curve_id} requires LogLinear interpolation")
    segment_nodes = node.findall("./Segments/CrossCurrency")
    if not segment_nodes or len(segment_nodes) != len(node.findall("./Segments/*")):
        raise NotImplementedError(f"cross-currency curve {curve_id} mixes unsupported segment types")

    helpers: list[object] = []
    for segment in segment_nodes:
        segment_type = (segment.findtext("./Type") or "").strip().upper()
        convention_id = (segment.findtext("./Conventions") or "").strip()
        convention = None
        convention_tag = "FX" if segment_type == "FX FORWARD" else "CrossCurrencyBasis"
        if conventions_root is not None:
            convention = next(
                (item for item in conventions_root.findall(f"./{convention_tag}")
                 if (item.findtext("./Id") or "").strip() == convention_id),
                None,
            )
        if convention is None:
            raise ValueError(f"curve {curve_id} requires configured {convention_tag} convention '{convention_id}'")

        if segment_type == "FX FORWARD":
            spot_key = (segment.findtext("./SpotRate") or "").strip()
            spot_parts = spot_key.upper().split("/")
            if len(spot_parts) != 4 or spot_parts[:2] != ["FX", "RATE"]:
                raise NotImplementedError(f"curve {curve_id} has unsupported FX spot key '{spot_key}'")
            source_ccy, target_ccy = spot_parts[2:]
            if curve_ccy not in {source_ccy, target_ccy}:
                raise ValueError(f"FX pair {source_ccy}/{target_ccy} does not contain {curve_ccy}")
            if spot_key not in quote_values:
                raise ValueError(f"curve {curve_id} is missing raw FX spot quote {spot_key}")
            known_discount_id = (segment.findtext("./DiscountCurve") or "").strip().split("/")[-1]
            known_discount = term_structures.get(known_discount_id)
            if known_discount is None:
                raise ValueError(f"curve {curve_id} requires configured discount curve {known_discount_id}")
            factor = float(convention.findtext("./PointsFactor") or "0")
            if factor <= 0.0:
                raise ValueError(f"FX convention {convention_id} requires a positive PointsFactor")
            calendar = _ql_ore_joint_calendar(convention.findtext("./AdvanceCalendar") or "")
            fixing_days = int(convention.findtext("./SpotDays") or "0")
            for quote_node in segment.findall("./Quotes/Quote"):
                key = (quote_node.text or "").strip()
                if not key:
                    continue
                parts = key.upper().split("/")
                if len(parts) != 5 or parts[:2] != ["FXFWD", "RATE"]:
                    raise NotImplementedError(f"curve {curve_id} has unsupported FX forward key '{key}'")
                if parts[2:4] != [source_ccy, target_ccy]:
                    raise ValueError(f"FX forward {key} does not match spot pair {source_ccy}/{target_ccy}")
                if key not in quote_values:
                    raise ValueError(f"curve {curve_id} is missing raw FX forward quote {key}")
                tenor = parts[4]
                if tenor in {"ON", "TN", "SN"}:
                    raise NotImplementedError(f"cross-currency curve {curve_id} does not yet support {tenor} FX points")
                point = ql.QuoteHandle(ql.SimpleQuote(float(quote_values[key]) / factor))
                spot = ql.QuoteHandle(ql.SimpleQuote(float(quote_values[spot_key])))
                helpers.append(
                    ql.FxSwapRateHelper(
                        point,
                        spot,
                        ql.Period(tenor),
                        fixing_days,
                        calendar,
                        ql.ModifiedFollowing,
                        False,
                        curve_ccy == target_ccy,
                        ql.YieldTermStructureHandle(known_discount),
                    )
                )
        elif segment_type == "CROSS CURRENCY BASIS SWAP":
            quote_spot_key = (segment.findtext("./SpotRate") or "").strip()
            spot_parts = quote_spot_key.upper().split("/")
            if len(spot_parts) != 4 or spot_parts[:2] != ["FX", "RATE"]:
                raise NotImplementedError(f"curve {curve_id} has unsupported basis spot key '{quote_spot_key}'")
            source_ccy, target_ccy = spot_parts[2:]
            if curve_ccy not in {source_ccy, target_ccy}:
                raise ValueError(f"basis pair {source_ccy}/{target_ccy} does not contain {curve_ccy}")
            flat_index_name = (convention.findtext("./FlatIndex") or "").strip()
            spread_index_name = (convention.findtext("./SpreadIndex") or "").strip()
            flat_ccy = flat_index_name.split("-")[0].upper()
            spread_ccy = spread_index_name.split("-")[0].upper()
            if {flat_ccy, spread_ccy} != {source_ccy, target_ccy}:
                raise ValueError(f"basis indices in {convention_id} do not match spot pair {source_ccy}/{target_ccy}")
            domestic_id = (segment.findtext("./ProjectionCurveDomestic") or "").strip().split("/")[-1]
            foreign_id = (segment.findtext("./ProjectionCurveForeign") or "").strip().split("/")[-1]
            if not domestic_id or not foreign_id:
                raise ValueError(f"cross-currency curve {curve_id} requires both configured projection curves")
            projection_ids = {curve_ccy: domestic_id}
            other_ccy = source_ccy if curve_ccy == target_ccy else target_ccy
            projection_ids[other_ccy] = foreign_id

            def configured_index(name: str):
                index_ccy = name.split("-")[0].upper()
                projection_id = projection_ids.get(index_ccy)
                projection_curve = term_structures.get(projection_id or "")
                if projection_curve is None:
                    raise ValueError(
                        f"curve {curve_id} requires projection curve {projection_id} for index {name}"
                    )
                return _ql_configured_ibor_index(name, projection_curve)

            flat_index = configured_index(flat_index_name)
            spread_index = configured_index(spread_index_name)
            base_index = configured_index(
                flat_index_name if flat_ccy == source_ccy else spread_index_name
            )
            quote_index = configured_index(
                flat_index_name if flat_ccy == target_ccy else spread_index_name
            )
            settlement_days = int(convention.findtext("./SettlementDays") or "0")
            settlement_calendar = _ql_ore_joint_calendar(convention.findtext("./SettlementCalendar") or "")
            roll = (convention.findtext("./RollConvention") or "MF").strip().upper()
            bdc = {"MF": ql.ModifiedFollowing, "F": ql.Following, "P": ql.Preceding}.get(roll)
            if bdc is None:
                raise NotImplementedError(f"unsupported cross-currency roll convention '{roll}'")
            is_resettable = _parse_bool_text(convention.findtext("./IsResettable"), False)
            flat_resets = _parse_bool_text(convention.findtext("./FlatIndexIsResettable"), False)
            basis_on_base = spread_ccy == source_ccy
            base_leg_resets = (flat_ccy == source_ccy) if flat_resets else (spread_ccy == source_ccy)
            collateral_is_base = curve_ccy == target_ccy
            for quote_node in segment.findall("./Quotes/Quote"):
                key = (quote_node.text or "").strip()
                if not key:
                    continue
                parts = key.upper().split("/")
                if len(parts) != 7 or parts[:2] != ["CC_BASIS_SWAP", "BASIS_SPREAD"]:
                    raise NotImplementedError(f"curve {curve_id} has unsupported basis quote key '{key}'")
                if key not in quote_values:
                    raise ValueError(f"curve {curve_id} is missing raw basis quote {key}")
                quote_flat_ccy, quote_flat_tenor, quote_spread_ccy, quote_spread_tenor = parts[2:6]
                if (quote_flat_ccy, quote_spread_ccy) != (flat_ccy, spread_ccy):
                    raise ValueError(f"basis quote {key} does not match convention {convention_id}")
                if quote_flat_tenor != str(flat_index_name.split("-")[-1]).upper() or quote_spread_tenor != str(spread_index_name.split("-")[-1]).upper():
                    raise NotImplementedError(f"basis quote {key} tenor does not match index convention {convention_id}")
                external_discount_id = (segment.findtext("./DiscountCurve") or "").strip().split("/")[-1]
                external_discount = term_structures.get(external_discount_id)
                if external_discount is None:
                    raise ValueError(f"curve {curve_id} requires configured discount curve {external_discount_id}")
                quote_handle = ql.QuoteHandle(ql.SimpleQuote(float(quote_values[key])))
                tenor = ql.Period(parts[6])
                if is_resettable:
                    helpers.append(
                        ql.MtMCrossCurrencyBasisSwapRateHelper(
                            quote_handle,
                            tenor,
                            settlement_days,
                            settlement_calendar,
                            bdc,
                            False,
                            base_index,
                            quote_index,
                            ql.YieldTermStructureHandle(external_discount),
                            collateral_is_base,
                            basis_on_base,
                            base_leg_resets,
                        )
                    )
                else:
                    helpers.append(
                        ql.ConstNotionalCrossCurrencyBasisSwapRateHelper(
                            quote_handle,
                            tenor,
                            settlement_days,
                            settlement_calendar,
                            bdc,
                            False,
                            base_index,
                            quote_index,
                            ql.YieldTermStructureHandle(external_discount),
                            collateral_is_base,
                            basis_on_base,
                        )
                    )
        else:
            raise NotImplementedError(f"curve {curve_id} has unsupported CrossCurrency type '{segment_type}'")

    if not helpers:
        raise ValueError(f"cross-currency curve {curve_id} has no FX-forward or basis helpers")
    day_counter = _ql_day_counter_from_name(str(payload.get("yield_curve_day_counter") or "A365"))
    curve = ql.PiecewiseLogLinearDiscount(ref, helpers, day_counter)
    curve.enableExtrapolation()
    _ = curve.discount(ref + 365)
    errors = [abs(float(helper.quoteError())) for helper in helpers]
    if errors and max(errors) > 1.0e-6:
        raise ValueError(
            f"cross-currency curve {curve_id} failed quote repricing; max abs error {max(errors):.6g}"
        )
    return curve


def _fit_quantlib_configured_ois_curve(
    ref,
    curve_id: str,
    instruments: list[Dict[str, object]],
    curve_node,
    conventions_root,
):
    """Bootstrap OIS curves from the helper conventions selected in curveconfig."""
    import QuantLib as ql

    segments_by_quote: dict[str, tuple[object, str]] = {}
    for segment in curve_node.findall("./Segments/Simple"):
        segment_type = (segment.findtext("./Type") or "").strip().upper()
        convention_id = (segment.findtext("./Conventions") or "").strip()
        for quote_node in segment.findall("./Quotes/Quote"):
            quote_key = (quote_node.text or "").strip()
            if quote_key:
                segments_by_quote[quote_key] = (segment, segment_type)

    overnight_indices: dict[str, object] = {}

    def overnight_index(name: str):
        key = str(name).strip().upper()
        if key not in overnight_indices:
            if key in {"EUR-EONIA", "EONIA"}:
                overnight_indices[key] = ql.Eonia()
            elif key in {"GBP-SONIA", "SONIA"}:
                overnight_indices[key] = ql.Sonia()
            elif key in {"USD-SOFR", "SOFR"} and hasattr(ql, "Sofr"):
                overnight_indices[key] = ql.Sofr()
            elif key in {"USD-FEDFUNDS", "FEDFUNDS"}:
                overnight_indices[key] = ql.FedFunds()
            else:
                raise NotImplementedError(
                    f"curve {curve_id} uses unsupported overnight index '{name}'"
                )
        return overnight_indices[key]

    def convention_for(tag: str, convention_id: str):
        convention = next(
            (
                candidate
                for candidate in conventions_root.findall(f"./{tag}")
                if (candidate.findtext("./Id") or "").strip() == convention_id
            ),
            None,
        )
        if convention is None:
            raise ValueError(
                f"curve {curve_id} requires configured {tag} convention '{convention_id}'"
            )
        return convention

    helpers = []
    for instrument in instruments:
        quote_key = str(instrument.get("quote_key", "")).strip()
        mapping = segments_by_quote.get(quote_key)
        if mapping is None:
            raise ValueError(f"curve {curve_id} has no curveconfig segment for quote '{quote_key}'")
        segment, segment_type = mapping
        convention_id = (segment.findtext("./Conventions") or "").strip()
        parts = quote_key.split("/")
        quote = ql.QuoteHandle(ql.SimpleQuote(float(instrument["quote_value"])))
        if segment_type == "DEPOSIT":
            convention = convention_for("Deposit", convention_id)
            index = overnight_index(convention.findtext("./Index") or "")
            fixing_text = parts[-2].strip().upper() if len(parts) >= 2 else ""
            fixing_days = (
                int(fixing_text[:-1])
                if fixing_text.endswith("D") and fixing_text[:-1].isdigit()
                else int(convention.findtext("./FixingDays") or index.fixingDays())
            )
            helpers.append(
                ql.DepositRateHelper(
                    quote,
                    ql.Period(parts[-1]),
                    fixing_days,
                    index.fixingCalendar(),
                    index.businessDayConvention(),
                    index.endOfMonth(),
                    index.dayCounter(),
                )
            )
            continue
        if segment_type != "OIS":
            raise NotImplementedError(
                f"curve {curve_id} configured OIS builder does not support segment '{segment_type}'"
            )
        convention = convention_for("OIS", convention_id)
        index_name = (convention.findtext("./Index") or "").strip()
        index = overnight_index(index_name)
        frequency_text = (convention.findtext("./FixedFrequency") or "Annual").strip().lower()
        frequency = {
            "annual": ql.Annual,
            "semiannual": ql.Semiannual,
            "quarterly": ql.Quarterly,
            "monthly": ql.Monthly,
        }.get(frequency_text)
        if frequency is None:
            raise NotImplementedError(
                f"curve {curve_id} uses unsupported OIS frequency '{frequency_text}'"
            )
        rule_text = (convention.findtext("./Rule") or "Backward").strip().lower()
        rule = {"backward": ql.DateGeneration.Backward, "forward": ql.DateGeneration.Forward}.get(rule_text)
        if rule is None:
            raise NotImplementedError(f"curve {curve_id} uses unsupported OIS schedule rule '{rule_text}'")
        eom_text = (convention.findtext("./EOM") or "false").strip().lower()
        helpers.append(
            ql.OISRateHelper(
                int(convention.findtext("./SpotLag") or "0"),
                ql.Period(parts[-1]),
                quote,
                index,
                paymentLag=int(convention.findtext("./PaymentLag") or "0"),
                paymentConvention=_ql_bdc_from_name(
                    convention.findtext("./FixedPaymentConvention") or "Following"
                ),
                paymentFrequency=frequency,
                paymentCalendar=index.fixingCalendar(),
                endOfMonth=eom_text in {"true", "1", "yes"},
                fixedCalendar=index.fixingCalendar(),
                convention=_ql_bdc_from_name(
                    convention.findtext("./FixedConvention") or "ModifiedFollowing"
                ),
                fixedDayCount=_ql_day_counter_from_name(
                    convention.findtext("./FixedDayCounter") or "A360"
                ),
                rule=rule,
            )
        )
    if not helpers:
        raise ValueError(f"curve {curve_id} has no configured OIS helpers")
    curve_dc = _ql_day_counter_from_name(
        curve_node.findtext("./YieldCurveDayCounter") or "A365F"
    )
    curve = ql.PiecewiseLogLinearDiscount(ref, helpers, curve_dc)
    curve.enableExtrapolation()
    curve.discount(curve.maxDate())
    return curve


def _fit_quantlib_usd_gbp_curve(
    ref,
    curve_id: str,
    instruments: list[Dict[str, object]],
    dependency,
    *,
    curve_node=None,
    conventions_root=None,
    term_structures: Mapping[str, object] | None = None,
):
    """Build the supported USD/GBP OIS and Libor curves with QL helpers."""
    import QuantLib as ql

    def quote(ins):
        return ql.QuoteHandle(ql.SimpleQuote(float(ins["quote_value"])))

    helpers = []
    if curve_id == "USD1D":
        index = ql.FedFunds()
        for ins in instruments:
            key = str(ins["quote_key"])
            if ins["instrument_type"] == "MM":
                helpers.append(ql.DepositRateHelper(
                    quote(ins), ql.Period(key.split("/")[-1]), 0,
                    index.fixingCalendar(), ql.Following, False, index.dayCounter(),
                ))
            elif ins["instrument_type"] == "IR_SWAP":
                helpers.append(ql.OISRateHelper(2, ql.Period(key.split("/")[-1]), quote(ins), index))
    elif curve_id == "GBP1D":
        index = ql.Sonia()
        for ins in instruments:
            if ins["instrument_type"] == "IR_SWAP":
                helpers.append(ql.OISRateHelper(
                    0, ql.Period(str(ins["quote_key"]).split("/")[-1]), quote(ins), index,
                    paymentConvention=ql.Following, paymentFrequency=ql.Annual,
                ))
    elif curve_id in ("USD3M", "GBP6M"):
        usd = curve_id == "USD3M"
        index_tenor = ql.Period(3 if usd else 6, ql.Months)
        projection_handle = ql.RelinkableYieldTermStructureHandle()
        index = ql.USDLibor(index_tenor, projection_handle) if usd else ql.GBPLibor(index_tenor, projection_handle)
        discount_handle = ql.YieldTermStructureHandle(dependency)
        for ins in instruments:
            key = str(ins["quote_key"])
            parts = key.split("/")
            kind = str(ins["instrument_type"])
            if kind == "MM":
                fixing = int(parts[3][:-1]) if parts[3].endswith("D") and parts[3][:-1].isdigit() else index.fixingDays()
                helpers.append(ql.DepositRateHelper(
                    quote(ins), ql.Period(parts[-1]), fixing,
                    index.fixingCalendar(), ql.ModifiedFollowing, False, index.dayCounter(),
                ))
            elif kind == "FRA":
                helpers.append(ql.FraRateHelper(quote(ins), ql.Period(parts[3]), index))
            elif kind == "IR_SWAP":
                calendar = (
                    ql.JointCalendar(
                        ql.UnitedStates(ql.UnitedStates.Settlement),
                        ql.UnitedKingdom(ql.UnitedKingdom.Settlement),
                        ql.JoinHolidays,
                    )
                    if usd else ql.UnitedKingdom(ql.UnitedKingdom.Settlement)
                )
                fixed_frequency = ql.Semiannual
                fixed_dc = ql.Thirty360(ql.Thirty360.USA) if usd else ql.Actual365Fixed()
                helpers.append(ql.SwapRateHelper(
                    quote(ins), ql.Period(parts[-1]), calendar, fixed_frequency,
                    ql.ModifiedFollowing, fixed_dc, index, ql.QuoteHandle(),
                    ql.Period(0, ql.Days), discount_handle,
                ))
    elif curve_id == "GBP3M":
        projection_handle = ql.RelinkableYieldTermStructureHandle()
        index_3m = ql.GBPLibor(ql.Period(3, ql.Months), projection_handle)
        discount_handle = ql.YieldTermStructureHandle(dependency)
        if curve_node is None or conventions_root is None or term_structures is None:
            raise ValueError("GBP3M configured bootstrap requires curve and convention XML")
        basis_segment = next(
            (segment for segment in curve_node.findall("./Segments/TenorBasis")
             if (segment.findtext("./Type") or "").strip().lower() == "tenor basis swap"),
            None,
        )
        if basis_segment is None:
            raise NotImplementedError("GBP3M configured bootstrap requires a TenorBasis segment")
        convention_id = (basis_segment.findtext("./Conventions") or "").strip()
        convention = next(
            (item for item in conventions_root.findall("./TenorBasisSwap")
             if (item.findtext("./Id") or "").strip() == convention_id),
            None,
        )
        if convention is None:
            raise ValueError(f"GBP3M requires TenorBasisSwap convention '{convention_id}'")
        pay_index_name = (convention.findtext("./PayIndex") or "").strip()
        receive_index_name = (convention.findtext("./ReceiveIndex") or "").strip()
        if pay_index_name != "GBP-LIBOR-6M" or receive_index_name != "GBP-LIBOR-3M":
            raise NotImplementedError(f"unsupported GBP3M basis indices in '{convention_id}'")
        pay_curve_id = (basis_segment.findtext("./ProjectionCurvePay") or "").strip().split("/")[-1]
        pay_curve = term_structures.get(pay_curve_id)
        if pay_curve is None:
            raise ValueError(f"GBP3M requires pay projection curve {pay_curve_id}")
        index_6m = ql.GBPLibor(ql.Period(6, ql.Months), ql.YieldTermStructureHandle(pay_curve))
        basis_quotes = {
            str(ins["quote_key"]).strip().upper(): ins
            for ins in instruments
            if str(ins.get("instrument_type", "")).upper() == "BASIS_SWAP"
        }
        for ins in instruments:
            key = str(ins["quote_key"])
            kind = str(ins["instrument_type"]).upper()
            if kind == "MM":
                fixing = int(key.split("/")[3][:-1]) if key.split("/")[3].endswith("D") else index_3m.fixingDays()
                helpers.append(ql.DepositRateHelper(
                    quote(ins), ql.Period(key.split("/")[-1]), fixing,
                    index_3m.fixingCalendar(), index_3m.businessDayConvention(),
                    index_3m.endOfMonth(), index_3m.dayCounter(),
                ))
        settlement_days = int(index_3m.fixingDays())
        calendar = index_3m.fixingCalendar()
        for ins in basis_quotes.values():
            tenor = ql.Period(str(ins["tenor"]))
            helpers.append(
                ql.IborIborBasisSwapRateHelper(
                    quote(ins),
                    tenor,
                    settlement_days,
                    calendar,
                    ql.ModifiedFollowing,
                    False,
                    index_3m,
                    index_6m,
                    discount_handle,
                    True,
                )
            )
        if not helpers:
            raise ValueError("GBP3M configured curve has no supported deposit or tenor-basis helpers")
        projection_curve = ql.PiecewiseLogLinearDiscount(ref, helpers, ql.Actual365Fixed())
        projection_handle.linkTo(projection_curve)
        projection_curve.enableExtrapolation()
        _ = projection_curve.discount(ref + 365)
        return projection_curve
    else:
        raise NotImplementedError(f"configured input-only curve {curve_id} is not supported")
    if not helpers:
        raise ValueError(f"curve {curve_id} has no supported QuantLib helpers")
    ts = ql.PiecewiseLogLinearDiscount(ref, helpers, ql.Actual365Fixed())
    ts.enableExtrapolation()
    # Force bootstrap now so duplicate pillars or inconsistent quotes fail
    # while building inputs, not later during pricing.
    _ = ts.discount(ref + 365)
    return ts


def extract_market_instruments_by_currency_from_quotes(
    asof_date: str,
    quotes: list[dict[str, object] | tuple[str, float]],
    instrument_types: tuple[str, ...] = ("ZERO", "MM", "IR_SWAP"),
) -> Dict[str, Dict[str, object]]:
    """Programmatic instrument extraction (no XML/files).

    Parameters
    ----------
    asof_date:
        Curve as-of date in YYYY-MM-DD format.
    quotes:
        Sequence of quote records with at least keys:
          - ``key`` (str, e.g. ``IR_SWAP/RATE/USD/USD-LIBOR-3M/3M/5Y``)
          - ``value`` (float)
    """
    allowed = {x.upper() for x in instrument_types}
    grouped: Dict[str, list[Dict[str, object]]] = defaultdict(list)
    for q in _normalize_programmatic_quotes(quotes):
        key = str(q.get("key", "")).strip()
        if not key:
            continue
        try:
            quote = float(q.get("value"))
        except Exception:
            continue
        parsed = _parse_market_instrument_key(key, asof_date=asof_date)
        if parsed is None:
            continue
        instrument_type = str(parsed["instrument_type"]).upper()
        if instrument_type not in allowed and not (instrument_type.endswith("_FUTURE") and "FUTURE" in allowed):
            continue
        grouped[parsed["ccy"]].append(_build_instrument_record_from_quote(asof_date, parsed, q))

    out: Dict[str, Dict[str, object]] = {}
    for ccy, instruments in sorted(grouped.items()):
        by_type: Dict[str, int] = {}
        for x in instruments:
            t = str(x["instrument_type"])
            by_type[t] = by_type.get(t, 0) + 1
        out[ccy] = {
            "asof_date": asof_date,
            "instrument_count": len(instruments),
            "instrument_counts_by_type": by_type,
            "instruments": sorted(instruments, key=lambda x: (float(x["maturity"]), str(x["instrument_type"]))),
        }
    return out


def fit_discount_curves_from_ore_market(
    ore_xml_path: str | Path,
    instrument_types: tuple[str, ...] = ("ZERO", "MM", "IR_SWAP"),
    fit_method: str = "weighted_zero_logdf_v1",
    fit_grid_mode: str = "instrument",
    dense_step_years: float = 0.25,
    future_convexity_mode: str = "external_adjusted_fra",
    future_model_params: RateFutureModelParams | dict[str, object] | None = None,
) -> Dict[str, Dict[str, object]]:
    """Fast per-currency curve fitter from ORE market quotes.

    This is designed as a quick external fitter input path:
      instruments in per currency -> fitted curve points out.
    """
    inst = extract_market_instruments_by_currency(
        ore_xml_path=ore_xml_path,
        instrument_types=instrument_types,
    )
    output: Dict[str, Dict[str, object]] = {}
    for ccy, payload in sorted(inst.items()):
        instruments = payload["instruments"]
        if not instruments:
            continue
        fit = _fit_curve_from_instruments(
            payload["asof_date"],
            instruments,
            fit_method=fit_method,
            fit_grid_mode=fit_grid_mode,
            dense_step_years=dense_step_years,
            future_convexity_mode=future_convexity_mode,
            future_model_params=future_model_params,
        )
        output[ccy] = {
            "asof_date": payload["asof_date"],
            "curve_method": fit_method,
            "fit_grid_mode": fit_grid_mode,
            "dense_step_years": float(dense_step_years),
            "instrument_count": payload["instrument_count"],
            "instrument_counts_by_type": payload["instrument_counts_by_type"],
            "times": [float(x) for x in fit["times"]],
            "zero_rates": [float(x) for x in fit["zero_rates"]],
            "dfs": [float(x) for x in fit["dfs"]],
            "calendar_dates": list(fit["calendar_dates"]),
            "fit_points_count": int(len(fit["times"])),
            "instrument_times": [float(x) for x in fit["instrument_times"]],
            "instrument_zero_rates": [float(x) for x in fit["instrument_zero_rates"]],
            "bootstrap_diagnostics": list(fit.get("bootstrap_diagnostics", [])),
            "future_convexity_mode": str(future_convexity_mode),
            "input_instruments": instruments,
        }
    return output


def fit_discount_curves_from_programmatic_quotes(
    asof_date: str,
    quotes: list[dict[str, object] | tuple[str, float]],
    instrument_types: tuple[str, ...] = ("ZERO", "MM", "IR_SWAP"),
    fit_method: str = "weighted_zero_logdf_v1",
    fit_grid_mode: str = "instrument",
    dense_step_years: float = 0.25,
    future_convexity_mode: str = "external_adjusted_fra",
    future_model_params: RateFutureModelParams | dict[str, object] | None = None,
) -> Dict[str, Dict[str, object]]:
    """Programmatic curve fitting API (no XML/files).

    Designed for external systems that already hold ORE-style quote keys in memory.
    """
    inst = extract_market_instruments_by_currency_from_quotes(
        asof_date=asof_date,
        quotes=quotes,
        instrument_types=instrument_types,
    )
    output: Dict[str, Dict[str, object]] = {}
    for ccy, payload in sorted(inst.items()):
        instruments = payload["instruments"]
        if not instruments:
            continue
        fit = _fit_curve_from_instruments(
            payload["asof_date"],
            instruments,
            fit_method=fit_method,
            fit_grid_mode=fit_grid_mode,
            dense_step_years=dense_step_years,
            future_convexity_mode=future_convexity_mode,
            future_model_params=future_model_params,
        )
        output[ccy] = {
            "asof_date": payload["asof_date"],
            "curve_method": fit_method,
            "fit_grid_mode": fit_grid_mode,
            "dense_step_years": float(dense_step_years),
            "instrument_count": payload["instrument_count"],
            "instrument_counts_by_type": payload["instrument_counts_by_type"],
            "times": [float(x) for x in fit["times"]],
            "zero_rates": [float(x) for x in fit["zero_rates"]],
            "dfs": [float(x) for x in fit["dfs"]],
            "calendar_dates": list(fit["calendar_dates"]),
            "fit_points_count": int(len(fit["times"])),
            "instrument_times": [float(x) for x in fit["instrument_times"]],
            "instrument_zero_rates": [float(x) for x in fit["instrument_zero_rates"]],
            "bootstrap_diagnostics": list(fit.get("bootstrap_diagnostics", [])),
            "future_convexity_mode": str(future_convexity_mode),
            "input_instruments": instruments,
        }
    return output


def fit_projection_curve_with_discount_curve(
    asof_date: str,
    quotes: list[dict[str, object] | tuple[str, float]],
    reference_discount_curve: Callable[[float], float],
    *,
    float_tenor: str,
    spot_calendar: str = "TARGET",
    spot_lag_days: int = 2,
    fixed_calendar: str = "TARGET",
    fixed_frequency: str = "Annual",
    fixed_convention: str = "MF",
    fixed_day_counter: str = "30/360",
    floating_day_counter: str = "A360",
    curve_day_counter: str = "A365",
) -> dict[str, object]:
    """Bootstrap a projection curve from deposits and swaps against a discount curve.

    This covers the common ORE curveconfig pattern where a term IBOR curve is
    calibrated from its deposit and swap quotes while swap cashflows are
    discounted on a separate overnight curve. The curve is interpolated
    log-linearly in discount factors, matching ORE's ``LogLinear`` curve setup.
    """
    anchor = _normalize_date_input(asof_date)
    float_period = str(float_tenor).strip().upper()
    curve_dc = _normalize_day_counter_name(curve_day_counter)
    fixed_dc = str(fixed_day_counter).strip().upper()
    floating_dc = str(floating_day_counter).strip().upper()

    def tenor_parts(text: str) -> tuple[int, str]:
        match = re.fullmatch(r"(\d+)([YMWD])", str(text).strip().upper())
        if match is None:
            raise ValueError(f"Unsupported curve tenor '{text}'")
        return int(match.group(1)), match.group(2)

    def add_months(value: date, months: int) -> date:
        year, month0 = divmod(value.year * 12 + value.month - 1 + months, 12)
        month = month0 + 1
        return date(year, month, min(value.day, monthrange(year, month)[1]))

    def is_business_day(value: date, calendar_name: str) -> bool:
        name = str(calendar_name).strip().upper()
        if value.weekday() >= 5:
            return False
        if name not in {"TARGET", "TARGET2"}:
            return True
        # TARGET holidays used by the EUR swap conventions.
        year = value.year
        a = year % 19
        b = year // 100
        c = year % 100
        d = b // 4
        e = b % 4
        f = (b + 8) // 25
        g = (b - f + 1) // 3
        h = (19 * a + b - d - g + 15) % 30
        i = c // 4
        k = c % 4
        ell = (32 + 2 * e + 2 * i - h - k) % 7
        m = (a + 11 * h + 22 * ell) // 451
        easter_month = (h + ell - 7 * m + 114) // 31
        easter_day = (h + ell - 7 * m + 114) % 31 + 1
        easter_sunday = date(year, easter_month, easter_day)
        holidays = {
            date(year, 1, 1),
            date(year, 5, 1),
            date(year, 12, 25),
            date(year, 12, 26),
            easter_sunday - timedelta(days=2),
            easter_sunday + timedelta(days=1),
        }
        return value not in holidays

    def advance_business_days(value: date, days: int, calendar_name: str) -> date:
        result = value
        direction = 1 if days >= 0 else -1
        count = 0
        while count != days:
            result += timedelta(days=direction)
            if is_business_day(result, calendar_name):
                count += direction
        return result

    def adjust(value: date, convention: str, calendar_name: str) -> date:
        token = str(convention).strip().upper().replace(" ", "")
        if token in {"U", "UNADJUSTED", "NONE"}:
            return value
        if token in {"P", "PRECEDING", "MF", "MODIFIEDFOLLOWING", "MP", "MODIFIEDPRECEDING"}:
            direction = -1 if token in {"P", "PRECEDING", "MP", "MODIFIEDPRECEDING"} else 1
            result = value
            while not is_business_day(result, calendar_name):
                result += timedelta(days=direction)
            modified = token in {"MF", "MODIFIEDFOLLOWING", "MP", "MODIFIEDPRECEDING"}
            if modified and result.month != value.month:
                result = value
                direction *= -1
                while not is_business_day(result, calendar_name):
                    result += timedelta(days=direction)
            return result
        result = value
        while not is_business_day(result, calendar_name):
            result += timedelta(days=1)
        return result

    def add_period(value: date, period: str) -> date:
        count, unit = tenor_parts(period)
        if unit == "Y":
            return add_months(value, count * 12)
        if unit == "M":
            return add_months(value, count)
        if unit == "W":
            return value + timedelta(weeks=count)
        return value + timedelta(days=count)

    def time_from_date(value: date) -> float:
        return _year_fraction_from_day_counter(anchor, value, curve_dc)

    def year_fraction(start: date, end: date, day_counter: str) -> float:
        if day_counter in {"A360", "ACT/360", "ACTUAL/360", "ACTUAL360"}:
            return (end - start).days / 360.0
        if day_counter in {"A365", "A365F", "ACT/365", "ACT/365(FIXED)", "ACTUAL/365(FIXED)"}:
            return (end - start).days / 365.0
        if day_counter in {"30/360", "30E/360", "30E/360E", "30E/360.ISDA"}:
            d1 = min(start.day, 30)
            d2 = min(end.day, 30) if d1 == 30 else end.day
            return ((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)) / 360.0
        raise ValueError(f"Unsupported swap day counter '{day_counter}'")

    def interpolate_log_df(nodes: list[tuple[float, float]], t: float) -> float:
        ordered = sorted(nodes)
        if t <= ordered[0][0]:
            return float(ordered[0][1])
        if t >= ordered[-1][0]:
            return float(ordered[-1][1])
        grid = [point[0] for point in ordered]
        right = int(np.searchsorted(grid, t, side="left"))
        t0, df0 = ordered[right - 1]
        t1, df1 = ordered[right]
        weight = (t - t0) / max(t1 - t0, 1.0e-15)
        return float(np.exp((1.0 - weight) * np.log(max(df0, 1.0e-300)) + weight * np.log(max(df1, 1.0e-300))))

    instruments: list[tuple[str, list[str], float]] = []
    for quote in _normalize_programmatic_quotes(quotes):
        key = str(quote.get("key", "")).strip().upper()
        try:
            value = float(quote.get("value"))
        except (TypeError, ValueError):
            continue
        parts = key.split("/")
        if len(parts) < 5 or parts[0] not in {"MM", "IR_SWAP"} or parts[1] != "RATE":
            continue
        if parts[0] == "IR_SWAP" and (len(parts) < 6 or parts[4] != float_period):
            continue
        instruments.append((parts[0], parts, value))

    deposits = sorted(
        (item for item in instruments if item[0] == "MM" and item[1][-1] == float_period),
        key=lambda item: _safe_tenor_years(item[1][-1]) or 0.0,
    )
    swaps = sorted(
        (item for item in instruments if item[0] == "IR_SWAP"),
        key=lambda item: _safe_tenor_years(item[1][-1]) or 0.0,
    )
    if not deposits or not swaps:
        raise ValueError("Reference-discounted curve bootstrap needs a matching deposit and swap quotes")

    quote_spot_lag = next((int(item[1][3][:-1]) for item in deposits + swaps if item[1][3].endswith("D") and item[1][3][:-1].isdigit()), int(spot_lag_days))
    spot = advance_business_days(anchor, quote_spot_lag, spot_calendar)
    nodes: list[tuple[float, float]] = [(0.0, 1.0)]

    def qdf(value: date, candidate: tuple[date, float] | None = None) -> float:
        trial = list(nodes)
        if candidate is not None:
            trial.append((time_from_date(candidate[0]), float(candidate[1])))
        return interpolate_log_df(trial, time_from_date(value))

    for _, parts, quote_value in deposits:
        deposit_start = advance_business_days(anchor, int(parts[3][:-1]), spot_calendar) if parts[3].endswith("D") and parts[3][:-1].isdigit() else spot
        maturity = adjust(add_period(deposit_start, parts[-1]), fixed_convention, fixed_calendar)
        accrual = year_fraction(deposit_start, maturity, floating_dc)
        start_df = float(reference_discount_curve(time_from_date(deposit_start)))
        end_df = start_df / max(1.0 + quote_value * accrual, 1.0e-12)
        nodes.append((time_from_date(maturity), end_df))

    def schedule(start: date, end: date, period: str, calendar_name: str) -> list[date]:
        result: list[date] = []
        current = add_period(start, period)
        while current < end:
            adjusted = adjust(current, fixed_convention, calendar_name)
            if not result or adjusted > result[-1]:
                result.append(adjusted)
            current = add_period(current, period)
        if not result or result[-1] != end:
            result.append(end)
        return result

    frequency_token = str(fixed_frequency).strip().upper()
    fixed_period = {
        "ANNUAL": "1Y",
        "YEARLY": "1Y",
        "SEMIANNUAL": "6M",
        "SEMI-ANNUAL": "6M",
        "QUARTERLY": "3M",
        "MONTHLY": "1M",
    }.get(frequency_token)
    if fixed_period is None:
        raise ValueError(f"Unsupported fixed swap frequency '{fixed_frequency}'")

    for _, parts, quote_value in swaps:
        maturity = adjust(add_period(spot, parts[-1]), fixed_convention, fixed_calendar)
        maturity_time = time_from_date(maturity)
        if maturity_time <= nodes[-1][0] + 1.0e-12:
            continue
        fixed_dates = schedule(spot, maturity, fixed_period, fixed_calendar)
        floating_dates = schedule(spot, maturity, float_period, fixed_calendar)
        fixed_starts = [spot] + fixed_dates[:-1]
        floating_starts = [spot] + floating_dates[:-1]
        fixed_annuity = sum(
            year_fraction(start, end, fixed_dc) * float(reference_discount_curve(time_from_date(end)))
            for start, end in zip(fixed_starts, fixed_dates)
        )

        def par_error(log_terminal_df: float) -> float:
            terminal_df = float(np.exp(log_terminal_df))
            candidate = (maturity, terminal_df)
            floating_pv = 0.0
            for start, end in zip(floating_starts, floating_dates):
                start_df = qdf(start, candidate)
                end_df = qdf(end, candidate)
                forward = (start_df / max(end_df, 1.0e-300) - 1.0) / max(
                    year_fraction(start, end, floating_dc), 1.0e-15
                )
                floating_pv += forward * year_fraction(start, end, floating_dc) * float(
                    reference_discount_curve(time_from_date(end))
                )
            return quote_value * fixed_annuity - floating_pv

        center = float(np.log(max(float(reference_discount_curve(maturity_time)), 1.0e-12)))
        lower, upper = center - 2.0, center + 2.0
        f_lower, f_upper = par_error(lower), par_error(upper)
        for _ in range(12):
            if f_lower * f_upper <= 0.0:
                break
            lower -= 2.0
            upper += 2.0
            f_lower, f_upper = par_error(lower), par_error(upper)
        if f_lower * f_upper > 0.0:
            raise ValueError(f"Could not bracket swap bootstrap root at {parts[-1]}")
        for _ in range(90):
            middle = 0.5 * (lower + upper)
            f_middle = par_error(middle)
            if f_lower * f_middle <= 0.0:
                upper, f_upper = middle, f_middle
            else:
                lower, f_lower = middle, f_middle
        nodes.append((maturity_time, float(np.exp(0.5 * (lower + upper)))))

    nodes.sort()
    times = np.asarray([point[0] for point in nodes], dtype=float)
    dfs = np.asarray([point[1] for point in nodes], dtype=float)
    zeros = np.zeros_like(times)
    positive = times > 0.0
    zeros[positive] = -np.log(dfs[positive]) / times[positive]
    return {
        "times": times.tolist(),
        "dfs": dfs.tolist(),
        "zero_rates": zeros.tolist(),
        "calendar_dates": list(_calendar_dates_from_times(asof_date, times, curve_dc)),
        "curve_method": "reference_discounted_swap_bootstrap_v1",
        "instrument_count": len(deposits) + len(swaps),
    }


def quote_dicts_from_pairs(
    quote_pairs: list[tuple[str, float]],
) -> list[dict[str, object]]:
    """Small helper to build programmatic quote payloads from tuples.

    Example
    -------
    ``quote_dicts_from_pairs([("ZERO/RATE/USD/1Y", 0.05)])``
    """
    return [{"key": str(k), "value": float(v)} for k, v in quote_pairs]


def _forward_family_tokens(index_name: str) -> set[str]:
    text = str(index_name or "").strip().upper()
    if text.endswith(("0D", "1D", "ON", "O/N")) or "EONIA" in text or "ESTR" in text or "ESTER" in text or "SOFR" in text:
        return {"1D"}
    if "BMA" in text or "SIFMA" in text:
        return {"BMA", "SIFMA"}
    if text.endswith("1M"):
        return {"1M"}
    if text.endswith("3M"):
        return {"1M", "3M"}
    if text.endswith("6M"):
        return {"1M", "3M", "6M"}
    if text.endswith("12M"):
        return {"1M", "3M", "6M", "12M"}
    return set()


def _fit_discount_and_forward_curves_from_market(
    ore_xml_path: str | Path,
    *,
    asof_date: str,
    currency: str,
    forward_index: str,
) -> Dict[str, object]:
    payload = extract_market_instruments_by_currency(ore_xml_path).get(str(currency).upper())
    if payload is None:
        raise ValueError("discount/forward curve extraction is incomplete")
    discount_instruments = list(payload.get("instruments", []))
    if not discount_instruments:
        raise ValueError("discount/forward curve extraction is incomplete")
    discount_fit = _fit_curve_from_instruments(
        asof_date,
        discount_instruments,
        fit_method="weighted_zero_logdf_v1",
        fit_grid_mode="instrument",
        dense_step_years=0.25,
        future_convexity_mode="external_adjusted_fra",
        future_model_params=None,
    )
    family_tokens = _forward_family_tokens(forward_index)
    forward_instruments = [
        ins
        for ins in discount_instruments
        if str(ins.get("instrument_type", "")).upper() == "ZERO"
        or (
            str(ins.get("instrument_type", "")).upper() == "IR_SWAP"
            and any(token in str(ins.get("index", "")).upper() for token in family_tokens)
        )
    ]
    if family_tokens and forward_instruments:
        forward_fit = _fit_curve_from_instruments(
            asof_date,
            forward_instruments,
            fit_method="weighted_zero_logdf_v1",
            fit_grid_mode="instrument",
            dense_step_years=0.25,
            future_convexity_mode="external_adjusted_fra",
            future_model_params=None,
        )
    else:
        forward_fit = discount_fit
    return {"discount_fit": discount_fit, "forward_fit": forward_fit}


def _analytic_params(ore_root: ET.Element, analytic_type: str) -> Dict[str, str]:
    analytic = ore_root.find(f"./Analytics/Analytic[@type='{analytic_type}']")
    if analytic is None:
        return {}
    return {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in analytic.findall("./Parameter")
    }


def _resolve_analytic_output_path(
    ore_root: ET.Element,
    output_path: Path,
    analytic_type: str,
    default_name: str,
) -> Path:
    params = _analytic_params(ore_root, analytic_type)
    filename = (params.get("outputFileName") or "").strip() or default_name
    return (output_path / filename).resolve()


def fitted_curves_to_dataframe(
    fitted_curves_by_ccy: Dict[str, Dict[str, object]],
):
    """Convert fitted per-currency curves into a long-form DataFrame."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required for fitted_curves_to_dataframe()") from exc

    rows = []
    for ccy, payload in fitted_curves_by_ccy.items():
        times = payload.get("times", [])
        dfs = payload.get("dfs", [])
        zeros = payload.get("zero_rates", [])
        dates = payload.get("calendar_dates", [])
        n = len(times)
        if not (len(dfs) == n and len(zeros) == n and len(dates) == n):
            raise ValueError(f"fitted curve arrays length mismatch for currency '{ccy}'")
        for t, df, z, d in zip(times, dfs, zeros, dates):
            rows.append(
                {
                    "ccy": ccy,
                    "asof_date": payload.get("asof_date", ""),
                    "time": float(t),
                    "calendar_date": str(d),
                    "df": float(df),
                    "zero_rate": float(z),
                    "curve_method": payload.get("curve_method", ""),
                    "instrument_count": int(payload.get("instrument_count", 0)),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "ccy",
                "asof_date",
                "time",
                "calendar_date",
                "df",
                "zero_rate",
                "curve_method",
                "instrument_count",
            ]
        )
    df = pd.DataFrame(rows)
    return df.sort_values(["ccy", "time"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------

def load_from_ore_xml(
    ore_xml_path: str | Path,
    trade_id: Optional[str] = None,
    cpty: Optional[str] = None,
    anchor_t0_npv: bool = False,
    lgm_param_source: LGMParamSource = "auto",
    provided_lgm_params: Optional[Union[LGMParams, Dict[str, object]]] = None,
) -> OreSnapshot:
    """Load the complete ORE input set from a single ore.xml entry point.

    Parameters
    ----------
    ore_xml_path:
        Absolute or relative path to the ORE root configuration file
        (e.g. ``ore_measure_lgm.xml``).
    trade_id:
        Trade identifier to load.  If *None*, defaults to the first trade in
        the portfolio XML.
    cpty:
        Counterparty name used to look up CVA in ``xva.csv`` and credit data
        in ``todaysmarket.xml`` / ``market_data.txt``.  If *None*, inferred
        from the trade's ``Envelope/CounterParty`` field.
    anchor_t0_npv:
        If *True*, apply a parallel float-spread shift to the swap legs so
        that the Python t=0 NPV matches ORE's reported t=0 NPV (from
        ``npv.csv``).  This only works correctly when ``discount_column`` and
        ``forward_column`` resolve to the **same** curve (single-curve setup),
        or when the two curves are very close in value.  For the standard
        dual-curve setup (EUR-EONIA disc + EUR-EURIBOR-6M fwd) the anchoring
        can degrade parity.  Defaults to *False*; use
        :func:`~py_ore_tools.irs_xva_utils.apply_parallel_float_spread_shift_to_match_npv`
        directly for fine-grained control.
    lgm_param_source:
        Source policy for LGM parameters. Supported values:
        ``"auto"`` (default), ``"calibration_xml"``, ``"simulation_xml"``,
        ``"ore"`` and ``"provided"``.
    provided_lgm_params:
        Optional explicit LGM parameters used when ``lgm_param_source`` is
        ``"provided"``. Accepts either :class:`LGMParams` or a parameter dict.

    Returns
    -------
    OreSnapshot
        Fully populated snapshot ready for use with the Python LGM.

    Raises
    ------
    FileNotFoundError
        If any required ORE output file is missing (run ORE first).
    ValueError
        If XML structure does not match expected schema or a required field
        is absent.
    """
    ore_xml_path, run_dir, input_dir = _resolve_case_dirs(ore_xml_path)
    base = ore_xml_path.parent  # directory containing ore.xml (e.g. .../Exposure/Input)

    # In ORE the run directory is the *parent* of the inputPath directory.
    # If inputPath is "Input" and the ore.xml lives inside that directory,
    # the run directory is base.parent.  The outputPath is relative to it.
    # ------------------------------------------------------------------
    # 1. Parse ore.xml
    # ------------------------------------------------------------------
    ore_root = ET.parse(ore_xml_path).getroot()

    setup_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Setup/Parameter")
    }
    markets_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Markets/Parameter")
    }

    asof_date = setup_params.get("asofDate", "")
    if not asof_date:
        raise ValueError(f"Missing Setup/asofDate in {ore_xml_path}")

    # inputPath tells us the sub-directory name of the Input folder.
    # ore.xml lives inside that folder, so the ORE run-directory is base.parent.
    # outputPath is relative to that run-directory.
    output_path = _resolve_output_ore_path(setup_params.get("outputPath", "Output"), run_dir)

    todaysmarket_rel = setup_params.get("marketConfigFile", "../../Input/todaysmarket.xml")
    market_data_rel = setup_params.get("marketDataFile", "../../Input/market_20160205_flat.txt")
    curve_config_rel = setup_params.get("curveConfigFile", "../../Input/curveconfig.xml")
    conventions_rel = setup_params.get("conventionsFile", "../../Input/conventions.xml")
    portfolio_rel = setup_params.get("portfolioFile", "portfolio_singleswap.xml")

    todaysmarket_xml = _resolve_ore_path(todaysmarket_rel, input_dir)
    market_data_file = _resolve_ore_path(market_data_rel, input_dir)
    curve_config_file = _resolve_ore_path(curve_config_rel, input_dir)
    conventions_path = _resolve_ore_path(conventions_rel, input_dir)
    portfolio_xml = _resolve_ore_path(portfolio_rel, input_dir)

    sim_config_id = markets_params.get("simulation", "libor")
    pricing_config_id = markets_params.get("pricing", sim_config_id)

    # Simulation config file from Analytics section
    sim_params = _analytic_params(ore_root, "simulation")
    has_explicit_simulation_analytic = bool(sim_params)
    simulation_xml = _resolve_ore_path(sim_params.get("simulationConfigFile", "simulation.xml"), input_dir)
    if not simulation_xml.exists():
        simulation_xml = input_dir / "simulation.xml"

    # ------------------------------------------------------------------
    # 2. Parse simulation.xml when available; otherwise synthesise
    #    deterministic defaults for generic price-only parity cases.
    # ------------------------------------------------------------------
    report_day_counter = "ActualActual(ISDA)"
    npv_params = _analytic_params(ore_root, "npv")
    if simulation_xml.exists():
        sim_root = ET.parse(simulation_xml).getroot()
        domestic_ccy = (
            sim_root.findtext("./DomesticCcy")
            or sim_root.findtext("./CrossAssetModel/DomesticCcy")
            or (npv_params.get("baseCurrency") or "EUR")
        ).strip()
        measure = (
            sim_root.findtext("./Measure")
            or sim_root.findtext("./CrossAssetModel/Measure")
            or "LGM"
        ).strip()
        model_day_counter = _normalize_day_counter_name(
            (
                sim_root.findtext("./DayCounter")
                or sim_root.findtext("./Parameters/DayCounter")
                or "A365F"
            ).strip()
        )
        seed = int((sim_root.findtext("./Seed") or sim_root.findtext("./Parameters/Seed") or "42").strip())
        n_samples = int((sim_root.findtext("./Samples") or sim_root.findtext("./Parameters/Samples") or "1000").strip())
        node_tenors = load_simulation_yield_tenors(str(simulation_xml))
    else:
        domestic_ccy = (npv_params.get("baseCurrency") or "EUR").strip() or "EUR"
        measure = "LGM"
        model_day_counter = "A365F"
        seed = 42
        n_samples = 0
        node_tenors = np.asarray([], dtype=float)

    # ------------------------------------------------------------------
    # 3. Parse portfolio.xml: trade_id, cpty, netting_set, float_index
    # ------------------------------------------------------------------
    if not portfolio_xml.exists():
        raise FileNotFoundError(f"portfolio xml not found: {portfolio_xml}")

    portfolio_root = ET.parse(portfolio_xml).getroot()

    if trade_id is None:
        trade_id = _get_first_trade_id(portfolio_root)
    trade_type = _get_trade_type(portfolio_root, trade_id)
    if cpty is None:
        cpty = _get_cpty_from_portfolio(portfolio_root, trade_id)

    if trade_type == "Swap" and not has_explicit_simulation_analytic:
        trade_ccy = _get_single_trade_currency(portfolio_root, trade_id)
        if trade_ccy:
            domestic_ccy = trade_ccy

    netting_set_id = _get_netting_set_from_portfolio(portfolio_root, trade_id)
    float_index = _get_float_index(portfolio_root, trade_id) if trade_type == "Swap" else ""

    # ------------------------------------------------------------------
    # 4. Parse todaysmarket.xml → discount curve column
    # ------------------------------------------------------------------
    if not todaysmarket_xml.exists():
        raise FileNotFoundError(f"todaysmarket.xml not found: {todaysmarket_xml}")

    tm_root = ET.parse(todaysmarket_xml).getroot()
    discount_column = _resolve_discount_column(tm_root, pricing_config_id, domestic_ccy)
    xva_discount_column = _resolve_discount_column(tm_root, sim_config_id, domestic_ccy)
    forward_column = float_index or discount_column

    xva_params = _analytic_params(ore_root, "xva")
    requested_xva_metrics = tuple(
        metric
        for metric, enabled in (
            ("CVA", xva_params.get("cva", "Y")),
            ("DVA", xva_params.get("dva", "N")),
            ("FVA", xva_params.get("fva", "N")),
            ("MVA", xva_params.get("mva", "N")),
        )
        if xva_params and str(enabled).strip().upper() == "Y"
    )
    calc_type = str(xva_params.get("calculationType", "Symmetric")).strip().lower()
    if (
        "CVA" in requested_xva_metrics
        and "DVA" not in requested_xva_metrics
        and calc_type == "symmetric"
        and (xva_params.get("dvaName") or "").strip()
    ):
        requested_xva_metrics = (*requested_xva_metrics, "DVA")
    borrowing_curve_column = (xva_params.get("fvaBorrowingCurve") or "").strip() or None
    lending_curve_column = (xva_params.get("fvaLendingCurve") or "").strip() or None

    # ------------------------------------------------------------------
    # 5. Determine LGM parameters (calibration.xml preferred)
    # ------------------------------------------------------------------
    if simulation_xml.exists():
        params_dict, alpha_source, calibration_xml = resolve_lgm_params(
            ore_xml_path=str(ore_xml_path),
            input_dir=input_dir,
            output_path=output_path,
            market_data_path=market_data_file,
            curve_config_path=curve_config_file,
            conventions_path=conventions_path,
            todaysmarket_xml_path=todaysmarket_xml,
            simulation_xml_path=simulation_xml,
            domestic_ccy=domestic_ccy,
            lgm_param_source=lgm_param_source,
            provided_lgm_params=provided_lgm_params,
        )
    else:
        if str(lgm_param_source or "auto").strip().lower() in {"provided", "dataclass"}:
            if provided_lgm_params is None:
                raise ValueError("provided_lgm_params is required when lgm_param_source='provided'")
            if isinstance(provided_lgm_params, LGMParams):
                params_dict = {
                    "alpha_times": np.asarray(provided_lgm_params.alpha_times, dtype=float),
                    "alpha_values": np.asarray(provided_lgm_params.alpha_values, dtype=float),
                    "kappa_times": np.asarray(provided_lgm_params.kappa_times, dtype=float),
                    "kappa_values": np.asarray(provided_lgm_params.kappa_values, dtype=float),
                    "shift": float(provided_lgm_params.shift),
                    "scaling": float(provided_lgm_params.scaling),
                }
            else:
                params_dict = {
                    "alpha_times": np.asarray(provided_lgm_params.get("alpha_times", []), dtype=float),
                    "alpha_values": np.asarray(provided_lgm_params.get("alpha_values", [0.01]), dtype=float),
                    "kappa_times": np.asarray(provided_lgm_params.get("kappa_times", []), dtype=float),
                    "kappa_values": np.asarray(provided_lgm_params.get("kappa_values", [0.03]), dtype=float),
                    "shift": float(provided_lgm_params.get("shift", 0.0)),
                    "scaling": float(provided_lgm_params.get("scaling", 1.0)),
                }
            alpha_source = "provided"
        else:
            params_dict = {
                "alpha_times": np.asarray([1.0], dtype=float),
                "alpha_values": np.asarray([0.01, 0.01], dtype=float),
                "kappa_times": np.asarray([1.0], dtype=float),
                "kappa_values": np.asarray([0.03, 0.03], dtype=float),
                "shift": 0.0,
                "scaling": 1.0,
            }
            alpha_source = "synthetic"
        calibration_xml = None

    lgm_params = LGMParams(
        alpha_times=tuple(float(x) for x in params_dict["alpha_times"]),
        alpha_values=tuple(float(x) for x in params_dict["alpha_values"]),
        kappa_times=tuple(float(x) for x in params_dict["kappa_times"]),
        kappa_values=tuple(float(x) for x in params_dict["kappa_values"]),
        shift=float(params_dict["shift"]),
        scaling=float(params_dict["scaling"]),
    )

    # ------------------------------------------------------------------
    # 6. Load output CSVs
    # ------------------------------------------------------------------
    curves_csv = _resolve_analytic_output_path(ore_root, output_path, "curves", "curves.csv")
    cashflow_csv = _resolve_analytic_output_path(ore_root, output_path, "cashflow", "flows.csv")
    exposure_csv = output_path / f"exposure_trade_{trade_id}.csv"
    xva_csv = _resolve_analytic_output_path(ore_root, output_path, "xva", "xva.csv")
    npv_csv = _resolve_analytic_output_path(ore_root, output_path, "npv", "npv.csv")

    if not npv_csv.exists():
        raise FileNotFoundError(
            f"ORE output file not found (run ORE first): {npv_csv}"
        )

    if curves_csv.exists():
        curve_dates_by_col = _load_ore_discount_pairs_by_columns_with_day_counter(
            str(curves_csv), [discount_column], asof_date=asof_date, day_counter=model_day_counter
        )
        _, curve_times_disc, curve_dfs_disc = curve_dates_by_col[discount_column]
        p0_disc = build_discount_curve_from_discount_pairs(
            list(zip(curve_times_disc, curve_dfs_disc))
        )

        if forward_column == discount_column:
            curve_times_fwd = curve_times_disc
            curve_dfs_fwd = curve_dfs_disc
            p0_fwd = p0_disc
        else:
            _, curve_times_fwd, curve_dfs_fwd = _load_ore_discount_pairs_by_columns_with_day_counter(
                str(curves_csv), [forward_column], asof_date=asof_date, day_counter=model_day_counter
            )[forward_column]
            p0_fwd = build_discount_curve_from_discount_pairs(
                list(zip(curve_times_fwd, curve_dfs_fwd))
            )

        if xva_discount_column == discount_column:
            curve_times_xva_disc = curve_times_disc
            curve_dfs_xva_disc = curve_dfs_disc
            p0_xva_disc = p0_disc
        elif xva_discount_column == forward_column:
            curve_times_xva_disc = curve_times_fwd
            curve_dfs_xva_disc = curve_dfs_fwd
            p0_xva_disc = p0_fwd
        else:
            _, curve_times_xva_disc, curve_dfs_xva_disc = _load_ore_discount_pairs_by_columns_with_day_counter(
                str(curves_csv), [xva_discount_column], asof_date=asof_date, day_counter=model_day_counter
            )[xva_discount_column]
            p0_xva_disc = build_discount_curve_from_discount_pairs(
                list(zip(curve_times_xva_disc, curve_dfs_xva_disc))
            )
    else:
        fit_payload = _fit_discount_and_forward_curves_from_market(
            ore_xml_path,
            asof_date=asof_date,
            currency=domestic_ccy,
            forward_index=forward_column,
        )
        discount_fit = fit_payload["discount_fit"]
        forward_fit = fit_payload["forward_fit"]
        curve_times_disc = np.asarray(discount_fit["times"], dtype=float)
        curve_dfs_disc = np.asarray(discount_fit["dfs"], dtype=float)
        curve_times_fwd = np.asarray(forward_fit["times"], dtype=float)
        curve_dfs_fwd = np.asarray(forward_fit["dfs"], dtype=float)
        p0_disc = build_discount_curve_from_discount_pairs(list(zip(curve_times_disc, curve_dfs_disc)))
        p0_fwd = build_discount_curve_from_discount_pairs(list(zip(curve_times_fwd, curve_dfs_fwd)))
        curve_times_xva_disc = curve_times_disc
        curve_dfs_xva_disc = curve_dfs_disc
        p0_xva_disc = p0_disc

    curve_times_borrow = None
    curve_dfs_borrow = None
    p0_borrow = None
    if curves_csv.exists() and borrowing_curve_column:
        _, curve_times_borrow, curve_dfs_borrow = _load_ore_discount_pairs_by_columns_with_day_counter(
            str(curves_csv), [borrowing_curve_column], asof_date=asof_date, day_counter=model_day_counter
        )[borrowing_curve_column]
        p0_borrow = build_discount_curve_from_discount_pairs(
            list(zip(curve_times_borrow, curve_dfs_borrow))
        )

    curve_times_lend = None
    curve_dfs_lend = None
    p0_lend = None
    if curves_csv.exists() and lending_curve_column:
        _, curve_times_lend, curve_dfs_lend = _load_ore_discount_pairs_by_columns_with_day_counter(
            str(curves_csv), [lending_curve_column], asof_date=asof_date, day_counter=model_day_counter
        )[lending_curve_column]
        p0_lend = build_discount_curve_from_discount_pairs(
            list(zip(curve_times_lend, curve_dfs_lend))
        )

    # Exposure profile
    if exposure_csv.exists():
        exposure = load_ore_exposure_profile(str(exposure_csv))
        exposure_times = exposure["time"]
        exposure_dates = exposure["date"]
        exposure_model_times = np.asarray(
            [_year_fraction_from_day_counter(asof_date, d, model_day_counter) for d in exposure_dates],
            dtype=float,
        )
        ore_epe = exposure["epe"]
        ore_ene = exposure["ene"]
    else:
        exposure_times = np.asarray([], dtype=float)
        exposure_dates = np.asarray([], dtype=str)
        exposure_model_times = np.asarray([], dtype=float)
        ore_epe = np.asarray([], dtype=float)
        ore_ene = np.asarray([], dtype=float)

    # ORE XVA: prefer the trade row when xva.csv contains one, otherwise fall
    # back to the aggregate netting-set row.
    if xva_csv.exists():
        xva_row, _ = _load_ore_xva_reference_row(
            xva_csv,
            trade_id=trade_id,
            netting_set_id=netting_set_id or cpty,
        )
        ore_cva = xva_row["cva"]
        ore_dva = xva_row["dva"]
        ore_fba = xva_row["fba"]
        ore_fca = xva_row["fca"]
        ore_basel_epe = xva_row["basel_epe"]
        ore_basel_eepe = xva_row["basel_eepe"]
    else:
        ore_cva = 0.0
        ore_dva = 0.0
        ore_fba = 0.0
        ore_fca = 0.0
        ore_basel_epe = 0.0
        ore_basel_eepe = 0.0

    # ORE t0 NPV
    npv_row = _load_ore_npv_details(npv_csv, trade_id=trade_id)
    ore_t0_npv = npv_row["npv"]

    # ------------------------------------------------------------------
    # 7. Build swap legs directly from portfolio.xml.
    # ------------------------------------------------------------------
    legs = {"node_tenors": node_tenors}
    leg_source = "generic"
    if trade_type == "Swap":
        leg_source = "portfolio"
        legs = load_swap_legs_from_portfolio(
            str(portfolio_xml), trade_id=trade_id, asof_date=asof_date, time_day_counter=model_day_counter
        )
        legs["node_tenors"] = node_tenors
        legs = calibrate_float_spreads_from_coupon(legs, p0_fwd, t0=0.0)
    float_index_by_leg = np.asarray(legs.get("float_index_by_leg", []), dtype=object)
    float_index_names = tuple(
        dict.fromkeys(
            str(name).strip().upper()
            for name in float_index_by_leg
            if str(name).strip()
        )
    )
    trade_float_index2 = float_index_names[1] if len(float_index_names) > 1 else ""

    # Optional: anchor Python t=0 NPV to ORE's reported NPV.
    # This applies a parallel float-spread shift that absorbs residual
    # day-count and curve-convention differences between ORE and Python.
    if anchor_t0_npv and trade_type == "Swap":
        legs = apply_parallel_float_spread_shift_to_match_npv(
            legs, p0_disc, ore_t0_npv, t0=0.0
        )

    # ------------------------------------------------------------------
    # 8. Load credit inputs (hazard + recovery): counterparty and own (DVA)
    # ------------------------------------------------------------------
    credit = {
        "recovery": 0.0,
        "hazard_times": np.asarray([], dtype=float),
        "hazard_rates": np.asarray([], dtype=float),
    }
    dva_name = (xva_params.get("dvaName") or "").strip() or None
    own_credit = None
    if (requested_xva_metrics or xva_csv.exists()) and market_data_file.exists():
        credit = load_ore_default_curve_inputs(
            str(todaysmarket_xml), str(market_data_file), cpty_name=cpty
        )
        dva_name = dva_name or "BANK"
        if dva_name and dva_name != cpty:
            try:
                own_credit = load_ore_default_curve_inputs(
                    str(todaysmarket_xml), str(market_data_file), cpty_name=dva_name
                )
            except (ValueError, FileNotFoundError):
                pass

    return OreSnapshot(
        ore_xml_path=str(ore_xml_path),
        asof_date=asof_date,
        lgm_params=lgm_params,
        alpha_source=alpha_source,
        measure=measure,
        seed=seed,
        n_samples=n_samples,
        domestic_ccy=domestic_ccy,
        node_tenors=node_tenors,
        model_day_counter=model_day_counter,
        report_day_counter=report_day_counter,
        trade_id=trade_id,
        trade_type=trade_type,
        counterparty=cpty,
        netting_set_id=netting_set_id,
        legs=legs,
        discount_column=discount_column,
        forward_column=forward_column,
        trade_float_index2=trade_float_index2,
        xva_discount_column=xva_discount_column,
        curve_times_disc=curve_times_disc,
        curve_dfs_disc=curve_dfs_disc,
        curve_times_fwd=curve_times_fwd,
        curve_dfs_fwd=curve_dfs_fwd,
        curve_times_xva_disc=curve_times_xva_disc,
        curve_dfs_xva_disc=curve_dfs_xva_disc,
        borrowing_curve_column=borrowing_curve_column,
        lending_curve_column=lending_curve_column,
        curve_times_borrow=curve_times_borrow,
        curve_dfs_borrow=curve_dfs_borrow,
        curve_times_lend=curve_times_lend,
        curve_dfs_lend=curve_dfs_lend,
        p0_disc=p0_disc,
        p0_fwd=p0_fwd,
        p0_xva_disc=p0_xva_disc,
        p0_borrow=p0_borrow,
        p0_lend=p0_lend,
        exposure_times=exposure_times,
        exposure_dates=exposure_dates,
        exposure_model_times=exposure_model_times,
        ore_epe=ore_epe,
        ore_ene=ore_ene,
        ore_t0_npv=ore_t0_npv,
        ore_cva=ore_cva,
        ore_maturity_date=npv_row["maturity_date"],
        ore_maturity_time=npv_row["maturity_time"],
        ore_basel_epe=ore_basel_epe,
        ore_basel_eepe=ore_basel_eepe,
        recovery=float(credit["recovery"]),
        hazard_times=credit["hazard_times"],
        hazard_rates=credit["hazard_rates"],
        ore_dva=ore_dva,
        ore_fba=ore_fba,
        ore_fca=ore_fca,
        own_hazard_times=own_credit["hazard_times"] if own_credit else None,
        own_hazard_rates=own_credit["hazard_rates"] if own_credit else None,
        own_recovery=float(own_credit["recovery"]) if own_credit else None,
        leg_source=leg_source,
        requested_xva_metrics=requested_xva_metrics,
        own_name=dva_name,
        portfolio_xml_path=str(portfolio_xml),
        todaysmarket_xml_path=str(todaysmarket_xml),
        market_data_path=str(market_data_file),
        simulation_xml_path=str(simulation_xml) if simulation_xml.exists() else None,
        calibration_xml_path=str(calibration_xml) if calibration_xml is not None and calibration_xml.exists() else None,
        curves_csv_path=str(curves_csv) if curves_csv.exists() else None,
        exposure_csv_path=str(exposure_csv) if exposure_csv.exists() else None,
        xva_csv_path=str(xva_csv) if xva_csv.exists() else None,
        npv_csv_path=str(npv_csv),
        flows_csv_path=str(cashflow_csv) if cashflow_csv.exists() else None,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _get_first_trade_id(portfolio_root: ET.Element) -> str:
    trade = portfolio_root.find("./Trade")
    if trade is not None:
        tid = trade.attrib.get("id", "").strip()
        if tid:
            return tid
    raise ValueError("No trades found in portfolio XML")


def _portfolio_trade_lookup(portfolio_root: ET.Element) -> Dict[str, ET.Element]:
    key = id(portfolio_root)
    cached = _PORTFOLIO_TRADE_LOOKUP_CACHE.get(key)
    if cached is not None and cached[0] is portfolio_root:
        return cached[1]
    lookup: Dict[str, ET.Element] = {}
    for trade in portfolio_root.findall("./Trade"):
        trade_id = (trade.attrib.get("id", "") or "").strip()
        if trade_id:
            lookup[trade_id] = trade
    _PORTFOLIO_TRADE_LOOKUP_CACHE[key] = (portfolio_root, lookup)
    return lookup


def _get_cpty_from_portfolio(portfolio_root: ET.Element, trade_id: str) -> str:
    trade = _portfolio_trade_lookup(portfolio_root).get(trade_id)
    if trade is not None:
        cpty = (trade.findtext("./Envelope/CounterParty") or "").strip()
        if cpty:
            return cpty
    raise ValueError(f"CounterParty not found for trade '{trade_id}'")


def _get_netting_set_from_portfolio(portfolio_root: ET.Element, trade_id: str) -> str:
    trade = _portfolio_trade_lookup(portfolio_root).get(trade_id)
    if trade is not None:
        ns = (trade.findtext("./Envelope/NettingSetId") or "").strip()
        return ns
    return ""


def _get_trade_type(portfolio_root: ET.Element, trade_id: str) -> str:
    trade = _portfolio_trade_lookup(portfolio_root).get(trade_id)
    if trade is not None:
        trade_type = (trade.findtext("./TradeType") or "").strip()
        if trade_type:
            return trade_type
    raise ValueError(f"TradeType not found for trade '{trade_id}'")


def _get_float_index(portfolio_root: ET.Element, trade_id: str) -> str:
    """Return the floating index name from the swap's FloatingLegData.

    This name is also the column header in curves.csv for the forwarding curve.
    """
    trade = _portfolio_trade_lookup(portfolio_root).get(trade_id)
    if trade is not None:
        idx = trade.findtext("./SwapData/LegData/FloatingLegData/Index")
        if idx is not None:
            return idx.strip()
    raise ValueError(
        f"FloatingLegData/Index not found for trade '{trade_id}' in portfolio XML"
    )


def _get_single_trade_currency(portfolio_root: ET.Element, trade_id: str) -> str:
    trade = _portfolio_trade_lookup(portfolio_root).get(trade_id)
    if trade is None:
        return ""
    currencies = {
        (node.text or "").strip()
        for node in trade.findall("./SwapData/LegData/Currency")
        if (node.text or "").strip()
    }
    if len(currencies) == 1:
        return next(iter(currencies))
    return ""


def _handle_to_curve_name(tm_root: ET.Element, handle: str) -> str:
    """Resolve a curve handle (e.g. 'Yield/EUR/EUR6M') to its curves.csv column name.

    Searches both YieldCurves groups and IndexForwardingCurves groups because
    the curves.csv column name is the ``name`` attribute of either a YieldCurve
    or an Index element, whichever links to the handle.
    """
    # 1. Search YieldCurves groups
    for yc_group in tm_root.findall("./YieldCurves"):
        for yc in yc_group.findall("./YieldCurve"):
            if (yc.text or "").strip() == handle:
                name = yc.attrib.get("name", "").strip()
                if name:
                    return name

    # 2. Search IndexForwardingCurves groups (covers OIS-discount scenarios)
    for fc_group in tm_root.findall("./IndexForwardingCurves"):
        for idx_elem in fc_group.findall("./Index"):
            if (idx_elem.text or "").strip() == handle:
                name = idx_elem.attrib.get("name", "").strip()
                if name:
                    return name

    # Some ORE curves.csv files collapse discount handles like
    # ``Yield/EUR/EUR1D`` or cross-currency discount handles like
    # ``Yield/USD/USD-IN-EUR`` down to the bare currency column instead of
    # exposing a dedicated alias in todaysmarket.xml. When the explicit XML
    # indirection is absent, fall back to that convention so the Python parity
    # tools can still consume ORE output curves.
    parts = [p.strip() for p in handle.split("/") if p.strip()]
    if len(parts) == 3 and parts[0] == "Yield":
        ccy = parts[1].upper()
        if parts[2].upper().startswith(f"{ccy}-IN-"):
            return ccy
        return ccy

    raise ValueError(
        f"Could not resolve column name for curve handle '{handle}' in todaysmarket.xml. "
        f"Searched all YieldCurves and IndexForwardingCurves groups."
    )


def _resolve_discount_column(
    tm_root: ET.Element,
    sim_config_id: str,
    domestic_ccy: str,
) -> str:
    """Traverse the todaysmarket.xml XML chain to find the curves.csv column name
    for the discount curve of *domestic_ccy* under the *sim_config_id* market config.

    Chain:
      Configuration[@id=sim_config_id]
        → DiscountingCurvesId (e.g. "inccy_swap")
      DiscountingCurves[@id=disc_curves_id]
        /DiscountingCurve[@currency=domestic_ccy]
        → curve handle  (e.g. "Yield/EUR/EUR6M")
      YieldCurves or IndexForwardingCurves
        /[element with text == handle]
        → @name  (e.g. "EUR-EURIBOR-6M")  ← this is the curves.csv column
    """
    disc_curves_id = _resolve_todaysmarket_section_id(
        tm_root,
        sim_config_id,
        "DiscountingCurvesId",
        "DiscountingCurves",
    )
    if not disc_curves_id:
        raise ValueError(
            f"todaysmarket.xml has no DiscountingCurves mapping for config '{sim_config_id}'. "
            f"Check that Markets/simulation in ore.xml matches a Configuration id or a direct DiscountingCurves id."
        )

    disc_curves = tm_root.find(f"./DiscountingCurves[@id='{disc_curves_id}']")
    if disc_curves is None:
        raise ValueError(
            f"todaysmarket.xml has no DiscountingCurves[@id='{disc_curves_id}']"
        )

    handle_elem = disc_curves.find(f"./DiscountingCurve[@currency='{domestic_ccy}']")
    if handle_elem is None:
        raise ValueError(
            f"DiscountingCurves[@id='{disc_curves_id}'] has no "
            f"DiscountingCurve[@currency='{domestic_ccy}']"
        )

    handle = (handle_elem.text or "").strip()
    if not handle:
        raise ValueError(
            f"DiscountingCurve[@currency='{domestic_ccy}'] handle is empty"
        )

    return _handle_to_curve_name(tm_root, handle)


def _resolve_discount_columns_by_currency(
    tm_root: ET.Element,
    config_id: str,
) -> Dict[str, Dict[str, str]]:
    """Resolve discounting curve handles and curves.csv columns for all currencies."""
    disc_curves_id = _resolve_todaysmarket_section_id(
        tm_root,
        config_id,
        "DiscountingCurvesId",
        "DiscountingCurves",
    )
    if not disc_curves_id:
        raise ValueError(
            f"todaysmarket.xml has no DiscountingCurves mapping for config '{config_id}'. "
            f"Check analytics configuration id."
        )

    disc_curves = tm_root.find(f"./DiscountingCurves[@id='{disc_curves_id}']")
    if disc_curves is None:
        raise ValueError(
            f"todaysmarket.xml has no DiscountingCurves[@id='{disc_curves_id}']"
        )

    out: Dict[str, Dict[str, str]] = {}
    for node in disc_curves.findall("./DiscountingCurve"):
        ccy = (node.attrib.get("currency", "") or "").strip()
        handle = (node.text or "").strip()
        if not ccy or not handle:
            continue
        out[ccy] = {
            "curve_id": handle,
            "source_column": _handle_to_curve_name(tm_root, handle),
        }

    if not out:
        raise ValueError(
            f"DiscountingCurves[@id='{disc_curves_id}'] has no valid DiscountingCurve nodes"
        )
    return out


def _normalize_date_input(d: str | date) -> date:
    if isinstance(d, date):
        return d
    txt = str(d).strip()
    if len(txt) == 8 and txt.isdigit():
        return datetime.strptime(txt, "%Y%m%d").date()
    return datetime.strptime(txt, "%Y-%m-%d").date()


def _market_data_date_tokens(asof_date: str | date) -> set[str]:
    asof = _normalize_date_input(asof_date)
    return {asof.isoformat(), asof.strftime("%Y%m%d")}


def _days_in_year(year: int) -> int:
    return 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365


def _year_fraction_actual_actual_isda(start: date, end: date) -> float:
    if end == start:
        return 0.0
    sign = 1.0
    if end < start:
        start, end = end, start
        sign = -1.0
    total = 0.0
    cur = start
    while cur.year < end.year:
        year_end = date(cur.year + 1, 1, 1)
        total += (year_end - cur).days / _days_in_year(cur.year)
        cur = year_end
    total += (end - cur).days / _days_in_year(cur.year)
    return sign * total


def _normalize_day_counter_name(day_counter: str) -> str:
    dc = str(day_counter).strip().upper().replace(" ", "")
    aliases = {
        "A365": "A365F",
        "ACTUAL/365(FIXED)": "A365F",
        "ACTUAL365FIXED": "A365F",
        "ACT/365(FIXED)": "A365F",
        "A365F": "A365F",
        "ACTUALACTUAL(ISDA)": "ActualActual(ISDA)",
        "ACT/ACT(ISDA)": "ActualActual(ISDA)",
        "ACTUALACTUALISDA": "ActualActual(ISDA)",
        "ACT/ACT": "ActualActual(ISDA)",
        "ACTUAL/ACTUAL": "ActualActual(ISDA)",
        "ACTUALACTUAL": "ActualActual(ISDA)",
        "ACT": "ActualActual(ISDA)",
        "30E/360": "30E/360",
        "30E/360E": "30E/360E",
        "30E/360.ISDA": "30E/360.ISDA",
        "30E/360.ICMA": "30E/360",
    }
    return aliases.get(dc, day_counter)


def _year_fraction_from_day_counter(
    start: str | date,
    end: str | date,
    day_counter: str,
) -> float:
    start_date = _normalize_date_input(start)
    end_date = _normalize_date_input(end)
    dc = _normalize_day_counter_name(day_counter)
    if dc == "A365F":
        return (end_date - start_date).days / 365.0
    if dc == "ActualActual(ISDA)":
        return _year_fraction_actual_actual_isda(start_date, end_date)
    if dc in {"30E/360", "30E/360E", "30E/360.ISDA"}:
        d1 = min(start_date.day, 30)
        d2 = min(end_date.day, 30) if d1 == 30 else end_date.day
        return ((end_date.year - start_date.year) * 360 + (end_date.month - start_date.month) * 30 + (d2 - d1)) / 360.0
    raise ValueError(f"Unsupported day counter '{day_counter}'")


def _date_from_time_with_day_counter(asof_date: str, t: float, day_counter: str) -> str:
    base = _normalize_date_input(asof_date)
    dc = _normalize_day_counter_name(day_counter)
    if dc == "A365F":
        return (base + timedelta(days=int(round(float(t) * 365.0)))).isoformat()
    if dc == "ActualActual(ISDA)":
        target = float(t)
        lo = base
        hi = base + timedelta(days=max(int(np.ceil(abs(target) * 366.0)) + 3, 3))
        if target < 0.0:
            hi = base
            lo = base - timedelta(days=max(int(np.ceil(abs(target) * 366.0)) + 3, 3))
        best = base
        best_err = abs(_year_fraction_from_day_counter(base, base, dc) - target)
        cur = lo
        while cur <= hi:
            err = abs(_year_fraction_from_day_counter(base, cur, dc) - target)
            if err < best_err:
                best = cur
                best_err = err
            cur += timedelta(days=1)
        return best.isoformat()
    raise ValueError(f"Unsupported day counter '{day_counter}'")


def _load_ore_discount_pairs_by_columns_with_day_counter(
    curves_csv: str,
    discount_columns: list[str],
    *,
    asof_date: str,
    day_counter: str,
) -> Dict[str, tuple[tuple[str, ...], np.ndarray, np.ndarray]]:
    columns = [c for c in discount_columns if c]
    if not columns:
        raise ValueError("discount_columns must contain at least one column name")

    requested = list(dict.fromkeys(columns))
    rows = []
    with open(curves_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError("curves.csv appears empty")
    if "Date" not in rows[0]:
        raise ValueError("curves.csv missing Date column")
    available_columns = [str(name) for name in rows[0].keys() if name is not None]
    normalized_columns = {
        _normalize_curve_name(column): column
        for column in available_columns
    }
    resolved_columns: Dict[str, str] = {}
    missing: list[str] = []
    for requested_name in requested:
        actual = normalized_columns.get(_normalize_curve_name(requested_name))
        if actual is None:
            missing.append(requested_name)
            continue
        resolved_columns[requested_name] = actual
    if missing:
        raise ValueError(f"curves.csv missing requested discount columns: {missing}")

    base_dates: list[str] = []
    times: list[float] = []
    for r in rows:
        d = str(r["Date"])
        base_dates.append(d)
        times.append(_year_fraction_from_day_counter(asof_date, d, day_counter))

    times_arr = np.asarray(times, dtype=float)
    uniq_t, idx = np.unique(times_arr, return_index=True)
    uniq_dates = tuple(base_dates[i] for i in idx)

    out: Dict[str, tuple[tuple[str, ...], np.ndarray, np.ndarray]] = {}
    for c in requested:
        actual_column = resolved_columns[c]
        dfs_arr = np.asarray([float(r[actual_column]) for r in rows], dtype=float)
        uniq_df = dfs_arr[idx].copy()
        dates = uniq_dates
        if uniq_t[0] > 1.0e-12:
            t = np.insert(uniq_t, 0, 0.0)
            df = np.insert(uniq_df, 0, 1.0)
            dates = (asof_date,) + dates
        else:
            t = uniq_t.copy()
            df = uniq_df
            if t[0] == 0.0:
                df[0] = 1.0
                dates = (asof_date,) + dates[1:]
        out[c] = (dates, t, df)
    return out


def _calendar_dates_from_times(
    asof_date: str,
    times: np.ndarray,
    day_counter: str = "A365F",
) -> tuple[str, ...]:
    return tuple(_date_from_time_with_day_counter(asof_date, float(t), day_counter) for t in times)


def _resolve_ore_run_files(
    ore_xml_path: str | Path,
) -> tuple[Path, str, Path, Path, Path]:
    """Resolve core ORE files from ore.xml."""
    ore_xml = Path(ore_xml_path).resolve()
    ore_root = ET.parse(ore_xml).getroot()
    setup_params = {
        n.attrib.get("name", ""): (n.text or "").strip()
        for n in ore_root.findall("./Setup/Parameter")
    }
    asof_date = setup_params.get("asofDate", "")
    if not asof_date:
        raise ValueError(f"Missing Setup/asofDate in {ore_xml}")
    _, run_dir, input_dir = _resolve_case_dirs(ore_xml)
    output_path = _resolve_output_ore_path(setup_params.get("outputPath", "Output"), run_dir)
    todaysmarket_xml = _resolve_ore_path(setup_params.get("marketConfigFile", "../../Input/todaysmarket.xml"), input_dir)
    market_data_file = _resolve_ore_path(setup_params.get("marketDataFile", "../../Input/market_20160205_flat.txt"), input_dir)
    portfolio_xml = _resolve_ore_path(setup_params.get("portfolioFile", "portfolio.xml"), input_dir)
    return ore_xml, asof_date, market_data_file, todaysmarket_xml, output_path


def _parse_zero_quote_date_token(token: str, asof_date: Optional[str]) -> Optional[float]:
    if not asof_date:
        return None
    token_text = str(token).strip()
    try:
        if re.fullmatch(r"\d{8}", token_text):
            pillar_date = datetime.strptime(token_text, "%Y%m%d").date()
        else:
            pillar_date = _normalize_date_input(token_text)
        anchor_date = _normalize_date_input(asof_date)
    except Exception:
        return None
    maturity = _year_fraction_from_day_counter(anchor_date, pillar_date, "A365F")
    if maturity <= 0.0:
        return None
    return float(maturity)


def _parse_market_instrument_key(key: str, asof_date: Optional[str] = None) -> Optional[Dict[str, object]]:
    parts = key.strip().upper().split("/")
    if len(parts) < 4:
        return None

    # ZERO/RATE/CCY/TENOR
    if parts[0] == "ZERO" and parts[1] == "RATE":
        ccy = parts[2]
        tenor = parts[-1]
        maturity = _safe_tenor_years(tenor)
        if maturity is None:
            maturity = _parse_zero_quote_date_token(tenor, asof_date)
        if maturity is None:
            return None
        return {
            "instrument_type": "ZERO",
            "ccy": ccy,
            "tenor": tenor,
            "maturity": maturity,
            "index": "",
        }

    # MM/RATE/CCY/.../TENOR
    if parts[0] == "MM" and parts[1] == "RATE":
        ccy = parts[2]
        tenor = parts[-1]
        maturity = _safe_tenor_years(tenor)
        if maturity is None:
            return None
        idx = parts[3] if len(parts) > 4 else ""
        return {
            "instrument_type": "MM",
            "ccy": ccy,
            "tenor": tenor,
            "maturity": maturity,
            "index": idx,
        }

    # IR_SWAP/RATE/CCY/.../TENOR
    if parts[0] == "IR_SWAP" and parts[1] == "RATE":
        ccy = parts[2]
        tenor = parts[-1]
        maturity = _safe_tenor_years(tenor)
        if maturity is None:
            return None
        idx = parts[4] if len(parts) > 5 else (parts[3] if len(parts) > 4 else "")
        return {
            "instrument_type": "IR_SWAP",
            "ccy": ccy,
            "tenor": tenor,
            "maturity": maturity,
            "index": idx,
        }
    # FRA/RATE/CCY/START_TENOR/INDEX_TENOR
    if parts[0] == "FRA" and parts[1] == "RATE" and len(parts) == 5:
        start_tenor, index_tenor = parts[3], parts[4]
        start_time = _safe_tenor_years(start_tenor)
        index_length = _safe_tenor_years(index_tenor)
        if start_time is None or index_length is None:
            return None
        return {
            "instrument_type": "FRA",
            "ccy": parts[2],
            "tenor": index_tenor,
            "start_tenor": start_tenor,
            "maturity": start_time + index_length,
            "index": index_tenor,
        }

    # BASIS_SWAP/BASIS_SPREAD/LONG_TENOR/SHORT_TENOR/CCY/MATURITY
    if parts[0] == "BASIS_SWAP" and parts[1] == "BASIS_SPREAD" and len(parts) == 6:
        long_tenor, short_tenor, ccy, maturity_tenor = parts[2:]
        maturity = _safe_tenor_years(maturity_tenor)
        if maturity is None:
            return None
        return {
            "instrument_type": "BASIS_SWAP",
            "ccy": ccy,
            "tenor": maturity_tenor,
            "maturity": maturity,
            "index": f"{long_tenor}/{short_tenor}",
            "long_tenor": long_tenor,
            "short_tenor": short_tenor,
        }

    if parts[0] in ("MM_FUTURE", "OI_FUTURE") and parts[1] == "PRICE" and len(parts) >= 6:
        ccy = parts[2]
        return {
            "instrument_type": parts[0],
            "ccy": ccy,
            "tenor": parts[-1],
            "maturity": None,
            "index": "",
            "contract": parts[3],
            "exchange": parts[4],
        }
    return None


def _build_instrument_record(
    asof_date: str,
    parsed: Dict[str, object],
    key: str,
    quote: float,
) -> Dict[str, object]:
    instrument_type = str(parsed["instrument_type"]).upper()
    record: Dict[str, object] = {
        "instrument_type": instrument_type,
        "quote_key": key,
        "quote_value": quote,
        "tenor": parsed["tenor"],
        "maturity": parsed["maturity"],
        "index": parsed["index"],
        "asof_date": asof_date,
    }
    if instrument_type in ("MM_FUTURE", "OI_FUTURE"):
        future_quote = build_rate_future_quote(
            asof_date=_normalize_date_input(asof_date),
            future_type=instrument_type,
            ccy=str(parsed["ccy"]),
            price=float(quote),
            contract_label=str(parsed.get("contract", "")),
            underlying_tenor=str(parsed["tenor"]),
            quote_key=key,
            exchange=str(parsed.get("exchange", "")),
        )
        record.update(
            {
                "maturity": future_quote.end_time_years,
                "contract": future_quote.contract_label,
                "exchange": future_quote.exchange,
                "contract_start": future_quote.contract_start.isoformat(),
                "contract_end": future_quote.contract_end.isoformat(),
                "start_time": future_quote.start_time_years,
                "end_time": future_quote.end_time_years,
                "accrual": future_quote.accrual_years,
            }
        )
    elif instrument_type == "BASIS_SWAP":
        record.update(
            {
                "long_tenor": str(parsed["long_tenor"]),
                "short_tenor": str(parsed["short_tenor"]),
            }
        )
    return record


def _build_instrument_record_from_quote(
    asof_date: str,
    parsed: Dict[str, object],
    quote_record: Dict[str, object],
) -> Dict[str, object]:
    key = str(quote_record.get("key", "")).strip()
    quote = float(quote_record["value"])
    record = _build_instrument_record(asof_date, parsed, key, quote)
    if str(parsed["instrument_type"]).upper() not in ("MM_FUTURE", "OI_FUTURE"):
        return record

    start_override = quote_record.get("contract_start")
    end_override = quote_record.get("contract_end")
    future_quote = build_rate_future_quote(
        asof_date=_normalize_date_input(asof_date),
        future_type=str(parsed["instrument_type"]),
        ccy=str(parsed["ccy"]),
        price=float(quote),
        contract_label=str(quote_record.get("contract", parsed.get("contract", ""))),
        underlying_tenor=str(quote_record.get("tenor", parsed["tenor"])),
        quote_key=key,
        exchange=str(quote_record.get("exchange", parsed.get("exchange", ""))),
        index=str(quote_record.get("index", parsed.get("index", ""))),
        contract_start=_normalize_date_input(start_override) if start_override else None,
        contract_end=_normalize_date_input(end_override) if end_override else None,
        convexity_adjustment=float(quote_record.get("convexity_adjustment", 0.0) or 0.0),
    )
    record.update(
        {
            "index": future_quote.index,
            "tenor": future_quote.underlying_tenor,
            "maturity": future_quote.end_time_years,
            "contract": future_quote.contract_label,
            "exchange": future_quote.exchange,
            "contract_start": future_quote.contract_start.isoformat(),
            "contract_end": future_quote.contract_end.isoformat(),
            "start_time": future_quote.start_time_years,
            "end_time": future_quote.end_time_years,
            "accrual": future_quote.accrual_years,
            "convexity_adjustment": future_quote.convexity_adjustment,
        }
    )
    return record


def _normalize_programmatic_quotes(
    quotes: list[dict[str, object] | tuple[str, float]],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for q in quotes:
        if isinstance(q, tuple) and len(q) == 2:
            out.append({"key": str(q[0]), "value": float(q[1])})
            continue
        if isinstance(q, dict):
            out.append(q)
    return out


def _coerce_future_model_params(
    value: RateFutureModelParams | dict[str, object] | None,
) -> RateFutureModelParams | None:
    if value is None or isinstance(value, RateFutureModelParams):
        return value
    return RateFutureModelParams(
        model=str(value.get("model", "none")),
        mean_reversion=float(value.get("mean_reversion", 0.03)),
        volatility=float(value.get("volatility", 0.0)),
    )


def _ccy_from_quote_key(key: str) -> str:
    parts = str(key).strip().upper().split("/")
    return parts[2] if len(parts) >= 3 else ""


def _safe_tenor_years(tenor: str) -> Optional[float]:
    try:
        from pythonore.compute.irs_xva_utils import parse_tenor_to_years

        t = float(parse_tenor_to_years(tenor))
        if t <= 0.0:
            return None
        return t
    except Exception:
        return None


def _fit_curve_from_instruments(
    asof_date: str,
    instruments: list[Dict[str, object]],
    fit_method: str = "weighted_zero_logdf_v1",
    fit_grid_mode: str = "instrument",
    dense_step_years: float = 0.25,
    future_convexity_mode: str = "external_adjusted_fra",
    future_model_params: RateFutureModelParams | dict[str, object] | None = None,
) -> Dict[str, object]:
    method = str(fit_method).strip().lower()
    diagnostics: list[Dict[str, object]] = []
    if method == "weighted_zero_logdf_v1":
        times, zeros = _fit_weighted_zero_nodes(instruments)
    elif method == "bootstrap_mm_irs_v1":
        times, zeros, diagnostics = _fit_bootstrap_mm_irs_nodes(
            asof_date,
            instruments,
            future_convexity_mode=future_convexity_mode,
            future_model_params=future_model_params,
        )
    elif method == "ql_helper_eur_v1":
        times, zeros = _fit_quantlib_helper_eur_nodes(asof_date, instruments)
    else:
        raise ValueError(
            "fit_method must be 'weighted_zero_logdf_v1', 'bootstrap_mm_irs_v1' or 'ql_helper_eur_v1'"
        )

    instr_t = np.asarray(times, dtype=float)
    instr_z = np.asarray(zeros, dtype=float)

    mode = str(fit_grid_mode).strip().lower()
    if mode not in ("instrument", "dense"):
        raise ValueError("fit_grid_mode must be 'instrument' or 'dense'")

    if mode == "dense":
        if dense_step_years <= 0.0:
            raise ValueError("dense_step_years must be > 0")
        t_max = float(instr_t[-1]) if instr_t.size > 0 else 0.0
        if t_max <= 0.0:
            t_arr = instr_t.copy()
            z_arr = instr_z.copy()
        else:
            n = int(np.floor(t_max / dense_step_years))
            dense = np.arange(0, n + 1, dtype=float) * float(dense_step_years)
            if dense.size == 0 or abs(dense[0]) > 1.0e-12:
                dense = np.insert(dense, 0, 0.0)
            if dense[-1] < t_max - 1.0e-12:
                dense = np.append(dense, t_max)
            z_dense = np.interp(dense, instr_t, instr_z, left=instr_z[0], right=instr_z[-1])
            t_arr = dense
            z_arr = z_dense
    else:
        t_arr = instr_t.copy()
        z_arr = instr_z.copy()

    dfs = np.exp(-z_arr * t_arr)
    # Basic monotonic clean-up for quick fitting workflows.
    for i in range(1, dfs.size):
        if dfs[i] > dfs[i - 1]:
            dfs[i] = dfs[i - 1]
            z_arr[i] = -np.log(max(dfs[i], 1.0e-12)) / max(t_arr[i], 1.0e-12)

    return {
        "times": t_arr,
        "zero_rates": z_arr,
        "dfs": dfs,
        "calendar_dates": _calendar_dates_from_times(asof_date, t_arr),
        "instrument_times": instr_t,
        "instrument_zero_rates": instr_z,
        "bootstrap_diagnostics": diagnostics,
    }


def _fit_weighted_zero_nodes(
    instruments: list[Dict[str, object]],
) -> tuple[list[float], list[float]]:
    # Aggregate quotes into a single zero-rate point per maturity.
    weight = {"ZERO": 1.0, "MM": 0.9, "IR_SWAP": 0.8}
    bucket: Dict[float, list[tuple[float, float]]] = defaultdict(list)
    for ins in instruments:
        t = float(ins["maturity"])
        r = float(ins["quote_value"])
        w = weight.get(str(ins["instrument_type"]), 0.5)
        bucket[t].append((r, w))

    times = [0.0]
    zeros = [0.0]
    for t in sorted(bucket.keys()):
        pairs = bucket[t]
        num = sum(r * w for r, w in pairs)
        den = sum(w for _, w in pairs)
        z = num / den if den > 0.0 else pairs[0][0]
        times.append(float(t))
        zeros.append(float(z))
    return times, zeros


def _fit_bootstrap_mm_irs_nodes(
    asof_date: str,
    instruments: list[Dict[str, object]],
    *,
    future_convexity_mode: str = "external_adjusted_fra",
    future_model_params: RateFutureModelParams | dict[str, object] | None = None,
) -> tuple[list[float], list[float], list[Dict[str, object]]]:
    def _avg_rate(items: list[Dict[str, object]]) -> float:
        return float(sum(float(x["quote_value"]) for x in items) / max(len(items), 1))

    by_type: Dict[str, list[Dict[str, object]]] = defaultdict(list)
    for ins in instruments:
        by_type[str(ins["instrument_type"]).upper()].append(ins)

    model_params = _coerce_future_model_params(future_model_params)
    future_mode = str(future_convexity_mode).strip().lower()
    if future_mode not in ("external_adjusted_fra", "native_future"):
        raise ValueError("future_convexity_mode must be 'external_adjusted_fra' or 'native_future'")

    known_df: Dict[float, float] = {0.0: 1.0}
    diagnostics: list[Dict[str, object]] = []

    # Seed with MM and ZERO quotes: treat as simple direct discount anchors.
    for tpe in ("MM", "ZERO"):
        buckets: Dict[float, list[Dict[str, object]]] = defaultdict(list)
        for ins in by_type.get(tpe, []):
            buckets[float(ins["maturity"])].append(ins)
        for t in sorted(buckets.keys()):
            r = _avg_rate(buckets[t])
            df = np.exp(-r * t) if t > 0.0 else 1.0
            known_df[t] = min(known_df.get(t, 1.0), float(df))

    def _interp_df(t: float) -> float:
        if t <= 0.0:
            return 1.0
        xs = sorted(known_df.keys())
        if t <= xs[0]:
            return known_df[xs[0]]
        if t >= xs[-1]:
            return known_df[xs[-1]]
        for i in range(1, len(xs)):
            if xs[i] >= t:
                t1, t2 = xs[i - 1], xs[i]
                p1, p2 = known_df[t1], known_df[t2]
                w = (t - t1) / max(t2 - t1, 1.0e-12)
                return float(np.exp((1.0 - w) * np.log(max(p1, 1.0e-12)) + w * np.log(max(p2, 1.0e-12))))
        return known_df[xs[-1]]

    future_instruments = by_type.get("MM_FUTURE", []) + by_type.get("OI_FUTURE", [])
    future_instruments = sorted(
        future_instruments,
        key=lambda x: (float(x.get("start_time", x.get("maturity", 0.0)) or 0.0), float(x.get("maturity", 0.0) or 0.0)),
    )

    for ins in future_instruments:
        future_quote = build_rate_future_quote(
            asof_date=_normalize_date_input(asof_date),
            future_type=str(ins["instrument_type"]),
            ccy=_ccy_from_quote_key(str(ins.get("quote_key", ""))),
            price=float(ins["quote_value"]),
            contract_label=str(ins.get("contract", "")),
            underlying_tenor=str(ins.get("tenor", "")),
            quote_key=str(ins.get("quote_key", "")),
            exchange=str(ins.get("exchange", "")),
            index=str(ins.get("index", "")),
            contract_start=_normalize_date_input(str(ins["contract_start"])) if ins.get("contract_start") else None,
            contract_end=_normalize_date_input(str(ins["contract_end"])) if ins.get("contract_end") else None,
            convexity_adjustment=float(ins.get("convexity_adjustment", 0.0) or 0.0),
        )
        forward_rate, futures_rate, convexity = future_forward_rate(future_quote, model_params)
        df_start = _interp_df(future_quote.start_time_years)
        df_end = df_start / max(1.0 + forward_rate * future_quote.accrual_years, 1.0e-12)
        df_end = float(np.clip(df_end, 1.0e-12, df_start))
        known_df[future_quote.end_time_years] = min(known_df.get(future_quote.end_time_years, 1.0), df_end)
        diagnostics.append(
            {
                "instrument_type": str(ins["instrument_type"]),
                "pricing_mode": future_mode,
                "quote_key": str(ins.get("quote_key", "")),
                "contract_start": future_quote.contract_start.isoformat(),
                "contract_end": future_quote.contract_end.isoformat(),
                "start_time": future_quote.start_time_years,
                "end_time": future_quote.end_time_years,
                "price": float(ins["quote_value"]),
                "futures_rate": futures_rate,
                "convexity_adjustment": convexity,
                "adjusted_forward_rate": future_to_fra_rate(future_quote, model_params),
            }
        )

    # Bootstrap swap maturities ascending with annual fixed leg schedule.
    swap_buckets: Dict[float, list[Dict[str, object]]] = defaultdict(list)
    for ins in by_type.get("IR_SWAP", []):
        swap_buckets[float(ins["maturity"])].append(ins)

    for T in sorted(swap_buckets.keys()):
        S = _avg_rate(swap_buckets[T])
        if T <= 0.0:
            continue
        # Annual schedule with final stub at T if needed.
        sched = []
        k = 1
        while float(k) < T - 1.0e-12:
            sched.append(float(k))
            k += 1
        sched.append(T)
        prev = 0.0
        accruals = []
        for x in sched:
            accruals.append(x - prev)
            prev = x
        # Par swap approximation: 1 - P(T) = S * sum(alpha_i * P(t_i))
        if len(sched) == 1:
            alpha_n = accruals[0]
            numer = 1.0
            denom = 1.0 + S * alpha_n
            pT = numer / max(denom, 1.0e-12)
        else:
            known_leg = 0.0
            for ti, ai in zip(sched[:-1], accruals[:-1]):
                known_leg += ai * _interp_df(ti)
            alpha_n = accruals[-1]
            pT = (1.0 - S * known_leg) / max(1.0 + S * alpha_n, 1.0e-12)
        pT = float(np.clip(pT, 1.0e-12, 1.0))
        if T in known_df:
            known_df[T] = min(known_df[T], pT)
        else:
            known_df[T] = pT

    times = sorted(known_df.keys())
    zeros = []
    for t in times:
        if t <= 0.0:
            zeros.append(0.0)
        else:
            zeros.append(float(-np.log(max(known_df[t], 1.0e-12)) / t))
    return times, zeros, diagnostics


def _fit_quantlib_helper_eur_nodes(
    asof_date: str,
    instruments: list[Dict[str, object]],
) -> tuple[list[float], list[float]]:
    try:
        import QuantLib as ql
    except Exception as exc:
        raise RuntimeError("QuantLib is required for fit_method='ql_helper_eur_v1'") from exc

    if not instruments:
        return [0.0], [0.0]

    ccy = ""
    first_key = str(instruments[0].get("quote_key", "")).upper()
    parts = first_key.split("/")
    if len(parts) >= 3:
        ccy = parts[2]
    if ccy not in {"EUR", "USD"}:
        raise ValueError("fit_method='ql_helper_eur_v1' currently supports EUR and USD OIS curves")

    year, month, day = (int(x) for x in asof_date.split("-"))
    ref = ql.Date(day, month, year)
    ql.Settings.instance().evaluationDate = ref

    cal = ql.TARGET() if ccy == "EUR" else ql.FedFunds().fixingCalendar()
    fixed_dc = ql.Thirty360(ql.Thirty360.BondBasis)
    zero_dc = ql.Actual365Fixed()
    index_3m = ql.Euribor3M()
    index_6m = ql.Euribor6M()

    mm: list[Dict[str, object]] = []
    fra: list[Dict[str, object]] = []
    irs: list[Dict[str, object]] = []
    for ins in instruments:
        tpe = str(ins.get("instrument_type", "")).upper()
        key = str(ins.get("quote_key", "")).upper()
        if tpe == "MM":
            mm.append(ins)
        elif key.startswith("FRA/RATE/EUR/"):
            fra.append(ins)
        elif tpe == "IR_SWAP":
            irs.append(ins)

    def _quote(ins: Dict[str, object]) -> ql.QuoteHandle:
        return ql.QuoteHandle(ql.SimpleQuote(float(ins["quote_value"])))

    def _period(text: str) -> ql.Period:
        return ql.Period(str(text).upper())

    helpers: list[ql.RateHelper] = []
    discount_handle = ql.RelinkableYieldTermStructureHandle()

    has_ois = any("/1D/" in str(ins.get("quote_key", "")).upper() for ins in irs)
    if has_ois:
        overnight = ql.Eonia() if ccy == "EUR" else ql.FedFunds()
        # Only use the overnight deposit pillar to anchor the very front end.
        for ins in mm:
            key = str(ins.get("quote_key", "")).upper()
            parts = key.split("/")
            if len(parts) < 5:
                continue
            if parts[3] not in ("0D", "ON"):
                continue
            tenor = parts[-1]
            helpers.append(
                ql.DepositRateHelper(
                    _quote(ins),
                    _period(tenor),
                    0,
                    cal,
                    ql.Following,
                    False,
                    ql.Actual360(),
                )
            )
        for ins in sorted(irs, key=lambda x: float(x["maturity"])):
            key = str(ins.get("quote_key", "")).upper()
            if "/1D/" not in key:
                continue
            tenor = key.split("/")[-1]
            if ccy == "EUR":
                helpers.append(
                    ql.OISRateHelper(
                        2,
                        _period(tenor),
                        _quote(ins),
                        overnight,
                    )
                )
            else:
                helpers.append(
                    ql.OISRateHelper(
                        2,
                        _period(tenor),
                        _quote(ins),
                        overnight,
                        paymentLag=2,
                        paymentCalendar=cal,
                        paymentConvention=ql.Following,
                        paymentFrequency=ql.Annual,
                        fixedPaymentFrequency=ql.Annual,
                        fixedCalendar=cal,
                        lockoutDays=1,
                        rule=ql.DateGeneration.Backward,
                    )
                )
        curve = ql.PiecewiseLogLinearDiscount(ref, helpers, zero_dc)
    else:
        if ccy != "EUR":
            raise ValueError("fit_method='ql_helper_eur_v1' supports USD only for overnight OIS curves")
        for ins in sorted(mm, key=lambda x: float(x["maturity"])):
            key = str(ins.get("quote_key", "")).upper()
            parts = key.split("/")
            if len(parts) < 5:
                continue
            tenor = parts[-1]
            fixing_days = int(parts[3][:-1]) if parts[3].endswith("D") and parts[3][:-1].isdigit() else 2
            helpers.append(
                ql.DepositRateHelper(
                    _quote(ins),
                    _period(tenor),
                    fixing_days,
                    cal,
                    ql.ModifiedFollowing,
                    False,
                    ql.Actual360(),
                )
            )
        for ins in sorted(fra, key=lambda x: float(x["maturity"])):
            key = str(ins.get("quote_key", "")).upper()
            parts = key.split("/")
            if len(parts) < 5:
                continue
            start_period = _period(parts[3])
            tenor = parts[4]
            if tenor == "3M":
                helpers.append(ql.FraRateHelper(_quote(ins), start_period, index_3m))
            elif tenor == "6M":
                helpers.append(ql.FraRateHelper(_quote(ins), start_period, index_6m))
        for ins in sorted(irs, key=lambda x: float(x["maturity"])):
            key = str(ins.get("quote_key", "")).upper()
            parts = key.split("/")
            if len(parts) < 6:
                continue
            float_tenor = parts[4]
            swap_tenor = parts[-1]
            if float_tenor == "3M":
                ibor = ql.Euribor3M(discount_handle)
            elif float_tenor == "6M":
                ibor = ql.Euribor6M(discount_handle)
            else:
                continue
            helpers.append(
                ql.SwapRateHelper(
                    _quote(ins),
                    _period(swap_tenor),
                    cal,
                    ql.Annual,
                    ql.ModifiedFollowing,
                    fixed_dc,
                    ibor,
                    ql.QuoteHandle(),
                    ql.Period(0, ql.Days),
                    discount_handle,
                )
            )
        curve = ql.PiecewiseLogLinearDiscount(ref, helpers, zero_dc)

    discount_handle.linkTo(curve)
    curve.enableExtrapolation()

    dates = list(curve.dates())
    times = [0.0]
    zeros = [0.0]
    seen = {0.0}
    for d in dates[1:]:
        t = float(curve.timeFromReference(d))
        if t <= 1.0e-12:
            continue
        if any(abs(t - s) < 1.0e-10 for s in seen):
            continue
        seen.add(t)
        times.append(t)
        zeros.append(float(curve.zeroRate(d, zero_dc, ql.Continuous).rate()))
    return times, zeros


def fit_projection_curve_with_quantlib_discount_curve(
    asof_date: str,
    quotes: list[Dict[str, object] | tuple[str, float]],
    reference_curve_payload: Dict[str, object],
    *,
    index_name: str,
    fixed_calendar: str,
    fixed_frequency: str,
    fixed_convention: str,
    fixed_day_counter: str,
    curve_day_counter: str = "A365",
) -> Dict[str, object]:
    """Fit an IBOR curve with QuantLib helpers and an external discount curve.

    This is used for configured multi-curve setups such as USD LIBOR 3M, where
    the projection curve is calibrated from deposits, FRAs and swaps while the
    fixed and floating cashflows are discounted on a separate overnight curve.
    """
    try:
        import QuantLib as ql
    except Exception as exc:  # pragma: no cover - depends on optional bindings
        raise RuntimeError("QuantLib is required for configured multi-curve fitting") from exc

    normalized_quotes = _normalize_programmatic_quotes(quotes)
    if not normalized_quotes:
        raise ValueError("Multi-curve fitting requires market quotes")
    quote_parts = [str(q.get("key", "")).strip().upper().split("/") for q in normalized_quotes]
    currency = next((parts[2] for parts in quote_parts if len(parts) >= 3), "")
    index_text = str(index_name).strip().upper()
    tenor = index_text.rsplit("-", 1)[-1]
    if currency != "USD" or not index_text.startswith("USD-LIBOR-"):
        raise ValueError("QuantLib multi-curve fitting currently supports USD LIBOR indices")

    year, month, day = (int(value) for value in str(asof_date).split("-"))
    reference_date = ql.Date(day, month, year)
    ql.Settings.instance().evaluationDate = reference_date
    projection_handle = ql.RelinkableYieldTermStructureHandle()
    index = ql.USDLibor(ql.Period(tenor), projection_handle)

    dates = [reference_date]
    calendar_dates = [str(value) for value in reference_curve_payload.get("calendar_dates", [])]
    reference_times = [float(value) for value in reference_curve_payload.get("times", [])]
    reference_dfs = [float(value) for value in reference_curve_payload.get("dfs", [])]
    if not reference_dfs:
        raise ValueError("Reference discount curve payload has no discount factors")
    if len(calendar_dates) == len(reference_dfs):
        dates = [
            ql.Date(int(value[8:10]), int(value[5:7]), int(value[:4]))
            for value in calendar_dates
        ]
    elif len(reference_times) == len(reference_dfs):
        dates = [reference_date + int(round(float(time) * 365.0)) for time in reference_times]
    else:
        raise ValueError("Reference discount curve payload has inconsistent nodes")
    if dates[0] != reference_date:
        dates.insert(0, reference_date)
        reference_dfs.insert(0, 1.0)

    reference_day_counter = _ql_day_counter_from_name(curve_day_counter)
    reference_curve = ql.DiscountCurve(
        dates,
        reference_dfs,
        reference_day_counter,
        ql.NullCalendar(),
        ql.LogLinear(),
    )
    reference_curve.enableExtrapolation()
    discount_handle = ql.YieldTermStructureHandle(reference_curve)

    calendar_names = [part.strip().upper() for part in re.split(r"[,()]", str(fixed_calendar)) if part.strip()]

    def calendar_for_name(name: str):
        if name in {"US", "UNITEDSTATES"}:
            return ql.UnitedStates(ql.UnitedStates.Settlement)
        if name in {"UK", "UNITEDKINGDOM"}:
            return ql.UnitedKingdom(ql.UnitedKingdom.Settlement)
        return _ql_calendar_from_name(name)

    if not calendar_names:
        calendar_names = ["US", "UK"]
    calendar = calendar_for_name(calendar_names[0])
    for name in calendar_names[1:]:
        calendar = ql.JointCalendar(calendar, calendar_for_name(name), ql.JoinHolidays)

    frequency_map = {
        "ANNUAL": ql.Annual,
        "YEARLY": ql.Annual,
        "SEMIANNUAL": ql.Semiannual,
        "SEMI-ANNUAL": ql.Semiannual,
        "QUARTERLY": ql.Quarterly,
        "MONTHLY": ql.Monthly,
    }
    frequency = frequency_map.get(str(fixed_frequency).strip().upper())
    if frequency is None:
        raise ValueError(f"Unsupported fixed swap frequency '{fixed_frequency}'")
    bdc = _ql_bdc_from_name(fixed_convention)
    fixed_dc = _ql_day_counter_from_name(fixed_day_counter)

    helpers: list[ql.RateHelper] = []
    for quote, parts in zip(normalized_quotes, quote_parts):
        if len(parts) < 4 or parts[0] not in {"MM", "FRA", "IR_SWAP"}:
            continue
        quote_handle = ql.QuoteHandle(ql.SimpleQuote(float(quote["value"])))
        if parts[0] == "MM" and parts[1] == "RATE":
            helpers.append(
                ql.DepositRateHelper(
                    quote_handle,
                    ql.Period(parts[-1]),
                    index.fixingDays(),
                    index.fixingCalendar(),
                    index.businessDayConvention(),
                    index.endOfMonth(),
                    index.dayCounter(),
                )
            )
        elif parts[0] == "FRA" and parts[1] == "RATE" and len(parts) >= 5:
            helpers.append(ql.FraRateHelper(quote_handle, ql.Period(parts[3]), index))
        elif parts[0] == "IR_SWAP" and parts[1] == "RATE" and len(parts) >= 6 and parts[4] == tenor:
            helpers.append(
                ql.SwapRateHelper(
                    quote_handle,
                    ql.Period(parts[-1]),
                    calendar,
                    frequency,
                    bdc,
                    fixed_dc,
                    index,
                    ql.QuoteHandle(),
                    ql.Period(0, ql.Days),
                    discount_handle,
                )
            )
    if not helpers:
        raise ValueError(f"No configured deposit, FRA or swap helpers found for {index_text}")

    projection_curve = ql.PiecewiseLogLinearDiscount(
        reference_date,
        helpers,
        _ql_day_counter_from_name(curve_day_counter),
    )
    projection_handle.linkTo(projection_curve)
    projection_curve.enableExtrapolation()

    times = [0.0]
    dfs = [1.0]
    zero_rates = [0.0]
    fitted_dates = [reference_date.ISO()]
    seen = {0.0}
    curve_dc = _ql_day_counter_from_name(curve_day_counter)
    for fitted_date in projection_curve.dates()[1:]:
        time = float(projection_curve.timeFromReference(fitted_date))
        if time <= 1.0e-12 or any(abs(time - value) < 1.0e-10 for value in seen):
            continue
        seen.add(time)
        times.append(time)
        dfs.append(float(projection_curve.discount(fitted_date)))
        zero_rates.append(float(projection_curve.zeroRate(fitted_date, curve_dc, ql.Continuous).rate()))
        fitted_dates.append(fitted_date.ISO())

    return {
        "times": times,
        "dfs": dfs,
        "zero_rates": zero_rates,
        "calendar_dates": fitted_dates,
        "curve_method": "quantlib_reference_discounted_projection_v1",
        "instrument_count": len(helpers),
    }


def _xva_row_to_metrics(row: dict[str, str]) -> dict[str, float]:
    """Normalize an ORE xva.csv row into the metric names used by the snapshot."""
    def _float(row: dict, key: str) -> float:
        val = row.get(key, "0") or "0"
        if val.strip() in ("", "#N/A"):
            return 0.0
        try:
            return float(val)
        except ValueError:
            return 0.0

    return {
        "cva": _float(row, "CVA"),
        "dva": _float(row, "DVA"),
        "fba": _float(row, "FBA"),
        "fca": _float(row, "FCA"),
        "basel_epe": _float(row, "BaselEPE"),
        "basel_eepe": _float(row, "BaselEEPE"),
    }


def _load_ore_xva_aggregate(xva_csv: Path, cpty_or_netting: str) -> dict:
    """Read the aggregate XVA row (empty TradeId) for the given netting set.

    Returns dict with keys: cva, dva, fba, fca. Missing columns default to 0.0.
    """

    with open(xva_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        tid_key = (
            "TradeId"
            if reader.fieldnames and "TradeId" in reader.fieldnames
            else "#TradeId"
        )
        for row in reader:
            if (
                row.get("NettingSetId", "") == cpty_or_netting
                and row.get(tid_key, "").strip() == ""
            ):
                return _xva_row_to_metrics(row)
    raise ValueError(
        f"Aggregate XVA row not found for netting set '{cpty_or_netting}' in {xva_csv}"
    )


def _load_ore_xva_reference_row(xva_csv: Path, *, trade_id: str, netting_set_id: str) -> tuple[dict[str, float], bool]:
    """Load the most comparable XVA reference row.

    Prefer the explicit trade row when xva.csv contains one. Fall back to the
    aggregate netting-set row for cases where ORE only exported aggregate XVA.
    """
    with open(xva_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        tid_key = "TradeId" if reader.fieldnames and "TradeId" in reader.fieldnames else "#TradeId"
        for row in reader:
            if (row.get(tid_key, "") or "").strip() != str(trade_id):
                continue
            return _xva_row_to_metrics(row), True
    return _load_ore_xva_aggregate(xva_csv, cpty_or_netting=str(netting_set_id)), False


def _load_ore_npv_details(npv_csv: Path, trade_id: str) -> dict:
    """Read the key NPV row fields for *trade_id* from ORE's npv.csv."""
    with open(npv_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        tid_key = (
            "TradeId"
            if reader.fieldnames and "TradeId" in reader.fieldnames
            else "#TradeId"
        )
        for row in reader:
            if row.get(tid_key, "").strip() == trade_id:
                return {
                    "npv": float(row["NPV"]),
                    "maturity_date": (row.get("Maturity") or "").strip(),
                    "maturity_time": float((row.get("MaturityTime") or "0").strip() or "0"),
                }
    raise ValueError(f"Trade '{trade_id}' not found in {npv_csv}")


def _load_ore_npv(npv_csv: Path, trade_id: str) -> float:
    """Read the t0 NPV for *trade_id* from ORE's npv.csv."""
    return _load_ore_npv_details(npv_csv, trade_id)["npv"]
