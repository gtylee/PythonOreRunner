"""ORE case adapter for the single-FX/two-LGM-factor PDE example.

This adapter is intentionally strict: it rejects case features that the current
PDE kernel cannot represent instead of silently substituting toy inputs.
"""

from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .irs_xva_utils import (
    load_ore_default_curve_inputs,
    load_ore_exposure_profile,
    parse_lgm_params_from_calibration_xml,
    parse_lgm_params_from_simulation_xml,
    survival_probability_from_hazard,
    _year_fraction_actual_actual,
)
from .lgm_fx_pde import LgmFxPDEConfig, price_lgm_fx_forward_pde_aad


def _param(root: ET.Element, name: str, default: str = "") -> str:
    for node in root.findall(f"./Setup/Parameter[@name='{name}']"):
        return (node.text or default).strip()
    return default


def _resolve_ore_file(value: str, case_dir: Path, input_dir: Path) -> Path:
    """Resolve absolute paths copied from ORE XML across relocated checkouts."""
    path = Path(value).expanduser()
    if path.exists():
        return path.resolve()
    candidates = [input_dir / path.name, case_dir / path.name]
    repo_root = Path(__file__).resolve().parents[3]
    parts = path.parts
    if "Examples" in parts:
        examples_index = parts.index("Examples")
        candidates.append(repo_root.joinpath(*parts[examples_index:]))
    candidates.extend((repo_root / "Examples" / "Input" / path.name, repo_root / "Examples" / "Exposure" / "Input" / path.name))
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"ORE input file not found: {value}")


def _model_year_fraction(asof: str, value_date: str, day_counter: str) -> float:
    start = datetime.strptime(asof, "%Y-%m-%d").date()
    end = datetime.strptime(value_date, "%Y-%m-%d").date()
    key = str(day_counter).strip().upper().replace(" ", "")
    if key in {"A365F", "ACT/365(FIXED)", "ACTUAL/365(FIXED)", "ACT365F", "ACT/365", "ACTUAL/365"}:
        return (end - start).days / 365.0
    if key in {"A360", "ACT/360", "ACTUAL/360", "ACT360"}:
        return (end - start).days / 360.0
    if key in {
        "ACTUALACTUAL(ISDA)",
        "ACT/ACT(ISDA)",
        "ACTUAL/ACTUAL(ISDA)",
        "ACTUALACTUAL",
        "ACT/ACT",
        "ACTUAL/ACTUAL",
    }:
        return _year_fraction_actual_actual(start, end)
    raise ValueError(f"unsupported simulation day counter '{day_counter}'")


def _simulation_lgm_volatility_type(sim_root: ET.Element, ccy: str) -> str:
    """Return the configured LGM alpha convention for one currency."""
    models = sim_root.find("./CrossAssetModel/InterestRateModels")
    if models is None:
        raise ValueError("simulation.xml is missing CrossAssetModel/InterestRateModels")
    node = models.find(f"./LGM[@ccy='{ccy}']")
    if node is None:
        node = models.find("./LGM[@ccy='default']")
    if node is None:
        raise ValueError(f"simulation.xml has no LGM volatility block for {ccy} or default")
    value = (node.findtext("./Volatility/VolatilityType") or "Hagan").strip().lower().replace("_", "")
    if value in {"hagan", "hullwhite", "hw"}:
        return "Hagan" if value == "hagan" else "HullWhite"
    raise NotImplementedError(f"unsupported LGM volatility type '{value}' for {ccy}")


def _simulation_lgm_reversion_type(sim_root: ET.Element, ccy: str) -> str:
    """Return the configured LGM reversion convention for one currency."""
    models = sim_root.find("./CrossAssetModel/InterestRateModels")
    if models is None:
        raise ValueError("simulation.xml is missing CrossAssetModel/InterestRateModels")
    node = models.find(f"./LGM[@ccy='{ccy}']")
    if node is None:
        node = models.find("./LGM[@ccy='default']")
    if node is None:
        raise ValueError(f"simulation.xml has no LGM reversion block for {ccy} or default")
    value = (node.findtext("./Reversion/ReversionType") or "Hagan").strip().lower().replace("_", "")
    if value in {"hullwhite", "hw"}:
        return "HullWhite"
    if value == "hagan":
        return "Hagan"
    raise NotImplementedError(f"unsupported LGM reversion type '{value}' for {ccy}")


def _ore_xva(xva_csv: Path, netting_set: str) -> dict[str, float]:
    with xva_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        tid_key = "TradeId" if reader.fieldnames and "TradeId" in reader.fieldnames else "#TradeId"
        for row in reader:
            if row.get("NettingSetId") == netting_set and not row.get(tid_key, "").strip():
                def value(key: str) -> float:
                    raw = (row.get(key, "0") or "0").strip()
                    return 0.0 if raw in {"", "#N/A"} else float(raw)

                out = {key: value(key) for key in ("CVA", "DVA", "FBA", "FCA")}
                out["FVA"] = out["FBA"] + out["FCA"]
                return out
    raise ValueError(f"ORE aggregate XVA row not found for netting set {netting_set}")


def _insert_curve_node(times, dfs, time: float, discount: float):
    pairs = list(zip(np.asarray(times, dtype=float).tolist(), np.asarray(dfs, dtype=float).tolist()))
    for index, (node_time, _) in enumerate(pairs):
        if abs(node_time - time) <= 1.0e-10:
            pairs[index] = (float(time), float(discount))
            break
    else:
        pairs.append((float(time), float(discount)))
    pairs.sort(key=lambda item: item[0])
    return tuple(t for t, _ in pairs), tuple(df for _, df in pairs)


def _ore_trade_flow_discounts(flows_csv: Path, trade_id: str) -> dict[str, tuple[str, float]]:
    out: dict[str, tuple[str, float]] = {}
    with flows_csv.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            tid = row.get("TradeId", row.get("#TradeId", ""))
            if tid != trade_id or row.get("FlowType", "") != "Notional":
                continue
            out[row["Currency"].strip().upper()] = (
                row["PayDate"].strip(), float(row["DiscountFactor"])
            )
    return out


def _ore_trade_npv(npv_csv: Path, trade_id: str, base_currency: str) -> float:
    with npv_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row.get("TradeId", row.get("#TradeId", "")) == trade_id:
                reported_base = (row.get("BaseCurrency") or "").strip().upper()
                npv_base = (row.get("NPV(Base)") or "").strip()
                if npv_base and reported_base == base_currency.strip().upper():
                    return float(npv_base)
                npv_currency = (row.get("NpvCurrency") or "").strip().upper()
                if npv_currency == base_currency.strip().upper():
                    return float(row["NPV"])
                raise ValueError(
                    f"ORE NPV for {trade_id} is not reported in domestic currency "
                    f"{base_currency} (NPV currency {npv_currency or 'unknown'}, "
                    f"base currency {reported_base or 'unknown'})"
                )
    raise ValueError(f"ORE NPV row not found for trade {trade_id}")


def _ore_fx_spot(marketdata_csv: Path, base: str, quote: str) -> float:
    quotes: dict[str, float] = {}
    with marketdata_csv.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            datum = row.get("datumId", "").strip().upper()
            if datum.startswith("FX/RATE/"):
                quotes[datum] = float(row["datumValue"])
    direct = f"FX/RATE/{base}/{quote}"
    inverse = f"FX/RATE/{quote}/{base}"
    if direct in quotes:
        return quotes[direct]
    if inverse in quotes and quotes[inverse] > 0.0:
        return 1.0 / quotes[inverse]
    raise ValueError(f"ORE marketdata.csv has no FX spot for {base}/{quote}")


def _ore_survival_on_times(
    curves_csv: Path,
    curve_name: str,
    times: np.ndarray,
    asof_date: str,
    day_counter: str,
    hazard_times: np.ndarray,
    hazard_rates: np.ndarray,
) -> np.ndarray:
    """Use ORE's reported survival curve when present, with hazard fallback."""
    with curves_csv.open(newline="", encoding="utf-8") as stream:
        headers = {name.strip().lstrip("#") for name in next(csv.reader(stream))}
    if curve_name in headers:
        curve_times, survival_nodes = _load_ore_curve_pairs(
            curves_csv, curve_name, asof_date, day_counter
        )
        if np.all((survival_nodes > 0.0) & (survival_nodes <= 1.0 + 1.0e-12)):
            return np.exp(np.interp(times, curve_times, np.log(survival_nodes)))
    return survival_probability_from_hazard(times, hazard_times, hazard_rates)


def _load_ore_curve_pairs(
    curves_csv: Path,
    curve_name: str,
    asof_date: str,
    day_counter: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one ORE report curve using the simulation's date convention."""
    with curves_csv.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        columns = {name.strip().lstrip("#"): name for name in fieldnames if name}
        column = columns.get(curve_name)
        if column is None:
            raise ValueError(f"ORE curves.csv has no curve column '{curve_name}'")
        nodes: dict[float, float] = {}
        for row in reader:
            time = _model_year_fraction(asof_date, row["Date"].strip(), day_counter)
            nodes.setdefault(time, float(row[column]))
    if not nodes:
        raise ValueError(f"ORE curves.csv has no nodes for curve '{curve_name}'")
    times = np.asarray(sorted(nodes), dtype=float)
    values = np.asarray([nodes[float(time)] for time in times], dtype=float)
    if times[0] > 1.0e-12:
        times = np.insert(times, 0, 0.0)
        values = np.insert(values, 0, 1.0)
    else:
        values[0] = 1.0
    return times, values


def _open_ore_csv(path: Path):
    """Open an ORE .csv or .csv.gz output (some ORE builds write plain CSV)."""
    with path.open("rb") as stream:
        is_gzip = stream.read(2) == b"\x1f\x8b"
    if is_gzip:
        return gzip.open(path, "rt", newline="", encoding="utf-8")
    return path.open(newline="", encoding="utf-8")


def _load_numeraire_reinstated_exposure_profile(
    raw_cube_file: Path,
    scenario_data_file: Path,
    trade_id: str,
    profile_dates: list[str],
    active_date_indices: list[int],
) -> dict[str, object] | None:
    """Undo the domestic-numeraire deflation in ORE's exposure cube pathwise.

    ORE's NPVCalculator stores ``NPV * FX / numeraire`` in its cube. Its
    exposure report averages positive and negative parts of those stored
    values. Multiplying each path by its matching numeraire before taking the
    positive/negative part recovers date-currency exposures. The cube's FX
    conversion convention is preserved; ORE's t0 cube conversion can therefore
    differ slightly from the spot-converted NPV report.
    """
    if not raw_cube_file.is_file() or not scenario_data_file.is_file():
        return None
    date_indices = sorted(set(int(i) for i in active_date_indices))
    if not date_indices:
        return None
    max_date_index = max(date_indices)
    future_date_indices = {i for i in date_indices if i > 0}

    # The aggregation-scenario-data file declares the key order in metadata;
    # identify the key whose enum value is AggregationScenarioDataType::Numeraire (2).
    numeraire_keys: set[int] = set()
    metadata_key_index = 0
    with _open_ore_csv(scenario_data_file) as stream:
        for line in stream:
            if not line.startswith("#"):
                break
            stripped = line[1:].strip()
            if stripped.lower().startswith("date,sample,key,value"):
                break
            if stripped and stripped[0].isdigit() and "," in stripped:
                type_text = stripped.split(",", 1)[0].strip()
                try:
                    if int(type_text) == 2:
                        numeraire_keys.add(metadata_key_index)
                except ValueError:
                    pass
                metadata_key_index += 1
    if not numeraire_keys:
        return None

    numeraires: dict[int, dict[int, float]] = {i: {} for i in future_date_indices}
    with _open_ore_csv(scenario_data_file) as stream:
        reader = csv.reader(stream)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            date_index = int(row[0])
            if date_index > max_date_index:
                break
            if date_index not in future_date_indices or int(row[2]) not in numeraire_keys:
                continue
            numeraires[date_index][int(row[1])] = float(row[3])

    value_sums: dict[int, list[float]] = {
        i: [0.0, 0.0, 0.0, 0.0] for i in date_indices
    }
    value_counts: dict[int, int] = {i: 0 for i in date_indices}
    last_sample_by_date: dict[int, int] = {}
    raw_cube_sample_offset: int | None = None
    with _open_ore_csv(raw_cube_file) as stream:
        fieldnames = next(csv.reader(stream))
        fieldnames[0] = fieldnames[0].lstrip("#")
        reader = csv.DictReader(stream, fieldnames=fieldnames)
        for row in reader:
            date_index = int(row["DateIndex"])
            if date_index > max_date_index:
                break
            if date_index not in value_sums or row["Id"].strip() != trade_id:
                continue
            if int(row.get("Depth") or 0) != 0:
                continue
            sample = int(row["Sample"])
            previous_sample = last_sample_by_date.get(date_index)
            if previous_sample is not None and sample <= previous_sample:
                raise ValueError(
                    "ORE raw cube samples must be unique and increasing for each "
                    f"trade/date/depth-0 group (date index {date_index}, sample {sample})"
                )
            last_sample_by_date[date_index] = sample
            value = float(row["Value"])
            if date_index == 0:
                numeraire = 1.0
            else:
                if raw_cube_sample_offset is None:
                    # ORE writes future path samples as 1..N; scenario data uses 0..N-1.
                    raw_cube_sample_offset = 1 if sample == 1 else 0
                scenario_sample = sample - raw_cube_sample_offset
                try:
                    numeraire = numeraires[date_index][scenario_sample]
                except KeyError as exc:
                    raise ValueError(
                        f"ORE numeraire is missing for date index {date_index}, sample {scenario_sample}"
                    ) from exc
            revalued = value * numeraire
            acc = value_sums[date_index]
            acc[0] += max(value, 0.0)
            acc[1] += max(-value, 0.0)
            acc[2] += max(revalued, 0.0)
            acc[3] += max(-revalued, 0.0)
            value_counts[date_index] += 1

    reported_epe = []
    reported_ene = []
    reinstated_epe = []
    reinstated_ene = []
    for date_index in range(len(profile_dates)):
        if date_index not in value_sums:
            reported_epe.append(None)
            reported_ene.append(None)
            reinstated_epe.append(None)
            reinstated_ene.append(None)
            continue
        count = value_counts[date_index]
        if count == 0:
            raise ValueError(f"ORE raw cube has no exposure samples at date index {date_index}")
        acc = value_sums[date_index]
        reported_epe.append(acc[0] / count)
        reported_ene.append(acc[1] / count)
        reinstated_epe.append(acc[2] / count)
        reinstated_ene.append(acc[3] / count)
    return {
        "reported_epe": reported_epe,
        "reported_ene": reported_ene,
        "value_epe": reinstated_epe,
        "value_ene": reinstated_ene,
        "sample_counts": [value_counts.get(i, 0) for i in range(len(profile_dates))],
        "convention": (
            "pathwise ORE cube values multiplied by simulated domestic numeraire; "
            "expectation remains under the configured ORE simulation measure"
        ),
    }


def load_lgm_fx_pde_ore_case(
    case_dir: str | Path,
    *,
    trade_id: str | None = None,
    counterparty: str | None = None,
    grid_domestic: int = 21,
    grid_foreign: int = 21,
    grid_fx: int = 61,
    time_steps: int = 450,
) -> tuple[LgmFxPDEConfig, dict[str, object]]:
    """Load a supported ORE one-FxForward/one-netting-set case into the PDE model.

    Required ORE reports are ``curves.csv``, the trade exposure profile, and
    ``xva.csv``. Curve time nodes are anchored to ORE's actual as-of date and
    the exact FX-forward payment-date discount factors are taken from
    ``flows.csv``. Calibrated parameters are read from ``Output/calibration.xml``
    when available, with ``Input/simulation.xml`` as the fallback. Spot, trade
    direction, notional, and strike are read from ORE outputs and the portfolio.
    """
    root_dir = Path(case_dir).resolve()
    input_dir, output_dir = root_dir / "Input", root_dir / "Output"
    ore_xml = input_dir / "ore.xml"
    portfolio_xml = input_dir / "portfolio.xml"
    simulation_xml = input_dir / "simulation.xml"
    product_json = input_dir / "product_py_compare.json"
    for required in (ore_xml, portfolio_xml, simulation_xml):
        if not required.exists():
            raise FileNotFoundError(required)

    spec = json.loads(product_json.read_text(encoding="utf-8")) if product_json.exists() else {}
    sim_root = ET.parse(simulation_xml).getroot()
    ore_simulation_measure = (
        sim_root.findtext("./CrossAssetModel/Measure") or ""
    ).strip().upper()
    model_domestic_hint = (sim_root.findtext("./CrossAssetModel/DomesticCcy") or "").strip().upper()
    if len(model_domestic_hint) != 3:
        raise ValueError("simulation.xml must define CrossAssetModel/DomesticCcy")
    portfolio = ET.parse(portfolio_xml).getroot()
    trades = portfolio.findall("./Trade")
    if len(trades) != 1 or (trades[0].findtext("./TradeType") or "").strip() != "FxForward":
        raise NotImplementedError("PDE adapter supports exactly one FxForward trade")
    trade = trades[0]
    selected_trade = trade_id or trade.attrib.get("id", "")
    if not selected_trade or selected_trade != trade.attrib.get("id", ""):
        raise ValueError("trade_id must identify the sole FxForward in portfolio.xml")
    fx_data = trade.find("./FxForwardData")
    if fx_data is None:
        raise ValueError("FxForwardData is missing from the ORE trade")
    bought_ccy = (fx_data.findtext("./BoughtCurrency") or "").strip().upper()
    sold_ccy = (fx_data.findtext("./SoldCurrency") or "").strip().upper()
    bought_amount = abs(float((fx_data.findtext("./BoughtAmount") or "0").strip()))
    sold_amount = abs(float((fx_data.findtext("./SoldAmount") or "0").strip()))
    if len(bought_ccy) != 3 or len(sold_ccy) != 3 or bought_amount <= 0.0 or sold_amount <= 0.0:
        raise ValueError("FxForwardData must contain valid bought/sold currencies and non-zero amounts")
    trade_currencies = {bought_ccy, sold_ccy}
    if len(trade_currencies) != 2 or model_domestic_hint not in trade_currencies:
        raise NotImplementedError("the two FxForward currencies must include the ORE domestic currency")
    quote = model_domestic_hint
    base = next(ccy for ccy in trade_currencies if ccy != quote)
    pair = f"{base}/{quote}"
    if spec.get("pair") and str(spec["pair"]).upper().replace("-", "/") != pair:
        raise ValueError("product_py_compare.json pair does not match portfolio.xml")
    if bought_ccy == base:
        position_sign = 1.0
        notional_base = bought_amount
        strike = sold_amount / bought_amount
    else:
        position_sign = -1.0
        notional_base = sold_amount
        strike = bought_amount / sold_amount
    discount_columns = spec.get("discount_columns", {})
    if base not in discount_columns or quote not in discount_columns:
        raise ValueError(
            "product_py_compare.json must map each trade currency to its ORE curves.csv discount column"
        )
    netting_set = (trade.findtext("./Envelope/NettingSetId") or "").strip()
    cpty = counterparty or (trade.findtext("./Envelope/CounterParty") or "").strip()
    if not netting_set or not cpty:
        raise ValueError("trade must define both CounterParty and NettingSetId")

    ore_root = ET.parse(ore_xml).getroot()
    analytics = ore_root.find("./Analytics/Analytic[@type='xva']")
    if analytics is None:
        raise ValueError("ORE case has no XVA analytic configuration")
    xva_params = {n.get("name"): (n.text or "").strip() for n in analytics.findall("./Parameter")}
    cva_enabled = xva_params.get("cva", "N").upper() == "Y"
    dva_enabled = xva_params.get("dva", "N").upper() == "Y"
    fva_enabled = xva_params.get("fva", "N").upper() == "Y"

    csa_value = xva_params.get("csaFile", "").strip()
    if csa_value:
        csa_file = _resolve_ore_file(csa_value, root_dir, input_dir)
        csa_root = ET.parse(csa_file).getroot()
        ns_node = next(
            (n for n in csa_root.findall("./NettingSet") if (n.findtext("./NettingSetId") or "").strip() == netting_set),
            None,
        )
        if ns_node is not None:
            active = (ns_node.findtext("./ActiveCSAFlag") or "false").strip().lower()
            mpor = (ns_node.findtext("./CSADetails/MarginPeriodOfRisk") or "0W").strip().upper()
            if active == "true" or mpor not in {"0W", "0D", "0Y", "0"}:
                raise NotImplementedError("PDE parity adapter requires inactive CSA and zero MPOR")

    calibrated_model_file = output_dir / "calibration.xml"
    model_root = ET.parse(calibrated_model_file).getroot() if calibrated_model_file.exists() else sim_root
    model_source = "Output/calibration.xml" if calibrated_model_file.exists() else "Input/simulation.xml"
    asof_date = _param(ore_root, "asofDate")
    # ScenarioGeneratorData reads DayCounter under Parameters and defaults to
    # Actual/Actual ISDA when it is omitted.
    model_day_counter = (
        sim_root.findtext("./Parameters/DayCounter") or "Actual/Actual (ISDA)"
    ).strip()
    model_domestic = (model_root.findtext("./DomesticCcy") or model_root.findtext("./CrossAssetModel/DomesticCcy") or "").strip().upper()
    if model_domestic != quote:
        raise NotImplementedError("FX pair quote currency must equal the ORE model domestic currency")
    currencies = [n.text.strip().upper() for n in model_root.findall("./Currencies/Currency") if n.text]
    if not currencies:
        currencies = [n.text.strip().upper() for n in model_root.findall("./CrossAssetModel/Currencies/Currency") if n.text]
    if set(currencies) != {base, quote}:
        raise NotImplementedError("PDE adapter supports exactly the two trade currencies in CrossAssetModel")

    if calibrated_model_file.exists():
        ir_data = {
            ccy: parse_lgm_params_from_calibration_xml(str(calibrated_model_file), ccy_key=ccy)
            for ccy in (quote, base)
        }
    else:
        ir_data = {
            ccy: parse_lgm_params_from_simulation_xml(str(simulation_xml), ccy_key=ccy)
            for ccy in (quote, base)
        }
    vol_types = {
        ccy: _simulation_lgm_volatility_type(sim_root, ccy)
        for ccy in (quote, base)
    }
    reversion_types = {
        ccy: _simulation_lgm_reversion_type(sim_root, ccy)
        for ccy in (quote, base)
    }
    if any(value != "HullWhite" for value in reversion_types.values()):
        raise NotImplementedError(
            "the FX PDE adapter currently supports Hull-White LGM reversion only"
        )
    alpha_dom_values = np.asarray(ir_data[quote]["alpha_values"], dtype=float)
    alpha_for_values = np.asarray(ir_data[base]["alpha_values"], dtype=float)
    # Hull-White inputs are already the short-rate volatility, subject to ORE's
    # parameter scaling. Hagan inputs are the unscaled raw alpha parameters;
    # the PDE applies exp(-integral kappa) continuously at each time point.
    if vol_types[quote] == "HullWhite":
        alpha_dom_values = alpha_dom_values / float(ir_data[quote]["scaling"])
    if vol_types[base] == "HullWhite":
        alpha_for_values = alpha_for_values / float(ir_data[base]["scaling"])
    kappa_dom_values = np.asarray(ir_data[quote]["kappa_values"], dtype=float)
    kappa_for_values = np.asarray(ir_data[base]["kappa_values"], dtype=float)
    if alpha_dom_values.size == 0 or alpha_for_values.size == 0 or kappa_dom_values.size == 0 or kappa_for_values.size == 0:
        raise ValueError("simulation.xml has an empty LGM parameter schedule")

    pair_key = pair.replace("/", "")
    fx_node = model_root.find(f"./ForeignExchangeModels/CrossCcyLGM[@foreignCcy='{base}']")
    if fx_node is None:
        fx_node = model_root.find(f"./CrossAssetModel/ForeignExchangeModels/CrossCcyLGM[@foreignCcy='{base}']")
    if fx_node is None:
        raise ValueError(f"simulation.xml lacks CrossCcyLGM for foreign currency {base}")
    fx_domestic = (fx_node.findtext("./DomesticCcy") or "").strip().upper()
    if fx_domestic != quote:
        raise NotImplementedError("CrossCcyLGM domestic currency does not match FX quote currency")
    sigma_node = fx_node.find("./Sigma")
    if sigma_node is None:
        raise ValueError("CrossCcyLGM has no Sigma block")
    fx_vol_values = tuple(float(x.strip()) for x in (sigma_node.findtext("./InitialValue") or "").split(",") if x.strip())
    fx_vol_times = tuple(float(x.strip()) for x in (sigma_node.findtext("./TimeGrid") or "").split(",") if x.strip())
    if not fx_vol_values:
        raise ValueError("CrossCcyLGM has an empty Sigma schedule")
    fx_vol = fx_vol_values[0]

    corr_nodes = model_root.findall("./InstantaneousCorrelations/Correlation")
    if not corr_nodes:
        corr_nodes = model_root.findall("./CrossAssetModel/InstantaneousCorrelations/Correlation")
    corr = {tuple(sorted((a, b))): float((n.text or "0").strip()) for n in corr_nodes for a, b in [(n.get("factor1", ""), n.get("factor2", ""))]}
    rho_bq = corr.get(tuple(sorted((f"IR:{base}", f"IR:{quote}"))), 0.0)
    rho_bfx = corr.get(tuple(sorted((f"IR:{base}", f"FX:{pair_key}"))), 0.0)
    rho_qfx = corr.get(tuple(sorted((f"IR:{quote}", f"FX:{pair_key}"))), 0.0)
    curves_csv = output_dir / "curves.csv"
    curve_data = {}
    for ccy in (quote, base):
        column = str(discount_columns[ccy])
        times, dfs = _load_ore_curve_pairs(curves_csv, column, asof_date, model_day_counter)
        curve_data[ccy] = (tuple(times.tolist()), tuple(dfs.tolist()))

    exposure_csv = output_dir / f"exposure_trade_{selected_trade}.csv"
    profile = load_ore_exposure_profile(str(exposure_csv))
    value_date = (trade.findtext("./FxForwardData/ValueDate") or "").strip()
    maturity = _model_year_fraction(asof_date, value_date, model_day_counter)
    flow_discounts = _ore_trade_flow_discounts(output_dir / "flows.csv", selected_trade)
    for ccy in (base, quote):
        if ccy not in flow_discounts:
            raise ValueError(f"ORE flows.csv has no notional discount factor for {ccy}")
        flow_date, flow_df = flow_discounts[ccy]
        flow_time = _model_year_fraction(asof_date, flow_date, model_day_counter)
        times, dfs = curve_data[ccy]
        curve_data[ccy] = _insert_curve_node(times, dfs, flow_time, flow_df)
    all_model_times = np.asarray([
        _model_year_fraction(asof_date, str(d), model_day_counter) for d in profile["date"]
    ], dtype=float)
    # ORE simulations often continue for the full grid horizon after this trade
    # has matured. Those zero-exposure rows are useful for the report comparison,
    # but are outside the PDE's trade horizon and must not become default events.
    active_profile = all_model_times <= maturity + 1.0e-12
    exposure_times = tuple(all_model_times[active_profile].tolist())
    simulation_analytic = ore_root.find("./Analytics/Analytic[@type='simulation']")
    simulation_params = {
        n.get("name"): (n.text or "").strip()
        for n in simulation_analytic.findall("./Parameter")
    } if simulation_analytic is not None else {}
    scenario_data_name = (
        xva_params.get("scenarioFile", "").strip()
        or simulation_params.get("aggregationScenarioDataFileName", "").strip()
    )
    raw_cube_name = xva_params.get("rawCubeOutputFile", "").strip()
    reinstated_profile = None
    if scenario_data_name and raw_cube_name:
        reinstated_profile = _load_numeraire_reinstated_exposure_profile(
            output_dir / Path(raw_cube_name).name,
            output_dir / Path(scenario_data_name).name,
            selected_trade,
            [str(x) for x in profile["date"]],
            np.flatnonzero(active_profile).tolist(),
        )

    market_data_file = _resolve_ore_file(_param(ore_root, "marketDataFile"), root_dir, input_dir)
    todaysmarket_file = _resolve_ore_file(_param(ore_root, "marketConfigFile"), root_dir, input_dir)
    credit = load_ore_default_curve_inputs(str(todaysmarket_file), str(market_data_file), cpty_name=cpty)
    surv_cpty = _ore_survival_on_times(
        curves_csv,
        cpty,
        np.asarray(exposure_times),
        asof_date,
        model_day_counter,
        np.asarray(credit["hazard_times"], dtype=float),
        np.asarray(credit["hazard_rates"], dtype=float),
    )
    own_credit = None
    surv_own: np.ndarray | None = None
    dva_name = xva_params.get("dvaName", "").strip()
    # ORE's static funding adjustments are weighted by own survival even when
    # DVA itself is disabled.
    if dva_name and (dva_enabled or fva_enabled):
        own_credit = load_ore_default_curve_inputs(
            str(todaysmarket_file), str(market_data_file), cpty_name=dva_name
        )
        surv_own = _ore_survival_on_times(
            curves_csv,
            dva_name,
            np.asarray(exposure_times),
            asof_date,
            model_day_counter,
            np.asarray(own_credit["hazard_times"], dtype=float),
            np.asarray(own_credit["hazard_rates"], dtype=float),
        )
    curve_tdom, curve_dfdom = curve_data[quote]
    curve_tfor, curve_dffor = curve_data[base]
    domestic_zero = -float(np.interp(maturity, curve_tdom, np.log(curve_dfdom))) / maturity
    foreign_zero = -float(np.interp(maturity, curve_tfor, np.log(curve_dffor))) / maturity
    funding_borrow = ((), ())
    funding_lend = ((), ())
    funding_borrow_name = xva_params.get("fvaBorrowingCurve", "").strip()
    funding_lend_name = xva_params.get("fvaLendingCurve", "").strip()
    if fva_enabled and (funding_borrow_name or funding_lend_name):
        with curves_csv.open(encoding="utf-8") as stream:
            curve_columns = {h.strip() for h in stream.readline().lstrip("#").strip().split(",")}
        for name in (funding_borrow_name, funding_lend_name):
            if name and name not in curve_columns:
                raise NotImplementedError(
                    f"funding curve '{name}' is not present in ORE curves.csv; include it in the curves analytic"
                )
        if funding_borrow_name:
            funding_borrow = _load_ore_curve_pairs(
                curves_csv, funding_borrow_name, asof_date, model_day_counter
            )
        if funding_lend_name:
            funding_lend = _load_ore_curve_pairs(
                curves_csv, funding_lend_name, asof_date, model_day_counter
            )
    elif fva_enabled:
        # ORE with FVA switched on but no borrowing/lending curve reports zero FVA.
        funding_borrow = ((), ())

    config = LgmFxPDEConfig(
        pair=pair,
        spot=_ore_fx_spot(output_dir / "marketdata.csv", base, quote),
        strike=strike,
        notional_base=notional_base,
        position_sign=position_sign,
        maturity=maturity,
        domestic_rate=float(domestic_zero),
        foreign_rate=float(foreign_zero),
        alpha_domestic=float(alpha_dom_values[0]),
        alpha_foreign=float(alpha_for_values[0]),
        kappa_domestic=float(kappa_dom_values[0]),
        kappa_foreign=float(kappa_for_values[0]),
        fx_vol=fx_vol,
        alpha_domestic_times=tuple(float(x) for x in ir_data[quote]["alpha_times"]),
        alpha_domestic_values=tuple(float(x) for x in alpha_dom_values),
        alpha_domestic_hagan=vol_types[quote] == "Hagan",
        alpha_foreign_times=tuple(float(x) for x in ir_data[base]["alpha_times"]),
        alpha_foreign_values=tuple(float(x) for x in alpha_for_values),
        alpha_foreign_hagan=vol_types[base] == "Hagan",
        kappa_domestic_times=tuple(float(x) for x in ir_data[quote]["kappa_times"]),
        kappa_domestic_values=tuple(float(x) for x in kappa_dom_values),
        kappa_foreign_times=tuple(float(x) for x in ir_data[base]["kappa_times"]),
        kappa_foreign_values=tuple(float(x) for x in kappa_for_values),
        fx_vol_times=fx_vol_times,
        fx_vol_values=fx_vol_values,
        corr_domestic_foreign=rho_bq,
        corr_domestic_fx=rho_qfx,
        corr_foreign_fx=rho_bfx,
        counterparty_hazard=float(np.asarray(credit["hazard_rates"], dtype=float)[0]),
        own_hazard=float(np.asarray(own_credit["hazard_rates"], dtype=float)[0]) if own_credit else 0.0,
        counterparty_recovery=float(credit["recovery"]),
        own_recovery=float(own_credit["recovery"]) if own_credit else 0.40,
        funding_spread=0.0,
        compute_cva=cva_enabled,
        compute_dva=dva_enabled,
        compute_fva=fva_enabled,
        time_steps=time_steps,
        exposure_times=exposure_times,
        counterparty_survival=tuple(surv_cpty.tolist()),
        own_survival=tuple(surv_own.tolist()) if surv_own is not None else (),
        domestic_curve_times=curve_tdom,
        domestic_curve_dfs=curve_dfdom,
        foreign_curve_times=curve_tfor,
        foreign_curve_dfs=curve_dffor,
        funding_borrow_curve_times=tuple(float(x) for x in funding_borrow[0]),
        funding_borrow_curve_dfs=tuple(float(x) for x in funding_borrow[1]),
        funding_lend_curve_times=tuple(float(x) for x in funding_lend[0]),
        funding_lend_curve_dfs=tuple(float(x) for x in funding_lend[1]),
        grid_domestic=grid_domestic,
        grid_foreign=grid_foreign,
        grid_fx=grid_fx,
    )
    ore_xva = _ore_xva(output_dir / "xva.csv", netting_set)
    reference = {
        "case_dir": str(root_dir),
        "trade_id": selected_trade,
        "netting_set": netting_set,
        "counterparty": cpty,
        "ore_cva": ore_xva["CVA"],
        "ore_dva": ore_xva["DVA"],
        "ore_fba": ore_xva["FBA"],
        "ore_fca": ore_xva["FCA"],
        "ore_fva": ore_xva["FVA"],
        "ore_npv": _ore_trade_npv(
            output_dir / "npv.csv", selected_trade, base_currency=model_domestic
        ),
        "dva_name": dva_name or None,
        "dva_enabled": dva_enabled,
        "cva_enabled": cva_enabled,
        "fva_enabled": fva_enabled,
        "funding_borrow_curve": funding_borrow_name or None,
        "funding_lend_curve": funding_lend_name or None,
        "own_survival": list(surv_own) if surv_own is not None else [],
        "ore_times": list(profile["time"]),
        "ore_dates": list(profile["date"]),
        "model_times": list(all_model_times),
        "ore_epe": list(profile["epe"]),
        "ore_ene": list(profile["ene"]),
        "ore_value_epe": reinstated_profile["value_epe"] if reinstated_profile else None,
        "ore_value_ene": reinstated_profile["value_ene"] if reinstated_profile else None,
        "ore_cube_reported_epe": reinstated_profile["reported_epe"] if reinstated_profile else None,
        "ore_cube_reported_ene": reinstated_profile["reported_ene"] if reinstated_profile else None,
        "ore_profile_reinstated_sample_counts": reinstated_profile["sample_counts"] if reinstated_profile else None,
        "ore_profile_value_convention": (
            reinstated_profile["convention"] if reinstated_profile else "numeraire-deflated ORE report; path data unavailable"
        ),
        "ore_simulation_measure": ore_simulation_measure or None,
        "python_exposure_measure": "domestic risk-neutral (bank-account)",
        "model_domestic_currency": model_domestic,
        "model_parameter_source": model_source,
        "model_day_counter": model_day_counter,
        "lgm_volatility_types": vol_types,
        "lgm_reversion_types": reversion_types,
        "correlations": {
            "rate_rate": rho_bq,
            "foreign_fx": rho_bfx,
            "domestic_fx": rho_qfx,
        },
    }
    return config, reference


def compare_lgm_fx_pde_exposure_profiles(
    python_profile: list[dict[str, float]], reference: dict[str, object]
) -> list[dict[str, object]]:
    """Compare Python currency exposures with pathwise revalued ORE exposures.

    Reinstatement restores currency units but not the configured simulation
    measure. Differences are only meaningful when raw path data are available
    and both profiles use the domestic bank-account measure.
    """
    model_times = np.asarray(reference.get("model_times", ()), dtype=float)
    ore_report_epe = np.asarray(reference.get("ore_epe", ()), dtype=float)
    ore_report_ene = np.asarray(reference.get("ore_ene", ()), dtype=float)
    reinstated_epe = reference.get("ore_value_epe")
    reinstated_ene = reference.get("ore_value_ene")
    dates = list(reference.get("ore_dates", ()))
    if (
        model_times.size == 0
        or ore_report_epe.shape != model_times.shape
        or ore_report_ene.shape != model_times.shape
    ):
        return []
    has_reinstated_profile = (
        isinstance(reinstated_epe, (list, tuple))
        and isinstance(reinstated_ene, (list, tuple))
        and len(reinstated_epe) == model_times.size
        and len(reinstated_ene) == model_times.size
    )
    ore_measure = str(reference.get("ore_simulation_measure") or "").strip().upper()
    python_measure = str(
        reference.get("python_exposure_measure") or "domestic risk-neutral (bank-account)"
    ).strip()
    # ORE's BA measure uses the domestic bank account. The PDE's measure has
    # the same interpretation; the LGM measure requires a validated change of
    # measure before profile differences have meaning.
    python_uses_domestic_bank_account = python_measure.strip().lower() in {
        "domestic risk-neutral (bank-account)",
        "domestic bank-account",
    }
    measures_aligned = (
        ore_measure in {"BA", "BANKACCOUNT", "BANK ACCOUNT"}
        and python_uses_domestic_bank_account
    )
    if measures_aligned and has_reinstated_profile:
        comparison_reason = None
    elif measures_aligned:
        comparison_reason = "ORE pathwise numeraire-reinstated profile is unavailable"
    elif not ore_measure:
        comparison_reason = "ORE simulation measure is unspecified"
    else:
        comparison_reason = (
            f"measure mismatch: ORE {ore_measure} vs Python {python_measure}"
        )

    comparison = []
    for row in python_profile:
        time = float(row["time"])
        index = int(np.argmin(np.abs(model_times - time)))
        if abs(float(model_times[index]) - time) > 1.0e-8:
            comparison.append({"time": time, "matched_ore_date": False})
            continue
        python_epe = float(row["EPE"])
        python_ene = float(row["ENE"])
        result: dict[str, object] = {
            "time": time,
            "date": dates[index] if index < len(dates) else None,
            "matched_ore_date": True,
            "python_epe": python_epe,
            "python_ene": python_ene,
            "ore_report_epe": float(ore_report_epe[index]),
            "ore_report_ene": float(ore_report_ene[index]),
            "comparison_available": False,
            "comparison_convention": str(reference.get("ore_profile_value_convention", "")),
            "comparison_reason": comparison_reason,
        }
        if has_reinstated_profile and reinstated_epe[index] is not None and reinstated_ene[index] is not None:
            ore_value_epe = float(reinstated_epe[index])
            ore_value_ene = float(reinstated_ene[index])
            result.update(
                {
                    "ore_value_epe": ore_value_epe,
                    "ore_value_ene": ore_value_ene,
                }
            )
            if measures_aligned:
                result.update(
                    {
                        "comparison_available": True,
                        "comparison_reason": None,
                        "epe_abs_diff": python_epe - ore_value_epe,
                        "epe_rel_diff": (python_epe - ore_value_epe) / max(abs(ore_value_epe), 1.0),
                        "ene_abs_diff": python_ene - ore_value_ene,
                        "ene_rel_diff": (python_ene - ore_value_ene) / max(abs(ore_value_ene), 1.0),
                    }
                )
        elif has_reinstated_profile and measures_aligned:
            result["comparison_reason"] = "ORE pathwise profile is unavailable at this date"
        comparison.append(result)
    return comparison


def run_lgm_fx_pde_ore_case(case_dir: str | Path, **kwargs) -> dict[str, object]:
    config, reference = load_lgm_fx_pde_ore_case(case_dir, **kwargs)
    result = price_lgm_fx_forward_pde_aad(config)
    result["ore_reference"] = reference
    result["exposure_profile_comparison"] = compare_lgm_fx_pde_exposure_profiles(
        result["exposure_profile"], reference
    )
    for metric in ("CVA", "DVA", "FBA", "FCA", "FVA"):
        key = metric.lower()
        diff = float(result[metric] - reference[f"ore_{key}"])
        result[f"{key}_abs_diff_vs_ore"] = diff
        result[f"{key}_rel_diff_vs_ore"] = diff / max(abs(float(reference[f"ore_{key}"])), 1.0)
    result["npv_abs_diff_vs_ore"] = float(result["NPV"] - reference["ore_npv"])
    result["npv_rel_diff_vs_ore"] = result["npv_abs_diff_vs_ore"] / max(abs(reference["ore_npv"]), 1.0)
    return result


__all__ = [
    "compare_lgm_fx_pde_exposure_profiles",
    "load_lgm_fx_pde_ore_case",
    "run_lgm_fx_pde_ore_case",
]
