#!/usr/bin/env python3
"""POC: five-currency netted FX CVA with PDE surfaces and end-to-end AAD.

The script retains the existing Python hybrid full-simulation timing baseline,
adds a domestic-risk-neutral MC implementation aligned with the PDE for single-
trade parity checks, and builds a differentiable portfolio path using shared
five-currency paths, one PDE surface per FX pair, USD netting, and CVA AAD.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __package__ in (None, ""):
    REPO_BOOTSTRAP = Path(__file__).resolve().parents[3]
    if str(REPO_BOOTSTRAP) not in sys.path:
        sys.path.insert(0, str(REPO_BOOTSTRAP))

from pythonore.compute.irs_xva_utils import (
    build_discount_curve_from_zero_rate_pairs,
    survival_probability_from_hazard,
)
from pythonore.compute.lgm import LGMParams
from pythonore.compute.lgm_fx_hybrid import LgmFxHybrid, MultiCcyLgmParams
from pythonore.compute.lgm_fx_pde import LgmFxPDEConfig, price_lgm_fx_forward_pde_aad
from pythonore.compute.lgm_fx_xva_utils import (
    FxForwardDef,
    aggregate_exposure_profile,
    cva_terms_from_profile,
    fx_forward_npv,
)


CCY_RATES = {"USD": 0.030, "EUR": 0.020, "GBP": 0.025, "JPY": 0.005, "CHF": 0.010}
CCY_ALPHAS = {"USD": 0.012, "EUR": 0.010, "GBP": 0.011, "JPY": 0.008, "CHF": 0.009}
CCY_KAPPAS = {"USD": 0.020, "EUR": 0.030, "GBP": 0.025, "JPY": 0.035, "CHF": 0.028}
PAIRS = ("EUR/USD", "GBP/USD", "JPY/USD", "CHF/USD")
SPOTS = {"EUR/USD": 1.10, "GBP/USD": 1.27, "JPY/USD": 0.0067, "CHF/USD": 1.12}
FX_VOLS = {"EUR/USD": 0.12, "GBP/USD": 0.13, "JPY/USD": 0.11, "CHF/USD": 0.10}


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", nargs="+", type=int, default=[5000, 20000])
    parser.add_argument("--steps", type=int, default=20, help="MC exposure intervals over one year")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--pde-time-steps", type=int, default=50)
    parser.add_argument("--grid", nargs=3, type=int, default=[9, 9, 17], metavar=("ND", "NF", "NS"))
    parser.add_argument("--aad", action="store_true", help="also calculate and save per-pair PDE AAD")
    parser.add_argument(
        "--spatial-convergence-only",
        action="store_true",
        help="run only the paired grid-resolution and state-space-width study",
    )
    parser.add_argument(
        "--full-risk-bump-comparison-only",
        action="store_true",
        help="compare one all-risk AAD run with central bumps for every portfolio risk input",
    )
    parser.add_argument(
        "--direct-mc-aad-comparison-only",
        action="store_true",
        help="compare PDE-surface AAD with direct Monte Carlo AAD for the FX-forward portfolio",
    )
    parser.add_argument("--output", type=Path, default=None, help="optional JSON output file")
    return parser.parse_args(argv)


def _correlation(factor_labels):
    currencies = tuple(sorted(CCY_RATES))
    loading = np.zeros((len(factor_labels), len(currencies) + 2), dtype=float)
    for row, label in enumerate(factor_labels):
        kind, key = label.split(":", 1)
        loading[row, 0] = 0.18
        if kind == "IR":
            loading[row, 1 + currencies.index(key)] = 0.34
        else:
            base, quote = key.split("/")
            loading[row, 1 + currencies.index(quote)] = 0.20
            loading[row, 1 + currencies.index(base)] = 0.24
            loading[row, -1] = 0.25
    common = loading @ loading.T
    corr = common + np.diag(1.0 - np.diag(common))
    return corr


def _build_model(*, rates=None, alphas=None, kappas=None, fx_vols=None, corr=None):
    rates = CCY_RATES if rates is None else rates
    alphas = CCY_ALPHAS if alphas is None else alphas
    kappas = CCY_KAPPAS if kappas is None else kappas
    fx_vols = FX_VOLS if fx_vols is None else fx_vols
    ir_params = {
        ccy: LGMParams.constant(alpha=alphas[ccy], kappa=kappas[ccy])
        for ccy in rates
    }
    fx_specs = {pair: ((), (fx_vols[pair],)) for pair in PAIRS}
    labels = [f"IR:{ccy}" for ccy in sorted(ir_params)] + [f"FX:{pair}" for pair in sorted(fx_vols)]
    params = MultiCcyLgmParams(
        ir_params=ir_params,
        fx_vols=fx_specs,
        corr=_correlation(labels) if corr is None else corr,
    )
    return LgmFxHybrid(params)


def _curves(rates=None):
    rates = CCY_RATES if rates is None else rates
    return {
        ccy: build_discount_curve_from_zero_rate_pairs([(0.0, rate), (3.0, rate)])
        for ccy, rate in rates.items()
    }


def _portfolio():
    maturity = 1.0
    trades = []
    for index, pair in enumerate(PAIRS):
        base, quote = pair.split("/")
        fair_strike = SPOTS[pair] * np.exp(CCY_RATES[quote] - CCY_RATES[base])
        strike = fair_strike * (1.0 + (0.004 if index % 2 == 0 else -0.003))
        trades.append(FxForwardDef(f"FX_{pair.replace('/', '_')}", pair, 1_000_000.0, strike, maturity))
    return trades


def _simulation_inputs(spots=None, rates=None):
    spots = SPOTS if spots is None else spots
    rates = CCY_RATES if rates is None else rates
    log_spots = {pair: float(np.log(spots[pair])) for pair in PAIRS}
    carry = {
        pair: rates[pair.split("/")[1]] - rates[pair.split("/")[0]]
        for pair in PAIRS
    }
    return log_spots, carry


def _simulate(model, times, n_paths, seed, *, normal_draws=None, spots=None, rates=None):
    log_s0, carry = _simulation_inputs(spots=spots, rates=rates)
    return model.simulate_paths(
        times,
        n_paths,
        rng=np.random.default_rng(seed),
        log_s0=log_s0,
        rd_minus_rf=carry,
        normal_draws=normal_draws,
    )


def _full_sim_reprice(model, trades, times, sim, curves):
    portfolio = np.zeros((times.size, sim["s"][PAIRS[0]].shape[1]), dtype=float)
    for trade in trades:
        base, quote = trade.pair.split("/")
        for ti, time in enumerate(times):
            portfolio[ti] += fx_forward_npv(
                model,
                trade,
                float(time),
                sim["s"][trade.pair][ti],
                sim["x"][quote][ti],
                sim["x"][base][ti],
                curves[quote],
                curves[base],
            )
    return portfolio


def _interpolate_surface(surface, axes, xd, xf, log_m):
    """Vectorized trilinear lookup in an (x_dom, x_for, log-moneyness) surface."""
    coordinates = (xd, xf, log_m)
    indices = []
    weights = []
    for coordinate, axis in zip(coordinates, axes):
        width = float(axis[1] - axis[0])
        raw = (coordinate - axis[0]) / width
        lower = np.floor(raw).astype(np.int64)
        lower = np.clip(lower, 0, axis.size - 2)
        weight = np.clip(raw - lower, 0.0, 1.0)
        indices.append(lower)
        weights.append(weight)
    i, j, k = indices
    wi, wj, wk = weights
    out = np.zeros_like(xd, dtype=float)
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                w = (wi if di else 1.0 - wi) * (wj if dj else 1.0 - wj) * (wk if dk else 1.0 - wk)
                out += w * surface[i + di, j + dj, k + dk]
    return out


def _pde_config(
    model,
    trade,
    times,
    grid,
    time_steps,
    *,
    rate_state_width=0.07,
    log_fx_width=0.70,
):
    base, quote = trade.pair.split("/")
    idx = {label: i for i, label in enumerate(model.factor_labels)}
    corr = model.corr_psd
    return LgmFxPDEConfig(
        pair=trade.pair,
        spot=SPOTS[trade.pair],
        strike=trade.strike,
        notional_base=trade.notional_base,
        maturity=trade.maturity,
        domestic_rate=CCY_RATES[quote],
        foreign_rate=CCY_RATES[base],
        alpha_domestic=CCY_ALPHAS[quote],
        alpha_foreign=CCY_ALPHAS[base],
        kappa_domestic=CCY_KAPPAS[quote],
        kappa_foreign=CCY_KAPPAS[base],
        fx_vol=FX_VOLS[trade.pair],
        corr_domestic_foreign=float(corr[idx[f"IR:{quote}"], idx[f"IR:{base}"]]),
        corr_domestic_fx=float(corr[idx[f"IR:{quote}"], idx[f"FX:{trade.pair}"]]),
        corr_foreign_fx=float(corr[idx[f"IR:{base}"], idx[f"FX:{trade.pair}"]]),
        compute_cva=True,
        compute_dva=False,
        compute_fva=False,
        exposure_times=tuple(float(t) for t in times),
        time_steps=time_steps,
        grid_domestic=grid[0],
        grid_foreign=grid[1],
        grid_fx=grid[2],
        rate_state_width=rate_state_width,
        log_fx_width=log_fx_width,
    )


def _pde_time_nodes(config):
    base = np.linspace(0.0, config.maturity, config.time_steps + 1)
    return np.unique(np.concatenate((base, np.asarray(config.exposure_times, dtype=float))))


def _hw_b_loading(kappa, horizon):
    kappa = float(kappa)
    horizon = float(horizon)
    if abs(kappa) < 1.0e-10:
        return horizon
    return -np.expm1(-kappa * horizon) / kappa


def _hw_integrated_b_squared(kappa, horizon):
    kappa = float(kappa)
    horizon = float(horizon)
    if abs(kappa) < 1.0e-7:
        return horizon**3 / 3.0
    return (
        horizon
        - 2.0 * (-np.expm1(-kappa * horizon)) / kappa
        + (-np.expm1(-2.0 * kappa * horizon)) / (2.0 * kappa)
    ) / (kappa * kappa)


def _hw_bond_price(config, time, state, *, domestic):
    if domestic:
        rate = config.domestic_rate
        alpha = config.alpha_domestic
        kappa = config.kappa_domestic
    else:
        rate = config.foreign_rate
        alpha = config.alpha_foreign
        kappa = config.kappa_foreign
    tau = max(config.maturity - float(time), 0.0)
    correction = 0.5 * alpha * alpha * (
        _hw_integrated_b_squared(kappa, tau)
        - _hw_integrated_b_squared(kappa, config.maturity)
        + _hw_integrated_b_squared(kappa, float(time))
    )
    return np.exp(
        -rate * tau
        - _hw_b_loading(kappa, tau) * np.asarray(state, dtype=float)
        + correction
    )


def _simulate_pair_domestic_measure(config, n_paths, normal_draws):
    """Euler simulation using the same domestic-measure generator as the PDE."""
    nodes = _pde_time_nodes(config)
    if normal_draws.shape != (nodes.size - 1, 3, n_paths):
        raise ValueError("normal_draws must be [time step, pair factor, path]")
    corr = np.array(
        [
            [1.0, config.corr_domestic_foreign, config.corr_domestic_fx],
            [config.corr_domestic_foreign, 1.0, config.corr_foreign_fx],
            [config.corr_domestic_fx, config.corr_foreign_fx, 1.0],
        ],
        dtype=float,
    )
    chol = np.linalg.cholesky(corr)
    xd = np.zeros(n_paths, dtype=float)
    xf = np.zeros(n_paths, dtype=float)
    log_s = np.zeros(n_paths, dtype=float)
    xd_paths = [xd.copy()]
    xf_paths = [xf.copy()]
    log_s_paths = [log_s.copy()]
    for i, (t0, t1) in enumerate(zip(nodes[:-1], nodes[1:])):
        dt = float(t1 - t0)
        midpoint = 0.5 * float(t0 + t1)
        z = chol @ normal_draws[i]
        alpha_d = config.alpha_domestic
        alpha_f = config.alpha_foreign
        kappa_d = config.kappa_domestic
        kappa_f = config.kappa_foreign
        vol = config.fx_vol
        phi_d = config.domestic_rate + 0.5 * alpha_d**2 * _hw_b_loading(kappa_d, midpoint) ** 2
        phi_f = config.foreign_rate + 0.5 * alpha_f**2 * _hw_b_loading(kappa_f, midpoint) ** 2
        xd_old = xd
        xf_old = xf
        xd = xd_old + (-kappa_d * xd_old) * dt + alpha_d * np.sqrt(dt) * z[0]
        xf = xf + (
            -kappa_f * xf_old - config.corr_foreign_fx * alpha_f * vol
        ) * dt + alpha_f * np.sqrt(dt) * z[1]
        log_s = log_s + (
            phi_d + xd_old - phi_f - xf_old - 0.5 * vol * vol
        ) * dt + vol * np.sqrt(dt) * z[2]
        xd_paths.append(xd.copy())
        xf_paths.append(xf.copy())
        log_s_paths.append(log_s.copy())
    return {
        "times": nodes,
        "x_domestic": np.stack(xd_paths),
        "x_foreign": np.stack(xf_paths),
        "log_spot_over_initial": np.stack(log_s_paths),
        "spot": config.spot * np.exp(np.stack(log_s_paths)),
    }


def _aligned_pair_mc_cva(config, n_paths, normal_draws):
    sim = _simulate_pair_domestic_measure(config, n_paths, normal_draws)
    nodes = sim["times"]
    selected = [int(np.flatnonzero(np.isclose(nodes, t, atol=1.0e-12))[0]) for t in config.exposure_times]
    exposure_times = np.asarray(config.exposure_times, dtype=float)
    npv = np.zeros((len(selected), n_paths), dtype=float)
    for out_i, state_i in enumerate(selected):
        t = float(nodes[state_i])
        p_dom = _hw_bond_price(config, t, sim["x_domestic"][state_i], domestic=True)
        p_for = _hw_bond_price(config, t, sim["x_foreign"][state_i], domestic=False)
        npv[out_i] = config.notional_base * (
            sim["spot"][state_i] * p_for - config.strike * p_dom
        )
    discount = np.exp(-config.domestic_rate * exposure_times)
    survival = np.exp(-config.counterparty_hazard * exposure_times)
    profile = aggregate_exposure_profile(npv)
    terms = cva_terms_from_profile(
        exposure_times,
        profile["epe"],
        discount,
        survival,
        config.counterparty_recovery,
    )
    pathwise_cva = (
        (1.0 - config.counterparty_recovery)
        * np.maximum(npv[1:], 0.0)
        * discount[1:, None]
        * (survival[:-1] - survival[1:])[:, None]
    ).sum(axis=0)
    return {
        "cva": float(terms["cva"][0]),
        "standard_error": float(np.std(pathwise_cva, ddof=1) / np.sqrt(n_paths)),
        "pathwise_cva": pathwise_cva,
        "npv_paths": npv,
        "profile": profile,
    }


def _aligned_single_trade_validation(model, trade, times, grid, pde_time_steps, n_paths, seed):
    config = _pde_config(model, trade, times, grid, pde_time_steps)
    draws = np.random.default_rng(seed).standard_normal(
        (_pde_time_nodes(config).size - 1, 3, n_paths)
    )
    pde_started = perf_counter()
    pde = price_lgm_fx_forward_pde_aad(config, calculate_aad=True)
    pde_time = perf_counter() - pde_started
    mc_started = perf_counter()
    mc = _aligned_pair_mc_cva(config, n_paths, draws)
    mc_time = perf_counter() - mc_started
    bump_specs = {
        "fx_vol": 1.0e-4,
        "alpha_domestic": 1.0e-4,
        "alpha_foreign": 1.0e-4,
    }
    gradient_rows = {}
    bump_started = perf_counter()
    for name, bump in bump_specs.items():
        original = float(getattr(config, name))
        up = _aligned_pair_mc_cva(replace(config, **{name: original + bump}), n_paths, draws)
        down = _aligned_pair_mc_cva(replace(config, **{name: original - bump}), n_paths, draws)
        finite_difference = (up["cva"] - down["cva"]) / (2.0 * bump)
        bump_pathwise = (up["pathwise_cva"] - down["pathwise_cva"]) / (2.0 * bump)
        finite_difference_se = float(np.std(bump_pathwise, ddof=1) / np.sqrt(n_paths))
        gradient_rows[name] = {
            "pde_aad": pde["AAD"]["CVA"][name],
            "mc_common_random_number_central_difference": finite_difference,
            "mc_gradient_standard_error": finite_difference_se,
            "absolute_difference": abs(pde["AAD"]["CVA"][name] - finite_difference),
            "difference_in_mc_gradient_standard_errors": abs(
                pde["AAD"]["CVA"][name] - finite_difference
            ) / max(finite_difference_se, 1.0e-12),
        }
    bump_time = perf_counter() - bump_started
    return {
        "pair": config.pair,
        "measure": "domestic risk-neutral in both PDE and MC",
        "simulation_scheme": "Euler on the PDE time nodes, with matching OU rate drifts, quanto drift and FX carry",
        "n_paths": int(n_paths),
        "n_exposure_dates": len(config.exposure_times),
        "pde_grid": [config.grid_domestic, config.grid_foreign, config.grid_fx],
        "pde_time_steps": config.time_steps,
        "pde_cva": pde["CVA"],
        "mc_cva": mc["cva"],
        "mc_cva_standard_error": mc["standard_error"],
        "cva_abs_diff_in_mc_standard_errors": abs(pde["CVA"] - mc["cva"]) / max(mc["standard_error"], 1.0e-12),
        "pde_aad_one_run_sec": pde_time,
        "mc_simulation_and_cva_sec": mc_time,
        "mc_three_parameter_central_bump_sec": bump_time,
        "aad_vs_mc_bump_gradients": gradient_rows,
    }


def _make_torch_market(model, parameter_bumps=None, *, requires_grad=True):
    import torch

    parameter_bumps = parameter_bumps or {}

    def _leaf(name, value):
        return torch.tensor(
            float(value) + float(parameter_bumps.get(name, 0.0)),
            dtype=torch.float64,
            requires_grad=requires_grad,
        )

    rates = {ccy: _leaf(f"rates:{ccy}", value) for ccy, value in CCY_RATES.items()}
    alphas = {ccy: _leaf(f"alphas:{ccy}", value) for ccy, value in CCY_ALPHAS.items()}
    kappas = {ccy: _leaf(f"kappas:{ccy}", value) for ccy, value in CCY_KAPPAS.items()}
    vols = {pair: _leaf(f"fx_vols:{pair}", value) for pair, value in FX_VOLS.items()}
    spots = {pair: _leaf(f"spots:{pair}", value) for pair, value in SPOTS.items()}
    strikes = {trade.trade_id: _leaf(f"strikes:{trade.trade_id}", trade.strike) for trade in _portfolio()}
    notionals = {trade.trade_id: _leaf(f"notionals:{trade.trade_id}", trade.notional_base) for trade in _portfolio()}
    hazard = _leaf("counterparty_hazard", 0.015)
    recovery = _leaf("counterparty_recovery", 0.4)

    labels = tuple(model.factor_labels)
    factor_index = {label: i for i, label in enumerate(labels)}
    base_corr = torch.as_tensor(model.corr_psd, dtype=torch.float64)
    corr_inputs = {}
    corr_matrix = base_corr
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            key = (labels[i], labels[j])
            value = _leaf(f"corr:{labels[i]}|{labels[j]}", model.corr_psd[i, j])
            corr_inputs[key] = value
            basis = torch.zeros_like(base_corr)
            basis[i, j] = 1.0
            basis[j, i] = 1.0
            corr_matrix = corr_matrix + (value - float(model.corr_psd[i, j])) * basis
    return {
        "rates": rates,
        "alphas": alphas,
        "kappas": kappas,
        "fx_vols": vols,
        "spots": spots,
        "strikes": strikes,
        "notionals": notionals,
        "hazard": hazard,
        "recovery": recovery,
        "corr_inputs": corr_inputs,
        "corr": corr_matrix,
        "factor_index": factor_index,
    }


def _torch_b_loading(torch, kappa, horizon):
    if float(kappa.detach()) < 1.0e-10:
        return kappa.new_tensor(float(horizon))
    return -torch.expm1(-kappa * float(horizon)) / kappa


def _simulate_usd_measure_torch(model, market, times, normal_draws):
    import torch

    n_paths = normal_draws.shape[2]
    corr_cholesky = torch.linalg.cholesky(market["corr"])
    draws = torch.as_tensor(normal_draws, dtype=torch.float64)
    x = {ccy: torch.zeros(n_paths, dtype=torch.float64) for ccy in CCY_RATES}
    log_s = {pair: torch.zeros(n_paths, dtype=torch.float64) for pair in PAIRS}
    x_history = {ccy: [value] for ccy, value in x.items()}
    log_s_history = {pair: [value] for pair, value in log_s.items()}
    fidx = market["factor_index"]

    for step, (t0, t1) in enumerate(zip(times[:-1], times[1:])):
        dt = float(t1 - t0)
        midpoint = 0.5 * float(t0 + t1)
        root_dt = np.sqrt(dt)
        shocks = corr_cholesky @ draws[step]
        old_x = x
        next_x = {}
        for ccy in CCY_RATES:
            alpha = market["alphas"][ccy]
            kappa = market["kappas"][ccy]
            quanto = alpha.new_zeros(())
            if ccy != "USD":
                pair = f"{ccy}/USD"
                rho = market["corr"][fidx[f"IR:{ccy}"], fidx[f"FX:{pair}"]]
                quanto = -rho * alpha * market["fx_vols"][pair]
            next_x[ccy] = (
                old_x[ccy]
                + (-kappa * old_x[ccy] + quanto) * dt
                + alpha * root_dt * shocks[fidx[f"IR:{ccy}"]]
            )
        next_log_s = {}
        alpha_d = market["alphas"]["USD"]
        kappa_d = market["kappas"]["USD"]
        b_d = _torch_b_loading(torch, kappa_d, midpoint)
        phi_d = market["rates"]["USD"] + 0.5 * alpha_d.square() * b_d.square()
        for pair in PAIRS:
            base, _quote = pair.split("/")
            alpha_f = market["alphas"][base]
            kappa_f = market["kappas"][base]
            b_f = _torch_b_loading(torch, kappa_f, midpoint)
            phi_f = market["rates"][base] + 0.5 * alpha_f.square() * b_f.square()
            vol = market["fx_vols"][pair]
            fx_idx = fidx[f"FX:{pair}"]
            next_log_s[pair] = (
                log_s[pair]
                + (phi_d + old_x["USD"] - phi_f - old_x[base] - 0.5 * vol.square()) * dt
                + vol * root_dt * shocks[fx_idx]
            )
        x = next_x
        log_s = next_log_s
        for ccy in CCY_RATES:
            x_history[ccy].append(x[ccy])
        for pair in PAIRS:
            log_s_history[pair].append(log_s[pair])
    return {
        "x": {ccy: torch.stack(values) for ccy, values in x_history.items()},
        "log_s": {pair: torch.stack(values) for pair, values in log_s_history.items()},
    }


def _torch_hw_integrated_b_squared(torch, kappa, horizon):
    horizon = float(horizon)
    if float(kappa.detach()) < 1.0e-7:
        return kappa.new_tensor(horizon**3 / 3.0)
    one_minus_exp = -torch.expm1(-kappa * horizon)
    one_minus_exp_twice = -torch.expm1(-2.0 * kappa * horizon)
    return (
        horizon
        - 2.0 * one_minus_exp / kappa
        + one_minus_exp_twice / (2.0 * kappa)
    ) / kappa.square()


def _torch_conditional_bond_price(torch, market, currency, time, maturity, state):
    tau = max(float(maturity) - float(time), 0.0)
    alpha = market["alphas"][currency]
    kappa = market["kappas"][currency]
    rate = market["rates"][currency]
    correction = 0.5 * alpha.square() * (
        _torch_hw_integrated_b_squared(torch, kappa, tau)
        - _torch_hw_integrated_b_squared(torch, kappa, maturity)
        + _torch_hw_integrated_b_squared(torch, kappa, time)
    )
    b = _torch_b_loading(torch, kappa, tau)
    return torch.exp(-rate * tau - b * state + correction)


def _netted_portfolio_direct_mc_aad(
    model, trades, exposure_times, n_paths, seed, normal_draws, grid, pde_steps
):
    """Differentiate direct pathwise FX-forward CVA using analytic HW bonds."""
    import torch

    market = _make_torch_market(model, requires_grad=True)
    time_grid_config = _pde_config(
        model,
        trades[0],
        exposure_times,
        grid,
        pde_steps,
    )
    time_nodes = _pde_time_nodes(time_grid_config)
    expected_draw_shape = (time_nodes.size - 1, model.n_factors, n_paths)
    draws = np.asarray(normal_draws, dtype=float)
    if draws.shape != expected_draw_shape:
        raise ValueError(f"normal_draws must have shape {expected_draw_shape}")
    path_states = _simulate_usd_measure_torch(model, market, time_nodes, draws)
    report_indices = [
        int(np.flatnonzero(np.isclose(time_nodes, float(t), atol=1.0e-12))[0])
        for t in exposure_times
    ]

    portfolio_values = []
    for time, state_index in zip(exposure_times, report_indices):
        portfolio_value = torch.zeros(n_paths, dtype=torch.float64)
        for trade in trades:
            base, quote = trade.pair.split("/")
            state_base = path_states["x"][base][state_index]
            state_quote = path_states["x"][quote][state_index]
            spot = market["spots"][trade.pair] * torch.exp(
                path_states["log_s"][trade.pair][state_index]
            )
            base_bond = _torch_conditional_bond_price(
                torch, market, base, time, trade.maturity, state_base
            )
            quote_bond = _torch_conditional_bond_price(
                torch, market, quote, time, trade.maturity, state_quote
            )
            trade_value = market["notionals"][trade.trade_id] * (
                spot * base_bond
                - market["strikes"][trade.trade_id] * quote_bond
            )
            portfolio_value = portfolio_value + trade_value
        portfolio_values.append(portfolio_value)

    portfolio_paths = torch.stack(portfolio_values)
    report_times = torch.as_tensor(exposure_times, dtype=torch.float64)
    survival = torch.exp(-market["hazard"] * report_times)
    discount = torch.exp(-market["rates"]["USD"] * report_times)
    epe = torch.relu(portfolio_paths).mean(dim=1)
    cva = (1.0 - market["recovery"]) * torch.sum(
        epe[1:] * discount[1:] * (survival[:-1] - survival[1:])
    )
    pathwise_cva = (
        (1.0 - market["recovery"])
        * torch.relu(portfolio_paths[1:])
        * discount[1:, None]
        * (survival[:-1] - survival[1:])[:, None]
    ).sum(dim=0)
    cva_standard_error = pathwise_cva.std(unbiased=True) / np.sqrt(n_paths)

    named_targets = []
    for key in ("rates", "alphas", "kappas", "fx_vols", "spots", "strikes", "notionals"):
        named_targets.extend((f"{key}:{name}", value) for name, value in market[key].items())
    named_targets.extend(
        (f"corr:{left}|{right}", value)
        for (left, right), value in market["corr_inputs"].items()
    )
    named_targets.extend(
        (("counterparty_hazard", market["hazard"]), ("counterparty_recovery", market["recovery"]))
    )
    grads = torch.autograd.grad(
        cva,
        tuple(value for _, value in named_targets),
        allow_unused=True,
    )
    sensitivities = {
        name: 0.0 if grad is None else float(grad.detach())
        for (name, _), grad in zip(named_targets, grads)
    }
    return {
        "cva": float(cva.detach()),
        "cva_standard_error": float(cva_standard_error.detach()),
        "_pathwise_cva": pathwise_cva.detach().cpu().numpy(),
        "sensitivities": sensitivities,
    }


def _torch_trilinear_surface(torch, surface, axes, x_dom, x_for, log_m):
    coordinates = (x_dom, x_for, log_m)
    lower_indices = []
    weights = []
    for coord, axis_values in zip(coordinates, axes):
        axis = torch.as_tensor(axis_values, dtype=coord.dtype, device=coord.device)
        spacing = axis[1] - axis[0]
        raw = (coord - axis[0]) / spacing
        lower = torch.floor(raw).to(torch.long).clamp(0, axis.numel() - 2)
        weight = (raw - lower.to(raw.dtype)).clamp(0.0, 1.0)
        lower_indices.append(lower)
        weights.append(weight)
    i, j, k = lower_indices
    wi, wj, wk = weights
    out = torch.zeros_like(x_dom)
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                weight = (wi if di else 1.0 - wi) * (wj if dj else 1.0 - wj) * (wk if dk else 1.0 - wk)
                out = out + weight * surface[i + di, j + dj, k + dk]
    return out


def _portfolio_parameter_tensors(market, trade, model):
    base, quote = trade.pair.split("/")
    fidx = market["factor_index"]
    corr = market["corr"]
    return {
        "spot": market["spots"][trade.pair],
        "strike": market["strikes"][trade.trade_id],
        "notional_base": market["notionals"][trade.trade_id],
        "domestic_rate": market["rates"][quote],
        "foreign_rate": market["rates"][base],
        "alpha_domestic": market["alphas"][quote],
        "alpha_foreign": market["alphas"][base],
        "kappa_domestic": market["kappas"][quote],
        "kappa_foreign": market["kappas"][base],
        "fx_vol": market["fx_vols"][trade.pair],
        "corr_domestic_foreign": corr[fidx[f"IR:{quote}"], fidx[f"IR:{base}"]],
        "corr_domestic_fx": corr[fidx[f"IR:{quote}"], fidx[f"FX:{trade.pair}"]],
        "corr_foreign_fx": corr[fidx[f"IR:{base}"], fidx[f"FX:{trade.pair}"]],
        "counterparty_hazard": market["hazard"],
        "counterparty_recovery": market["recovery"],
    }


def _netted_portfolio_surface_aad(
    model,
    trades,
    exposure_times,
    n_paths,
    seed,
    grid=(7, 7, 13),
    pde_time_steps=20,
    parameter_bumps=None,
    calculate_aad=True,
    normal_draws=None,
    rate_state_width=0.07,
    log_fx_width=0.70,
    diagnose_grid_boundaries=False,
):
    import torch

    market = _make_torch_market(
        model, parameter_bumps, requires_grad=calculate_aad
    )
    configs = [
        _pde_config(
            model,
            trade,
            exposure_times,
            grid,
            pde_time_steps,
            rate_state_width=rate_state_width,
            log_fx_width=log_fx_width,
        )
        for trade in trades
    ]
    time_nodes = _pde_time_nodes(configs[0])
    expected_draw_shape = (time_nodes.size - 1, model.n_factors, n_paths)
    draws = (
        np.random.default_rng(seed).standard_normal(expected_draw_shape)
        if normal_draws is None
        else np.asarray(normal_draws, dtype=float)
    )
    if draws.shape != expected_draw_shape:
        raise ValueError(f"normal_draws must have shape {expected_draw_shape}")
    path_states = _simulate_usd_measure_torch(model, market, time_nodes, draws)
    surfaces = {}
    axes = {}
    for trade, config in zip(trades, configs):
        config = replace(config, compute_cva=False, compute_dva=False, compute_fva=False)
        result = price_lgm_fx_forward_pde_aad(
            config,
            calculate_aad=False,
            return_differentiable_value_surfaces=calculate_aad,
            return_value_surfaces=not calculate_aad,
            parameter_tensors=_portfolio_parameter_tensors(market, trade, model),
        )
        surfaces[trade.pair] = {
            float(t): (
                surface
                if torch.is_tensor(surface)
                else torch.as_tensor(surface, dtype=torch.float64)
            )
            for t, surface in zip(result["value_surface_times"], result["value_surfaces"])
        }
        axes[trade.pair] = result["value_surface_axes"]

    report_indices = [
        int(np.flatnonzero(np.isclose(time_nodes, float(t), atol=1.0e-12))[0])
        for t in exposure_times
    ]
    grid_boundary_hit_rates = None
    if diagnose_grid_boundaries:
        grid_boundary_hit_rates = {}
        for trade in trades:
            base, quote = trade.pair.split("/")
            rate_dom = path_states["x"][quote][report_indices]
            rate_for = path_states["x"][base][report_indices]
            log_m = path_states["log_s"][trade.pair][report_indices]
            fx_lower = -log_fx_width
            fx_upper = log_fx_width
            grid_boundary_hit_rates[trade.pair] = {
                "domestic_rate_fraction_outside_by_exposure": (
                    ((rate_dom < -rate_state_width) | (rate_dom > rate_state_width))
                    .to(torch.float64)
                    .mean(dim=1)
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "foreign_rate_fraction_outside_by_exposure": (
                    ((rate_for < -rate_state_width) | (rate_for > rate_state_width))
                    .to(torch.float64)
                    .mean(dim=1)
                    .detach()
                    .cpu()
                    .tolist()
                ),
                "fx_fraction_outside_by_exposure": (
                    ((log_m < fx_lower) | (log_m > fx_upper))
                    .to(torch.float64)
                    .mean(dim=1)
                    .detach()
                    .cpu()
                    .tolist()
                ),
            }
    pathwise_values = []
    for time, state_index in zip(exposure_times, report_indices):
        portfolio_value = torch.zeros(n_paths, dtype=torch.float64)
        for trade in trades:
            pair = trade.pair
            base, quote = pair.split("/")
            log_m = path_states["log_s"][pair][state_index]
            value = _torch_trilinear_surface(
                torch,
                surfaces[pair][float(time)],
                (
                    axes[pair]["x_domestic"],
                    axes[pair]["x_foreign"],
                    axes[pair]["log_spot_over_initial"],
                ),
                path_states["x"][quote][state_index],
                path_states["x"][base][state_index],
                log_m,
            )
            portfolio_value = portfolio_value + value
        pathwise_values.append(portfolio_value)
    portfolio_paths = torch.stack(pathwise_values)
    report_times_t = torch.as_tensor(exposure_times, dtype=torch.float64)
    q = torch.exp(-market["hazard"] * report_times_t)
    df = torch.exp(-market["rates"]["USD"] * report_times_t)
    epe = torch.relu(portfolio_paths).mean(dim=1)
    cva = (1.0 - market["recovery"]) * torch.sum(
        epe[1:] * df[1:] * (q[:-1] - q[1:])
    )
    pathwise_cva = (
        (1.0 - market["recovery"])
        * torch.relu(portfolio_paths[1:])
        * df[1:, None]
        * (q[:-1] - q[1:])[:, None]
    ).sum(dim=0)
    cva_standard_error = pathwise_cva.std(unbiased=True) / np.sqrt(n_paths)

    named_targets = []
    for key in ("rates", "alphas", "kappas", "fx_vols", "spots", "strikes", "notionals"):
        named_targets.extend((f"{key}:{name}", value) for name, value in market[key].items())
    named_targets.extend(
        (f"corr:{left}|{right}", value)
        for (left, right), value in market["corr_inputs"].items()
    )
    named_targets.extend((("counterparty_hazard", market["hazard"]), ("counterparty_recovery", market["recovery"])))
    sensitivities = {}
    if calculate_aad:
        grads = torch.autograd.grad(
            cva,
            tuple(value for _, value in named_targets),
            allow_unused=True,
        )
        sensitivities = {
            name: 0.0 if grad is None else float(grad.detach())
            for (name, _), grad in zip(named_targets, grads)
        }
    result = {
        "cva": float(cva.detach()),
        "cva_standard_error": float(cva_standard_error.detach()),
        "_pathwise_cva": pathwise_cva.detach().cpu().numpy(),
        "epe": epe.detach().cpu().numpy().tolist(),
        "sensitivities": sensitivities,
        "n_paths": int(n_paths),
        "n_exposure_dates": len(exposure_times),
        "factor_count": model.n_factors,
        "pde_grid": list(grid),
        "pde_time_steps": pde_time_steps,
        "pde_rate_state_width": rate_state_width,
        "pde_log_fx_width": log_fx_width,
        "aad_scope": "End-to-end AAD through shared USD-measure 5-ccy simulation, per-pair PDE surfaces, pathwise USD netting and portfolio CVA.",
    }
    if grid_boundary_hit_rates is not None:
        result["grid_boundary_hit_rates"] = grid_boundary_hit_rates
    return result


def _paired_pathwise_cva_difference(low_result, high_result, low_setting, high_setting):
    low_paths = np.asarray(low_result["_pathwise_cva"], dtype=float)
    high_paths = np.asarray(high_result["_pathwise_cva"], dtype=float)
    if low_paths.shape != high_paths.shape:
        raise ValueError("paired convergence runs must use the same paths")
    pathwise_difference = high_paths - low_paths
    difference = float(np.mean(pathwise_difference))
    standard_error = float(
        np.std(pathwise_difference, ddof=1) / np.sqrt(pathwise_difference.size)
    )
    return {
        "low_setting": low_setting,
        "high_setting": high_setting,
        "n_paths": int(pathwise_difference.size),
        "high_minus_low_cva": difference,
        "relative_change_pct_of_low": 100.0 * difference / float(low_result["cva"]),
        "paired_standard_error": standard_error,
        "paired_95pct_confidence_interval": [
            difference - 1.96 * standard_error,
            difference + 1.96 * standard_error,
        ],
        "absolute_z_score": abs(difference) / max(standard_error, 1.0e-12),
    }


def _build_surfaces(model, trades, times, grid, time_steps, calculate_aad):
    surfaces = {}
    aad = {}
    started = perf_counter()
    for trade in trades:
        config = _pde_config(model, trade, times, grid, time_steps)
        result = price_lgm_fx_forward_pde_aad(
            config,
            calculate_aad=calculate_aad,
            return_value_surfaces=True,
        )
        surfaces[trade.pair] = {
            float(t): value
            for t, value in zip(result["value_surface_times"], result["value_surfaces"])
        }
        if calculate_aad:
            aad[trade.pair] = {
                "NPV": result["AAD"]["NPV"],
                "CVA": result["AAD"]["CVA"],
            }
    return surfaces, aad, perf_counter() - started


def _surface_reprice(model, trades, times, sim, surfaces, axes_by_pair):
    n_paths = sim["s"][PAIRS[0]].shape[1]
    portfolio = np.zeros((times.size, n_paths), dtype=float)
    for trade in trades:
        base, quote = trade.pair.split("/")
        axes = axes_by_pair[trade.pair]
        for ti, time in enumerate(times):
            spot = sim["s"][trade.pair][ti]
            log_m = np.log(spot / SPOTS[trade.pair])
            portfolio[ti] += _interpolate_surface(
                surfaces[trade.pair][float(time)],
                axes,
                sim["x"][quote][ti],
                sim["x"][base][ti],
                log_m,
            )
    return portfolio


def _cva(npv_paths, times, usd_curve, *, hazard=0.015, recovery=0.4):
    profile = aggregate_exposure_profile(npv_paths)
    discount = np.asarray([usd_curve(float(t)) for t in times])
    survival = survival_probability_from_hazard(times, np.array([3.0]), np.array([hazard]))
    return float(cva_terms_from_profile(times, profile["epe"], discount, survival, recovery)["cva"][0]), profile



def _bench(fn, repeats, warmup):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        started = perf_counter()
        fn()
        samples.append(perf_counter() - started)
    return {"mean_sec": float(np.mean(samples)), "min_sec": float(np.min(samples)), "std_sec": float(np.std(samples))}


def _netted_aad_bump_validation(model, trades, times, n_paths, seed, base_result):
    risk_specs = {
        "alphas:USD": 1.0e-4,
        "alphas:EUR": 1.0e-4,
        "kappas:USD": 1.0e-4,
        "kappas:EUR": 1.0e-4,
        "fx_vols:EUR/USD": 1.0e-4,
        "corr:IR:EUR|IR:USD": 1.0e-4,
        "corr:IR:USD|FX:EUR/USD": 1.0e-4,
        "corr:IR:EUR|FX:EUR/USD": 1.0e-4,
        "corr:FX:EUR/USD|FX:GBP/USD": 1.0e-4,
    }
    grid = (7, 7, 13)
    pde_steps = 20
    nodes = _pde_time_nodes(_pde_config(model, trades[0], times, grid, pde_steps))
    draws = np.random.default_rng(seed).standard_normal(
        (nodes.size - 1, model.n_factors, n_paths)
    )
    checks = {}
    for name, bump in risk_specs.items():
        started = perf_counter()
        up = _netted_portfolio_surface_aad(
            model, trades, times, n_paths, seed, grid=grid,
            pde_time_steps=pde_steps, parameter_bumps={name: bump},
            calculate_aad=False, normal_draws=draws,
        )
        down = _netted_portfolio_surface_aad(
            model, trades, times, n_paths, seed, grid=grid,
            pde_time_steps=pde_steps, parameter_bumps={name: -bump},
            calculate_aad=False, normal_draws=draws,
        )
        finite_difference = (up["cva"] - down["cva"]) / (2.0 * bump)
        pathwise_gradients = (up["_pathwise_cva"] - down["_pathwise_cva"]) / (2.0 * bump)
        fd_standard_error = float(np.std(pathwise_gradients, ddof=1) / np.sqrt(n_paths))
        aad_gradient = float(base_result["sensitivities"][name])
        checks[name] = {
            "aad": aad_gradient,
            "common_random_number_central_difference": finite_difference,
            "fd_standard_error": fd_standard_error,
            "absolute_difference": abs(aad_gradient - finite_difference),
            "difference_in_fd_standard_errors": abs(aad_gradient - finite_difference) / max(fd_standard_error, 1.0e-12),
            "two_bump_scenarios_sec": perf_counter() - started,
        }
    return {
        "n_paths": int(n_paths),
        "seed": int(seed),
        "normal_draws_shared_across_each_bump_pair": True,
        "risks_checked": checks,
    }


def _netted_aad_convergence_study(model, trades, seed):
    exposure_times = tuple(float(t) for t in np.linspace(0.0, 1.0, 5))
    pde_steps = 20
    selected = (
        "fx_vols:EUR/USD",
        "alphas:USD",
        "alphas:EUR",
        "kappas:EUR",
        "corr:IR:USD|FX:EUR/USD",
        "counterparty_hazard",
    )

    def summarize(result, family, setting):
        return {
            "family": family,
            "setting": setting,
            "n_paths": result["n_paths"],
            "cva": result["cva"],
            "cva_standard_error": result["cva_standard_error"],
            "runtime_sec": result["runtime_sec"],
            "selected_aad": {name: result["sensitivities"][name] for name in selected},
        }

    # Grid sweep: same paths and same time stepping across all surface resolutions.
    grids = ((7, 7, 13), (9, 9, 17), (11, 11, 21))
    grid_nodes = _pde_time_nodes(_pde_config(model, trades[0], exposure_times, grids[0], pde_steps))
    grid_draws = np.random.default_rng(seed).standard_normal(
        (grid_nodes.size - 1, model.n_factors, 5000)
    )
    grid_results = []
    grid_raw_results = []
    for grid in grids:
        started = perf_counter()
        result = _netted_portfolio_surface_aad(
            model, trades, exposure_times, 2000, seed, grid=grid,
            pde_time_steps=pde_steps, normal_draws=grid_draws[:, :, :2000],
        )
        result["runtime_sec"] = perf_counter() - started
        grid_results.append(summarize(result, "grid", list(grid)))
        grid_raw_results.append(result)
    paired_grid_differences = [
        _paired_pathwise_cva_difference(
            grid_raw_results[0], grid_raw_results[index], list(grids[0]), list(grids[index])
        )
        for index in range(1, len(grids))
    ]
    paired_grid_differences.append(
        _paired_pathwise_cva_difference(
            grid_raw_results[1], grid_raw_results[2], list(grids[1]), list(grids[2])
        )
    )

    # Path-count sweep: nested common random numbers at a fixed grid and time grid.
    path_counts = (500, 1000, 2000, 5000)
    path_grid = (7, 7, 13)
    path_nodes = _pde_time_nodes(_pde_config(model, trades[0], exposure_times, path_grid, pde_steps))
    path_draws = np.random.default_rng(seed + 1).standard_normal(
        (path_nodes.size - 1, model.n_factors, max(path_counts))
    )
    path_results = []
    for n_paths in path_counts:
        started = perf_counter()
        result = _netted_portfolio_surface_aad(
            model, trades, exposure_times, n_paths, seed + 1, grid=path_grid,
            pde_time_steps=pde_steps, normal_draws=path_draws[:, :, :n_paths],
        )
        result["runtime_sec"] = perf_counter() - started
        path_results.append(summarize(result, "paths", n_paths))

    # Time-step convergence: coarse shocks are sums of fine shocks, so endpoints share Brownian draws.
    time_grid = (7, 7, 13)
    time_paths = 2000
    fine_steps = 40
    fine_nodes = _pde_time_nodes(
        _pde_config(model, trades[0], exposure_times, time_grid, fine_steps)
    )
    fine_draws = np.random.default_rng(seed + 2).standard_normal(
        (fine_nodes.size - 1, model.n_factors, time_paths)
    )
    coarse_draws = (fine_draws[0::2] + fine_draws[1::2]) / np.sqrt(2.0)
    time_results = []
    time_raw_results = []
    for steps, draws_for_steps in ((20, coarse_draws), (40, fine_draws)):
        started = perf_counter()
        result = _netted_portfolio_surface_aad(
            model, trades, exposure_times, time_paths, seed + 2, grid=time_grid,
            pde_time_steps=steps, normal_draws=draws_for_steps,
        )
        result["runtime_sec"] = perf_counter() - started
        time_results.append(summarize(result, "time_steps", steps))
        time_raw_results.append(result)
    paired_time_step_difference = _paired_pathwise_cva_difference(
        time_raw_results[0], time_raw_results[1], 20, 40
    )

    # Seed sweep: estimate run-to-run variation on a fixed grid and path count.
    seed_results = []
    for run_seed in (seed, seed + 1, seed + 2, seed + 3):
        started = perf_counter()
        result = _netted_portfolio_surface_aad(
            model, trades, exposure_times, 5000, run_seed, grid=(9, 9, 17),
            pde_time_steps=pde_steps,
        )
        result["runtime_sec"] = perf_counter() - started
        seed_results.append(summarize(result, "seed", run_seed))

    seed_cvas = np.asarray([row["cva"] for row in seed_results], dtype=float)
    return {
        "model": "shared USD domestic-measure simulation and per-pair PDE surfaces",
        "exposure_times": list(exposure_times),
        "pde_time_steps": pde_steps,
        "selected_sensitivities": list(selected),
        "grid_convergence": grid_results,
        "paired_grid_cva_differences": paired_grid_differences,
        "path_count_convergence": path_results,
        "time_step_convergence": time_results,
        "paired_time_step_cva_difference": paired_time_step_difference,
        "random_seed_sensitivity": seed_results,
        "seed_summary": {
            "mean_cva": float(np.mean(seed_cvas)),
            "sample_std_cva": float(np.std(seed_cvas, ddof=1)),
            "mean_reported_mc_standard_error": float(np.mean([row["cva_standard_error"] for row in seed_results])),
        },
    }


def _netted_pde_spatial_convergence_study(model, trades, seed, n_paths=5000):
    """Isolate grid spacing and state-space truncation on common paths."""
    exposure_times = tuple(float(t) for t in np.linspace(0.0, 1.0, 5))
    pde_steps = 80
    base_grid = (11, 11, 21)
    base_rate_width = 0.07
    base_fx_width = 0.70
    cases = [
        {"name": "baseline", "family": "baseline", "grid": base_grid},
        {"name": "domestic_grid_15", "family": "density", "grid": (15, 11, 21)},
        {"name": "domestic_grid_19", "family": "density", "grid": (19, 11, 21)},
        {"name": "foreign_grid_15", "family": "density", "grid": (11, 15, 21)},
        {"name": "foreign_grid_19", "family": "density", "grid": (11, 19, 21)},
        {"name": "fx_grid_29", "family": "density", "grid": (11, 11, 29)},
        {"name": "fx_grid_37", "family": "density", "grid": (11, 11, 37)},
        {"name": "fx_grid_45", "family": "density", "grid": (11, 11, 45)},
        {"name": "fx_grid_53", "family": "density", "grid": (11, 11, 53)},
        {
            "name": "rate_width_0.10",
            "family": "rate_domain",
            "grid": (15, 15, 21),
            "rate_state_width": 0.10,
        },
        {
            "name": "rate_width_0.14",
            "family": "rate_domain",
            "grid": (21, 21, 21),
            "rate_state_width": 0.14,
        },
        {
            "name": "fx_width_0.90",
            "family": "fx_domain",
            "grid": (11, 11, 27),
            "log_fx_width": 0.90,
        },
        {
            "name": "fx_width_1.10",
            "family": "fx_domain",
            "grid": (11, 11, 33),
            "log_fx_width": 1.10,
        },
    ]
    base_config = _pde_config(
        model,
        trades[0],
        exposure_times,
        base_grid,
        pde_steps,
        rate_state_width=base_rate_width,
        log_fx_width=base_fx_width,
    )
    nodes = _pde_time_nodes(base_config)
    draws = np.random.default_rng(seed + 5).standard_normal(
        (nodes.size - 1, model.n_factors, n_paths)
    )

    summaries = []
    raw_results = []
    for case in cases:
        grid = tuple(case["grid"])
        rate_width = float(case.get("rate_state_width", base_rate_width))
        fx_width = float(case.get("log_fx_width", base_fx_width))
        started = perf_counter()
        result = _netted_portfolio_surface_aad(
            model,
            trades,
            exposure_times,
            n_paths,
            seed + 5,
            grid=grid,
            pde_time_steps=pde_steps,
            calculate_aad=False,
            normal_draws=draws,
            rate_state_width=rate_width,
            log_fx_width=fx_width,
            diagnose_grid_boundaries=True,
        )
        runtime_sec = perf_counter() - started
        spacings = [
            2.0 * rate_width / (grid[0] - 1),
            2.0 * rate_width / (grid[1] - 1),
            2.0 * fx_width / (grid[2] - 1),
        ]
        summaries.append(
            {
                "name": case["name"],
                "family": case["family"],
                "grid": list(grid),
                "rate_state_width": rate_width,
                "log_fx_width": fx_width,
                "grid_spacings": {
                    "domestic_rate": spacings[0],
                    "foreign_rate": spacings[1],
                    "log_fx": spacings[2],
                },
                "n_paths": n_paths,
                "cva": result["cva"],
                "cva_standard_error": result["cva_standard_error"],
                "runtime_sec": runtime_sec,
                "grid_boundary_hit_rates": result["grid_boundary_hit_rates"],
            }
        )
        raw_results.append(result)

    baseline = raw_results[0]
    paired_differences = [
        _paired_pathwise_cva_difference(
            baseline,
            result,
            cases[0]["name"],
            case["name"],
        )
        for case, result in zip(cases[1:], raw_results[1:])
    ]
    case_indices = {case["name"]: index for index, case in enumerate(cases)}
    fx_density_names = (
        "baseline",
        "fx_grid_29",
        "fx_grid_37",
        "fx_grid_45",
        "fx_grid_53",
    )
    paired_fx_density_ladder = [
        _paired_pathwise_cva_difference(
            raw_results[case_indices[low_name]],
            raw_results[case_indices[high_name]],
            low_name,
            high_name,
        )
        for low_name, high_name in zip(fx_density_names[:-1], fx_density_names[1:])
    ]

    # Attribute the original 7x7x13 -> 11x11x21 shift one axis at a time.
    coarse_cases = [
        {"name": "coarse_baseline", "grid": (7, 7, 13)},
        {"name": "domestic_to_11_only", "grid": (11, 7, 13)},
        {"name": "foreign_to_11_only", "grid": (7, 11, 13)},
        {"name": "fx_to_21_only", "grid": (7, 7, 21)},
        {"name": "all_to_11", "grid": (11, 11, 21)},
    ]
    coarse_summaries = []
    coarse_raw_results = []
    for case in coarse_cases:
        started = perf_counter()
        result = _netted_portfolio_surface_aad(
            model,
            trades,
            exposure_times,
            n_paths,
            seed + 5,
            grid=case["grid"],
            pde_time_steps=pde_steps,
            calculate_aad=False,
            normal_draws=draws,
        )
        result["runtime_sec"] = perf_counter() - started
        coarse_summaries.append(
            {
                "name": case["name"],
                "grid": list(case["grid"]),
                "cva": result["cva"],
                "cva_standard_error": result["cva_standard_error"],
                "runtime_sec": result["runtime_sec"],
            }
        )
        coarse_raw_results.append(result)
    coarse_baseline = coarse_raw_results[0]
    coarse_paired_differences = [
        _paired_pathwise_cva_difference(
            coarse_baseline,
            result,
            coarse_cases[0]["name"],
            case["name"],
        )
        for case, result in zip(coarse_cases[1:], coarse_raw_results[1:])
    ]
    return {
        "model": "shared USD domestic-measure simulation and per-pair PDE surfaces",
        "exposure_times": list(exposure_times),
        "n_paths": n_paths,
        "seed": seed + 5,
        "pde_time_steps": pde_steps,
        "paired_paths_shared_across_all_cases": True,
        "rate_domain_sweep_keeps_approximate_grid_spacing": True,
        "fx_domain_sweep_keeps_approximate_grid_spacing": True,
        "cases": summaries,
        "paired_cva_differences_from_baseline": paired_differences,
        "paired_fx_density_ladder": paired_fx_density_ladder,
        "coarse_grid_attribution": {
            "cases": coarse_summaries,
            "paired_cva_differences_from_coarse_baseline": coarse_paired_differences,
        },
    }


def _full_risk_set_bump_comparison(model, trades, seed, n_paths, grid, pde_steps):
    """Time full AAD against full two-sided bump-and-revalue for every risk input."""
    exposure_times = tuple(float(t) for t in np.linspace(0.0, 1.0, 5))
    config = _pde_config(model, trades[0], exposure_times, grid, pde_steps)
    nodes = _pde_time_nodes(config)
    draws_started = perf_counter()
    draws = np.random.default_rng(seed).standard_normal(
        (nodes.size - 1, model.n_factors, n_paths)
    )
    draws_generation_sec = perf_counter() - draws_started

    # Warm Torch kernels and surface allocation outside both timed alternatives.
    warmup_started = perf_counter()
    _netted_portfolio_surface_aad(
        model,
        trades,
        exposure_times,
        min(n_paths, 64),
        seed,
        grid=grid,
        pde_time_steps=pde_steps,
        calculate_aad=False,
        normal_draws=draws[:, :, : min(n_paths, 64)],
    )
    warmup_sec = perf_counter() - warmup_started

    aad_started = perf_counter()
    aad_result = _netted_portfolio_surface_aad(
        model,
        trades,
        exposure_times,
        n_paths,
        seed,
        grid=grid,
        pde_time_steps=pde_steps,
        calculate_aad=True,
        normal_draws=draws,
    )
    aad_runtime_sec = perf_counter() - aad_started

    values_by_group = {
        "rates": CCY_RATES,
        "alphas": CCY_ALPHAS,
        "kappas": CCY_KAPPAS,
        "fx_vols": FX_VOLS,
        "spots": SPOTS,
        "strikes": {trade.trade_id: trade.strike for trade in trades},
        "notionals": {trade.trade_id: trade.notional_base for trade in trades},
    }
    corr_index = {label: index for index, label in enumerate(model.factor_labels)}
    risk_specs = {}
    for name in aad_result["sensitivities"]:
        if name in ("counterparty_hazard", "counterparty_recovery"):
            group, key = name, ""
        else:
            group, key = name.split(":", 1)
        if group == "corr":
            left, right = key.split("|", 1)
            value = float(
                model.corr_psd[corr_index[left], corr_index[right]]
            )
        elif group == "counterparty_hazard":
            value = 0.015
        elif group == "counterparty_recovery":
            value = 0.4
        else:
            value = float(values_by_group[group][key])

        if group == "counterparty_hazard":
            bump = 1.0e-5
        elif group in ("spots", "strikes", "notionals"):
            bump = max(abs(value) * 1.0e-5, 1.0e-8)
        else:
            bump = 1.0e-4
        risk_specs[name] = {"reference_value": value, "bump_size": bump}

    # Check that each independent correlation bump keeps the matrix Cholesky-safe.
    corr_base = np.asarray(model.corr_psd, dtype=float)
    min_eigenvalue_after_bump = float(np.linalg.eigvalsh(corr_base).min())
    for name, spec in risk_specs.items():
        if not name.startswith("corr:"):
            continue
        left, right = name.split(":", 1)[1].split("|", 1)
        i, j = corr_index[left], corr_index[right]
        for sign in (-1.0, 1.0):
            bumped = corr_base.copy()
            bumped[i, j] += sign * spec["bump_size"]
            bumped[j, i] += sign * spec["bump_size"]
            min_eigenvalue_after_bump = min(
                min_eigenvalue_after_bump,
                float(np.linalg.eigvalsh(bumped).min()),
            )
    if min_eigenvalue_after_bump <= 0.0:
        raise ValueError("the selected common-random-number correlation bumps must remain PSD")

    bump_rows = {}
    all_bumps_started = perf_counter()
    total_bump_scenarios = 0
    for index, (name, spec) in enumerate(risk_specs.items(), start=1):
        bump = spec["bump_size"]
        risk_started = perf_counter()
        up = _netted_portfolio_surface_aad(
            model,
            trades,
            exposure_times,
            n_paths,
            seed,
            grid=grid,
            pde_time_steps=pde_steps,
            parameter_bumps={name: bump},
            calculate_aad=False,
            normal_draws=draws,
        )
        down = _netted_portfolio_surface_aad(
            model,
            trades,
            exposure_times,
            n_paths,
            seed,
            grid=grid,
            pde_time_steps=pde_steps,
            parameter_bumps={name: -bump},
            calculate_aad=False,
            normal_draws=draws,
        )
        elapsed = perf_counter() - risk_started
        total_bump_scenarios += 2
        finite_difference = (up["cva"] - down["cva"]) / (2.0 * bump)
        pathwise_gradients = (up["_pathwise_cva"] - down["_pathwise_cva"]) / (2.0 * bump)
        fd_standard_error = float(np.std(pathwise_gradients, ddof=1) / np.sqrt(n_paths))
        aad_gradient = float(aad_result["sensitivities"][name])
        difference = abs(aad_gradient - finite_difference)
        bump_rows[name] = {
            **spec,
            "aad": aad_gradient,
            "common_random_number_central_difference": finite_difference,
            "fd_standard_error": fd_standard_error,
            "absolute_difference": difference,
            "difference_in_fd_standard_errors": difference / max(fd_standard_error, 1.0e-12),
            "two_bump_scenarios_sec": elapsed,
        }
        print(
            f"full bump comparison {index}/{len(risk_specs)}: {name}",
            file=sys.stderr,
            flush=True,
        )
    full_bump_runtime_sec = perf_counter() - all_bumps_started

    difference_z = np.asarray(
        [row["difference_in_fd_standard_errors"] for row in bump_rows.values()],
        dtype=float,
    )
    cva = float(aad_result["cva"])
    cva_se = float(aad_result["cva_standard_error"])
    return {
        "model": "5-currency USD domestic-measure simulation with per-pair PDE surfaces and pathwise netting",
        "n_paths": int(n_paths),
        "n_exposure_dates": len(exposure_times),
        "pde_grid": list(grid),
        "rate_state_width": 0.07,
        "log_fx_width": 0.70,
        "pde_time_steps": int(pde_steps),
        "seed": int(seed),
        "normal_draws_shared_across_all_bump_scenarios": True,
        "bump_sides_use_full_path_simulation_and_four_pde_surface_revaluations": True,
        "correlation_bump_minimum_eigenvalue": min_eigenvalue_after_bump,
        "cva": cva,
        "cva_standard_error": cva_se,
        "aad_sensitivity_count": len(aad_result["sensitivities"]),
        "central_bump_risk_count": len(risk_specs),
        "central_bump_scenario_count": total_bump_scenarios,
        "normal_draw_generation_sec_excluded_from_both_methods": draws_generation_sec,
        "warmup_sec_excluded_from_both_methods": warmup_sec,
        "aad_all_risks_runtime_sec": aad_runtime_sec,
        "full_central_bump_all_risks_runtime_sec": full_bump_runtime_sec,
        "full_bump_to_aad_speedup": full_bump_runtime_sec / aad_runtime_sec,
        "mean_two_bump_scenarios_sec_per_risk": full_bump_runtime_sec / len(risk_specs),
        "aad_and_bump_agreement": {
            "risks_within_1_fd_standard_error": int(np.sum(difference_z <= 1.0)),
            "risks_within_2_fd_standard_errors": int(np.sum(difference_z <= 2.0)),
            "median_difference_in_fd_standard_errors": float(np.median(difference_z)),
            "max_difference_in_fd_standard_errors": float(np.max(difference_z)),
        },
        "risk_results": bump_rows,
    }


def _compare_surface_aad_with_direct_mc_aad(
    model, trades, seed, n_paths, grid, pde_steps, repeats
):
    exposure_times = tuple(float(t) for t in np.linspace(0.0, 1.0, 5))
    config = _pde_config(model, trades[0], exposure_times, grid, pde_steps)
    nodes = _pde_time_nodes(config)
    draws_started = perf_counter()
    draws = np.random.default_rng(seed).standard_normal(
        (nodes.size - 1, model.n_factors, n_paths)
    )
    draws_generation_sec = perf_counter() - draws_started

    warmup_paths = min(n_paths, 64)
    warmup_started = perf_counter()
    _netted_portfolio_direct_mc_aad(
        model,
        trades,
        exposure_times,
        warmup_paths,
        seed,
        draws[:, :, :warmup_paths],
        grid,
        pde_steps,
    )
    _netted_portfolio_surface_aad(
        model,
        trades,
        exposure_times,
        warmup_paths,
        seed,
        grid=grid,
        pde_time_steps=pde_steps,
        calculate_aad=True,
        normal_draws=draws[:, :, :warmup_paths],
    )
    warmup_sec = perf_counter() - warmup_started

    direct_times = []
    surface_times = []
    direct_result = None
    surface_result = None
    for _ in range(repeats):
        started = perf_counter()
        direct_result = _netted_portfolio_direct_mc_aad(
            model,
            trades,
            exposure_times,
            n_paths,
            seed,
            draws,
            grid,
            pde_steps,
        )
        direct_times.append(perf_counter() - started)

        started = perf_counter()
        surface_result = _netted_portfolio_surface_aad(
            model,
            trades,
            exposure_times,
            n_paths,
            seed,
            grid=grid,
            pde_time_steps=pde_steps,
            calculate_aad=True,
            normal_draws=draws,
        )
        surface_times.append(perf_counter() - started)

    paired_cva = _paired_pathwise_cva_difference(
        direct_result, surface_result, "direct_monte_carlo", "pde_surfaces"
    )
    sensitivity_comparison = {}
    for name, direct_gradient in direct_result["sensitivities"].items():
        surface_gradient = float(surface_result["sensitivities"][name])
        direct_gradient = float(direct_gradient)
        sensitivity_comparison[name] = {
            "direct_mc_aad": direct_gradient,
            "pde_surface_aad": surface_gradient,
            "pde_minus_direct": surface_gradient - direct_gradient,
            "relative_difference_pct_of_direct": (
                100.0 * (surface_gradient - direct_gradient) / abs(direct_gradient)
                if abs(direct_gradient) > 1.0e-10
                else None
            ),
        }

    direct_mean = float(np.mean(direct_times))
    surface_mean = float(np.mean(surface_times))
    return {
        "model": "5-currency USD domestic-measure simulation; direct MC uses analytic Hull-White conditional bond prices for FX forwards",
        "n_paths": int(n_paths),
        "n_exposure_dates": len(exposure_times),
        "pde_grid": list(grid),
        "pde_time_steps": int(pde_steps),
        "seed": int(seed),
        "normal_draws_shared_across_both_methods": True,
        "direct_mc_uses_pde_time_nodes_for_path_simulation": True,
        "aad_sensitivities_per_method": len(direct_result["sensitivities"]),
        "normal_draw_generation_sec_excluded_from_both_methods": draws_generation_sec,
        "warmup_sec_excluded_from_both_methods": warmup_sec,
        "direct_mc_aad": {
            "cva": direct_result["cva"],
            "cva_standard_error": direct_result["cva_standard_error"],
            "runtime_samples_sec": direct_times,
            "mean_runtime_sec": direct_mean,
            "pde_to_direct_mc_runtime_ratio": surface_mean / direct_mean,
        },
        "pde_surface_aad": {
            "cva": surface_result["cva"],
            "cva_standard_error": surface_result["cva_standard_error"],
            "runtime_samples_sec": surface_times,
            "mean_runtime_sec": surface_mean,
            "direct_mc_to_pde_runtime_ratio": direct_mean / surface_mean,
        },
        "paired_cva_difference_pde_minus_direct_mc": paired_cva,
        "risk_sensitivity_comparison": sensitivity_comparison,
    }


def main(argv=None):
    args = _parse_args(argv)
    if args.steps < 2 or args.repeats < 1 or args.pde_time_steps < args.steps:
        raise ValueError("steps must be >=2, repeats >=1, and PDE time steps >= MC exposure steps")
    model = _build_model()
    trades = _portfolio()
    if args.direct_mc_aad_comparison_only:
        output = {
            "direct_mc_aad_vs_pde_surface_aad": _compare_surface_aad_with_direct_mc_aad(
                model,
                trades,
                args.seed,
                max(args.paths),
                tuple(args.grid),
                args.pde_time_steps,
                args.repeats,
            )
        }
        rendered = json.dumps(output, indent=2)
        print(rendered)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        return 0
    if args.full_risk_bump_comparison_only:
        output = {
            "full_risk_set_aad_vs_central_bumps": _full_risk_set_bump_comparison(
                model,
                trades,
                args.seed,
                max(args.paths),
                tuple(args.grid),
                args.pde_time_steps,
            )
        }
        rendered = json.dumps(output, indent=2)
        print(rendered)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        return 0
    if args.spatial_convergence_only:
        output = {
            "netted_pde_spatial_convergence_study": _netted_pde_spatial_convergence_study(
                model, trades, args.seed
            )
        }
        rendered = json.dumps(output, indent=2)
        print(rendered)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        return 0
    curves = _curves()
    times = np.linspace(0.0, 1.0, args.steps + 1)
    grid = tuple(int(v) for v in args.grid)
    if any(v < 5 for v in grid):
        raise ValueError("each PDE grid dimension must be at least 5")

    surface_times = tuple(float(t) for t in times)
    surfaces, aad, surface_build_sec = _build_surfaces(
        model, trades, surface_times, grid, args.pde_time_steps, args.aad
    )
    axes_by_pair = {
        trade.pair: (
            np.linspace(-0.07, 0.07, grid[0]),
            np.linspace(-0.07, 0.07, grid[1]),
            np.linspace(-0.70, 0.70, grid[2]),
        )
        for trade in trades
    }

    results = []
    for n_paths in args.paths:
        sim = _simulate(model, times, n_paths, args.seed)
        full_npv = _full_sim_reprice(model, trades, times, sim, curves)
        surface_npv = _surface_reprice(model, trades, times, sim, surfaces, axes_by_pair)
        full_cva, full_profile = _cva(full_npv, times, curves["USD"])
        surface_cva, surface_profile = _cva(surface_npv, times, curves["USD"])

        def full_pipeline():
            generated = _simulate(model, times, n_paths, args.seed)
            return _full_sim_reprice(model, trades, times, generated, curves)

        def surface_pipeline():
            generated = _simulate(model, times, n_paths, args.seed)
            return _surface_reprice(model, trades, times, generated, surfaces, axes_by_pair)

        full_timing = _bench(full_pipeline, args.repeats, args.warmup)
        surface_eval_timing = _bench(
            lambda: _surface_reprice(model, trades, times, sim, surfaces, axes_by_pair),
            args.repeats,
            args.warmup,
        )
        surface_total_timing = _bench(surface_pipeline, args.repeats, args.warmup)
        direct_reprice_timing = _bench(
            lambda: _full_sim_reprice(model, trades, times, sim, curves),
            args.repeats,
            args.warmup,
        )
        amortized_surface_total = surface_total_timing["mean_sec"] + surface_build_sec
        results.append(
            {
                "n_paths": int(n_paths),
                "n_exposure_dates": int(times.size),
                "n_currencies": 5,
                "n_fx_pairs_and_trades": len(trades),
                "full_sim_and_direct_reprice": full_timing,
                "direct_reprice_only": direct_reprice_timing,
                "full_sim_and_surface_reprice_excluding_setup": surface_total_timing,
                "surface_reprice_only": surface_eval_timing,
                "pde_surface_setup_sec_shared_across_path_counts": surface_build_sec,
                "surface_reprice_plus_one_time_setup_sec": amortized_surface_total,
                "full_sim_cva": full_cva,
                "pde_surface_on_full_sim_paths_cva": surface_cva,
                "cva_abs_diff_diagnostic_only_measure_and_discretization_mismatch": abs(full_cva - surface_cva),
                "epe_max_abs_diff_diagnostic_only": float(np.max(np.abs(full_profile["epe"] - surface_profile["epe"]))),
                "direct_vs_surface_npv_max_abs_diff": float(np.max(np.abs(full_npv - surface_npv))),
            }
        )

    output = {
        "description": "Five-currency FX CVA POC with legacy Python full-simulation benchmark, aligned domestic-measure single-trade validation, and differentiable netted PDE-surface CVA.",
        "currencies": list(sorted(CCY_RATES)),
        "fx_pairs": list(PAIRS),
        "factor_count": model.n_factors,
        "factor_ordering": list(model.factor_ordering()),
        "seed": args.seed,
        "exposure_times": times.tolist(),
        "pde_grid": list(grid),
        "pde_time_steps": args.pde_time_steps,
        "aad_enabled": bool(args.aad),
        "aad_scope": "The aligned netting POC also differentiates through shared domestic-measure paths, PDE surfaces, USD pathwise netting and portfolio CVA.",
        "model_comparison_caveat": "The legacy direct Python hybrid path is still LGM-measure. It is benchmarked for runtime only; aligned validation and netted AAD use a separate domestic-measure simulator matching the PDE generator.",
        "surface_setup_sec": surface_build_sec,
        "pde_aad_npv_sensitivities": aad,
        "results": results,
    }
    if args.aad:
        alignment_paths = min(max(args.paths), 50000)
        output["aligned_single_trade_pde_vs_mc"] = _aligned_single_trade_validation(
            model,
            trades[0],
            times,
            grid=(25, 25, 49),
            pde_time_steps=100,
            n_paths=alignment_paths,
            seed=args.seed,
        )
        portfolio_times = tuple(float(t) for t in np.linspace(0.0, 1.0, 5))
        portfolio_paths = min(max(args.paths), 2000)
        portfolio_aad_started = perf_counter()
        portfolio_aad = _netted_portfolio_surface_aad(
            model,
            trades,
            portfolio_times,
            portfolio_paths,
            args.seed,
            grid=(7, 7, 13),
            pde_time_steps=20,
        )
        portfolio_aad["runtime_sec"] = perf_counter() - portfolio_aad_started
        hazard_bump = 1.0e-5
        epe = np.asarray(portfolio_aad["epe"], dtype=float)

        def _portfolio_cva_for_hazard(hazard):
            survival = np.exp(-hazard * np.asarray(portfolio_times))
            discount = np.exp(-CCY_RATES["USD"] * np.asarray(portfolio_times))
            increments = survival[:-1] - survival[1:]
            return float(
                (1.0 - 0.4)
                * np.sum(epe[1:] * discount[1:] * increments)
            )

        hazard_fd = (
            _portfolio_cva_for_hazard(0.015 + hazard_bump)
            - _portfolio_cva_for_hazard(0.015 - hazard_bump)
        ) / (2.0 * hazard_bump)
        portfolio_aad["counterparty_hazard_fd_check"] = {
            "aad": portfolio_aad["sensitivities"]["counterparty_hazard"],
            "common_path_central_difference": hazard_fd,
            "absolute_difference": abs(
                portfolio_aad["sensitivities"]["counterparty_hazard"] - hazard_fd
            ),
        }
        portfolio_aad["dynamics_risk_bump_validation"] = _netted_aad_bump_validation(
            model, trades, portfolio_times, portfolio_paths, args.seed, portfolio_aad
        )
        for check in portfolio_aad["dynamics_risk_bump_validation"]["risks_checked"].values():
            check["aad_speedup_vs_two_bump_scenarios"] = (
                check["two_bump_scenarios_sec"] / portfolio_aad["runtime_sec"]
            )
        portfolio_aad.pop("_pathwise_cva")
        output["netted_five_currency_portfolio_aad"] = portfolio_aad
        output["netted_aad_convergence_study"] = _netted_aad_convergence_study(
            model, trades, args.seed
        )
    rendered = json.dumps(output, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
