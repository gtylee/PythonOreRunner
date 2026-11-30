from importlib import import_module

_EXPORTS = {
    "LGM1F": ("pythonore.compute.lgm", "LGM1F"),
    "LGMParams": ("pythonore.compute.lgm", "LGMParams"),
    "ORE_PARITY_SEQUENCE_TYPE": ("pythonore.compute.lgm", "ORE_PARITY_SEQUENCE_TYPE"),
    "ORE_SOBOL_SEQUENCE_TYPE": ("pythonore.compute.lgm", "ORE_SOBOL_SEQUENCE_TYPE"),
    "ORE_SOBOL_BROWNIAN_BRIDGE_SEQUENCE_TYPE": ("pythonore.compute.lgm", "ORE_SOBOL_BROWNIAN_BRIDGE_SEQUENCE_TYPE"),
    "OreMersenneTwisterGaussianRng": ("pythonore.compute.lgm", "OreMersenneTwisterGaussianRng"),
    "OreSobolBrownianGeneratorRng": ("pythonore.compute.lgm", "OreSobolBrownianGeneratorRng"),
    "make_ore_gaussian_rng": ("pythonore.compute.lgm", "make_ore_gaussian_rng"),
    "build_ore_process_time_grid": ("pythonore.compute.lgm", "build_ore_process_time_grid"),
    "extend_lgm_paths_with_conditional_bridge": ("pythonore.compute.lgm", "extend_lgm_paths_with_conditional_bridge"),
    "simulate_ba_measure": ("pythonore.compute.lgm", "simulate_ba_measure"),
    "simulate_lgm_measure": ("pythonore.compute.lgm", "simulate_lgm_measure"),
    "RateFutureModelParams": ("pythonore.compute.rate_futures", "RateFutureModelParams"),
    "RateFutureQuote": ("pythonore.compute.rate_futures", "RateFutureQuote"),
    "build_discount_curve_from_zero_rate_pairs": ("pythonore.compute.irs_xva_utils", "build_discount_curve_from_zero_rate_pairs"),
    "build_discount_curve_from_discount_pairs": ("pythonore.compute.irs_xva_utils", "build_discount_curve_from_discount_pairs"),
    "swap_npv_from_ore_legs_dual_curve": ("pythonore.compute.irs_xva_utils", "swap_npv_from_ore_legs_dual_curve"),
    "LgmFxHybrid": ("pythonore.compute.lgm_fx_hybrid", "LgmFxHybrid"),
    "MultiCcyLgmParams": ("pythonore.compute.lgm_fx_hybrid", "MultiCcyLgmParams"),
    "LgmFxPDEConfig": ("pythonore.compute.lgm_fx_pde", "LgmFxPDEConfig"),
    "price_lgm_fx_forward_pde_aad": ("pythonore.compute.lgm_fx_pde", "price_lgm_fx_forward_pde_aad"),
    "load_lgm_fx_pde_ore_case": ("pythonore.compute.lgm_fx_pde_ore", "load_lgm_fx_pde_ore_case"),
    "run_lgm_fx_pde_ore_case": ("pythonore.compute.lgm_fx_pde_ore", "run_lgm_fx_pde_ore_case"),
    "TorchDiscountCurve": ("pythonore.compute.lgm_torch_xva", "TorchDiscountCurve"),
    "SwapCurveRisk": ("pythonore.compute.lgm_torch_sensitivity", "SwapCurveRisk"),
    "SwapRiskTrade": ("pythonore.compute.lgm_torch_sensitivity", "SwapRiskTrade"),
    "PortfolioCurveRisk": ("pythonore.compute.lgm_torch_sensitivity", "PortfolioCurveRisk"),
    "swap_curve_dv01_torch": ("pythonore.compute.lgm_torch_sensitivity", "swap_curve_dv01_torch"),
    "portfolio_curve_dv01_torch": ("pythonore.compute.lgm_torch_sensitivity", "portfolio_curve_dv01_torch"),
    "InflationCurve": ("pythonore.compute.inflation", "InflationCurve"),
    "InflationLgmParams": ("pythonore.compute.inflation", "InflationLgmParams"),
    "JarrowYildirimParams": ("pythonore.compute.inflation", "JarrowYildirimParams"),
    "InflationModelSpec": ("pythonore.compute.inflation", "InflationModelSpec"),
    "parse_inflation_models_from_simulation_xml": ("pythonore.compute.inflation", "parse_inflation_models_from_simulation_xml"),
    "load_inflation_curve_from_market_data": ("pythonore.compute.inflation", "load_inflation_curve_from_market_data"),
    "load_zero_inflation_surface_quote": ("pythonore.compute.inflation", "load_zero_inflation_surface_quote"),
    "price_zero_coupon_cpi_swap": ("pythonore.compute.inflation", "price_zero_coupon_cpi_swap"),
    "price_yoy_swap": ("pythonore.compute.inflation", "price_yoy_swap"),
    "price_inflation_capfloor": ("pythonore.compute.inflation", "price_inflation_capfloor"),
    "simulate_inflation_index_paths": ("pythonore.compute.inflation", "simulate_inflation_index_paths"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
