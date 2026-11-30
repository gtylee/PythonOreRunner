# Auto-generated from the notebook source in build_series.py
# Execute with: python3 <this_file>

# %% cell 0
"""
# 07. Python AAD vs bump-and-revalue

This notebook compares first-order curve risk from the Python PyTorch AAD kernel with central bump-and-revalue
using the Python NumPy LGM pricer. Both methods use the same vanilla-swap portfolio, curve nodes, model,
exposure dates, and common random numbers. No ORE-SWIG valuation or ORE execution is involved.

The benchmark uses 51 discount-curve nodes and 51 forward-curve nodes to show how revaluation cost scales
with the number of risk buckets.

It reports NPV and CVA node DV01s, numerical differences, and elapsed time. The AAD kernel currently covers
domestic vanilla-swap portfolios for NPV and CVA. Other Python-supported products use the existing quote-bump
fallback exposed by `run_case_sensitivities(method="auto")`.
"""

# %% cell 1
from pathlib import Path
import sys

def find_runner_root(start: Path) -> Path:
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "src" / "pythonore").is_dir():
            return candidate
    raise RuntimeError("Run this notebook from the PythonOreRunner checkout.")

REPO_ROOT = find_runner_root(Path.cwd())
sys.path.insert(0, str(REPO_ROOT / "src"))

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

try:
    from IPython import get_ipython
    from IPython.display import Image, display
    IN_NOTEBOOK = get_ipython() is not None
except ImportError:
    display = print
    Image = None
    IN_NOTEBOOK = False

print("Python runner:", REPO_ROOT)
print("PyTorch:", torch.__version__)

# %% cell 2
"""
## Shared valuation setup

The portfolio contains two offsetting swaps in one netting set. Netting happens before the positive-exposure
CVA calculation. The central bump revaluations reuse one simulated path set, so the comparison isolates the
curve derivative rather than Monte Carlo noise.
"""

# %% cell 3
from pythonore.compute.lgm import LGM1F, LGMParams, simulate_lgm_measure
from pythonore.compute.lgm_torch_sensitivity import SwapRiskTrade, portfolio_curve_dv01_torch
from pythonore.compute.lgm_torch_xva import TorchDiscountCurve
from pythonore.compute.irs_xva_utils import (
    build_discount_curve_from_discount_pairs,
    compute_realized_float_coupons,
    deflate_lgm_npv_paths,
    swap_npv_from_ore_legs_dual_curve,
)

model = LGM1F(LGMParams(
    alpha_times=(), alpha_values=(0.015,),
    kappa_times=(), kappa_values=(0.02,),
))
pay = np.array([0.20, 0.70, 1.20])
long_legs = {
    "fixed_pay_time": pay,
    "fixed_amount": np.full(3, -13_000.0),
    "float_pay_time": pay,
    "float_start_time": pay - 0.5,
    "float_end_time": pay,
    "float_fixing_time": np.array([-0.32, 0.18, 0.68]),
    "float_accrual": np.full(3, 0.5),
    "float_index_accrual": np.full(3, 0.51),
    "float_coupon": np.array([0.022, 0.023, 0.024]),
    "float_spread": np.full(3, 0.001),
    "float_sign": np.ones(3),
    "float_notional": np.full(3, 1_000_000.0),
}
short_legs = dict(
    long_legs,
    fixed_amount=-0.60 * long_legs["fixed_amount"],
    float_sign=-long_legs["float_sign"],
    float_notional=0.60 * long_legs["float_notional"],
)
trades = [
    SwapRiskTrade(long_legs, "EUR6M", "NS_A"),
    SwapRiskTrade(short_legs, "EUR6M", "NS_A"),
]

disc_times = np.linspace(0.0, 1.2, 51)
disc_dfs = np.exp(-0.020 * disc_times)
fwd_times = np.linspace(0.0, 1.2, 51)
fwd_dfs = np.exp(-0.028 * fwd_times)
curves = {
    "EUR-OIS": TorchDiscountCurve(disc_times, disc_dfs),
    "EUR6M": TorchDiscountCurve(fwd_times, fwd_dfs),
}
exposure_times = np.array([0.0, 0.29, 0.54, 0.72, 0.96, 1.20])
sim_times = np.unique(np.concatenate((exposure_times, long_legs["float_fixing_time"][1:])))
n_paths = 1000
path_batch_size = 256
seed = 91
bump_size = 1.0e-5  # continuous zero-rate shift; DV01 output is per +1 bp
survival = np.exp(-0.02 * exposure_times)
recovery = 0.40
numpy_simulation_started = time.perf_counter()
states = simulate_lgm_measure(
    model, sim_times, n_paths, rng=np.random.default_rng(seed)
)
numpy_simulation_elapsed = time.perf_counter() - numpy_simulation_started
print(
    f"Portfolio: {len(trades)} swaps, 1 netting set | paths={n_paths} "
    f"| path batch={path_batch_size} | nodes={disc_times.size}+{fwd_times.size} "
    f"| seed={seed}"
)

# %% cell 4
def numpy_value(metric: str, curve_data: dict[str, tuple[np.ndarray, np.ndarray]]) -> float:
    discount, forward = {
        name: build_discount_curve_from_discount_pairs(list(zip(nodes, dfs)))
        for name, (nodes, dfs) in curve_data.items()
    }.values()
    if metric == "NPV":
        return float(sum(
            swap_npv_from_ore_legs_dual_curve(
                model, discount, forward, legs, 0.0, np.zeros(1)
            )[0]
            for legs in (long_legs, short_legs)
        ))

    leg_rows = []
    for legs in (long_legs, short_legs):
        coupons = compute_realized_float_coupons(
            model, discount, forward, legs, sim_times, states
        )
        known = legs["float_fixing_time"] <= 0.0
        coupons[known] = legs["float_coupon"][known, None]
        leg_rows.append(coupons)

    exposure_states = states[np.searchsorted(sim_times, exposure_times)]
    portfolio_npv = np.zeros((exposure_times.size, n_paths))
    for legs, coupons in zip((long_legs, short_legs), leg_rows):
        portfolio_npv += np.stack([
            swap_npv_from_ore_legs_dual_curve(
                model, discount, forward, legs, float(t), x, coupons
            )
            for t, x in zip(exposure_times, exposure_states)
        ])
    deflated = deflate_lgm_npv_paths(
        model, discount, exposure_times, exposure_states, portfolio_npv
    )
    default_weights = (1.0 - recovery) * (survival[:-1] - survival[1:])
    return float(np.sum(
        default_weights * np.maximum(deflated[1:], 0.0).mean(axis=1)
    ))


base_curve_data = {
    "EUR-OIS": (disc_times, disc_dfs),
    "EUR6M": (fwd_times, fwd_dfs),
}

def bump_revalue(metric: str, curve_name: str, node_index: int) -> float:
    nodes, dfs = base_curve_data[curve_name]
    node_shock = np.zeros_like(nodes)
    node_shock[node_index] = 1.0
    changes = []
    for direction in (1.0, -1.0):
        bumped_dfs = dfs * np.exp(
            -nodes * direction * bump_size * node_shock
        )
        bumped = dict(base_curve_data)
        bumped[curve_name] = (nodes, bumped_dfs)
        changes.append(numpy_value(metric, bumped))
    return 1.0e-4 * (changes[0] - changes[1]) / (2.0 * bump_size)

print("NumPy bump-and-revalue helper ready.")

# %% cell 5
"""
## Compare curve-node DV01s

A positive node shock means the continuously compounded zero rate rises by 1 bp. Both methods report signed
P&L change per +1 bp. The finite-difference calculation uses symmetric ±0.1 bp bumps and common paths.
With 102 curve buckets total, bump-and-revalue runs 204 valuations per metric.
CVA timings include one simulation pass per method; the bump path set is generated once and reused across
all its node revaluations.
"""

# %% cell 6
credit = {"NS_A": (survival, recovery)}
risk_rows = []
timing_rows = []

for metric in ("NPV", "CVA"):
    started = time.perf_counter()
    aad = portfolio_curve_dv01_torch(
        model,
        curves,
        "EUR-OIS",
        trades,
        metric=metric,
        exposure_times=exposure_times if metric == "CVA" else None,
        credit=credit if metric == "CVA" else None,
        n_paths=n_paths,
        seed=seed,
        path_batch_size=path_batch_size,
    )
    aad_elapsed = time.perf_counter() - started

    started = time.perf_counter()
    bump_vectors = {
        "EUR-OIS": np.array([
            bump_revalue(metric, "EUR-OIS", i) for i in range(disc_times.size)
        ]),
        "EUR6M": np.array([
            bump_revalue(metric, "EUR6M", i) for i in range(fwd_times.size)
        ]),
    }
    bump_elapsed = time.perf_counter() - started
    if metric == "CVA":
        bump_elapsed += numpy_simulation_elapsed
    timing_rows.extend([
        {"metric": metric, "method": "PyTorch AAD", "seconds": aad_elapsed},
        {"metric": metric, "method": "Python bump + revalue", "seconds": bump_elapsed},
    ])

    for curve_name, node_times, aad_values in (
        ("EUR-OIS", disc_times, aad.dv01["EUR-OIS"]),
        ("EUR6M", fwd_times, aad.dv01["EUR6M"]),
    ):
        for node_time, aad_value, bump_value in zip(
            node_times, aad_values, bump_vectors[curve_name]
        ):
            risk_rows.append({
                "metric": metric,
                "curve": curve_name,
                "node_time_years": float(node_time),
                "aad_dv01": float(aad_value),
                "bump_dv01": float(bump_value),
                "abs_error": abs(float(aad_value) - float(bump_value)),
            })

risks = pd.DataFrame(risk_rows)
display(risks.round(8))

# %% cell 7
timings = pd.DataFrame(timing_rows)
displays = risks.groupby("metric").agg(
    max_abs_error=("abs_error", "max"),
    mean_abs_error=("abs_error", "mean"),
    aad_dv01_l1=("aad_dv01", lambda x: float(np.abs(x).sum())),
).reset_index()
displays = displays.merge(
    timings.pivot(index="metric", columns="method", values="seconds").reset_index(),
    on="metric",
)
displays["bump_to_aad_speedup"] = (
    displays["Python bump + revalue"] / displays["PyTorch AAD"]
)
display(displays.round(6))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for metric, group in risks.groupby("metric"):
    label = f"{metric} AAD"
    axes[0].scatter(group["aad_dv01"], group["bump_dv01"], label=label, alpha=0.8)
lo = min(risks["aad_dv01"].min(), risks["bump_dv01"].min())
hi = max(risks["aad_dv01"].max(), risks["bump_dv01"].max())
axes[0].plot([lo, hi], [lo, hi], linestyle="--", color="#64748b")
axes[0].set_xlabel("AAD DV01")
axes[0].set_ylabel("Bump-and-revalue DV01")
axes[0].set_title("Node risk agreement")
axes[0].legend()

timing_plot = timings.pivot(index="metric", columns="method", values="seconds")
timing_plot.plot(kind="bar", ax=axes[1], color=["#1d4ed8", "#d97706"])
axes[1].set_ylabel("Seconds (lower is faster)")
axes[1].set_title("End-to-end sensitivity time")
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(frameon=False)
plt.tight_layout()
if IN_NOTEBOOK:
    from io import BytesIO
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=140, bbox_inches="tight")
    display(Image(data=image_buffer.getvalue()))
plt.close(fig)

# %% cell 8
"""
## Read the comparison

Small node-by-node differences are expected from finite-difference truncation; the bump size can be changed to
see that tradeoff. The speed ratio compares one batched reverse-mode pass with two Python revaluations per curve
node. For production quote sensitivities, market quote bumps also include curve recalibration and can answer a
different question from a direct zero-rate node DV01.
"""

