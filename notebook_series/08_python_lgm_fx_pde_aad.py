# Auto-generated from the notebook source in build_series.py
# Execute with: python3 <this_file>

# %% cell 0
"""
# 08. Python LGM FX PDE and AAD

This notebook follows one uncollateralized FX forward through the Python three-factor PDE: two one-factor
Gaussian interest-rate states and one log-FX state. PyTorch differentiates the discrete PDE solve to produce
CVA sensitivities. We compare selected derivatives with central bumps of the same PDE inputs.

The checked-in ORE fixture supplies calibrated model inputs and reference NPV/CVA reports. This notebook
runs the Python PDE only; it does not start ORE or require ORE-SWIG. The example demonstrates the current
supported scope, not full ORE CAM or production model equivalence.
"""

# %% cell 1
from pathlib import Path
from dataclasses import replace
import sys
import time

def find_runner_root(start: Path) -> Path:
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "src" / "pythonore").is_dir():
            return candidate
    raise RuntimeError("Run this notebook from the PythonOreRunner checkout.")

REPO_ROOT = find_runner_root(Path.cwd())
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

try:
    from IPython import get_ipython
    IN_NOTEBOOK = get_ipython() is not None
    from IPython.display import display
except ImportError:
    IN_NOTEBOOK = False
    display = print

from pythonore.compute.lgm_fx_pde import price_lgm_fx_forward_pde_aad
from pythonore.compute.lgm_fx_pde_ore import load_lgm_fx_pde_ore_case

print("Python runner:", REPO_ROOT)
print("PyTorch:", torch.__version__)

# %% cell 2
"""
## Load the single-trade case

The fixture contains a GBP/USD forward with USD as the domestic currency. Its calibrated Hagan alpha
schedules and market curves are mapped into the PDE configuration. The default grid is intentionally
moderate so the full AAD solve and bump checks remain practical in a notebook.
"""

# %% cell 3
CASE_DIR = REPO_ROOT / "tests" / "fixtures" / "lgm_fx_pde_ore"
config, ore_reference = load_lgm_fx_pde_ore_case(CASE_DIR)

setup = pd.DataFrame([
    {"input": "FX pair", "value": config.pair},
    {"input": "Spot / strike", "value": f"{config.spot:.6f} / {config.strike:.6f}"},
    {"input": "Position notional", "value": f"{config.notional_base:,.0f} {config.pair.split('/')[0]}"},
    {"input": "Maturity", "value": f"{config.maturity:.6f} years"},
    {"input": "PDE state grid", "value": f"{config.grid_domestic} x {config.grid_foreign} x {config.grid_fx}"},
    {"input": "Base time steps", "value": config.time_steps},
    {"input": "Volatility convention", "value": ore_reference["lgm_volatility_types"]},
    {"input": "Mean-reversion convention", "value": ore_reference["lgm_reversion_types"]},
    {"input": "Reference case", "value": Path(ore_reference["case_dir"]).name},
])
display(setup)

# %% cell 4
"""
## Price and differentiate

`price_lgm_fx_forward_pde_aad` returns NPV, XVA, an exposure profile, and AAD sensitivities in one solve.
The gradients below are derivatives per unit input. For example, an alpha derivative is per 1.0 change in
the volatility parameter; it is not a one-basis-point P&L until multiplied by the chosen alpha shock.
"""

# %% cell 5
aad_started = time.perf_counter()
aad_result = price_lgm_fx_forward_pde_aad(config)
aad_seconds = time.perf_counter() - aad_started

valuation = pd.DataFrame([
    {"metric": "NPV", "Python PDE": aad_result["NPV"], "Saved ORE report": ore_reference["ore_npv"]},
    {"metric": "CVA", "Python PDE": aad_result["CVA"], "Saved ORE report": ore_reference["ore_cva"]},
])
valuation["Python minus ORE"] = valuation["Python PDE"] - valuation["Saved ORE report"]
display(valuation.round(4))

print(
    f"AAD solve: {aad_seconds:.2f}s | explicit stability number: "
    f"{aad_result['explicit_stability_number']:.4f} "
    f"(limit {aad_result['explicit_stability_limit']:.2f})"
)

# %% cell 6
"""
## Exposure profile

The PDE integrates the forward state distribution over the backward value surface and reports unconditional
domestic-currency EPE and ENE. This fixture has rounded ORE exposure reports but no raw path cube or
scenario-numeraire file, so its exposure comparison is unavailable. Even when raw path data exist,
multiplying by the simulated numeraire restores currency units but leaves the ORE expectation under
its configured `LGM` measure. The PDE profile uses the domestic bank-account measure, so we only show
the PDE profile until ORE uses `BA` or a measure conversion is validated.
"""

# %% cell 7
profile = pd.DataFrame(aad_result["exposure_profile"])
profile["date"] = ore_reference["ore_dates"][: len(profile)]
profile = profile[["date", "time", "EPE", "ENE"]]
display(profile.round(2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(profile["date"], profile["EPE"], marker="o", color="#1d4ed8")
axes[0].set_title("Expected positive exposure")
axes[0].set_ylabel(f"{config.pair.split('/')[1]} currency")
axes[1].plot(profile["date"], profile["ENE"], marker="o", color="#d97706")
axes[1].set_title("Expected negative exposure")
for ax in axes:
    ax.tick_params(axis="x", rotation=35)
    ax.grid(alpha=0.25)
plt.tight_layout()
if IN_NOTEBOOK:
    from io import BytesIO
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=140, bbox_inches="tight")
    from IPython.display import Image
    display(Image(data=image_buffer.getvalue()))
plt.close(fig)

# %% cell 8
"""
## Check AAD against central bumps

We check the first domestic Hagan-alpha bucket and first FX-volatility bucket. Each central bump changes
one model input, reruns the same deterministic PDE twice, and divides the CVA difference by twice the bump.
Agreement validates differentiation through this discrete scheme; it does not establish grid convergence.
"""

# %% cell 9
bump_specs = [
    ("Domestic Hagan alpha, bucket 0", "alpha_domestic_values", 0, 1.0e-4),
    ("FX volatility, bucket 0", "fx_vol_values", 0, 1.0e-4),
]

def central_bump_cva(attribute: str, index: int, bump: float) -> tuple[float, float]:
    values = list(getattr(config, attribute))
    bumped_results = []
    started = time.perf_counter()
    for direction in (1.0, -1.0):
        changed = values.copy()
        changed[index] += direction * bump
        bumped_config = replace(config, **{attribute: tuple(changed)})
        bumped_results.append(
            price_lgm_fx_forward_pde_aad(bumped_config, calculate_aad=False)["CVA"]
        )
    elapsed = time.perf_counter() - started
    return (bumped_results[0] - bumped_results[1]) / (2.0 * bump), elapsed

check_rows = []
bump_elapsed = 0.0
for label, attribute, index, bump in bump_specs:
    aad_value = aad_result["AAD"]["CVA"][attribute][index]
    bump_value, elapsed = central_bump_cva(attribute, index, bump)
    bump_elapsed += elapsed
    check_rows.append({
        "input": label,
        "bump_size": bump,
        "AAD dCVA/dinput": aad_value,
        "central bump": bump_value,
        "absolute error": abs(aad_value - bump_value),
        "relative error": abs(aad_value - bump_value) / max(abs(bump_value), 1.0),
    })

checks = pd.DataFrame(check_rows)
display(checks.round(8))
assert checks["relative error"].max() < 1.0e-4
print("Selected AAD checks agree with central bumps within 0.01%.")

# %% cell 10
"""
## Timing and what it means

The AAD solve returns sensitivities for all inputs in one reverse-mode pass. The bump estimate below uses
the measured time per no-AAD revaluation and projects two valuations for each active CVA risk node. That is
an extrapolation, not a full central-bump run; it excludes possible batching and setup effects.
"""

# %% cell 11
cva_sensitivities = aad_result["AAD"]["CVA"]
active_nodes = sum(
    abs(float(value)) > 1.0e-12
    for values in cva_sensitivities.values()
    for value in (values if isinstance(values, list) else [values])
)
revaluation_seconds = bump_elapsed / (2 * len(bump_specs))
projected_bump_seconds = 2 * active_nodes * revaluation_seconds
timing = pd.DataFrame([
    {"measurement": "One AAD solve (all reported sensitivities)", "seconds": aad_seconds, "status": "measured"},
    {"measurement": "Four selected central revaluations", "seconds": bump_elapsed, "status": "measured"},
    {"measurement": f"Central bumps for {active_nodes} active CVA nodes", "seconds": projected_bump_seconds, "status": "linear estimate"},
])
display(timing.round(2))
print(f"Projected all-active-node bump / AAD ratio: {projected_bump_seconds / aad_seconds:.1f}x")

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.scatter(checks["AAD dCVA/dinput"], checks["central bump"], s=75, color="#2563eb")
low = min(checks["AAD dCVA/dinput"].min(), checks["central bump"].min())
high = max(checks["AAD dCVA/dinput"].max(), checks["central bump"].max())
ax.plot([low, high], [low, high], linestyle="--", color="#64748b")
for _, row in checks.iterrows():
    ax.annotate(
        row["input"],
        (row["AAD dCVA/dinput"], row["central bump"]),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=8,
    )
ax.set_xlabel("PyTorch AAD derivative")
ax.set_ylabel("Central-bump derivative")
ax.set_title("CVA sensitivity check")
ax.grid(alpha=0.25)
plt.tight_layout()
if IN_NOTEBOOK:
    from io import BytesIO
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=140, bbox_inches="tight")
    from IPython.display import Image
    display(Image(data=image_buffer.getvalue()))
plt.close(fig)

# %% cell 12
"""
## Scope and next checks

This implementation covers one uncollateralized FX forward with two one-factor Gaussian rate models, one FX
factor, static correlations, deterministic curves, discrete credit/funding curves, and zero MPOR. It uses a
three-dimensional finite-difference grid and explicit time stepping. Before relying on a Greek, check both
the AAD-versus-bump agreement shown here and the sensitivity to grid and time-step refinement. The speed
projection is specific to this grid and machine.
"""
