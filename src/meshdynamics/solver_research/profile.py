"""Bottleneck profiler and Amdahl upper bound calculator for v0.4 M0."""

from __future__ import annotations

from typing import Any, Dict, List


def compute_bottleneck_profile(benchmark: Dict[str, Any], method_name: str) -> Dict[str, Any]:
    """Decompose setup, tangent assembly, linear solve, and residual/line-search share per tier."""
    ms = benchmark["methods"][method_name]
    tier_profiles: Dict[str, Any] = {}
    for tier, td in ms["by_tier"].items():
        setup = float(td["mean_setup_ms"])
        asm = float(td["mean_assembly_ms"])
        lin = float(td["mean_linear_solve_ms"])
        res_ls = float(td["mean_residual_ls_ms"])
        total = max(setup + asm + lin + res_ls, 1e-9)

        shares = {
            "setup": setup / total,
            "assembly": asm / total,
            "linear_solve": lin / total,
            "residual_ls": res_ls / total,
        }
        dom_stage = max(shares.items(), key=lambda x: x[1])[0]
        # Amdahl theoretical upper bound if the dominant stage alone were reduced to 0 ms
        amdahl_max_speedup = 1.0 / max(1.0 - shares[dom_stage], 1e-6)
        tier_profiles[tier] = {
            "n_cases": int(td["n_cases"]),
            "mean_iters": float(td["mean_iters"]),
            "components_ms": {
                "setup": setup,
                "assembly": asm,
                "linear_solve": lin,
                "residual_ls": res_ls,
                "sum_ms": total,
            },
            "shares": shares,
            "dominant_stage": dom_stage,
            "amdahl_upper_bound_if_dominant_eliminated": float(amdahl_max_speedup),
            "amdahl_upper_bound_if_linear_solve_eliminated": float(1.0 / max(1.0 - shares["linear_solve"], 1e-6)),
            "amdahl_upper_bound_if_assembly_eliminated": float(1.0 / max(1.0 - shares["assembly"], 1e-6)),
        }

    return {
        "method": method_name,
        "by_tier": tier_profiles,
    }
