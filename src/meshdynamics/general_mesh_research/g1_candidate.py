"""Frozen v0.5 G1 winning general-mesh solver candidate.

Exposes:
    solve_g1_candidate(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput

Freezes Mechanism 1 (g1_reordered_adaptive_lbfgs) selected from the paired cold-subprocess
dev evaluation across 3 qualitatively distinct numerical mechanisms and targeted ablations:
- Direct-in-permuted-order CSC assembly via node-level Reverse Cuthill-McKee (RCM) permutation
  with pre-concatenated int32 scatter slots and deformation-state (F^{-T}, c1) reuse.
- Below DIRECT_LU_MAX_DOFS (24,000): threshold-pivoted COLAMD direct factorization
  (diag_pivot_thresh=0.01, automatic fallback to 1.0) + cross-step L-BFGS curvature carryover
  (m=16) with continuation-predictor secant injection + online cost-amortized 2-step
  geometric-mean factor refresh.
- At or above DIRECT_LU_MAX_DOFS (24,000): sparse-memory RCM-ordered spilu(NATURAL,
  drop_tol=5e-4, fill_factor=15.0) + Eisenstat-Walker Choice-2 GMRES + cost-amortized
  adaptive ILU refresh (strictly ZERO direct splu fallback above 24,000 DOFs).

Pure physical inputs only (ExplicitMeshProblem); zero case_id/seed/reference access;
zero tolerance weakening; cold-per-call state; deterministic.
"""

from __future__ import annotations

from typing import Any, Dict

from .contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from .g1_mechanisms import (
    DIRECT_LU_MAX_DOFS,
    G1_VERSION,
    _solve_reordered_adaptive_lbfgs_impl,
)

FROZEN_G1_CANDIDATE_NAME = "g1_frozen_candidate"

FROZEN_G1_CONFIG: Dict[str, Any] = {
    "g1_version": G1_VERSION,
    "mechanism": "reordered_adaptive_lbfgs",
    "ordering": "rcm",
    "permc_spec": "COLAMD",
    "diag_pivot_thresh": 0.01,
    "carry_cross_step": True,
    "lbfgs_history_m": 16,
    "use_cost_adaptive_refresh": True,
    "cost_weight": 1.0,
    "krylov_dof_threshold": DIRECT_LU_MAX_DOFS,
    "ilu_drop_tol": 5.0e-4,
    "ilu_fill_factor": 15.0,
    "ilu_permc_spec": "NATURAL",
    "ilu_refresh_cost_ratio": 1.5,
}


def solve_g1_candidate(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Frozen v0.5 G1 candidate solver entry point for root independent holdout evaluation."""
    return _solve_reordered_adaptive_lbfgs_impl(
        problem,
        settings,
        method_name=FROZEN_G1_CANDIDATE_NAME,
        ordering=FROZEN_G1_CONFIG["ordering"],
        permc_spec=FROZEN_G1_CONFIG["permc_spec"],
        diag_pivot_thresh=FROZEN_G1_CONFIG["diag_pivot_thresh"],
        carry_cross_step=FROZEN_G1_CONFIG["carry_cross_step"],
        lbfgs_history_m=FROZEN_G1_CONFIG["lbfgs_history_m"],
        use_cost_adaptive_refresh=FROZEN_G1_CONFIG["use_cost_adaptive_refresh"],
        cost_weight=FROZEN_G1_CONFIG["cost_weight"],
        krylov_dof_threshold=FROZEN_G1_CONFIG["krylov_dof_threshold"],
        ilu_drop_tol=FROZEN_G1_CONFIG["ilu_drop_tol"],
        ilu_fill_factor=FROZEN_G1_CONFIG["ilu_fill_factor"],
        ilu_permc_spec=FROZEN_G1_CONFIG["ilu_permc_spec"],
        ilu_refresh_cost_ratio=FROZEN_G1_CONFIG["ilu_refresh_cost_ratio"],
    )
