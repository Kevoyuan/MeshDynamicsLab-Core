"""Frozen v0.6 H1 candidate entry point.

Selected from the paired cold-subprocess DEV evaluation in H1 (see docs/v06_h1_report.md and
artifacts/multilevel_solver_v06/h1_experiment_ledger.json). Configuration is frozen here as an
immutable dict; the solver reads no case IDs, tiers, seeds, or reference data.
"""

from __future__ import annotations

from typing import Any, Dict

from ..general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from .mechanisms import DEFAULT_CONFIG, V06_VERSION, _solve_v06_impl

FROZEN_V06_CANDIDATE_NAME = "v06_frozen_candidate"

FROZEN_V06_CONFIG: Dict[str, Any] = {
    "smoother": "cheb",
    "radius": 2,
    "refresh_policy": "adaptive",
    "regime_selector": True,
    "mf_selector": True,
    "deformed_rbm": True,
    # Deviation from the H0 smoothed-aggregation spec, adopted on evidence: a 3-repeat
    # interleaved cold-subprocess A/B on the 20k/50k cases (h1_ab_p_smoothing.json) measured
    # unsmoothed P0 at -6.1%/-6.9%/-14.7% solver time with non-overlapping trial ranges.
    "prolongator_smoothing": False,
    "drift_threshold": 0.15,
    "krylov": "guarded",
    "max_krylov": 120,
    "coarse_max_dofs": 2800,
    "cost_c2": 8.0,
    "cost_c3": 4.0,
    "cost_ref": 1.0,
    "rho_iters_cold": 15,
    "rho_iters_warm": 8,
    "rho_safety": 1.08,
    "direct_fill_factor": 6.0,
    "cost_spmv_ns_per_nnz": 0.75,
    "cost_mf_us_per_tet": 0.29,
    "cost_asm_us_per_tet": 2.0,
    "mf_mv_per_cycle": 4,
    "drift_iter_tolerance": 1.25,
    "schwarz_block_nodes": 48,
    "ilu_drop_tol": 5.0e-3,
    "ilu_fill_factor": 5.0,
    # Mechanism C is gated OFF in the frozen H1 candidate (see docs/v06_h1_report.md).
    "coarse_nl": False,
    "coarse_nl_max_steps": 2,
    "coarse_nl_max_backtrack": 4,
    "coarse_nl_min_reduction": 0.15,
}


def solve_v06_candidate(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Frozen v0.6 H1 candidate solver entry point for root independent evaluation."""
    return _solve_v06_impl(
        problem, settings, method_name=FROZEN_V06_CANDIDATE_NAME, config=dict(FROZEN_V06_CONFIG)
    )
