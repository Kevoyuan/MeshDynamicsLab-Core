"""v0.7 P0 adaptive candidate: exact delegation to frozen v0.5 / v0.6 entries.

Zero solver re-implementation. The direct branch calls the frozen v0.5 entry point
solve_g1_candidate untouched; the multilevel branch calls the frozen v0.6 engine
_solve_v06_impl with the frozen FROZEN_V06_CONFIG and only the internal regime selector
disabled, so v0.6 can never divert to its re-implemented direct clone.

All routing time (feature extraction included) is charged to the returned wall time.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from ..general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from ..general_mesh_research.g1_candidate import solve_g1_candidate
from ..multilevel_research.candidate import FROZEN_V06_CONFIG
from ..multilevel_research.mechanisms import _solve_v06_impl
from .features import HARD_NO_FINE_DIRECT_DOFS
from .selector import (
    DEFAULT_POLICY,
    POLICY_ALG,
    POLICY_ALG_PROBE,
    POLICY_RULE,
    ROUTE_V05_DIRECT,
    ROUTE_V06_MULTILEVEL,
    RouteDecision,
    select_route,
)

V07_P0_ALG_METHOD = "v07_p0_alg_cost"
V07_P0_RULE_METHOD = "v07_p0_rule"
V07_P0_PROBE_METHOD = "v07_p0_coarse_probe"
V07_MULTILEVEL_DELEGATE_NAME = "v07_p0_v06_multilevel_delegate"
FROZEN_V05_ENTRY = "meshdynamics.general_mesh_research.g1_candidate:solve_g1_candidate"
FROZEN_V06_ENTRY = "meshdynamics.multilevel_research.candidate:solve_v06_candidate"

# Frozen v0.6 configuration with ONLY the internal regime selector disabled.
V07_MULTILEVEL_CONFIG: Dict[str, Any] = {**FROZEN_V06_CONFIG, "regime_selector": False}


def _needs_fallback(out: SolverOutput) -> bool:
    return (not bool(out.reported_converged)) or out.u_m is None or out.failure_reason is not None


def _attempt_summary(out: SolverOutput) -> Dict[str, Any]:
    return {
        "reported_converged": bool(out.reported_converged),
        "failure_reason": out.failure_reason,
        "timed_out": bool(out.timed_out),
        "memory_exceeded": bool(out.memory_exceeded),
        "total_wall_ms": float(out.total_wall_ms),
        "total_iters": int(out.total_iters),
    }


def _delegate(route: str, problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    if route == ROUTE_V05_DIRECT:
        return solve_g1_candidate(problem, settings)
    if route == ROUTE_V06_MULTILEVEL:
        return _solve_v06_impl(
            problem,
            settings,
            method_name=V07_MULTILEVEL_DELEGATE_NAME,
            config=dict(V07_MULTILEVEL_CONFIG),
        )
    raise ValueError(f"Unknown route: {route}")


def solve_adaptive_with_policy(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    policy: str = DEFAULT_POLICY,
    force_route: Optional[str] = None,
    method_name: str = V07_P0_ALG_METHOD,
) -> SolverOutput:
    """Route once, delegate exactly, charge all routing/fallback time to the returned wall time."""
    t_start = time.perf_counter()
    decision: RouteDecision = select_route(problem, settings, policy=policy, force_route=force_route)
    selector_ms = float(decision.selector_ms)

    out = _delegate(decision.route, problem, settings)
    combined_delegated_ms = float(out.total_wall_ms)
    runtime_fallback = False
    first_attempt: Optional[Dict[str, Any]] = None

    # Single fail-closed retry on the frozen v0.5 entry, only when it is provably safe.
    if (
        decision.route == ROUTE_V06_MULTILEVEL
        and _needs_fallback(out)
        and decision.n_free_dofs < HARD_NO_FINE_DIRECT_DOFS
        and decision.direct_memory_certified
        and not bool(out.timed_out)
        and not bool(out.memory_exceeded)
    ):
        elapsed_s = time.perf_counter() - t_start
        if elapsed_s < 0.5 * float(settings.timeout_s):
            first_attempt = _attempt_summary(out)
            out = _delegate(ROUTE_V05_DIRECT, problem, settings)
            combined_delegated_ms += float(out.total_wall_ms)
            runtime_fallback = True

    measured_ms = (time.perf_counter() - t_start) * 1000.0
    # Conservative charge: never report less than the sum of the delegated attempts.
    total_ms = max(measured_ms, combined_delegated_ms)

    extra: Dict[str, Any] = dict(out.extra_meta or {})
    extra["route_decision"] = decision.to_dict()
    extra["delegated_method"] = out.method
    extra["delegated_route"] = decision.route
    extra["selector_ms"] = selector_ms
    extra["candidate_wall_ms"] = total_ms
    extra["candidate_measured_wall_ms"] = measured_ms
    extra["combined_delegated_wall_ms"] = combined_delegated_ms
    extra["runtime_fallback"] = runtime_fallback
    if first_attempt is not None:
        extra["first_attempt"] = first_attempt

    out.method = method_name
    out.extra_meta = extra
    out.setup_ms = float(out.setup_ms) + selector_ms
    out.total_wall_ms = total_ms

    # Enforce the declared wall-clock cap on the candidate's own measurement.
    if total_ms > float(settings.timeout_s) * 1000.0 and not bool(out.timed_out):
        out.timed_out = True
        out.reported_converged = False
        reason = f"candidate_timeout_exceeded:{total_ms:.1f}ms"
        out.failure_reason = reason if not out.failure_reason else f"{out.failure_reason};{reason}"
    return out


def solve_adaptive_candidate(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """v0.7 P0 candidate entry point (primary alg_cost_v1 policy)."""
    return solve_adaptive_with_policy(
        problem, settings, policy=POLICY_ALG, method_name=V07_P0_ALG_METHOD
    )


def solve_v07_p0_alg_cost(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    return solve_adaptive_with_policy(
        problem, settings, policy=POLICY_ALG, method_name=V07_P0_ALG_METHOD
    )


def solve_v07_p0_rule(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    return solve_adaptive_with_policy(
        problem, settings, policy=POLICY_RULE, method_name=V07_P0_RULE_METHOD
    )


def solve_v07_p0_coarse_probe(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    return solve_adaptive_with_policy(
        problem, settings, policy=POLICY_ALG_PROBE, method_name=V07_P0_PROBE_METHOD
    )
