"""v0.8 engineering preview: the v0.7 P1 exact kernels via per-solve explicit injection.

The qualified v0.7 research entry (`p1_candidate.solve_v07_p1_kernels`) installs its two exact
kernels by temporarily replacing module/class attributes around one solve. That file is kept
byte-identical at tag `v0.7-verified` and is NOT modified here.

This module reaches the same two kernels through explicit per-solve injection points on the
frozen v0.6 engine instead of a runtime global patch:

1. `cache_factory` builds an instance-local `ReorderedMeshCache` subclass whose
   `assemble_tangent_from_state` calls `kernels.FusedAssembler` (same scatter, same CSC);
2. `diag_inverse` is a plain callable `(cache, state, mu, lam) -> inv_blks` that uses the CSC
   diagonal-block gather ONLY when the tangent assembled for that very same state object is
   available (identity check), and otherwise calls the frozen element-loop implementation.

Nothing global is mutated at any point: no module attribute, no class attribute, no thread-local
or process-wide state. Two solves running in the same process therefore cannot observe each
other. Routing, the single fail-closed retry, timing accounting and the no-fine-direct-LU guard
are identical to the v0.7 P0/P1 entries; equations and tolerances are unchanged.

Numerical parity with `p1_candidate` is asserted in tests. This path has NOT been benchmarked;
no performance or thread-safety claim is made for it.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from ..general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from ..general_mesh_research.g1_cache import ReorderedMeshCache
from ..general_mesh_research.g1_candidate import solve_g1_candidate
from ..multilevel_research import smoothers as _S
from ..multilevel_research.mechanisms import _solve_v06_impl
from .candidate import (
    V07_MULTILEVEL_CONFIG,
    V07_MULTILEVEL_DELEGATE_NAME,
    _attempt_summary,
    _needs_fallback,
)
from .features import HARD_NO_FINE_DIRECT_DOFS
from .kernels import FusedAssembler, csc_block_jacobi_inv, csc_diag_block_slots
from .selector import (
    POLICY_ALG,
    ROUTE_V05_DIRECT,
    ROUTE_V06_MULTILEVEL,
    RouteDecision,
    select_route,
)

V08_P1_INJECTED_METHOD = "v08_p1_injected"
V08_P1_INJECTED_SPEC = "meshdynamics.adaptive_solver_research.p1_injected:solve_v08_p1_injected"

# Frozen element-loop fallback, captured once at import so this path never depends on the
# current value of the module attribute (the historical p1_candidate patch may be active in
# another thread of the same process).
_FROZEN_DIAG_INVERSE = _S.fast_block_jacobi_inv


def fused_cache_factory(problem: ExplicitMeshProblem) -> ReorderedMeshCache:
    """Build an instance-local cache subclass whose tangent assembly uses FusedAssembler.

    The subclass is created per call, so no class object is shared between solves and no
    attribute of `ReorderedMeshCache` is ever replaced.
    """

    class _InjectedCache(ReorderedMeshCache):
        def assemble_tangent_from_state(self, state_tuple: Any, mu: float, lam: float):
            asm = self.__dict__.get("_injected_fused_asm")
            if asm is None:
                asm = FusedAssembler(self)
                self._injected_fused_asm = asm
            k, ok = asm.assemble(state_tuple, mu, lam)
            self._injected_counts["fused_assemble_tangent"] += 1
            self._injected_last_state = state_tuple
            self._injected_last_k = k
            return k, ok

    cache = _InjectedCache(problem, ordering="rcm", build_csc_scatter=True)
    cache._injected_counts = {"fused_assemble_tangent": 0, "csc_diag_block_gather": 0,
                              "element_loop_diag_fallback": 0}
    return cache


def injected_diag_inverse(cache: Any, state: Any, mu: float, lam: float) -> Any:
    """CSC diagonal-block gather when the tangent belongs to this exact state; else frozen loop."""
    if getattr(cache, "_injected_last_state", None) is state:
        k = getattr(cache, "_injected_last_k", None)
        if k is not None:
            slots = getattr(cache, "_injected_diag_slots", None)
            if slots is None:
                slots = csc_diag_block_slots(cache)
                cache._injected_diag_slots = slots
            inv, ok = csc_block_jacobi_inv(k, slots)
            if ok:
                cache._injected_counts["csc_diag_block_gather"] += 1
                return inv
    if hasattr(cache, "_injected_counts"):
        cache._injected_counts["element_loop_diag_fallback"] += 1
    return _FROZEN_DIAG_INVERSE(cache, state, mu, lam)


def _delegate_injected(route: str, problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    if route == ROUTE_V05_DIRECT:
        return solve_g1_candidate(problem, settings)  # frozen v0.5 entry, no injection
    if route == ROUTE_V06_MULTILEVEL:
        return _solve_v06_impl(
            problem,
            settings,
            method_name=f"{V07_MULTILEVEL_DELEGATE_NAME}_p1_injected",
            config=dict(V07_MULTILEVEL_CONFIG),
            cache_factory=fused_cache_factory,
            diag_inverse=injected_diag_inverse,
        )
    raise ValueError(f"Unknown route: {route}")


def solve_v08_p1_injected(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    force_route: Optional[str] = None,
) -> SolverOutput:
    """Adaptive entry with the exact P1 kernels injected per solve (no runtime global patch).

    `force_route` is a diagnostic/test aid forwarded to the unchanged selector; the hard
    no-fine-direct-LU guard at or above 24,000 free DOFs still overrides it.
    """
    t_start = time.perf_counter()
    decision: RouteDecision = select_route(problem, settings, policy=POLICY_ALG, force_route=force_route)
    selector_ms = float(decision.selector_ms)

    out = _delegate_injected(decision.route, problem, settings)
    combined_delegated_ms = float(out.total_wall_ms)
    runtime_fallback = False
    first_attempt: Optional[Dict[str, Any]] = None

    if (
        decision.route == ROUTE_V06_MULTILEVEL
        and _needs_fallback(out)
        and decision.n_free_dofs < HARD_NO_FINE_DIRECT_DOFS
        and decision.direct_memory_certified
        and not bool(out.timed_out)
        and not bool(out.memory_exceeded)
        and (time.perf_counter() - t_start) < 0.5 * float(settings.timeout_s)
    ):
        first_attempt = _attempt_summary(out)
        first_attempt["p1_kernel_calls"] = dict((out.extra_meta or {}).get("p1_kernel_calls", {}))
        first_attempt["active_linear"] = (out.extra_meta or {}).get("active_regime")
        out = _delegate_injected(ROUTE_V05_DIRECT, problem, settings)
        combined_delegated_ms += float(out.total_wall_ms)
        runtime_fallback = True

    measured_ms = (time.perf_counter() - t_start) * 1000.0
    total_ms = max(measured_ms, combined_delegated_ms)

    extra: Dict[str, Any] = dict(out.extra_meta or {})
    extra["route_decision"] = decision.to_dict()
    extra["delegated_method"] = out.method
    extra["initial_route"] = decision.route
    extra["delegated_route"] = ROUTE_V05_DIRECT if runtime_fallback else decision.route
    extra["selector_ms"] = selector_ms
    extra["candidate_wall_ms"] = total_ms
    extra["runtime_fallback"] = runtime_fallback
    injected = extra["delegated_route"] == ROUTE_V06_MULTILEVEL
    counts = dict(extra.get("p1_kernel_calls", {}))
    extra["p1_kernel_calls"] = counts
    extra["p1_kernels"] = [name for name in ("fused_assemble_tangent", "csc_diag_block_gather")
                           if counts.get(name, 0) > 0]
    extra["kernel_injection"] = "per_solve_explicit" if injected else "not_used"
    if first_attempt is not None:
        extra["first_attempt"] = first_attempt

    out.method = V08_P1_INJECTED_METHOD
    out.extra_meta = extra
    out.setup_ms = float(out.setup_ms) + selector_ms
    out.total_wall_ms = total_ms
    if total_ms > float(settings.timeout_s) * 1000.0 and not bool(out.timed_out):
        out.timed_out = True
        out.reported_converged = False
        reason = f"candidate_timeout_exceeded:{total_ms:.1f}ms"
        out.failure_reason = reason if not out.failure_reason else f"{out.failure_reason};{reason}"
    return out
