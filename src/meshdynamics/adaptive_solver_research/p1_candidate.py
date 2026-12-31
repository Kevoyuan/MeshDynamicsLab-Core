"""v0.7 N2/P1 candidate: P0 routing with the exact P1 kernels in the frozen multilevel branch.

P1 changes exactly two kernels inside the frozen v0.6 multilevel engine, at runtime only:

1. `ReorderedMeshCache.assemble_tangent_from_state` -> `FusedAssembler.assemble` (same scatter,
   same CSC pattern, ~7e-17 relative difference);
2. `smoothers.fast_block_jacobi_inv` -> CSC diagonal-block gather, used ONLY when the tangent
   assembled for the very same state object is available (identity check); otherwise the frozen
   element-loop implementation is called unchanged.

No file in v0.1-v0.6 (or the P0 package) is modified; the patches are installed inside a context
manager around the multilevel delegate only, so the v0.5 direct branch stays bit-identical to the
frozen entry point. The matrix-free path is NOT enabled (stage-2 break-even k* ~ 6 < 12).
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from ..general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from ..general_mesh_research.g1_cache import ReorderedMeshCache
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
from ..general_mesh_research.g1_candidate import solve_g1_candidate

V07_P1_METHOD = "v07_p1_kernels"
V07_P1_SPEC = "meshdynamics.adaptive_solver_research.p1_candidate:solve_v07_p1_kernels"

_FROZEN_ASM = ReorderedMeshCache.assemble_tangent_from_state
_FROZEN_BJ = _S.fast_block_jacobi_inv


def _p1_assemble(self: Any, state_tuple: Any, mu: float, lam: float):
    asm = getattr(self, "_p1_fused_asm", None)
    if asm is None:
        asm = FusedAssembler(self)
        self._p1_fused_asm = asm
    k, ok = asm.assemble(state_tuple, mu, lam)
    self._p1_last_state = state_tuple
    self._p1_last_k = k
    return k, ok


def _p1_block_jacobi_inv(cache: Any, state: Any, mu: float, lam: float):
    # Only valid when the CSC tangent belongs to this exact state object; otherwise fall back.
    if getattr(cache, "_p1_last_state", None) is state:
        k = getattr(cache, "_p1_last_k", None)
        if k is not None:
            slots = getattr(cache, "_p1_diag_slots", None)
            if slots is None:
                slots = csc_diag_block_slots(cache)
                cache._p1_diag_slots = slots
            inv, ok = csc_block_jacobi_inv(k, slots)
            if ok:
                return inv
    return _FROZEN_BJ(cache, state, mu, lam)


@contextmanager
def p1_kernel_patch() -> Iterator[None]:
    """Install the P1 kernels for the duration of one frozen multilevel solve."""
    ReorderedMeshCache.assemble_tangent_from_state = _p1_assemble
    _S.fast_block_jacobi_inv = _p1_block_jacobi_inv
    try:
        yield
    finally:
        ReorderedMeshCache.assemble_tangent_from_state = _FROZEN_ASM
        _S.fast_block_jacobi_inv = _FROZEN_BJ


def _delegate_p1(route: str, problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    if route == ROUTE_V05_DIRECT:
        return solve_g1_candidate(problem, settings)  # frozen entry, unpatched
    if route == ROUTE_V06_MULTILEVEL:
        with p1_kernel_patch():
            return _solve_v06_impl(
                problem,
                settings,
                method_name=f"{V07_MULTILEVEL_DELEGATE_NAME}_p1",
                config=dict(V07_MULTILEVEL_CONFIG),
            )
    raise ValueError(f"Unknown route: {route}")


def solve_v07_p1_kernels(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """P1 candidate: identical routing and fallback semantics to P0, P1 kernels in multilevel."""
    t_start = time.perf_counter()
    decision: RouteDecision = select_route(problem, settings, policy=POLICY_ALG)
    selector_ms = float(decision.selector_ms)

    out = _delegate_p1(decision.route, problem, settings)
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
        out = _delegate_p1(ROUTE_V05_DIRECT, problem, settings)
        combined_delegated_ms += float(out.total_wall_ms)
        runtime_fallback = True

    measured_ms = (time.perf_counter() - t_start) * 1000.0
    total_ms = max(measured_ms, combined_delegated_ms)

    extra: Dict[str, Any] = dict(out.extra_meta or {})
    extra["route_decision"] = decision.to_dict()
    extra["delegated_method"] = out.method
    extra["delegated_route"] = decision.route
    extra["selector_ms"] = selector_ms
    extra["candidate_wall_ms"] = total_ms
    extra["runtime_fallback"] = runtime_fallback
    extra["p1_kernels"] = ["fused_assemble_tangent", "csc_diag_block_gather"]
    if first_attempt is not None:
        extra["first_attempt"] = first_attempt

    out.method = V07_P1_METHOD
    out.extra_meta = extra
    out.setup_ms = float(out.setup_ms) + selector_ms
    out.total_wall_ms = total_ms
    if total_ms > float(settings.timeout_s) * 1000.0 and not bool(out.timed_out):
        out.timed_out = True
        out.reported_converged = False
        reason = f"candidate_timeout_exceeded:{total_ms:.1f}ms"
        out.failure_reason = reason if not out.failure_reason else f"{out.failure_reason};{reason}"
    return out
