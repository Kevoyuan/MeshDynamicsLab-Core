"""Cold subprocess worker entry point for v0.5 general-mesh solver evaluation.

Receives ONLY:
- opaque anonymous input mesh NPZ path (problem.npz — pure ExplicitMeshProblem arrays)
- output NPZ path
- solver method name (resolved via G0_SOLVER_REGISTRY or explicit custom_solver_spec)
- SolverSettings dictionary

Measures and reports separately:
- disk_io_load_ms: loading explicit mesh arrays from disk (common across all solvers)
- import_resolve_ms: candidate-specific module import & symbol resolution overhead
- solver_wall_ms: external wall-clock duration of solver_fn(problem, settings) ONLY
- solver_plus_import_ms: solver_wall_ms + import_resolve_ms (prevents hiding work at import time)
- child_peak_rss_mb: OS-reported peak RSS (ru_maxrss) of this isolated cold process
- threadpool_info: actual active BLAS/OpenMP threadpool configuration
"""

from __future__ import annotations

import importlib
import json
import math
import resource
import sys
import time
from typing import Any, Callable, Dict

import numpy as np

from .contract import ExplicitMeshProblem, SolverOutput, SolverSettings, query_threadpool_info


def _self_peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else float(ru / 1024.0)


def _resolve_solver(method: str, custom_spec: str = "") -> Callable[[ExplicitMeshProblem, SolverSettings], SolverOutput]:
    from .baselines import G0_SOLVER_REGISTRY

    protected_names = set(G0_SOLVER_REGISTRY.keys()) | {"reference_exact_newton_splu"}
    if custom_spec:
        if method in protected_names:
            raise ValueError(f"Refusing to override protected solver '{method}' with custom_solver_spec '{custom_spec}'.")
        mod_name, fn_name = custom_spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        return getattr(mod, fn_name)
    if method == "reference_exact_newton_splu":
        from .reference import solve_exact_newton_reference

        return solve_exact_newton_reference
    if method in G0_SOLVER_REGISTRY:
        return G0_SOLVER_REGISTRY[method]
    raise KeyError(f"Unknown solver method: {method}")


def main() -> int:
    payload: Dict[str, Any] = json.load(sys.stdin)
    input_npz = str(payload["input_npz"])
    output_npz = str(payload["output_npz"])
    method = str(payload["method"])
    custom_spec = str(payload.get("custom_solver_spec", ""))
    settings = SolverSettings.from_dict(payload["settings"])

    # 1. Common disk IO load timing (identical path for all solvers)
    t_io = time.perf_counter()
    problem = ExplicitMeshProblem.load_npz(input_npz)
    disk_io_load_ms = (time.perf_counter() - t_io) * 1000.0

    # 2. Candidate-specific import/resolution timing (prevents hiding initialization at import time)
    t_imp = time.perf_counter()
    solver_fn = _resolve_solver(method, custom_spec=custom_spec)
    import_resolve_ms = (time.perf_counter() - t_imp) * 1000.0

    tp_info = query_threadpool_info()

    # 3. Solver-only timing (includes cold cache/CSC setup + every iteration/fallback/cutback)
    t_solve = time.perf_counter()
    try:
        out = solver_fn(problem, settings)
        solver_wall_ms = (time.perf_counter() - t_solve) * 1000.0
    except Exception as exc:
        solver_wall_ms = (time.perf_counter() - t_solve) * 1000.0
        out = SolverOutput(
            method=method,
            reported_converged=False,
            u_m=None,
            reaction_forces_n=None,
            total_iters=0,
            total_cutbacks=0,
            total_substeps=0,
            total_ls_evals=0,
            rejected_initial_guesses=0,
            setup_ms=0.0,
            assembly_ms=0.0,
            linear_solve_ms=0.0,
            residual_ls_ms=0.0,
            total_wall_ms=solver_wall_ms,
            failure_reason=f"exception:{type(exc).__name__}:{exc}",
        )

    peak_rss_mb = _self_peak_rss_mb()

    def _safe_float(v: float) -> float:
        fv = float(v)
        return fv if math.isfinite(fv) else 0.0

    reported_ms = _safe_float(out.total_wall_ms)
    extra = dict(out.extra_meta or {})
    extra["solver_reported_wall_ms"] = reported_ms

    meta = {
        "method": out.method,
        "reported_converged": bool(out.reported_converged),
        "total_iters": int(out.total_iters),
        "total_cutbacks": int(out.total_cutbacks),
        "total_substeps": int(out.total_substeps),
        "total_ls_evals": int(out.total_ls_evals),
        "rejected_initial_guesses": int(out.rejected_initial_guesses),
        "setup_ms": _safe_float(out.setup_ms),
        "assembly_ms": _safe_float(out.assembly_ms),
        "linear_solve_ms": _safe_float(out.linear_solve_ms),
        "residual_ls_ms": _safe_float(out.residual_ls_ms),
        "total_wall_ms": _safe_float(solver_wall_ms),
        "failure_reason": out.failure_reason,
        "timed_out": bool(out.timed_out),
        "memory_exceeded": bool(out.memory_exceeded),
        "step_iters": list(out.step_iters) if out.step_iters is not None else None,
        "extra_meta": extra,
        "disk_io_load_ms": _safe_float(disk_io_load_ms),
        "import_resolve_ms": _safe_float(import_resolve_ms),
        "solver_plus_import_ms": _safe_float(solver_wall_ms + import_resolve_ms),
        "child_peak_rss_mb": _safe_float(peak_rss_mb),
        "threadpool_info": tp_info,
    }

    u_arr = out.u_m.astype(np.float64, copy=False) if out.u_m is not None else np.empty((0,), dtype=np.float64)
    r_arr = (
        out.reaction_forces_n.astype(np.float64, copy=False)
        if out.reaction_forces_n is not None
        else np.empty((0,), dtype=np.float64)
    )
    np.savez(output_npz, u_m=u_arr, reaction_forces_n=r_arr, meta_json=np.asarray(json.dumps(meta, allow_nan=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
