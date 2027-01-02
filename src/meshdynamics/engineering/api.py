"""Dependency-light solve/verify/IO helpers for the engineering preview.

Only NumPy/SciPy (and threadpoolctl for thread limits) are required. No torch import happens
anywhere on this path; the GNN/ML entry points stay behind their own lazy imports.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Union

import numpy as np

from ..general_mesh_research.checker import CheckResult, check_general_solution_independently
from ..general_mesh_research.contract import (
    ExplicitMeshProblem,
    MeshContractError,
    SolverOutput,
    SolverSettings,
    sha256_file,
    validate_explicit_mesh_problem,
)
from .gpu_backend import (
    AUTO_FALLBACK_EXCEPTIONS,
    BACKEND_CHOICES,
    DEFAULT_BACKEND,
    DEFAULT_GPU_VARIANT,
    GPU_VARIANT_CHOICES,
    GPU_VARIANT_RESIDENT_PRECOND,
    RESIDENT_PRECOND_MIN_FREE_DOFS,
    CudaBackendError,
    CudaDeviceRuntimeError,
    CudaFakeExecutionError,
    CudaNumericalError,
    CudaOutOfMemoryError,
    CudaProbeResult,
    CudaRuntimeError,
    CudaTimeoutError,
    CudaUnavailableError,
    probe_cuda_availability,
    solve_with_backend,
    validate_backend_name,
    validate_gpu_variant,
)

GEOMETRY_CHOICES = ("portable", "native")
DEFAULT_GEOMETRY = "portable"
DEFAULT_METHOD = "adaptive_p1_injected"
SOLVER_METHODS = ("adaptive_p1_injected", "adaptive_p0", "v05_direct", "v06_multilevel")

PREVIEW_NOTE = (
    "Independent numerical check of this run only. This is an engineering preview: it is not a "
    "certification, qualification, benchmark or performance claim."
)


# Only successful full preflights are reused, in-memory and bounded. The key binds every
# physical input, dtype and shape to this exact validation policy. No caller-supplied token.
_PREFLIGHT_POLICY = b"engineering-strict-v2-sphere-batched"
_PREFLIGHT_CACHE: OrderedDict = OrderedDict()
_PREFLIGHT_LOCK = threading.Lock()
_PREFLIGHT_MAX = 8
SOLUTION_SCHEMA = "meshdynamics.solution.v1"


def _problem_fingerprint(problem: ExplicitMeshProblem, mode: str = "sphere") -> str:
    if type(problem) is not ExplicitMeshProblem:
        raise MeshContractError("Expected an immutable ExplicitMeshProblem")
    h = hashlib.sha256(_PREFLIGHT_POLICY + b"\0" + mode.encode("ascii"))
    for arr in (problem.coordinates_m, problem.tetra_cells, problem.clamped_nodes,
                problem.nodal_peak_forces_n, np.asarray(problem.load_schedule, dtype=np.float64),
                np.asarray([problem.youngs_modulus_pa, problem.poissons_ratio], dtype=np.float64)):
        h.update(repr((arr.dtype.str, arr.shape)).encode("ascii") + b"\0")
        h.update(memoryview(np.ascontiguousarray(arr).reshape(-1)).cast("B"))
    return h.hexdigest()


def geometry_preflight_mode(problem: ExplicitMeshProblem, geometry: str = DEFAULT_GEOMETRY) -> str:
    """Explicit experimental native path; portable remains default."""
    if geometry not in GEOMETRY_CHOICES:
        raise ValueError(f"unknown geometry preflight: {geometry!r}")
    if type(problem) is not ExplicitMeshProblem:
        raise MeshContractError("Expected an immutable ExplicitMeshProblem")
    large = problem.tetra_cells.ndim == 2 and problem.tetra_cells.shape[0] >= 2048
    if not large:
        return "sphere"
    return "native_resource_mesh_scoped" if geometry == "native" else "sphere_batched"


def _strict_preflight(problem: ExplicitMeshProblem, *, geometry: str = DEFAULT_GEOMETRY) -> bool:
    mode = geometry_preflight_mode(problem, geometry)
    key = _problem_fingerprint(problem, mode)
    with _PREFLIGHT_LOCK:
        if key in _PREFLIGHT_CACHE:
            _PREFLIGHT_CACHE.move_to_end(key)
            return True
    # Amortize vectorization only once there is at least one full 2,048-tet batch.
    # Small meshes retain the original path; numerical and geometric predicates are identical.
    validate_explicit_mesh_problem(problem, check_geometric_intersections=True,
                                   geometry_broadphase=mode)
    with _PREFLIGHT_LOCK:
        _PREFLIGHT_CACHE[key] = None
        _PREFLIGHT_CACHE.move_to_end(key)
        while len(_PREFLIGHT_CACHE) > _PREFLIGHT_MAX:
            _PREFLIGHT_CACHE.popitem(last=False)
    return False


def _valid_real(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating)
    ) and math.isfinite(value)


def _valid_integer(value: Any, minimum: int = 0) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, np.integer)) and value >= minimum


def _validate_settings(settings: SolverSettings) -> SolverSettings:
    if not isinstance(settings, SolverSettings):
        raise ValueError("settings must be SolverSettings")
    base = SolverSettings()
    resource_fields = {"timeout_s", "timeout_penalty_s", "memory_cap_mb", "num_threads"}
    for field in dataclasses.fields(base):
        value = getattr(settings, field.name)
        if field.name in resource_fields:
            continue
        expected = getattr(base, field.name)
        valid = _valid_integer(value) if isinstance(expected, int) else _valid_real(value)
        if not valid or value != expected:
            raise ValueError(f"noncanonical numerical setting: {field.name}")
    for name in ("timeout_s", "timeout_penalty_s", "memory_cap_mb"):
        value = getattr(settings, name)
        if not _valid_real(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if settings.timeout_penalty_s < settings.timeout_s:
        raise ValueError("timeout_penalty_s must be >= timeout_s")
    if not _valid_integer(settings.num_threads, 1):
        raise ValueError("num_threads must be a positive integer")
    return settings


def _validate_output(problem: ExplicitMeshProblem, output: SolverOutput) -> None:
    expected = (len(problem.load_schedule), problem.coordinates_m.shape[0], 3)
    for name in ("u_m", "reaction_forces_n"):
        a = getattr(output, name)
        if not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.shape != expected or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must be a finite float64 array of shape {expected}")
    for name in ("reported_converged", "timed_out", "memory_exceeded"):
        if not isinstance(getattr(output, name), (bool, np.bool_)):
            raise ValueError(f"{name} must be boolean")
    if not _valid_integer(output.total_iters):
        raise ValueError("total_iters must be a nonnegative integer")
    if not isinstance(output.method, str) or not output.method:
        raise ValueError("method must be a nonempty string")


def _failed_check(reason: str) -> CheckResult:
    return CheckResult(False, [reason], *([float("nan")] * 6))


def _digest_valid(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def solver_entry(method: str = DEFAULT_METHOD) -> Callable[[ExplicitMeshProblem, SolverSettings], SolverOutput]:
    """Resolve one of the four solver entry points (lazy imports; no torch on any path)."""
    if method == "adaptive_p1_injected":
        from ..adaptive_solver_research.p1_injected import solve_v08_p1_injected

        return solve_v08_p1_injected
    if method == "adaptive_p0":
        from ..adaptive_solver_research.candidate import solve_adaptive_candidate

        return solve_adaptive_candidate
    if method == "v05_direct":
        from ..general_mesh_research.g1_candidate import solve_g1_candidate

        return solve_g1_candidate
    if method == "v06_multilevel":
        from ..multilevel_research.candidate import solve_v06_candidate

        return solve_v06_candidate
    raise ValueError(f"Unknown method: {method}. Available: {sorted(SOLVER_METHODS)}")


def load_problem(path: Union[str, Path]) -> ExplicitMeshProblem:
    """Load an explicit SI mesh problem NPZ (allow_pickle=False, strict canonical dtypes)."""
    return ExplicitMeshProblem.load_npz(path)


def solve_problem(
    problem: ExplicitMeshProblem,
    settings: Optional[SolverSettings] = None,
    *,
    method: str = DEFAULT_METHOD,
    backend: str = DEFAULT_BACKEND,
    gpu_variant: str = DEFAULT_GPU_VARIANT,
    geometry: str = DEFAULT_GEOMETRY,
) -> SolverOutput:
    """Solve one explicit mesh problem with the selected entry point and backend.

    ``backend`` defaults to ``"cpu"`` (untouched CPU path, zero CuPy import).
    ``gpu_variant`` defaults to ``"spectral_resident"`` (unchanged baseline GPU backend);
    ``"resident_precond"`` is an opt-in experimental GPU-resident preconditioner variant.
    """
    cfg = _validate_settings(settings if settings is not None else SolverSettings())
    backend = validate_backend_name(backend)
    gpu_variant = validate_gpu_variant(gpu_variant)
    entry = solver_entry(method)
    start = time.perf_counter()
    mode = geometry_preflight_mode(problem, geometry)
    cached = _strict_preflight(problem, geometry=geometry)
    preflight_ms = (time.perf_counter() - start) * 1000

    def _cpu_runner(prob: ExplicitMeshProblem, run_cfg: SolverSettings, req_method: str) -> SolverOutput:
        fn = entry if req_method == method else solver_entry(req_method)
        return fn(prob, run_cfg)

    out = solve_with_backend(
        problem,
        cfg,
        method=method,
        backend=backend,
        cpu_runner=_cpu_runner,
        gpu_variant=gpu_variant,
    )
    out.extra_meta = dict(
        out.extra_meta or {},
        geometry_preflight_ms=preflight_ms,
        geometry_preflight_cache_hit=cached,
        geometry_preflight_mode=mode,
        requested_geometry=geometry,
        requested_method=method,
    )
    if method == "adaptive_p0":
        extra = out.extra_meta
        extra["initial_route"] = extra.get("delegated_route")
        if extra.get("runtime_fallback"):
            extra["delegated_route"] = "v05_direct_lbfgs"
    return out


def verify_solution(
    problem: ExplicitMeshProblem,
    output: SolverOutput,
    settings: Optional[SolverSettings] = None,
    *, geometry: str = DEFAULT_GEOMETRY,
) -> CheckResult:
    """Run the independent fresh-NumPy checker on a solver output."""
    cfg = _validate_settings(settings if settings is not None else SolverSettings())
    try:
        _strict_preflight(problem, geometry=geometry)
        _validate_output(problem, output)
    except (MeshContractError, ValueError, RuntimeError, OSError) as exc:
        return _failed_check(f"invalid_public_contract:{exc}")
    # The complete geometric gate above is already bound to these immutable physical inputs.
    # The historical checker still independently recomputes all numerical state checks.
    return check_general_solution_independently(problem, cfg, output)


def write_solution_npz(
    path: Union[str, Path],
    problem: ExplicitMeshProblem,
    output: SolverOutput,
    *,
    problem_sha256: Optional[str] = None,
) -> str:
    """Write the real solution arrays to a compressed NPZ and return its SHA-256."""
    _validate_output(problem, output)
    if problem_sha256 is not None and not _digest_valid(problem_sha256):
        raise ValueError("problem_sha256 must be a lowercase SHA-256 digest")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() != ".npz":
        raise ValueError("solution output must end in .npz")
    arrays = dict(
        schema_version=np.asarray(SOLUTION_SCHEMA),
        binding=np.asarray("bound" if problem_sha256 is not None else "unbound"),
        u_m=output.u_m,
        reaction_forces_n=output.reaction_forces_n,
        load_schedule=np.asarray(problem.load_schedule, dtype=np.float64),
        method=np.asarray(str(output.method)),
        reported_converged=np.asarray(bool(output.reported_converged)),
        timed_out=np.asarray(bool(output.timed_out)),
        memory_exceeded=np.asarray(bool(output.memory_exceeded)),
        total_iters=np.asarray(int(output.total_iters), dtype=np.int64),
    )
    if problem_sha256 is not None:
        arrays["problem_sha256"] = np.asarray(problem_sha256)
    # Exclusive creation also guards another process writing the same output concurrently.
    with p.open("xb") as file:
        np.savez_compressed(file, **arrays)
    return sha256_file(p)


def solution_summary(
    problem: ExplicitMeshProblem,
    output: SolverOutput,
    check: CheckResult,
    *,
    method: str,
    problem_path: Optional[str] = None,
    problem_sha256: Optional[str] = None,
    solution_path: Optional[str] = None,
    solution_sha256: Optional[str] = None,
    package_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the JSON verification summary (real arrays already written by the caller)."""
    extra = dict(output.extra_meta or {})
    n_nodes = int(np.asarray(problem.coordinates_m).shape[0])
    n_tets = int(np.asarray(problem.tetra_cells).shape[0])
    n_free = int(np.count_nonzero(~np.asarray(problem.clamped_nodes, dtype=np.bool_)))
    status_ok = bool(
        output.reported_converged
        and not output.timed_out
        and not output.memory_exceeded
        and output.u_m is not None
        and check.passed
    )
    return {
        "tool": "meshdynamics fem",
        "package_version": package_version,
        "method": method,
        "status": "passed" if status_ok else "failed",
        "note": PREVIEW_NOTE,
        "problem": {
            "path": problem_path,
            "sha256": problem_sha256,
            "n_nodes": n_nodes,
            "n_tets": n_tets,
            "n_free_dofs": 3 * n_free,
            "n_load_states": int(len(problem.load_schedule)),
            "youngs_modulus_pa": float(problem.youngs_modulus_pa),
            "poissons_ratio": float(problem.poissons_ratio),
        },
        "solution": {"path": solution_path, "sha256": solution_sha256},
        "solver": {
            "reported_method": output.method,
            "reported_converged": bool(output.reported_converged),
            "failure_reason": output.failure_reason,
            "timed_out": bool(output.timed_out),
            "memory_exceeded": bool(output.memory_exceeded),
            "total_iters": int(output.total_iters),
            "total_cutbacks": int(output.total_cutbacks),
            "total_substeps": int(output.total_substeps),
            "total_ls_evals": int(output.total_ls_evals),
            "total_wall_ms": float(output.total_wall_ms),
            "requested_method": method,
            "delegated_route": extra.get("delegated_route"),
            "initial_route": extra.get("initial_route"),
            "active_linear": extra.get("active_linear", extra.get("active_regime")),
            "runtime_fallback": extra.get("runtime_fallback"),
            "first_attempt": extra.get("first_attempt"),
            "kernel_injection": extra.get("kernel_injection", "not_used"),
            "p1_kernels": extra.get("p1_kernels", []),
            "p1_kernel_calls": extra.get("p1_kernel_calls", {}),
            "geometry_preflight_ms": extra.get("geometry_preflight_ms"),
            "geometry_preflight_cache_hit": extra.get("geometry_preflight_cache_hit"),
            "geometry_preflight_mode": extra.get("geometry_preflight_mode"),
            "requested_geometry": extra.get("requested_geometry"),
        },
        "backend": {
            "requested_backend": extra.get("requested_backend", DEFAULT_BACKEND),
            "active_backend": extra.get("active_backend", DEFAULT_BACKEND),
            "attempted_backends": extra.get("attempted_backends", [DEFAULT_BACKEND]),
            "route_reason": extra.get("backend_route_reason"),
            "fallback_occurred": bool(extra.get("gpu_fallback_occurred", False)),
            "fallback_reason": extra.get("gpu_fallback_reason"),
            "fallback_policy": extra.get("gpu_fallback_policy"),
            "cuda_probe": extra.get("cuda_probe"),
            "backend_probe_ms": extra.get("backend_probe_ms"),
            "backend_call_wall_ms": extra.get("backend_call_wall_ms"),
            "gpu_attempt_wall_ms": extra.get("gpu_attempt_wall_ms"),
            "gpu_remaining_budget_s": extra.get("gpu_remaining_budget_s"),
            "gpu_telemetry": extra.get("gpu_telemetry"),
        },
        "independent_check": check.to_dict(),
    }


def settings_with_limits(
    *,
    timeout_s: Optional[float] = None,
    memory_cap_mb: Optional[float] = None,
    num_threads: Optional[int] = None,
) -> SolverSettings:
    """Canonical tolerances with optional resource limits only (equations/tolerances untouched)."""
    base = SolverSettings()
    over: Dict[str, Any] = {}
    if timeout_s is not None:
        if not _valid_real(timeout_s) or timeout_s <= 0.0:
            raise ValueError("timeout_s must be positive")
        over["timeout_s"] = float(timeout_s)
        over["timeout_penalty_s"] = float(max(timeout_s, base.timeout_penalty_s))
    if memory_cap_mb is not None:
        if not _valid_real(memory_cap_mb) or memory_cap_mb <= 0.0:
            raise ValueError("memory_cap_mb must be positive")
        over["memory_cap_mb"] = float(memory_cap_mb)
    if num_threads is not None:
        if not _valid_integer(num_threads, 1):
            raise ValueError("num_threads must be a positive integer")
        over["num_threads"] = int(num_threads)
    return _validate_settings(dataclasses.replace(base, **over))
