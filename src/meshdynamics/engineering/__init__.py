"""Lightweight, dependency-light engineering surface (NumPy/SciPy only; no torch import).

Stable preview API for the adaptive exact deterministic FEM path:

    from meshdynamics.engineering import solve_problem, verify_solution

```solve_problem`` returns the frozen `SolverOutput` contract, ``verify_solution`` runs the
independent fresh-NumPy checker. Neither performs any certification.
"""

from .api import (
    AUTO_FALLBACK_EXCEPTIONS,
    BACKEND_CHOICES,
    DEFAULT_BACKEND,
    DEFAULT_METHOD,
    SOLVER_METHODS,
    CudaBackendError,
    CudaDeviceRuntimeError,
    CudaFakeExecutionError,
    CudaNumericalError,
    CudaOutOfMemoryError,
    CudaProbeResult,
    CudaRuntimeError,
    CudaTimeoutError,
    CudaUnavailableError,
    load_problem,
    probe_cuda_availability,
    solution_summary,
    solve_problem,
    verify_solution,
    write_solution_npz,
)

__all__ = [
    "AUTO_FALLBACK_EXCEPTIONS",
    "BACKEND_CHOICES",
    "DEFAULT_BACKEND",
    "DEFAULT_METHOD",
    "SOLVER_METHODS",
    "CudaBackendError",
    "CudaDeviceRuntimeError",
    "CudaFakeExecutionError",
    "CudaNumericalError",
    "CudaOutOfMemoryError",
    "CudaProbeResult",
    "CudaRuntimeError",
    "CudaTimeoutError",
    "CudaUnavailableError",
    "load_problem",
    "probe_cuda_availability",
    "solution_summary",
    "solve_problem",
    "verify_solution",
    "write_solution_npz",
]
