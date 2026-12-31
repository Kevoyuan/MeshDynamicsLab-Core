"""Lightweight, dependency-light engineering surface (NumPy/SciPy only; no torch import).

Stable preview API for the adaptive exact deterministic FEM path:

    from meshdynamics.engineering import solve_problem, verify_solution

```solve_problem`` returns the frozen `SolverOutput` contract, ``verify_solution`` runs the
independent fresh-NumPy checker. Neither performs any certification.
"""

from .api import (
    DEFAULT_METHOD,
    SOLVER_METHODS,
    load_problem,
    solution_summary,
    solve_problem,
    verify_solution,
    write_solution_npz,
)

__all__ = [
    "DEFAULT_METHOD",
    "SOLVER_METHODS",
    "load_problem",
    "solution_summary",
    "solve_problem",
    "verify_solution",
    "write_solution_npz",
]
