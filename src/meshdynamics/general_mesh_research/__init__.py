"""v0.5 General-mesh autonomous FEM solver research (G0 contract, checker, baselines, runner)."""

from .contract import (
    ExplicitMeshProblem,
    MeshContractError,
    MeshQualityReport,
    SolverOutput,
    SolverSettings,
    validate_explicit_mesh_problem,
)

__all__ = [
    "ExplicitMeshProblem",
    "MeshContractError",
    "MeshQualityReport",
    "SolverOutput",
    "SolverSettings",
    "validate_explicit_mesh_problem",
]
