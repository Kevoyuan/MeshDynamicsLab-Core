"""v0.7 P0 adaptive route research package (new files only; zero edits to v0.1-v0.6)."""

from .candidate import (
    solve_adaptive_candidate,
    solve_adaptive_with_policy,
    solve_v07_p0_alg_cost,
    solve_v07_p0_coarse_probe,
    solve_v07_p0_rule,
)
from .cost_model import DEFAULT_CALIBRATION, CostCalibration
from .features import FeatureExtractionError, ProblemFeatures, extract_problem_features
from .selector import (
    ROUTE_V05_DIRECT,
    ROUTE_V06_MULTILEVEL,
    RouteDecision,
    select_route,
)

__all__ = [
    "CostCalibration",
    "DEFAULT_CALIBRATION",
    "FeatureExtractionError",
    "ProblemFeatures",
    "ROUTE_V05_DIRECT",
    "ROUTE_V06_MULTILEVEL",
    "RouteDecision",
    "extract_problem_features",
    "select_route",
    "solve_adaptive_candidate",
    "solve_adaptive_with_policy",
    "solve_v07_p0_alg_cost",
    "solve_v07_p0_coarse_probe",
    "solve_v07_p0_rule",
]
