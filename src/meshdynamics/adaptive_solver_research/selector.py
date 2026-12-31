"""Transparent, deterministic route selector for the v0.7 P0 adaptive candidate.

Decisions depend ONLY on cheap physical features and frozen cost-model constants.
No wall-clock value, no case ID, no seed, no reference, no oracle, no fixed-DOF routing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from ..general_mesh_research.contract import ExplicitMeshProblem, SolverSettings
from .cost_model import (
    DEFAULT_CALIBRATION,
    CostCalibration,
    coarse_lu_cost_ms,
    predicted_ratio,
    predict_v05_ms,
    predict_v06_ms,
    rule_ratio,
)
from .features import (
    HARD_NO_FINE_DIRECT_DOFS,
    ProblemFeatures,
    extract_problem_features,
)

ROUTE_V05_DIRECT = "v05_direct_lbfgs"
ROUTE_V06_MULTILEVEL = "v06_multilevel"
POLICY_RULE = "rule_bw_profile"
POLICY_ALG = "alg_cost_v1"
POLICY_ALG_PROBE = "alg_cost_coarse_probe"
POLICIES = (POLICY_RULE, POLICY_ALG, POLICY_ALG_PROBE)
DEFAULT_POLICY = POLICY_ALG
MEMORY_GUARD_FRACTION = 0.18


@dataclass(frozen=True)
class RouteDecision:
    """Fully transparent route decision record (stored in SolverOutput.extra_meta)."""

    route: str
    policy: str
    reason: str
    n_free_dofs: int
    n_tets: int
    features_built: bool
    features: Optional[Dict[str, Any]]
    predicted_v05_ms: Optional[float]
    predicted_v06_ms: Optional[float]
    predicted_ratio: Optional[float]
    rule_statistic: Optional[float]
    direct_memory_certified: bool
    projected_lu_mb: Optional[float]
    probe_used: bool
    probe_work_units: int
    probe_n_agg: Optional[int]
    probe_extra_ms: Optional[float]
    forced_route: Optional[str]
    forced_overridden: bool
    fallback_reason: Optional[str]
    calibration_id: str
    selector_ms: float  # measured overhead; NEVER an input to the decision

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route": self.route,
            "policy": self.policy,
            "reason": self.reason,
            "n_free_dofs": int(self.n_free_dofs),
            "n_tets": int(self.n_tets),
            "features_built": bool(self.features_built),
            "features": self.features,
            "predicted_v05_ms": self.predicted_v05_ms,
            "predicted_v06_ms": self.predicted_v06_ms,
            "predicted_ratio": self.predicted_ratio,
            "rule_statistic": self.rule_statistic,
            "direct_memory_certified": bool(self.direct_memory_certified),
            "projected_lu_mb": self.projected_lu_mb,
            "probe_used": bool(self.probe_used),
            "probe_work_units": int(self.probe_work_units),
            "probe_n_agg": self.probe_n_agg,
            "probe_extra_ms": self.probe_extra_ms,
            "forced_route": self.forced_route,
            "forced_overridden": bool(self.forced_overridden),
            "fallback_reason": self.fallback_reason,
            "calibration_id": self.calibration_id,
            "selector_ms": float(self.selector_ms),
        }


def _decision(
    *,
    route: str,
    policy: str,
    reason: str,
    n_free_dofs: int,
    n_tets: int,
    feats: Optional[ProblemFeatures],
    cal: CostCalibration,
    t0: float,
    direct_memory_certified: bool,
    probe_used: bool = False,
    probe_work_units: int = 0,
    probe_n_agg: Optional[int] = None,
    probe_extra_ms: Optional[float] = None,
    forced_route: Optional[str] = None,
    forced_overridden: bool = False,
    fallback_reason: Optional[str] = None,
    predicted: Optional[Dict[str, float]] = None,
) -> RouteDecision:
    return RouteDecision(
        route=route,
        policy=policy,
        reason=reason,
        n_free_dofs=n_free_dofs,
        n_tets=n_tets,
        features_built=bool(feats is not None and feats.graph_built),
        features=feats.to_dict() if feats is not None else None,
        predicted_v05_ms=(predicted or {}).get("v05"),
        predicted_v06_ms=(predicted or {}).get("v06"),
        predicted_ratio=(predicted or {}).get("ratio"),
        rule_statistic=(predicted or {}).get("rule"),
        direct_memory_certified=bool(direct_memory_certified),
        projected_lu_mb=feats.projected_lu_mb if feats is not None else None,
        probe_used=probe_used,
        probe_work_units=probe_work_units,
        probe_n_agg=probe_n_agg,
        probe_extra_ms=probe_extra_ms,
        forced_route=forced_route,
        forced_overridden=forced_overridden,
        fallback_reason=fallback_reason,
        calibration_id=cal.calibration_id,
        selector_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _coarse_probe(feats: ProblemFeatures, cal: CostCalibration) -> Dict[str, Any]:
    """Deterministic O(nnz) algebraic refinement: aggregation + coarse bandwidth, 0 factorisations."""
    from ..multilevel_research.hierarchy import aggregate_adjacency, aggregate_free_nodes
    from .features import _node_bandwidths

    adj = feats.node_graph
    if adj is None:
        raise RuntimeError("probe_requires_node_graph")
    agg, n_agg = aggregate_free_nodes(adj, None, 2)
    g_c = aggregate_adjacency(adj, agg, int(n_agg))
    b_c = _node_bandwidths(g_c, int(n_agg))
    b_c_max = float(np.max(b_c)) if b_c.size else 0.0
    extra = coarse_lu_cost_ms(int(n_agg), 3.0 * b_c_max, feats, cal)
    return {
        "n_agg": int(n_agg),
        "b_coarse_max_dofs": 3.0 * b_c_max,
        "extra_ms": float(extra),
        "work_units": int(adj.nnz) + int(feats.n_free_nodes),
    }


def select_route(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    policy: str = DEFAULT_POLICY,
    force_route: Optional[str] = None,
    calibration: Optional[CostCalibration] = None,
) -> RouteDecision:
    """Choose between the frozen v0.5 direct entry and the frozen v0.6 multilevel engine."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    if force_route is not None and force_route not in (ROUTE_V05_DIRECT, ROUTE_V06_MULTILEVEL):
        raise ValueError(f"Unknown force_route: {force_route}")
    cal = calibration or DEFAULT_CALIBRATION
    t0 = time.perf_counter()

    n_fn = int(np.count_nonzero(~np.asarray(problem.clamped_nodes, dtype=np.bool_)))
    n_dofs = 3 * n_fn
    n_tets = int(np.asarray(problem.tetra_cells).shape[0])
    overridden = force_route == ROUTE_V05_DIRECT

    # Hard guard 1: never a fine direct LU at or above the frozen threshold, even if forced.
    if n_dofs >= HARD_NO_FINE_DIRECT_DOFS:
        return _decision(
            route=ROUTE_V06_MULTILEVEL,
            policy=policy,
            reason="hard_guard_no_fine_direct_lu_at_or_above_24000",
            n_free_dofs=n_dofs,
            n_tets=n_tets,
            feats=None,
            cal=cal,
            t0=t0,
            direct_memory_certified=False,
            forced_route=force_route,
            forced_overridden=overridden,
            fallback_reason=("forced_direct_blocked_at_or_above_24000" if overridden else None),
        )

    # Cheap features; any failure leaves direct memory uncertifiable -> safe multilevel.
    try:
        feats = extract_problem_features(problem, keep_graph=(policy == POLICY_ALG_PROBE))
    except Exception as exc:  # noqa: BLE001 - deliberate fail-closed catch
        return _decision(
            route=ROUTE_V06_MULTILEVEL,
            policy=policy,
            reason="fail_closed_feature_extraction_failed",
            n_free_dofs=n_dofs,
            n_tets=n_tets,
            feats=None,
            cal=cal,
            t0=t0,
            direct_memory_certified=False,
            forced_route=force_route,
            forced_overridden=overridden,
            fallback_reason=f"feature_extraction_failed:{type(exc).__name__}:{exc}",
        )

    # Hard guard 2: projected fine-LU memory against the settings memory cap.
    mem_cap = float(settings.memory_cap_mb)
    if not (mem_cap > 0.0) or feats.projected_lu_mb >= MEMORY_GUARD_FRACTION * mem_cap:
        return _decision(
            route=ROUTE_V06_MULTILEVEL,
            policy=policy,
            reason="hard_guard_projected_direct_lu_memory",
            n_free_dofs=n_dofs,
            n_tets=n_tets,
            feats=feats,
            cal=cal,
            t0=t0,
            direct_memory_certified=False,
            forced_route=force_route,
            forced_overridden=overridden,
            fallback_reason=("forced_direct_blocked_by_memory_guard" if overridden else None),
        )

    predicted = {
        "v05": predict_v05_ms(feats, cal),
        "v06": predict_v06_ms(feats, cal),
        "ratio": predicted_ratio(feats, cal),
        "rule": rule_ratio(feats),
    }

    if force_route is not None:
        return _decision(
            route=force_route,
            policy=policy,
            reason="forced_route_memory_certified",
            n_free_dofs=n_dofs,
            n_tets=n_tets,
            feats=feats,
            cal=cal,
            t0=t0,
            direct_memory_certified=True,
            forced_route=force_route,
            predicted=predicted,
        )

    if policy == POLICY_RULE:
        choose_ml = predicted["rule"] > float(cal.rule_theta)
        return _decision(
            route=ROUTE_V06_MULTILEVEL if choose_ml else ROUTE_V05_DIRECT,
            policy=policy,
            reason="rule_bw_profile_threshold",
            n_free_dofs=n_dofs,
            n_tets=n_tets,
            feats=feats,
            cal=cal,
            t0=t0,
            direct_memory_certified=True,
            predicted=predicted,
        )

    ratio = predicted["ratio"]
    probe_used = False
    probe_work = 0
    probe_n_agg: Optional[int] = None
    probe_extra: Optional[float] = None
    if (
        policy == POLICY_ALG_PROBE
        and float(cal.probe_band_lo) <= ratio <= float(cal.probe_band_hi)
        and int(cal.probe_dof_lo) <= n_dofs < HARD_NO_FINE_DIRECT_DOFS
    ):
        work_units = int(feats.node_graph_nnz) + int(feats.n_free_nodes)
        if work_units <= int(cal.probe_work_cap):
            try:
                pr = _coarse_probe(feats, cal)
                probe_used = True
                probe_work = int(pr["work_units"])
                probe_n_agg = int(pr["n_agg"])
                probe_extra = float(pr["extra_ms"])
                ratio = predicted_ratio(feats, cal, extra_v06_ms=probe_extra)
                predicted["ratio"] = ratio
                predicted["v06"] = predicted["v06"] + probe_extra
            except Exception as exc:  # noqa: BLE001 - probe failure must not change safety
                probe_used = False
                predicted["probe_error"] = f"{type(exc).__name__}:{exc}"

    choose_ml = ratio < float(cal.tau_margin)
    return _decision(
        route=ROUTE_V06_MULTILEVEL if choose_ml else ROUTE_V05_DIRECT,
        policy=policy,
        reason="alg_cost_ratio_below_margin" if choose_ml else "fail_closed_to_incumbent_v05",
        n_free_dofs=n_dofs,
        n_tets=n_tets,
        feats=feats,
        cal=cal,
        t0=t0,
        direct_memory_certified=True,
        probe_used=probe_used,
        probe_work_units=probe_work,
        probe_n_agg=probe_n_agg,
        probe_extra_ms=probe_extra,
        predicted=predicted,
    )
