"""Cheap O(E+N) observable problem features for the v0.7 P0 adaptive route selector.

Strictly physical inputs only (ExplicitMeshProblem arrays): no case IDs, seeds, reference
data, filenames, hidden metadata, or wall-clock timing ever enter a feature or a decision.

Cost: one free-node adjacency build + one RCM ordering + O(nnz) bandwidth reduction plus a
3-column SVD of the centred free coordinates. No CSC scatter, no ExplicitMeshCache, no
factorisation, no solve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ..general_mesh_research.contract import ExplicitMeshProblem
from ..general_mesh_research.g1_cache import compute_node_graph_csr
from ..general_mesh_research.g1_mechanisms import DIRECT_LU_MAX_DOFS

HARD_NO_FINE_DIRECT_DOFS = int(DIRECT_LU_MAX_DOFS)  # 24000 free DOFs
LU_NNZ_PROJECTION_FACTOR = 0.45
LU_MB_PER_NNZ = 24.0e-6
_SVD_PRODUCT_FLOOR = 1.0e-30


class FeatureExtractionError(RuntimeError):
    """Raised when cheap observable features cannot be certified (fail-closed trigger)."""


@dataclass(frozen=True)
class ProblemFeatures:
    """Deterministic, ID-free observable features of one explicit mesh problem."""

    n_nodes: int
    n_tets: int
    n_free_nodes: int
    n_free_dofs: int
    n_load_steps: int
    graph_built: bool
    node_graph_nnz: int
    m_k_nnz: float
    b_rms: float
    b_90: float
    b_max: float
    b_rms_dofs: float
    b_max_dofs: float
    gamma_nu: float
    alpha_geom: float
    eta_load: float
    mu_pa: float
    projected_lu_mb: float
    node_graph: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_nodes": int(self.n_nodes),
            "n_tets": int(self.n_tets),
            "n_free_nodes": int(self.n_free_nodes),
            "n_free_dofs": int(self.n_free_dofs),
            "n_load_steps": int(self.n_load_steps),
            "graph_built": bool(self.graph_built),
            "node_graph_nnz": int(self.node_graph_nnz),
            "m_k_nnz": float(self.m_k_nnz),
            "b_rms": float(self.b_rms),
            "b_90": float(self.b_90),
            "b_max": float(self.b_max),
            "b_rms_dofs": float(self.b_rms_dofs),
            "b_max_dofs": float(self.b_max_dofs),
            "gamma_nu": float(self.gamma_nu),
            "alpha_geom": float(self.alpha_geom),
            "eta_load": float(self.eta_load),
            "mu_pa": float(self.mu_pa),
            "projected_lu_mb": float(self.projected_lu_mb),
        }


def _node_bandwidths(adj: Any, n_fn: int) -> np.ndarray:
    """Per-node maximum |position difference| to any neighbour in the RCM order."""
    perm = np.asarray(reverse_cuthill_mckee(adj, symmetric_mode=True), dtype=np.int64)
    if perm.size != n_fn:
        raise FeatureExtractionError(f"rcm_permutation_size_mismatch:{perm.size}!={n_fn}")
    pos = np.empty(n_fn, dtype=np.int64)
    pos[perm] = np.arange(n_fn, dtype=np.int64)
    indptr = np.asarray(adj.indptr, dtype=np.int64)
    indices = np.asarray(adj.indices, dtype=np.int64)
    rows = np.repeat(np.arange(n_fn, dtype=np.int64), np.diff(indptr))
    if rows.size != indices.size:
        raise FeatureExtractionError("node_graph_structure_inconsistent")
    d = np.abs(pos[indices] - pos[rows]).astype(np.float64)
    b_i = np.zeros(n_fn, dtype=np.float64)
    np.maximum.at(b_i, rows, d)
    if not np.all(np.isfinite(b_i)):
        raise FeatureExtractionError("nonfinite_node_bandwidth")
    return b_i


def extract_problem_features(
    problem: ExplicitMeshProblem,
    *,
    keep_graph: bool = False,
    force_graph: bool = False,
) -> ProblemFeatures:
    """Extract cheap observable features; raises FeatureExtractionError when uncertifiable.

    At or above HARD_NO_FINE_DIRECT_DOFS the node graph is intentionally NOT built (the route
    is hard-forced to multilevel there), unless force_graph=True (offline calibration only).
    """
    coords = np.asarray(problem.coordinates_m, dtype=np.float64)
    cells = np.asarray(problem.tetra_cells, dtype=np.int64)
    clamped = np.asarray(problem.clamped_nodes, dtype=np.bool_)
    n_nodes = int(coords.shape[0])
    n_tets = int(cells.shape[0])
    free = np.flatnonzero(~clamped)
    n_fn = int(free.size)
    n_dofs = 3 * n_fn
    n_steps = max(len(problem.load_schedule) - 1, 1)

    nu = float(problem.poissons_ratio)
    e_pa = float(problem.youngs_modulus_pa)
    if not (math.isfinite(nu) and math.isfinite(e_pa)) or e_pa <= 0.0 or not (-0.5 < nu < 0.5):
        raise FeatureExtractionError(f"invalid_material:e={e_pa},nu={nu}")
    mu = e_pa / (2.0 * (1.0 + nu))
    gamma_nu = 2.0 * nu / (1.0 - 2.0 * nu)

    if n_fn == 0:
        raise FeatureExtractionError("no_free_nodes")

    cf = coords[free] - coords[free].mean(axis=0, keepdims=True)
    if not np.all(np.isfinite(cf)):
        raise FeatureExtractionError("nonfinite_free_coordinates")
    sv = np.linalg.svd(cf, compute_uv=False)
    if sv.size < 3 or not np.all(np.isfinite(sv)):
        raise FeatureExtractionError("svd_failed")
    s1, s2, s3 = float(sv[0]), float(sv[1]), float(sv[2])
    prod = s2 * s3
    if prod <= _SVD_PRODUCT_FLOOR or s1 <= 0.0:
        raise FeatureExtractionError(f"degenerate_geometry_singular_values:{sv.tolist()}")
    alpha_geom = s1 / math.sqrt(prod)
    f_free = np.asarray(problem.nodal_peak_forces_n, dtype=np.float64)[free]
    f_norm = float(np.linalg.norm(f_free))
    if not math.isfinite(f_norm):
        raise FeatureExtractionError("nonfinite_nodal_forces")
    eta_load = f_norm / (mu * max(prod, 1.0e-12))
    if not math.isfinite(eta_load) or not math.isfinite(alpha_geom):
        raise FeatureExtractionError("nonfinite_derived_features")

    build = force_graph or (n_dofs < HARD_NO_FINE_DIRECT_DOFS)
    if not build:
        return ProblemFeatures(
            n_nodes=n_nodes,
            n_tets=n_tets,
            n_free_nodes=n_fn,
            n_free_dofs=n_dofs,
            n_load_steps=n_steps,
            graph_built=False,
            node_graph_nnz=0,
            m_k_nnz=0.0,
            b_rms=0.0,
            b_90=0.0,
            b_max=0.0,
            b_rms_dofs=0.0,
            b_max_dofs=0.0,
            gamma_nu=gamma_nu,
            alpha_geom=alpha_geom,
            eta_load=eta_load,
            mu_pa=mu,
            projected_lu_mb=0.0,
            node_graph=None,
        )

    # Canonical relabelling before RCM so bandwidth statistics do not depend on node
    # numbering (permutation invariance). A degree-primary canonical order was measured to
    # degrade cost-model fidelity; this coordinate-lexicographic order is the calibrated one.
    # Residual rotation sensitivity is measured and documented (route is tested invariant).
    canon = np.lexsort((cf[:, 2], cf[:, 1], cf[:, 0]))
    adj = compute_node_graph_csr(n_nodes, cells, free[canon])
    b_i = _node_bandwidths(adj, n_fn)
    b_rms = float(math.sqrt(float(np.mean(b_i * b_i))))
    b_90 = float(np.percentile(b_i, 90.0))
    b_max = float(np.max(b_i))
    b_rms_dofs = 3.0 * b_rms
    b_max_dofs = 3.0 * b_max
    projected_lu_mb = LU_MB_PER_NNZ * LU_NNZ_PROJECTION_FACTOR * float(n_dofs) * max(b_max_dofs, 1.0)
    if not (math.isfinite(b_rms) and math.isfinite(b_max) and b_max > 0.0):
        raise FeatureExtractionError("degenerate_node_graph")
    return ProblemFeatures(
        n_nodes=n_nodes,
        n_tets=n_tets,
        n_free_nodes=n_fn,
        n_free_dofs=n_dofs,
        n_load_steps=n_steps,
        graph_built=True,
        node_graph_nnz=int(adj.nnz),
        m_k_nnz=9.0 * float(adj.nnz),
        b_rms=b_rms,
        b_90=b_90,
        b_max=b_max,
        b_rms_dofs=b_rms_dofs,
        b_max_dofs=b_max_dofs,
        gamma_nu=gamma_nu,
        alpha_geom=alpha_geom,
        eta_load=eta_load,
        mu_pa=mu,
        projected_lu_mb=projected_lu_mb,
        node_graph=adj if keep_graph else None,
    )
