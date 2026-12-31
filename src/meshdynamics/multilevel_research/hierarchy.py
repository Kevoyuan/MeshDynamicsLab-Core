"""Elasticity-aware multilevel hierarchy for v0.6 (preconditioner-only coarse space).

Mathematical contract (see docs/v06_h0_execution.md sections 4.1-4.2):
- The coarse space lives EXCLUSIVELY inside the preconditioner M^{-1}.
- The fine operator used by the outer Krylov solver is always the exact unshifted tangent K(u).
- Near-nullspace is the 6 rigid-body modes of the DEFORMED configuration x = X + u, restricted
  to free nodes, orthonormalized per aggregate by rank-revealing SVD.
- Coarse operators are exact Galerkin products K_c = 0.5 (P^T K P + (P^T K P)^T).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

RBM_SIGMA_REL_TOL = 1.0e-6
DEFAULT_COARSE_MAX_DOFS = 2800
COARSE_PIVOT_RATIO_LIMIT = 1.0e12


def build_rbm_basis_free(coords_free: np.ndarray) -> np.ndarray:
    """Global rigid-body basis on free nodes: (3*n_fn, 6) with block rows [I | -[x]_x]."""
    x = np.asarray(coords_free, dtype=np.float64)
    n = int(x.shape[0])
    b = np.zeros((3 * n, 6), dtype=np.float64)
    b[0::3, 0] = 1.0
    b[1::3, 1] = 1.0
    b[2::3, 2] = 1.0
    b[1::3, 3] = -x[:, 2]
    b[2::3, 3] = x[:, 1]
    b[0::3, 4] = x[:, 2]
    b[2::3, 4] = -x[:, 0]
    b[0::3, 5] = -x[:, 1]
    b[1::3, 5] = x[:, 0]
    return b


def local_rbm_block(coords_local: np.ndarray) -> Tuple[np.ndarray, float]:
    """Local 3m x 6 rigid-body basis with centroid-normalized coordinates; returns (B, scale)."""
    c = np.asarray(coords_local, dtype=np.float64)
    ctr = c.mean(axis=0)
    d = c - ctr
    scale = float(np.max(np.linalg.norm(d, axis=1))) if c.shape[0] else 0.0
    scale = max(scale, 1.0e-12)
    t = d / scale
    m = int(t.shape[0])
    b = np.zeros((3 * m, 6), dtype=np.float64)
    b[0::3, 0] = 1.0
    b[1::3, 1] = 1.0
    b[2::3, 2] = 1.0
    b[1::3, 3] = -t[:, 2]
    b[2::3, 3] = t[:, 1]
    b[0::3, 4] = t[:, 2]
    b[2::3, 4] = -t[:, 0]
    b[0::3, 5] = -t[:, 1]
    b[1::3, 5] = t[:, 0]
    return b, scale


def aggregate_free_nodes(
    adj_csr: sparse.csr_matrix,
    K_csc: Optional[sparse.csc_matrix] = None,
    radius: int = 1,
    soc_theta: float = 0.0,
    min_merge_size: int = 2,
) -> Tuple[np.ndarray, int]:
    """Deterministic greedy aggregation in the given (RCM) node order.

    Returns (agg, n_agg) with agg[i] in [0, n_agg).
    """
    n = int(adj_csr.shape[0])
    indptr = adj_csr.indptr
    indices = adj_csr.indices
    agg = np.full(n, -1, dtype=np.int64)
    n_agg = 0
    in_ring = np.zeros(n, dtype=bool)

    # Phase 1: root-node rings.
    for i in range(n):
        if agg[i] >= 0:
            continue
        ring = [i]
        in_ring[i] = True
        frontier = [i]
        for _ in range(int(radius)):
            newf: List[int] = []
            for v in frontier:
                for k in range(indptr[v], indptr[v + 1]):
                    w = int(indices[k])
                    if not in_ring[w]:
                        in_ring[w] = True
                        newf.append(w)
            if not newf:
                break
            ring.extend(newf)
            frontier = newf
        for v in ring:
            if agg[v] < 0:
                agg[v] = n_agg
        n_agg += 1
        for v in ring:
            in_ring[v] = False

    # Phase 2: attach leftovers to the most-connected adjacent aggregate.
    for _pass in range(4):
        changed = False
        for i in range(n):
            if agg[i] >= 0:
                continue
            cnt: Dict[int, int] = {}
            for k in range(indptr[i], indptr[i + 1]):
                a = int(agg[indices[k]])
                if a >= 0:
                    cnt[a] = cnt.get(a, 0) + 1
            if cnt:
                best = max(sorted(cnt.items()), key=lambda kv: (kv[1], -kv[0]))[0]
                agg[i] = best
                changed = True
        if not changed:
            break
    for i in range(n):
        if agg[i] < 0:
            agg[i] = n_agg
            n_agg += 1

    # Phase 3: merge tiny aggregates into their strongest neighbour.
    counts = np.bincount(agg, minlength=n_agg)
    order = np.argsort(agg, kind="stable")
    starts = np.zeros(n_agg + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    for g in range(n_agg):
        if counts[g] > min_merge_size:
            continue
        members = order[starts[g]:starts[g + 1]]
        cnt = {}
        for v in members:
            for k in range(indptr[v], indptr[v + 1]):
                a = int(agg[indices[k]])
                if a >= 0 and a != g:
                    cnt[a] = cnt.get(a, 0) + 1
        if cnt:
            target = max(sorted(cnt.items()), key=lambda kv: (kv[1], -kv[0]))[0]
            agg[members] = target
            counts[target] += counts[g]
            counts[g] = 0

    uniq, inv = np.unique(agg, return_inverse=True)
    return np.ascontiguousarray(inv.astype(np.int64)), int(uniq.size)


def aggregate_adjacency(adj_csr: sparse.csr_matrix, agg: np.ndarray, n_agg: int) -> sparse.csr_matrix:
    """Aggregate-level adjacency graph induced by the fine node graph."""
    coo = adj_csr.tocoo()
    a = agg[coo.row]
    b = agg[coo.col]
    m = a != b
    g = sparse.coo_matrix(
        (np.ones(int(m.sum()), dtype=np.int8), (a[m], b[m])), shape=(n_agg, n_agg)
    ).tocsr()
    g.sum_duplicates()
    g.setdiag(0)
    g.eliminate_zeros()
    return g


def build_tentative_prolongator(
    coords_free: np.ndarray,
    agg: np.ndarray,
    n_agg: int,
    sigma_rel_tol: float = RBM_SIGMA_REL_TOL,
) -> Tuple[sparse.csc_matrix, List[np.ndarray], np.ndarray, float]:
    """Orthonormal block tentative prolongator P0 from per-aggregate deformed RBM bases.

    Returns (P0, r_blocks, col_offsets, mean_aggregate_scale). r_blocks[g] (k_g, 6) maps a global
    rigid-body coefficient vector to the coarse coefficients of aggregate g.
    """
    n_fn = int(coords_free.shape[0])
    order = np.argsort(agg, kind="stable")
    counts = np.bincount(agg, minlength=n_agg)
    starts = np.zeros(n_agg + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    r_blocks: List[np.ndarray] = []
    col_off = np.zeros(n_agg + 1, dtype=np.int64)
    scales: List[float] = []
    cur = 0
    for g in range(n_agg):
        idx = order[starts[g]:starts[g + 1]]
        b_loc, scale = local_rbm_block(coords_free[idx])
        scales.append(scale)
        u_mat, s_vals, vt = np.linalg.svd(b_loc, full_matrices=False)
        keep = s_vals > sigma_rel_tol * max(float(s_vals[0]), 1.0e-300)
        if not np.any(keep):
            keep[0] = True
        k = int(np.count_nonzero(keep))
        q = np.ascontiguousarray(u_mat[:, keep])
        r_blocks.append(np.ascontiguousarray(s_vals[keep][:, None] * vt[keep, :]))
        dof_rows = (3 * idx[:, None] + np.arange(3, dtype=np.int64)[None, :]).ravel()
        rows.append(np.repeat(dof_rows, k))
        cols.append(np.tile(np.arange(cur, cur + k, dtype=np.int64), dof_rows.size))
        vals.append(q.ravel())
        cur += k
        col_off[g + 1] = cur
    p0 = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(3 * n_fn, cur),
        dtype=np.float64,
    )
    return p0, r_blocks, col_off, float(np.mean(scales)) if scales else 0.0


def build_coarse_prolongator(
    r_blocks: List[np.ndarray],
    col_off: np.ndarray,
    agg1: np.ndarray,
    n_agg1: int,
    sigma_rel_tol: float = RBM_SIGMA_REL_TOL,
) -> sparse.csc_matrix:
    """Level-1 prolongator preserving the 6 global rigid-body modes across super-aggregates."""
    n_c = int(col_off[-1])
    order = np.argsort(agg1, kind="stable")
    counts = np.bincount(agg1, minlength=n_agg1)
    starts = np.zeros(n_agg1 + 1, dtype=np.int64)
    np.cumsum(counts, out=starts[1:])
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    vals: List[np.ndarray] = []
    cur = 0
    for g in range(n_agg1):
        members = order[starts[g]:starts[g + 1]]
        m_mat = np.vstack([r_blocks[int(a)] for a in members])
        u_mat, s_vals, _vt = np.linalg.svd(m_mat, full_matrices=False)
        keep = s_vals > sigma_rel_tol * max(float(s_vals[0]), 1.0e-300)
        if not np.any(keep):
            keep[0] = True
        k = int(np.count_nonzero(keep))
        q = np.ascontiguousarray(u_mat[:, keep])
        dof_rows = np.concatenate(
            [np.arange(int(col_off[int(a)]), int(col_off[int(a) + 1]), dtype=np.int64) for a in members]
        )
        rows.append(np.repeat(dof_rows, k))
        cols.append(np.tile(np.arange(cur, cur + k, dtype=np.int64), dof_rows.size))
        vals.append(q.ravel())
        cur += k
    return sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_c, cur),
        dtype=np.float64,
    )


def block_diag_csr(inv_blks: np.ndarray) -> sparse.csr_matrix:
    """Materialize 3x3 nodal block-diagonal inverse as a sparse matrix (n x n)."""
    n_fn = int(inv_blks.shape[0])
    n = 3 * n_fn
    j = np.repeat(np.arange(n_fn, dtype=np.int64), 9)
    i = np.tile(np.repeat(np.arange(3, dtype=np.int64), 3), n_fn)
    c = np.tile(np.arange(3, dtype=np.int64), 3 * n_fn)
    rows = 3 * j + i
    cols = 3 * j + c
    return sparse.csr_matrix((inv_blks.reshape(-1), (rows, cols)), shape=(n, n), dtype=np.float64)


def smooth_prolongator(
    k_csc: sparse.csc_matrix, p0: sparse.csc_matrix, inv_blks: np.ndarray, omega: float
) -> sparse.csc_matrix:
    """P = (I - omega D_blk^{-1} K) P0 (one Jacobi-prolongation smoothing step)."""
    d_inv = block_diag_csr(inv_blks)
    kp = k_csc @ p0
    p = p0 - omega * (d_inv @ kp)
    return p.tocsc()


def galerkin_coarse(k_csc: sparse.csc_matrix, p: sparse.csc_matrix) -> sparse.csc_matrix:
    """Exact symmetric Galerkin coarse operator K_c = 0.5 (P^T K P + (P^T K P)^T)."""
    kc = (p.T @ (k_csc @ p)).tocsc()
    kc = (0.5 * (kc + kc.T)).tocsc()
    kc.sort_indices()
    return kc


def factor_coarse(
    kc: sparse.csc_matrix, stats: Optional[Dict[str, Any]] = None
) -> Tuple[Optional[Any], bool, int]:
    """Factorize the coarsest operator with pivot/conditioning guards.

    Regularization (preconditioner-only shift) is applied ONLY if factorization fails or the
    pivot spread indicates catastrophic ill-conditioning.
    """
    st = stats if stats is not None else {}
    st.setdefault("coarse_reg_count", 0)
    attempts: List[Tuple[sparse.csc_matrix, float]] = [(kc, 0.01), (kc, 1.0)]
    diag_abs = np.maximum(np.abs(kc.diagonal()), 1.0e-8)
    for eps in (1.0e-6, 1.0e-4):
        shifted = (kc + sparse.diags(eps * diag_abs, format="csc")).tocsc()
        attempts.append((shifted, 1.0))
    for attempt_idx, (mat, thresh) in enumerate(attempts):
        if attempt_idx >= 2:
            st["coarse_reg_count"] = int(st["coarse_reg_count"]) + 1
        try:
            lu = splu(mat, permc_spec="COLAMD", diag_pivot_thresh=thresh)
        except Exception:
            continue
        try:
            u_diag = np.abs(lu.U.diagonal())
            u_diag = u_diag[u_diag > 0.0]
            if u_diag.size == 0:
                continue
            ratio = float(u_diag.max() / max(u_diag.min(), 1.0e-300))
            probe = lu.solve(np.ones(mat.shape[0], dtype=np.float64))
            if not np.all(np.isfinite(probe)):
                continue
            if ratio > COARSE_PIVOT_RATIO_LIMIT and mat is kc:
                st["coarse_reg_count"] = int(st["coarse_reg_count"]) + 1
                continue
        except Exception:
            continue
        return lu, True, int(lu.nnz)
    return None, False, 0


@dataclass
class HierarchyStats:
    n_levels: int = 2
    n_aggregates: int = 0
    coarse_dofs: int = 0
    coarse_nnz: int = 0
    coarse_lu_nnz: int = 0
    coarsest_dofs: int = 0
    operator_complexity: float = 1.0
    prolongator_nnz: int = 0
    mean_aggregate_scale: float = 0.0
    prolongator_smoothed: bool = True
    radius: int = 1
    extra: Dict[str, Any] = field(default_factory=dict)


class MultilevelHierarchy:
    """2-level (or 3-level) smoothed-aggregation V-cycle with exact Galerkin coarse solves."""

    def __init__(self) -> None:
        self.k0: Optional[sparse.csc_matrix] = None
        self.p0: Optional[sparse.csc_matrix] = None
        self.kc: Optional[sparse.csc_matrix] = None
        self.p1: Optional[sparse.csc_matrix] = None
        self.kc2: Optional[sparse.csc_matrix] = None
        self.lu_c: Optional[Any] = None
        self.lu_c2: Optional[Any] = None
        self.smoother: Any = None
        self.smoother1: Any = None
        self.mv: Any = None
        self.stats = HierarchyStats()
        self.r_blocks: List[np.ndarray] = []
        self.col_off: Optional[np.ndarray] = None
        self.agg: Optional[np.ndarray] = None
        self.n_agg: int = 0
        self.coords_at_build: Optional[np.ndarray] = None

    @classmethod
    def build(
        cls,
        k_csc: sparse.csc_matrix,
        coords_free: np.ndarray,
        agg: np.ndarray,
        n_agg: int,
        inv_blks: np.ndarray,
        *,
        smoother_factory: Any,
        omega: float,
        allow_prolongator_smoothing: bool = True,
        n_c_max: int = DEFAULT_COARSE_MAX_DOFS,
        radius: int = 1,
        adj_csr: Optional[sparse.csr_matrix] = None,
        coarse_adj: Optional[sparse.csr_matrix] = None,
        sigma_rel_tol: float = RBM_SIGMA_REL_TOL,
        stats_sink: Optional[Dict[str, Any]] = None,
    ) -> "MultilevelHierarchy":
        h = cls()
        h.k0 = k_csc
        h.agg = agg
        h.n_agg = int(n_agg)
        h.coords_at_build = np.array(coords_free, dtype=np.float64, copy=True)
        p0, r_blocks, col_off, scale = build_tentative_prolongator(
            coords_free, agg, n_agg, sigma_rel_tol=sigma_rel_tol
        )
        h.r_blocks = r_blocks
        h.col_off = col_off
        h.stats.mean_aggregate_scale = scale
        h.stats.radius = int(radius)
        h.stats.n_aggregates = int(n_agg)
        if allow_prolongator_smoothing and omega > 0.0:
            p = smooth_prolongator(k_csc, p0, inv_blks, omega)
            h.stats.prolongator_smoothed = True
        else:
            p = p0
            h.stats.prolongator_smoothed = False
        h.p0 = p
        h.stats.prolongator_nnz = int(p.nnz)
        kc = galerkin_coarse(k_csc, p)
        h.kc = kc
        h.stats.coarse_dofs = int(kc.shape[0])
        h.stats.coarse_nnz = int(kc.nnz)

        kc2 = None
        need_third = kc.shape[0] > int(n_c_max)
        if need_third:
            if coarse_adj is None:
                if adj_csr is None:
                    raise ValueError("3-level hierarchy requires adjacency graph")
                coarse_adj = aggregate_adjacency(adj_csr, agg, n_agg)
            agg1, n_agg1 = aggregate_free_nodes(coarse_adj, radius=1)
            p1 = build_coarse_prolongator(r_blocks, col_off, agg1, n_agg1, sigma_rel_tol=sigma_rel_tol)
            kc2 = galerkin_coarse(kc, p1)
            lu2, ok2, nnz2 = factor_coarse(kc2, stats_sink)
            if not ok2:
                # Fall back to a direct solve on level 1 if level 2 cannot be factored safely.
                lu2, ok2, nnz2 = None, False, 0
            h.p1 = p1
            h.kc2 = kc2
            h.lu_c2 = lu2
            h.stats.n_levels = 3
            h.stats.coarsest_dofs = int(kc2.shape[0])
            h.stats.extra["n_agg1"] = int(n_agg1)
            h.stats.extra["coarsest_lu_nnz"] = int(nnz2)
            if ok2:
                h.smoother1 = _JacobiSmoother(kc)
                h.stats.coarse_lu_nnz = int(nnz2)
            else:
                lu1, ok1, nnz1 = factor_coarse(kc, stats_sink)
                h.lu_c = lu1
                h.p1 = None
                h.kc2 = None
                h.stats.n_levels = 2
                h.stats.coarsest_dofs = int(kc.shape[0])
                h.stats.coarse_lu_nnz = int(nnz1)
        else:
            lu, ok, nnz = factor_coarse(kc, stats_sink)
            if not ok:
                raise RuntimeError("coarse factorization failed")
            h.lu_c = lu
            h.stats.coarse_lu_nnz = int(nnz)
            h.stats.coarsest_dofs = int(kc.shape[0])

        h.mv = k_csc.dot
        h.smoother = smoother_factory(k_csc, k_csc.dot)
        nnz_total = float(k_csc.nnz) + float(kc.nnz) + (float(kc2.nnz) if kc2 is not None else 0.0)
        h.stats.operator_complexity = nnz_total / max(float(k_csc.nnz), 1.0)
        return h

    def set_fine_operator(self, matvec: Any, inv_blks: Optional[np.ndarray] = None,
                           rho_safe: float = 0.0) -> None:
        """Point the fine-level smoother at the CURRENT tangent action (hierarchy reuse)."""
        self.mv = matvec
        if inv_blks is not None:
            self.smoother.set_operator(matvec, inv_blks, rho_safe)
        else:
            self.smoother.set_operator(matvec)

    def apply(self, r: np.ndarray) -> np.ndarray:
        """One symmetric V-cycle: x ~= M^{-1} r."""
        x = self.smoother.pre(r)
        res = r - self.mv(x)
        rc = self.p0.T @ res
        if self.p1 is None or self.lu_c2 is None:
            ec = self.lu_c.solve(rc)
        else:
            ec = self._apply_level1(rc)
        x = x + self.p0 @ ec
        x = self.smoother.post(r, x)
        return x

    def _apply_level1(self, rc: np.ndarray) -> np.ndarray:
        xc = self.smoother1.pre(rc)
        res = rc - self.kc @ xc
        rc2 = self.p1.T @ res
        ec2 = self.lu_c2.solve(rc2)
        xc = xc + self.p1 @ ec2
        return self.smoother1.post(rc, xc)


class _JacobiSmoother:
    """Damped point-Jacobi smoother (symmetric pre/post) used only on intermediate levels."""

    def __init__(self, a_mat: sparse.csc_matrix, weight: float = 0.6) -> None:
        self.a = a_mat
        d = a_mat.diagonal()
        d = np.where(np.abs(d) > 1.0e-30, d, 1.0)
        self.inv_d = 1.0 / d
        self.w = float(weight)

    def pre(self, r: np.ndarray) -> np.ndarray:
        return self.w * self.inv_d * r

    def post(self, r: np.ndarray, x: np.ndarray) -> np.ndarray:
        return x + self.w * self.inv_d * (r - self.a @ x)
