"""G1 cold-per-call mesh cache with fill-reducing node ordering and exact matrix-free tangent action.

Mathematically preserves the exact v0.4/v0.5 compressible neo-Hookean P1 tetrahedron continuum law
while providing:
1. Direct-in-permuted-order CSC assembly via node-level Reverse Cuthill-McKee (RCM) ordering
   (zero runtime K[p][:, p] or vector permutation copies; mathematically equivalent P K P^T).
2. Pre-concatenated int32 scatter slots and reusable value buffer for upper-triangular symmetric assembly.
3. Deformation-state reuse (F^{-T}, c1 = lam*log(J) - mu) across residual -> tangent / matrix-free action.
4. Exact matrix-free element tangent-vector product K(u)v (machine-precision match to K_csc @ v).
5. Nodal 3x3 diagonal block extraction and inertial nested dissection ordering (for ablations/probes).

Strictly operates on ExplicitMeshProblem physical arrays only (zero case_id/seed/ref access).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from ..nonlinear_fem import _det_and_inv_t_3x3
from ..solver_research.candidate import _UPPER_PAIRS
from .contract import ExplicitMeshProblem
from .reference import ExplicitMeshCache


def compute_node_graph_csr(
    n_nodes: int,
    cells: np.ndarray,
    free_nodes_orig: np.ndarray,
) -> sparse.csr_matrix:
    """Build symmetric free-node adjacency graph directly from tetrahedron connectivity."""
    n_fn = int(free_nodes_orig.size)
    n2f = np.full(n_nodes, -1, dtype=np.int64)
    n2f[free_nodes_orig] = np.arange(n_fn, dtype=np.int64)
    ef = n2f[cells]  # (E, 4)
    rr = np.repeat(ef, 4, axis=1).ravel()
    cc = np.tile(ef, (1, 4)).ravel()
    mask = (rr >= 0) & (cc >= 0)
    g_adj = sparse.coo_matrix(
        (np.ones(int(mask.sum()), dtype=np.int8), (rr[mask], cc[mask])),
        shape=(n_fn, n_fn),
    ).tocsr()
    g_adj.sum_duplicates()
    return g_adj


def inertial_nested_dissection_order(
    coords_free: np.ndarray,
    adj_csr: sparse.csr_matrix,
    min_size: int = 48,
) -> np.ndarray:
    """Recursive inertial coordinate bisection with vertex-separator ordering (exploratory baseline)."""
    n = int(coords_free.shape[0])

    def _rec(nodes: np.ndarray) -> np.ndarray:
        m = int(nodes.size)
        if m <= min_size:
            return nodes
        pts = coords_free[nodes]
        ctr = pts - pts.mean(axis=0, keepdims=True)
        cov = ctr.T @ ctr
        _, vecs = np.linalg.eigh(cov)
        proj = ctr @ vecs[:, 2]
        med = float(np.median(proj))
        left_mask = proj <= med
        if left_mask.all() or (~left_mask).all():
            order = np.argsort(proj)
            left_mask = np.zeros(m, dtype=np.bool_)
            left_mask[order[: m // 2]] = True
        left = nodes[left_mask]
        right = nodes[~left_mask]
        in_right = np.zeros(n, dtype=np.int8)
        in_right[right] = 1
        sep_local = (adj_csr[left] @ in_right) > 0
        sep = left[sep_local]
        left_pure = left[~sep_local]
        if left_pure.size == 0 or right.size == 0:
            return nodes
        return np.concatenate([_rec(left_pure), _rec(right), sep])

    return _rec(np.arange(n, dtype=np.int64))


class ReorderedMeshCache:
    """Cold-per-call mesh cache with optional fill-reducing node ordering & exact matrix-free action."""

    def __init__(
        self,
        problem: ExplicitMeshProblem,
        *,
        ordering: str = "rcm",
        build_csc_scatter: bool = True,
    ) -> None:
        if ordering not in ("none", "rcm", "inertial_nd"):
            raise ValueError(f"Unsupported ordering: {ordering}")
        base = ExplicitMeshCache.from_problem(problem, include_coo_scatter=False)
        self.ordering = ordering
        self.n_nodes = int(base.n_nodes)
        self.n_tets = int(base.n_tets)
        self.n_dofs = int(base.n_dofs)
        self.cells = np.ascontiguousarray(base.mesh.tetra_cells, dtype=np.int64)
        self.ref_grads = np.ascontiguousarray(base.ref_grads, dtype=np.float64)
        self.ref_volumes = np.ascontiguousarray(base.ref_volumes, dtype=np.float64)
        self.ref_grads_vol = np.ascontiguousarray(
            self.ref_grads * self.ref_volumes[:, None, None], dtype=np.float64
        )
        self.dot_GG_vol = np.ascontiguousarray(
            base.dot_GG * self.ref_volumes[:, None, None], dtype=np.float64
        )
        self.force_scatter_idx = np.ascontiguousarray(base.force_scatter_idx, dtype=np.int64)
        self.fixed_dofs = np.ascontiguousarray(base.fixed_dofs, dtype=np.int64)

        free_nodes_orig = np.flatnonzero(~problem.clamped_nodes)
        n_fn = int(free_nodes_orig.size)
        self.n_free_nodes = n_fn
        self.n_free = 3 * n_fn

        if ordering == "rcm" and n_fn > 1:
            g_adj = compute_node_graph_csr(self.n_nodes, self.cells, free_nodes_orig)
            perm_n = reverse_cuthill_mckee(g_adj, symmetric_mode=True)
            free_nodes = free_nodes_orig[perm_n]
        elif ordering == "inertial_nd" and n_fn > 1:
            g_adj = compute_node_graph_csr(self.n_nodes, self.cells, free_nodes_orig)
            perm_n = inertial_nested_dissection_order(problem.coordinates_m[free_nodes_orig], g_adj)
            free_nodes = free_nodes_orig[perm_n]
        else:
            free_nodes = free_nodes_orig

        # Permuted free-node ordering: solver DOF i maps directly to physical DOF self.free_dofs[i].
        self.free_nodes = np.ascontiguousarray(free_nodes, dtype=np.int64)
        self.free_dofs = np.ascontiguousarray(
            (3 * free_nodes[:, None] + np.arange(3, dtype=np.int64)[None, :]).ravel(),
            dtype=np.int64,
        )
        self.node_to_fnode = np.full(self.n_nodes, -1, dtype=np.int64)
        self.node_to_fnode[free_nodes] = np.arange(n_fn, dtype=np.int64)
        self._e_fnodes = np.ascontiguousarray(self.node_to_fnode[self.cells], dtype=np.int64)
        self._dv_buf = np.zeros(self.n_dofs, dtype=np.float64)

        self.csc_nnz = 0
        self.csc_indptr: Optional[np.ndarray] = None
        self.csc_indices: Optional[np.ndarray] = None
        self.k_csc: Optional[sparse.csc_matrix] = None
        self._all_slots: Optional[np.ndarray] = None
        self._val_buf: Optional[np.ndarray] = None
        self._pair_meta: List[Tuple[int, int, bool, np.ndarray, int, int, int, int]] = []

        if build_csc_scatter:
            self._init_csc_scatter()

    def _init_csc_scatter(self) -> None:
        n_fn = self.n_free_nodes
        e_fnodes = self._e_fnodes
        n_rr = np.repeat(e_fnodes, 4, axis=1).ravel()
        n_cc = np.tile(e_fnodes, (1, 4)).ravel()
        n_valid = (n_rr >= 0) & (n_cc >= 0)
        n_keys = n_cc[n_valid] * np.int64(n_fn) + n_rr[n_valid]
        uniq_nkeys, n_inv = np.unique(n_keys, return_inverse=True)
        uniq_ncols = uniq_nkeys // np.int64(n_fn)
        uniq_nrows = uniq_nkeys % np.int64(n_fn)

        col_node_counts = np.bincount(uniq_ncols, minlength=n_fn)
        indptr = np.zeros(self.n_free + 1, dtype=np.int32)
        np.cumsum(np.repeat(col_node_counts * 3, 3), out=indptr[1:])
        self.csc_nnz = int(indptr[-1])
        self.csc_indptr = indptr

        col_dof_starts = indptr[::3][:-1]
        col_starts_n = np.zeros(n_fn + 1, dtype=np.int64)
        np.cumsum(col_node_counts, out=col_starts_n[1:])
        pair_pos_in_col = np.arange(uniq_nkeys.size, dtype=np.int64) - col_starts_n[uniq_ncols]
        pair_base_slot = col_dof_starts[uniq_ncols].astype(np.int64)
        col_len_3 = (col_node_counts[uniq_ncols] * 3).astype(np.int64)

        indices = np.empty(self.csc_nnz, dtype=np.int32)
        row_dof_base = (3 * uniq_nrows).astype(np.int32)
        for j in range(3):
            col_off = pair_base_slot + j * col_len_3 + 3 * pair_pos_in_col
            indices[col_off + 0] = row_dof_base + 0
            indices[col_off + 1] = row_dof_base + 1
            indices[col_off + 2] = row_dof_base + 2
        self.csc_indices = indices
        self.k_csc = sparse.csc_matrix(
            (np.zeros(self.csc_nnz, dtype=np.float64), self.csc_indices, self.csc_indptr),
            shape=(self.n_free, self.n_free),
            dtype=np.float64,
        )

        # Pre-concatenated int32 scatter slots for all 10 upper-triangular node pairs + symmetric mirrors.
        n_pair_id_ab = np.full((self.n_tets, 4, 4), -1, dtype=np.int64)
        n_pair_id_ab.reshape(-1)[n_valid] = n_inv
        all_slots: List[np.ndarray] = []
        pair_meta: List[Tuple[int, int, bool, np.ndarray, int, int, int, int]] = []
        cur = 0
        for a, b in _UPPER_PAIRS:
            p_ab = n_pair_id_ab[:, a, b]
            valid = p_ab >= 0
            pp = p_ab[valid]
            p_base = pair_base_slot[pp] + 3 * pair_pos_in_col[pp]
            p_c3 = col_len_3[pp]
            s_ab = np.empty((pp.size, 9), dtype=np.int32)
            for i in range(3):
                for j in range(3):
                    s_ab[:, 3 * i + j] = (p_base + j * p_c3 + i).astype(np.int32)
            n_v = int(s_ab.size)
            all_slots.append(s_ab.ravel())
            if a == b:
                pair_meta.append((a, b, True, valid, cur, cur + n_v, -1, -1))
                cur += n_v
            else:
                p_ba = n_pair_id_ab[:, b, a][valid]
                pb_base = pair_base_slot[p_ba] + 3 * pair_pos_in_col[p_ba]
                pb_c3 = col_len_3[p_ba]
                s_ba = np.empty((p_ba.size, 9), dtype=np.int32)
                for i in range(3):
                    for j in range(3):
                        s_ba[:, 3 * i + j] = (pb_base + i * pb_c3 + j).astype(np.int32)
                all_slots.append(s_ba.ravel())
                pair_meta.append((a, b, False, valid, cur, cur + n_v, cur + n_v, cur + 2 * n_v))
                cur += 2 * n_v
        self._all_slots = np.concatenate(all_slots) if all_slots else np.empty(0, dtype=np.int32)
        self._val_buf = np.empty(cur, dtype=np.float64)
        self._pair_meta = pair_meta

    def energy_and_force_with_state(
        self,
        u_m: np.ndarray,
        mu: float,
        lam: float,
    ) -> Tuple[float, np.ndarray, float, bool, Optional[Tuple[np.ndarray, np.ndarray]]]:
        """Exact neo-Hookean energy, internal force (3N,), min J, ok, and reusable (F^{-T}, c1)."""
        u = u_m.reshape(self.n_nodes, 3)
        if not np.all(np.isfinite(u)):
            return float("nan"), np.full(self.n_dofs, np.nan), float("nan"), False, None
        u_elem = u[self.cells]
        f_mat = np.matmul(u_elem.transpose(0, 2, 1), self.ref_grads)
        f_mat[:, 0, 0] += 1.0
        f_mat[:, 1, 1] += 1.0
        f_mat[:, 2, 2] += 1.0
        j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
        min_j = float(j_det.min())
        if not np.isfinite(min_j) or not np.all(np.isfinite(j_det)) or min_j <= 0.0:
            return float("inf"), np.full(self.n_dofs, np.nan), min_j, False, None

        log_j = np.log(j_det)
        f_flat = f_mat.reshape(self.n_tets, 9)
        i1 = np.sum(f_flat * f_flat, axis=1)
        w_elem = 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j * log_j)
        energy = float(np.dot(self.ref_volumes, w_elem))

        c1_e = lam * log_j - mu
        p_mat = mu * f_mat + c1_e[:, None, None] * f_inv_t
        f_int_elem = np.matmul(self.ref_grads_vol, p_mat.transpose(0, 2, 1))
        f_int = np.bincount(self.force_scatter_idx, weights=f_int_elem.ravel(), minlength=self.n_dofs)
        ok = bool(np.isfinite(energy) and np.all(np.isfinite(f_int)))
        return energy, f_int, min_j, ok, (f_inv_t, c1_e) if ok else None

    def assemble_tangent_from_state(
        self,
        state_tuple: Tuple[np.ndarray, np.ndarray],
        mu: float,
        lam: float,
    ) -> Tuple[sparse.csc_matrix, bool]:
        """Assemble exact consistent tangent K_ff directly in permuted CSC order reusing (F^{-T}, c1)."""
        assert self.k_csc is not None and self._all_slots is not None and self._val_buf is not None
        f_inv_t, c1_e = state_tuple
        vols = self.ref_volumes
        g = np.matmul(self.ref_grads, f_inv_t.transpose(0, 2, 1))  # (E, 4, 3)
        vc1 = vols * c1_e
        vlam = vols * lam
        buf = self._val_buf

        for a, b, is_diag, valid, i0, i1, i2, i3 in self._pair_meta:
            ga = g[:, a, :]
            gb = g[:, b, :]
            blk = (
                vlam[:, None, None] * (ga[:, :, None] * gb[:, None, :])
                - vc1[:, None, None] * (gb[:, :, None] * ga[:, None, :])
            )
            d_val = mu * self.dot_GG_vol[:, a, b]
            blk[:, 0, 0] += d_val
            blk[:, 1, 1] += d_val
            blk[:, 2, 2] += d_val
            v_ab = blk.reshape(self.n_tets, 9)[valid].ravel()
            buf[i0:i1] = v_ab
            if not is_diag:
                buf[i2:i3] = v_ab

        self.k_csc.data = np.bincount(self._all_slots, weights=buf, minlength=self.csc_nnz)
        ok = bool(np.all(np.isfinite(self.k_csc.data)))
        return self.k_csc, ok

    def make_matrix_free_matvec(
        self,
        state_tuple: Tuple[np.ndarray, np.ndarray],
        mu: float,
        lam: float,
        mu_dot_gg_vol: Optional[np.ndarray] = None,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Build exact matrix-free operator v -> K_ff(u) v directly in permuted free-DOF space.

        Uses exact directional derivative of compressible neo-Hookean Piola stress:
            (K v)_a = mu * vol * sum_b (G_a . G_b) v_b
                    + lam * vol * g_a * (sum_b g_b . v_b)
                    - c1 * vol * sum_b (g_b (x) g_a) v_b
        with g_a = F^{-T} G_a. Matches assembled K_csc @ v to ~1e-15 relative precision.
        """
        f_inv_t, c1_e = state_tuple
        vols = self.ref_volumes
        g_cur = np.ascontiguousarray(np.matmul(self.ref_grads, f_inv_t.transpose(0, 2, 1)))
        g_cur_t = np.ascontiguousarray(g_cur.transpose(0, 2, 1))
        lam_v_g = np.ascontiguousarray((lam * vols)[:, None, None] * g_cur)
        c1_v_g = np.ascontiguousarray((c1_e * vols)[:, None, None] * g_cur)
        m_gg = mu_dot_gg_vol if mu_dot_gg_vol is not None else np.ascontiguousarray(mu * self.dot_GG_vol)
        dv_buf = self._dv_buf
        free = self.free_dofs
        cells = self.cells
        f_idx = self.force_scatter_idx
        n_nodes = self.n_nodes
        n_dofs = self.n_dofs

        def _matvec(vf: np.ndarray) -> np.ndarray:
            dv_buf[:] = 0.0
            dv_buf[free] = vf
            dv_e = dv_buf.reshape(n_nodes, 3)[cells]  # (E, 4, 3)
            df_e = np.matmul(m_gg, dv_e)
            s1 = np.sum(g_cur * dv_e, axis=(1, 2))
            df_e += s1[:, None, None] * lam_v_g
            m_mat = np.matmul(g_cur_t, dv_e)  # (E, 3, 3)
            df_e -= np.matmul(c1_v_g, m_mat.transpose(0, 2, 1))
            out = np.bincount(f_idx, weights=df_e.ravel(), minlength=n_dofs)
            return out[free]

        return _matvec

    def assemble_block_jacobi_inv(
        self,
        state_tuple: Tuple[np.ndarray, np.ndarray],
        mu: float,
        lam: float,
    ) -> Tuple[np.ndarray, bool]:
        """Assemble and invert 3x3 nodal diagonal stiffness blocks directly (O(N) memory)."""
        f_inv_t, c1_e = state_tuple
        vols = self.ref_volumes
        g = np.matmul(self.ref_grads, f_inv_t.transpose(0, 2, 1))
        vc1 = vols * c1_e
        vlam = vols * lam
        n_fn = self.n_free_nodes
        diag_blks = np.zeros((n_fn, 3, 3), dtype=np.float64)
        for a in range(4):
            fn = self._e_fnodes[:, a]
            valid = fn >= 0
            if not np.any(valid):
                continue
            ga = g[valid, a, :]
            blk = (vlam[valid] - vc1[valid])[:, None, None] * (ga[:, :, None] * ga[:, None, :])
            d_val = mu * self.dot_GG_vol[valid, a, a]
            blk[:, 0, 0] += d_val
            blk[:, 1, 1] += d_val
            blk[:, 2, 2] += d_val
            np.add.at(diag_blks, fn[valid], blk)
        try:
            inv_blks = np.linalg.inv(diag_blks)
            ok = bool(np.all(np.isfinite(inv_blks)))
        except np.linalg.LinAlgError:
            inv_blks = np.zeros_like(diag_blks)
            ok = False
        return inv_blks, ok
