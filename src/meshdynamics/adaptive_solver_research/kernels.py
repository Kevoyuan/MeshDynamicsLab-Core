"""v0.7 N2/P1 exact kernel research: CSC diagonal-block gather, fused assembly scatter, fused exact JVP.

All kernels are mathematically identical to the frozen v0.5/v0.6 implementations in
`general_mesh_research/g1_cache.py` and `multilevel_research/smoothers.py`; nothing in v0.1-v0.6
is modified. Differences are limited to operation ordering and allocation behaviour, so
agreement is asserted to ~1e-15 relative (never bit-identity for the fused assembly, which
reassociates `vlam*(ga x gb)` into `(vlam*ga) x gb`).

Kernels
-------
`csc_diag_block_slots`      O(nnz) one-time slot map of the 3x3 nodal diagonal blocks in the
                             permuted CSC pattern (exploits the frozen column layout: each column
                             holds whole node pairs, so the diagonal pair is 3 consecutive slots).
`csc_block_jacobi_inv`      O(N) gather + 3x3 inverse replacing the element-loop
                             `fast_block_jacobi_inv` (no per-element outer products, no bincount).
`FusedAssembler.assemble`   drop-in for `ReorderedMeshCache.assemble_tangent_from_state` with
                             preallocated scratch, precomputed integer gather indices and
                             precomputed `vlam*g` / `vc1*g` / `mu*dot_GG_vol` arrays.
`FusedJVP.matvec`           drop-in for `make_matrix_free_matvec` with preallocated element
                             scratch (exact directional derivative, no FD approximation).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np
from scipy import sparse

StateTuple = Tuple[np.ndarray, np.ndarray]


def csc_diag_block_slots(cache: Any) -> np.ndarray:
    """Return int64 slots (n_fn, 3, 3) such that k_csc.data[slots][n, i, j] == K[3n+i, 3n+j].

    Uses the frozen permuted CSC pattern only (indptr/indices); no values are read.
    """
    indptr = np.asarray(cache.csc_indptr)
    indices = np.asarray(cache.csc_indices)
    n_free = int(cache.n_free)
    col = np.repeat(np.arange(n_free, dtype=np.int64), np.diff(indptr))
    row_node = indices.astype(np.int64) // 3
    pos = np.flatnonzero(row_node == (col // 3))
    if pos.size != 3 * n_free:
        raise RuntimeError(f"unexpected diagonal layout: {pos.size} slots for {n_free} dofs")
    base = pos.reshape(n_free, 3)  # [dof_col, i] -> slot of entry (row 3n+i, col dof)
    slots = base.reshape(-1, 3, 3).transpose(0, 2, 1)  # [node, i, j]
    return np.ascontiguousarray(slots)


def csc_block_jacobi_inv(k_csc: sparse.csc_matrix, slots: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Invert the 3x3 nodal diagonal blocks of an assembled CSC tangent via a pure gather."""
    d = np.asarray(k_csc.data)[slots]
    try:
        inv = np.linalg.inv(d)
        ok = bool(np.all(np.isfinite(inv)))
    except np.linalg.LinAlgError:
        inv = np.zeros_like(d)
        ok = False
    return inv, ok


class FusedAssembler:
    """Allocation-free replacement for `assemble_tangent_from_state` (same scatter, same CSC)."""

    def __init__(self, cache: Any) -> None:
        self.cache = cache
        self._meta = list(cache._pair_meta)
        self._idx = [np.flatnonzero(m[3]) for m in self._meta]
        n_tets = int(cache.n_tets)
        self._blk = np.empty((n_tets, 3, 3), dtype=np.float64)
        self._tmp = np.empty((n_tets, 3, 3), dtype=np.float64)

    def assemble(self, state: StateTuple, mu: float, lam: float) -> Tuple[sparse.csc_matrix, bool]:
        cache = self.cache
        f_inv_t, c1_e = state
        vols = cache.ref_volumes
        g = np.matmul(cache.ref_grads, f_inv_t.transpose(0, 2, 1))  # (E, 4, 3)
        a_all = (vols * lam)[:, None, None] * g  # vlam * g
        b_all = (vols * c1_e)[:, None, None] * g  # vc1 * g
        d_all = mu * cache.dot_GG_vol  # (E, 4, 4)
        buf = cache._val_buf
        blk, tmp = self._blk, self._tmp
        n_tets = int(cache.n_tets)

        for (a, b, is_diag, _valid, i0, i1, i2, i3), idx in zip(self._meta, self._idx):
            # blk[i, j] = vlam * ga_i * gb_j - vc1 * gb_i * ga_j + mu * dotGG_ab * delta_ij
            np.multiply(a_all[:, a, :, None], g[:, b, None, :], out=blk)
            np.multiply(b_all[:, b, :, None], g[:, a, None, :], out=tmp)
            blk -= tmp
            d = d_all[:, a, b]
            blk[:, 0, 0] += d
            blk[:, 1, 1] += d
            blk[:, 2, 2] += d
            v_ab = blk.reshape(n_tets, 9)[idx].ravel()
            buf[i0:i1] = v_ab
            if not is_diag:
                buf[i2:i3] = v_ab  # mirror slots are transposed, so the same values are correct

        k = cache.k_csc
        k.data = np.bincount(cache._all_slots, weights=buf, minlength=cache.csc_nnz)
        ok = bool(np.all(np.isfinite(k.data)))
        return k, ok


class FusedJVP:
    """Preallocated exact matrix-free action v -> K_ff(u) v (same formula as the frozen closure)."""

    def __init__(self, cache: Any) -> None:
        self.cache = cache
        n_tets = int(cache.n_tets)
        self._df = np.empty((n_tets, 4, 3), dtype=np.float64)
        self._tmp = np.empty((n_tets, 4, 3), dtype=np.float64)
        self._m = np.empty((n_tets, 3, 3), dtype=np.float64)

    def matvec(self, state: StateTuple, mu: float, lam: float) -> Callable[[np.ndarray], np.ndarray]:
        cache = self.cache
        f_inv_t, c1_e = state
        vols = cache.ref_volumes
        g_cur = np.ascontiguousarray(np.matmul(cache.ref_grads, f_inv_t.transpose(0, 2, 1)))
        g_cur_t = np.ascontiguousarray(g_cur.transpose(0, 2, 1))
        lam_v_g = np.ascontiguousarray((lam * vols)[:, None, None] * g_cur)
        c1_v_g = np.ascontiguousarray((c1_e * vols)[:, None, None] * g_cur)
        m_gg = np.ascontiguousarray(mu * cache.dot_GG_vol)
        dv_buf = cache._dv_buf
        free = cache.free_dofs
        cells = cache.cells
        f_idx = cache.force_scatter_idx
        n_nodes = int(cache.n_nodes)
        n_dofs = int(cache.n_dofs)
        df_e, tmp_e, m_mat = self._df, self._tmp, self._m

        def _mv(vf: np.ndarray) -> np.ndarray:
            dv_buf[:] = 0.0
            dv_buf[free] = vf
            dv_e = dv_buf.reshape(n_nodes, 3)[cells]
            np.matmul(m_gg, dv_e, out=df_e)
            np.multiply(g_cur, dv_e, out=tmp_e)
            s1 = tmp_e.reshape(-1, 12).sum(axis=1)
            np.multiply(s1[:, None, None], lam_v_g, out=tmp_e)
            np.add(df_e, tmp_e, out=df_e)
            np.matmul(g_cur_t, dv_e, out=m_mat)
            np.matmul(c1_v_g, m_mat.transpose(0, 2, 1), out=tmp_e)
            np.subtract(df_e, tmp_e, out=df_e)
            out = np.bincount(f_idx, weights=df_e.ravel(), minlength=n_dofs)
            return out[free]

        return _mv


def affine_state(
    cache: Any,
    coords_m: np.ndarray,
    stretch: Tuple[float, float, float],
    mu: float,
    lam: float,
):
    """Deterministic deformed state u = (diag(stretch) - I) x (no solver run, no FD).

    Returns the frozen `(energy, f_int, min_j, ok, (F^{-T}, c1))` tuple for that displacement.
    """
    s = np.asarray(stretch, dtype=np.float64)
    u = (np.asarray(coords_m, dtype=np.float64) * (s - 1.0)[None, :]).reshape(-1)
    return cache.energy_and_force_with_state(u, mu, lam)
