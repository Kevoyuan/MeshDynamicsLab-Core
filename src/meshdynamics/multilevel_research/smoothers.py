"""Smoothers and spectral estimates for the v0.6 multilevel preconditioner.

All smoothers operate ONLY inside M^{-1}; the outer Krylov operator is always the exact tangent.
Smoothers accept a matrix-vector callable so a reused hierarchy can smooth the CURRENT tangent
while keeping a stale (but self-consistent) Galerkin coarse correction.
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spilu, splu

Matvec = Callable[[np.ndarray], np.ndarray]


def blocks_spd_ok(inv_blks: np.ndarray) -> bool:
    """True iff every 3x3 nodal inverse block is strictly SPD."""
    if not np.all(np.isfinite(inv_blks)):
        return False
    ev = np.linalg.eigvalsh(inv_blks)
    return bool(np.all(np.isfinite(ev)) and float(ev.min()) > 0.0)


def repair_blocks_spd(inv_blks: np.ndarray, rel_floor: float = 1.0e-6) -> np.ndarray:
    """Preconditioner-only SPD repair of non-SPD 3x3 nodal blocks (eigenvalue-floored mirror)."""
    d = np.linalg.inv(inv_blks)
    ev, vecs = np.linalg.eigh(d)
    lam_max = float(np.max(np.abs(ev)))
    ev_fixed = np.maximum(np.abs(ev), rel_floor * max(lam_max, 1.0e-300))
    d_spd = (vecs * ev_fixed[:, None, :]) @ np.swapaxes(vecs, 1, 2)
    return np.linalg.inv(d_spd)


def fast_block_jacobi_inv(cache: Any, state: Any, mu: float, lam: float) -> np.ndarray:
    """3x3 nodal diagonal-block inverse via bincount accumulation.

    Mathematically identical to the frozen ReorderedMeshCache.assemble_block_jacobi_inv
    (verified to machine precision in tests) but avoids np.add.at, which dominated the
    per-Newton-step cost of the multilevel smoother refresh.
    """
    f_inv_t, c1_e = state
    vols = cache.ref_volumes
    g = np.matmul(cache.ref_grads, f_inv_t.transpose(0, 2, 1))
    vc1 = vols * c1_e
    vlam = vols * lam
    n_fn = int(cache.n_free_nodes)
    acc = np.zeros((n_fn, 9), dtype=np.float64)
    for a in range(4):
        fn = cache._e_fnodes[:, a]
        valid = fn >= 0
        if not np.any(valid):
            continue
        fnv = fn[valid]
        ga = g[valid, a, :]
        blk = (vlam[valid] - vc1[valid])[:, None, None] * (ga[:, :, None] * ga[:, None, :])
        dv = mu * cache.dot_GG_vol[valid, a, a]
        blk[:, 0, 0] += dv
        blk[:, 1, 1] += dv
        blk[:, 2, 2] += dv
        for i in range(3):
            for j in range(3):
                acc[:, 3 * i + j] += np.bincount(fnv, weights=blk[:, i, j], minlength=n_fn)
    d = acc.reshape(n_fn, 3, 3)
    return np.linalg.inv(d)


def apply_dinv(inv_blks: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Apply the block-diagonal inverse to a free-DOF vector."""
    n_fn = inv_blks.shape[0]
    return np.einsum("nij,nj->ni", inv_blks, v.reshape(n_fn, 3)).reshape(-1)


def estimate_spectral_radius(
    matvec: Matvec,
    inv_blks: np.ndarray,
    seed: int = 12345,
    n_iters: int = 15,
    v0: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Power iteration for rho(D_blk^{-1} K) with a deterministic high-frequency start vector.

    Starting from np.ones() lies inside the rigid-body translation near-nullspace and
    underestimates rho by ~2x (H0 pitfall #2); a seeded random vector is mandatory.
    """
    n = int(inv_blks.shape[0] * 3)
    if v0 is None:
        rng = np.random.default_rng(int(seed))
        v = rng.standard_normal(n)
    else:
        v = np.array(v0, dtype=np.float64, copy=True)
    vn = float(np.linalg.norm(v))
    if not np.isfinite(vn) or vn <= 0.0:
        rng = np.random.default_rng(int(seed))
        v = rng.standard_normal(n)
        vn = float(np.linalg.norm(v))
    v = v / vn
    rho = 0.0
    for _ in range(int(n_iters)):
        w = apply_dinv(inv_blks, matvec(v))
        wn = float(np.linalg.norm(w))
        if not np.isfinite(wn) or wn <= 0.0:
            return 0.0, v
        rho = max(rho, wn)
        v = w / wn
    return float(rho), v


class BlockChebyshevSmoother:
    """Symmetric 2-step 3x3 block-Chebyshev polynomial smoother (ZERO ILU, O(N) memory)."""

    symmetric = True

    def __init__(
        self,
        matvec: Matvec,
        inv_blks: np.ndarray,
        rho_safe: float,
        degree: int = 2,
        lam_min_frac: float = 0.20,
    ) -> None:
        self.mv = matvec
        self.inv_blks = inv_blks
        self.rho_safe = float(max(rho_safe, 1.0e-12))
        self.degree = int(degree)
        self.lam_min_frac = float(lam_min_frac)

    def set_operator(self, matvec: Matvec, inv_blks: np.ndarray, rho_safe: float) -> None:
        self.mv = matvec
        self.inv_blks = inv_blks
        self.rho_safe = float(max(rho_safe, 1.0e-12))

    def _sweep(self, r: np.ndarray, x: np.ndarray) -> np.ndarray:
        lmax = self.rho_safe
        lmin = self.lam_min_frac * lmax
        theta = 0.5 * (lmax + lmin)
        delta = 0.5 * (lmax - lmin)
        if delta <= 0.0:
            return x + apply_dinv(self.inv_blks, r - self.mv(x)) / max(theta, 1.0e-12)
        sigma = theta / delta
        rho = 1.0 / sigma
        d = apply_dinv(self.inv_blks, r - self.mv(x)) / theta
        x = x + d
        for _ in range(self.degree - 1):
            rho_next = 1.0 / (2.0 * sigma - rho)
            res = r - self.mv(x)
            d = (rho_next * rho) * d + (2.0 * rho_next / delta) * apply_dinv(self.inv_blks, res)
            x = x + d
            rho = rho_next
        return x

    def pre(self, r: np.ndarray) -> np.ndarray:
        return self._sweep(r, np.zeros_like(r))

    def post(self, r: np.ndarray, x: np.ndarray) -> np.ndarray:
        return self._sweep(r, x)


class AdditiveSchwarzSmoother:
    """Overlapping additive Schwarz on RCM-contiguous node blocks with 1-ring overlap."""

    symmetric = True

    def __init__(
        self,
        k_csc: sparse.csc_matrix,
        adj_csr: sparse.csr_matrix,
        matvec: Optional[Matvec] = None,
        node_block_size: int = 48,
        overlap: int = 1,
        shift: float = 1.0e-8,
    ) -> None:
        self.mv = matvec if matvec is not None else k_csc.dot
        n_fn = int(adj_csr.shape[0])
        indptr = adj_csr.indptr
        indices = adj_csr.indices
        blocks: List[np.ndarray] = []
        for s in range(0, n_fn, int(node_block_size)):
            core = list(range(s, min(s + int(node_block_size), n_fn)))
            ext = set(core)
            front = core
            for _ in range(int(overlap)):
                newf: List[int] = []
                for v in front:
                    for kk in range(indptr[v], indptr[v + 1]):
                        w = int(indices[kk])
                        if w not in ext:
                            ext.add(w)
                            newf.append(w)
                front = newf
            blocks.append(np.array(sorted(ext), dtype=np.int64))
        self.blocks: List[Tuple[np.ndarray, Any]] = []
        self.n_blocks = len(blocks)
        for dofs in blocks:
            dof_idx = (3 * dofs[:, None] + np.arange(3, dtype=np.int64)[None, :]).ravel()
            a_loc = k_csc[dof_idx, :][:, dof_idx].tocsc()
            diag_abs = np.maximum(np.abs(a_loc.diagonal()), 1.0e-8)
            a_loc = (a_loc + sparse.diags(shift * diag_abs, format="csc")).tocsc()
            lu = None
            for thresh in (0.01, 1.0):
                try:
                    lu = splu(a_loc, permc_spec="COLAMD", diag_pivot_thresh=thresh)
                    break
                except Exception:
                    lu = None
            if lu is not None:
                self.blocks.append((dof_idx, lu))

    def set_operator(self, matvec: Matvec, inv_blks: Optional[np.ndarray] = None, rho_safe: float = 0.0) -> None:
        self.mv = matvec

    def pre(self, r: np.ndarray) -> np.ndarray:
        x = np.zeros_like(r)
        for idx, lu in self.blocks:
            x[idx] += lu.solve(r[idx])
        return x

    def post(self, r: np.ndarray, x: np.ndarray) -> np.ndarray:
        res = r - self.mv(x)
        corr = np.zeros_like(r)
        for idx, lu in self.blocks:
            corr[idx] += lu.solve(res[idx])
        return x + corr


class LightILUSmoother:
    """Lightweight RCM-ordered spilu smoother (NOT symmetric: use with right-FGMRES)."""

    symmetric = False

    def __init__(
        self,
        k_csc: sparse.csc_matrix,
        matvec: Optional[Matvec] = None,
        drop_tol: float = 5.0e-3,
        fill_factor: float = 5.0,
    ) -> None:
        self.mv = matvec if matvec is not None else k_csc.dot
        self.ilu = spilu(k_csc, drop_tol=drop_tol, fill_factor=fill_factor, permc_spec="NATURAL")
        self.nnz = int(self.ilu.nnz)

    def set_operator(self, matvec: Matvec, inv_blks: Optional[np.ndarray] = None, rho_safe: float = 0.0) -> None:
        self.mv = matvec

    def pre(self, r: np.ndarray) -> np.ndarray:
        return self.ilu.solve(r)

    def post(self, r: np.ndarray, x: np.ndarray) -> np.ndarray:
        return x + self.ilu.solve(r - self.mv(x))
