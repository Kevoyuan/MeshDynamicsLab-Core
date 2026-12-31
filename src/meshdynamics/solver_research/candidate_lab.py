"""Experimental laboratory for v0.4 M1 autonomous FEM solver research.

Implements qualitatively distinct, deterministic, exact-equilibrium candidate
mechanisms built cleanly on top of untouched continuum physics in nonlinear_fem.py:

- C1 (Engineering): Precomputed fixed-pattern CSC tangent assembly with direct
  bincount scatter into k_csc.data (zero coo_matrix allocation, sorting, or
  0.5*(K+K.T) symmetrization), batched matmul replacing np.einsum, and optional
  upper-triangular block symmetry (10 vs 16 element node pairs).
- C1b (Ordering): Symmetric fill-reducing column permutation for SuperLU
  (MMD_AT_PLUS_A vs default COLAMD) exploiting exact K_ff symmetry.
- C2 (Algorithmic): Adaptive modified Newton reusing cached splu LU factor
  (skipping both tangent assembly and LU factorization when residual contraction
  is below rho_reuse and reuse_count < max_reuse).
- C3 (Algorithmic): Inverse L-BFGS (Matthies-Strang rank-2 quasi-Newton)
  preconditioned by a cached exact splu LU factor B_0^{-1}, recovering
  superlinear convergence while skipping tangent assembly and factorization.
  Safeguarded: resets & refactorizes exact K_T on s^T y <= 0, non-descent,
  line-search rejection, slow contraction, or history cap.
- C4 (Algorithmic, large tier): Right-preconditioned GMRES (or CG) with reused
  SuperLU ILU preconditioner + Eisenstat-Walker adaptive inexact Newton forcing.
  Exact outer equilibrium tolerance is preserved identically.
- C5 (Algorithmic): 3-point Lagrange quadratic continuation predictor (with
  strict finite / BC / min_J fallback to secant or previous equilibrium).

Every solve(case, settings) call builds ALL caches cold from scratch, ignores
case_id/tier/group/seed, and enforces the exact fixed SolverSettings tolerances.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, gmres, spilu, splu

from ..nonlinear_fem import (
    NonlinearMeshCache,
    _det_and_inv_t_3x3,
    assemble_energy_and_internal_force,
    assemble_tangent_ff,
    build_end_traction_force,
    lame_parameters,
)
from .schema import CouponCase, SolverOutput, SolverSettings

# 10 upper-triangular node pairs (a <= b) of a 4-node tetrahedron
_UPPER_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 1), (1, 2), (1, 3),
    (2, 2), (2, 3),
    (3, 3),
)


@dataclass(frozen=True)
class VariantConfig:
    name: str
    description: str
    fast_asm: bool = False
    upper_tri_asm: bool = False
    fast_res: bool = False
    permc_spec: str = "COLAMD"
    linear_solver: str = "splu"          # "splu" | "gmres_ilu" | "cg_ilu"
    reuse_mode: str = "none"             # "none" | "modified" | "lbfgs"
    max_reuse: int = 4
    rho_reuse: float = 0.25
    lbfgs_m: int = 6
    ilu_drop_tol: float = 1e-3
    ilu_fill_factor: float = 10.0
    ilu_permc_spec: str = "COLAMD"
    ilu_reuse_max: int = 0               # 0 = refactorize ILU every Newton step
    ilu_krylov_refresh: int = 80         # refactorize ILU if Krylov iters exceed this
    ew_inexact: bool = False             # Eisenstat-Walker forcing
    ew_eta_max: float = 0.1
    ew_gamma: float = 0.9
    ew_alpha: float = 1.61803398875
    krylov_rtol_fixed: float = 1e-9
    predictor: str = "secant"            # "secant" | "quadratic"
    cross_inc_reuse: bool = False        # reuse exact LU factor across increments in modified/lbfgs
    skip_redundant_fe: bool = False      # avoid recomputing f_int/energy inside tangent assembly when already known
    # Optional DOF-based automatic dispatch inside a unified solver
    krylov_dof_threshold: int = 10**9    # default: never switch unless set

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FastFEMCache:
    """Cold-per-call mesh cache with fixed CSC sparsity pattern and direct scatter map.

    Also stores element-level symmetric gather maps so both full (16-block) and
    upper-triangular (10-block) assembly write directly into k_csc.data in place.
    """

    def __init__(self, base: NonlinearMeshCache, upper_tri: bool = False) -> None:
        self.base = base
        self.n_nodes = base.n_nodes
        self.n_tets = base.n_tets
        self.n_dofs = base.n_dofs
        self.free_dofs = base.free_dofs
        self.fixed_dofs = base.fixed_dofs
        self.n_free = int(base.free_dofs.size)
        self.cells = base.mesh.tetra_cells  # (E, 4)
        self.ref_grads = np.ascontiguousarray(base.ref_grads, dtype=np.float64)        # (E, 4, 3)
        self.ref_grads_T = np.ascontiguousarray(np.transpose(self.ref_grads, (0, 2, 1)))  # (E, 3, 4)
        self.ref_volumes = np.ascontiguousarray(base.ref_volumes, dtype=np.float64)    # (E,)
        self.dot_GG = np.ascontiguousarray(base.dot_GG, dtype=np.float64)              # (E, 4, 4)
        self.dot_GG_vol = np.ascontiguousarray(self.dot_GG * self.ref_volumes[:, None, None])
        self.force_scatter_idx = np.ascontiguousarray(base.force_scatter_idx, dtype=np.int64)
        self.upper_tri = bool(upper_tri)
        self.eye3 = np.eye(3, dtype=np.float64)

        # Build sorted unique CSC sparsity pattern via NODE-LEVEL adjacency (9x fewer keys than DOF-level!)
        n_f = np.int64(self.n_free)
        free_mask_node = ~base.mesh.fixed_mask
        node_to_fnode = np.full(self.n_nodes, -1, dtype=np.int64)
        free_nodes = np.flatnonzero(free_mask_node)
        node_to_fnode[free_nodes] = np.arange(free_nodes.size, dtype=np.int64)
        n_fn = np.int64(free_nodes.size)

        e_fnodes = node_to_fnode[self.cells]  # (E, 4), -1 for clamped nodes
        n_rr = np.repeat(e_fnodes, 4, axis=1).ravel()
        n_cc = np.tile(e_fnodes, (1, 4)).ravel()
        n_valid = (n_rr >= 0) & (n_cc >= 0)
        n_keys = n_cc[n_valid] * n_fn + n_rr[n_valid]
        uniq_nkeys, n_inv = np.unique(n_keys, return_inverse=True)
        uniq_ncols = uniq_nkeys // n_fn
        uniq_nrows = uniq_nkeys % n_fn

        # Expand each unique free node column -> 3 DOF columns, each node row -> 3 DOF rows (exact CSC order!)
        col_node_counts = np.bincount(uniq_ncols, minlength=int(n_fn))
        indptr = np.zeros(self.n_free + 1, dtype=np.int32)
        dof_col_counts = np.repeat(col_node_counts * 3, 3)
        np.cumsum(dof_col_counts, out=indptr[1:])
        self.csc_nnz = int(indptr[-1])
        self.csc_indptr = indptr

        # For each unique node pair p (ordered by ncol, nrow), its 3x3 DOF block has rows [3*nrow + 0..2]
        # repeated for each of the 3 DOF columns [3*ncol + 0..2].
        # Compute starting CSC index for each unique node column block:
        col_dof_starts = indptr[::3][:-1]  # start of dof col 3*c
        # Build indices by grouping node-rows per node-col
        indices = np.empty(self.csc_nnz, dtype=np.int32)
        row_dof_base = (3 * uniq_nrows).astype(np.int32)
        # Position of each unique node pair inside its node-column list
        col_starts_n = np.zeros(int(n_fn) + 1, dtype=np.int64)
        np.cumsum(col_node_counts, out=col_starts_n[1:])
        pair_pos_in_col = np.arange(uniq_nkeys.size, dtype=np.int64) - col_starts_n[uniq_ncols]
        # Map node-pair p, local (i, j) -> exact CSC data slot index
        pair_base_slot = col_dof_starts[uniq_ncols].astype(np.int64)
        col_len_3 = (col_node_counts[uniq_ncols] * 3).astype(np.int64)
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

        # Build fast full slot map only if needed (upper_tri=False)
        if not self.upper_tri:
            # Map each valid (e, a, b) -> node pair id p in [0, uniq_nkeys.size)
            n_pair_id = np.full(self.n_tets * 16, -1, dtype=np.int64)
            n_pair_id[n_valid] = n_inv
            n_pair_id = n_pair_id.reshape(self.n_tets, 4, 4)
            # For each valid (e, a, b), compute slot for (i, j) inside 3x3 block
            valid_44 = n_pair_id >= 0
            ee, aa, bb = np.nonzero(valid_44)
            pp = n_pair_id[ee, aa, bb]
            p_base = pair_base_slot[pp] + 3 * pair_pos_in_col[pp]
            p_c3 = col_len_3[pp]
            # Vectorize over (i, j) matching (E, 12, 12) row-major ff_entry_mask order
            full_slot = np.empty((self.n_tets, 4, 3, 4, 3), dtype=np.int64)
            full_slot.fill(-1)
            for i in range(3):
                for j in range(3):
                    full_slot[ee, aa, i, bb, j] = p_base + j * p_c3 + i
            self.full_slot_map = full_slot.reshape(-1)[base.ff_entry_mask]
            self.ff_entry_mask = base.ff_entry_mask
        else:
            # Upper-triangular node pairs (a <= b): precompute one concatenated flat slot vector
            # so tangent assembly runs a single C-level np.bincount!
            n_pair_id_ab = np.full((self.n_tets, 4, 4), -1, dtype=np.int64)
            n_pair_id_ab.reshape(-1)[n_valid] = n_inv
            pair_data = []
            for a, b in _UPPER_PAIRS:
                p_ab = n_pair_id_ab[:, a, b]
                valid = p_ab >= 0
                pp = p_ab[valid]
                p_base = pair_base_slot[pp] + 3 * pair_pos_in_col[pp]
                p_c3 = col_len_3[pp]
                s_ab = np.empty((pp.size, 9), dtype=np.int64)
                for i in range(3):
                    for j in range(3):
                        s_ab[:, 3 * i + j] = p_base + j * p_c3 + i
                if a == b:
                    pair_data.append((a, b, True, valid, s_ab.ravel(), None))
                else:
                    p_ba = n_pair_id_ab[:, b, a][valid]
                    pb_base = pair_base_slot[p_ba] + 3 * pair_pos_in_col[p_ba]
                    pb_c3 = col_len_3[p_ba]
                    s_ba = np.empty((p_ba.size, 9), dtype=np.int64)
                    # Mirror: K[(b,j), (a,i)] = K[(a,i), (b,j)] -> row=(b,j), col=(a,i)
                    for i in range(3):
                        for j in range(3):
                            s_ba[:, 3 * i + j] = pb_base + i * pb_c3 + j
                    pair_data.append((a, b, False, valid, s_ab.ravel(), s_ba.ravel()))
            self._upper_pair_data = pair_data

    def _compute_f_and_j(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        u_elem = u[self.cells]  # (E, 4, 3)
        # F_{iA} = sum_a u_{a,i} G_{a,A} + delta_{iA} = (u_elem^T @ G)_{iA} + I
        f_mat = np.matmul(np.transpose(u_elem, (0, 2, 1)), self.ref_grads)
        f_mat[:, 0, 0] += 1.0
        f_mat[:, 1, 1] += 1.0
        f_mat[:, 2, 2] += 1.0
        j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
        min_j = float(j_det.min())
        if not np.isfinite(min_j) or not np.all(np.isfinite(j_det)) or min_j <= 0.0:
            return f_mat, j_det, f_inv_t, min_j, False
        return f_mat, j_det, f_inv_t, min_j, True

    def energy_and_force(
        self,
        u_m: np.ndarray,
        mu: float,
        lam: float,
    ) -> Tuple[float, np.ndarray, float, bool]:
        u = u_m.reshape(self.n_nodes, 3)
        if not np.all(np.isfinite(u)):
            return float("nan"), np.full(self.n_dofs, np.nan), float("nan"), False
        f_mat, j_det, f_inv_t, min_j, ok = self._compute_f_and_j(u)
        if not ok:
            return float("inf"), np.full(self.n_dofs, np.nan), min_j, False

        log_j = np.log(j_det)
        # i1 = sum_{i,A} F_{iA}^2
        f_flat = f_mat.reshape(self.n_tets, 9)
        i1 = np.sum(f_flat * f_flat, axis=1)
        w_elem = 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j * log_j)
        energy = float(np.dot(self.ref_volumes, w_elem))

        c1 = (lam * log_j - mu)[:, None, None]
        p_mat = mu * f_mat + c1 * f_inv_t  # (E, 3, 3)
        # f_int_elem_{a,i} = V_e * sum_A G_{a,A} P_{i,A} = V_e * (G @ P^T)
        f_int_elem = np.matmul(self.ref_grads, np.transpose(p_mat, (0, 2, 1)))
        f_int_elem *= self.ref_volumes[:, None, None]
        f_int = np.bincount(self.force_scatter_idx, weights=f_int_elem.ravel(), minlength=self.n_dofs)
        ok_out = bool(np.isfinite(energy) and np.all(np.isfinite(f_int)))
        return energy, f_int, min_j, ok_out

    def assemble_tangent_csc(
        self,
        u_m: np.ndarray,
        mu: float,
        lam: float,
        return_force_and_energy: bool = True,
    ) -> Tuple[sparse.csc_matrix, float, np.ndarray, float, bool]:
        u = u_m.reshape(self.n_nodes, 3)
        if not np.all(np.isfinite(u)):
            return self.k_csc, float("nan"), np.full(self.n_dofs, np.nan), float("nan"), False

        f_mat, j_det, f_inv_t, min_j, ok = self._compute_f_and_j(u)
        if not ok:
            return self.k_csc, float("inf"), np.full(self.n_dofs, np.nan), min_j, False

        log_j = np.log(j_det)
        c1_e = lam * log_j - mu
        vols = self.ref_volumes

        if return_force_and_energy:
            f_flat = f_mat.reshape(self.n_tets, 9)
            i1 = np.sum(f_flat * f_flat, axis=1)
            energy = float(np.dot(vols, 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j * log_j)))
            p_mat = mu * f_mat + c1_e[:, None, None] * f_inv_t
            f_int_elem = np.matmul(self.ref_grads, np.transpose(p_mat, (0, 2, 1)))
            f_int_elem *= vols[:, None, None]
            f_int = np.bincount(self.force_scatter_idx, weights=f_int_elem.ravel(), minlength=self.n_dofs)
        else:
            energy = float("nan")
            f_int = np.zeros(self.n_dofs, dtype=np.float64)

        # Push-forward spatial shape gradients g_a = F^{-T} G_a: (E, 4, 3)
        # g[e, a, i] = sum_A G[e, a, A] * F_inv_t[e, i, A] = (G @ F^{-1})
        g = np.matmul(self.ref_grads, np.transpose(f_inv_t, (0, 2, 1)))  # (E, 4, 3)
        vc1 = vols * c1_e
        vlam = vols * lam

        if not self.upper_tri:
            # Fast full 12x12 assembly using g_12 = g.reshape(E, 12) outer products + direct CSC bincount
            g_flat = g.reshape(self.n_tets, 12)
            # Outer terms:
            # term_lam[e, 3a+i, 3b+j] = vlam * g[e,a,i] * g[e,b,j]
            k_elem = vlam[:, None, None] * (g_flat[:, :, None] * g_flat[:, None, :])
            # term_geo[e, 3a+i, 3b+j] = -vc1 * g[e,b,i] * g[e,a,j]
            # Vectorize as transpose of each 3x3 block!
            k_geo = g[:, None, :, :, None] * g[:, :, None, None, :]  # (E, 4, 4, 3, 3): g[e,b,i]*g[e,a,j]
            k_elem -= (vc1[:, None, None, None, None] * k_geo).transpose(0, 1, 3, 2, 4).reshape(self.n_tets, 12, 12)
            # Diagonal 3x3 material-like term: mu * V_e * (G_a . G_b) * I_3
            diag_ab = mu * self.dot_GG_vol  # (E, 4, 4)
            k_view = k_elem.reshape(self.n_tets, 4, 3, 4, 3)
            k_view[:, :, 0, :, 0] += diag_ab
            k_view[:, :, 1, :, 1] += diag_ab
            k_view[:, :, 2, :, 2] += diag_ab

            vals_ff = k_elem.ravel()[self.ff_entry_mask]
            data = np.bincount(self.full_slot_map, weights=vals_ff, minlength=self.csc_nnz)
            self.k_csc.data = data
        else:
            # Upper-triangular assembly: compute ONLY 10 element 3x3 blocks (a <= b) instead of 16,
            # accumulate symmetrically into precomputed CSC data array via fast C bincount!
            val_parts = []
            slot_parts = []
            for a, b, is_diag, valid, s_ab, s_ba in self._upper_pair_data:
                ga = g[:, a, :]  # (E, 3)
                gb = g[:, b, :]  # (E, 3)
                blk = (
                    vlam[:, None, None] * (ga[:, :, None] * gb[:, None, :])
                    - vc1[:, None, None] * (gb[:, :, None] * ga[:, None, :])
                )
                d_val = mu * self.dot_GG_vol[:, a, b]
                blk[:, 0, 0] += d_val
                blk[:, 1, 1] += d_val
                blk[:, 2, 2] += d_val
                v_ab = blk.reshape(self.n_tets, 9)[valid].ravel()
                val_parts.append(v_ab)
                slot_parts.append(s_ab)
                if not is_diag:
                    val_parts.append(v_ab)
                    slot_parts.append(s_ba)
            all_vals = np.concatenate(val_parts)
            all_slots = np.concatenate(slot_parts)
            self.k_csc.data = np.bincount(all_slots, weights=all_vals, minlength=self.csc_nnz)

        ok_out = bool(
            np.all(np.isfinite(self.k_csc.data))
            and (not return_force_and_energy or (np.isfinite(energy) and np.all(np.isfinite(f_int))))
        )
        return self.k_csc, energy, f_int, min_j, ok_out


def _lbfgs_two_loop(
    r_f: np.ndarray,
    hist_s: List[np.ndarray],
    hist_y: List[np.ndarray],
    hist_rho: List[float],
    h0_apply: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Standard inverse L-BFGS two-loop recursion returning search direction d = -H_k r_k.

    Uses the cached exact LU factor inverse h0_apply(v) = B_0^{-1} v as H_0!
    """
    q = r_f.copy()
    m = len(hist_s)
    if m == 0:
        return -h0_apply(q)
    alphas = np.empty(m, dtype=np.float64)
    for i in range(m - 1, -1, -1):
        a = hist_rho[i] * float(np.dot(hist_s[i], q))
        alphas[i] = a
        q -= a * hist_y[i]
    z = h0_apply(q)
    for i in range(m):
        beta = hist_rho[i] * float(np.dot(hist_y[i], z))
        z += hist_s[i] * (alphas[i] - beta)
    return -z


def solve_variant(case: CouponCase, settings: SolverSettings, cfg: VariantConfig) -> SolverOutput:
    """Run one configured solver variant cold on pure physical CouponCase."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    base_cache = NonlinearMeshCache.build_coupon(case.beam_size_m, case.mesh_dims)
    mu, lam = lame_parameters(case.youngs_modulus_pa, case.poissons_ratio)
    f_peak = build_end_traction_force(base_cache.mesh, case.peak_force_n, np.asarray(case.force_direction, dtype=np.float64))
    fast_cache: Optional[FastFEMCache] = FastFEMCache(base_cache, upper_tri=cfg.upper_tri_asm) if (cfg.fast_asm or cfg.fast_res) else None
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = base_cache.free_dofs
    fixed = base_cache.fixed_dofs
    n_free = int(free.size)
    n_states = int(settings.num_increments) + 1
    gammas = np.linspace(0.0, 1.0, n_states)
    u_out = np.zeros((n_states, base_cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, base_cache.n_nodes, 3), dtype=np.float64)

    # Pure DOF-based dispatch (never inspects case_id / tier / group / seed!)
    active_linear = cfg.linear_solver
    if n_free >= cfg.krylov_dof_threshold and cfg.linear_solver == "splu":
        active_linear = "gmres_ilu"

    asm_ms = 0.0
    solve_ms = 0.0
    ls_ms = 0.0
    total_iters = 0
    total_ls = 0
    total_substeps = 0
    total_cutbacks = 0
    rejected_inits = 0
    krylov_iters_total = 0
    fallback_direct_count = 0
    factorizations = 0
    factor_reuses = 0
    tangent_assemblies = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None

    # Persistent factor/ILU preconditioner handle ONLY within this single solve() call (cold start per call)
    ilu_cache: Dict[str, Any] = {"op": None, "uses": 0, "last_k_it": 0}
    lu_cache: Dict[str, Any] = {"lu": None}

    def _asm_tangent(u: np.ndarray, need_fe: bool = True):
        nonlocal asm_ms, tangent_assemblies
        tangent_assemblies += 1
        t_a = time.perf_counter()
        if cfg.fast_asm and fast_cache is not None:
            k_mat, e_int, f_int, min_j, ok_a = fast_cache.assemble_tangent_csc(u, mu, lam, return_force_and_energy=need_fe)
        else:
            k_csr, e_int, f_int, min_j, ok_a = assemble_tangent_ff(
                base_cache, u, case.youngs_modulus_pa, case.poissons_ratio, return_force_and_energy=need_fe
            )
            k_mat = k_csr.tocsc()
        asm_ms += (time.perf_counter() - t_a) * 1000.0
        return k_mat, e_int, f_int, min_j, ok_a

    def _asm_res(u: np.ndarray):
        nonlocal ls_ms
        t_l = time.perf_counter()
        if cfg.fast_res and fast_cache is not None:
            e_int, f_int, min_j, ok_l = fast_cache.energy_and_force(u, mu, lam)
        else:
            e_int, f_int, min_j, ok_l = assemble_energy_and_internal_force(
                base_cache, u, case.youngs_modulus_pa, case.poissons_ratio
            )
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        return e_int, f_int, min_j, ok_l

    def _factorize_splu(k_csc: sparse.csc_matrix):
        nonlocal solve_ms, factorizations
        t_s = time.perf_counter()
        factorizations += 1
        try:
            lu = splu(k_csc, permc_spec=cfg.permc_spec)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            return None, False
        solve_ms += (time.perf_counter() - t_s) * 1000.0
        return lu, True

    def _apply_lu(lu_obj, rhs: np.ndarray) -> Tuple[np.ndarray, bool]:
        nonlocal solve_ms
        t_s = time.perf_counter()
        try:
            sol = lu_obj.solve(rhs)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            return np.full_like(rhs, np.nan), False
        solve_ms += (time.perf_counter() - t_s) * 1000.0
        return sol, bool(np.all(np.isfinite(sol)))

    def _build_ilu(k_csc: sparse.csc_matrix) -> Optional[LinearOperator]:
        nonlocal factorizations
        factorizations += 1
        try:
            ilu = spilu(
                k_csc,
                drop_tol=cfg.ilu_drop_tol,
                fill_factor=cfg.ilu_fill_factor,
                permc_spec=cfg.ilu_permc_spec,
            )
            return LinearOperator(k_csc.shape, matvec=ilu.solve, dtype=np.float64)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            return None

    def _solve_krylov(k_csc: sparse.csc_matrix, rhs: np.ndarray, forcing_rtol: float, allow_cached_ilu: bool) -> Tuple[np.ndarray, bool]:
        nonlocal solve_ms, krylov_iters_total, fallback_direct_count, factor_reuses
        t_s = time.perf_counter()
        rhs_norm = max(float(np.linalg.norm(rhs)), 1e-16)
        atol_val = 1e-12 * rhs_norm

        can_reuse = (
            allow_cached_ilu
            and cfg.ilu_reuse_max > 0
            and ilu_cache["op"] is not None
            and ilu_cache["uses"] < cfg.ilu_reuse_max
            and ilu_cache["last_k_it"] <= cfg.ilu_krylov_refresh
        )
        tried_fresh = False
        if can_reuse:
            m_op = ilu_cache["op"]
            ilu_cache["uses"] += 1
            factor_reuses += 1
        else:
            m_op = _build_ilu(k_csc)
            ilu_cache["op"] = m_op
            ilu_cache["uses"] = 0
            tried_fresh = True

        def _run_iter(op: LinearOperator) -> Tuple[np.ndarray, int, int]:
            k_it = [0]

            def _cb(_rk):
                k_it[0] += 1

            if active_linear == "cg_ilu":
                sol, info = cg(k_csc, rhs, M=op, rtol=forcing_rtol, atol=atol_val, maxiter=250, callback=_cb)
                return sol, int(info), k_it[0]
            sol, info = gmres(
                k_csc, rhs, M=op, rtol=forcing_rtol, atol=atol_val,
                restart=40, maxiter=200, callback=_cb, callback_type="pr_norm",
            )
            return sol, int(info), k_it[0]

        sol = None
        ok = False
        if m_op is not None:
            sol, info, kit = _run_iter(m_op)
            krylov_iters_total += kit
            ilu_cache["last_k_it"] = kit
            if info == 0 and np.all(np.isfinite(sol)):
                ok = True
            elif not tried_fresh:
                # Recompute fresh ILU once if cached preconditioner stagnated
                m_op = _build_ilu(k_csc)
                ilu_cache["op"] = m_op
                ilu_cache["uses"] = 0
                if m_op is not None:
                    sol, info, kit = _run_iter(m_op)
                    krylov_iters_total += kit
                    ilu_cache["last_k_it"] = kit
                    if info == 0 and np.all(np.isfinite(sol)):
                        ok = True

        if not ok:
            # Honest direct fallback counted explicitly
            fallback_direct_count += 1
            try:
                lu = splu(k_csc, permc_spec=cfg.permc_spec)
                sol = lu.solve(rhs)
                ok = bool(np.all(np.isfinite(sol)))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                return np.full_like(rhs, np.nan), False

        solve_ms += (time.perf_counter() - t_s) * 1000.0
        return sol, ok

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal total_ls, rejected_inits, factor_reuses
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), settings.force_norm_floor_n)

        u = u_init.reshape(-1).astype(np.float64, copy=True)
        u_ok = bool(np.all(np.isfinite(u)) and (fixed.size == 0 or float(np.max(np.abs(u[fixed]))) <= 1e-12))
        has_fresh_tangent = False
        k_csc = None
        if u_ok:
            u[fixed] = 0.0
            if cfg.cross_inc_reuse and active_linear == "splu" and lu_cache["lu"] is not None:
                e_int, f_int, min_j, ok_a = _asm_res(u)
            else:
                k_csc, e_int, f_int, min_j, ok_a = _asm_tangent(u, need_fe=True)
                has_fresh_tangent = True
            if not ok_a or min_j <= settings.min_j_accept:
                u_ok = False
        if not u_ok:
            rejected_inits += 1
            u = u_fb.reshape(-1).astype(np.float64, copy=True)
            u[fixed] = 0.0
            k_csc, e_int, f_int, min_j, ok_a = _asm_tangent(u, need_fe=True)
            has_fresh_tangent = True
            if not ok_a or min_j <= settings.min_j_accept:
                return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        iters = 0

        # State for direct-LU reuse / L-BFGS
        lu_cur = lu_cache["lu"] if (cfg.cross_inc_reuse and active_linear == "splu" and not has_fresh_tangent) else None
        reuse_count = 0
        hist_s: List[np.ndarray] = []
        hist_y: List[np.ndarray] = []
        hist_rho: List[float] = []

        # State for Eisenstat-Walker forcing
        r_prev_abs: Optional[float] = None
        eta_prev = cfg.ew_eta_max

        def _refactor_direct() -> bool:
            nonlocal lu_cur, reuse_count, has_fresh_tangent, k_csc, e_int, f_int, min_j
            if not has_fresh_tangent:
                k_csc, _, _, min_j_t, ok_t = _asm_tangent(u, need_fe=False)
                if not ok_t or min_j_t <= settings.min_j_accept:
                    return False
                has_fresh_tangent = True
            lu_new, ok_f = _factorize_splu(k_csc)
            if not ok_f:
                return False
            lu_cur = lu_new
            lu_cache["lu"] = lu_new
            reuse_count = 0
            hist_s.clear()
            hist_y.clear()
            hist_rho.clear()
            return True

        while iters < settings.max_iter:
            if r_abs <= settings.abs_tol_n or r_rel <= settings.rel_tol:
                break

            used_reused_step = False
            if active_linear == "splu":
                if lu_cur is None:
                    if not _refactor_direct():
                        return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "linear_solve_failed"
                if cfg.reuse_mode == "lbfgs" and len(hist_s) > 0:
                    def _apply_h0(v: np.ndarray) -> np.ndarray:
                        sol_h, _ = _apply_lu(lu_cur, v)
                        return sol_h
                    t_s = time.perf_counter()
                    du_f = _lbfgs_two_loop(r_f, hist_s, hist_y, hist_rho, _apply_h0)
                    # Safeguard: if L-BFGS direction fails to descend, reset & refactor exact K_T
                    if not np.all(np.isfinite(du_f)) or float(np.dot(r_f, du_f)) >= 0.0:
                        if not _refactor_direct():
                            return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "linear_solve_failed"
                        du_f, ok_s = _apply_lu(lu_cur, -r_f)
                        if not ok_s:
                            return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "linear_solve_failed"
                    else:
                        factor_reuses += 1
                        used_reused_step = True
                else:
                    du_f, ok_s = _apply_lu(lu_cur, -r_f)
                    if not ok_s:
                        return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "linear_solve_failed"
                    if not has_fresh_tangent:
                        factor_reuses += 1
                        used_reused_step = True
            else:
                # Krylov forcing (Eisenstat-Walker Choice 2 vs fixed tight rtol)
                if cfg.ew_inexact:
                    if r_prev_abs is None or r_prev_abs <= 0.0:
                        eta = cfg.ew_eta_max
                    else:
                        eta_raw = cfg.ew_gamma * ((r_abs / r_prev_abs) ** cfg.ew_alpha)
                        eta_safe = cfg.ew_gamma * (eta_prev ** cfg.ew_alpha)
                        if eta_safe > 0.1:
                            eta_raw = max(eta_raw, eta_safe)
                        eta = min(cfg.ew_eta_max, max(1e-10, eta_raw))
                    # Ensure final step doesn't undershoot target tolerance
                    target_abs = max(settings.abs_tol_n, settings.rel_tol * f_scale)
                    eta = min(eta, max(1e-10, 0.5 * target_abs / max(r_abs, 1e-30))) if r_abs < 10.0 * target_abs else eta
                    forcing = eta
                    eta_prev = eta
                else:
                    forcing = cfg.krylov_rtol_fixed
                du_f, ok_s = _solve_krylov(k_csc, -r_f, forcing_rtol=forcing, allow_cached_ilu=(iters > 0 or True))
                if not ok_s:
                    return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "linear_solve_failed"

            slope = float(np.dot(r_f, du_f))
            # If using a reused factor/L-BFGS and direction is not descent, immediately refresh exact K_T!
            if used_reused_step and slope >= 0.0:
                if not _refactor_direct():
                    return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "linear_solve_failed"
                du_f, ok_s = _apply_lu(lu_cur, -r_f)
                if not ok_s:
                    return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "linear_solve_failed"
                slope = float(np.dot(r_f, du_f))
                used_reused_step = False

            # Line search
            alpha = 1.0
            accepted = False
            u_try_best = None
            pi_try = 0.0
            f_try = None
            j_try = 0.0
            for _ in range(settings.max_line_search):
                total_ls += 1
                u_try = u.copy()
                u_try[free] = u[free] + alpha * du_f
                e_try, f_try, j_try, ok_l = _asm_res(u_try)
                if ok_l and j_try > settings.min_j_accept:
                    pi_try = e_try - float(np.dot(f_f, u_try[free]))
                    r_try_abs = float(np.linalg.norm(f_try[free] - f_f))
                    if (
                        ((slope < 0.0) and (pi_try <= pi_val + settings.armijo_c1 * alpha * slope))
                        or (r_try_abs < (1.0 - 1e-4 * alpha) * r_abs)
                        or (r_try_abs <= settings.abs_tol_n)
                        or (r_try_abs / f_scale <= settings.rel_tol)
                    ):
                        u_try_best = u_try
                        accepted = True
                        break
                alpha *= 0.5

            if not accepted:
                # If a reused/L-BFGS step failed line search, give exact Newton one fresh shot before failing!
                if used_reused_step:
                    if not _refactor_direct():
                        return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters + 1, "line_search_exhausted"
                    du_f, ok_s = _apply_lu(lu_cur, -r_f)
                    if not ok_s:
                        return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters + 1, "linear_solve_failed"
                    slope = float(np.dot(r_f, du_f))
                    alpha = 1.0
                    for _ in range(settings.max_line_search):
                        total_ls += 1
                        u_try = u.copy()
                        u_try[free] = u[free] + alpha * du_f
                        e_try, f_try, j_try, ok_l = _asm_res(u_try)
                        if ok_l and j_try > settings.min_j_accept:
                            pi_try = e_try - float(np.dot(f_f, u_try[free]))
                            r_try_abs = float(np.linalg.norm(f_try[free] - f_f))
                            if (
                                ((slope < 0.0) and (pi_try <= pi_val + settings.armijo_c1 * alpha * slope))
                                or (r_try_abs < (1.0 - 1e-4 * alpha) * r_abs)
                                or (r_try_abs <= settings.abs_tol_n)
                                or (r_try_abs / f_scale <= settings.rel_tol)
                            ):
                                u_try_best = u_try
                                accepted = True
                                break
                        alpha *= 0.5
                    used_reused_step = False
                if not accepted:
                    return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters + 1, "line_search_exhausted"

            s_vec = u_try_best[free] - u[free]
            r_prev_f = r_f
            r_prev_abs = r_abs
            u, pi_val, f_int, min_j = u_try_best, pi_try, f_try, j_try
            iters += 1
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale
            has_fresh_tangent = False

            if r_abs <= settings.abs_tol_n or r_rel <= settings.rel_tol:
                break

            # Decide whether to reuse cached factorization or reassemble exact tangent!
            contraction = r_abs / max(r_prev_abs, 1e-30)
            if active_linear == "splu" and cfg.reuse_mode in ("modified", "lbfgs"):
                keep_factor = (
                    reuse_count < cfg.max_reuse
                    and contraction < cfg.rho_reuse
                    and alpha >= 0.5
                    and min_j > 0.05
                )
                if keep_factor:
                    reuse_count += 1
                    if cfg.reuse_mode == "lbfgs":
                        y_vec = r_f - r_prev_f
                        sy = float(np.dot(s_vec, y_vec))
                        ss = float(np.dot(s_vec, s_vec))
                        if sy > 1e-16 * max(ss, 1e-30):
                            hist_s.append(s_vec)
                            hist_y.append(y_vec)
                            hist_rho.append(1.0 / sy)
                            if len(hist_s) > cfg.lbfgs_m:
                                hist_s.pop(0)
                                hist_y.pop(0)
                                hist_rho.pop(0)
                        else:
                            # Curvature condition failed: force fresh exact Newton
                            keep_factor = False
                if not keep_factor:
                    if cfg.skip_redundant_fe:
                        k_csc, _, _, min_j_t, ok_a = _asm_tangent(u, need_fe=False)
                        if not ok_a or min_j_t <= settings.min_j_accept:
                            return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "tangent_failed"
                    else:
                        k_csc, e_int, f_int, min_j, ok_a = _asm_tangent(u, need_fe=True)
                        if not ok_a or min_j <= settings.min_j_accept:
                            return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "tangent_failed"
                        r_f = f_int[free] - f_f
                        r_abs = float(np.linalg.norm(r_f))
                        r_rel = r_abs / f_scale
                        pi_val = e_int - float(np.dot(f_f, u[free]))
                    has_fresh_tangent = True
                    lu_cur = None
                    reuse_count = 0
                    hist_s.clear()
                    hist_y.clear()
                    hist_rho.clear()
            else:
                if cfg.skip_redundant_fe:
                    k_csc, _, _, min_j_t, ok_a = _asm_tangent(u, need_fe=False)
                    if not ok_a or min_j_t <= settings.min_j_accept:
                        return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "tangent_failed"
                else:
                    k_csc, e_int, f_int, min_j, ok_a = _asm_tangent(u, need_fe=True)
                    if not ok_a or min_j <= settings.min_j_accept:
                        return False, u.reshape(base_cache.n_nodes, 3), np.zeros((base_cache.n_nodes, 3)), iters, "tangent_failed"
                    r_f = f_int[free] - f_f
                    r_abs = float(np.linalg.norm(r_f))
                    r_rel = r_abs / f_scale
                    pi_val = e_int - float(np.dot(f_f, u[free]))
                has_fresh_tangent = True
                lu_cur = None

        conv = bool((r_abs <= settings.abs_tol_n or r_rel <= settings.rel_tol) and min_j > settings.min_j_accept and np.all(np.isfinite(u)))
        react = np.zeros(base_cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(base_cache.n_nodes, 3), react.reshape(base_cache.n_nodes, 3), iters, None if conv else "max_iter_exhausted"

    def _predict(g_hi: float, g0: float, u0: np.ndarray, g1: float, u1: Optional[np.ndarray], g2: float, u2: Optional[np.ndarray]) -> np.ndarray:
        if cfg.predictor == "quadratic" and u1 is not None and u2 is not None and (g0 - g1) > 1e-12 and (g1 - g2) > 1e-12 and (g0 - g2) > 1e-12:
            l0 = ((g_hi - g1) * (g_hi - g2)) / ((g0 - g1) * (g0 - g2))
            l1 = ((g_hi - g0) * (g_hi - g2)) / ((g1 - g0) * (g1 - g2))
            l2 = ((g_hi - g0) * (g_hi - g1)) / ((g2 - g0) * (g2 - g1))
            return l0 * u0 + l1 * u1 + l2 * u2
        if u1 is not None and (g0 - g1) > 1e-12:
            return u0 + ((g_hi - g0) / (g0 - g1)) * (u0 - u1)
        return u0

    def _advance(g_lo: float, g_hi: float, u_lo: np.ndarray, u_lo1: Optional[np.ndarray], g_lo1: float, u_lo2: Optional[np.ndarray], g_lo2: float, depth: int):
        nonlocal total_substeps, total_cutbacks
        u_g = _predict(g_hi, g_lo, u_lo, g_lo1, u_lo1, g_lo2, u_lo2)
        conv, u_sol, r_sol, it_s, err = _newton_one(g_hi * f_peak, u_g, u_lo)
        total_substeps += 1
        if conv or depth >= settings.max_cutbacks:
            return conv, u_sol, r_sol, it_s, err
        total_cutbacks += 1
        g_mid = 0.5 * (g_lo + g_hi)
        c1, u1, r1, it1, e1 = _advance(g_lo, g_mid, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth + 1)
        if not c1:
            return False, u1, r1, it_s + it1, e1
        c2, u2, r2, it2, e2 = _advance(g_mid, g_hi, u1, u_lo, g_lo, u_lo1, g_lo1, depth + 1)
        return c2, u2, r2, it_s + it1 + it2, e2

    u_p = np.zeros((base_cache.n_nodes, 3), dtype=np.float64)
    u_p1: Optional[np.ndarray] = None
    u_p2: Optional[np.ndarray] = None
    g_p = 0.0
    g_p1 = 0.0
    g_p2 = 0.0
    for k in range(1, n_states):
        gk = float(gammas[k])
        conv, uk, rk, itk, err = _advance(g_p, gk, u_p, u_p1, g_p1, u_p2, g_p2, 0)
        u_out[k] = uk
        react_out[k] = rk
        total_iters += itk
        step_iters.append(itk)
        if not conv:
            all_conv = False
            fail_reason = f"inc_{k}:{err}"
            break
        u_p2, g_p2 = u_p1, g_p1
        u_p1, g_p1 = u_p, g_p
        u_p, g_p = uk, gk

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return SolverOutput(
        method=cfg.name,
        reported_converged=all_conv,
        u_m=u_out,
        reaction_forces_n=react_out,
        total_iters=total_iters,
        total_cutbacks=total_cutbacks,
        total_substeps=total_substeps,
        total_ls_evals=total_ls,
        rejected_initial_guesses=rejected_inits,
        setup_ms=float(setup_ms),
        assembly_ms=float(asm_ms),
        linear_solve_ms=float(solve_ms),
        residual_ls_ms=float(ls_ms),
        total_wall_ms=float(total_ms),
        failure_reason=fail_reason,
        step_iters=step_iters,
        extra_meta={
            "factorizations": factorizations,
            "factor_reuses": factor_reuses,
            "tangent_assemblies": tangent_assemblies,
            "krylov_iters_total": krylov_iters_total,
            "fallback_direct_count": fallback_direct_count,
            "active_linear": active_linear,
        },
    )


def make_variant_fn(cfg: VariantConfig) -> Callable[[CouponCase, SolverSettings], SolverOutput]:
    def _fn(case: CouponCase, settings: SolverSettings) -> SolverOutput:
        return solve_variant(case, settings, cfg)
    return _fn
