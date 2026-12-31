"""Frozen v0.4 M1 candidate solver for total-Lagrangian compressible neo-Hookean P1 tetra coupons.

Pure, standalone, deterministic solver exposing:
    solve(case: CouponCase, settings: SolverSettings) -> SolverOutput

Combines four complementary textbook numerical/systems mechanisms with exact
equilibrium tolerances matching SolverSettings (zero case-ID/tier/seed access,
cold-per-call caches, untouched nonlinear_fem.py continuum math):
1. Node-level precomputed CSC sparsity pattern + upper-triangular 10-block
   symmetric tangent assembly with batched matmul and direct C bincount scatter
   (eliminates coo_matrix sorting, 0.5*(K+K.T) symmetrization, and np.einsum).
2. Symmetric fill-reducing column ordering (MMD_AT_PLUS_A) for SuperLU splu/spilu.
3. 3-point Lagrange quadratic continuation predictor (safeguarded fallback to
   secant or previous equilibrium on non-finite, BC-violating, or low-J guess).
4. Pure problem-size (n_free_dofs) linear/nonlinear regime dispatch:
   - n_free < 4500: Inverse L-BFGS (Matthies-Strang rank-2 quasi-Newton)
     preconditioned by a cross-increment reused exact splu(MMD_AT_PLUS_A) factor
     with strict contraction, curvature, descent, line-search, and J safeguards.
   - n_free >= 4500: Left-preconditioned GMRES with reused spilu(MMD_AT_PLUS_A)
     and Eisenstat-Walker Choice-2 adaptive inexact Newton forcing, refreshing
     ILU on stagnation/cutback and falling back explicitly to splu if needed.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, spilu, splu

from ..nonlinear_fem import (
    NonlinearMeshCache,
    _det_and_inv_t_3x3,
    build_end_traction_force,
    lame_parameters,
)
from .schema import CouponCase, SolverOutput, SolverSettings

CANDIDATE_NAME = "v04_m1_hybrid_lbfgs_gmres_ew"
CANDIDATE_VERSION = "1.0.0"

# Fixed pure-DOF threshold for switching from direct-LU L-BFGS to preconditioned Krylov.
# Never reads case_id, tier, group, or seed.
KRYLOV_DOF_THRESHOLD = 4500

# SuperLU symmetric fill-reducing ordering for symmetric FEM tangent matrices.
PERMC_SPEC = "MMD_AT_PLUS_A"

# L-BFGS + reused-LU parameters (small/medium regime).
LBFGS_MAX_REUSE = 10
LBFGS_MAX_TOTAL_REUSE = 20
LBFGS_RHO_REUSE = 0.60
LBFGS_HISTORY_M = 8
LBFGS_MIN_J_REUSE = 0.05

# Left-preconditioned GMRES + reused-ILU + Eisenstat-Walker parameters (large regime).
ILU_DROP_TOL = 1.0e-3
ILU_FILL_FACTOR = 10.0
ILU_REUSE_MAX = 10
ILU_KRYLOV_REFRESH = 90
GMRES_RESTART = 40
GMRES_MAX_CYCLES = 6  # <= 240 inner iterations per attempt so stagnation fails fast
EW_ETA_MAX = 0.1
EW_GAMMA = 0.9
EW_ALPHA = 1.618033988749895  # golden ratio (standard Choice-2 exponent)
BALANCE_ABS_TOL_N = 1.0e-6

# 10 upper-triangular node pairs (a <= b) of a 4-node tetrahedron.
_UPPER_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 0), (0, 1), (0, 2), (0, 3),
    (1, 1), (1, 2), (1, 3),
    (2, 2), (2, 3),
    (3, 3),
)


class SymmetricCSCCache:
    """Cold-per-call mesh cache with fixed CSC sparsity pattern and upper-triangular scatter maps."""

    def __init__(self, base: NonlinearMeshCache) -> None:
        self.n_nodes = base.n_nodes
        self.n_tets = base.n_tets
        self.n_dofs = base.n_dofs
        self.free_dofs = base.free_dofs
        self.fixed_dofs = base.fixed_dofs
        self.n_free = int(base.free_dofs.size)
        self.cells = base.mesh.tetra_cells
        self.ref_grads = np.ascontiguousarray(base.ref_grads, dtype=np.float64)
        self.ref_volumes = np.ascontiguousarray(base.ref_volumes, dtype=np.float64)
        self.dot_GG_vol = np.ascontiguousarray(base.dot_GG * self.ref_volumes[:, None, None], dtype=np.float64)
        self.force_scatter_idx = np.ascontiguousarray(base.force_scatter_idx, dtype=np.int64)

        # Build sorted unique CSC sparsity pattern via node-level adjacency (9x fewer keys than DOF-level).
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

        col_node_counts = np.bincount(uniq_ncols, minlength=int(n_fn))
        indptr = np.zeros(self.n_free + 1, dtype=np.int32)
        np.cumsum(np.repeat(col_node_counts * 3, 3), out=indptr[1:])
        self.csc_nnz = int(indptr[-1])
        self.csc_indptr = indptr

        col_dof_starts = indptr[::3][:-1]
        col_starts_n = np.zeros(int(n_fn) + 1, dtype=np.int64)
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

        # Precompute flat CSC slot maps for the 10 upper-triangular node pairs (a <= b) and their mirrors.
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
                # Symmetric mirror: K[(b,j), (a,i)] = K[(a,i), (b,j)]
                for i in range(3):
                    for j in range(3):
                        s_ba[:, 3 * i + j] = pb_base + i * pb_c3 + j
                pair_data.append((a, b, False, valid, s_ab.ravel(), s_ba.ravel()))
        self._upper_pair_data = pair_data

    def _compute_f_and_j(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool]:
        u_elem = u[self.cells]  # (E, 4, 3)
        f_mat = np.matmul(np.transpose(u_elem, (0, 2, 1)), self.ref_grads)
        f_mat[:, 0, 0] += 1.0
        f_mat[:, 1, 1] += 1.0
        f_mat[:, 2, 2] += 1.0
        j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
        min_j = float(j_det.min())
        if not np.isfinite(min_j) or not np.all(np.isfinite(j_det)) or min_j <= 0.0:
            return f_mat, j_det, f_inv_t, min_j, False
        return f_mat, j_det, f_inv_t, min_j, True

    def energy_and_force(self, u_m: np.ndarray, mu: float, lam: float) -> Tuple[float, np.ndarray, float, bool]:
        u = u_m.reshape(self.n_nodes, 3)
        if not np.all(np.isfinite(u)):
            return float("nan"), np.full(self.n_dofs, np.nan), float("nan"), False
        f_mat, j_det, f_inv_t, min_j, ok = self._compute_f_and_j(u)
        if not ok:
            return float("inf"), np.full(self.n_dofs, np.nan), min_j, False

        log_j = np.log(j_det)
        f_flat = f_mat.reshape(self.n_tets, 9)
        i1 = np.sum(f_flat * f_flat, axis=1)
        w_elem = 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j * log_j)
        energy = float(np.dot(self.ref_volumes, w_elem))

        c1 = (lam * log_j - mu)[:, None, None]
        p_mat = mu * f_mat + c1 * f_inv_t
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

        g = np.matmul(self.ref_grads, np.transpose(f_inv_t, (0, 2, 1)))  # (E, 4, 3)
        vc1 = vols * c1_e
        vlam = vols * lam

        val_parts = []
        slot_parts = []
        for a, b, is_diag, valid, s_ab, s_ba in self._upper_pair_data:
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
            val_parts.append(v_ab)
            slot_parts.append(s_ab)
            if not is_diag:
                val_parts.append(v_ab)
                slot_parts.append(s_ba)

        self.k_csc.data = np.bincount(np.concatenate(slot_parts), weights=np.concatenate(val_parts), minlength=self.csc_nnz)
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
    """Inverse L-BFGS two-loop recursion returning d = -H_k r_k with H_0 = cached exact LU inverse."""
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


def solve(case: CouponCase, settings: SolverSettings) -> SolverOutput:
    """Solve finite-strain neo-Hookean cantilever coupon load path cold from pure physical inputs."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    base_cache = NonlinearMeshCache.build_coupon(case.beam_size_m, case.mesh_dims)
    mu, lam = lame_parameters(case.youngs_modulus_pa, case.poissons_ratio)
    f_peak = build_end_traction_force(base_cache.mesh, case.peak_force_n, np.asarray(case.force_direction, dtype=np.float64))
    sym_cache = SymmetricCSCCache(base_cache)
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = sym_cache.free_dofs
    fixed = sym_cache.fixed_dofs
    n_free = sym_cache.n_free
    n_states = int(settings.num_increments) + 1
    gammas = np.linspace(0.0, 1.0, n_states)
    u_out = np.zeros((n_states, sym_cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, sym_cache.n_nodes, 3), dtype=np.float64)

    # Pure DOF-count dispatch (never inspects case_id, tier, group, or seed).
    use_krylov = n_free >= KRYLOV_DOF_THRESHOLD
    active_linear = "gmres_ilu_ew" if use_krylov else "splu_lbfgs"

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

    # Cold-per-call factor/preconditioner caches (never leak across solve() calls).
    lu_cache: Dict[str, Any] = {"lu": None, "uses": 0}
    ilu_cache: Dict[str, Any] = {"op": None, "uses": 0, "last_k_it": 0}

    def _asm_tangent(u: np.ndarray, need_fe: bool = True):
        nonlocal asm_ms, tangent_assemblies
        tangent_assemblies += 1
        t_a = time.perf_counter()
        out = sym_cache.assemble_tangent_csc(u, mu, lam, return_force_and_energy=need_fe)
        asm_ms += (time.perf_counter() - t_a) * 1000.0
        return out

    def _asm_res(u: np.ndarray):
        nonlocal ls_ms
        t_l = time.perf_counter()
        out = sym_cache.energy_and_force(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        return out

    def _factorize_splu(k_csc: sparse.csc_matrix):
        nonlocal solve_ms, factorizations
        t_s = time.perf_counter()
        factorizations += 1
        try:
            lu = splu(k_csc, permc_spec=PERMC_SPEC)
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
            ilu = spilu(k_csc, drop_tol=ILU_DROP_TOL, fill_factor=ILU_FILL_FACTOR, permc_spec=PERMC_SPEC)
            return LinearOperator(k_csc.shape, matvec=ilu.solve, dtype=np.float64)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            return None

    def _solve_krylov(k_csc: sparse.csc_matrix, rhs: np.ndarray, forcing_rtol: float) -> Tuple[np.ndarray, bool]:
        nonlocal solve_ms, krylov_iters_total, fallback_direct_count, factor_reuses, factorizations
        t_s = time.perf_counter()
        rhs_norm = max(float(np.linalg.norm(rhs)), 1e-16)
        atol_val = 1e-12 * rhs_norm

        can_reuse = (
            ilu_cache["op"] is not None
            and ilu_cache["uses"] < ILU_REUSE_MAX
            and ilu_cache["last_k_it"] <= ILU_KRYLOV_REFRESH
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

        def _run_gmres(op: LinearOperator) -> Tuple[Optional[np.ndarray], int, int]:
            k_it = [0]

            def _cb(_rk):
                k_it[0] += 1

            try:
                sol_g, info_g = gmres(
                    k_csc, rhs, M=op, rtol=forcing_rtol, atol=atol_val,
                    restart=GMRES_RESTART, maxiter=GMRES_MAX_CYCLES, callback=_cb, callback_type="pr_norm",
                )
                return sol_g, int(info_g), k_it[0]
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                return None, -1, k_it[0]

        sol = None
        ok = False
        if m_op is not None:
            sol, info, kit = _run_gmres(m_op)
            krylov_iters_total += kit
            ilu_cache["last_k_it"] = kit
            if info == 0 and sol is not None and np.all(np.isfinite(sol)):
                ok = True
            elif not tried_fresh:
                # Recompute fresh ILU once if cached preconditioner stagnated or threw.
                m_op = _build_ilu(k_csc)
                ilu_cache["op"] = m_op
                ilu_cache["uses"] = 0
                if m_op is not None:
                    sol, info, kit = _run_gmres(m_op)
                    krylov_iters_total += kit
                    ilu_cache["last_k_it"] = kit
                    if info == 0 and sol is not None and np.all(np.isfinite(sol)):
                        ok = True

        if not ok:
            # Explicit direct fallback counted in both fallback_direct_count and factorizations.
            fallback_direct_count += 1
            factorizations += 1
            try:
                lu = splu(k_csc, permc_spec=PERMC_SPEC)
                sol = lu.solve(rhs)
                ok = bool(np.all(np.isfinite(sol)))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                return np.full_like(rhs, np.nan), False

        solve_ms += (time.perf_counter() - t_s) * 1000.0
        return sol, ok

    def _is_converged(r_abs_v: float, r_rel_v: float, f_int_v: np.ndarray, f_v_all: np.ndarray, f_ext_sum: np.ndarray, bal_tol: float) -> bool:
        if not (r_abs_v <= settings.abs_tol_n or r_rel_v <= settings.rel_tol):
            return False
        react_sum = (f_int_v[fixed] - f_v_all[fixed]).reshape(-1, 3).sum(axis=0)
        net_bal = float(np.linalg.norm(f_ext_sum + react_sum))
        return bool(net_bal <= bal_tol)

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal total_ls, rejected_inits, factor_reuses
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), settings.force_norm_floor_n)
        f_ext_sum = f_ext_n.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1e-4)

        u = np.asarray(u_init, dtype=np.float64).reshape(-1).copy()
        u_ok = bool(np.all(np.isfinite(u)) and (fixed.size == 0 or float(np.max(np.abs(u[fixed]))) <= 1e-12))
        has_fresh_tangent = False
        k_csc: Optional[sparse.csc_matrix] = None
        can_reuse_prev_lu = (not use_krylov) and (lu_cache["lu"] is not None) and (lu_cache["uses"] < LBFGS_MAX_TOTAL_REUSE)
        if u_ok:
            u[fixed] = 0.0
            if can_reuse_prev_lu:
                e_int, f_int, min_j, ok_a = _asm_res(u)
            else:
                k_csc, e_int, f_int, min_j, ok_a = _asm_tangent(u, need_fe=True)
                has_fresh_tangent = True
            if not ok_a or min_j <= settings.min_j_accept:
                u_ok = False
        if not u_ok:
            rejected_inits += 1
            u = np.asarray(u_fb, dtype=np.float64).reshape(-1).copy()
            if not np.all(np.isfinite(u)):
                return False, np.zeros((sym_cache.n_nodes, 3)), np.zeros((sym_cache.n_nodes, 3)), 0, "invalid_init"
            u[fixed] = 0.0
            k_csc, e_int, f_int, min_j, ok_a = _asm_tangent(u, need_fe=True)
            has_fresh_tangent = True
            if not ok_a or min_j <= settings.min_j_accept:
                return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        iters = 0

        lu_cur = lu_cache["lu"] if (can_reuse_prev_lu and not has_fresh_tangent) else None
        reuse_count = 0
        hist_s: List[np.ndarray] = []
        hist_y: List[np.ndarray] = []
        hist_rho: List[float] = []

        r_prev_abs: Optional[float] = None

        def _refactor_direct() -> bool:
            nonlocal lu_cur, reuse_count, has_fresh_tangent, k_csc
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
            lu_cache["uses"] = 0
            reuse_count = 0
            hist_s.clear()
            hist_y.clear()
            hist_rho.clear()
            return True

        while iters < settings.max_iter:
            if _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol):
                break

            used_reused_step = False
            if not use_krylov:
                if lu_cur is None:
                    if not _refactor_direct():
                        return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "linear_solve_failed"
                if len(hist_s) > 0:
                    def _apply_h0(v: np.ndarray) -> np.ndarray:
                        sol_h, _ = _apply_lu(lu_cur, v)
                        return sol_h

                    du_f = _lbfgs_two_loop(r_f, hist_s, hist_y, hist_rho, _apply_h0)
                    if not np.all(np.isfinite(du_f)) or float(np.dot(r_f, du_f)) >= 0.0:
                        if not _refactor_direct():
                            return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "linear_solve_failed"
                        du_f, ok_s = _apply_lu(lu_cur, -r_f)
                        if not ok_s:
                            return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "linear_solve_failed"
                    else:
                        factor_reuses += 1
                        lu_cache["uses"] += 1
                        used_reused_step = True
                else:
                    du_f, ok_s = _apply_lu(lu_cur, -r_f)
                    if not ok_s:
                        return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "linear_solve_failed"
                    if not has_fresh_tangent:
                        factor_reuses += 1
                        lu_cache["uses"] += 1
                        used_reused_step = True
            else:
                # Eisenstat-Walker Choice-2 adaptive inexact Newton forcing (bounded by EW_ETA_MAX=0.1).
                if r_prev_abs is None or r_prev_abs <= 0.0:
                    eta = EW_ETA_MAX
                else:
                    eta_raw = EW_GAMMA * ((r_abs / r_prev_abs) ** EW_ALPHA)
                    eta = min(EW_ETA_MAX, max(1e-10, eta_raw))
                target_abs = max(settings.abs_tol_n, settings.rel_tol * f_scale)
                if r_abs < 10.0 * target_abs:
                    eta = min(eta, max(1e-10, 0.5 * target_abs / max(r_abs, 1e-30)))
                du_f, ok_s = _solve_krylov(k_csc, -r_f, forcing_rtol=eta)
                if not ok_s:
                    return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "linear_solve_failed"

            slope = float(np.dot(r_f, du_f))
            if used_reused_step and slope >= 0.0:
                if not _refactor_direct():
                    return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "linear_solve_failed"
                du_f, ok_s = _apply_lu(lu_cur, -r_f)
                if not ok_s:
                    return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "linear_solve_failed"
                slope = float(np.dot(r_f, du_f))
                used_reused_step = False

            def _line_search(direction: np.ndarray, dir_slope: float):
                nonlocal total_ls
                alpha_l = 1.0
                for _ in range(settings.max_line_search):
                    total_ls += 1
                    u_try = u.copy()
                    u_try[free] = u[free] + alpha_l * direction
                    e_t, f_t, j_t, ok_l = _asm_res(u_try)
                    if ok_l and j_t > settings.min_j_accept:
                        pi_t = e_t - float(np.dot(f_f, u_try[free]))
                        r_t_abs = float(np.linalg.norm(f_t[free] - f_f))
                        if (
                            ((dir_slope < 0.0) and (pi_t <= pi_val + settings.armijo_c1 * alpha_l * dir_slope))
                            or (r_t_abs < (1.0 - 1e-4 * alpha_l) * r_abs)
                            or (r_t_abs <= settings.abs_tol_n)
                            or (r_t_abs / f_scale <= settings.rel_tol)
                        ):
                            return True, u_try, pi_t, f_t, j_t, alpha_l
                    alpha_l *= 0.5
                return False, None, 0.0, None, 0.0, 0.0

            accepted, u_try_best, pi_try, f_try, j_try, alpha = _line_search(du_f, slope)
            if not accepted and used_reused_step:
                # Reused/L-BFGS direction stalled: give exact Newton one fresh refactorized attempt.
                if not _refactor_direct():
                    return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters + 1, "line_search_exhausted"
                du_f, ok_s = _apply_lu(lu_cur, -r_f)
                if not ok_s:
                    return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters + 1, "linear_solve_failed"
                slope = float(np.dot(r_f, du_f))
                accepted, u_try_best, pi_try, f_try, j_try, alpha = _line_search(du_f, slope)

            if not accepted:
                return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters + 1, "line_search_exhausted"

            s_vec = u_try_best[free] - u[free]
            r_prev_f = r_f
            r_prev_abs = r_abs
            u, pi_val, f_int, min_j = u_try_best, pi_try, f_try, j_try
            iters += 1
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale
            has_fresh_tangent = False

            if _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol):
                if (not use_krylov) and (min_j <= LBFGS_MIN_J_REUSE or lu_cache["uses"] >= LBFGS_MAX_TOTAL_REUSE):
                    lu_cache["lu"] = None
                    lu_cache["uses"] = 0
                break

            if not use_krylov:
                contraction = r_abs / max(r_prev_abs, 1e-30)
                keep_factor = (
                    reuse_count < LBFGS_MAX_REUSE
                    and lu_cache["uses"] < LBFGS_MAX_TOTAL_REUSE
                    and contraction < LBFGS_RHO_REUSE
                    and alpha >= 0.5
                    and min_j > LBFGS_MIN_J_REUSE
                )
                if keep_factor:
                    y_vec = r_f - r_prev_f
                    sy = float(np.dot(s_vec, y_vec))
                    ss = float(np.dot(s_vec, s_vec))
                    if sy > 1e-16 * max(ss, 1e-30):
                        reuse_count += 1
                        hist_s.append(s_vec)
                        hist_y.append(y_vec)
                        hist_rho.append(1.0 / sy)
                        if len(hist_s) > LBFGS_HISTORY_M:
                            hist_s.pop(0)
                            hist_y.pop(0)
                            hist_rho.pop(0)
                    else:
                        keep_factor = False
                if not keep_factor:
                    k_csc, _, _, min_j_t, ok_a = _asm_tangent(u, need_fe=False)
                    if not ok_a or min_j_t <= settings.min_j_accept:
                        return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "tangent_failed"
                    has_fresh_tangent = True
                    lu_cur = None
                    reuse_count = 0
                    hist_s.clear()
                    hist_y.clear()
                    hist_rho.clear()
            else:
                k_csc, _, _, min_j_t, ok_a = _asm_tangent(u, need_fe=False)
                if not ok_a or min_j_t <= settings.min_j_accept:
                    return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "tangent_failed"
                has_fresh_tangent = True

        conv = bool(
            _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol)
            and min_j > settings.min_j_accept
            and np.all(np.isfinite(u))
        )
        react = np.zeros(sym_cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(sym_cache.n_nodes, 3), react.reshape(sym_cache.n_nodes, 3), iters, None if conv else "max_iter_exhausted"

    def _predict(g_hi: float, g0: float, u0: np.ndarray, g1: float, u1: Optional[np.ndarray], g2: float, u2: Optional[np.ndarray]) -> np.ndarray:
        if u1 is not None and u2 is not None and (g0 - g1) > 1e-12 and (g1 - g2) > 1e-12 and (g0 - g2) > 1e-12:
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
        # Force fresh preconditioner/factor after a cutback.
        ilu_cache["op"] = None
        ilu_cache["uses"] = 0
        lu_cache["lu"] = None
        lu_cache["uses"] = 0
        g_mid = 0.5 * (g_lo + g_hi)
        c1, u1, r1, it1, e1 = _advance(g_lo, g_mid, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth + 1)
        if not c1:
            return False, u1, r1, it_s + it1, e1
        c2, u2, r2, it2, e2 = _advance(g_mid, g_hi, u1, u_lo, g_lo, u_lo1, g_lo1, depth + 1)
        return c2, u2, r2, it_s + it1 + it2, e2

    u_p = np.zeros((sym_cache.n_nodes, 3), dtype=np.float64)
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
        method=CANDIDATE_NAME,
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
            "candidate_version": CANDIDATE_VERSION,
            "active_linear": active_linear,
            "n_free_dofs": n_free,
            "factorizations": factorizations,
            "factor_reuses": factor_reuses,
            "tangent_assemblies": tangent_assemblies,
            "krylov_iters_total": krylov_iters_total,
            "fallback_direct_count": fallback_direct_count,
        },
    )
