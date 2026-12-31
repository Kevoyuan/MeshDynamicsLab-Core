"""G1 first-principles numerical mechanisms, targeted ablations, and documented negative variants.

All solvers strictly operate on immutable ExplicitMeshProblem physical inputs with identical
SolverSettings equilibrium tolerances, zero case-ID/seed/reference access, and cold-per-call state.

Three qualitatively distinct mechanisms investigated in G1:
1. g1_reordered_adaptive_lbfgs (Mechanism 1):
   Fill-reducing node-level RCM permutation built directly into CSC assembly + threshold-pivoted
   COLAMD direct factorization (below memory-safe DOF bound) + cross-step L-BFGS curvature carryover
   with predictor secant injection + measured cost-amortized 2-step geometric-mean factor refresh.
   Above DIRECT_LU_MAX_DOFS (24,000), automatically switches to sparse-memory RCM-ordered
   spilu(NATURAL) + adaptive-refresh GMRES (NEVER blindly running direct LU at 50k).
2. g1_matrix_free_pcg_hybrid (Mechanism 2):
   Exact matrix-free element tangent action K(u)v (reusing cached F^{-T}, c1) + safeguarded
   symmetric Preconditioned Conjugate Gradient (PCG) preconditioned by stale fill-reduced LU
   (below 24,000 DOFs) with cumulative-Krylov-time adaptive refresh; switches to matrix-free
   GMRES with cached RCM-spilu above 24,000 DOFs.
3. g1_adaptive_krylov_rcm_ilu (Mechanism 3):
   Pure sparse-memory inexact Newton-Krylov (ZERO direct splu at ANY DOF size): RCM-ordered
   spilu(NATURAL) + Eisenstat-Walker Choice-2 GMRES + measured cost-amortized adaptive ILU refresh
   + dynamic break-even selector between exact matrix-free K(u)v and assembled CSC SpMV.

Targeted single-factor ablations of Mechanism 1 and documented failed exploratory variants
(spilu-LBFGS without Krylov, 3x3 block-Jacobi matrix-free PCG) are also exposed here for
reproducible ledger verification via custom_solver_spec.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, spilu, splu

from ..nonlinear_fem import lame_parameters
from ..solver_research.candidate import (
    BALANCE_ABS_TOL_N,
    EW_ALPHA,
    EW_ETA_MAX,
    EW_GAMMA,
    GMRES_MAX_CYCLES,
    GMRES_RESTART,
    _lbfgs_two_loop,
)
from .contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from .g1_cache import ReorderedMeshCache

G1_VERSION = "0.5.1-g1"

# Pure DOF-count resource-safety boundary: direct LU stays < ~900 MB below 24k DOFs on 16 GiB Mac;
# above 24k DOFs, solvers NEVER invoke direct splu and stay strictly in sparse-memory ILU/Krylov.
DIRECT_LU_MAX_DOFS = 24000


def _predict_quadratic(
    g_hi: float,
    g0: float,
    u0: np.ndarray,
    g1: float,
    u1: Optional[np.ndarray],
    g2: float,
    u2: Optional[np.ndarray],
) -> np.ndarray:
    if u1 is not None and u2 is not None and (g0 - g1) > 1e-12 and (g1 - g2) > 1e-12 and (g0 - g2) > 1e-12:
        l0 = ((g_hi - g1) * (g_hi - g2)) / ((g0 - g1) * (g0 - g2))
        l1 = ((g_hi - g0) * (g_hi - g2)) / ((g1 - g0) * (g1 - g2))
        l2 = ((g_hi - g0) * (g_hi - g1)) / ((g2 - g0) * (g2 - g1))
        return l0 * u0 + l1 * u1 + l2 * u2
    if u1 is not None and (g0 - g1) > 1e-12:
        return u0 + ((g_hi - g0) / (g0 - g1)) * (u0 - u1)
    return u0


def _ew_forcing(
    r_abs: float,
    r_prev_abs: Optional[float],
    f_scale: float,
    settings: SolverSettings,
    eta_max: float = EW_ETA_MAX,
) -> float:
    if r_prev_abs is None or r_prev_abs <= 0.0:
        eta = eta_max
    else:
        eta_raw = EW_GAMMA * ((r_abs / r_prev_abs) ** EW_ALPHA)
        eta = min(eta_max, max(1.0e-10, eta_raw))
    target_abs = max(settings.abs_tol_n, settings.rel_tol * f_scale)
    if r_abs < 10.0 * target_abs:
        eta = min(eta, max(1.0e-10, 0.5 * target_abs / max(r_abs, 1.0e-30)))
    return float(eta)


def _safeguarded_pcg(
    matvec: Callable[[np.ndarray], np.ndarray],
    precond: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    rtol: float,
    atol: float,
    maxiter: int = 25,
) -> Tuple[np.ndarray, int, bool, bool]:
    """Exact PCG with strict SPD curvature safeguards; returns (x, iters, converged, non_spd)."""
    x = np.zeros_like(rhs)
    r = rhs.copy()
    bnorm = float(np.linalg.norm(rhs))
    tol = max(rtol * bnorm, atol)
    if bnorm <= tol:
        return x, 0, True, False
    z = precond(r)
    rz = float(np.dot(r, z))
    if not np.isfinite(rz) or rz <= 0.0:
        return x, 0, False, True
    p = z.copy()
    for it in range(1, maxiter + 1):
        ap = matvec(p)
        pap = float(np.dot(p, ap))
        if not np.isfinite(pap) or pap <= 0.0:
            return x, it, False, True
        alpha = rz / pap
        x += alpha * p
        r -= alpha * ap
        rnorm = float(np.linalg.norm(r))
        if not np.isfinite(rnorm):
            return x, it, False, True
        if rnorm <= tol:
            return x, it, True, False
        z = precond(r)
        rz_new = float(np.dot(r, z))
        if not np.isfinite(rz_new) or rz_new <= 0.0:
            return x, it, False, True
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    return x, maxiter, False, False


def _is_state_converged(
    r_abs_v: float,
    r_rel_v: float,
    f_int_v: np.ndarray,
    f_v_all: np.ndarray,
    fixed: np.ndarray,
    f_ext_sum: np.ndarray,
    bal_tol: float,
    settings: SolverSettings,
) -> bool:
    if not (r_abs_v <= settings.abs_tol_n or r_rel_v <= settings.rel_tol):
        return False
    react_sum = (f_int_v[fixed] - f_v_all[fixed]).reshape(-1, 3).sum(axis=0)
    net_bal = float(np.linalg.norm(f_ext_sum + react_sum))
    return bool(net_bal <= bal_tol)


# =============================================================================
# MECHANISM 1: Fill-Reducing RCM Ordering + Cross-Step Cost-Adaptive L-BFGS
#              (with sparse-memory RCM-ILU adaptive GMRES above 24k DOFs)
# =============================================================================

def _solve_reordered_adaptive_lbfgs_impl(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    method_name: str = "g1_reordered_adaptive_lbfgs",
    ordering: str = "rcm",
    permc_spec: str = "COLAMD",
    diag_pivot_thresh: float = 0.01,
    carry_cross_step: bool = True,
    lbfgs_history_m: int = 16,
    use_cost_adaptive_refresh: bool = True,
    cost_weight: float = 1.0,
    krylov_dof_threshold: int = DIRECT_LU_MAX_DOFS,
    ilu_drop_tol: float = 5.0e-4,
    ilu_fill_factor: float = 15.0,
    ilu_permc_spec: str = "NATURAL",
    ilu_refresh_cost_ratio: float = 1.5,
) -> SolverOutput:
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    cache = ReorderedMeshCache(problem, ordering=ordering, build_csc_scatter=True)
    f_peak = problem.nodal_peak_forces_n
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = cache.free_dofs
    fixed = cache.fixed_dofs
    n_free = cache.n_free
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    n_states = int(gammas.size)
    u_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)

    use_krylov = n_free >= krylov_dof_threshold
    active_linear = "rcm_spilu_adaptive_gmres" if use_krylov else "rcm_splu_cross_lbfgs"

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

    # Cold-per-call state for direct LU + cross-step L-BFGS carryover (100% deterministic algebraic cost model)
    lu_state: Dict[str, Any] = {
        "lu": None,
        "uses": 0,
        "work_ratio": 15.0,
        "lu_nnz": 0,
        "hist_s": [],
        "hist_y": [],
        "hist_rho": [],
        "u_last_conv": np.zeros(cache.n_dofs, dtype=np.float64),
        "f_int_last_conv": np.zeros(cache.n_dofs, dtype=np.float64),
        "has_last_conv": False,
    }
    # Cold-per-call state for large-scale sparse-memory ILU-GMRES (100% deterministic Krylov work budget)
    ilu_state: Dict[str, Any] = {
        "op": None,
        "uses": 0,
        "cum_k_iters": 0,
        "k_iter_budget": 180,
        "last_k_it": 0,
        "ilu_nnz": 0,
    }

    def _eval_res(u: np.ndarray):
        nonlocal ls_ms
        t_l = time.perf_counter()
        out = cache.energy_and_force_with_state(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        return out

    def _asm_from_state(st: Tuple[np.ndarray, np.ndarray]) -> Tuple[sparse.csc_matrix, bool, float]:
        nonlocal asm_ms, tangent_assemblies
        tangent_assemblies += 1
        t_a = time.perf_counter()
        k_csc, ok = cache.assemble_tangent_from_state(st, mu, lam)
        dt = (time.perf_counter() - t_a) * 1000.0
        asm_ms += dt
        return k_csc, ok, dt

    def _factorize_splu(k_csc: sparse.csc_matrix) -> Tuple[Any, bool, float]:
        nonlocal solve_ms, factorizations
        t_s = time.perf_counter()
        factorizations += 1
        lu = None
        try:
            lu = splu(k_csc, permc_spec=permc_spec, diag_pivot_thresh=diag_pivot_thresh)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            if diag_pivot_thresh < 1.0:
                try:
                    lu = splu(k_csc, permc_spec=permc_spec, diag_pivot_thresh=1.0)
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    lu = None
        dt = (time.perf_counter() - t_s) * 1000.0
        solve_ms += dt
        return lu, lu is not None, dt

    def _apply_lu(lu_obj: Any, rhs: np.ndarray) -> Tuple[np.ndarray, bool]:
        nonlocal solve_ms
        t_s = time.perf_counter()
        try:
            sol = lu_obj.solve(rhs)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            return np.full_like(rhs, np.nan), False
        solve_ms += (time.perf_counter() - t_s) * 1000.0
        return sol, bool(np.all(np.isfinite(sol)))

    def _build_ilu(k_csc: sparse.csc_matrix, drop_tol: float, fill_factor: float) -> Tuple[Optional[LinearOperator], float, int]:
        nonlocal factorizations
        factorizations += 1
        t_i = time.perf_counter()
        try:
            ilu = spilu(k_csc, drop_tol=drop_tol, fill_factor=fill_factor, permc_spec=ilu_permc_spec)
            dt = (time.perf_counter() - t_i) * 1000.0
            return LinearOperator(k_csc.shape, matvec=ilu.solve, dtype=np.float64), dt, int(ilu.nnz)
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            dt = (time.perf_counter() - t_i) * 1000.0
            return None, dt, 0

    def _solve_krylov_ilu(k_csc: sparse.csc_matrix, rhs: np.ndarray, forcing_rtol: float) -> Tuple[np.ndarray, bool]:
        nonlocal solve_ms, krylov_iters_total, fallback_direct_count, factor_reuses, factorizations
        t_s = time.perf_counter()
        rhs_norm = max(float(np.linalg.norm(rhs)), 1.0e-16)
        atol_val = 1.0e-12 * rhs_norm

        need_refresh = (
            ilu_state["op"] is None
            or ilu_state["uses"] >= 15
            or ilu_state["last_k_it"] > 110
            or (ilu_state["cum_k_iters"] > ilu_state["k_iter_budget"] and ilu_state["last_k_it"] >= 35)
        )
        tried_fresh = False
        if not need_refresh:
            m_op = ilu_state["op"]
            ilu_state["uses"] += 1
            factor_reuses += 1
        else:
            m_op, _, nnz_i = _build_ilu(k_csc, ilu_drop_tol, ilu_fill_factor)
            ilu_state["op"] = m_op
            ilu_state["uses"] = 0
            ilu_state["cum_k_iters"] = 0
            ilu_state["ilu_nnz"] = nnz_i
            ilu_w = float(nnz_i) / max(float(n_free), 1.0)
            ilu_state["k_iter_budget"] = int(max(120.0, min(400.0, ilu_refresh_cost_ratio * 0.60 * ilu_w)))
            tried_fresh = True

        restart_k = 50 if n_free >= 20000 else GMRES_RESTART
        max_cyc = 8 if n_free >= 20000 else GMRES_MAX_CYCLES

        def _run_gmres(op: LinearOperator) -> Tuple[Optional[np.ndarray], int, int, float]:
            k_it = [0]
            t_g = time.perf_counter()

            def _cb(_rk):
                k_it[0] += 1

            try:
                sol_g, info_g = gmres(
                    k_csc,
                    rhs,
                    M=op,
                    rtol=forcing_rtol,
                    atol=atol_val,
                    restart=restart_k,
                    maxiter=max_cyc,
                    callback=_cb,
                    callback_type="pr_norm",
                )
                return sol_g, int(info_g), k_it[0], (time.perf_counter() - t_g) * 1000.0
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                return None, -1, k_it[0], (time.perf_counter() - t_g) * 1000.0

        sol = None
        ok = False
        if m_op is not None:
            sol, info, kit, _ = _run_gmres(m_op)
            krylov_iters_total += kit
            ilu_state["last_k_it"] = kit
            ilu_state["cum_k_iters"] += kit
            if info == 0 and sol is not None and np.all(np.isfinite(sol)):
                ok = True
            elif not tried_fresh:
                m_op, _, nnz_i = _build_ilu(k_csc, ilu_drop_tol, ilu_fill_factor)
                ilu_state["op"] = m_op
                ilu_state["uses"] = 0
                ilu_state["cum_k_iters"] = 0
                ilu_state["ilu_nnz"] = nnz_i
                ilu_w = float(nnz_i) / max(float(n_free), 1.0)
                ilu_state["k_iter_budget"] = int(max(120.0, min(400.0, ilu_refresh_cost_ratio * 0.60 * ilu_w)))
                if m_op is not None:
                    sol, info, kit, _ = _run_gmres(m_op)
                    krylov_iters_total += kit
                    ilu_state["last_k_it"] = kit
                    ilu_state["cum_k_iters"] += kit
                    if info == 0 and sol is not None and np.all(np.isfinite(sol)):
                        ok = True

        # Retry tighter ILU before ever considering direct fallback (and NEVER direct LU >= DIRECT_LU_MAX_DOFS!)
        if not ok:
            m_tight, _, nnz_i = _build_ilu(k_csc, 0.4 * ilu_drop_tol, min(25.0, ilu_fill_factor * 1.5))
            if m_tight is not None:
                ilu_state["op"] = m_tight
                ilu_state["uses"] = 0
                ilu_state["cum_k_iters"] = 0
                ilu_state["ilu_nnz"] = nnz_i
                ilu_w = float(nnz_i) / max(float(n_free), 1.0)
                ilu_state["k_iter_budget"] = int(max(120.0, min(400.0, ilu_refresh_cost_ratio * 0.60 * ilu_w)))
                sol, info, kit, _ = _run_gmres(m_tight)
                krylov_iters_total += kit
                ilu_state["last_k_it"] = kit
                ilu_state["cum_k_iters"] += kit
                if info == 0 and sol is not None and np.all(np.isfinite(sol)):
                    ok = True

        if not ok and n_free < DIRECT_LU_MAX_DOFS:
            fallback_direct_count += 1
            factorizations += 1
            try:
                lu = splu(k_csc, permc_spec=permc_spec, diag_pivot_thresh=diag_pivot_thresh)
                sol = lu.solve(rhs)
                ok = bool(np.all(np.isfinite(sol)))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                ok = False

        solve_ms += (time.perf_counter() - t_s) * 1000.0
        if not ok or sol is None:
            return np.full_like(rhs, np.nan), False
        return sol, True

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal total_ls, rejected_inits, factor_reuses
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), float(settings.force_norm_floor_n))
        f_ext_sum = f_ext_n.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1.0e-4)
        target_tol = max(float(settings.abs_tol_n), float(settings.rel_tol) * f_scale)

        u = np.asarray(u_init, dtype=np.float64).reshape(-1).copy()
        u_ok = bool(np.all(np.isfinite(u)) and (fixed.size == 0 or float(np.max(np.abs(u[fixed]))) <= 1e-12))
        if u_ok:
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                u_ok = False
        if not u_ok:
            rejected_inits += 1
            u = np.asarray(u_fb, dtype=np.float64).reshape(-1).copy()
            if not np.all(np.isfinite(u)):
                return False, np.zeros((cache.n_nodes, 3)), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        iters = 0

        hist_s: List[np.ndarray] = lu_state["hist_s"]
        hist_y: List[np.ndarray] = lu_state["hist_y"]
        hist_rho: List[float] = lu_state["hist_rho"]

        if not use_krylov:
            if not carry_cross_step:
                hist_s.clear()
                hist_y.clear()
                hist_rho.clear()
            elif lu_state["lu"] is not None and lu_state["has_last_conv"]:
                # Predictor secant injection: captures dominant tangent change along continuation path!
                sp = u[free] - lu_state["u_last_conv"][free]
                yp = f_int[free] - lu_state["f_int_last_conv"][free]
                sy = float(np.dot(sp, yp))
                ss = float(np.dot(sp, sp))
                if sy > 1.0e-16 * max(ss, 1.0e-30):
                    hist_s.append(sp)
                    hist_y.append(yp)
                    hist_rho.append(1.0 / sy)
                    while len(hist_s) > lbfgs_history_m:
                        hist_s.pop(0)
                        hist_y.pop(0)
                        hist_rho.pop(0)

        reuse_in_step = 0
        prev_contr: Optional[float] = None
        r_prev_abs: Optional[float] = None

        def _refactor_direct(cur_st: Tuple[np.ndarray, np.ndarray]) -> bool:
            nonlocal reuse_in_step, prev_contr
            k_csc, ok_a, _ = _asm_from_state(cur_st)
            if not ok_a:
                return False
            lu_new, ok_f, _ = _factorize_splu(k_csc)
            if not ok_f:
                return False
            lu_nnz = int(lu_new.nnz)
            front_w = float(lu_nnz) / max(float(n_free), 1.0)
            # Deterministic algebraic work ratio (fac+asm flops / backsolve+residual flops)
            alg_ratio = (0.30 * float(lu_nnz) * front_w + 1200.0 * float(cache.n_tets)) / max(
                2.0 * float(lu_nnz) + 300.0 * float(cache.n_tets), 1.0
            )
            lu_state["lu"] = lu_new
            lu_state["lu_nnz"] = lu_nnz
            lu_state["uses"] = 0
            lu_state["work_ratio"] = max(alg_ratio, 4.0)
            reuse_in_step = 0
            prev_contr = None
            hist_s.clear()
            hist_y.clear()
            hist_rho.clear()
            return True

        while iters < settings.max_iter:
            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                break

            used_reused_step = False
            if not use_krylov:
                if (lu_state["lu"] is None) or (not use_cost_adaptive_refresh and lu_state["uses"] >= 20):
                    if not _refactor_direct(st):
                        return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                    du_f, ok_s = _apply_lu(lu_state["lu"], -r_f)
                    if not ok_s:
                        return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                elif len(hist_s) > 0:
                    def _apply_h0(v: np.ndarray) -> np.ndarray:
                        sol_h, _ = _apply_lu(lu_state["lu"], v)
                        return sol_h

                    du_f = _lbfgs_two_loop(r_f, hist_s, hist_y, hist_rho, _apply_h0)
                    if not np.all(np.isfinite(du_f)) or float(np.dot(r_f, du_f)) >= 0.0:
                        if not _refactor_direct(st):
                            return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                        du_f, ok_s = _apply_lu(lu_state["lu"], -r_f)
                        if not ok_s:
                            return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                    else:
                        factor_reuses += 1
                        lu_state["uses"] += 1
                        used_reused_step = True
                else:
                    du_f, ok_s = _apply_lu(lu_state["lu"], -r_f)
                    if not ok_s:
                        return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                    factor_reuses += 1
                    lu_state["uses"] += 1
                    used_reused_step = True
            else:
                k_csc, ok_a, _ = _asm_from_state(st)
                if not ok_a:
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "tangent_failed"
                eta = _ew_forcing(r_abs, r_prev_abs, f_scale, settings)
                du_f, ok_s = _solve_krylov_ilu(k_csc, -r_f, forcing_rtol=eta)
                if not ok_s:
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"

            slope = float(np.dot(r_f, du_f))
            if used_reused_step and slope >= 0.0:
                if not _refactor_direct(st):
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                du_f, ok_s = _apply_lu(lu_state["lu"], -r_f)
                if not ok_s:
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                slope = float(np.dot(r_f, du_f))
                used_reused_step = False

            def _line_search(direction: np.ndarray, dir_slope: float):
                nonlocal total_ls
                alpha_l = 1.0
                for _ in range(settings.max_line_search):
                    total_ls += 1
                    u_try = u.copy()
                    u_try[free] = u[free] + alpha_l * direction
                    e_t, f_t, j_t, ok_l, st_t = _eval_res(u_try)
                    if ok_l and j_t > settings.min_j_accept and st_t is not None:
                        pi_t = e_t - float(np.dot(f_f, u_try[free]))
                        r_t_abs = float(np.linalg.norm(f_t[free] - f_f))
                        if (
                            ((dir_slope < 0.0) and (pi_t <= pi_val + settings.armijo_c1 * alpha_l * dir_slope))
                            or (r_t_abs < (1.0 - 1.0e-4 * alpha_l) * r_abs)
                            or (r_t_abs <= settings.abs_tol_n)
                            or (r_t_abs / f_scale <= settings.rel_tol)
                        ):
                            return True, u_try, pi_t, f_t, j_t, st_t, alpha_l
                    alpha_l *= 0.5
                return False, None, 0.0, None, 0.0, None, 0.0

            accepted, u_best, pi_best, f_best, j_best, st_best, alpha = _line_search(du_f, slope)
            if not accepted and used_reused_step:
                if not _refactor_direct(st):
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters + 1, "line_search_exhausted"
                du_f, ok_s = _apply_lu(lu_state["lu"], -r_f)
                if not ok_s:
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters + 1, "linear_solve_failed"
                slope = float(np.dot(r_f, du_f))
                accepted, u_best, pi_best, f_best, j_best, st_best, alpha = _line_search(du_f, slope)
                used_reused_step = False

            if not accepted or u_best is None or f_best is None or st_best is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters + 1, "line_search_exhausted"

            s_vec = u_best[free] - u[free]
            r_prev_f = r_f
            r_prev_abs = r_abs
            u, pi_val, f_int, min_j, st = u_best, pi_best, f_best, j_best, st_best
            iters += 1
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale

            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                if not use_krylov:
                    if min_j <= 0.05 or (not use_cost_adaptive_refresh and lu_state["uses"] >= 20):
                        lu_state["lu"] = None
                        lu_state["uses"] = 0
                        hist_s.clear()
                        hist_y.clear()
                        hist_rho.clear()
                    else:
                        # Record final secant pair for cross-step carryover if valid!
                        y_vec = r_f - r_prev_f
                        sy = float(np.dot(s_vec, y_vec))
                        ss = float(np.dot(s_vec, s_vec))
                        if carry_cross_step and sy > 1.0e-16 * max(ss, 1.0e-30):
                            hist_s.append(s_vec)
                            hist_y.append(y_vec)
                            hist_rho.append(1.0 / sy)
                            while len(hist_s) > lbfgs_history_m:
                                hist_s.pop(0)
                                hist_y.pop(0)
                                hist_rho.pop(0)
                    lu_state["u_last_conv"] = u.copy()
                    lu_state["f_int_last_conv"] = f_int.copy()
                    lu_state["has_last_conv"] = True
                break

            if not use_krylov:
                y_vec = r_f - r_prev_f
                sy = float(np.dot(s_vec, y_vec))
                ss = float(np.dot(s_vec, s_vec))
                curv_ok = sy > 1.0e-16 * max(ss, 1.0e-30)
                if curv_ok:
                    hist_s.append(s_vec)
                    hist_y.append(y_vec)
                    hist_rho.append(1.0 / sy)
                    while len(hist_s) > lbfgs_history_m:
                        hist_s.pop(0)
                        hist_y.pop(0)
                        hist_rho.pop(0)

                contr = r_abs / max(r_prev_abs, 1.0e-30)
                need_refactor = False
                if min_j <= 0.05 or alpha < 0.5 or (not curv_ok):
                    need_refactor = True
                elif not use_cost_adaptive_refresh:
                    reuse_in_step += 1
                    if reuse_in_step >= 10 or lu_state["uses"] >= 20 or contr >= 0.60:
                        need_refactor = True
                elif used_reused_step and prev_contr is not None:
                    # 2-step geometric-mean contraction cost model (avoids single-step transient panic)
                    g_contr = math.sqrt(max(contr * prev_contr, 1.0e-30))
                    if g_contr >= 0.88:
                        need_refactor = True
                    elif g_contr > 0.30:
                        k_rem = math.log(max(r_abs / target_tol, 1.0)) / max(-math.log(g_contr), 1.0e-6)
                        if (k_rem > cost_weight * lu_state["work_ratio"]) and (k_rem > 4.0):
                            need_refactor = True

                prev_contr = contr if used_reused_step else None
                if need_refactor:
                    lu_state["lu"] = None
                    lu_state["uses"] = 0
                    prev_contr = None
                    reuse_in_step = 0
                    hist_s.clear()
                    hist_y.clear()
                    hist_rho.clear()

        conv = bool(
            _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings)
            and min_j > settings.min_j_accept
            and np.all(np.isfinite(u))
        )
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(cache.n_nodes, 3), react.reshape(cache.n_nodes, 3), iters, None if conv else "max_iter_exhausted"

    def _advance(
        g_lo: float,
        g_hi: float,
        u_lo: np.ndarray,
        u_lo1: Optional[np.ndarray],
        g_lo1: float,
        u_lo2: Optional[np.ndarray],
        g_lo2: float,
        depth: int,
    ):
        nonlocal total_substeps, total_cutbacks
        u_g = _predict_quadratic(g_hi, g_lo, u_lo, g_lo1, u_lo1, g_lo2, u_lo2)
        conv, u_sol, r_sol, it_s, err = _newton_one(g_hi * f_peak, u_g, u_lo)
        total_substeps += 1
        if conv or depth >= settings.max_cutbacks:
            return conv, u_sol, r_sol, it_s, err
        total_cutbacks += 1
        ilu_state["op"] = None
        ilu_state["uses"] = 0
        lu_state["lu"] = None
        lu_state["uses"] = 0
        lu_state["hist_s"].clear()
        lu_state["hist_y"].clear()
        lu_state["hist_rho"].clear()
        g_mid = 0.5 * (g_lo + g_hi)
        c1, u1, r1, it1, e1 = _advance(g_lo, g_mid, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth + 1)
        if not c1:
            return False, u1, r1, it_s + it1, e1
        c2, u2, r2, it2, e2 = _advance(g_mid, g_hi, u1, u_lo, g_lo, u_lo1, g_lo1, depth + 1)
        return c2, u2, r2, it_s + it1 + it2, e2

    u_p = np.zeros((cache.n_nodes, 3), dtype=np.float64)
    u_p1: Optional[np.ndarray] = None
    u_p2: Optional[np.ndarray] = None
    g_p = float(gammas[0])
    g_p1 = g_p
    g_p2 = g_p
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
        method=method_name,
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
            "g1_version": G1_VERSION,
            "mechanism": "reordered_adaptive_lbfgs",
            "active_linear": active_linear,
            "ordering": ordering,
            "permc_spec": permc_spec,
            "diag_pivot_thresh": diag_pivot_thresh,
            "carry_cross_step": carry_cross_step,
            "use_cost_adaptive_refresh": use_cost_adaptive_refresh,
            "krylov_dof_threshold": krylov_dof_threshold,
            "n_free_dofs": n_free,
            "csc_nnz": int(cache.csc_nnz),
            "factorizations": factorizations,
            "factor_reuses": factor_reuses,
            "tangent_assemblies": tangent_assemblies,
            "krylov_iters_total": krylov_iters_total,
            "fallback_direct_count": fallback_direct_count,
            "ilu_nnz": int(ilu_state["ilu_nnz"]),
        },
    )


def solve_g1_reordered_adaptive_lbfgs(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Mechanism 1: RCM-reordered CSC + cross-step L-BFGS carryover + cost-amortized refresh."""
    return _solve_reordered_adaptive_lbfgs_impl(problem, settings, method_name="g1_reordered_adaptive_lbfgs")


def solve_g1_ablation_no_rcm(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation 1a: Mechanism 1 WITHOUT node-level RCM ordering."""
    return _solve_reordered_adaptive_lbfgs_impl(
        problem, settings, method_name="g1_ablation_no_rcm", ordering="none"
    )


def solve_g1_ablation_no_carryover(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation 1b: Mechanism 1 WITHOUT cross-step L-BFGS carryover & predictor secant injection."""
    return _solve_reordered_adaptive_lbfgs_impl(
        problem, settings, method_name="g1_ablation_no_carryover", carry_cross_step=False
    )


def solve_g1_ablation_fixed_refresh(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation 1c: Mechanism 1 with v0.4-style fixed rho=0.60/max_reuse=20 instead of cost-amortized refresh."""
    return _solve_reordered_adaptive_lbfgs_impl(
        problem, settings, method_name="g1_ablation_fixed_refresh", use_cost_adaptive_refresh=False
    )


def solve_g1_ablation_v04_threshold_4500(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Ablation 1d: Mechanism 1 keeping v0.4's 4500 DOF Krylov switch (isolates RCM+L-BFGS vs threshold)."""
    return _solve_reordered_adaptive_lbfgs_impl(
        problem, settings, method_name="g1_ablation_v04_threshold_4500", krylov_dof_threshold=4500
    )


# =============================================================================
# MECHANISM 2: Exact Matrix-Free Element Action K(u)v + Safeguarded PCG / GMRES
#              with Stale Fill-Reduced Preconditioner & Cost-Amortized Refresh
# =============================================================================

def solve_g1_matrix_free_pcg_hybrid(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    method_name: str = "g1_matrix_free_pcg_hybrid",
    refresh_cost_ratio: float = 0.85,
    krylov_dof_threshold: int = DIRECT_LU_MAX_DOFS,
) -> SolverOutput:
    """Mechanism 2: Exact matrix-free K(u)v + PCG/GMRES preconditioned by stale RCM-ordered LU/ILU."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    cache = ReorderedMeshCache(problem, ordering="rcm", build_csc_scatter=True)
    mu_dot_gg_vol = np.ascontiguousarray(mu * cache.dot_GG_vol)
    f_peak = problem.nodal_peak_forces_n
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = cache.free_dofs
    fixed = cache.fixed_dofs
    n_free = cache.n_free
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    n_states = int(gammas.size)
    u_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)

    use_ilu = n_free >= krylov_dof_threshold
    active_linear = "mf_gmres_rcm_ilu" if use_ilu else "mf_pcg_stale_rcm_lu"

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
    mf_matvec_calls = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None

    pre_state: Dict[str, Any] = {
        "op": None,
        "fac_ms": 10.0,
        "cum_krylov_ms": 0.0,
        "last_kit": 0,
        "uses": 0,
    }

    def _eval_res(u: np.ndarray):
        nonlocal ls_ms
        t_l = time.perf_counter()
        out = cache.energy_and_force_with_state(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        return out

    def _rebuild_precond(st: Tuple[np.ndarray, np.ndarray]) -> Tuple[Optional[sparse.csc_matrix], bool]:
        nonlocal asm_ms, solve_ms, tangent_assemblies, factorizations
        tangent_assemblies += 1
        t_a = time.perf_counter()
        k_csc, ok_a = cache.assemble_tangent_from_state(st, mu, lam)
        dt_a = (time.perf_counter() - t_a) * 1000.0
        asm_ms += dt_a
        if not ok_a:
            return None, False

        factorizations += 1
        t_f = time.perf_counter()
        try:
            if not use_ilu:
                try:
                    lu = splu(k_csc, permc_spec="COLAMD", diag_pivot_thresh=0.01)
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    lu = splu(k_csc, permc_spec="COLAMD", diag_pivot_thresh=1.0)
                pre_state["op"] = lu
            else:
                ilu = spilu(k_csc, drop_tol=5.0e-4, fill_factor=15.0, permc_spec="NATURAL")
                pre_state["op"] = ilu
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            solve_ms += (time.perf_counter() - t_f) * 1000.0
            pre_state["op"] = None
            return None, False
        dt_f = (time.perf_counter() - t_f) * 1000.0
        solve_ms += dt_f
        pre_state["fac_ms"] = max(dt_a + dt_f, 0.5)
        pre_state["cum_krylov_ms"] = 0.0
        pre_state["last_kit"] = 0
        pre_state["uses"] = 0
        return k_csc, True

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal total_ls, rejected_inits, factor_reuses, solve_ms, krylov_iters_total, mf_matvec_calls
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), float(settings.force_norm_floor_n))
        f_ext_sum = f_ext_n.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1.0e-4)

        u = np.asarray(u_init, dtype=np.float64).reshape(-1).copy()
        u_ok = bool(np.all(np.isfinite(u)) and (fixed.size == 0 or float(np.max(np.abs(u[fixed]))) <= 1e-12))
        if u_ok:
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                u_ok = False
        if not u_ok:
            rejected_inits += 1
            u = np.asarray(u_fb, dtype=np.float64).reshape(-1).copy()
            if not np.all(np.isfinite(u)):
                return False, np.zeros((cache.n_nodes, 3)), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        r_prev_abs: Optional[float] = None
        iters = 0

        while iters < settings.max_iter:
            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                break

            eta = _ew_forcing(r_abs, r_prev_abs, f_scale, settings, eta_max=0.10)
            atol_k = 1.0e-12 * max(r_abs, 1.0e-16)
            need_ref = (
                pre_state["op"] is None
                or (pre_state["cum_krylov_ms"] > refresh_cost_ratio * pre_state["fac_ms"] and pre_state["last_kit"] >= (4 if not use_ilu else 25))
            )

            du_f: Optional[np.ndarray] = None
            ok_s = False
            if not use_ilu:
                if need_ref:
                    _, ok_r = _rebuild_precond(st)
                    if not ok_r:
                        return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                    t_s = time.perf_counter()
                    du_f = pre_state["op"].solve(-r_f)
                    solve_ms += (time.perf_counter() - t_s) * 1000.0
                    ok_s = bool(np.all(np.isfinite(du_f)))
                else:
                    t_s = time.perf_counter()
                    mv_raw = cache.make_matrix_free_matvec(st, mu, lam, mu_dot_gg_vol=mu_dot_gg_vol)
                    local_calls = [0]

                    def _mv_counted(v: np.ndarray) -> np.ndarray:
                        local_calls[0] += 1
                        return mv_raw(v)

                    du_f, kit, ok_k, _ = _safeguarded_pcg(
                        _mv_counted,
                        pre_state["op"].solve,
                        -r_f,
                        rtol=eta,
                        atol=atol_k,
                        maxiter=25,
                    )
                    dt_k = (time.perf_counter() - t_s) * 1000.0
                    solve_ms += dt_k
                    krylov_iters_total += kit
                    mf_matvec_calls += local_calls[0]
                    pre_state["cum_krylov_ms"] += dt_k
                    pre_state["last_kit"] = kit
                    pre_state["uses"] += 1
                    factor_reuses += 1
                    if ok_k and np.all(np.isfinite(du_f)):
                        ok_s = True
                    else:
                        _, ok_r = _rebuild_precond(st)
                        if not ok_r:
                            return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                        t_s2 = time.perf_counter()
                        du_f = pre_state["op"].solve(-r_f)
                        solve_ms += (time.perf_counter() - t_s2) * 1000.0
                        ok_s = bool(np.all(np.isfinite(du_f)))
            else:
                # Large-scale (>= 24k DOFs): Matrix-free GMRES with cached RCM-ILU (ZERO assembly on reused steps!)
                k_fresh = None
                if need_ref:
                    k_fresh, ok_r = _rebuild_precond(st)
                    if not ok_r:
                        return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                else:
                    factor_reuses += 1
                    pre_state["uses"] += 1
                t_s = time.perf_counter()
                if k_fresh is not None:
                    a_op: Any = k_fresh
                else:
                    mv_raw = cache.make_matrix_free_matvec(st, mu, lam, mu_dot_gg_vol=mu_dot_gg_vol)
                    local_calls = [0]

                    def _mv_counted_g(v: np.ndarray) -> np.ndarray:
                        local_calls[0] += 1
                        return mv_raw(v)

                    a_op = LinearOperator((n_free, n_free), matvec=_mv_counted_g, dtype=np.float64)
                m_op = LinearOperator((n_free, n_free), matvec=pre_state["op"].solve, dtype=np.float64)
                kit_c = [0]
                du_f, info_g = gmres(
                    a_op,
                    -r_f,
                    M=m_op,
                    rtol=eta,
                    atol=atol_k,
                    restart=50,
                    maxiter=8,
                    callback=lambda _: kit_c.__setitem__(0, kit_c[0] + 1),
                    callback_type="pr_norm",
                )
                dt_k = (time.perf_counter() - t_s) * 1000.0
                solve_ms += dt_k
                krylov_iters_total += kit_c[0]
                if k_fresh is None:
                    mf_matvec_calls += local_calls[0]
                pre_state["cum_krylov_ms"] += dt_k
                pre_state["last_kit"] = kit_c[0]
                if info_g == 0 and du_f is not None and np.all(np.isfinite(du_f)):
                    ok_s = True
                elif k_fresh is None:
                    k_fresh, ok_r = _rebuild_precond(st)
                    if ok_r and k_fresh is not None:
                        t_s2 = time.perf_counter()
                        m_op = LinearOperator((n_free, n_free), matvec=pre_state["op"].solve, dtype=np.float64)
                        kit_c = [0]
                        du_f, info_g = gmres(
                            k_fresh,
                            -r_f,
                            M=m_op,
                            rtol=eta,
                            atol=atol_k,
                            restart=50,
                            maxiter=8,
                            callback=lambda _: kit_c.__setitem__(0, kit_c[0] + 1),
                            callback_type="pr_norm",
                        )
                        dt_k2 = (time.perf_counter() - t_s2) * 1000.0
                        solve_ms += dt_k2
                        krylov_iters_total += kit_c[0]
                        pre_state["cum_krylov_ms"] += dt_k2
                        pre_state["last_kit"] = kit_c[0]
                        ok_s = bool(info_g == 0 and du_f is not None and np.all(np.isfinite(du_f)))

            if not ok_s or du_f is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"

            slope = float(np.dot(r_f, du_f))
            alpha = 1.0
            accepted = False
            for _ in range(settings.max_line_search):
                total_ls += 1
                u_try = u.copy()
                u_try[free] = u[free] + alpha * du_f
                e_t, f_t, j_t, ok_l, st_t = _eval_res(u_try)
                if ok_l and j_t > settings.min_j_accept and st_t is not None:
                    pi_t = e_t - float(np.dot(f_f, u_try[free]))
                    r_t_abs = float(np.linalg.norm(f_t[free] - f_f))
                    if (
                        ((slope < 0.0) and (pi_t <= pi_val + settings.armijo_c1 * alpha * slope))
                        or (r_t_abs < (1.0 - 1.0e-4 * alpha) * r_abs)
                        or (r_t_abs <= settings.abs_tol_n)
                        or (r_t_abs / f_scale <= settings.rel_tol)
                    ):
                        r_prev_abs = r_abs
                        u, pi_val, f_int, min_j, st = u_try, pi_t, f_t, j_t, st_t
                        r_f = f_int[free] - f_f
                        r_abs = r_t_abs
                        r_rel = r_abs / f_scale
                        accepted = True
                        break
                alpha *= 0.5
            iters += 1
            if not accepted:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "line_search_exhausted"

        conv = bool(
            _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings)
            and min_j > settings.min_j_accept
            and np.all(np.isfinite(u))
        )
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(cache.n_nodes, 3), react.reshape(cache.n_nodes, 3), iters, None if conv else "max_iter_exhausted"

    def _advance(g_lo, g_hi, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth):
        nonlocal total_substeps, total_cutbacks
        u_g = _predict_quadratic(g_hi, g_lo, u_lo, g_lo1, u_lo1, g_lo2, u_lo2)
        conv, u_sol, r_sol, it_s, err = _newton_one(g_hi * f_peak, u_g, u_lo)
        total_substeps += 1
        if conv or depth >= settings.max_cutbacks:
            return conv, u_sol, r_sol, it_s, err
        total_cutbacks += 1
        pre_state["op"] = None
        pre_state["uses"] = 0
        g_mid = 0.5 * (g_lo + g_hi)
        c1, u1, r1, it1, e1 = _advance(g_lo, g_mid, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth + 1)
        if not c1:
            return False, u1, r1, it_s + it1, e1
        c2, u2, r2, it2, e2 = _advance(g_mid, g_hi, u1, u_lo, g_lo, u_lo1, g_lo1, depth + 1)
        return c2, u2, r2, it_s + it1 + it2, e2

    u_p = np.zeros((cache.n_nodes, 3), dtype=np.float64)
    u_p1 = None
    u_p2 = None
    g_p = float(gammas[0])
    g_p1 = g_p
    g_p2 = g_p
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
        method=method_name,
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
            "g1_version": G1_VERSION,
            "mechanism": "matrix_free_pcg_hybrid",
            "active_linear": active_linear,
            "n_free_dofs": n_free,
            "csc_nnz": int(cache.csc_nnz),
            "factorizations": factorizations,
            "factor_reuses": factor_reuses,
            "tangent_assemblies": tangent_assemblies,
            "krylov_iters_total": krylov_iters_total,
            "mf_matvec_calls": mf_matvec_calls,
            "fallback_direct_count": fallback_direct_count,
        },
    )


# =============================================================================
# MECHANISM 3: Pure Sparse-Memory Adaptive RCM-ILU GMRES (ZERO direct splu!)
#              with Cost-Amortized ILU Refresh + Dynamic MF-vs-SpMV Selector
# =============================================================================

def solve_g1_adaptive_krylov_rcm_ilu(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    method_name: str = "g1_adaptive_krylov_rcm_ilu",
    ilu_drop_tol: float = 5.0e-4,
    ilu_fill_factor: float = 15.0,
) -> SolverOutput:
    """Mechanism 3: Pure sparse-memory RCM-ILU + adaptive refresh + dynamic MF/SpMV (ZERO splu)."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    cache = ReorderedMeshCache(problem, ordering="rcm", build_csc_scatter=True)
    mu_dot_gg_vol = np.ascontiguousarray(mu * cache.dot_GG_vol)
    f_peak = problem.nodal_peak_forces_n
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = cache.free_dofs
    fixed = cache.fixed_dofs
    n_free = cache.n_free
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    n_states = int(gammas.size)
    u_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)

    asm_ms = 0.0
    solve_ms = 0.0
    ls_ms = 0.0
    total_iters = 0
    total_ls = 0
    total_substeps = 0
    total_cutbacks = 0
    rejected_inits = 0
    krylov_iters_total = 0
    factorizations = 0
    factor_reuses = 0
    tangent_assemblies = 0
    mf_steps_used = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None

    ilu_state: Dict[str, Any] = {
        "op": None,
        "uses": 0,
        "ilu_ms": 50.0,
        "asm_ms": 10.0,
        "mf_iter_ms": 2.0,
        "cum_krylov_ms": 0.0,
        "last_k_it": 20,
        "ilu_nnz": 0,
    }

    def _eval_res(u: np.ndarray):
        nonlocal ls_ms
        t_l = time.perf_counter()
        out = cache.energy_and_force_with_state(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        return out

    def _asm(st: Tuple[np.ndarray, np.ndarray]):
        nonlocal asm_ms, tangent_assemblies
        tangent_assemblies += 1
        t_a = time.perf_counter()
        k_csc, ok = cache.assemble_tangent_from_state(st, mu, lam)
        dt = (time.perf_counter() - t_a) * 1000.0
        asm_ms += dt
        ilu_state["asm_ms"] = max(dt, 0.2)
        return k_csc, ok

    def _build_ilu(k_csc: sparse.csc_matrix, dtol: float, ffac: float) -> bool:
        nonlocal solve_ms, factorizations
        factorizations += 1
        t_i = time.perf_counter()
        try:
            ilu = spilu(k_csc, drop_tol=dtol, fill_factor=ffac, permc_spec="NATURAL")
            dt = (time.perf_counter() - t_i) * 1000.0
            solve_ms += dt
            ilu_state["op"] = LinearOperator(k_csc.shape, matvec=ilu.solve, dtype=np.float64)
            ilu_state["uses"] = 0
            ilu_state["ilu_ms"] = max(dt, 1.0)
            ilu_state["cum_krylov_ms"] = 0.0
            ilu_state["ilu_nnz"] = int(ilu.nnz)
            return True
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            solve_ms += (time.perf_counter() - t_i) * 1000.0
            ilu_state["op"] = None
            return False

    restart_k = 50 if n_free >= 20000 else GMRES_RESTART
    max_cyc = 8 if n_free >= 20000 else GMRES_MAX_CYCLES

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal total_ls, rejected_inits, factor_reuses, solve_ms, krylov_iters_total, mf_steps_used
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), float(settings.force_norm_floor_n))
        f_ext_sum = f_ext_n.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1.0e-4)

        u = np.asarray(u_init, dtype=np.float64).reshape(-1).copy()
        u_ok = bool(np.all(np.isfinite(u)) and (fixed.size == 0 or float(np.max(np.abs(u[fixed]))) <= 1e-12))
        if u_ok:
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                u_ok = False
        if not u_ok:
            rejected_inits += 1
            u = np.asarray(u_fb, dtype=np.float64).reshape(-1).copy()
            if not np.all(np.isfinite(u)):
                return False, np.zeros((cache.n_nodes, 3)), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        r_prev_abs: Optional[float] = None
        iters = 0

        while iters < settings.max_iter:
            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                break
            eta = _ew_forcing(r_abs, r_prev_abs, f_scale, settings)
            atol_k = 1.0e-12 * max(r_abs, 1.0e-16)

            need_ref = (
                ilu_state["op"] is None
                or ilu_state["uses"] >= 16
                or ilu_state["last_k_it"] > 110
                or (ilu_state["cum_krylov_ms"] > 1.5 * ilu_state["ilu_ms"] and ilu_state["last_k_it"] >= 30)
            )

            k_csc: Optional[sparse.csc_matrix] = None
            used_mf = False
            if need_ref:
                k_csc, ok_a = _asm(st)
                if not ok_a or not _build_ilu(k_csc, ilu_drop_tol, ilu_fill_factor):
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
                a_op: Any = k_csc
            else:
                factor_reuses += 1
                ilu_state["uses"] += 1
                # Dynamic break-even selector: use exact matrix-free K(u)v when expected MF cost < assembly!
                est_kit = max(1, min(ilu_state["last_k_it"], 8 if eta >= 0.05 else ilu_state["last_k_it"]))
                if est_kit * ilu_state["mf_iter_ms"] < 0.85 * ilu_state["asm_ms"]:
                    mv_raw = cache.make_matrix_free_matvec(st, mu, lam, mu_dot_gg_vol=mu_dot_gg_vol)
                    a_op = LinearOperator((n_free, n_free), matvec=mv_raw, dtype=np.float64)
                    used_mf = True
                    mf_steps_used += 1
                else:
                    k_csc, ok_a = _asm(st)
                    if not ok_a:
                        return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "tangent_failed"
                    a_op = k_csc

            t_s = time.perf_counter()
            kit_c = [0]
            du_f, info_g = gmres(
                a_op,
                -r_f,
                M=ilu_state["op"],
                rtol=eta,
                atol=atol_k,
                restart=restart_k,
                maxiter=max_cyc,
                callback=lambda _: kit_c.__setitem__(0, kit_c[0] + 1),
                callback_type="pr_norm",
            )
            dt_g = (time.perf_counter() - t_s) * 1000.0
            solve_ms += dt_g
            krylov_iters_total += kit_c[0]
            ilu_state["last_k_it"] = kit_c[0]
            ilu_state["cum_krylov_ms"] += dt_g
            if used_mf and kit_c[0] > 0:
                ilu_state["mf_iter_ms"] = 0.5 * ilu_state["mf_iter_ms"] + 0.5 * (dt_g / kit_c[0])

            ok_s = bool(info_g == 0 and du_f is not None and np.all(np.isfinite(du_f)))
            if not ok_s and not need_ref:
                if k_csc is None:
                    k_csc, ok_a = _asm(st)
                    if not ok_a:
                        return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "tangent_failed"
                if _build_ilu(k_csc, ilu_drop_tol, ilu_fill_factor):
                    t_s2 = time.perf_counter()
                    kit_c = [0]
                    du_f, info_g = gmres(
                        k_csc,
                        -r_f,
                        M=ilu_state["op"],
                        rtol=eta,
                        atol=atol_k,
                        restart=restart_k,
                        maxiter=max_cyc,
                        callback=lambda _: kit_c.__setitem__(0, kit_c[0] + 1),
                        callback_type="pr_norm",
                    )
                    dt_g2 = (time.perf_counter() - t_s2) * 1000.0
                    solve_ms += dt_g2
                    krylov_iters_total += kit_c[0]
                    ilu_state["last_k_it"] = kit_c[0]
                    ilu_state["cum_krylov_ms"] += dt_g2
                    ok_s = bool(info_g == 0 and du_f is not None and np.all(np.isfinite(du_f)))

            if not ok_s:
                # Tighter ILU retry (still ZERO direct splu!)
                if k_csc is None:
                    k_csc, ok_a = _asm(st)
                    if not ok_a:
                        return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "tangent_failed"
                if _build_ilu(k_csc, 0.3 * ilu_drop_tol, min(25.0, ilu_fill_factor * 1.5)):
                    t_s3 = time.perf_counter()
                    kit_c = [0]
                    du_f, info_g = gmres(
                        k_csc,
                        -r_f,
                        M=ilu_state["op"],
                        rtol=eta,
                        atol=atol_k,
                        restart=restart_k,
                        maxiter=max_cyc,
                        callback=lambda _: kit_c.__setitem__(0, kit_c[0] + 1),
                        callback_type="pr_norm",
                    )
                    dt_g3 = (time.perf_counter() - t_s3) * 1000.0
                    solve_ms += dt_g3
                    krylov_iters_total += kit_c[0]
                    ilu_state["last_k_it"] = kit_c[0]
                    ilu_state["cum_krylov_ms"] += dt_g3
                    ok_s = bool(info_g == 0 and du_f is not None and np.all(np.isfinite(du_f)))

            if not ok_s or du_f is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"

            slope = float(np.dot(r_f, du_f))
            alpha = 1.0
            accepted = False
            for _ in range(settings.max_line_search):
                total_ls += 1
                u_try = u.copy()
                u_try[free] = u[free] + alpha * du_f
                e_t, f_t, j_t, ok_l, st_t = _eval_res(u_try)
                if ok_l and j_t > settings.min_j_accept and st_t is not None:
                    pi_t = e_t - float(np.dot(f_f, u_try[free]))
                    r_t_abs = float(np.linalg.norm(f_t[free] - f_f))
                    if (
                        ((slope < 0.0) and (pi_t <= pi_val + settings.armijo_c1 * alpha * slope))
                        or (r_t_abs < (1.0 - 1.0e-4 * alpha) * r_abs)
                        or (r_t_abs <= settings.abs_tol_n)
                        or (r_t_abs / f_scale <= settings.rel_tol)
                    ):
                        r_prev_abs = r_abs
                        u, pi_val, f_int, min_j, st = u_try, pi_t, f_t, j_t, st_t
                        r_f = f_int[free] - f_f
                        r_abs = r_t_abs
                        r_rel = r_abs / f_scale
                        accepted = True
                        break
                alpha *= 0.5
            iters += 1
            if not accepted:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "line_search_exhausted"

        conv = bool(
            _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings)
            and min_j > settings.min_j_accept
            and np.all(np.isfinite(u))
        )
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(cache.n_nodes, 3), react.reshape(cache.n_nodes, 3), iters, None if conv else "max_iter_exhausted"

    def _advance(g_lo, g_hi, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth):
        nonlocal total_substeps, total_cutbacks
        u_g = _predict_quadratic(g_hi, g_lo, u_lo, g_lo1, u_lo1, g_lo2, u_lo2)
        conv, u_sol, r_sol, it_s, err = _newton_one(g_hi * f_peak, u_g, u_lo)
        total_substeps += 1
        if conv or depth >= settings.max_cutbacks:
            return conv, u_sol, r_sol, it_s, err
        total_cutbacks += 1
        ilu_state["op"] = None
        ilu_state["uses"] = 0
        g_mid = 0.5 * (g_lo + g_hi)
        c1, u1, r1, it1, e1 = _advance(g_lo, g_mid, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth + 1)
        if not c1:
            return False, u1, r1, it_s + it1, e1
        c2, u2, r2, it2, e2 = _advance(g_mid, g_hi, u1, u_lo, g_lo, u_lo1, g_lo1, depth + 1)
        return c2, u2, r2, it_s + it1 + it2, e2

    u_p = np.zeros((cache.n_nodes, 3), dtype=np.float64)
    u_p1 = None
    u_p2 = None
    g_p = float(gammas[0])
    g_p1 = g_p
    g_p2 = g_p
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
        method=method_name,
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
            "g1_version": G1_VERSION,
            "mechanism": "adaptive_krylov_rcm_ilu",
            "active_linear": "pure_rcm_spilu_adaptive_gmres_zero_splu",
            "n_free_dofs": n_free,
            "csc_nnz": int(cache.csc_nnz),
            "factorizations": factorizations,
            "factor_reuses": factor_reuses,
            "tangent_assemblies": tangent_assemblies,
            "krylov_iters_total": krylov_iters_total,
            "mf_steps_used": mf_steps_used,
            "fallback_direct_count": 0,
            "ilu_nnz": int(ilu_state["ilu_nnz"]),
        },
    )


# =============================================================================
# DOCUMENTED NEGATIVE-RESULT EXPLORATORY VARIANTS (Reproducible in G1 Ledger)
# =============================================================================

def solve_g1_failed_block_jacobi_pcg(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Negative-result variant: Matrix-free PCG with 3x3 nodal block-Jacobi (stalls on bending modes)."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    cache = ReorderedMeshCache(problem, ordering="rcm", build_csc_scatter=False)
    mu_dot_gg_vol = np.ascontiguousarray(mu * cache.dot_GG_vol)
    f_peak = problem.nodal_peak_forces_n
    setup_ms = (time.perf_counter() - t0) * 1000.0
    free = cache.free_dofs
    fixed = cache.fixed_dofs
    n_fn = cache.n_free_nodes
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    u_out = np.zeros((gammas.size, cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((gammas.size, cache.n_nodes, 3), dtype=np.float64)

    solve_ms = 0.0
    ls_ms = 0.0
    total_iters = 0
    krylov_iters_total = 0
    all_conv = True
    fail_reason: Optional[str] = None
    u = np.zeros(cache.n_dofs, dtype=np.float64)

    for k in range(1, gammas.size):
        gk = float(gammas[k])
        f_ext = gk * f_peak
        f_v = f_ext.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), float(settings.force_norm_floor_n))
        f_ext_sum = f_ext.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1.0e-4)

        t_l = time.perf_counter()
        e_int, f_int, min_j, ok_a, st = cache.energy_and_force_with_state(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        if not ok_a or st is None:
            all_conv = False
            fail_reason = f"inc_{k}:eval_failed"
            break
        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        step_ok = False
        for _ in range(settings.max_iter):
            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                step_ok = True
                break
            t_s = time.perf_counter()
            inv_blks, ok_b = cache.assemble_block_jacobi_inv(st, mu, lam)
            if not ok_b:
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                break
            mv = cache.make_matrix_free_matvec(st, mu, lam, mu_dot_gg_vol=mu_dot_gg_vol)
            du_f, kit, ok_k, _ = _safeguarded_pcg(
                mv,
                lambda v, _ib=inv_blks: np.einsum("nij,nj->ni", _ib, v.reshape(n_fn, 3)).ravel(),
                -r_f,
                rtol=1.0e-4,
                atol=1.0e-12 * max(r_abs, 1.0e-16),
                maxiter=200,
            )
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            krylov_iters_total += kit
            if not ok_k:
                fail_reason = f"inc_{k}:block_jacobi_pcg_stalled_at_{kit}_iters"
                break
            u[free] += du_f
            t_l = time.perf_counter()
            e_int, f_int, min_j, ok_a, st = cache.energy_and_force_with_state(u, mu, lam)
            ls_ms += (time.perf_counter() - t_l) * 1000.0
            total_iters += 1
            if not ok_a or st is None:
                break
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale
        if not step_ok:
            all_conv = False
            fail_reason = fail_reason or f"inc_{k}:not_converged"
            break
        u_out[k] = u.reshape(cache.n_nodes, 3)
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        react[fixed] = f_int[fixed] - f_v[fixed]
        react_out[k] = react.reshape(cache.n_nodes, 3)

    return SolverOutput(
        method="g1_failed_block_jacobi_pcg",
        reported_converged=all_conv,
        u_m=u_out,
        reaction_forces_n=react_out,
        total_iters=total_iters,
        total_cutbacks=0,
        total_substeps=int(gammas.size - 1),
        total_ls_evals=total_iters,
        rejected_initial_guesses=0,
        setup_ms=float(setup_ms),
        assembly_ms=0.0,
        linear_solve_ms=float(solve_ms),
        residual_ls_ms=float(ls_ms),
        total_wall_ms=float((time.perf_counter() - t_total) * 1000.0),
        failure_reason=fail_reason,
        extra_meta={"mechanism": "failed_block_jacobi_pcg", "krylov_iters_total": krylov_iters_total},
    )


def solve_g1_failed_ilu_lbfgs(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Negative-result variant: Symmetrized spilu-preconditioned L-BFGS without Krylov inner solve."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    cache = ReorderedMeshCache(problem, ordering="rcm", build_csc_scatter=True)
    f_peak = problem.nodal_peak_forces_n
    setup_ms = (time.perf_counter() - t0) * 1000.0
    free = cache.free_dofs
    fixed = cache.fixed_dofs
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    u_out = np.zeros((gammas.size, cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((gammas.size, cache.n_nodes, 3), dtype=np.float64)

    asm_ms = 0.0
    solve_ms = 0.0
    ls_ms = 0.0
    total_iters = 0
    factorizations = 0
    all_conv = True
    fail_reason: Optional[str] = None
    u = np.zeros(cache.n_dofs, dtype=np.float64)
    ilu_obj = None

    for k in range(1, gammas.size):
        gk = float(gammas[k])
        f_ext = gk * f_peak
        f_v = f_ext.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), float(settings.force_norm_floor_n))
        f_ext_sum = f_ext.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1.0e-4)

        t_l = time.perf_counter()
        e_int, f_int, min_j, ok_a, st = cache.energy_and_force_with_state(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        if not ok_a or st is None:
            all_conv = False
            fail_reason = f"inc_{k}:eval_failed"
            break
        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        hist_s: List[np.ndarray] = []
        hist_y: List[np.ndarray] = []
        hist_rho: List[float] = []
        step_ok = False
        for _ in range(settings.max_iter):
            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                step_ok = True
                break
            if ilu_obj is None:
                t_a = time.perf_counter()
                k_csc, ok_k = cache.assemble_tangent_from_state(st, mu, lam)
                asm_ms += (time.perf_counter() - t_a) * 1000.0
                if not ok_k:
                    break
                t_f = time.perf_counter()
                factorizations += 1
                ilu_obj = spilu(k_csc, drop_tol=5.0e-4, fill_factor=15.0, permc_spec="NATURAL")
                solve_ms += (time.perf_counter() - t_f) * 1000.0
            t_s = time.perf_counter()
            du_f = _lbfgs_two_loop(
                r_f,
                hist_s,
                hist_y,
                hist_rho,
                lambda v, _o=ilu_obj: 0.5 * (_o.solve(v) + _o.solve(v, trans="T")),
            )
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            slope = float(np.dot(r_f, du_f))
            alpha = 1.0
            acc = False
            for _ in range(settings.max_line_search):
                u_try = u.copy()
                u_try[free] = u[free] + alpha * du_f
                t_l = time.perf_counter()
                et, ft, jt, okl, st_t = cache.energy_and_force_with_state(u_try, mu, lam)
                ls_ms += (time.perf_counter() - t_l) * 1000.0
                if okl and jt > settings.min_j_accept and st_t is not None:
                    pit = et - float(np.dot(f_f, u_try[free]))
                    rta = float(np.linalg.norm(ft[free] - f_f))
                    if ((slope < 0.0) and (pit <= pi_val + settings.armijo_c1 * alpha * slope)) or (rta < (1.0 - 1.0e-4 * alpha) * r_abs):
                        sv = u_try[free] - u[free]
                        yv = (ft[free] - f_f) - r_f
                        sy = float(np.dot(sv, yv))
                        if sy > 1.0e-16 * max(float(np.dot(sv, sv)), 1.0e-30):
                            hist_s.append(sv)
                            hist_y.append(yv)
                            hist_rho.append(1.0 / sy)
                            if len(hist_s) > 10:
                                hist_s.pop(0)
                                hist_y.pop(0)
                                hist_rho.pop(0)
                        u, pi_val, f_int, min_j, st = u_try, pit, ft, jt, st_t
                        r_f = f_int[free] - f_f
                        r_abs = rta
                        r_rel = r_abs / f_scale
                        acc = True
                        break
                alpha *= 0.5
            total_iters += 1
            if not acc:
                fail_reason = f"inc_{k}:ilu_lbfgs_line_search_exhausted"
                break
        if not step_ok:
            all_conv = False
            fail_reason = fail_reason or f"inc_{k}:not_converged"
            break
        u_out[k] = u.reshape(cache.n_nodes, 3)
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        react[fixed] = f_int[fixed] - f_v[fixed]
        react_out[k] = react.reshape(cache.n_nodes, 3)

    return SolverOutput(
        method="g1_failed_ilu_lbfgs",
        reported_converged=all_conv,
        u_m=u_out,
        reaction_forces_n=react_out,
        total_iters=total_iters,
        total_cutbacks=0,
        total_substeps=int(gammas.size - 1),
        total_ls_evals=total_iters,
        rejected_initial_guesses=0,
        setup_ms=float(setup_ms),
        assembly_ms=float(asm_ms),
        linear_solve_ms=float(solve_ms),
        residual_ls_ms=float(ls_ms),
        total_wall_ms=float((time.perf_counter() - t_total) * 1000.0),
        failure_reason=fail_reason,
        extra_meta={"mechanism": "failed_ilu_lbfgs", "factorizations": factorizations},
    )


G1_CUSTOM_SOLVER_SPECS: Dict[str, str] = {
    "g1_reordered_adaptive_lbfgs": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_reordered_adaptive_lbfgs",
    "g1_matrix_free_pcg_hybrid": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_matrix_free_pcg_hybrid",
    "g1_adaptive_krylov_rcm_ilu": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_adaptive_krylov_rcm_ilu",
    "g1_ablation_no_rcm": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_ablation_no_rcm",
    "g1_ablation_no_carryover": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_ablation_no_carryover",
    "g1_ablation_fixed_refresh": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_ablation_fixed_refresh",
    "g1_ablation_v04_threshold_4500": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_ablation_v04_threshold_4500",
    "g1_failed_block_jacobi_pcg": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_failed_block_jacobi_pcg",
    "g1_failed_ilu_lbfgs": "meshdynamics.general_mesh_research.g1_mechanisms:solve_g1_failed_ilu_lbfgs",
}
