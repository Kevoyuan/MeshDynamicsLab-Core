"""Minimal explicit-input adapter around the frozen v0.4 M1 candidate algorithm (ZERO tuning).

Design rules enforced:
- Does NOT modify src/meshdynamics/solver_research/candidate.py (byte-for-byte immutable).
- Zero monkeypatching, zero global mutable state.
- Directly imports frozen SymmetricCSCCache, _lbfgs_two_loop, and ALL frozen hyperparameters
  from meshdynamics.solver_research.candidate.
- Changes ONLY the geometry entry point from CouponCase -> ExplicitMeshProblem
  (coordinates, tetra_cells, clamped_nodes, nodal_peak_forces_n, E, nu, load_schedule).
- Provides diff_audit_against_v04_candidate() for automated line-by-line audit.
"""

from __future__ import annotations

import difflib
import inspect
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, spilu, splu

from ..nonlinear_fem import lame_parameters
from ..solver_research import candidate as frozen_v04
from ..solver_research.candidate import (
    BALANCE_ABS_TOL_N,
    CANDIDATE_VERSION,
    EW_ALPHA,
    EW_ETA_MAX,
    EW_GAMMA,
    GMRES_MAX_CYCLES,
    GMRES_RESTART,
    ILU_DROP_TOL,
    ILU_FILL_FACTOR,
    ILU_KRYLOV_REFRESH,
    ILU_REUSE_MAX,
    KRYLOV_DOF_THRESHOLD,
    LBFGS_HISTORY_M,
    LBFGS_MAX_REUSE,
    LBFGS_MAX_TOTAL_REUSE,
    LBFGS_MIN_J_REUSE,
    LBFGS_RHO_REUSE,
    PERMC_SPEC,
    SymmetricCSCCache,
    _lbfgs_two_loop,
)
from .contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from .reference import ExplicitMeshCache

INCUMBENT_NAME = "incumbent_v04_general"


def solve_incumbent_v04(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    """Solve finite-strain neo-Hookean general explicit mesh cold using frozen v0.4 algorithm."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    base_cache = ExplicitMeshCache.from_problem(problem, include_coo_scatter=False)
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    f_peak = problem.nodal_peak_forces_n
    sym_cache = SymmetricCSCCache(base_cache)  # type: ignore[arg-type]
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = sym_cache.free_dofs
    fixed = sym_cache.fixed_dofs
    n_free = sym_cache.n_free
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    n_states = int(gammas.size)
    u_out = np.zeros((n_states, sym_cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, sym_cache.n_nodes, 3), dtype=np.float64)

    # Pure DOF-count dispatch (identical frozen threshold; zero metadata access).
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

    # Cold-per-call factor/preconditioner caches (never leak across solve calls).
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
        method=INCUMBENT_NAME,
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
            "csc_nnz": int(sym_cache.csc_nnz),
            "factorizations": factorizations,
            "factor_reuses": factor_reuses,
            "tangent_assemblies": tangent_assemblies,
            "krylov_iters_total": krylov_iters_total,
            "fallback_direct_count": fallback_direct_count,
        },
    )


# Explicitly enumerated set of permitted adapter line substitutions between
# frozen solver_research/candidate.py:solve and solve_incumbent_v04 (L1 strict audit).
_APPROVED_REMOVED_LINES = (
    "def solve(case: CouponCase, settings: SolverSettings) -> SolverOutput:",
    '    """Solve finite-strain neo-Hookean cantilever coupon load path cold from pure physical inputs."""',
    "    base_cache = NonlinearMeshCache.build_coupon(case.beam_size_m, case.mesh_dims)",
    "    mu, lam = lame_parameters(case.youngs_modulus_pa, case.poissons_ratio)",
    "    f_peak = build_end_traction_force(base_cache.mesh, case.peak_force_n, np.asarray(case.force_direction, dtype=np.float64))",
    "    sym_cache = SymmetricCSCCache(base_cache)",
    "    n_states = int(settings.num_increments) + 1",
    "    gammas = np.linspace(0.0, 1.0, n_states)",
    "    g_p = 0.0",
    "    g_p1 = 0.0",
    "    g_p2 = 0.0",
    "        method=CANDIDATE_NAME,",
)

_APPROVED_ADDED_LINES = (
    "def solve_incumbent_v04(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:",
    '    """Solve finite-strain neo-Hookean general explicit mesh cold using frozen v0.4 algorithm."""',
    "    base_cache = ExplicitMeshCache.from_problem(problem, include_coo_scatter=False)",
    "    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)",
    "    f_peak = problem.nodal_peak_forces_n",
    "    sym_cache = SymmetricCSCCache(base_cache)  # type: ignore[arg-type]",
    "    gammas = np.asarray(problem.load_schedule, dtype=np.float64)",
    "    n_states = int(gammas.size)",
    "    g_p = float(gammas[0])",
    "    g_p1 = g_p",
    "    g_p2 = g_p",
    "        method=INCUMBENT_NAME,",
    '            "csc_nnz": int(sym_cache.csc_nnz),',
)


def diff_audit_against_v04_candidate() -> Dict[str, Any]:
    """Verify exact allowlisted adapter-only diff between frozen candidate.solve and solve_incumbent_v04."""
    src_v04 = [
        ln for ln in inspect.getsource(frozen_v04.solve).splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    src_v05 = [
        ln for ln in inspect.getsource(solve_incumbent_v04).splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    diff_lines = list(
        difflib.unified_diff(
            src_v04,
            src_v05,
            fromfile="solver_research/candidate.py:solve",
            tofile="general_mesh_research/incumbent_v04.py:solve_incumbent_v04",
            lineterm="",
            n=0,
        )
    )
    removed = tuple(ln[1:] for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
    added = tuple(ln[1:] for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
    exact_match = (removed == _APPROVED_REMOVED_LINES) and (added == _APPROVED_ADDED_LINES)
    return {
        "exact_allowlisted_adapter_only": exact_match,
        "n_lines_removed_from_v04": len(removed),
        "n_lines_added_in_v05": len(added),
        "unexpected_removed": [ln for ln in removed if ln not in _APPROVED_REMOVED_LINES],
        "unexpected_added": [ln for ln in added if ln not in _APPROVED_ADDED_LINES],
        "unified_diff": diff_lines,
    }
