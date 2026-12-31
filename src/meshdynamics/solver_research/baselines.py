"""Classical baseline solvers for v0.4 M0 — all reuse untouched nonlinear_fem.py continuum math.

Baselines:
1. newton_previous_direct: untouched solve_load_path(strategy="previous") using SciPy spsolve
2. newton_secant_direct: untouched solve_load_path(strategy="secant") using SciPy spsolve
3. newton_secant_splu: exact neo-Hookean Newton + secant using explicit CSC splu factorization
4. newton_secant_gmres_ilu: exact neo-Hookean Newton + secant using GMRES + SuperLU spilu
   (with honest direct fallback ONLY if ILU factorization fails or GMRES stagnates, counted explicitly!)
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres, spilu, splu

from ..nonlinear_fem import (
    NonlinearMeshCache,
    assemble_energy_and_internal_force,
    assemble_tangent_ff,
    build_end_traction_force,
    solve_load_path,
)
from .schema import CouponCase, SolverOutput, SolverSettings


def _solve_newton_direct_wrapper(case: CouponCase, settings: SolverSettings, strategy: str, name: str) -> SolverOutput:
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    cache = NonlinearMeshCache.build_coupon(case.beam_size_m, case.mesh_dims)
    f_peak = build_end_traction_force(cache.mesh, case.peak_force_n, np.asarray(case.force_direction, dtype=np.float64))
    setup_ms = (time.perf_counter() - t0) * 1000.0

    res = solve_load_path(
        cache,
        f_peak,
        case.youngs_modulus_pa,
        case.poissons_ratio,
        num_increments=settings.num_increments,
        strategy=strategy,
        abs_tol_n=settings.abs_tol_n,
        rel_tol=settings.rel_tol,
        force_norm_floor_n=settings.force_norm_floor_n,
        max_iter=settings.max_iter,
        max_cutbacks=settings.max_cutbacks,
    )
    total_ms = (time.perf_counter() - t_total) * 1000.0
    res_ls_ms = max(0.0, res["total_wall_ms"] - res["total_asm_ms"] - res["total_solve_ms"])
    return SolverOutput(
        method=name,
        reported_converged=bool(res["converged"]),
        u_m=res["u_m"],
        reaction_forces_n=res["reaction_forces_n"],
        total_iters=int(res["total_iters"]),
        total_cutbacks=int(res["total_cutbacks"]),
        total_substeps=int(res["total_substeps"]),
        total_ls_evals=int(res["total_ls_evals"]),
        rejected_initial_guesses=int(res["rejected_initial_guesses"]),
        setup_ms=float(setup_ms),
        assembly_ms=float(res["total_asm_ms"]),
        linear_solve_ms=float(res["total_solve_ms"]),
        residual_ls_ms=float(res_ls_ms),
        total_wall_ms=float(total_ms),
        failure_reason=res["failure_reason"],
        step_iters=list(res["step_iters"]),
    )


def solve_newton_previous_direct(case: CouponCase, settings: SolverSettings) -> SolverOutput:
    return _solve_newton_direct_wrapper(case, settings, "previous", "newton_previous_direct")


def solve_newton_secant_direct(case: CouponCase, settings: SolverSettings) -> SolverOutput:
    return _solve_newton_direct_wrapper(case, settings, "secant", "newton_secant_direct")


def _solve_newton_secant_custom_linear(
    case: CouponCase,
    settings: SolverSettings,
    linear_kind: str,
    ilu_drop_tol: float = 1e-4,
    ilu_fill_factor: float = 10.0,
) -> SolverOutput:
    """Exact neo-Hookean Newton with secant predictor using splu OR gmres+spilu linear solver."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    cache = NonlinearMeshCache.build_coupon(case.beam_size_m, case.mesh_dims)
    f_peak = build_end_traction_force(cache.mesh, case.peak_force_n, np.asarray(case.force_direction, dtype=np.float64))
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = cache.free_dofs
    fixed = cache.fixed_dofs
    n_states = int(settings.num_increments) + 1
    gammas = np.linspace(0.0, 1.0, n_states)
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
    fallback_direct_count = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None

    def _linear_solve(k_ff, rhs: np.ndarray) -> Tuple[np.ndarray, bool]:
        nonlocal solve_ms, krylov_iters_total, fallback_direct_count
        t_s = time.perf_counter()
        k_csc = k_ff.tocsc()
        if linear_kind == "splu":
            try:
                lu = splu(k_csc)
                sol = lu.solve(rhs)
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                return np.full_like(rhs, np.nan), False
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            return sol, bool(np.all(np.isfinite(sol)))

        # GMRES + SuperLU ILU preconditioner
        rhs_norm = max(float(np.linalg.norm(rhs)), 1e-16)
        k_it = [0]

        def _cb(_rk):
            k_it[0] += 1

        use_fallback = False
        try:
            ilu = spilu(k_csc, drop_tol=ilu_drop_tol, fill_factor=ilu_fill_factor)
            m_op = LinearOperator(k_csc.shape, matvec=ilu.solve, dtype=np.float64)
            sol, info = gmres(k_csc, rhs, M=m_op, rtol=1e-9, atol=1e-12 * rhs_norm, restart=40, maxiter=200, callback=_cb, callback_type="pr_norm")
            krylov_iters_total += k_it[0]
            if info != 0 or not np.all(np.isfinite(sol)):
                use_fallback = True
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            use_fallback = True

        if use_fallback:
            fallback_direct_count += 1
            try:
                sol = splu(k_csc).solve(rhs)
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                return np.full_like(rhs, np.nan), False
        solve_ms += (time.perf_counter() - t_s) * 1000.0
        return sol, bool(np.all(np.isfinite(sol)))

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal asm_ms, ls_ms, total_ls, rejected_inits
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), settings.force_norm_floor_n)
        u = u_init.reshape(-1).astype(np.float64, copy=True)
        u_ok = bool(np.all(np.isfinite(u)) and float(np.max(np.abs(u[fixed]))) <= 1e-12)
        if u_ok:
            u[fixed] = 0.0
            t_a = time.perf_counter()
            k_ff, e_int, f_int, min_j, ok_a = assemble_tangent_ff(cache, u, case.youngs_modulus_pa, case.poissons_ratio)
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j <= settings.min_j_accept:
                u_ok = False
        if not u_ok:
            rejected_inits += 1
            u = u_fb.reshape(-1).astype(np.float64, copy=True)
            u[fixed] = 0.0
            t_a = time.perf_counter()
            k_ff, e_int, f_int, min_j, ok_a = assemble_tangent_ff(cache, u, case.youngs_modulus_pa, case.poissons_ratio)
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j <= settings.min_j_accept:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        iters = 0
        while iters < settings.max_iter:
            if r_abs <= settings.abs_tol_n or r_rel <= settings.rel_tol:
                break
            du_f, ok_s = _linear_solve(k_ff, -r_f)
            if not ok_s:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
            slope = float(np.dot(r_f, du_f))
            alpha = 1.0
            accepted = False
            for _ in range(settings.max_line_search):
                total_ls += 1
                u_try = u.copy()
                u_try[free] = u[free] + alpha * du_f
                t_l = time.perf_counter()
                e_try, f_try, j_try, ok_l = assemble_energy_and_internal_force(cache, u_try, case.youngs_modulus_pa, case.poissons_ratio)
                ls_ms += (time.perf_counter() - t_l) * 1000.0
                if ok_l and j_try > settings.min_j_accept:
                    pi_try = e_try - float(np.dot(f_f, u_try[free]))
                    r_try_abs = float(np.linalg.norm(f_try[free] - f_f))
                    if (
                        ((slope < 0.0) and (pi_try <= pi_val + settings.armijo_c1 * alpha * slope))
                        or (r_try_abs < (1.0 - 1e-4 * alpha) * r_abs)
                        or (r_try_abs <= settings.abs_tol_n)
                        or (r_try_abs / f_scale <= settings.rel_tol)
                    ):
                        u, pi_val, f_int, min_j = u_try, pi_try, f_try, j_try
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters + 1, "line_search_exhausted"
            iters += 1
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale
            if r_abs <= settings.abs_tol_n or r_rel <= settings.rel_tol:
                break
            t_a = time.perf_counter()
            k_ff, e_int, f_int, min_j, ok_a = assemble_tangent_ff(cache, u, case.youngs_modulus_pa, case.poissons_ratio)
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j <= settings.min_j_accept:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "tangent_failed"
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale
            pi_val = e_int - float(np.dot(f_f, u[free]))

        conv = bool((r_abs <= settings.abs_tol_n or r_rel <= settings.rel_tol) and min_j > settings.min_j_accept and np.all(np.isfinite(u)))
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(cache.n_nodes, 3), react.reshape(cache.n_nodes, 3), iters, None if conv else "max_iter_exhausted"

    def _advance(g_lo: float, g_hi: float, u_lo: np.ndarray, u_lo2: Optional[np.ndarray], g_lo2: float, depth: int):
        nonlocal total_substeps, total_cutbacks
        if u_lo2 is not None and (g_lo - g_lo2) > 1e-12:
            u_g = u_lo + ((g_hi - g_lo) / (g_lo - g_lo2)) * (u_lo - u_lo2)
        else:
            u_g = u_lo
        conv, u_sol, r_sol, it_s, err = _newton_one(g_hi * f_peak, u_g, u_lo)
        total_substeps += 1
        if conv or depth >= settings.max_cutbacks:
            return conv, u_sol, r_sol, it_s, err
        total_cutbacks += 1
        g_mid = 0.5 * (g_lo + g_hi)
        c1, u1, r1, it1, e1 = _advance(g_lo, g_mid, u_lo, u_lo2, g_lo2, depth + 1)
        if not c1:
            return False, u1, r1, it_s + it1, e1
        c2, u2, r2, it2, e2 = _advance(g_mid, g_hi, u1, u_lo, g_lo, depth + 1)
        return c2, u2, r2, it_s + it1 + it2, e2

    u_p = np.zeros((cache.n_nodes, 3), dtype=np.float64)
    u_p2: Optional[np.ndarray] = None
    g_p = 0.0
    g_p2 = 0.0
    for k in range(1, n_states):
        gk = float(gammas[k])
        conv, uk, rk, itk, err = _advance(g_p, gk, u_p, u_p2, g_p2, 0)
        u_out[k] = uk
        react_out[k] = rk
        total_iters += itk
        step_iters.append(itk)
        if not conv:
            all_conv = False
            fail_reason = f"inc_{k}:{err}"
            break
        u_p2, g_p2 = u_p, g_p
        u_p, g_p = uk, gk

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return SolverOutput(
        method=f"newton_secant_{linear_kind}",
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
        extra_meta=(
            {"krylov_iters_total": krylov_iters_total, "fallback_direct_count": fallback_direct_count, "ilu_drop_tol": ilu_drop_tol}
            if linear_kind == "gmres_ilu"
            else None
        ),
    )


def solve_newton_secant_splu(case: CouponCase, settings: SolverSettings) -> SolverOutput:
    return _solve_newton_secant_custom_linear(case, settings, "splu")


def solve_newton_secant_gmres_ilu(case: CouponCase, settings: SolverSettings) -> SolverOutput:
    # Dev-tuned on dev_m00_mod_bend (drop_tol grid: 1e-2, 1e-3, 5e-4, 1e-4; best wall=3762.6 ms at 1e-3)
    return _solve_newton_secant_custom_linear(case, settings, "gmres_ilu", ilu_drop_tol=1e-3, ilu_fill_factor=10.0)


BASELINES: Dict[str, Callable[[CouponCase, SolverSettings], SolverOutput]] = {
    "newton_previous_direct": solve_newton_previous_direct,
    "newton_secant_direct": solve_newton_secant_direct,
    "newton_secant_splu": solve_newton_secant_splu,
    "newton_secant_gmres_ilu": solve_newton_secant_gmres_ilu,
}
