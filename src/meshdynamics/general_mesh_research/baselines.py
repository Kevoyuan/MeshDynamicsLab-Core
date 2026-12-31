"""Fair, factor-controlled strong classical baselines on general ExplicitMeshProblem inputs (v0.5 G0).

Four explicit-mesh classical solvers structured one factor at a time to cleanly isolate
implementation/assembly engineering, continuation predictor, sparse ordering, and iterative Krylov
performance from v0.4 incumbent's factor/preconditioner-reuse algorithms:

1. classical_newton_coo_colamd_secant:
   Exact consistent Newton + COO assembly + splu(COLAMD) + secant warmstart.
   (Direct general-mesh port of v0.4 M0's classical direct baseline.)
2. classical_newton_csc_colamd_secant:
   Changes ONLY assembly -> frozen SymmetricCSCCache (same splu(COLAMD) + secant warmstart).
   Isolates pure sparse CSC assembly implementation speedup.
3. classical_newton_csc_colamd_quad:
   Changes ONLY predictor -> 3-point Lagrange quadratic warmstart (safeguarded fallback to
   secant/prev), keeping exact consistent Newton + splu(COLAMD).
   Empirically, COLAMD avoids the 3-8x fill-in blowup that SuperLU MMD_AT_PLUS_A suffers on
   permuted/unstructured 3D meshes, making this a strong, fair classical direct baseline.
4. classical_newton_csc_gmres_ilu:
   Strong classical inexact Newton-Krylov baseline: fast SymmetricCSCCache + quadratic warmstart +
   fresh spilu(drop_tol=1e-3, fill_factor=10.0, permc_spec='COLAMD') per Newton iteration +
   left-preconditioned GMRES with textbook Eisenstat-Walker Choice-2 forcing (eta_max=0.1,
   restart=40, maxiter=6) and explicitly counted splu(COLAMD) fallback only on ILU/GMRES failure.
   No deliberately weak settings.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Tuple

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
    ILU_DROP_TOL,
    ILU_FILL_FACTOR,
    SymmetricCSCCache,
)
from .contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from .incumbent_v04 import INCUMBENT_NAME, solve_incumbent_v04
from .reference import ExplicitMeshCache, solve_exact_newton_reference


def _predict_state(
    predictor: str,
    g_hi: float,
    g0: float,
    u0: np.ndarray,
    g1: float,
    u1: Optional[np.ndarray],
    g2: float,
    u2: Optional[np.ndarray],
) -> np.ndarray:
    if (
        predictor == "quadratic"
        and u1 is not None
        and u2 is not None
        and (g0 - g1) > 1e-12
        and (g1 - g2) > 1e-12
        and (g0 - g2) > 1e-12
    ):
        l0 = ((g_hi - g1) * (g_hi - g2)) / ((g0 - g1) * (g0 - g2))
        l1 = ((g_hi - g0) * (g_hi - g2)) / ((g1 - g0) * (g1 - g2))
        l2 = ((g_hi - g0) * (g_hi - g1)) / ((g2 - g0) * (g2 - g1))
        return l0 * u0 + l1 * u1 + l2 * u2
    if predictor in ("quadratic", "secant") and u1 is not None and (g0 - g1) > 1e-12:
        return u0 + ((g_hi - g0) / (g0 - g1)) * (u0 - u1)
    return u0


def _solve_classical_csc_newton(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    linear_kind: str,
    predictor: str,
    method_name: str,
    permc_spec: str = "COLAMD",
    use_ew_forcing: bool = False,
    ilu_drop_tol: float = ILU_DROP_TOL,
    ilu_fill_factor: float = ILU_FILL_FACTOR,
) -> SolverOutput:
    """Classical consistent Newton (fresh tangent + fresh factorization each iteration) on fast CSC."""
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    base_cache = ExplicitMeshCache.from_problem(problem, include_coo_scatter=False)
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    f_peak = problem.nodal_peak_forces_n
    sym_cache = SymmetricCSCCache(base_cache)  # type: ignore[arg-type]
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = sym_cache.free_dofs
    fixed = sym_cache.fixed_dofs
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    n_states = int(gammas.size)
    u_out = np.zeros((n_states, sym_cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, sym_cache.n_nodes, 3), dtype=np.float64)

    asm_ms = 0.0
    solve_ms = 0.0
    ls_ms = 0.0
    total_iters = 0
    total_ls = 0
    total_substeps = 0
    total_cutbacks = 0
    rejected_inits = 0
    factorizations = 0
    tangent_assemblies = 0
    krylov_iters_total = 0
    fallback_direct_count = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None

    def _linear_solve(k_csc: sparse.csc_matrix, rhs: np.ndarray, forcing_rtol: float) -> Tuple[np.ndarray, bool]:
        nonlocal solve_ms, factorizations, krylov_iters_total, fallback_direct_count
        t_s = time.perf_counter()
        if linear_kind == "splu":
            factorizations += 1
            try:
                lu = splu(k_csc, permc_spec=permc_spec)
                sol = lu.solve(rhs)
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                return np.full_like(rhs, np.nan), False
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            return sol, bool(np.all(np.isfinite(sol)))

        rhs_norm = max(float(np.linalg.norm(rhs)), 1e-16)
        k_it = [0]

        def _cb(_rk):
            k_it[0] += 1

        use_fallback = False
        sol = None
        factorizations += 1
        try:
            ilu = spilu(k_csc, drop_tol=ilu_drop_tol, fill_factor=ilu_fill_factor, permc_spec=permc_spec)
            m_op = LinearOperator(k_csc.shape, matvec=ilu.solve, dtype=np.float64)
            sol, info = gmres(
                k_csc,
                rhs,
                M=m_op,
                rtol=forcing_rtol,
                atol=1.0e-12 * rhs_norm,
                restart=GMRES_RESTART,
                maxiter=GMRES_MAX_CYCLES,
                callback=_cb,
                callback_type="pr_norm",
            )
            krylov_iters_total += k_it[0]
            if info != 0 or sol is None or not np.all(np.isfinite(sol)):
                use_fallback = True
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            use_fallback = True

        if use_fallback:
            fallback_direct_count += 1
            factorizations += 1
            try:
                sol = splu(k_csc, permc_spec=permc_spec).solve(rhs)
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                return np.full_like(rhs, np.nan), False

        solve_ms += (time.perf_counter() - t_s) * 1000.0
        return sol, bool(sol is not None and np.all(np.isfinite(sol)))

    def _is_converged(r_abs_v: float, r_rel_v: float, f_int_v: np.ndarray, f_v_all: np.ndarray, f_ext_sum: np.ndarray, bal_tol: float) -> bool:
        if not (r_abs_v <= settings.abs_tol_n or r_rel_v <= settings.rel_tol):
            return False
        react_sum = (f_int_v[fixed] - f_v_all[fixed]).reshape(-1, 3).sum(axis=0)
        net_bal = float(np.linalg.norm(f_ext_sum + react_sum))
        return bool(net_bal <= bal_tol)

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal asm_ms, ls_ms, total_ls, rejected_inits, tangent_assemblies
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), float(settings.force_norm_floor_n))
        f_ext_sum = f_ext_n.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1.0e-4)

        u = np.asarray(u_init, dtype=np.float64).reshape(-1).copy()
        u_ok = bool(np.all(np.isfinite(u)) and (fixed.size == 0 or float(np.max(np.abs(u[fixed]))) <= 1e-12))
        if u_ok:
            u[fixed] = 0.0
            tangent_assemblies += 1
            t_a = time.perf_counter()
            k_csc, e_int, f_int, min_j, ok_a = sym_cache.assemble_tangent_csc(u, mu, lam, return_force_and_energy=True)
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j <= settings.min_j_accept:
                u_ok = False
        if not u_ok:
            rejected_inits += 1
            u = np.asarray(u_fb, dtype=np.float64).reshape(-1).copy()
            if not np.all(np.isfinite(u)):
                return False, np.zeros((sym_cache.n_nodes, 3)), np.zeros((sym_cache.n_nodes, 3)), 0, "invalid_init"
            u[fixed] = 0.0
            tangent_assemblies += 1
            t_a = time.perf_counter()
            k_csc, e_int, f_int, min_j, ok_a = sym_cache.assemble_tangent_csc(u, mu, lam, return_force_and_energy=True)
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j <= settings.min_j_accept:
                return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        r_prev_abs: Optional[float] = None
        iters = 0

        while iters < settings.max_iter:
            if _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol):
                break
            if linear_kind == "gmres_ilu" and use_ew_forcing:
                if r_prev_abs is None or r_prev_abs <= 0.0:
                    eta = EW_ETA_MAX
                else:
                    eta_raw = EW_GAMMA * ((r_abs / r_prev_abs) ** EW_ALPHA)
                    eta = min(EW_ETA_MAX, max(1e-10, eta_raw))
                target_abs = max(settings.abs_tol_n, settings.rel_tol * f_scale)
                if r_abs < 10.0 * target_abs:
                    eta = min(eta, max(1e-10, 0.5 * target_abs / max(r_abs, 1e-30)))
            else:
                eta = 1.0e-9

            du_f, ok_s = _linear_solve(k_csc, -r_f, forcing_rtol=eta)
            if not ok_s:
                return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "linear_solve_failed"
            slope = float(np.dot(r_f, du_f))
            alpha = 1.0
            accepted = False
            for _ in range(settings.max_line_search):
                total_ls += 1
                u_try = u.copy()
                u_try[free] = u[free] + alpha * du_f
                t_l = time.perf_counter()
                e_try, f_try, j_try, ok_l = sym_cache.energy_and_force(u_try, mu, lam)
                ls_ms += (time.perf_counter() - t_l) * 1000.0
                if ok_l and j_try > settings.min_j_accept:
                    pi_try = e_try - float(np.dot(f_f, u_try[free]))
                    r_try_abs = float(np.linalg.norm(f_try[free] - f_f))
                    if (
                        ((slope < 0.0) and (pi_try <= pi_val + settings.armijo_c1 * alpha * slope))
                        or (r_try_abs < (1.0 - 1.0e-4 * alpha) * r_abs)
                        or (r_try_abs <= settings.abs_tol_n)
                        or (r_try_abs / f_scale <= settings.rel_tol)
                    ):
                        u, pi_val, f_int, min_j = u_try, pi_try, f_try, j_try
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters + 1, "line_search_exhausted"

            r_prev_abs = r_abs
            iters += 1
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale
            if _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol):
                break

            tangent_assemblies += 1
            t_a = time.perf_counter()
            k_csc, _, _, min_j_t, ok_a = sym_cache.assemble_tangent_csc(u, mu, lam, return_force_and_energy=False)
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j_t <= settings.min_j_accept:
                return False, u.reshape(sym_cache.n_nodes, 3), np.zeros((sym_cache.n_nodes, 3)), iters, "tangent_failed"

        conv = bool(
            _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol)
            and min_j > settings.min_j_accept
            and np.all(np.isfinite(u))
        )
        react = np.zeros(sym_cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(sym_cache.n_nodes, 3), react.reshape(sym_cache.n_nodes, 3), iters, None if conv else "max_iter_exhausted"

    def _advance(g_lo: float, g_hi: float, u_lo: np.ndarray, u_lo1: Optional[np.ndarray], g_lo1: float, u_lo2: Optional[np.ndarray], g_lo2: float, depth: int):
        nonlocal total_substeps, total_cutbacks
        u_g = _predict_state(predictor, g_hi, g_lo, u_lo, g_lo1, u_lo1, g_lo2, u_lo2)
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
            "n_free_dofs": int(sym_cache.n_free),
            "csc_nnz": int(sym_cache.csc_nnz),
            "permc_spec": permc_spec,
            "predictor": predictor,
            "use_ew_forcing": use_ew_forcing,
            "factorizations": factorizations,
            "factor_reuses": 0,
            "tangent_assemblies": tangent_assemblies,
            "krylov_iters_total": krylov_iters_total,
            "fallback_direct_count": fallback_direct_count,
            "ilu_drop_tol": ilu_drop_tol if linear_kind == "gmres_ilu" else None,
        },
    )


def solve_classical_newton_coo_colamd_secant(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    return solve_exact_newton_reference(
        problem, settings, permc_spec="COLAMD", method_name="classical_newton_coo_colamd_secant"
    )


def solve_classical_newton_csc_colamd_secant(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    return _solve_classical_csc_newton(
        problem,
        settings,
        linear_kind="splu",
        predictor="secant",
        method_name="classical_newton_csc_colamd_secant",
        permc_spec="COLAMD",
    )


def solve_classical_newton_csc_colamd_quad(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    return _solve_classical_csc_newton(
        problem,
        settings,
        linear_kind="splu",
        predictor="quadratic",
        method_name="classical_newton_csc_colamd_quad",
        permc_spec="COLAMD",
    )


def solve_classical_newton_csc_gmres_ilu(problem: ExplicitMeshProblem, settings: SolverSettings) -> SolverOutput:
    return _solve_classical_csc_newton(
        problem,
        settings,
        linear_kind="gmres_ilu",
        predictor="quadratic",
        method_name="classical_newton_csc_gmres_ilu",
        permc_spec="COLAMD",
        use_ew_forcing=True,
    )


SolverFn = Callable[[ExplicitMeshProblem, SolverSettings], SolverOutput]

CLASSICAL_BASELINES: Dict[str, SolverFn] = {
    "classical_newton_coo_colamd_secant": solve_classical_newton_coo_colamd_secant,
    "classical_newton_csc_colamd_secant": solve_classical_newton_csc_colamd_secant,
    "classical_newton_csc_colamd_quad": solve_classical_newton_csc_colamd_quad,
    "classical_newton_csc_gmres_ilu": solve_classical_newton_csc_gmres_ilu,
}

G0_SOLVER_REGISTRY: Dict[str, SolverFn] = {
    **CLASSICAL_BASELINES,
    INCUMBENT_NAME: solve_incumbent_v04,
}
