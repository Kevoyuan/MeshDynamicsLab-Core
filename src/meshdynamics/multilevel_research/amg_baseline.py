"""Optional external mature-AMG baseline (PyAMG) for v0.6.

Runs ONLY if PyAMG is importable (root-provisioned isolated interpreter). Otherwise every
caller MUST record external_amg_baseline = "NOT_RUN" and must not claim superiority over AMG.

The baseline uses the SAME frozen physics, contract, tolerances, line search and load
continuation as every other contender; only the linear algebra (PyAMG smoothed aggregation +
SciPy GMRES) differs.

Refresh policy (documented, deterministic, timing-free): the AMG hierarchy is rebuilt at the
first Newton step of every load increment, and additionally whenever the previous Newton step
needed more than AMG_STAGNATION_ITERS GMRES iterations. The Krylov operator is always the fresh
exact tangent, so hierarchy reuse lags only the preconditioner, never the system being solved.

Coarse solver: PyAMG's default coarse_solver='pinv' builds a DENSE pseudo-inverse lazily on the
first preconditioner application. When aggregation stagnates above max_coarse (measured: 2,016
coarse DOFs at 19,992 fine DOFs) that costs 1.98 s per hierarchy build versus 5.3 ms for a
steady-state V-cycle, which dominated the entire linear solve. We therefore configure
coarse_solver='splu' (exact sparse direct coarse solve: same mathematics, strictly cheaper).
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from ..general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from ..general_mesh_research.g1_cache import ReorderedMeshCache
from ..general_mesh_research.g1_mechanisms import _ew_forcing, _is_state_converged, _predict_quadratic
from ..nonlinear_fem import lame_parameters
from ..solver_research.candidate import BALANCE_ABS_TOL_N

from .hierarchy import build_rbm_basis_free

PYAMG_METHOD_NAME = "v06_external_pyamg_sa_gmres"
AMG_MAX_COARSE = 500
AMG_STAGNATION_ITERS = 60
AMG_COARSE_SOLVER = "splu"


def is_pyamg_available() -> bool:
    try:
        import pyamg  # noqa: F401
    except Exception:
        return False
    return True


def solve_pyamg_newton_baseline(
    problem: ExplicitMeshProblem, settings: SolverSettings
) -> SolverOutput:
    """Exact-tangent Newton with PyAMG smoothed-aggregation preconditioned GMRES."""
    import pyamg
    from scipy.sparse.linalg import gmres

    t_total = time.perf_counter()
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    cache = ReorderedMeshCache(problem, ordering="rcm", build_csc_scatter=True)
    f_peak = problem.nodal_peak_forces_n
    free = cache.free_dofs
    fixed = cache.fixed_dofs
    gammas = np.asarray(problem.load_schedule, dtype=np.float64)
    n_states = int(gammas.size)
    u_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)
    react_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)

    asm_ms = 0.0
    solve_ms = 0.0
    amg_setup_ms = 0.0
    ls_ms = 0.0
    total_iters = 0
    total_ls = 0
    total_substeps = 0
    total_cutbacks = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None
    krylov_iters = 0
    amg_builds = 0
    ml_cached = None
    m_op_cached = None
    pending_build = True
    last_krylov_iters = 0
    stagnation_rebuilds = 0

    coords_ref = np.asarray(problem.coordinates_m[cache.free_nodes], dtype=np.float64)

    def _eval_res(u: np.ndarray):
        nonlocal ls_ms
        t_l = time.perf_counter()
        out = cache.energy_and_force_with_state(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        return out

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal total_ls, asm_ms, solve_ms, amg_setup_ms, krylov_iters, amg_builds
        nonlocal ml_cached, m_op_cached, pending_build, last_krylov_iters, stagnation_rebuilds
        pending_build = True
        f_v = f_ext_n.reshape(-1)
        f_f = f_v[free]
        f_scale = max(float(np.linalg.norm(f_f)), float(settings.force_norm_floor_n))
        f_ext_sum = f_ext_n.sum(axis=0)
        bal_tol = BALANCE_ABS_TOL_N * max(1.0, float(np.linalg.norm(f_ext_sum)) * 1.0e-4)

        u = np.asarray(u_init, dtype=np.float64).reshape(-1).copy()
        u[fixed] = 0.0
        e_int, f_int, min_j, ok_a, st = _eval_res(u)
        if not ok_a or min_j <= settings.min_j_accept or st is None:
            u = np.asarray(u_fb, dtype=np.float64).reshape(-1).copy()
            u[fixed] = 0.0
            e_int, f_int, min_j, ok_a, st = _eval_res(u)
            if not ok_a or min_j <= settings.min_j_accept or st is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        iters = 0
        r_prev_abs: Optional[float] = None

        while iters < settings.max_iter:
            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                break
            t_a = time.perf_counter()
            k_csc, ok_asm = cache.assemble_tangent_from_state(st, mu, lam)
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_asm:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "tangent_failed"

            k_csr = k_csc.tocsr()
            t_s = time.perf_counter()
            if ml_cached is None or pending_build or last_krylov_iters > AMG_STAGNATION_ITERS:
                coords_def = coords_ref + u[free].reshape(-1, 3)
                b_mat = build_rbm_basis_free(coords_def)
                try:
                    ml_cached = pyamg.smoothed_aggregation_solver(
                        k_csr, B=b_mat, symmetry="symmetric",
                        max_coarse=AMG_MAX_COARSE, coarse_solver=AMG_COARSE_SOLVER,
                    )
                except Exception as exc:
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, (
                        f"pyamg_setup_failed:{type(exc).__name__}"
                    )
                m_op_cached = ml_cached.aspreconditioner(cycle="V")
                amg_builds += 1
                if last_krylov_iters > AMG_STAGNATION_ITERS:
                    stagnation_rebuilds += 1
                pending_build = False
                last_krylov_iters = 0
            amg_setup_ms += (time.perf_counter() - t_s) * 1000.0
            m_op = m_op_cached

            eta = _ew_forcing(r_abs, r_prev_abs, f_scale, settings)
            rhs = -r_f
            k_it = [0]

            def _cb(_rk):
                k_it[0] += 1

            t_k = time.perf_counter()
            try:
                du_f, info = gmres(
                    k_csr, rhs, M=m_op, rtol=eta, atol=1.0e-12 * max(float(np.linalg.norm(rhs)), 1.0e-16),
                    restart=50, maxiter=8, callback=_cb, callback_type="pr_norm",
                )
            except Exception:
                du_f, info = None, -1
            solve_ms += (time.perf_counter() - t_k) * 1000.0
            krylov_iters += int(k_it[0])
            last_krylov_iters = int(k_it[0])
            if du_f is None or int(info) != 0 or not np.all(np.isfinite(du_f)):
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"

            slope = float(np.dot(r_f, du_f))
            alpha_l = 1.0
            accepted = False
            u_best = None
            pi_best = 0.0
            f_best = None
            j_best = 0.0
            st_best = None
            for _ in range(settings.max_line_search):
                total_ls += 1
                u_try = u.copy()
                u_try[free] = u[free] + alpha_l * du_f
                e_t, f_t, j_t, ok_l, st_t = _eval_res(u_try)
                if ok_l and j_t > settings.min_j_accept and st_t is not None:
                    pi_t = e_t - float(np.dot(f_f, u_try[free]))
                    r_t_abs = float(np.linalg.norm(f_t[free] - f_f))
                    if (
                        ((slope < 0.0) and (pi_t <= pi_val + settings.armijo_c1 * alpha_l * slope))
                        or (r_t_abs < (1.0 - 1.0e-4 * alpha_l) * r_abs)
                        or (r_t_abs <= settings.abs_tol_n)
                        or (r_t_abs / f_scale <= settings.rel_tol)
                    ):
                        accepted = True
                        u_best, pi_best, f_best, j_best, st_best = u_try, pi_t, f_t, j_t, st_t
                        break
                alpha_l *= 0.5
            if not accepted or u_best is None or f_best is None or st_best is None:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters + 1, "line_search_exhausted"
            r_prev_abs = r_abs
            u, pi_val, f_int, min_j, st = u_best, pi_best, f_best, j_best, st_best
            iters += 1
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale

        conv = bool(
            _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings)
            and min_j > settings.min_j_accept
            and np.all(np.isfinite(u))
        )
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(cache.n_nodes, 3), react.reshape(cache.n_nodes, 3), iters, (
            None if conv else "max_iter_exhausted"
        )

    def _advance(g_lo, g_hi, u_lo, u_lo1, g_lo1, u_lo2, g_lo2, depth):
        nonlocal total_substeps, total_cutbacks
        u_g = _predict_quadratic(g_hi, g_lo, u_lo, g_lo1, u_lo1, g_lo2, u_lo2)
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
    import pyamg as _pyamg

    return SolverOutput(
        method=PYAMG_METHOD_NAME,
        reported_converged=all_conv,
        u_m=u_out,
        reaction_forces_n=react_out,
        total_iters=total_iters,
        total_cutbacks=total_cutbacks,
        total_substeps=total_substeps,
        total_ls_evals=total_ls,
        rejected_initial_guesses=0,
        setup_ms=float(amg_setup_ms),
        assembly_ms=float(asm_ms),
        linear_solve_ms=float(solve_ms),
        residual_ls_ms=float(ls_ms),
        total_wall_ms=float(total_ms),
        failure_reason=fail_reason,
        step_iters=step_iters,
        extra_meta={
            "external_amg_baseline": "RUN",
            "pyamg_version": getattr(_pyamg, "__version__", "unknown"),
            "amg_builds": int(amg_builds),
            "amg_setup_ms": float(amg_setup_ms),
            "amg_stagnation_rebuilds": int(stagnation_rebuilds),
            "krylov_iters_total": int(krylov_iters),
            "n_free_dofs": int(cache.n_free),
            "hierarchy_policy": "rebuild_first_step_of_each_load_increment_plus_stagnation",
            "coarse_solver": AMG_COARSE_SOLVER,
            "amg_max_coarse": int(AMG_MAX_COARSE),
            "amg_stagnation_iters": int(AMG_STAGNATION_ITERS),
        },
    )
