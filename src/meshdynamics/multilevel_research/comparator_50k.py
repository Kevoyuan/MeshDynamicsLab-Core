"""Independent exact-tangent Newton comparator for the 20k/50k DEV probes (reference-only).

Deliberately shares NO v0.6 multilevel machinery: no aggregation, no Galerkin coarse operator,
no L-BFGS carryover, no Eisenstat-Walker relaxation, and strictly ZERO direct LU fallback.
Uses the frozen ReorderedMeshCache assembly plus textbook SciPy GMRES preconditioned by an
RCM-ordered spilu refreshed at the start of every load increment.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres, spilu

from ..general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from ..general_mesh_research.g1_cache import ReorderedMeshCache
from ..general_mesh_research.g1_mechanisms import _is_state_converged
from ..nonlinear_fem import lame_parameters
from ..solver_research.candidate import BALANCE_ABS_TOL_N

COMPARATOR_NAME = "v06_independent_exact_newton_rcm_gmres"


def solve_independent_exact_newton_rcm_gmres(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    ilu_drop_tol: float = 3.0e-4,
    ilu_fill_factor: float = 18.0,
    linear_rtol: float = 1.0e-9,
    gmres_restart: int = 80,
    gmres_maxiter: int = 10,
    refresh_iter_threshold: int = 90,
    timeout_s: float = 420.0,
) -> SolverOutput:
    """Exact consistent-tangent Newton with tight Krylov solves (reference generation only)."""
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
    ls_ms = 0.0
    total_iters = 0
    total_ls = 0
    total_substeps = 0
    total_cutbacks = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None
    krylov_iters = 0
    ilu_builds = 0
    ilu_nnz = 0
    direct_lu_calls = 0
    deadline = t_total + float(timeout_s)

    state_ilu: Dict[str, Any] = {"op": None, "fresh": True}

    def _eval_res(u: np.ndarray):
        nonlocal ls_ms
        t_l = time.perf_counter()
        out = cache.energy_and_force_with_state(u, mu, lam)
        ls_ms += (time.perf_counter() - t_l) * 1000.0
        return out

    def _build_ilu(k_csc) -> bool:
        nonlocal ilu_builds, ilu_nnz, solve_ms
        t_i = time.perf_counter()
        try:
            ilu = spilu(k_csc, drop_tol=ilu_drop_tol, fill_factor=ilu_fill_factor, permc_spec="NATURAL")
        except Exception:
            solve_ms += (time.perf_counter() - t_i) * 1000.0
            state_ilu["op"] = None
            return False
        solve_ms += (time.perf_counter() - t_i) * 1000.0
        ilu_builds += 1
        ilu_nnz = int(ilu.nnz)
        state_ilu["op"] = LinearOperator(k_csc.shape, matvec=ilu.solve, dtype=np.float64)
        return True

    def _solve_linear(k_csc, rhs: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
        nonlocal solve_ms, krylov_iters
        t_s = time.perf_counter()
        rhs_norm = max(float(np.linalg.norm(rhs)), 1.0e-16)
        if state_ilu["op"] is None:
            if not _build_ilu(k_csc):
                return None, False
        k_it = [0]

        def _cb(_rk):
            k_it[0] += 1

        try:
            sol, info = gmres(
                k_csc,
                rhs,
                M=state_ilu["op"],
                rtol=linear_rtol,
                atol=1.0e-12 * rhs_norm,
                restart=gmres_restart,
                maxiter=gmres_maxiter,
                callback=_cb,
                callback_type="pr_norm",
            )
        except Exception:
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            return None, False
        krylov_iters += int(k_it[0])
        solve_ms += (time.perf_counter() - t_s) * 1000.0
        ok = int(info) == 0 and sol is not None and bool(np.all(np.isfinite(sol)))
        if (not ok) or k_it[0] > refresh_iter_threshold:
            state_ilu["fresh"] = True
        return (sol if ok else None), ok

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal total_ls, asm_ms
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
        if state_ilu["fresh"]:
            state_ilu["op"] = None
            state_ilu["fresh"] = False

        while iters < settings.max_iter:
            if _is_state_converged(r_abs, r_rel, f_int, f_v, fixed, f_ext_sum, bal_tol, settings):
                break
            if time.perf_counter() > deadline:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "comparator_timeout"
            t_a = time.perf_counter()
            k_csc, ok_asm = cache.assemble_tangent_from_state(st, mu, lam)
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_asm:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "tangent_failed"
            du_f, ok_s = _solve_linear(k_csc, -r_f)
            if not ok_s or du_f is None:
                if not _build_ilu(k_csc):
                    return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "ilu_failed"
                du_f, ok_s = _solve_linear(k_csc, -r_f)
                if not ok_s or du_f is None:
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

    def _advance(g_lo, g_hi, u_lo, depth):
        nonlocal total_substeps, total_cutbacks
        conv, u_sol, r_sol, it_s, err = _newton_one(g_hi * f_peak, u_lo, u_lo)
        total_substeps += 1
        if conv or depth >= settings.max_cutbacks:
            return conv, u_sol, r_sol, it_s, err
        total_cutbacks += 1
        state_ilu["op"] = None
        state_ilu["fresh"] = True
        g_mid = 0.5 * (g_lo + g_hi)
        c1, u1, r1, it1, e1 = _advance(g_lo, g_mid, u_lo, depth + 1)
        if not c1:
            return False, u1, r1, it_s + it1, e1
        c2, u2, r2, it2, e2 = _advance(g_mid, g_hi, u1, depth + 1)
        return c2, u2, r2, it_s + it1 + it2, e2

    u_p = np.zeros((cache.n_nodes, 3), dtype=np.float64)
    g_p = float(gammas[0])
    for k in range(1, n_states):
        gk = float(gammas[k])
        state_ilu["fresh"] = True
        conv, uk, rk, itk, err = _advance(g_p, gk, u_p, 0)
        u_out[k] = uk
        react_out[k] = rk
        total_iters += itk
        step_iters.append(itk)
        if not conv:
            all_conv = False
            fail_reason = f"inc_{k}:{err}"
            break
        u_p, g_p = uk, gk

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return SolverOutput(
        method=COMPARATOR_NAME,
        reported_converged=all_conv,
        u_m=u_out,
        reaction_forces_n=react_out,
        total_iters=total_iters,
        total_cutbacks=total_cutbacks,
        total_substeps=total_substeps,
        total_ls_evals=total_ls,
        rejected_initial_guesses=0,
        setup_ms=0.0,
        assembly_ms=float(asm_ms),
        linear_solve_ms=float(solve_ms),
        residual_ls_ms=float(ls_ms),
        total_wall_ms=float(total_ms),
        failure_reason=fail_reason,
        step_iters=step_iters,
        extra_meta={
            "comparator": COMPARATOR_NAME,
            "linear_rtol": float(linear_rtol),
            "ilu_drop_tol": float(ilu_drop_tol),
            "ilu_fill_factor": float(ilu_fill_factor),
            "ilu_builds": int(ilu_builds),
            "ilu_nnz": int(ilu_nnz),
            "krylov_iters_total": int(krylov_iters),
            "direct_lu_calls": int(direct_lu_calls),
            "n_free_dofs": int(cache.n_free),
            "timeout_s": float(timeout_s),
        },
    )

def generate_verified_reference(
    input_npz: str,
    out_npz: str,
    *,
    report_json: Optional[str] = None,
    timeout_s: float = 420.0,
    settings: Optional[SolverSettings] = None,
) -> Dict[str, Any]:
    """Run the independent comparator, gate it with the untouched checker, and save the bundle."""
    import json
    from pathlib import Path

    from ..general_mesh_research.checker import (
        check_general_solution_independently,
        compute_independent_energies_general,
    )

    s = settings or SolverSettings()
    problem = ExplicitMeshProblem.load_npz(input_npz)
    t0 = time.perf_counter()
    out = solve_independent_exact_newton_rcm_gmres(problem, s, timeout_s=timeout_s)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    chk = check_general_solution_independently(problem, s, out)
    ok = bool(out.reported_converged and chk.passed and out.u_m is not None)
    status = "COMPARATOR_VERIFIED" if ok else "DIAGNOSTIC_RESIDUAL_ONLY_NO_INDEPENDENT_COMPARATOR"
    report: Dict[str, Any] = {
        "input_npz": str(input_npz),
        "status": status,
        "converged": bool(out.reported_converged),
        "checker_passed": bool(chk.passed),
        "checker_reasons": list(chk.reasons[:8]),
        "solver_wall_ms": float(wall_ms),
        "total_iters": int(out.total_iters),
        "total_cutbacks": int(out.total_cutbacks),
        "failure_reason": out.failure_reason,
        "extra_meta": out.extra_meta,
        "timeout_s": float(timeout_s),
        "reference_npz": None,
    }
    if ok:
        strain_e, total_e = compute_independent_energies_general(problem, out.u_m)
        np.savez_compressed(
            out_npz,
            u_m=out.u_m.astype(np.float64, copy=False),
            reaction_forces_n=out.reaction_forces_n.astype(np.float64, copy=False),
            strain_energies_j=strain_e.astype(np.float64, copy=False),
            total_energies_j=total_e.astype(np.float64, copy=False),
        )
        report["reference_npz"] = str(out_npz)
    if report_json:
        Path(report_json).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":  # pragma: no cover - CLI for reference generation
    import sys

    _inp = sys.argv[1]
    _out = sys.argv[2]
    _rep = sys.argv[3] if len(sys.argv) > 3 else None
    _tmo = float(sys.argv[4]) if len(sys.argv) > 4 else 420.0
    _res = generate_verified_reference(_inp, _out, report_json=_rep, timeout_s=_tmo)
    print(_res["status"], _res["solver_wall_ms"], _res["checker_passed"], _res["failure_reason"])

