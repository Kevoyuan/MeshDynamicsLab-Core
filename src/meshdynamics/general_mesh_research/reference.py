"""General-mesh neo-Hookean cache and trusted exact consistent tangent Newton reference solver.

Preserves the exact v0.4 compressible neo-Hookean continuum law (importing pure math helpers
lame_parameters and _det_and_inv_t_3x3 read-only from untouched nonlinear_fem.py) while operating
directly on ExplicitMeshProblem without ever reconstructing a structured mesh.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..nonlinear_fem import _det_and_inv_t_3x3, lame_parameters
from .contract import (
    ExplicitMeshProblem,
    SolverOutput,
    SolverSettings,
    validate_explicit_mesh_problem,
)

BALANCE_ABS_TOL_N = 1.0e-6


@dataclass(frozen=True)
class _MeshView:
    """Minimal read-only mesh attribute view for compatibility with untouched v0.4 SymmetricCSCCache."""

    rest_positions: np.ndarray
    tetra_cells: np.ndarray
    fixed_mask: np.ndarray


def precompute_tet_gradients(coordinates_m: np.ndarray, tetra_cells: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute reference P1 shape gradients G (E, 4, 3) and strictly positive volumes V (E,)."""
    n_tets = int(tetra_cells.shape[0])
    coords = coordinates_m[tetra_cells]  # (E, 4, 3)
    m = np.ones((n_tets, 4, 4), dtype=np.float64)
    m[:, :, 1:] = coords
    vols = np.linalg.det(m) / 6.0
    if np.any(vols <= 0.0):
        raise ValueError(f"All reference tetrahedra must have positive volume; min={float(vols.min()):.3e}.")
    inv_m = np.linalg.inv(m)
    grads = np.transpose(inv_m[:, 1:4, :], (0, 2, 1)).copy()
    return grads, vols


@dataclass
class ExplicitMeshCache:
    """Cold-per-call explicit general-mesh cache preserving exact v0.4 continuum geometry layout."""

    mesh: _MeshView
    ref_grads: np.ndarray              # (E, 4, 3) float64
    ref_volumes: np.ndarray            # (E,) float64
    n_nodes: int
    n_tets: int
    n_dofs: int
    free_dofs: np.ndarray              # (n_free,) int64
    fixed_dofs: np.ndarray             # (n_fixed,) int64
    free_dof_map: np.ndarray           # (n_dofs,) int64 (-1 for clamped)
    elem_dofs: np.ndarray              # (E, 12) int64
    ff_entry_mask: np.ndarray          # (E*144,) bool
    scatter_rows_ff: np.ndarray        # reduced free-DOF row indices
    scatter_cols_ff: np.ndarray        # reduced free-DOF col indices
    force_scatter_idx: np.ndarray      # (E*12,) int64
    dot_GG: np.ndarray                 # (E, 4, 4) float64
    _identity_3: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64), repr=False)

    @classmethod
    def from_problem(
        cls,
        problem: ExplicitMeshProblem,
        *,
        include_coo_scatter: bool = True,
    ) -> "ExplicitMeshCache":
        coords = problem.coordinates_m
        tets = problem.tetra_cells
        clamped = problem.clamped_nodes
        ref_grads, ref_vols = precompute_tet_gradients(coords, tets)

        n_nodes = int(coords.shape[0])
        n_tets = int(tets.shape[0])
        n_dofs = 3 * n_nodes

        fixed_dof_mask = np.repeat(clamped.astype(np.bool_), 3)
        fixed_dofs = np.flatnonzero(fixed_dof_mask)
        free_dofs = np.flatnonzero(~fixed_dof_mask)
        free_dof_map = np.full(n_dofs, -1, dtype=np.int64)
        free_dof_map[free_dofs] = np.arange(free_dofs.size, dtype=np.int64)

        elem_dofs = np.empty((n_tets, 12), dtype=np.int64)
        for a in range(4):
            base = 3 * tets[:, a]
            elem_dofs[:, 3 * a + 0] = base
            elem_dofs[:, 3 * a + 1] = base + 1
            elem_dofs[:, 3 * a + 2] = base + 2

        if include_coo_scatter:
            rr = np.repeat(elem_dofs, 12, axis=1).ravel()
            cc = np.tile(elem_dofs, (1, 12)).ravel()
            rm = free_dof_map[rr]
            cm = free_dof_map[cc]
            ff_mask = (rm >= 0) & (cm >= 0)
            s_rows = rm[ff_mask]
            s_cols = cm[ff_mask]
        else:
            ff_mask = np.empty(0, dtype=np.bool_)
            s_rows = np.empty(0, dtype=np.int64)
            s_cols = np.empty(0, dtype=np.int64)

        dot_gg = np.einsum("eai,ebi->eab", ref_grads, ref_grads)
        return cls(
            mesh=_MeshView(rest_positions=coords, tetra_cells=tets, fixed_mask=clamped),
            ref_grads=ref_grads,
            ref_volumes=ref_vols,
            n_nodes=n_nodes,
            n_tets=n_tets,
            n_dofs=n_dofs,
            free_dofs=free_dofs,
            fixed_dofs=fixed_dofs,
            free_dof_map=free_dof_map,
            elem_dofs=elem_dofs,
            ff_entry_mask=ff_mask,
            scatter_rows_ff=s_rows,
            scatter_cols_ff=s_cols,
            force_scatter_idx=elem_dofs.ravel(),
            dot_GG=dot_gg,
        )


def assemble_energy_and_force_general(
    cache: ExplicitMeshCache,
    u_m: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
) -> Tuple[float, np.ndarray, float, bool]:
    """Exact compressible neo-Hookean strain energy and internal nodal force vector (3N,)."""
    mu, lam = lame_parameters(youngs_modulus_pa, poissons_ratio)
    u = np.asarray(u_m, dtype=np.float64).reshape(cache.n_nodes, 3)
    if not np.all(np.isfinite(u)):
        return float("nan"), np.full(cache.n_dofs, np.nan), float("nan"), False

    u_elem = u[cache.mesh.tetra_cells]
    f_mat = np.einsum("eai,eaA->eiA", u_elem, cache.ref_grads) + cache._identity_3[None, :, :]
    j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
    min_j = float(np.min(j_det))
    if not np.all(np.isfinite(j_det)) or min_j <= 0.0:
        return float("inf"), np.full(cache.n_dofs, np.nan), min_j, False

    log_j = np.log(j_det)
    i1 = np.einsum("eiA,eiA->e", f_mat, f_mat)
    w_elem = 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j * log_j)
    energy = float(np.dot(cache.ref_volumes, w_elem))

    c1 = (lam * log_j - mu)[:, None, None]
    p_mat = mu * f_mat + c1 * f_inv_t
    f_int_elem = cache.ref_volumes[:, None, None] * np.einsum("eiA,eaA->eai", p_mat, cache.ref_grads)
    f_int = np.bincount(cache.force_scatter_idx, weights=f_int_elem.ravel(), minlength=cache.n_dofs)
    ok = bool(np.isfinite(energy) and np.all(np.isfinite(f_int)))
    return energy, f_int, min_j, ok


def assemble_tangent_coo_general(
    cache: ExplicitMeshCache,
    u_m: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    return_force_and_energy: bool = True,
) -> Tuple[sparse.csc_matrix, float, np.ndarray, float, bool]:
    """Reference general-mesh consistent tangent K_ff via COO assembly (mirrors nonlinear_fem.assemble_tangent_ff)."""
    mu, lam = lame_parameters(youngs_modulus_pa, poissons_ratio)
    u = np.asarray(u_m, dtype=np.float64).reshape(cache.n_nodes, 3)
    n_free = int(cache.free_dofs.size)
    if not np.all(np.isfinite(u)):
        empty = sparse.csc_matrix((n_free, n_free), dtype=np.float64)
        return empty, float("nan"), np.full(cache.n_dofs, np.nan), float("nan"), False

    u_elem = u[cache.mesh.tetra_cells]
    f_mat = np.einsum("eai,eaA->eiA", u_elem, cache.ref_grads) + cache._identity_3[None, :, :]
    j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
    min_j = float(np.min(j_det))
    if not np.all(np.isfinite(j_det)) or min_j <= 0.0:
        empty = sparse.csc_matrix((n_free, n_free), dtype=np.float64)
        return empty, float("inf"), np.full(cache.n_dofs, np.nan), min_j, False

    log_j = np.log(j_det)
    c1_e = lam * log_j - mu
    vols = cache.ref_volumes

    if return_force_and_energy:
        i1 = np.einsum("eiA,eiA->e", f_mat, f_mat)
        energy = float(np.dot(vols, 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j * log_j)))
        p_mat = mu * f_mat + c1_e[:, None, None] * f_inv_t
        f_int_elem = vols[:, None, None] * np.einsum("eiA,eaA->eai", p_mat, cache.ref_grads)
        f_int = np.bincount(cache.force_scatter_idx, weights=f_int_elem.ravel(), minlength=cache.n_dofs)
    else:
        energy = float("nan")
        f_int = np.zeros(cache.n_dofs, dtype=np.float64)

    g = np.einsum("eiA,eaA->eai", f_inv_t, cache.ref_grads)
    k_blk = (
        mu * cache.dot_GG[:, :, :, None, None] * cache._identity_3[None, None, None, :, :]
        + lam * np.einsum("eai,ebj->eabij", g, g)
        - c1_e[:, None, None, None, None] * np.einsum("ebi,eaj->eabij", g, g)
    )
    k_blk *= vols[:, None, None, None, None]
    k_elem = np.transpose(k_blk, (0, 1, 3, 2, 4)).reshape(cache.n_tets, 12, 12)
    vals_ff = k_elem.ravel()[cache.ff_entry_mask]
    k_ff = sparse.coo_matrix(
        (vals_ff, (cache.scatter_rows_ff, cache.scatter_cols_ff)),
        shape=(n_free, n_free),
        dtype=np.float64,
    ).tocsc()
    k_ff = (0.5 * (k_ff + k_ff.T)).tocsc()
    ok = bool(
        np.all(np.isfinite(vals_ff))
        and (not return_force_and_energy or (np.isfinite(energy) and np.all(np.isfinite(f_int))))
    )
    return k_ff, energy, f_int, min_j, ok


def solve_exact_newton_reference(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    *,
    permc_spec: str = "COLAMD",
    method_name: str = "reference_exact_newton_splu",
    allow_zero_load: bool = False,
) -> SolverOutput:
    """Trusted reference solver: exact consistent tangent Newton + direct sparse LU factorization.

    Matches v0.4 tolerances (abs <= 1e-8 N or rel <= 1e-8 with 1e-6 floor, min_j > 1e-4,
    max_iter=30, max_cutbacks=4, max_line_search=15, armijo_c1=1e-4).
    """
    t_total = time.perf_counter()
    t0 = time.perf_counter()
    validate_explicit_mesh_problem(problem, allow_zero_load=allow_zero_load)
    cache = ExplicitMeshCache.from_problem(problem, include_coo_scatter=True)
    setup_ms = (time.perf_counter() - t0) * 1000.0

    free = cache.free_dofs
    fixed = cache.fixed_dofs
    f_peak = problem.nodal_peak_forces_n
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
    factorizations = 0
    tangent_assemblies = 0
    step_iters = [0]
    all_conv = True
    fail_reason: Optional[str] = None

    def _is_converged(r_abs_v: float, r_rel_v: float, f_int_v: np.ndarray, f_v_all: np.ndarray, f_ext_sum: np.ndarray, bal_tol: float) -> bool:
        if not (r_abs_v <= settings.abs_tol_n or r_rel_v <= settings.rel_tol):
            return False
        react_sum = (f_int_v[fixed] - f_v_all[fixed]).reshape(-1, 3).sum(axis=0)
        net_bal = float(np.linalg.norm(f_ext_sum + react_sum))
        return bool(net_bal <= bal_tol)

    def _newton_one(f_ext_n: np.ndarray, u_init: np.ndarray, u_fb: np.ndarray):
        nonlocal asm_ms, solve_ms, ls_ms, total_ls, rejected_inits, factorizations, tangent_assemblies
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
            k_ff, e_int, f_int, min_j, ok_a = assemble_tangent_coo_general(
                cache, u, problem.youngs_modulus_pa, problem.poissons_ratio, return_force_and_energy=True
            )
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j <= settings.min_j_accept:
                u_ok = False

        if not u_ok:
            rejected_inits += 1
            u = np.asarray(u_fb, dtype=np.float64).reshape(-1).copy()
            if not np.all(np.isfinite(u)):
                return False, np.zeros((cache.n_nodes, 3)), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"
            u[fixed] = 0.0
            tangent_assemblies += 1
            t_a = time.perf_counter()
            k_ff, e_int, f_int, min_j, ok_a = assemble_tangent_coo_general(
                cache, u, problem.youngs_modulus_pa, problem.poissons_ratio, return_force_and_energy=True
            )
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j <= settings.min_j_accept:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), 0, "invalid_init"

        r_f = f_int[free] - f_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_f, u[free]))
        iters = 0

        while iters < settings.max_iter:
            if _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol):
                break
            factorizations += 1
            t_s = time.perf_counter()
            try:
                lu = splu(k_ff, permc_spec=permc_spec)
                du_f = lu.solve(-r_f)
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                solve_ms += (time.perf_counter() - t_s) * 1000.0
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "linear_solve_failed"
            solve_ms += (time.perf_counter() - t_s) * 1000.0
            if not np.all(np.isfinite(du_f)):
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "nonfinite_newton_step"

            slope = float(np.dot(r_f, du_f))
            alpha = 1.0
            accepted = False
            for _ in range(settings.max_line_search):
                total_ls += 1
                u_try = u.copy()
                u_try[free] = u[free] + alpha * du_f
                t_l = time.perf_counter()
                e_try, f_try, j_try, ok_l = assemble_energy_and_force_general(
                    cache, u_try, problem.youngs_modulus_pa, problem.poissons_ratio
                )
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
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters + 1, "line_search_exhausted"

            iters += 1
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale
            if _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol):
                break

            tangent_assemblies += 1
            t_a = time.perf_counter()
            k_ff, e_int, f_int, min_j, ok_a = assemble_tangent_coo_general(
                cache, u, problem.youngs_modulus_pa, problem.poissons_ratio, return_force_and_energy=True
            )
            asm_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok_a or min_j <= settings.min_j_accept:
                return False, u.reshape(cache.n_nodes, 3), np.zeros((cache.n_nodes, 3)), iters, "tangent_failed"
            r_f = f_int[free] - f_f
            r_abs = float(np.linalg.norm(r_f))
            r_rel = r_abs / f_scale
            pi_val = e_int - float(np.dot(f_f, u[free]))

        conv = bool(
            _is_converged(r_abs, r_rel, f_int, f_v, f_ext_sum, bal_tol)
            and min_j > settings.min_j_accept
            and np.all(np.isfinite(u))
        )
        react = np.zeros(cache.n_dofs, dtype=np.float64)
        if conv:
            react[fixed] = f_int[fixed] - f_v[fixed]
        return conv, u.reshape(cache.n_nodes, 3), react.reshape(cache.n_nodes, 3), iters, None if conv else "max_iter_exhausted"

    def _advance(g_lo: float, g_hi: float, u_lo: np.ndarray, u_lo2: Optional[np.ndarray], g_lo2: float, depth: int):
        nonlocal total_substeps, total_cutbacks
        if u_lo2 is not None and (g_lo - g_lo2) > 1.0e-12:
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
    g_p = float(gammas[0])
    g_p2 = g_p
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
            "n_free_dofs": int(free.size),
            "permc_spec": permc_spec,
            "factorizations": factorizations,
            "tangent_assemblies": tangent_assemblies,
        },
    )
