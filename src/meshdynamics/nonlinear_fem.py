"""Vectorized Total-Lagrangian P1 tetrahedral compressible neo-Hookean FEM solver (v0.3 N1).

Textbook continuum mechanics formulation:
    F = I + grad_X(u),  J = det(F) > 0
    W(F) = 0.5*mu*(tr(F^T F) - 3) - mu*log(J) + 0.5*lambda*(log(J))^2
    P(F) = mu*F + (lambda*log(J) - mu)*F^{-T}
    A_{iAjB} = mu*d_{ij}*d_{AB} + lambda*F^{-T}_{iA}*F^{-T}_{jB} - (lambda*log(J)-mu)*F^{-T}_{iB}*F^{-T}_{jA}

With spatial push-forward shape gradient g_a = F^{-T} G_a:
    K_{e,ab} = V_e * [mu*(G_a.G_b)*I_3 + lambda*(g_a x g_b) - (lambda*log(J)-mu)*(g_b x g_a)]

Zero per-element Python loops in residual, energy, or tangent assembly.
Zero artificial stabilization. Dead distributed end traction integrated consistently on x = Lx face.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .fem import BeamMesh, build_beam_tet_mesh


def lame_parameters(youngs_modulus_pa: float, poissons_ratio: float) -> Tuple[float, float]:
    e = float(youngs_modulus_pa)
    nu = float(poissons_ratio)
    if e <= 0.0:
        raise ValueError(f"youngs_modulus_pa must be > 0, got {e}.")
    if not (-0.5 < nu < 0.49):
        raise ValueError(f"poissons_ratio must lie strictly in (-0.5, 0.49), got {nu}.")
    mu = e / (2.0 * (1.0 + nu))
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam


def _precompute_tet_gradients(rest_positions: np.ndarray, tetra_cells: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return reference shape gradients G (E, 4, 3) and positive volumes V (E,)."""
    n_tets = int(tetra_cells.shape[0])
    coords = rest_positions[tetra_cells]  # (E, 4, 3)
    m = np.ones((n_tets, 4, 4), dtype=np.float64)
    m[:, :, 1:] = coords
    vols = np.linalg.det(m) / 6.0
    if np.any(vols <= 0.0):
        raise ValueError(f"All reference tetrahedra must have positive volume; min={float(vols.min()):.3e}.")
    inv_m = np.linalg.inv(m)  # (E, 4, 4); column a gives [a_a, b_a, c_a, d_a]
    # Transpose so grads[e, a, :] = [b_a, c_a, d_a]
    grads = np.transpose(inv_m[:, 1:4, :], (0, 2, 1)).copy()
    return grads, vols


def _det_and_inv_t_3x3(f_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 3x3 determinant J and inverse-transpose F^{-T} without calling np.linalg.inv."""
    # f_mat shape (..., 3, 3)
    f00, f01, f02 = f_mat[..., 0, 0], f_mat[..., 0, 1], f_mat[..., 0, 2]
    f10, f11, f12 = f_mat[..., 1, 0], f_mat[..., 1, 1], f_mat[..., 1, 2]
    f20, f21, f22 = f_mat[..., 2, 0], f_mat[..., 2, 1], f_mat[..., 2, 2]

    # Cofactor matrix C = cof(F); note F^{-T} = cof(F) / det(F)
    c00 = f11 * f22 - f12 * f21
    c01 = f12 * f20 - f10 * f22
    c02 = f10 * f21 - f11 * f20
    c10 = f02 * f21 - f01 * f22
    c11 = f00 * f22 - f02 * f20
    c12 = f01 * f20 - f00 * f21
    c20 = f01 * f12 - f02 * f11
    c21 = f02 * f10 - f00 * f12
    c22 = f00 * f11 - f01 * f10

    det = f00 * c00 + f01 * c01 + f02 * c02
    inv_t = np.empty_like(f_mat)
    # Guard division so callers inspecting det <= 0 get clean non-crash signal
    safe_det = np.where(np.abs(det) > 1e-30, det, 1.0)
    inv_t[..., 0, 0] = c00 / safe_det
    inv_t[..., 0, 1] = c01 / safe_det
    inv_t[..., 0, 2] = c02 / safe_det
    inv_t[..., 1, 0] = c10 / safe_det
    inv_t[..., 1, 1] = c11 / safe_det
    inv_t[..., 1, 2] = c12 / safe_det
    inv_t[..., 2, 0] = c20 / safe_det
    inv_t[..., 2, 1] = c21 / safe_det
    inv_t[..., 2, 2] = c22 / safe_det
    return det, inv_t


@dataclass
class NonlinearMeshCache:
    """Precomputed topology, reference gradients, volumes, and sparse scatter maps for one mesh."""

    mesh: BeamMesh
    ref_grads: np.ndarray              # (E, 4, 3) float64
    ref_volumes: np.ndarray            # (E,) float64
    n_nodes: int
    n_tets: int
    n_dofs: int
    free_dofs: np.ndarray              # (n_free,) int64
    fixed_dofs: np.ndarray             # (n_fixed,) int64
    free_dof_map: np.ndarray           # (n_dofs,) int64 (-1 for fixed)
    elem_dofs: np.ndarray              # (E, 12) int64 global DOFs
    scatter_rows_all: np.ndarray       # (E*144,) int64
    scatter_cols_all: np.ndarray       # (E*144,) int64
    ff_entry_mask: np.ndarray          # (E*144,) bool where both row and col are free
    scatter_rows_ff: np.ndarray        # reduced row indices inside [0, n_free)
    scatter_cols_ff: np.ndarray        # reduced col indices inside [0, n_free)
    force_scatter_idx: np.ndarray      # (E*12,) int64 global DOF indices
    dot_GG: np.ndarray                 # (E, 4, 4) precomputed G_a . G_b
    _identity_3: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64), repr=False)

    @classmethod
    def from_beam_mesh(cls, mesh: BeamMesh) -> "NonlinearMeshCache":
        ref_grads, ref_vols = _precompute_tet_gradients(mesh.rest_positions, mesh.tetra_cells)
        n_nodes = int(mesh.rest_positions.shape[0])
        n_tets = int(mesh.tetra_cells.shape[0])
        n_dofs = 3 * n_nodes

        fixed_dof_mask = np.repeat(mesh.fixed_mask.astype(np.bool_), 3)
        fixed_dofs = np.flatnonzero(fixed_dof_mask)
        free_dofs = np.flatnonzero(~fixed_dof_mask)
        free_dof_map = np.full(n_dofs, -1, dtype=np.int64)
        free_dof_map[free_dofs] = np.arange(free_dofs.size, dtype=np.int64)

        elem_dofs = np.empty((n_tets, 12), dtype=np.int64)
        for a in range(4):
            base = 3 * mesh.tetra_cells[:, a]
            elem_dofs[:, 3 * a + 0] = base
            elem_dofs[:, 3 * a + 1] = base + 1
            elem_dofs[:, 3 * a + 2] = base + 2

        rr = np.repeat(elem_dofs, 12, axis=1).ravel()
        cc = np.tile(elem_dofs, (1, 12)).ravel()
        rm = free_dof_map[rr]
        cm = free_dof_map[cc]
        ff_mask = (rm >= 0) & (cm >= 0)
        dot_gg = np.einsum("eai,ebi->eab", ref_grads, ref_grads)

        return cls(
            mesh=mesh,
            ref_grads=ref_grads,
            ref_volumes=ref_vols,
            n_nodes=n_nodes,
            n_tets=n_tets,
            n_dofs=n_dofs,
            free_dofs=free_dofs,
            fixed_dofs=fixed_dofs,
            free_dof_map=free_dof_map,
            elem_dofs=elem_dofs,
            scatter_rows_all=rr,
            scatter_cols_all=cc,
            ff_entry_mask=ff_mask,
            scatter_rows_ff=rm[ff_mask],
            scatter_cols_ff=cm[ff_mask],
            force_scatter_idx=elem_dofs.ravel(),
            dot_GG=dot_gg,
        )

    @classmethod
    def build_coupon(
        cls,
        beam_size_m: Tuple[float, float, float],
        mesh_dims: Tuple[int, int, int],
    ) -> "NonlinearMeshCache":
        mesh = build_beam_tet_mesh(beam_size_m, mesh_dims)
        return cls.from_beam_mesh(mesh)


def compute_deformation_gradients(
    cache: NonlinearMeshCache,
    u_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (F (E,3,3), J (E,), F^{-T} (E,3,3)) for nodal displacement u_m (N,3) or (3N,)."""
    u = np.asarray(u_m, dtype=np.float64).reshape(cache.n_nodes, 3)
    u_elem = u[cache.mesh.tetra_cells]  # (E, 4, 3)
    f_mat = np.einsum("eai,eaA->eiA", u_elem, cache.ref_grads) + cache._identity_3[None, :, :]
    j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
    return f_mat, j_det, f_inv_t


def assemble_energy_and_internal_force(
    cache: NonlinearMeshCache,
    u_m: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    element_subset: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, float, bool]:
    """Vectorized compressible neo-Hookean strain energy and internal nodal force vector (3N,).

    Returns (energy_j, f_int_3N, min_J, all_positive_finite).
    If element_subset is given, only evaluates those elements (used for exact sampled-DOF residuals!).
    """
    mu, lam = lame_parameters(youngs_modulus_pa, poissons_ratio)
    u = np.asarray(u_m, dtype=np.float64).reshape(cache.n_nodes, 3)
    if not np.all(np.isfinite(u)):
        return float("nan"), np.full(cache.n_dofs, np.nan), float("nan"), False

    if element_subset is None:
        cells = cache.mesh.tetra_cells
        grads = cache.ref_grads
        vols = cache.ref_volumes
        scatter_idx = cache.force_scatter_idx
    else:
        idx = np.asarray(element_subset, dtype=np.int64)
        cells = cache.mesh.tetra_cells[idx]
        grads = cache.ref_grads[idx]
        vols = cache.ref_volumes[idx]
        scatter_idx = cache.elem_dofs[idx].ravel()

    u_elem = u[cells]  # (Es, 4, 3)
    f_mat = np.einsum("eai,eaA->eiA", u_elem, grads) + cache._identity_3[None, :, :]
    j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
    min_j = float(np.min(j_det))
    if not np.all(np.isfinite(j_det)) or min_j <= 0.0:
        return float("inf"), np.full(cache.n_dofs, np.nan), min_j, False

    log_j = np.log(j_det)
    i1 = np.einsum("eiA,eiA->e", f_mat, f_mat)
    w_elem = 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j**2)
    energy = float(np.dot(vols, w_elem))

    c1 = (lam * log_j - mu)[:, None, None]
    p_mat = mu * f_mat + c1 * f_inv_t  # (Es, 3, 3)
    f_int_elem = vols[:, None, None] * np.einsum("eiA,eaA->eai", p_mat, grads)  # (Es, 4, 3)
    f_int = np.bincount(scatter_idx, weights=f_int_elem.ravel(), minlength=cache.n_dofs)

    ok = bool(np.isfinite(energy) and np.all(np.isfinite(f_int)))
    return energy, f_int, min_j, ok


def assemble_tangent_ff(
    cache: NonlinearMeshCache,
    u_m: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    return_force_and_energy: bool = True,
) -> Tuple[sparse.csr_matrix, float, np.ndarray, float, bool]:
    """Vectorized exact consistent tangent K_ff (n_free, n_free) + optional energy & internal force."""
    mu, lam = lame_parameters(youngs_modulus_pa, poissons_ratio)
    u = np.asarray(u_m, dtype=np.float64).reshape(cache.n_nodes, 3)
    n_free = int(cache.free_dofs.size)
    if not np.all(np.isfinite(u)):
        empty = sparse.csr_matrix((n_free, n_free), dtype=np.float64)
        return empty, float("nan"), np.full(cache.n_dofs, np.nan), float("nan"), False

    u_elem = u[cache.mesh.tetra_cells]
    f_mat = np.einsum("eai,eaA->eiA", u_elem, cache.ref_grads) + cache._identity_3[None, :, :]
    j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
    min_j = float(np.min(j_det))
    if not np.all(np.isfinite(j_det)) or min_j <= 0.0:
        empty = sparse.csr_matrix((n_free, n_free), dtype=np.float64)
        return empty, float("inf"), np.full(cache.n_dofs, np.nan), min_j, False

    log_j = np.log(j_det)
    c1_e = lam * log_j - mu
    vols = cache.ref_volumes

    if return_force_and_energy:
        i1 = np.einsum("eiA,eiA->e", f_mat, f_mat)
        energy = float(np.dot(vols, 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j**2)))
        p_mat = mu * f_mat + c1_e[:, None, None] * f_inv_t
        f_int_elem = vols[:, None, None] * np.einsum("eiA,eaA->eai", p_mat, cache.ref_grads)
        f_int = np.bincount(cache.force_scatter_idx, weights=f_int_elem.ravel(), minlength=cache.n_dofs)
    else:
        energy = float("nan")
        f_int = np.zeros(cache.n_dofs, dtype=np.float64)

    # Spatial push-forward shape gradients g_a = F^{-T} G_a  -> (E, 4, 3)
    g = np.einsum("eiA,eaA->eai", f_inv_t, cache.ref_grads)
    # K_{e,ab,ij} = V_e * [mu*(G_a.G_b)*d_{ij} + lam*g_{a,i}*g_{b,j} - c1*g_{b,i}*g_{a,j}]
    k_blk = (
        mu * cache.dot_GG[:, :, :, None, None] * cache._identity_3[None, None, None, :, :]
        + lam * np.einsum("eai,ebj->eabij", g, g)
        - c1_e[:, None, None, None, None] * np.einsum("ebi,eaj->eabij", g, g)
    )
    k_blk *= vols[:, None, None, None, None]
    # Transpose (E, 4, 4, 3, 3) -> (E, 4, 3, 4, 3) -> (E, 12, 12)
    k_elem = np.transpose(k_blk, (0, 1, 3, 2, 4)).reshape(cache.n_tets, 12, 12)
    vals_ff = k_elem.ravel()[cache.ff_entry_mask]
    k_ff = sparse.coo_matrix(
        (vals_ff, (cache.scatter_rows_ff, cache.scatter_cols_ff)),
        shape=(n_free, n_free),
        dtype=np.float64,
    ).tocsr()
    # Clean numerical roundoff symmetry
    k_ff = 0.5 * (k_ff + k_ff.T).tocsr()
    ok = bool(np.all(np.isfinite(vals_ff)) and (not return_force_and_energy or (np.isfinite(energy) and np.all(np.isfinite(f_int)))))
    return k_ff, energy, f_int, min_j, ok


def build_end_traction_force(
    mesh: BeamMesh,
    peak_force_n: float,
    direction: np.ndarray,
) -> np.ndarray:
    """Dead distributed end traction on x = Lx face (tributary area weights summing to 1.0)."""
    d = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n <= 0.0:
        raise ValueError("Force direction must be non-zero.")
    d_unit = d / n
    f = float(peak_force_n) * mesh.load_weights[:, None] * d_unit[None, :]
    return f


def make_sampled_dof_scheme(
    cache: NonlinearMeshCache,
    coverage: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic truth-independent subset of free DOFs AND all incident elements required
    for mathematically exact internal forces on those sampled DOFs.
    """
    if not (0.0 < coverage <= 1.0):
        raise ValueError(f"coverage must be in (0, 1], got {coverage}.")
    n_f = int(cache.free_dofs.size)
    k = max(1, int(math.ceil(n_f * coverage)))
    if k >= n_f:
        return cache.free_dofs.copy(), np.arange(cache.n_tets, dtype=np.int64)
    sel = np.linspace(0, n_f - 1, num=k, dtype=np.int64)
    sampled_dofs = cache.free_dofs[sel]
    sampled_nodes = np.unique(sampled_dofs // 3)
    node_mask = np.zeros(cache.n_nodes, dtype=np.bool_)
    node_mask[sampled_nodes] = True
    elem_touch = np.any(node_mask[cache.mesh.tetra_cells], axis=1)
    incident_elems = np.flatnonzero(elem_touch).astype(np.int64)
    return sampled_dofs, incident_elems


def compute_sampled_residual_norm(
    cache: NonlinearMeshCache,
    u_m: np.ndarray,
    f_ext_n: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    sampled_dofs: np.ndarray,
    incident_elems: np.ndarray,
    force_norm_floor_n: float = 1e-6,
) -> Tuple[float, float, float, bool]:
    """Compute exact free-DOF residual restricted to sampled_dofs via incident element assembly.

    Explicitly approximate as a global check (can miss localized errors outside sampled_dofs).
    Returns (abs_norm_N, rel_norm, min_J_on_incident, ok).
    """
    _, f_int, min_j, ok = assemble_energy_and_internal_force(
        cache, u_m, youngs_modulus_pa, poissons_ratio, element_subset=incident_elems
    )
    if not ok:
        return float("nan"), float("nan"), min_j, False
    f_ext_v = np.asarray(f_ext_n, dtype=np.float64).reshape(-1)
    r_s = f_int[sampled_dofs] - f_ext_v[sampled_dofs]
    abs_n = float(np.linalg.norm(r_s))
    scale = float(np.linalg.norm(f_int[sampled_dofs]) + np.linalg.norm(f_ext_v[sampled_dofs]) + force_norm_floor_n)
    return abs_n, abs_n / scale, min_j, True


@dataclass
class NewtonResult:
    converged: bool
    u_m: np.ndarray                 # (N, 3) float64
    reaction_forces_n: np.ndarray   # (N, 3) float64 (nonzero only on fixed nodes)
    iterations: int
    residual_abs_n: float
    residual_rel: float
    energy_j: float
    min_j: float
    line_search_evals: int
    assembly_ms: float
    solve_ms: float
    energy_ls_ms: float
    total_ms: float
    rejected_initial_guess: bool
    failure_reason: Optional[str] = None


def solve_newton_step(
    cache: NonlinearMeshCache,
    f_ext_n: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    u_init_m: np.ndarray,
    u_fallback_m: Optional[np.ndarray] = None,
    abs_tol_n: float = 1e-8,
    rel_tol: float = 1e-8,
    force_norm_floor_n: float = 1e-6,
    max_iter: int = 30,
    max_line_search: int = 15,
    armijo_c1: float = 1e-4,
    min_j_accept: float = 1e-4,
) -> NewtonResult:
    """Safeguarded Newton-Raphson with Armijo backtracking line search (rejects J <= 0)."""
    t_total = time.perf_counter()
    free = cache.free_dofs
    fixed = cache.fixed_dofs
    f_ext_v = np.asarray(f_ext_n, dtype=np.float64).reshape(-1)
    f_ext_f = f_ext_v[free]
    f_scale = max(float(np.linalg.norm(f_ext_f)), float(force_norm_floor_n))

    asm_ms = 0.0
    solve_ms = 0.0
    ls_ms = 0.0
    ls_evals = 0
    rejected_init = False

    def _sanitize_u(arr: np.ndarray) -> Tuple[np.ndarray, bool]:
        uv = np.asarray(arr, dtype=np.float64).reshape(-1).copy()
        if not np.all(np.isfinite(uv)):
            return np.zeros(cache.n_dofs, dtype=np.float64), False
        if fixed.size > 0 and float(np.max(np.abs(uv[fixed]))) > 1e-12:
            return np.zeros(cache.n_dofs, dtype=np.float64), False
        uv[fixed] = 0.0
        return uv, True

    u, u_ok = _sanitize_u(u_init_m)
    if u_ok:
        t0 = time.perf_counter()
        k_ff, e_int, f_int, min_j, ok_asm = assemble_tangent_ff(
            cache, u, youngs_modulus_pa, poissons_ratio, return_force_and_energy=True
        )
        asm_ms += (time.perf_counter() - t0) * 1000.0
        if not ok_asm or min_j <= min_j_accept:
            u_ok = False

    if not u_ok:
        rejected_init = True
        if u_fallback_m is not None:
            u, fb_ok = _sanitize_u(u_fallback_m)
            if not fb_ok:
                u = np.zeros(cache.n_dofs, dtype=np.float64)
        else:
            u = np.zeros(cache.n_dofs, dtype=np.float64)
        t0 = time.perf_counter()
        k_ff, e_int, f_int, min_j, ok_asm = assemble_tangent_ff(
            cache, u, youngs_modulus_pa, poissons_ratio, return_force_and_energy=True
        )
        asm_ms += (time.perf_counter() - t0) * 1000.0
        if not ok_asm or min_j <= min_j_accept:
            return NewtonResult(
                converged=False,
                u_m=u.reshape(cache.n_nodes, 3),
                reaction_forces_n=np.zeros((cache.n_nodes, 3), dtype=np.float64),
                iterations=0,
                residual_abs_n=float("nan"),
                residual_rel=float("nan"),
                energy_j=float("nan"),
                min_j=min_j,
                line_search_evals=ls_evals,
                assembly_ms=asm_ms,
                solve_ms=solve_ms,
                energy_ls_ms=ls_ms,
                total_ms=(time.perf_counter() - t_total) * 1000.0,
                rejected_initial_guess=True,
                failure_reason="invalid_initial_and_fallback_state",
            )

    r_f = f_int[free] - f_ext_f
    r_abs = float(np.linalg.norm(r_f))
    r_rel = r_abs / f_scale
    pi_val = e_int - float(np.dot(f_ext_f, u[free]))
    iters = 0

    while iters < max_iter:
        if r_abs <= abs_tol_n or r_rel <= rel_tol:
            break

        t0 = time.perf_counter()
        try:
            du_f = spsolve(k_ff, -r_f)
        except Exception:
            return NewtonResult(
                converged=False,
                u_m=u.reshape(cache.n_nodes, 3),
                reaction_forces_n=np.zeros((cache.n_nodes, 3), dtype=np.float64),
                iterations=iters,
                residual_abs_n=r_abs,
                residual_rel=r_rel,
                energy_j=pi_val,
                min_j=min_j,
                line_search_evals=ls_evals,
                assembly_ms=asm_ms,
                solve_ms=(time.perf_counter() - t0) * 1000.0 + solve_ms,
                energy_ls_ms=ls_ms,
                total_ms=(time.perf_counter() - t_total) * 1000.0,
                rejected_initial_guess=rejected_init,
                failure_reason="linear_solve_exception",
            )
        solve_ms += (time.perf_counter() - t0) * 1000.0
        if not np.all(np.isfinite(du_f)):
            return NewtonResult(
                converged=False,
                u_m=u.reshape(cache.n_nodes, 3),
                reaction_forces_n=np.zeros((cache.n_nodes, 3), dtype=np.float64),
                iterations=iters,
                residual_abs_n=r_abs,
                residual_rel=r_rel,
                energy_j=pi_val,
                min_j=min_j,
                line_search_evals=ls_evals,
                assembly_ms=asm_ms,
                solve_ms=solve_ms,
                energy_ls_ms=ls_ms,
                total_ms=(time.perf_counter() - t_total) * 1000.0,
                rejected_initial_guess=rejected_init,
                failure_reason="nonfinite_newton_step",
            )

        slope = float(np.dot(r_f, du_f))
        alpha = 1.0
        accepted = False
        best_trial = None
        for _ in range(max_line_search):
            ls_evals += 1
            u_try = u.copy()
            u_try[free] = u[free] + alpha * du_f
            t0 = time.perf_counter()
            e_try, f_try, j_try, ok_try = assemble_energy_and_internal_force(
                cache, u_try, youngs_modulus_pa, poissons_ratio
            )
            ls_ms += (time.perf_counter() - t0) * 1000.0
            if ok_try and j_try > min_j_accept:
                pi_try = e_try - float(np.dot(f_ext_f, u_try[free]))
                r_try_abs = float(np.linalg.norm(f_try[free] - f_ext_f))
                # Energy Armijo decrease OR strict residual norm decrease when energy near roundoff
                cond_energy = (slope < 0.0) and (pi_try <= pi_val + armijo_c1 * alpha * slope)
                cond_res = r_try_abs < (1.0 - 1e-4 * alpha) * r_abs
                if cond_energy or cond_res or (r_try_abs <= abs_tol_n) or (r_try_abs / f_scale <= rel_tol):
                    accepted = True
                    best_trial = (u_try, pi_try, f_try, j_try)
                    break
            alpha *= 0.5

        if not accepted or best_trial is None:
            return NewtonResult(
                converged=False,
                u_m=u.reshape(cache.n_nodes, 3),
                reaction_forces_n=np.zeros((cache.n_nodes, 3), dtype=np.float64),
                iterations=iters + 1,
                residual_abs_n=r_abs,
                residual_rel=r_rel,
                energy_j=pi_val,
                min_j=min_j,
                line_search_evals=ls_evals,
                assembly_ms=asm_ms,
                solve_ms=solve_ms,
                energy_ls_ms=ls_ms,
                total_ms=(time.perf_counter() - t_total) * 1000.0,
                rejected_initial_guess=rejected_init,
                failure_reason="line_search_exhausted",
            )

        u, pi_val, f_int, min_j = best_trial
        iters += 1
        r_f = f_int[free] - f_ext_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale

        if r_abs <= abs_tol_n or r_rel <= rel_tol:
            break

        t0 = time.perf_counter()
        k_ff, e_int, f_int, min_j, ok_asm = assemble_tangent_ff(
            cache, u, youngs_modulus_pa, poissons_ratio, return_force_and_energy=True
        )
        asm_ms += (time.perf_counter() - t0) * 1000.0
        if not ok_asm or min_j <= min_j_accept:
            return NewtonResult(
                converged=False,
                u_m=u.reshape(cache.n_nodes, 3),
                reaction_forces_n=np.zeros((cache.n_nodes, 3), dtype=np.float64),
                iterations=iters,
                residual_abs_n=r_abs,
                residual_rel=r_rel,
                energy_j=pi_val,
                min_j=min_j,
                line_search_evals=ls_evals,
                assembly_ms=asm_ms,
                solve_ms=solve_ms,
                energy_ls_ms=ls_ms,
                total_ms=(time.perf_counter() - t_total) * 1000.0,
                rejected_initial_guess=rejected_init,
                failure_reason="tangent_assembly_failed",
            )
        r_f = f_int[free] - f_ext_f
        r_abs = float(np.linalg.norm(r_f))
        r_rel = r_abs / f_scale
        pi_val = e_int - float(np.dot(f_ext_f, u[free]))

    converged = bool(
        (r_abs <= abs_tol_n or r_rel <= rel_tol)
        and min_j > min_j_accept
        and np.all(np.isfinite(u))
        and (fixed.size == 0 or float(np.max(np.abs(u[fixed]))) <= 1e-12)
    )
    react = np.zeros(cache.n_dofs, dtype=np.float64)
    if converged:
        # Reaction on clamped nodes balances internal force minus any applied force
        react[fixed] = f_int[fixed] - f_ext_v[fixed]

    return NewtonResult(
        converged=converged,
        u_m=u.reshape(cache.n_nodes, 3),
        reaction_forces_n=react.reshape(cache.n_nodes, 3),
        iterations=iters,
        residual_abs_n=r_abs,
        residual_rel=r_rel,
        energy_j=pi_val,
        min_j=min_j,
        line_search_evals=ls_evals,
        assembly_ms=asm_ms,
        solve_ms=solve_ms,
        energy_ls_ms=ls_ms,
        total_ms=(time.perf_counter() - t_total) * 1000.0,
        rejected_initial_guess=rejected_init,
        failure_reason=None if converged else "max_iter_exhausted",
    )


def solve_load_path(
    cache: NonlinearMeshCache,
    f_ext_peak_n: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    num_increments: int = 12,
    strategy: str = "secant",
    abs_tol_n: float = 1e-8,
    rel_tol: float = 1e-8,
    force_norm_floor_n: float = 1e-6,
    max_iter: int = 30,
    max_cutbacks: int = 4,
) -> Dict[str, Any]:
    """Solve quasi-static load path gamma = 0, 1/M, ..., 1 (records M+1 equilibrium states).

    strategy in ('previous', 'secant'). Includes adaptive substep cutback on failure
    while counting ALL substeps, iterations, line-search evals, and wall time honestly.
    """
    if strategy not in ("previous", "secant"):
        raise ValueError(f"Unsupported load-path strategy: {strategy}")
    t_start = time.perf_counter()
    gammas = np.linspace(0.0, 1.0, int(num_increments) + 1)

    states_u = np.zeros((int(num_increments) + 1, cache.n_nodes, 3), dtype=np.float64)
    states_react = np.zeros((int(num_increments) + 1, cache.n_nodes, 3), dtype=np.float64)
    step_iters: List[int] = [0]
    step_res_rel: List[float] = [0.0]
    step_res_abs: List[float] = [0.0]
    step_min_j: List[float] = [1.0]
    step_energy: List[float] = [0.0]
    step_ls_evals: List[int] = [0]
    step_wall_ms: List[float] = [0.0]
    step_asm_ms: List[float] = [0.0]
    step_solve_ms: List[float] = [0.0]
    total_substeps = 0
    total_cutbacks = 0
    rejected_inits = 0
    all_converged = True
    fail_msg: Optional[str] = None

    u_prev = np.zeros((cache.n_nodes, 3), dtype=np.float64)
    u_prev2: Optional[np.ndarray] = None
    g_prev = 0.0
    g_prev2 = 0.0

    def _advance(g_lo: float, g_hi: float, u_lo: np.ndarray, u_lo2: Optional[np.ndarray], g_lo2: float, depth: int):
        nonlocal total_substeps, total_cutbacks, rejected_inits
        if strategy == "secant" and u_lo2 is not None and (g_lo - g_lo2) > 1e-12:
            ratio = (g_hi - g_lo) / (g_lo - g_lo2)
            u_guess = u_lo + ratio * (u_lo - u_lo2)
        else:
            u_guess = u_lo

        res = solve_newton_step(
            cache,
            g_hi * f_ext_peak_n,
            youngs_modulus_pa,
            poissons_ratio,
            u_init_m=u_guess,
            u_fallback_m=u_lo,
            abs_tol_n=abs_tol_n,
            rel_tol=rel_tol,
            force_norm_floor_n=force_norm_floor_n,
            max_iter=max_iter,
        )
        total_substeps += 1
        if res.rejected_initial_guess:
            rejected_inits += 1
        if res.converged:
            return res, res.iterations, res.line_search_evals, res.assembly_ms, res.solve_ms, res.total_ms
        if depth >= max_cutbacks:
            return res, res.iterations, res.line_search_evals, res.assembly_ms, res.solve_ms, res.total_ms

        total_cutbacks += 1
        g_mid = 0.5 * (g_lo + g_hi)
        r1, it1, ls1, am1, sm1, tm1 = _advance(g_lo, g_mid, u_lo, u_lo2, g_lo2, depth + 1)
        if not r1.converged:
            return (
                r1,
                res.iterations + it1,
                res.line_search_evals + ls1,
                res.assembly_ms + am1,
                res.solve_ms + sm1,
                res.total_ms + tm1,
            )
        r2, it2, ls2, am2, sm2, tm2 = _advance(g_mid, g_hi, r1.u_m, u_lo, g_lo, depth + 1)
        return (
            r2,
            res.iterations + it1 + it2,
            res.line_search_evals + ls1 + ls2,
            res.assembly_ms + am1 + am2,
            res.solve_ms + sm1 + sm2,
            res.total_ms + tm1 + tm2,
        )

    for k in range(1, int(num_increments) + 1):
        g_hi = float(gammas[k])
        res, it_k, ls_k, am_k, sm_k, tm_k = _advance(g_prev, g_hi, u_prev, u_prev2, g_prev2, 0)
        states_u[k] = res.u_m
        states_react[k] = res.reaction_forces_n
        step_iters.append(int(it_k))
        step_res_rel.append(float(res.residual_rel))
        step_res_abs.append(float(res.residual_abs_n))
        step_min_j.append(float(res.min_j))
        step_energy.append(float(res.energy_j))
        step_ls_evals.append(int(ls_k))
        step_wall_ms.append(float(tm_k))
        step_asm_ms.append(float(am_k))
        step_solve_ms.append(float(sm_k))
        if not res.converged:
            all_converged = False
            fail_msg = f"inc_{k}:{res.failure_reason}"
            break
        u_prev2 = u_prev
        g_prev2 = g_prev
        u_prev = res.u_m
        g_prev = g_hi

    return {
        "strategy": strategy,
        "converged": all_converged,
        "failure_reason": fail_msg,
        "gammas": gammas,
        "u_m": states_u,
        "reaction_forces_n": states_react,
        "num_increments": int(num_increments),
        "num_states": int(num_increments) + 1,
        "step_iters": step_iters,
        "total_iters": int(sum(step_iters)),
        "step_res_rel": step_res_rel,
        "step_res_abs": step_res_abs,
        "step_min_j": step_min_j,
        "step_energy": step_energy,
        "step_ls_evals": step_ls_evals,
        "total_ls_evals": int(sum(step_ls_evals)),
        "total_substeps": total_substeps,
        "total_cutbacks": total_cutbacks,
        "rejected_initial_guesses": rejected_inits,
        "step_wall_ms": step_wall_ms,
        "total_wall_ms": float((time.perf_counter() - t_start) * 1000.0),
        "total_asm_ms": float(sum(step_asm_ms)),
        "total_solve_ms": float(sum(step_solve_ms)),
    }
