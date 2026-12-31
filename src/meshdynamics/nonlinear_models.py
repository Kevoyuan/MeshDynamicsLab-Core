"""N2 predictors & reduced-order models for nonlinear neo-Hookean coupons.

- Train-only free-DOF POD basis (uncentered SVD, exact zero on clamped DOFs)
- POD + polynomial Ridge regressor (rank & alpha selected strictly on val_tune)
- POD-Galerkin Newton (exact reduced subspace solve with full assembly cost counted)
- Approximate train-only NNLS Empirical Element Sampling (ECSW-like) POD-Galerkin
- Small original pure-PyTorch MeshDynamicsGNN predictor (new weights, val_tune selection)
- Cheap static linear elastic predictor baseline
"""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import nnls
import torch
import torch.nn as nn

from .models import MeshDynamicsGNN, count_parameters
from .nonlinear_data import NonlinearCase
from .nonlinear_fem import (
    NonlinearMeshCache,
    assemble_energy_and_internal_force,
    assemble_tangent_ff,
    lame_parameters,
    _det_and_inv_t_3x3,
)


def _poly_features(x_norm: np.ndarray, degree: int) -> np.ndarray:
    """Deterministic polynomial basis expansion (without external sklearn dep)."""
    n_samples, d = x_norm.shape
    cols = [np.ones((n_samples, 1), dtype=np.float64)]
    for deg in range(1, degree + 1):
        for comb in itertools.combinations_with_replacement(range(d), deg):
            col = np.ones((n_samples, 1), dtype=np.float64)
            for idx in comb:
                col *= x_norm[:, idx : idx + 1]
            cols.append(col)
    return np.concatenate(cols, axis=1)


def _param_vec(case: NonlinearCase, gamma: float) -> np.ndarray:
    e_pa = float(case.material["youngs_modulus_pa"])
    nu = float(case.material["poissons_ratio"])
    f_pk = float(case.load_meta["peak_force_n"])
    d = np.asarray(case.load_meta["direction"], dtype=np.float64)
    area = float(case.beam_size_m[1] * case.beam_size_m[2])
    return np.array(
        [
            math.log10(e_pa),
            nu,
            gamma * f_pk * d[0],
            gamma * f_pk * d[1],
            gamma * f_pk * d[2],
            gamma * f_pk / (e_pa * area),
            gamma,
        ],
        dtype=np.float64,
    )


@dataclass
class PODBasis:
    grid_name: str
    phi_full: np.ndarray         # (n_free, r_max)
    singular_values: np.ndarray  # (r_max,)
    energy_cum: np.ndarray       # (r_max,)
    free_dofs: np.ndarray
    n_nodes: int

    def basis(self, rank: int) -> np.ndarray:
        return self.phi_full[:, : int(rank)]

    def project(self, u_m: np.ndarray, rank: int) -> np.ndarray:
        """Oracle projection (strictly labeled ORACLE, not a deployed predictor)."""
        uv = u_m.reshape(-1)
        phi = self.basis(rank)
        u_f_proj = phi @ (phi.T @ uv[self.free_dofs])
        out = np.zeros_like(uv)
        out[self.free_dofs] = u_f_proj
        return out.reshape(self.n_nodes, 3)


def fit_pod_basis(
    cache: NonlinearMeshCache,
    train_cases: List[NonlinearCase],
    max_rank: int = 24,
) -> PODBasis:
    """Fit uncentered free-DOF POD strictly from train_cases nonzero equilibrium states."""
    for c in train_cases:
        if c.role != "train":
            raise ValueError(f"POD leakage guard: expected role='train', got '{c.role}' ({c.case_id}).")
    snaps = []
    for c in train_cases:
        for k in range(1, c.u_m.shape[0]):
            snaps.append(c.u_m[k].reshape(-1)[cache.free_dofs])
    s_mat = np.stack(snaps, axis=1)  # (n_free, n_snaps)
    u_svd, sig, _ = np.linalg.svd(s_mat, full_matrices=False)
    r_max = min(int(max_rank), int(u_svd.shape[1]))
    e_sq = sig**2
    e_cum = np.cumsum(e_sq) / max(float(np.sum(e_sq)), 1e-30)
    return PODBasis(
        grid_name=train_cases[0].grid_name,
        phi_full=u_svd[:, :r_max].copy(),
        singular_values=sig[:r_max].copy(),
        energy_cum=e_cum[:r_max].copy(),
        free_dofs=cache.free_dofs.copy(),
        n_nodes=cache.n_nodes,
    )


@dataclass
class PODRidgeModel:
    pod: PODBasis
    rank: int
    degree: int
    alpha: float
    x_mean: np.ndarray
    x_std: np.ndarray
    weights: np.ndarray      # (n_poly, rank)
    train_time_s: float

    def predict_state(self, case: NonlinearCase, gamma: float) -> np.ndarray:
        x = _param_vec(case, gamma)[None, :]
        x_n = (x - self.x_mean[None, :]) / self.x_std[None, :]
        xp = _poly_features(x_n, self.degree)
        q = (xp @ self.weights)[0]
        u_f = self.pod.basis(self.rank) @ q
        out = np.zeros(self.pod.n_nodes * 3, dtype=np.float64)
        out[self.pod.free_dofs] = u_f
        return out.reshape(self.pod.n_nodes, 3)


def fit_pod_ridge(
    pod: PODBasis,
    train_cases: List[NonlinearCase],
    val_tune_cases: List[NonlinearCase],
    rank_candidates: List[int],
    alpha_candidates: List[float],
    degree: int = 3,
) -> Tuple[PODRidgeModel, Dict[str, Any]]:
    """Train POD-ridge strictly on train_cases; select (rank, alpha) strictly on val_tune_cases."""
    for c in train_cases:
        if c.role != "train":
            raise ValueError(f"POD-ridge leakage guard: got role='{c.role}'.")
    for c in val_tune_cases:
        if c.role != "val_tune":
            raise ValueError(f"POD-ridge tuning guard: expected role='val_tune', got '{c.role}'.")

    t0 = time.perf_counter()
    x_tr = np.stack([_param_vec(c, float(c.gammas[k])) for c in train_cases for k in range(1, c.u_m.shape[0])], axis=0)
    x_mean = x_tr.mean(axis=0)
    x_std = np.where(x_tr.std(axis=0) < 1e-8, 1.0, x_tr.std(axis=0))
    xp_tr = _poly_features((x_tr - x_mean[None, :]) / x_std[None, :], degree)
    s_tr = np.stack([c.u_m[k].reshape(-1)[pod.free_dofs] for c in train_cases for k in range(1, c.u_m.shape[0])], axis=0)

    n_poly = xp_tr.shape[1]
    eye_p = np.eye(n_poly, dtype=np.float64)
    eye_p[0, 0] = 0.0  # Do not regularize intercept

    best_score = float("inf")
    best_model: Optional[PODRidgeModel] = None
    grid_log: List[Dict[str, Any]] = []

    valid_ranks = [int(r) for r in rank_candidates if int(r) <= pod.phi_full.shape[1]]
    if not valid_ranks:
        valid_ranks = [int(pod.phi_full.shape[1])]

    for r in valid_ranks:
        phi = pod.basis(r)
        q_tr = s_tr @ phi  # (n_snaps, r)
        for alpha in alpha_candidates:
            w = np.linalg.solve(xp_tr.T @ xp_tr + float(alpha) * eye_p, xp_tr.T @ q_tr)
            cand = PODRidgeModel(
                pod=pod, rank=r, degree=degree, alpha=float(alpha),
                x_mean=x_mean, x_std=x_std, weights=w, train_time_s=0.0,
            )
            errs = []
            for c in val_tune_cases:
                for k in range(1, c.u_m.shape[0]):
                    up = cand.predict_state(c, float(c.gammas[k]))
                    ref = c.u_m[k]
                    errs.append(float(np.linalg.norm(up - ref) / max(np.linalg.norm(ref), 1e-12)))
            mean_err = float(np.mean(errs))
            grid_log.append({"rank": r, "alpha": float(alpha), "val_tune_mean_rel_l2": mean_err})
            if mean_err < best_score:
                best_score = mean_err
                best_model = cand

    assert best_model is not None
    best_model.train_time_s = float(time.perf_counter() - t0)
    return best_model, {
        "selection_split": "val_tune",
        "selected_rank": best_model.rank,
        "selected_alpha": best_model.alpha,
        "degree": degree,
        "val_tune_mean_rel_l2": best_score,
        "train_time_s": best_model.train_time_s,
        "candidates": grid_log,
    }


@dataclass
class ECSWWeights:
    elem_indices: np.ndarray     # (m_sel,) selected element IDs
    weights: np.ndarray          # (m_sel,) strictly positive NNLS weights
    sample_fraction: float
    train_rel_residual: float
    build_time_s: float


def fit_ecsw_element_weights(
    cache: NonlinearMeshCache,
    pod: PODBasis,
    rank: int,
    train_cases: List[NonlinearCase],
    target_fraction: float = 0.25,
) -> ECSWWeights:
    """Train-only non-negative least squares (NNLS) element weighting (ECSW-like hyper-reduction).

    Approximates reduced internal force Phi_r^T f_int(u) ≈ sum_{e in S} w_e * Phi_e^T f_{int,e}(u).
    Explicitly labeled approximate hyper-reduction; NEVER selected on val/final!
    """
    for c in train_cases:
        if c.role != "train":
            raise ValueError(f"ECSW leakage guard: got role='{c.role}'.")
    t0 = time.perf_counter()
    phi = pod.basis(rank)  # (n_free, r)

    # Pick evenly spaced subset of training snapshots for compact NNLS matrix
    snap_pairs = []
    for c in train_cases:
        for k in (4, 8, 12):
            if k < c.u_m.shape[0]:
                snap_pairs.append((c, k))

    n_snaps = len(snap_pairs)
    g_mat = np.zeros((n_snaps * rank, cache.n_tets), dtype=np.float64)
    b_vec = np.zeros(n_snaps * rank, dtype=np.float64)

    # Precompute per-element reduced mode slices (E, 12, r)
    phi_full_dofs = np.zeros((cache.n_dofs, rank), dtype=np.float64)
    phi_full_dofs[cache.free_dofs] = phi
    phi_elem = phi_full_dofs[cache.elem_dofs]  # (E, 12, r)

    for si, (c, k) in enumerate(snap_pairs):
        mu, lam = lame_parameters(float(c.material["youngs_modulus_pa"]), float(c.material["poissons_ratio"]))
        u = c.u_m[k]
        u_elem = u[cache.mesh.tetra_cells]
        f_mat = np.einsum("eai,eaA->eiA", u_elem, cache.ref_grads) + cache._identity_3[None, :, :]
        j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
        log_j = np.log(j_det)
        p_mat = mu * f_mat + (lam * log_j - mu)[:, None, None] * f_inv_t
        f_int_elem = (cache.ref_volumes[:, None, None] * np.einsum("eiA,eaA->eai", p_mat, cache.ref_grads)).reshape(cache.n_tets, 12)
        # Contribution of element e to reduced residual (E, r) -> transpose (r, E)
        contrib = np.einsum("eir,ei->re", phi_elem, f_int_elem)
        r0 = si * rank
        g_mat[r0 : r0 + rank, :] = contrib
        b_vec[r0 : r0 + rank] = contrib.sum(axis=1)

    # Row-normalize each snapshot block for conditioning (standard ECSW weighting)
    for si in range(n_snaps):
        r0 = si * rank
        bn = float(np.linalg.norm(b_vec[r0 : r0 + rank]))
        if bn > 1e-12:
            g_mat[r0 : r0 + rank, :] /= bn
            b_vec[r0 : r0 + rank] /= bn

    # Deterministic greedy Non-Negative Orthogonal Matching Pursuit (NNLS on growing sparse active set)
    cap = max(rank, int(round(float(target_fraction) * cache.n_tets)))
    b_norm = max(float(np.linalg.norm(b_vec)), 1e-12)
    active: List[int] = []
    in_active = np.zeros(cache.n_tets, dtype=np.bool_)
    res = b_vec.copy()
    sel_weights = np.zeros(0, dtype=np.float64)
    for _ in range(cap):
        scores = g_mat.T @ res
        scores[in_active] = -np.inf
        best_e = int(np.argmax(scores))
        if scores[best_e] <= 0.0:
            break
        in_active[best_e] = True
        active.append(best_e)
        g_sub = g_mat[:, active]
        try:
            w_sub, _ = nnls(g_sub, b_vec, maxiter=max(100, 10 * len(active)))
        except RuntimeError:
            active.pop()
            in_active[best_e] = False
            break
        sel_weights = w_sub
        res = b_vec - g_sub @ sel_weights
        if float(np.linalg.norm(res)) / b_norm <= 1e-4:
            break

    if active:
        a_arr = np.asarray(active, dtype=np.int64)
        nz = np.flatnonzero(sel_weights > 1e-12)
        order = np.argsort(a_arr[nz])
        sel_elems = a_arr[nz][order]
        sel_weights = sel_weights[nz][order]
    else:
        sel_elems = np.zeros(0, dtype=np.int64)
        sel_weights = np.zeros(0, dtype=np.float64)

    approx = g_mat[:, sel_elems] @ sel_weights if sel_elems.size else np.zeros_like(b_vec)
    rel_res = float(np.linalg.norm(approx - b_vec) / b_norm)
    return ECSWWeights(
        elem_indices=sel_elems.astype(np.int64),
        weights=sel_weights.astype(np.float64),
        sample_fraction=float(sel_elems.size / cache.n_tets),
        train_rel_residual=rel_res,
        build_time_s=float(time.perf_counter() - t0),
    )


def _assemble_reduced_ecsw(
    cache: NonlinearMeshCache,
    phi_full_dofs: np.ndarray,
    ecsw: ECSWWeights,
    u_m: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """Assemble approximate reduced internal force (r,) and reduced tangent (r, r) over weighted subset."""
    mu, lam = lame_parameters(youngs_modulus_pa, poissons_ratio)
    idx = ecsw.elem_indices
    w = ecsw.weights
    if idx.size == 0:
        # A failed NNLS fit cannot supply a valid reduced system.
        r = phi_full_dofs.shape[1]
        return np.full(r, np.nan), np.full((r, r), np.nan), float("nan"), False
    u = u_m.reshape(cache.n_nodes, 3)
    u_elem = u[cache.mesh.tetra_cells[idx]]
    grads = cache.ref_grads[idx]
    vols = cache.ref_volumes[idx] * w
    f_mat = np.einsum("eai,eaA->eiA", u_elem, grads) + cache._identity_3[None, :, :]
    j_det, f_inv_t = _det_and_inv_t_3x3(f_mat)
    min_j = float(np.min(j_det))
    if not np.all(np.isfinite(j_det)) or min_j <= 0.0:
        r = phi_full_dofs.shape[1]
        return np.full(r, np.nan), np.full((r, r), np.nan), min_j, False

    log_j = np.log(j_det)
    c1 = lam * log_j - mu
    p_mat = mu * f_mat + c1[:, None, None] * f_inv_t
    f_int_e = (vols[:, None, None] * np.einsum("eiA,eaA->eai", p_mat, grads)).reshape(idx.size, 12)
    phi_e = phi_full_dofs[cache.elem_dofs[idx]]  # (m, 12, r)
    f_red = np.einsum("eir,ei->r", phi_e, f_int_e)

    g = np.einsum("eiA,eaA->eai", f_inv_t, grads)
    k_blk = (
        mu * cache.dot_GG[idx][:, :, :, None, None] * cache._identity_3[None, None, None, :, :]
        + lam * np.einsum("eai,ebj->eabij", g, g)
        - c1[:, None, None, None, None] * np.einsum("ebi,eaj->eabij", g, g)
    )
    k_blk *= vols[:, None, None, None, None]
    k_e = np.transpose(k_blk, (0, 1, 3, 2, 4)).reshape(idx.size, 12, 12)
    k_red = np.einsum("eir,eij,ejs->rs", phi_e, k_e, phi_e)
    k_red = 0.5 * (k_red + k_red.T)
    ok = bool(np.all(np.isfinite(f_red)) and np.all(np.isfinite(k_red)))
    return f_red, k_red, min_j, ok


def solve_pod_galerkin_path(
    cache: NonlinearMeshCache,
    pod: PODBasis,
    rank: int,
    f_ext_peak_n: np.ndarray,
    gammas: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    ecsw: Optional[ECSWWeights] = None,
    rel_tol: float = 1e-7,
    max_iter: int = 25,
) -> Dict[str, Any]:
    """POD-Galerkin Newton along gamma = 0..1 (exact full assembly, or approximate ECSW if provided)."""
    t_start = time.perf_counter()
    phi = pod.basis(rank)  # (n_free, r)
    phi_full_dofs = np.zeros((cache.n_dofs, rank), dtype=np.float64)
    phi_full_dofs[cache.free_dofs] = phi
    f_peak_f = f_ext_peak_n.reshape(-1)[cache.free_dofs]
    f_peak_r = phi.T @ f_peak_f

    n_states = int(gammas.size)
    u_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)
    q = np.zeros(rank, dtype=np.float64)
    total_iters = 0
    asm_ms = 0.0
    solve_ms = 0.0
    converged = True
    fail_reason = None

    for k in range(1, n_states):
        gk = float(gammas[k])
        f_ext_r = gk * f_peak_r
        f_scale = max(float(np.linalg.norm(f_ext_r)), 1e-6)
        u_vec = np.zeros(cache.n_dofs, dtype=np.float64)
        u_vec[cache.free_dofs] = phi @ q
        step_conv = False

        for it in range(max_iter):
            t0 = time.perf_counter()
            if ecsw is None:
                k_ff, _, f_int, min_j, ok = assemble_tangent_ff(
                    cache, u_vec, youngs_modulus_pa, poissons_ratio, return_force_and_energy=True
                )
                if not ok or min_j <= 1e-4:
                    break
                r_r = (phi.T @ f_int[cache.free_dofs]) - f_ext_r
                k_r = phi.T @ (k_ff @ phi)
            else:
                f_red, k_r, min_j, ok = _assemble_reduced_ecsw(
                    cache, phi_full_dofs, ecsw, u_vec, youngs_modulus_pa, poissons_ratio
                )
                if not ok or min_j <= 1e-4:
                    break
                r_r = f_red - f_ext_r
            asm_ms += (time.perf_counter() - t0) * 1000.0

            r_rel = float(np.linalg.norm(r_r)) / f_scale
            if r_rel <= rel_tol:
                step_conv = True
                break

            t0 = time.perf_counter()
            try:
                dq = np.linalg.solve(k_r, -r_r)
            except np.linalg.LinAlgError:
                break
            solve_ms += (time.perf_counter() - t0) * 1000.0
            if not np.all(np.isfinite(dq)):
                break

            # Simple backtracking line search on reduced residual norm
            alpha = 1.0
            accepted = False
            r_cur = float(np.linalg.norm(r_r))
            for _ in range(10):
                q_try = q + alpha * dq
                u_try = np.zeros(cache.n_dofs, dtype=np.float64)
                u_try[cache.free_dofs] = phi @ q_try
                if ecsw is None:
                    _, f_try, j_try, ok_try = assemble_energy_and_internal_force(
                        cache, u_try, youngs_modulus_pa, poissons_ratio
                    )
                    if ok_try and j_try > 1e-4:
                        r_try = float(np.linalg.norm((phi.T @ f_try[cache.free_dofs]) - f_ext_r))
                    else:
                        r_try = float("inf")
                else:
                    f_try_r, _, j_try, ok_try = _assemble_reduced_ecsw(
                        cache, phi_full_dofs, ecsw, u_try, youngs_modulus_pa, poissons_ratio
                    )
                    r_try = float(np.linalg.norm(f_try_r - f_ext_r)) if (ok_try and j_try > 1e-4) else float("inf")
                if r_try < r_cur or (r_try / f_scale) <= rel_tol:
                    q = q_try
                    u_vec = u_try
                    total_iters += 1
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        if not step_conv:
            # Final check after last update
            if ecsw is None:
                _, f_int, j_end, ok_end = assemble_energy_and_internal_force(
                    cache, u_vec, youngs_modulus_pa, poissons_ratio
                )
                r_end = float(np.linalg.norm((phi.T @ f_int[cache.free_dofs]) - f_ext_r)) / f_scale if ok_end else float("inf")
            else:
                f_red, _, j_end, ok_end = _assemble_reduced_ecsw(
                    cache, phi_full_dofs, ecsw, u_vec, youngs_modulus_pa, poissons_ratio
                )
                r_end = float(np.linalg.norm(f_red - f_ext_r)) / f_scale if ok_end else float("inf")
            step_conv = bool(ok_end and j_end > 1e-4 and r_end <= rel_tol)

        u_out[k] = u_vec.reshape(cache.n_nodes, 3)
        if not step_conv:
            converged = False
            fail_reason = f"galerkin_inc_{k}_failed"
            break

    return {
        "method": "pod_galerkin_ecsw" if ecsw is not None else "pod_galerkin_exact",
        "rank": rank,
        "converged": converged,
        "failure_reason": fail_reason,
        "u_m": u_out,
        "total_iters": total_iters,
        "asm_ms": float(asm_ms),
        "solve_ms": float(solve_ms),
        "total_wall_ms": float((time.perf_counter() - t_start) * 1000.0),
    }


def _gnn_node_features(
    u_prev: np.ndarray,
    f_curr: np.ndarray,
    f_prev: np.ndarray,
    rest_pos: np.ndarray,
    fixed_mask: np.ndarray,
    e_pa: float,
    nu: float,
) -> np.ndarray:
    n = rest_pos.shape[0]
    df = f_curr - f_prev
    fx = fixed_mask.astype(np.float32)[:, None]
    mat = np.broadcast_to(np.array([math.log10(e_pa), nu], dtype=np.float32), (n, 2))
    return np.concatenate(
        [
            u_prev.astype(np.float32),
            f_curr.astype(np.float32),
            df.astype(np.float32),
            rest_pos.astype(np.float32),
            fx,
            mat,
        ],
        axis=-1,
    )


def _gnn_edge_features(
    rest_pos: np.ndarray,
    u_prev: np.ndarray,
    edge_index: np.ndarray,
) -> np.ndarray:
    src = edge_index[0]
    dst = edge_index[1]
    r0 = (rest_pos[dst] - rest_pos[src]).astype(np.float32)
    r0_norm = np.linalg.norm(r0, axis=-1, keepdims=True)
    du = (u_prev[dst] - u_prev[src]).astype(np.float32)
    r_prev = r0 + du
    return np.concatenate([r0, r0_norm, du, r_prev], axis=-1)


@dataclass
class NonlinearGNNBundle:
    model: MeshDynamicsGNN
    node_mean: torch.Tensor
    node_std: torch.Tensor
    edge_mean: torch.Tensor
    edge_std: torch.Tensor
    du_mean: torch.Tensor
    du_std: torch.Tensor
    edge_index: np.ndarray
    rest_positions: np.ndarray
    fixed_mask: np.ndarray

    def predict_increment(
        self,
        u_prev: np.ndarray,
        f_curr: np.ndarray,
        f_prev: np.ndarray,
        e_pa: float,
        nu: float,
    ) -> np.ndarray:
        self.model.eval()
        nf = torch.from_numpy(_gnn_node_features(u_prev, f_curr, f_prev, self.rest_positions, self.fixed_mask, e_pa, nu))
        ef = torch.from_numpy(_gnn_edge_features(self.rest_positions, u_prev, self.edge_index))
        eidx = torch.from_numpy(self.edge_index.astype(np.int64))
        with torch.no_grad():
            nf_n = (nf - self.node_mean) / self.node_std
            ef_n = (ef - self.edge_mean) / self.edge_std
            du_n = self.model(nf_n, ef_n, eidx)
            du = (du_n * self.du_std + self.du_mean).numpy().astype(np.float64)
        u_next = u_prev + du
        u_next[self.fixed_mask] = 0.0
        return u_next

    def predict_path(self, case: NonlinearCase) -> np.ndarray:
        n_states = int(case.gammas.size)
        out = np.zeros((n_states, self.rest_positions.shape[0], 3), dtype=np.float64)
        u_p = np.zeros_like(out[0])
        f_p = np.zeros_like(out[0])
        for k in range(1, n_states):
            f_c = float(case.gammas[k]) * case.f_ext_peak_n
            u_c = self.predict_increment(u_p, f_c, f_p, case.material["youngs_modulus_pa"], case.material["poissons_ratio"])
            out[k] = u_c
            u_p, f_p = u_c, f_c
        return out


def train_nonlinear_gnn(
    cache: NonlinearMeshCache,
    train_cases: List[NonlinearCase],
    val_tune_cases: List[NonlinearCase],
    gnn_cfg: Dict[str, Any],
    seed: int = 3047,
    num_threads: int = 2,
    save_dir: Optional[Union[str, Path]] = None,
) -> Tuple[NonlinearGNNBundle, Dict[str, Any]]:
    """Train a fresh finite-strain MeshDynamicsGNN strictly on train_cases, checkpoint on val_tune."""
    for c in train_cases:
        if c.role != "train":
            raise ValueError(f"GNN leakage guard: got role='{c.role}'.")
    for c in val_tune_cases:
        if c.role != "val_tune":
            raise ValueError(f"GNN val_tune guard: got role='{c.role}'.")

    torch.manual_seed(seed)
    torch.set_num_threads(max(1, int(num_threads)))
    rng = np.random.default_rng(seed)

    rest = cache.mesh.rest_positions
    eidx = cache.mesh.edge_index
    fixed = cache.mesh.fixed_mask
    free = ~fixed

    # Precompute all training increment samples
    nf_list, ef_list, du_list = [], [], []
    for c in train_cases:
        e_pa = float(c.material["youngs_modulus_pa"])
        nu = float(c.material["poissons_ratio"])
        for k in range(1, c.u_m.shape[0]):
            f_p = float(c.gammas[k - 1]) * c.f_ext_peak_n
            f_c = float(c.gammas[k]) * c.f_ext_peak_n
            u_p = c.u_m[k - 1]
            du = c.u_m[k] - u_p
            nf_list.append(_gnn_node_features(u_p, f_c, f_p, rest, fixed, e_pa, nu))
            ef_list.append(_gnn_edge_features(rest, u_p, eidx))
            du_list.append(du.astype(np.float32))

    nf_all = np.concatenate(nf_list, axis=0)
    ef_all = np.concatenate(ef_list, axis=0)
    du_all = np.concatenate([d[free] for d in du_list], axis=0)

    def _stats(a: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        m = a.mean(axis=0)
        s = a.std(axis=0)
        s = np.where(s < 1e-6, 1.0, s)
        return torch.tensor(m, dtype=torch.float32), torch.tensor(s, dtype=torch.float32)

    n_mean, n_std = _stats(nf_all)
    e_mean, e_std = _stats(ef_all)
    d_mean, d_std = _stats(du_all)

    model = MeshDynamicsGNN(
        node_in_dim=nf_all.shape[1],
        edge_in_dim=ef_all.shape[1],
        hidden_dim=int(gnn_cfg["hidden_dim"]),
        num_message_passing_steps=int(gnn_cfg["num_message_passing_steps"]),
        mlp_hidden_layers=int(gnn_cfg["mlp_hidden_layers"]),
        aggregation="sum",
    )
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(gnn_cfg["learning_rate"]),
        weight_decay=float(gnn_cfg["weight_decay"]),
    )
    epochs = int(gnn_cfg["epochs"])
    batch_size = max(1, int(gnn_cfg["batch_size"]))
    grad_clip = float(gnn_cfg["grad_clip_norm"])

    n_samples = len(nf_list)
    n_nodes = rest.shape[0]
    eidx_t = torch.from_numpy(eidx.astype(np.int64))
    free_t = torch.from_numpy(free.astype(np.bool_))

    nf_tensors = [(torch.from_numpy(x) - n_mean) / n_std for x in nf_list]
    ef_tensors = [(torch.from_numpy(x) - e_mean) / e_std for x in ef_list]
    du_tensors = [(torch.from_numpy(x) - d_mean) / d_std for x in du_list]

    best_val = float("inf")
    best_ep = -1
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_samples)
        for bs in range(0, n_samples, batch_size):
            b_idx = order[bs : bs + batch_size]
            nf_b = torch.cat([nf_tensors[int(i)] for i in b_idx], dim=0)
            ef_b = torch.cat([ef_tensors[int(i)] for i in b_idx], dim=0)
            du_b = torch.cat([du_tensors[int(i)] for i in b_idx], dim=0)
            ei_b = torch.cat([eidx_t + j * n_nodes for j in range(len(b_idx))], dim=1)
            fr_b = free_t.repeat(len(b_idx))

            opt.zero_grad(set_to_none=True)
            pred_b = model(nf_b, ef_b, ei_b)
            loss = torch.mean((pred_b[fr_b] - du_b[fr_b]) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()

        # Val-tune rollout evaluation
        bundle_cur = NonlinearGNNBundle(model, n_mean, n_std, e_mean, e_std, d_mean, d_std, eidx, rest, fixed)
        errs = []
        for vc in val_tune_cases:
            vp = bundle_cur.predict_path(vc)
            for k in range(1, vc.u_m.shape[0]):
                errs.append(float(np.linalg.norm(vp[k] - vc.u_m[k]) / max(np.linalg.norm(vc.u_m[k]), 1e-12)))
        v_score = float(np.mean(errs))
        if v_score < best_val:
            best_val = v_score
            best_ep = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    train_time_s = float(time.perf_counter() - t0)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    bundle = NonlinearGNNBundle(model, n_mean, n_std, e_mean, e_std, d_mean, d_std, eidx, rest, fixed)
    meta = {
        "n_params": n_params,
        "epochs": epochs,
        "best_epoch": best_ep,
        "selection_split": "val_tune",
        "val_tune_mean_rel_l2": best_val,
        "train_time_s": train_time_s,
        "seed": seed,
    }
    if save_dir is not None:
        sd = Path(save_dir)
        sd.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_kwargs": model.init_kwargs(),
                "state_dict": best_state,
                "node_mean": n_mean,
                "node_std": n_std,
                "edge_mean": e_mean,
                "edge_std": e_std,
                "du_mean": d_mean,
                "du_std": d_std,
                "meta": meta,
            },
            sd / "nonlinear_gnn.pt",
        )
        with (sd / "gnn_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    return bundle, meta


def load_nonlinear_gnn(cache: NonlinearMeshCache, save_dir: Union[str, Path]) -> NonlinearGNNBundle:
    sd = Path(save_dir)
    ckpt = torch.load(sd / "nonlinear_gnn.pt", map_location="cpu", weights_only=True)
    model = MeshDynamicsGNN(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return NonlinearGNNBundle(
        model=model,
        node_mean=ckpt["node_mean"],
        node_std=ckpt["node_std"],
        edge_mean=ckpt["edge_mean"],
        edge_std=ckpt["edge_std"],
        du_mean=ckpt["du_mean"],
        du_std=ckpt["du_std"],
        edge_index=cache.mesh.edge_index,
        rest_positions=cache.mesh.rest_positions,
        fixed_mask=cache.mesh.fixed_mask,
    )
