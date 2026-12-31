"""100% independent fresh-NumPy numerical checker for v0.4 M0 solver research.

Deliberately does NOT call nonlinear_fem.py assembly or determinant functions.
Recomputes from scratch using raw node coordinates, tetra connectivity, np.linalg.det,
np.linalg.inv, compressible neo-Hookean energy W(F), first Piola-Kirchhoff stress P(F),
internal force scatter, global force balance, fixed BC, J > 1e-4, and comparison against
trusted reference displacement/reaction/energy arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .schema import CouponCase, SolverOutput, SolverSettings


def _independent_build_tet_geometry(
    beam_size_m: Tuple[float, float, float],
    mesh_dims: Tuple[int, int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fresh structured Kuhn 6-tet mesh builder returning (pos, tets, fixed_mask, load_weights)."""
    lx, ly, lz = beam_size_m
    nx, ny, nz = mesh_dims
    xs = np.linspace(0.0, lx, nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1, dtype=np.float64)
    zs = np.linspace(-0.5 * lz, 0.5 * lz, nz + 1, dtype=np.float64)

    def nid(i: int, j: int, k: int) -> int:
        return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k

    pos = np.empty(((nx + 1) * (ny + 1) * (nz + 1), 3), dtype=np.float64)
    fixed = np.zeros(pos.shape[0], dtype=np.bool_)
    weights = np.zeros(pos.shape[0], dtype=np.float64)
    for i in range(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                idx = nid(i, j, k)
                pos[idx] = (xs[i], ys[j], zs[k])
                if i == 0:
                    fixed[idx] = True
                if i == nx:
                    wy = 0.5 if (j == 0 or j == ny) else 1.0
                    wz = 0.5 if (k == 0 or k == nz) else 1.0
                    weights[idx] = wy * wz
    weights /= float(weights.sum())

    kuhn = (
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
    )
    tets_list = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for off in kuhn:
                    tets_list.append([nid(i + di, j + dj, k + dk) for di, dj, dk in off])
    tets = np.asarray(tets_list, dtype=np.int64)
    # Orient strictly positive
    p = pos[tets]
    m = np.ones((tets.shape[0], 4, 4), dtype=np.float64)
    m[:, :, 1:] = p
    vols = np.linalg.det(m) / 6.0
    neg = vols < 0.0
    if np.any(neg):
        tets[neg, 1], tets[neg, 2] = tets[neg, 2].copy(), tets[neg, 1].copy()
    return pos, tets, fixed, weights


def independent_neo_hookean_eval(
    pos: np.ndarray,
    tets: np.ndarray,
    u_m: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
) -> Tuple[float, np.ndarray, float, bool]:
    """Fresh NumPy evaluation using np.linalg.det and np.linalg.inv."""
    if not np.all(np.isfinite(u_m)):
        return float("nan"), np.full_like(u_m, np.nan), float("nan"), False

    mu = float(youngs_modulus_pa) / (2.0 * (1.0 + float(poissons_ratio)))
    lam = float(youngs_modulus_pa) * float(poissons_ratio) / ((1.0 + float(poissons_ratio)) * (1.0 - 2.0 * float(poissons_ratio)))

    n_tets = tets.shape[0]
    m_ref = np.ones((n_tets, 4, 4), dtype=np.float64)
    m_ref[:, :, 1:] = pos[tets]
    vols = np.linalg.det(m_ref) / 6.0
    if np.any(vols <= 0.0):
        return float("nan"), np.full_like(u_m, np.nan), float(np.min(vols)), False
    inv_m = np.linalg.inv(m_ref)
    grads = np.transpose(inv_m[:, 1:4, :], (0, 2, 1))  # (E, 4, 3)

    u_el = u_m[tets]  # (E, 4, 3)
    eye3 = np.eye(3, dtype=np.float64)
    f_mat = eye3[None, :, :] + np.einsum("eai,eaA->eiA", u_el, grads)
    j_det = np.linalg.det(f_mat)
    min_j = float(np.min(j_det))
    if not np.all(np.isfinite(j_det)) or min_j <= 0.0:
        return float("inf"), np.full_like(u_m, np.nan), min_j, False

    f_inv = np.linalg.inv(f_mat)
    f_inv_t = np.transpose(f_inv, (0, 2, 1))
    log_j = np.log(j_det)
    i1 = np.sum(f_mat * f_mat, axis=(1, 2))
    w_el = 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j**2)
    energy = float(np.sum(vols * w_el))

    p_mat = mu * f_mat + (lam * log_j - mu)[:, None, None] * f_inv_t
    f_el = vols[:, None, None] * np.einsum("eiA,eaA->eai", p_mat, grads)  # (E, 4, 3)

    f_int = np.zeros_like(pos)
    np.add.at(f_int, tets, f_el)
    ok = bool(np.isfinite(energy) and np.all(np.isfinite(f_int)))
    return energy, f_int, min_j, ok


@dataclass
class CheckResult:
    passed: bool
    reasons: List[str]
    max_res_abs_n: float
    max_res_rel: float
    max_bc_err_m: float
    min_j_overall: float
    max_balance_err_n: float
    max_disp_rel_vs_ref: Optional[float] = None
    max_react_rel_vs_ref: Optional[float] = None
    max_energy_rel_vs_ref: Optional[float] = None
    step_details: Optional[List[Dict[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        def _clean(v: Optional[float]) -> Any:
            if v is None:
                return None
            return v if math.isfinite(float(v)) else str(v)

        return {
            "passed": bool(self.passed),
            "reasons": list(self.reasons),
            "max_res_abs_n": _clean(self.max_res_abs_n),
            "max_res_rel": _clean(self.max_res_rel),
            "max_bc_err_m": _clean(self.max_bc_err_m),
            "min_j_overall": _clean(self.min_j_overall),
            "max_balance_err_n": _clean(self.max_balance_err_n),
            "max_disp_rel_vs_ref": _clean(self.max_disp_rel_vs_ref),
            "max_react_rel_vs_ref": _clean(self.max_react_rel_vs_ref),
            "max_energy_rel_vs_ref": _clean(self.max_energy_rel_vs_ref),
        }


def check_solution_independently(
    case: CouponCase,
    settings: SolverSettings,
    output: SolverOutput,
    ref_u_m: Optional[np.ndarray] = None,
    ref_reactions_n: Optional[np.ndarray] = None,
    ref_energies_j: Optional[np.ndarray] = None,
    disp_rel_tol: float = 1.0e-6,
    disp_abs_floor_m: float = 1.0e-9,
    react_rel_tol: float = 1.0e-6,
    react_abs_floor_n: float = 1.0e-6,
    energy_rel_tol: float = 1.0e-6,
    energy_abs_floor_j: float = 1.0e-8,
    balance_abs_tol_n: float = 1.0e-6,
) -> CheckResult:
    """Verify EVERY requested equilibrium state independently without trusting reported_converged."""
    reasons: List[str] = []
    if output.timed_out:
        return CheckResult(False, ["timed_out"], float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    if not output.reported_converged:
        reasons.append(f"reported_not_converged:{output.failure_reason}")
    if output.u_m is None or output.reaction_forces_n is None:
        reasons.append("missing_state_or_reaction_arrays")
        return CheckResult(False, reasons, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))

    pos, tets, fixed, weights = _independent_build_tet_geometry(case.beam_size_m, case.mesh_dims)
    n_nodes = pos.shape[0]
    n_states = int(settings.num_increments) + 1
    expected_shape = (n_states, n_nodes, 3)

    if tuple(output.u_m.shape) != expected_shape:
        reasons.append(f"bad_u_shape:{tuple(output.u_m.shape)}!={expected_shape}")
        return CheckResult(False, reasons, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    if tuple(output.reaction_forces_n.shape) != expected_shape:
        reasons.append(f"bad_reaction_shape:{tuple(output.reaction_forces_n.shape)}!={expected_shape}")
        return CheckResult(False, reasons, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
    if not np.all(np.isfinite(output.u_m)) or not np.all(np.isfinite(output.reaction_forces_n)):
        reasons.append("nonfinite_u_or_reaction")
        return CheckResult(False, reasons, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))

    d_vec = np.asarray(case.force_direction, dtype=np.float64)
    d_vec = d_vec / float(np.linalg.norm(d_vec))
    f_peak = float(case.peak_force_n) * weights[:, None] * d_vec[None, :]
    gammas = np.linspace(0.0, 1.0, n_states)
    free = ~fixed

    max_res_abs = 0.0
    max_res_rel = 0.0
    max_bc = 0.0
    min_j_all = float("inf")
    max_bal = 0.0
    max_disp_rel = 0.0 if ref_u_m is not None else None
    max_react_rel = 0.0 if ref_reactions_n is not None else None
    max_energy_rel = 0.0 if ref_energies_j is not None else None

    for k in range(n_states):
        u_k = output.u_m[k]
        r_k = output.reaction_forces_n[k]
        f_ext = float(gammas[k]) * f_peak

        # Fixed BC check
        bc_k = float(np.max(np.abs(u_k[fixed])))
        max_bc = max(max_bc, bc_k)
        if bc_k > 1.0e-12:
            reasons.append(f"bc_violation_step_{k}:{bc_k:.3e}")

        # Zero state check at gamma = 0
        if k == 0 and float(np.max(np.abs(u_k))) > 1.0e-12:
            reasons.append(f"nonzero_u0:{float(np.max(np.abs(u_k))):.3e}")

        # Independent neo-Hookean energy, force, J
        e_int, f_int, min_j, ok = independent_neo_hookean_eval(
            pos, tets, u_k, case.youngs_modulus_pa, case.poissons_ratio
        )
        min_j_all = min(min_j_all, min_j)
        if not ok or min_j <= settings.min_j_accept:
            reasons.append(f"invalid_jacobian_or_eval_step_{k}:minJ={min_j:.3e}")
            continue

        # Free-DOF equilibrium residual
        res_f = f_int[free] - f_ext[free]
        res_abs = float(np.linalg.norm(res_f))
        f_scale = max(float(np.linalg.norm(f_ext[free])), settings.force_norm_floor_n)
        res_rel = res_abs / f_scale
        max_res_abs = max(max_res_abs, res_abs)
        max_res_rel = max(max_res_rel, res_rel)
        if not (res_abs <= settings.abs_tol_n or res_rel <= settings.rel_tol):
            reasons.append(f"residual_fail_step_{k}:abs={res_abs:.3e},rel={res_rel:.3e}")

        # Reaction consistency on clamped nodes: r_k[fixed] ≈ f_int[fixed] - f_ext[fixed]
        expected_react_fixed = f_int[fixed] - f_ext[fixed]
        react_diff = float(np.linalg.norm(r_k[fixed] - expected_react_fixed))
        react_scale = max(float(np.linalg.norm(expected_react_fixed)), react_abs_floor_n)
        if react_diff / react_scale > react_rel_tol and react_diff > react_abs_floor_n:
            reasons.append(f"reaction_mismatch_step_{k}:diff={react_diff:.3e}")
        # Free nodes should have zero reaction
        if float(np.max(np.abs(r_k[free]))) > react_abs_floor_n:
            reasons.append(f"nonzero_free_reaction_step_{k}:{float(np.max(np.abs(r_k[free]))):.3e}")

        # Global net force balance: sum(f_ext) + sum(r_k) == 0 (wait: r_k = f_int - f_ext on fixed, so sum(f_int)=0 => sum(r_k) = -sum(f_ext)!)
        net_bal = float(np.linalg.norm(f_ext.sum(axis=0) + r_k.sum(axis=0)))
        max_bal = max(max_bal, net_bal)
        if net_bal > balance_abs_tol_n * max(1.0, float(np.linalg.norm(f_ext.sum(axis=0))) * 1e-4):
            reasons.append(f"net_balance_fail_step_{k}:err={net_bal:.3e}")

        # Comparison against trusted exact Newton reference (if provided)
        if ref_u_m is not None:
            du_n = float(np.linalg.norm(u_k - ref_u_m[k]))
            u_denom = max(float(np.linalg.norm(ref_u_m[k])), disp_abs_floor_m)
            rel_d = du_n / u_denom
            max_disp_rel = max(max_disp_rel, rel_d)  # type: ignore[arg-type]
            if k > 0 and rel_d > disp_rel_tol and du_n > disp_abs_floor_m:
                reasons.append(f"disp_ref_mismatch_step_{k}:rel={rel_d:.3e}")

        if ref_reactions_n is not None:
            dr_n = float(np.linalg.norm(r_k - ref_reactions_n[k]))
            r_denom = max(float(np.linalg.norm(ref_reactions_n[k])), react_abs_floor_n)
            rel_r = dr_n / r_denom
            max_react_rel = max(max_react_rel, rel_r)  # type: ignore[arg-type]
            if k > 0 and rel_r > react_rel_tol and dr_n > react_abs_floor_n:
                reasons.append(f"react_ref_mismatch_step_{k}:rel={rel_r:.3e}")

        if ref_energies_j is not None:
            pi_k = e_int - float(np.sum(f_ext * u_k))
            de_n = abs(pi_k - float(ref_energies_j[k]))
            e_denom = max(abs(float(ref_energies_j[k])), energy_abs_floor_j)
            rel_e = de_n / e_denom
            max_energy_rel = max(max_energy_rel, rel_e)  # type: ignore[arg-type]
            if k > 0 and rel_e > energy_rel_tol and de_n > energy_abs_floor_j:
                reasons.append(f"energy_ref_mismatch_step_{k}:rel={rel_e:.3e}")

    passed = len(reasons) == 0
    return CheckResult(
        passed=passed,
        reasons=reasons[:20],
        max_res_abs_n=max_res_abs,
        max_res_rel=max_res_rel,
        max_bc_err_m=max_bc,
        min_j_overall=min_j_all if math.isfinite(min_j_all) else float("nan"),
        max_balance_err_n=max_bal,
        max_disp_rel_vs_ref=max_disp_rel,
        max_react_rel_vs_ref=max_react_rel,
        max_energy_rel_vs_ref=max_energy_rel,
    )


def compute_independent_energies(case: CouponCase, settings: SolverSettings, u_m: np.ndarray) -> np.ndarray:
    """Compute trusted total potential energy array Pi_k = W_int(u_k) - f_ext_k^T u_k."""
    pos, tets, _, weights = _independent_build_tet_geometry(case.beam_size_m, case.mesh_dims)
    d_vec = np.asarray(case.force_direction, dtype=np.float64)
    d_vec /= float(np.linalg.norm(d_vec))
    f_peak = float(case.peak_force_n) * weights[:, None] * d_vec[None, :]
    n_states = int(settings.num_increments) + 1
    gammas = np.linspace(0.0, 1.0, n_states)
    out = np.empty(n_states, dtype=np.float64)
    for k in range(n_states):
        e_int, _, _, ok = independent_neo_hookean_eval(
            pos, tets, u_m[k], case.youngs_modulus_pa, case.poissons_ratio
        )
        out[k] = (e_int - float(np.sum(float(gammas[k]) * f_peak * u_m[k]))) if ok else float("nan")
    return out
