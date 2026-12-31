"""100% independent fresh-NumPy numerical checker for v0.5 general-mesh FEM solver research.

Operates directly on ExplicitMeshProblem (raw coordinates, oriented P1 tetra connectivity,
whole-node clamped mask, nodal dead forces, scalar E/nu, fixed load_schedule).
Deliberately does NOT call nonlinear_fem.py or any solver assembly cache.
Uses fresh np.linalg.det, np.linalg.inv, own reference gradients, and np.add.at scatter.

Reference comparison uses strict denominator-floor relative gates:
    err / max(ref_norm, abs_floor) <= rel_tol
with explicit finiteness validation on every reference array so NaN/Inf references ALWAYS fail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .contract import (
    ExplicitMeshProblem,
    MeshContractError,
    SolverOutput,
    SolverSettings,
    validate_explicit_mesh_problem,
)


def independent_neo_hookean_eval_general(
    coordinates_m: np.ndarray,
    tetra_cells: np.ndarray,
    u_m: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
) -> Tuple[float, np.ndarray, float, bool]:
    """Fresh NumPy neo-Hookean evaluation using np.linalg.det and np.linalg.inv on explicit mesh inputs."""
    coords = np.asarray(coordinates_m, dtype=np.float64)
    tets = np.asarray(tetra_cells, dtype=np.int64)
    u = np.asarray(u_m, dtype=np.float64)
    if u.shape != coords.shape or not np.all(np.isfinite(u)):
        return float("nan"), np.full_like(coords, np.nan), float("nan"), False

    mu = float(youngs_modulus_pa) / (2.0 * (1.0 + float(poissons_ratio)))
    lam = float(youngs_modulus_pa) * float(poissons_ratio) / (
        (1.0 + float(poissons_ratio)) * (1.0 - 2.0 * float(poissons_ratio))
    )

    n_tets = tets.shape[0]
    m_ref = np.ones((n_tets, 4, 4), dtype=np.float64)
    m_ref[:, :, 1:] = coords[tets]
    vols = np.linalg.det(m_ref) / 6.0
    if not np.all(np.isfinite(vols)) or np.any(vols <= 0.0):
        return float("nan"), np.full_like(coords, np.nan), float(np.min(vols)), False

    inv_m = np.linalg.inv(m_ref)
    grads = np.transpose(inv_m[:, 1:4, :], (0, 2, 1))  # (E, 4, 3)

    u_el = u[tets]  # (E, 4, 3)
    eye3 = np.eye(3, dtype=np.float64)
    f_mat = eye3[None, :, :] + np.einsum("eai,eaA->eiA", u_el, grads)
    j_det = np.linalg.det(f_mat)
    min_j = float(np.min(j_det))
    if not np.all(np.isfinite(j_det)) or min_j <= 0.0:
        return float("inf"), np.full_like(coords, np.nan), min_j, False

    f_inv = np.linalg.inv(f_mat)
    f_inv_t = np.transpose(f_inv, (0, 2, 1))
    log_j = np.log(j_det)
    i1 = np.sum(f_mat * f_mat, axis=(1, 2))
    w_el = 0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j * log_j)
    strain_energy = float(np.sum(vols * w_el))

    p_mat = mu * f_mat + (lam * log_j - mu)[:, None, None] * f_inv_t
    f_el = vols[:, None, None] * np.einsum("eiA,eaA->eai", p_mat, grads)  # (E, 4, 3)

    f_int = np.zeros_like(coords)
    np.add.at(f_int, tets, f_el)
    ok = bool(np.isfinite(strain_energy) and np.all(np.isfinite(f_int)))
    return strain_energy, f_int, min_j, ok


@dataclass
class CheckResult:
    passed: bool
    reasons: List[str]
    max_res_abs_n: float
    max_res_rel: float
    max_bc_err_m: float
    min_j_overall: float
    max_balance_err_n: float
    max_moment_err_nm: float
    max_disp_rel_vs_ref: Optional[float] = None
    max_react_rel_vs_ref: Optional[float] = None
    max_strain_energy_rel_vs_ref: Optional[float] = None
    max_total_energy_rel_vs_ref: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        def _clean(v: Optional[float]) -> Any:
            if v is None:
                return None
            return float(v) if math.isfinite(float(v)) else str(v)

        return {
            "passed": bool(self.passed),
            "reasons": list(self.reasons),
            "max_res_abs_n": _clean(self.max_res_abs_n),
            "max_res_rel": _clean(self.max_res_rel),
            "max_bc_err_m": _clean(self.max_bc_err_m),
            "min_j_overall": _clean(self.min_j_overall),
            "max_balance_err_n": _clean(self.max_balance_err_n),
            "max_moment_err_nm": _clean(self.max_moment_err_nm),
            "max_disp_rel_vs_ref": _clean(self.max_disp_rel_vs_ref),
            "max_react_rel_vs_ref": _clean(self.max_react_rel_vs_ref),
            "max_strain_energy_rel_vs_ref": _clean(self.max_strain_energy_rel_vs_ref),
            "max_total_energy_rel_vs_ref": _clean(self.max_total_energy_rel_vs_ref),
        }


def compute_independent_energies_general(
    problem: ExplicitMeshProblem,
    u_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute independent (strain_energies_j, total_potential_energies_j) across problem.load_schedule."""
    coords = problem.coordinates_m
    tets = problem.tetra_cells
    f_peak = problem.nodal_peak_forces_n
    gammas = problem.load_schedule
    n_states = len(gammas)
    strain_e = np.empty(n_states, dtype=np.float64)
    total_e = np.empty(n_states, dtype=np.float64)
    for k, gk in enumerate(gammas):
        w_int, _, _, ok = independent_neo_hookean_eval_general(
            coords, tets, u_m[k], problem.youngs_modulus_pa, problem.poissons_ratio
        )
        if ok:
            strain_e[k] = w_int
            total_e[k] = w_int - float(np.sum((float(gk) * f_peak) * u_m[k]))
        else:
            strain_e[k] = float("nan")
            total_e[k] = float("nan")
    return strain_e, total_e


def check_general_solution_independently(
    problem: ExplicitMeshProblem,
    settings: SolverSettings,
    output: SolverOutput,
    *,
    ref_u_m: Optional[np.ndarray] = None,
    ref_reactions_n: Optional[np.ndarray] = None,
    ref_strain_energies_j: Optional[np.ndarray] = None,
    ref_total_energies_j: Optional[np.ndarray] = None,
    require_full_reference: bool = False,
    allow_zero_load: bool = False,
    check_geometric_intersections: bool = False,
    disp_rel_tol: float = 1.0e-6,
    disp_denom_floor_m: float = 1.0e-9,
    react_rel_tol: float = 1.0e-6,
    react_denom_floor_n: float = 1.0e-6,
    energy_rel_tol: float = 1.0e-6,
    energy_denom_floor_j: float = 1.0e-8,
    balance_abs_tol_n: float = 1.0e-6,
) -> CheckResult:
    """Independently check EVERY requested state without trusting output.reported_converged.

    Note: disp_denom_floor_m, react_denom_floor_n, and energy_denom_floor_j act strictly as
    denominator floors in rel_err = abs_err / max(ref_norm, floor) <= rel_tol (NOT as separate
    unbounded absolute tolerances).
    """
    reasons: List[str] = []

    try:
        validate_explicit_mesh_problem(
            problem,
            allow_zero_load=allow_zero_load,
            check_geometric_intersections=check_geometric_intersections,
        )
    except MeshContractError as exc:
        return CheckResult(
            False,
            [f"invalid_problem_contract:{exc}"],
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )

    if output.timed_out:
        return CheckResult(
            False, ["timed_out"],
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )
    if output.memory_exceeded:
        return CheckResult(
            False, ["memory_cap_exceeded"],
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )
    if not output.reported_converged:
        reasons.append(f"reported_not_converged:{output.failure_reason}")
    if output.u_m is None or output.reaction_forces_n is None:
        reasons.append("missing_state_or_reaction_arrays")
        return CheckResult(
            False, reasons,
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )

    coords = problem.coordinates_m
    tets = problem.tetra_cells
    clamped = problem.clamped_nodes
    free = ~clamped
    f_peak = problem.nodal_peak_forces_n
    gammas = problem.load_schedule

    n_nodes = coords.shape[0]
    n_states = len(gammas)
    expected_shape = (n_states, n_nodes, 3)

    if tuple(output.u_m.shape) != expected_shape:
        reasons.append(f"bad_u_shape:{tuple(output.u_m.shape)}!={expected_shape}")
        return CheckResult(
            False, reasons,
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )
    if tuple(output.reaction_forces_n.shape) != expected_shape:
        reasons.append(f"bad_reaction_shape:{tuple(output.reaction_forces_n.shape)}!={expected_shape}")
        return CheckResult(
            False, reasons,
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )
    if not np.all(np.isfinite(output.u_m)) or not np.all(np.isfinite(output.reaction_forces_n)):
        reasons.append("nonfinite_u_or_reaction")
        return CheckResult(
            False, reasons,
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )

    if require_full_reference and (
        ref_u_m is None or ref_reactions_n is None or ref_strain_energies_j is None or ref_total_energies_j is None
    ):
        reasons.append("incomplete_reference_bundle")
        return CheckResult(
            False, reasons,
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )

    # Validate reference shapes AND strict finiteness before comparing (NaN references MUST fail!)
    ref_checks = (
        ("ref_u_m", ref_u_m, expected_shape),
        ("ref_reactions_n", ref_reactions_n, expected_shape),
        ("ref_strain_energies_j", ref_strain_energies_j, (n_states,)),
        ("ref_total_energies_j", ref_total_energies_j, (n_states,)),
    )
    for rname, rarr, rshape in ref_checks:
        if rarr is None:
            continue
        if tuple(rarr.shape) != rshape:
            reasons.append(f"bad_{rname}_shape:{tuple(rarr.shape)}!={rshape}")
        elif not np.all(np.isfinite(rarr)):
            reasons.append(f"nonfinite_{rname}")
    if any(r.startswith(("bad_ref_", "nonfinite_ref_")) for r in reasons):
        return CheckResult(
            False, reasons,
            float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
        )

    bbox_diag = float(np.linalg.norm(np.max(coords, axis=0) - np.min(coords, axis=0)))
    char_len = max(bbox_diag, 1.0)

    max_res_abs = 0.0
    max_res_rel = 0.0
    max_bc = 0.0
    min_j_all = float("inf")
    max_bal = 0.0
    max_mom = 0.0
    max_disp_rel = 0.0 if ref_u_m is not None else None
    max_react_rel = 0.0 if ref_reactions_n is not None else None
    max_strain_e_rel = 0.0 if ref_strain_energies_j is not None else None
    max_total_e_rel = 0.0 if ref_total_energies_j is not None else None

    for k in range(n_states):
        gk = float(gammas[k])
        u_k = output.u_m[k]
        r_k = output.reaction_forces_n[k]
        f_ext = gk * f_peak

        # 1. Fixed Dirichlet BC check
        bc_k = float(np.max(np.abs(u_k[clamped])))
        max_bc = max(max_bc, bc_k)
        if not math.isfinite(bc_k) or bc_k > 1.0e-12:
            reasons.append(f"bc_violation_step_{k}:{bc_k:.3e}")

        # 2. Zero state check at gamma == 0
        if gk == 0.0 and float(np.max(np.abs(u_k))) > 1.0e-12:
            reasons.append(f"nonzero_u0_step_{k}:{float(np.max(np.abs(u_k))):.3e}")

        # 3. Independent neo-Hookean evaluation
        w_int, f_int, min_j, ok = independent_neo_hookean_eval_general(
            coords, tets, u_k, problem.youngs_modulus_pa, problem.poissons_ratio
        )
        min_j_all = min(min_j_all, min_j)
        if not ok or not math.isfinite(min_j) or min_j <= settings.min_j_accept:
            reasons.append(f"invalid_jacobian_or_eval_step_{k}:minJ={min_j:.3e}")
            continue

        # 4. Free-DOF residual gate: abs <= 1e-8 N OR rel <= 1e-8 (with floor 1e-6 N)
        res_f = f_int[free] - f_ext[free]
        res_abs = float(np.linalg.norm(res_f))
        f_scale = max(float(np.linalg.norm(f_ext[free])), float(settings.force_norm_floor_n))
        res_rel = res_abs / f_scale
        max_res_abs = max(max_res_abs, res_abs)
        max_res_rel = max(max_res_rel, res_rel)
        if not (math.isfinite(res_abs) and math.isfinite(res_rel)) or not (
            res_abs <= settings.abs_tol_n or res_rel <= settings.rel_tol
        ):
            reasons.append(f"residual_fail_step_{k}:abs={res_abs:.3e},rel={res_rel:.3e}")

        # 5. Reaction consistency on clamped nodes and zero reaction on free nodes
        expected_react_clamped = f_int[clamped] - f_ext[clamped]
        react_diff = float(np.linalg.norm(r_k[clamped] - expected_react_clamped))
        react_scale = max(float(np.linalg.norm(expected_react_clamped)), react_denom_floor_n)
        react_rel_k = react_diff / react_scale
        if not math.isfinite(react_rel_k) or react_rel_k > react_rel_tol:
            reasons.append(f"reaction_mismatch_step_{k}:diff={react_diff:.3e},rel={react_rel_k:.3e}")
        free_react_max = float(np.max(np.abs(r_k[free])))
        if not math.isfinite(free_react_max) or free_react_max > react_rel_tol * react_denom_floor_n * 1e6:
            # Matches <= 1e-6 N zero-reaction gate on free nodes
            reasons.append(f"nonzero_free_reaction_step_{k}:{free_react_max:.3e}")

        # 6. Global net-force equilibrium: sum(f_ext + r_k) == 0
        net_bal = float(np.linalg.norm(f_ext.sum(axis=0) + r_k.sum(axis=0)))
        max_bal = max(max_bal, net_bal)
        bal_limit = balance_abs_tol_n * max(1.0, float(np.linalg.norm(f_ext.sum(axis=0))) * 1.0e-4)
        if not math.isfinite(net_bal) or net_bal > bal_limit:
            reasons.append(f"net_balance_fail_step_{k}:err={net_bal:.3e}")

        # 7. Deformed-configuration global moment equilibrium: sum((X + u) x (f_ext + r_k)) == 0
        x_def = coords + u_k
        net_mom = float(np.linalg.norm(np.cross(x_def, f_ext + r_k).sum(axis=0)))
        max_mom = max(max_mom, net_mom)
        mom_limit = balance_abs_tol_n * char_len * max(1.0, float(np.linalg.norm(f_ext)) * 1.0e-4)
        if not math.isfinite(net_mom) or net_mom > mom_limit:
            reasons.append(f"net_moment_fail_step_{k}:err={net_mom:.3e},lim={mom_limit:.3e}")

        # 8. Strict denominator-floor relative comparison against trusted independent reference
        if ref_u_m is not None:
            du_n = float(np.linalg.norm(u_k - ref_u_m[k]))
            u_denom = max(float(np.linalg.norm(ref_u_m[k])), disp_denom_floor_m)
            rel_d = du_n / u_denom
            if not math.isfinite(rel_d):
                reasons.append(f"nonfinite_disp_rel_step_{k}")
            else:
                max_disp_rel = max(max_disp_rel, rel_d)  # type: ignore[arg-type]
                if rel_d > disp_rel_tol:
                    reasons.append(f"disp_ref_mismatch_step_{k}:rel={rel_d:.3e},abs={du_n:.3e}")

        if ref_reactions_n is not None:
            dr_n = float(np.linalg.norm(r_k - ref_reactions_n[k]))
            r_denom = max(float(np.linalg.norm(ref_reactions_n[k])), react_denom_floor_n)
            rel_r = dr_n / r_denom
            if not math.isfinite(rel_r):
                reasons.append(f"nonfinite_react_rel_step_{k}")
            else:
                max_react_rel = max(max_react_rel, rel_r)  # type: ignore[arg-type]
                if rel_r > react_rel_tol:
                    reasons.append(f"react_ref_mismatch_step_{k}:rel={rel_r:.3e},abs={dr_n:.3e}")

        if ref_strain_energies_j is not None:
            dw = abs(w_int - float(ref_strain_energies_j[k]))
            w_denom = max(abs(float(ref_strain_energies_j[k])), energy_denom_floor_j)
            rel_w = dw / w_denom
            if not math.isfinite(rel_w):
                reasons.append(f"nonfinite_strain_energy_rel_step_{k}")
            else:
                max_strain_e_rel = max(max_strain_e_rel, rel_w)  # type: ignore[arg-type]
                if rel_w > energy_rel_tol:
                    reasons.append(f"strain_energy_ref_mismatch_step_{k}:rel={rel_w:.3e},abs={dw:.3e}")

        if ref_total_energies_j is not None:
            pi_k = w_int - float(np.sum(f_ext * u_k))
            dpi = abs(pi_k - float(ref_total_energies_j[k]))
            pi_denom = max(abs(float(ref_total_energies_j[k])), energy_denom_floor_j)
            rel_pi = dpi / pi_denom
            if not math.isfinite(rel_pi):
                reasons.append(f"nonfinite_total_energy_rel_step_{k}")
            else:
                max_total_e_rel = max(max_total_e_rel, rel_pi)  # type: ignore[arg-type]
                if rel_pi > energy_rel_tol:
                    reasons.append(f"total_energy_ref_mismatch_step_{k}:rel={rel_pi:.3e},abs={dpi:.3e}")

    passed = len(reasons) == 0
    return CheckResult(
        passed=passed,
        reasons=reasons[:20],
        max_res_abs_n=max_res_abs,
        max_res_rel=max_res_rel,
        max_bc_err_m=max_bc,
        min_j_overall=min_j_all if math.isfinite(min_j_all) else float("nan"),
        max_balance_err_n=max_bal,
        max_moment_err_nm=max_mom,
        max_disp_rel_vs_ref=max_disp_rel,
        max_react_rel_vs_ref=max_react_rel,
        max_strain_energy_rel_vs_ref=max_strain_e_rel,
        max_total_energy_rel_vs_ref=max_total_e_rel,
    )
