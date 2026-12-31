"""V1 independent physics-verification layer for 3D linear elastic mesh dynamics.

Design principles:
- Strictly NO access to future reference/ground-truth states in VerificationContext.
- Raw submitted state checked BEFORE any clamping or masking.
- Non-finite values represented safely in strict RFC 8259 JSON output.
- Real cost (elapsed_ms) reported honestly for full and sampled residual checks.
- Exact discrete semi-implicit Euler work-energy balance identity documented and verified.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from .fem import AssembledFEM, assemble_fem_system
from .schema import CaseData, compute_tetra_volumes


class RuleStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_RUN = "NOT_RUN"
    ERROR = "ERROR"


def _json_safe_float(val: Optional[float]) -> Any:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f):
        return {"__nonfinite__": "nan"}
    if math.isinf(f):
        return {"__nonfinite__": "+inf" if f > 0 else "-inf"}
    return f


def _select_sampled_dofs(free_dofs: np.ndarray, coverage: float) -> np.ndarray:
    """Deterministic, truth-independent, evenly spaced subset of eligible free DOFs."""
    if not (0.0 < coverage <= 1.0):
        raise ValueError(f"coverage must be in (0, 1], got {coverage}.")
    n = int(free_dofs.size)
    k = max(1, int(math.ceil(n * coverage)))
    if k >= n:
        return free_dofs.copy()
    idx = np.linspace(0, n - 1, num=k, dtype=np.int64)
    return free_dofs[idx]


@dataclass
class VerificationContext:
    """Static geometry/material/BC context for step verification (NO future truth)."""

    rest_positions: np.ndarray         # (N, 3) [m]
    tetra_cells: np.ndarray            # (E_tet, 4)
    fixed_mask: np.ndarray             # (N,) bool
    node_mass_kg: np.ndarray           # (N,) [kg]
    stiffness_k: sparse.csr_matrix     # (3N, 3N) [N/m]
    dof_mass_kg: np.ndarray            # (3N,) [kg]
    free_dofs: np.ndarray
    fixed_dofs: np.ndarray
    rest_tet_volumes_m3: np.ndarray    # (E_tet,) [m^3]
    material: Dict[str, float]
    mesh_dims: Tuple[int, int, int]
    dt_s: float
    assembly_ms: float
    force_norm_floor_n: float = 1.0e-6
    energy_norm_floor_j: float = 1.0e-9
    hard_residual_rel_tol: float = 1.0e-8
    hard_energy_rel_tol: float = 1.0e-7
    hard_bc_tol: float = 1.0e-12
    hard_kinematic_v_tol_m_s: float = 1.0e-8
    hard_kinematic_u_tol_m: float = 1.0e-10
    min_tet_volume_ratio: float = 0.5
    max_tet_volume_ratio: float = 1.5
    sampled_dof_subsets: Dict[str, np.ndarray] = field(default_factory=dict)
    id_param_bounds: Optional[Dict[str, Any]] = None
    _k_ff: Optional[sparse.csr_matrix] = field(default=None, repr=False)
    _sampled_k_rows: Dict[str, sparse.csr_matrix] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.force_norm_floor_n <= 0.0 or not math.isfinite(self.force_norm_floor_n):
            raise ValueError(f"force_norm_floor_n must be finite and > 0, got {self.force_norm_floor_n}.")
        if self.energy_norm_floor_j <= 0.0 or not math.isfinite(self.energy_norm_floor_j):
            raise ValueError(f"energy_norm_floor_j must be finite and > 0, got {self.energy_norm_floor_j}.")
        self._k_ff = self.stiffness_k[self.free_dofs, :][:, self.free_dofs].tocsr()
        for key, dofs in self.sampled_dof_subsets.items():
            # Full columns needed to multiply with full u vector (clamped u=0 included)
            self._sampled_k_rows[key] = self.stiffness_k[dofs, :].tocsr()

    @classmethod
    def from_mesh_and_material(
        cls,
        rest_positions: np.ndarray,
        tetra_cells: np.ndarray,
        fixed_mask: np.ndarray,
        material: Dict[str, float],
        mesh_dims: Tuple[int, int, int],
        dt_s: float,
        verify_cfg: Optional[Dict[str, Any]] = None,
        id_param_bounds: Optional[Dict[str, Any]] = None,
        preassembled: Optional[AssembledFEM] = None,
    ) -> "VerificationContext":
        t0 = time.perf_counter()
        if preassembled is None:
            fem_sys = assemble_fem_system(
                rest_positions=rest_positions,
                tetra_cells=tetra_cells,
                fixed_mask=fixed_mask,
                youngs_modulus_pa=float(material["youngs_modulus_pa"]),
                poissons_ratio=float(material["poissons_ratio"]),
                density_kg_m3=float(material["density_kg_m3"]),
                damping_alpha_s_inv=float(material["damping_alpha_s_inv"]),
            )
            asm_ms = (time.perf_counter() - t0) * 1000.0
        else:
            fem_sys = preassembled
            asm_ms = 0.0

        cfg = verify_cfg or {}
        coverages = cfg.get("sampled_coverages", [0.10, 0.25])
        subsets = {
            f"{int(round(cov * 100))}pct": _select_sampled_dofs(fem_sys.free_dofs, float(cov))
            for cov in coverages
        }
        rest_vols = compute_tetra_volumes(rest_positions, tetra_cells)
        if np.any(rest_vols <= 0.0):
            raise ValueError("Rest mesh contains non-positive tetrahedron volume.")

        return cls(
            rest_positions=np.asarray(rest_positions, dtype=np.float64),
            tetra_cells=np.asarray(tetra_cells, dtype=np.int64),
            fixed_mask=np.asarray(fixed_mask, dtype=np.bool_),
            node_mass_kg=fem_sys.node_mass_kg,
            stiffness_k=fem_sys.stiffness_k,
            dof_mass_kg=fem_sys.dof_mass_kg,
            free_dofs=fem_sys.free_dofs,
            fixed_dofs=fem_sys.fixed_dofs,
            rest_tet_volumes_m3=rest_vols,
            material={k: float(v) for k, v in material.items()},
            mesh_dims=(int(mesh_dims[0]), int(mesh_dims[1]), int(mesh_dims[2])),
            dt_s=float(dt_s),
            assembly_ms=float(asm_ms),
            force_norm_floor_n=float(cfg.get("force_norm_floor_n", 1.0e-6)),
            energy_norm_floor_j=float(cfg.get("energy_norm_floor_j", 1.0e-9)),
            hard_residual_rel_tol=float(cfg.get("hard_residual_rel_tol", 1.0e-8)),
            hard_energy_rel_tol=float(cfg.get("hard_energy_rel_tol", 1.0e-7)),
            hard_bc_tol=float(cfg.get("hard_bc_tol", 1.0e-12)),
            hard_kinematic_v_tol_m_s=float(cfg.get("hard_kinematic_v_tol_m_s", 1.0e-8)),
            hard_kinematic_u_tol_m=float(cfg.get("hard_kinematic_u_tol_m", 1.0e-10)),
            min_tet_volume_ratio=float(cfg.get("min_tet_volume_ratio", 0.5)),
            max_tet_volume_ratio=float(cfg.get("max_tet_volume_ratio", 1.5)),
            sampled_dof_subsets=subsets,
            id_param_bounds=id_param_bounds,
        )

    @classmethod
    def from_case_inputs(
        cls,
        case: CaseData,
        verify_cfg: Optional[Dict[str, Any]] = None,
        id_param_bounds: Optional[Dict[str, Any]] = None,
    ) -> "VerificationContext":
        """Build context from ONLY static geometry/material/BC fields of a case (no states read)."""
        md = case.geometry_meta["mesh_dims"]
        dt_s = float(case.times_s[1] - case.times_s[0])
        return cls.from_mesh_and_material(
            rest_positions=case.rest_positions,
            tetra_cells=case.tetra_cells,
            fixed_mask=case.fixed_mask,
            material=case.material,
            mesh_dims=(int(md[0]), int(md[1]), int(md[2])),
            dt_s=dt_s,
            verify_cfg=verify_cfg,
            id_param_bounds=id_param_bounds,
        )


@dataclass
class StateSnapshot:
    """Raw submitted state at step t (before any clamping) plus optional t-1 state."""

    u_m: Optional[np.ndarray]
    v_m_s: Optional[np.ndarray]
    a_m_s2: Optional[np.ndarray]
    f_ext_n: Optional[np.ndarray]
    step: int
    time_s: float
    prev_u_m: Optional[np.ndarray] = None
    prev_v_m_s: Optional[np.ndarray] = None
    prev_a_m_s2: Optional[np.ndarray] = None
    prev_f_ext_n: Optional[np.ndarray] = None


@dataclass
class RuleResult:
    rule_id: str
    status: RuleStatus
    value: Optional[float]
    unit: str
    threshold: Optional[float]
    scope: str
    reason: str
    spatial_witness: Optional[str] = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "status": self.status.value,
            "value": _json_safe_float(self.value),
            "unit": self.unit,
            "threshold": _json_safe_float(self.threshold),
            "scope": self.scope,
            "reason": self.reason,
            "spatial_witness": self.spatial_witness,
            "elapsed_ms": float(self.elapsed_ms),
        }


@dataclass
class VerificationReport:
    step: int
    time_s: float
    overall_status: RuleStatus
    hard_fail: bool
    rules: List[RuleResult]
    signals: Dict[str, Optional[float]]
    total_verify_ms: float

    def rule_map(self) -> Dict[str, RuleResult]:
        return {r.rule_id: r for r in self.rules}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "time_s": float(self.time_s),
            "overall_status": self.overall_status.value,
            "hard_fail": bool(self.hard_fail),
            "total_verify_ms": float(self.total_verify_ms),
            "signals": {k: _json_safe_float(v) for k, v in self.signals.items()},
            "rules": [r.to_dict() for r in self.rules],
        }


def compute_discrete_energy_residual(
    ctx: VerificationContext,
    u_prev: np.ndarray,
    v_prev: np.ndarray,
    a_prev: np.ndarray,
    f_prev: np.ndarray,
    u_curr: np.ndarray,
    v_curr: np.ndarray,
) -> Tuple[float, float]:
    """Exact discrete semi-implicit Euler work-energy identity residual on free DOFs.

    For semi-implicit Euler (v_{n+1} = v_n + dt a_n, u_{n+1} = u_n + dt v_{n+1}):
        R_E = (T_{n+1} - T_n) + (U_{n+1} - U_n)
              + 0.5 * dv^T M dv - 0.5 * du^T K du
              + alpha * dt * v_n^T M v_{n+1} - f_n^T du   == 0
    Returns (abs_residual_j, normalized_residual).
    """
    free = ctx.free_dofs
    m_f = ctx.dof_mass_kg[free]
    k_ff = ctx._k_ff
    alpha = float(ctx.material["damping_alpha_s_inv"])
    dt = ctx.dt_s

    up = u_prev.reshape(-1)[free]
    vp = v_prev.reshape(-1)[free]
    fp = f_prev.reshape(-1)[free]
    uc = u_curr.reshape(-1)[free]
    vc = v_curr.reshape(-1)[free]

    du = uc - up
    dv = vc - vp

    kup = k_ff.dot(up)
    kuc = k_ff.dot(uc)
    kdu = kuc - kup

    t_prev = 0.5 * float(np.dot(vp, m_f * vp))
    t_curr = 0.5 * float(np.dot(vc, m_f * vc))
    u_prev_e = 0.5 * float(np.dot(up, kup))
    u_curr_e = 0.5 * float(np.dot(uc, kuc))

    dv_term = 0.5 * float(np.dot(dv, m_f * dv))
    du_term = 0.5 * float(np.dot(du, kdu))
    damp_term = alpha * dt * float(np.dot(vp, m_f * vc))
    work_ext = float(np.dot(fp, du))

    r_e = (t_curr - t_prev) + (u_curr_e - u_prev_e) + dv_term - du_term + damp_term - work_ext
    scale = t_curr + u_curr_e + abs(work_ext) + abs(damp_term) + ctx.energy_norm_floor_j
    return abs(r_e), abs(r_e) / scale


def verify_state(
    ctx: VerificationContext,
    state: StateSnapshot,
    run_full_residual: bool = True,
    run_sampled_residuals: bool = True,
    run_energy_balance: bool = True,
) -> VerificationReport:
    """Run independent verification rules on a single submitted state snapshot."""
    t_all = time.perf_counter()
    rules: List[RuleResult] = []
    signals: Dict[str, Optional[float]] = {}
    hard_fail = False
    n_nodes = int(ctx.rest_positions.shape[0])
    expected_shape = (n_nodes, 3)

    # 1. Missing / shape / finite check (raw inputs)
    t0 = time.perf_counter()
    missing_fields = [
        name
        for name, arr in (
            ("u_m", state.u_m),
            ("v_m_s", state.v_m_s),
            ("a_m_s2", state.a_m_s2),
            ("f_ext_n", state.f_ext_n),
        )
        if arr is None
    ]
    bad_shape = []
    nonfinite_fields = []
    if not missing_fields:
        for name, arr in (
            ("u_m", state.u_m),
            ("v_m_s", state.v_m_s),
            ("a_m_s2", state.a_m_s2),
            ("f_ext_n", state.f_ext_n),
        ):
            assert arr is not None
            if tuple(arr.shape) != expected_shape:
                bad_shape.append(f"{name}:{tuple(arr.shape)}!={expected_shape}")
            elif not np.all(np.isfinite(arr)):
                nonfinite_fields.append(name)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if missing_fields:
        hard_fail = True
        rules.append(
            RuleResult(
                "shape_and_finite", RuleStatus.ERROR, None, "count", 0.0,
                "raw_submitted_state", f"missing_fields:{','.join(missing_fields)}", None, dt_ms,
            )
        )
        signals["hard_fail"] = 1.0
        return VerificationReport(
            step=state.step, time_s=state.time_s, overall_status=RuleStatus.ERROR,
            hard_fail=True, rules=rules, signals=signals,
            total_verify_ms=(time.perf_counter() - t_all) * 1000.0,
        )
    if bad_shape or nonfinite_fields:
        hard_fail = True
        reason = ";".join(
            ([f"shape:{','.join(bad_shape)}"] if bad_shape else [])
            + ([f"nonfinite:{','.join(nonfinite_fields)}"] if nonfinite_fields else [])
        )
        rules.append(
            RuleResult(
                "shape_and_finite", RuleStatus.FAIL, float(len(bad_shape) + len(nonfinite_fields)),
                "count", 0.0, "raw_submitted_state", reason, None, dt_ms,
            )
        )
        signals["hard_fail"] = 1.0
        return VerificationReport(
            step=state.step, time_s=state.time_s, overall_status=RuleStatus.FAIL,
            hard_fail=True, rules=rules, signals=signals,
            total_verify_ms=(time.perf_counter() - t_all) * 1000.0,
        )

    assert state.u_m is not None and state.v_m_s is not None and state.a_m_s2 is not None and state.f_ext_n is not None
    u = np.asarray(state.u_m, dtype=np.float64)
    v = np.asarray(state.v_m_s, dtype=np.float64)
    a = np.asarray(state.a_m_s2, dtype=np.float64)
    f_ext = np.asarray(state.f_ext_n, dtype=np.float64)
    rules.append(
        RuleResult("shape_and_finite", RuleStatus.PASS, 0.0, "count", 0.0, "raw_submitted_state", "ok", None, dt_ms)
    )

    # 2. Fixed Dirichlet BC violation (raw submitted state, before clamping)
    t0 = time.perf_counter()
    fixed_idx = np.flatnonzero(ctx.fixed_mask)
    if fixed_idx.size == 0:
        signals["bc_violation_max"] = None
        rules.append(
            RuleResult(
                "fixed_bc_violation", RuleStatus.NOT_RUN, None, "mixed_SI_max_abs", ctx.hard_bc_tol,
                "clamped_nodes_raw_pre_mask", "no_fixed_nodes", None, (time.perf_counter() - t0) * 1000.0,
            )
        )
    else:
        bc_u = np.max(np.abs(u[fixed_idx]), axis=1)
        bc_v = np.max(np.abs(v[fixed_idx]), axis=1)
        bc_a = np.max(np.abs(a[fixed_idx]), axis=1)
        bc_max_each = np.maximum(np.maximum(bc_u, bc_v), bc_a)
        worst_pos = int(np.argmax(bc_max_each))
        bc_max = float(bc_max_each[worst_pos])
        bc_pass = bc_max <= ctx.hard_bc_tol
        if not bc_pass:
            hard_fail = True
        signals["bc_violation_max"] = bc_max
        rules.append(
            RuleResult(
                "fixed_bc_violation",
                RuleStatus.PASS if bc_pass else RuleStatus.FAIL,
                bc_max, "mixed_SI_max_abs", ctx.hard_bc_tol,
                "clamped_nodes_raw_pre_mask",
                "ok" if bc_pass else "nonzero_state_on_clamped_node",
                f"node:{int(fixed_idx[worst_pos])}",
                (time.perf_counter() - t0) * 1000.0,
            )
        )

    # 3. Signed deformed/rest tetrahedron volume ratio (Jacobian determinant ratio)
    t0 = time.perf_counter()
    deformed_pos = ctx.rest_positions + u
    def_vols = compute_tetra_volumes(deformed_pos, ctx.tetra_cells)
    j_ratios = def_vols / ctx.rest_tet_volumes_m3
    min_tet = int(np.argmin(j_ratios))
    max_tet = int(np.argmax(j_ratios))
    j_min = float(j_ratios[min_tet])
    j_max = float(j_ratios[max_tet])
    j_distort = float(max(abs(j_min - 1.0), abs(j_max - 1.0)))
    j_inverted = j_min <= 0.0
    j_pass = (j_min >= ctx.min_tet_volume_ratio) and (j_max <= ctx.max_tet_volume_ratio)
    if not j_pass:
        hard_fail = True
    signals["tet_vol_ratio_min"] = j_min
    signals["tet_vol_ratio_max"] = j_max
    signals["tet_vol_distortion_max"] = j_distort
    rules.append(
        RuleResult(
            "tet_volume_ratio",
            RuleStatus.PASS if j_pass else RuleStatus.FAIL,
            j_min if abs(j_min - 1.0) >= abs(j_max - 1.0) else j_max,
            "ratio_Vdef_over_Vrest",
            ctx.min_tet_volume_ratio,
            "all_tetra_elements",
            "ok" if j_pass else ("inverted_or_degenerate_tet" if j_inverted else "severe_volume_distortion"),
            f"tet:{min_tet if abs(j_min - 1.0) >= abs(j_max - 1.0) else max_tet}",
            (time.perf_counter() - t0) * 1000.0,
        )
    )

    # 4. Kinematic update consistency (explicitly notes tautology for same integrator)
    t0 = time.perf_counter()
    prev_supplied = any(x is not None for x in (state.prev_u_m, state.prev_v_m_s, state.prev_a_m_s2))
    has_prev_all = all(x is not None for x in (state.prev_u_m, state.prev_v_m_s, state.prev_a_m_s2))
    if prev_supplied and not has_prev_all:
        hard_fail = True
        has_prev = False
        signals["kinematic_v_err_max"] = None
        signals["kinematic_u_err_max"] = None
        rules.append(
            RuleResult(
                "kinematic_update_consistency", RuleStatus.ERROR, None, "m/s|m",
                ctx.hard_kinematic_v_tol_m_s, "free_nodes",
                "incomplete_previous_step_fields", None, (time.perf_counter() - t0) * 1000.0,
            )
        )
    elif has_prev_all and (
        tuple(state.prev_u_m.shape) != expected_shape  # type: ignore[union-attr]
        or tuple(state.prev_v_m_s.shape) != expected_shape  # type: ignore[union-attr]
        or tuple(state.prev_a_m_s2.shape) != expected_shape  # type: ignore[union-attr]
        or not np.all(np.isfinite(state.prev_u_m))  # type: ignore[arg-type]
        or not np.all(np.isfinite(state.prev_v_m_s))  # type: ignore[arg-type]
        or not np.all(np.isfinite(state.prev_a_m_s2))  # type: ignore[arg-type]
    ):
        hard_fail = True
        has_prev = False
        signals["kinematic_v_err_max"] = None
        signals["kinematic_u_err_max"] = None
        rules.append(
            RuleResult(
                "kinematic_update_consistency", RuleStatus.FAIL, None, "m/s|m",
                ctx.hard_kinematic_v_tol_m_s, "free_nodes",
                "invalid_shape_or_nonfinite_previous_step", None, (time.perf_counter() - t0) * 1000.0,
            )
        )
    elif not has_prev_all:
        has_prev = False
        signals["kinematic_v_err_max"] = None
        signals["kinematic_u_err_max"] = None
        rules.append(
            RuleResult(
                "kinematic_update_consistency", RuleStatus.NOT_RUN, None, "m/s|m",
                ctx.hard_kinematic_v_tol_m_s, "free_nodes",
                "no_previous_step_provided", None, (time.perf_counter() - t0) * 1000.0,
            )
        )
    else:
        has_prev = True
        pu = np.asarray(state.prev_u_m, dtype=np.float64)
        pv = np.asarray(state.prev_v_m_s, dtype=np.float64)
        pa = np.asarray(state.prev_a_m_s2, dtype=np.float64)
        free_n = ~ctx.fixed_mask
        v_err = np.abs(v[free_n] - (pv[free_n] + ctx.dt_s * pa[free_n]))
        u_err = np.abs(u[free_n] - (pu[free_n] + ctx.dt_s * v[free_n]))
        v_max = float(np.max(v_err))
        u_max = float(np.max(u_err))
        k_pass = (v_max <= ctx.hard_kinematic_v_tol_m_s) and (u_max <= ctx.hard_kinematic_u_tol_m)
        if not k_pass:
            hard_fail = True
        signals["kinematic_v_err_max"] = v_max
        signals["kinematic_u_err_max"] = u_max
        rules.append(
            RuleResult(
                "kinematic_update_consistency",
                RuleStatus.PASS if k_pass else RuleStatus.FAIL,
                max(v_max, u_max), "m/s_or_m", ctx.hard_kinematic_v_tol_m_s,
                "free_nodes_tautological_for_same_euler_integrator",
                "ok_tautological_if_same_integrator" if k_pass else "discrete_euler_mismatch",
                None,
                (time.perf_counter() - t0) * 1000.0,
            )
        )

    # 5. Full free-DOF dynamic equation-of-motion residual: r_f = M a + alpha M v + K u - f
    u_vec = u.reshape(-1)
    v_vec = v.reshape(-1)
    a_vec = a.reshape(-1)
    f_vec = f_ext.reshape(-1)
    alpha = float(ctx.material["damping_alpha_s_inv"])

    if run_full_residual:
        t0 = time.perf_counter()
        free = ctx.free_dofs
        m_f = ctx.dof_mass_kg[free]
        f_inert = m_f * a_vec[free]
        f_damp = alpha * m_f * v_vec[free]
        f_int = ctx._k_ff.dot(u_vec[free]) if ctx._k_ff is not None else ctx.stiffness_k.dot(u_vec)[free]
        f_ap = f_vec[free]
        r_f = f_inert + f_damp + f_int - f_ap

        r_norm = float(np.linalg.norm(r_f))
        scale = float(
            np.linalg.norm(f_inert)
            + np.linalg.norm(f_damp)
            + np.linalg.norm(f_int)
            + np.linalg.norm(f_ap)
            + ctx.force_norm_floor_n
        )
        r_rel = r_norm / scale
        worst_local = int(np.argmax(np.abs(r_f)))
        worst_dof = int(free[worst_local])
        r_pass = r_rel <= ctx.hard_residual_rel_tol
        signals["eom_res_newton"] = r_norm
        signals["eom_res_rel"] = r_rel
        rules.append(
            RuleResult(
                "eom_free_dof_residual",
                RuleStatus.PASS if r_pass else RuleStatus.FAIL,
                r_rel, "unitless_rel_force", ctx.hard_residual_rel_tol,
                "all_free_dofs_exact_assembled_K",
                f"norm_N={r_norm:.3e};scale_N={scale:.3e};" + ("ok" if r_pass else "exceeds_hard_eom_tol"),
                f"node:{worst_dof // 3},comp:{'xyz'[worst_dof % 3]}",
                (time.perf_counter() - t0) * 1000.0,
            )
        )
    else:
        signals["eom_res_newton"] = None
        signals["eom_res_rel"] = None
        rules.append(
            RuleResult(
                "eom_free_dof_residual", RuleStatus.NOT_RUN, None, "unitless_rel_force",
                ctx.hard_residual_rel_tol, "all_free_dofs", "skipped_by_flag", None, 0.0,
            )
        )

    # 6. Optional sampled-row approximate free-DOF residuals (truth-independent subset)
    if run_sampled_residuals:
        for label, dofs in ctx.sampled_dof_subsets.items():
            t0 = time.perf_counter()
            k_sub = ctx._sampled_k_rows[label]
            m_s = ctx.dof_mass_kg[dofs]
            fi = m_s * a_vec[dofs]
            fd = alpha * m_s * v_vec[dofs]
            fk = k_sub.dot(u_vec)
            fa = f_vec[dofs]
            rs = fi + fd + fk - fa
            rs_norm = float(np.linalg.norm(rs))
            ss = float(
                np.linalg.norm(fi) + np.linalg.norm(fd) + np.linalg.norm(fk) + np.linalg.norm(fa)
                + ctx.force_norm_floor_n
            )
            rs_rel = rs_norm / ss
            signals[f"eom_sampled_{label}_rel"] = rs_rel
            rules.append(
                RuleResult(
                    f"eom_sampled_{label}",
                    RuleStatus.PASS if rs_rel <= ctx.hard_residual_rel_tol else RuleStatus.FAIL,
                    rs_rel, "unitless_rel_force", ctx.hard_residual_rel_tol,
                    f"approximate_sampled_free_dofs_{label}_can_miss_local_errors",
                    f"n_dofs={int(dofs.size)};norm_N={rs_norm:.3e}",
                    None,
                    (time.perf_counter() - t0) * 1000.0,
                )
            )

    # 7. Exact discrete semi-implicit Euler work-energy balance
    if run_energy_balance and has_prev and state.prev_f_ext_n is not None and np.all(np.isfinite(state.prev_f_ext_n)):
        t0 = time.perf_counter()
        abs_re, rel_re = compute_discrete_energy_residual(
            ctx,
            np.asarray(state.prev_u_m, dtype=np.float64),
            np.asarray(state.prev_v_m_s, dtype=np.float64),
            np.asarray(state.prev_a_m_s2, dtype=np.float64),
            np.asarray(state.prev_f_ext_n, dtype=np.float64),
            u,
            v,
        )
        e_pass = rel_re <= ctx.hard_energy_rel_tol
        signals["energy_res_j"] = abs_re
        signals["energy_res_rel"] = rel_re
        rules.append(
            RuleResult(
                "energy_work_balance",
                RuleStatus.PASS if e_pass else RuleStatus.FAIL,
                rel_re, "unitless_rel_energy", ctx.hard_energy_rel_tol,
                "free_dofs_exact_semi_implicit_discrete_identity",
                f"abs_J={abs_re:.3e};" + ("ok" if e_pass else "exceeds_discrete_energy_tol"),
                None,
                (time.perf_counter() - t0) * 1000.0,
            )
        )
    else:
        signals["energy_res_j"] = None
        signals["energy_res_rel"] = None
        rules.append(
            RuleResult(
                "energy_work_balance", RuleStatus.NOT_RUN, None, "unitless_rel_energy",
                ctx.hard_energy_rel_tol, "free_dofs",
                "skipped_or_no_prev_state", None, 0.0,
            )
        )

    # 8. Input-side OOD tag (purely observable mesh/material/load vs v0.1 ID bounds)
    if ctx.id_param_bounds is not None:
        t0 = time.perf_counter()
        b = ctx.id_param_bounds
        e_lo, e_hi = b["youngs_modulus_range_pa"]
        f_lo, f_hi = b["peak_force_range_n"]
        discs = [tuple(x) for x in b["discretizations"]]
        e_val = float(ctx.material["youngs_modulus_pa"])
        f_tot = float(np.linalg.norm(f_ext.sum(axis=0)))
        ood_reasons: List[str] = []
        if ctx.mesh_dims not in discs:
            ood_reasons.append("mesh")
        if not (e_lo <= e_val <= e_hi):
            ood_reasons.append("material_E")
        if f_tot > f_hi * 1.001:
            ood_reasons.append("load_exceeds_id_peak")
        ood_flag = 1.0 if ood_reasons else 0.0
        signals["input_ood_flag"] = ood_flag
        signals["input_ood_count"] = float(len(ood_reasons))
        rules.append(
            RuleResult(
                "input_ood_tag",
                RuleStatus.PASS if ood_flag == 0.0 else RuleStatus.FAIL,
                ood_flag, "binary_flag", 0.0,
                "observable_inputs_vs_v01_train_bounds",
                "in_range" if not ood_reasons else f"ood:{','.join(ood_reasons)}",
                None,
                (time.perf_counter() - t0) * 1000.0,
            )
        )
    else:
        signals["input_ood_flag"] = 0.0
        signals["input_ood_count"] = 0.0

    # Overall status: FAIL if hard_fail or any hard/EOM/energy rule failed
    any_fail = hard_fail or any(
        r.status == RuleStatus.FAIL and r.rule_id not in ("input_ood_tag",)
        for r in rules
    )
    signals["hard_fail"] = 1.0 if hard_fail else 0.0
    overall = RuleStatus.FAIL if any_fail else RuleStatus.PASS
    return VerificationReport(
        step=int(state.step),
        time_s=float(state.time_s),
        overall_status=overall,
        hard_fail=hard_fail,
        rules=rules,
        signals=signals,
        total_verify_ms=(time.perf_counter() - t_all) * 1000.0,
    )
