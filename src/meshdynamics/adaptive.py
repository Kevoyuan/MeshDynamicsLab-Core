"""V3 cost-aware adaptive integration policies with strict zero-oracle execution.

Key integrity guarantees:
- NO future ground-truth displacement/velocity/acceleration is ever accessed.
- Local FEM corrections run actual numerical assembly + semi-implicit Euler steps
  from the current estimated state (labeled LOCAL_CORRECTED, never ground truth).
- Rollback/replay restores the last FEM-produced trusted checkpoint and replays
  every affected step using real FEM, counting every replayed & wasted step.
- Exact CPU wall-clock timings decomposed into assembly, integration, verify, and GNN.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .features import FeatureNormalizer, case_material_vec
from .fem import AssembledFEM, assemble_fem_system
from .risk import MultiEvidenceScaler, _safe_log10
from .schema import CaseData
from .train import predict_acceleration_step
from .verify import StateSnapshot, VerificationContext, verify_state


def _fem_single_step(
    fem_sys: AssembledFEM,
    u_curr: np.ndarray,
    v_curr: np.ndarray,
    f_ext_curr: np.ndarray,
    dt_s: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance ONE real semi-implicit Euler step using assembled sparse K and lumped M."""
    n_nodes = fem_sys.node_mass_kg.shape[0]
    free = fem_sys.free_dofs
    fixed = fem_sys.fixed_dofs
    alpha = fem_sys.damping_alpha_s_inv

    u = u_curr.reshape(-1).astype(np.float64, copy=True)
    v = v_curr.reshape(-1).astype(np.float64, copy=True)
    u[fixed] = 0.0
    v[fixed] = 0.0
    f_ext = f_ext_curr.reshape(-1)
    f_int = fem_sys.stiffness_k.dot(u)

    a = np.zeros_like(u)
    a[free] = (f_ext[free] - f_int[free]) / fem_sys.dof_mass_kg[free] - alpha * v[free]
    a[fixed] = 0.0
    v_next = np.zeros_like(v)
    v_next[free] = v[free] + dt_s * a[free]
    u_next = np.zeros_like(u)
    u_next[free] = u[free] + dt_s * v_next[free]
    return a.reshape(n_nodes, 3), v_next.reshape(n_nodes, 3), u_next.reshape(n_nodes, 3)


def run_policy_on_case(
    policy_name: str,
    model: nn.Module,
    normalizer: FeatureNormalizer,
    case: CaseData,
    cfg: Dict[str, Any],
    policy_lock: Dict[str, Any],
    preassembled: Optional[AssembledFEM] = None,
    record_trace: bool = False,
) -> Dict[str, Any]:
    """Execute one rollout policy using ONLY (u_0, v_0), static mesh/material, and external_forces_n.

    NEVER accesses case.displacement_m[1:], case.velocity_m_s[1:], or case.acceleration_m_s2[:].
    """
    t_total_start = time.perf_counter()
    steps = int(cfg["simulation"]["num_steps"])
    dt_s = float(case.times_s[1] - case.times_s[0])
    n_nodes = int(case.rest_positions.shape[0])
    fixed_mask = case.fixed_mask
    free_mask = ~fixed_mask

    # Assemble FEM system only if policy requires verification or FEM steps
    needs_fem = policy_name != "frozen_gnn"
    fem_assembly_ms = 0.0
    fem_sys: Optional[AssembledFEM] = None
    ctx: Optional[VerificationContext] = None

    if needs_fem:
        t0 = time.perf_counter()
        if preassembled is None:
            fem_sys = assemble_fem_system(
                rest_positions=case.rest_positions,
                tetra_cells=case.tetra_cells,
                fixed_mask=fixed_mask,
                youngs_modulus_pa=float(case.material["youngs_modulus_pa"]),
                poissons_ratio=float(case.material["poissons_ratio"]),
                density_kg_m3=float(case.material["density_kg_m3"]),
                damping_alpha_s_inv=float(case.material["damping_alpha_s_inv"]),
            )
            fem_assembly_ms = (time.perf_counter() - t0) * 1000.0
        else:
            fem_sys = preassembled
            fem_assembly_ms = 0.0

        md = case.geometry_meta["mesh_dims"]
        ctx = VerificationContext.from_mesh_and_material(
            rest_positions=case.rest_positions,
            tetra_cells=case.tetra_cells,
            fixed_mask=fixed_mask,
            material=case.material,
            mesh_dims=(int(md[0]), int(md[1]), int(md[2])),
            dt_s=dt_s,
            verify_cfg=cfg["verification"],
            id_param_bounds=cfg["id_ranges"],
            preassembled=fem_sys,
        )

    # Static torch inputs for GNN (only if needed)
    rest_t = torch.from_numpy(case.rest_positions.astype(np.float32))
    eidx_t = torch.from_numpy(case.edge_index.astype(np.int64))
    fixed_t = torch.from_numpy(fixed_mask.astype(np.bool_))
    mass_t = torch.from_numpy(case.node_mass_kg.astype(np.float32))
    mat_t = torch.from_numpy(case_material_vec(case))
    forces_t = torch.from_numpy(case.external_forces_n.astype(np.float32))

    # Policy configuration from frozen lock
    ema_alpha = float(policy_lock["ema_alpha"])
    scaler = MultiEvidenceScaler.from_dict(policy_lock["multi_evidence_scaler"])
    dets = policy_lock["detectors"]

    periodic_k: Optional[int] = None
    if policy_name.startswith("periodic_fem_"):
        periodic_k = int(policy_name.split("_")[-1])

    # State buffers (initialized strictly from t=0 initial state!)
    disp = np.zeros((steps, n_nodes, 3), dtype=np.float64)
    vel = np.zeros((steps, n_nodes, 3), dtype=np.float64)
    acc = np.zeros((steps, n_nodes, 3), dtype=np.float64)
    u_curr = case.displacement_m[0].astype(np.float64, copy=True)
    v_curr = case.velocity_m_s[0].astype(np.float64, copy=True)
    u_curr[fixed_mask] = 0.0
    v_curr[fixed_mask] = 0.0

    # Counters
    gnn_steps = 0
    fem_steps = 0
    fem_replayed_steps = 0
    wasted_gnn_steps = 0
    local_corrected_steps = 0
    rollback_events = 0
    hard_fail_events = 0
    gnn_ms = 0.0
    fem_int_ms = 0.0
    verify_ms = 0.0
    ema_val = 0.0
    last_trusted_ck = 0  # t=0 is initial condition (FEM-trusted starting point)
    ck_u = u_curr.copy()
    ck_v = v_curr.copy()
    labels: List[str] = []
    trace: List[Dict[str, Any]] = []
    aborted = False
    abort_reason: Optional[str] = None

    with torch.no_grad():
        for t in range(steps):
            f_t = case.external_forces_n[t]
            source_label = "GNN"
            triggered = False
            hard_fail_t = False
            score_val: Optional[float] = None

            if policy_name == "full_fem":
                assert fem_sys is not None
                t0 = time.perf_counter()
                a_t, v_next, u_next = _fem_single_step(fem_sys, u_curr, v_curr, f_t, dt_s)
                fem_int_ms += (time.perf_counter() - t0) * 1000.0
                fem_steps += 1
                source_label = "FEM_FULL"
                last_trusted_ck = t + 1
                ck_u = u_next.copy()
                ck_v = v_next.copy()
            elif periodic_k is not None and (t % periodic_k == 0):
                assert fem_sys is not None
                t0 = time.perf_counter()
                a_t, v_next, u_next = _fem_single_step(fem_sys, u_curr, v_curr, f_t, dt_s)
                fem_int_ms += (time.perf_counter() - t0) * 1000.0
                fem_steps += 1
                local_corrected_steps += 1
                source_label = "LOCAL_CORRECTED"
            else:
                # Candidate GNN step
                t0 = time.perf_counter()
                u_t_torch = torch.from_numpy(u_curr.astype(np.float32))
                v_t_torch = torch.from_numpy(v_curr.astype(np.float32))
                _, a_pred_t = predict_acceleration_step(
                    model, normalizer, u_t_torch, v_t_torch, forces_t[t],
                    rest_t, eidx_t, fixed_t, mass_t, mat_t,
                )
                a_t = a_pred_t.numpy().astype(np.float64)
                gnn_ms += (time.perf_counter() - t0) * 1000.0
                gnn_steps += 1

                v_next = np.zeros_like(v_curr)
                v_next[free_mask] = v_curr[free_mask] + dt_s * a_t[free_mask]
                u_next = np.zeros_like(u_curr)
                u_next[free_mask] = u_curr[free_mask] + dt_s * v_next[free_mask]

                # Adaptive risk check if applicable
                if policy_name in (
                    "residual_only_local",
                    "residual_ema_local",
                    "sampled_25_local",
                    "multi_evidence_local",
                    "multi_evidence_rollback",
                ):
                    assert ctx is not None and fem_sys is not None
                    snap = StateSnapshot(
                        u_m=u_curr, v_m_s=v_curr, a_m_s2=a_t, f_ext_n=f_t,
                        step=t, time_s=float(case.times_s[t]),
                        prev_u_m=disp[t - 1] if t > 0 else None,
                        prev_v_m_s=vel[t - 1] if t > 0 else None,
                        prev_a_m_s2=acc[t - 1] if t > 0 else None,
                        prev_f_ext_n=case.external_forces_n[t - 1] if t > 0 else None,
                    )
                    use_full = policy_name != "sampled_25_local"
                    use_sampled = policy_name == "sampled_25_local"
                    use_energy = policy_name in ("multi_evidence_local", "multi_evidence_rollback")
                    rep = verify_state(
                        ctx, snap,
                        run_full_residual=use_full,
                        run_sampled_residuals=use_sampled,
                        run_energy_balance=use_energy,
                    )
                    verify_ms += rep.total_verify_ms
                    hard_fail_t = bool(rep.hard_fail)
                    if hard_fail_t:
                        hard_fail_events += 1
                    sig = rep.signals

                    if policy_name == "residual_only_local":
                        rv = sig.get("eom_res_rel")
                        score_val = float(rv) if (not hard_fail_t and rv is not None and math.isfinite(float(rv))) else 1.0
                        thr = float(dets["residual_only"]["threshold"])
                    elif policy_name == "residual_ema_local":
                        rv = sig.get("eom_res_rel")
                        r_now = float(rv) if (not hard_fail_t and rv is not None and math.isfinite(float(rv))) else 1.0
                        ema_val = r_now if t == 0 else (ema_alpha * r_now + (1.0 - ema_alpha) * ema_val)
                        score_val = ema_val
                        thr = float(dets["residual_ema"]["threshold"])
                    elif policy_name == "sampled_25_local":
                        sv = sig.get("eom_sampled_25pct_rel")
                        score_val = float(sv) if (not hard_fail_t and sv is not None and math.isfinite(float(sv))) else 1.0
                        thr = float(dets["sampled_25_residual"]["threshold"])
                    else:
                        rv = sig.get("eom_res_rel")
                        r_now = float(rv) if (not hard_fail_t and rv is not None and math.isfinite(float(rv))) else 1.0
                        ema_val = r_now if t == 0 else (ema_alpha * r_now + (1.0 - ema_alpha) * ema_val)
                        en_raw = sig.get("energy_res_rel")
                        en_now = float(en_raw) if (en_raw is not None and not hard_fail_t and math.isfinite(float(en_raw))) else 0.0
                        td_raw = sig.get("tet_vol_distortion_max")
                        td_now = float(td_raw) if (td_raw is not None and not hard_fail_t and math.isfinite(float(td_raw))) else 1.0
                        ood_now = float(sig.get("input_ood_flag") or 0.0)
                        rc = {
                            "log_eom_res_rel": _safe_log10(r_now),
                            "log_eom_ema_rel": _safe_log10(ema_val),
                            "log_energy_res_rel": _safe_log10(en_now),
                            "tet_vol_distortion_max": td_now,
                            "input_ood_flag": ood_now,
                        }
                        score_val = scaler.score_step(rc)
                        thr = float(dets["multi_evidence"]["threshold"])

                    triggered = hard_fail_t or (score_val is None) or (not math.isfinite(score_val)) or (score_val >= thr)

                    if triggered:
                        if policy_name == "multi_evidence_rollback":
                            # Roll back to last FEM-trusted checkpoint and replay [last_trusted_ck .. t] coherently
                            rollback_events += 1
                            wasted_gnn_steps += (t - last_trusted_ck + 1)
                            t0 = time.perf_counter()
                            ru = ck_u.copy()
                            rv = ck_v.copy()
                            ru[fixed_mask] = 0.0
                            rv[fixed_mask] = 0.0
                            for r_step in range(last_trusted_ck, t + 1):
                                ra, rv_n, ru_n = _fem_single_step(fem_sys, ru, rv, case.external_forces_n[r_step], dt_s)
                                disp[r_step] = ru
                                vel[r_step] = rv
                                acc[r_step] = ra
                                fem_steps += 1
                                if r_step < t:
                                    fem_replayed_steps += 1
                                    labels[r_step] = "FEM_REPLAYED"
                                    if record_trace and r_step < len(trace):
                                        trace[r_step]["source"] = "FEM_REPLAYED"
                                        trace[r_step]["replayed_from_rollback"] = True
                                ru, rv = ru_n, rv_n
                            fem_int_ms += (time.perf_counter() - t0) * 1000.0
                            a_t = acc[t]
                            u_curr = disp[t]
                            v_curr = vel[t]
                            u_next = ru
                            v_next = rv
                            last_trusted_ck = t + 1
                            ck_u = u_next.copy()
                            ck_v = v_next.copy()
                            ema_val = 0.0  # Clear discarded GNN history after coherent FEM rollback
                            source_label = "FEM_ROLLBACK"
                        else:
                            # Local FEM correction from current estimated state (explicitly NOT ground truth!)
                            wasted_gnn_steps += 1
                            t0 = time.perf_counter()
                            a_t, v_next, u_next = _fem_single_step(fem_sys, u_curr, v_curr, f_t, dt_s)
                            fem_int_ms += (time.perf_counter() - t0) * 1000.0
                            fem_steps += 1
                            local_corrected_steps += 1
                            source_label = "LOCAL_CORRECTED"

            disp[t] = u_curr
            vel[t] = v_curr
            acc[t] = a_t
            labels.append(source_label)

            if not (np.all(np.isfinite(u_curr)) and np.all(np.isfinite(v_curr)) and np.all(np.isfinite(a_t))):
                aborted = True
                abort_reason = f"nonfinite_state_at_step_{t}"
                break

            if record_trace:
                trace.append(
                    {
                        "step": t,
                        "time_s": float(case.times_s[t]),
                        "source": source_label,
                        "triggered": bool(triggered),
                        "hard_fail": bool(hard_fail_t),
                        "score": None if score_val is None else float(score_val),
                    }
                )

            if t + 1 < steps:
                u_curr = u_next
                v_curr = v_next

    total_wall_ms = (time.perf_counter() - t_total_start) * 1000.0
    out: Dict[str, Any] = {
        "policy": policy_name,
        "case_id": case.case_id,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "pred_disp_m": disp,
        "pred_vel_m_s": vel,
        "pred_acc_m_s2": acc,
        "counts": {
            "total_steps": steps,
            "executed_steps": len(labels),
            "gnn_steps": gnn_steps,
            "fem_steps_total": fem_steps,
            "fem_replayed_steps": fem_replayed_steps,
            "wasted_gnn_steps": wasted_gnn_steps,
            "local_corrected_steps": local_corrected_steps,
            "rollback_events": rollback_events,
            "hard_fail_events": hard_fail_events,
        },
        "timings_ms": {
            "total_wall_ms": float(total_wall_ms),
            "fem_assembly_ms": float(fem_assembly_ms),
            "fem_integration_ms": float(fem_int_ms),
            "verify_ms": float(verify_ms),
            "gnn_ms": float(gnn_ms),
        },
        "step_sources": labels,
    }
    if record_trace:
        out["trace"] = trace
    return out


def score_policy_output(
    case: CaseData,
    run_out: Dict[str, Any],
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Offline comparison of completed policy output against reference trajectory."""
    steps = int(run_out["counts"]["total_steps"])
    free = ~case.fixed_mask
    pred_u = run_out["pred_disp_m"]
    ref_u = case.displacement_m[:steps]

    if run_out["aborted"] or not np.all(np.isfinite(pred_u)) or not np.all(np.isfinite(ref_u)) or not np.any(free):
        return {
            "finite": False,
            "disp_vec_rmse_m": None,
            "disp_nrmse": None,
            "final_disp_vec_rmse_m": None,
            "horizon_vec_rmse_m": None,
        }
    diff = pred_u[:, free, :] - ref_u[:, free, :]
    ref_f = ref_u[:, free, :]
    vec_rmse = float(np.sqrt(np.mean(np.sum(diff**2, axis=-1))))
    denom = float(np.sqrt(np.mean(np.sum(ref_f**2, axis=-1))))
    nrmse = float(vec_rmse / denom) if denom > eps else None
    horizon = np.sqrt(np.mean(np.sum(diff**2, axis=-1), axis=1))
    return {
        "finite": True,
        "disp_vec_rmse_m": vec_rmse,
        "disp_nrmse": nrmse,
        "final_disp_vec_rmse_m": float(horizon[-1]),
        "horizon_vec_rmse_m": [float(x) for x in horizon],
    }


def benchmark_cold_vs_warm(
    policy_names: List[str],
    model: nn.Module,
    normalizer: FeatureNormalizer,
    case: CaseData,
    cfg: Dict[str, Any],
    policy_lock: Dict[str, Any],
    warmup: int = 2,
    repeats: int = 5,
) -> Dict[str, Any]:
    """Explicit cold (assembly included) and warm (preassembled) CPU timing benchmark."""
    pre = assemble_fem_system(
        rest_positions=case.rest_positions,
        tetra_cells=case.tetra_cells,
        fixed_mask=case.fixed_mask,
        youngs_modulus_pa=float(case.material["youngs_modulus_pa"]),
        poissons_ratio=float(case.material["poissons_ratio"]),
        density_kg_m3=float(case.material["density_kg_m3"]),
        damping_alpha_s_inv=float(case.material["damping_alpha_s_inv"]),
    )
    res: Dict[str, Any] = {}
    for pname in policy_names:
        for _ in range(max(0, warmup)):
            run_policy_on_case(pname, model, normalizer, case, cfg, policy_lock, preassembled=pre)
        warm_ms = []
        cold_ms = []
        for _ in range(max(1, repeats)):
            w = run_policy_on_case(pname, model, normalizer, case, cfg, policy_lock, preassembled=pre)
            warm_ms.append(w["timings_ms"]["total_wall_ms"])
            c = run_policy_on_case(pname, model, normalizer, case, cfg, policy_lock, preassembled=None)
            cold_ms.append(c["timings_ms"]["total_wall_ms"])
        res[pname] = {
            "case_id": case.case_id,
            "mesh_dims": list(case.geometry_meta["mesh_dims"]),
            "num_nodes": int(case.rest_positions.shape[0]),
            "device": "cpu",
            "num_threads": int(torch.get_num_threads()),
            "warmup_runs": warmup,
            "repeats": repeats,
            "warm_median_total_ms": float(np.median(warm_ms)),
            "cold_median_total_ms": float(np.median(cold_ms)),
        }
    return res
