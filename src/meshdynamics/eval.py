"""Evaluation, diagnostics, baseline comparison, VTU export, and timing benchmarks (M3)."""

from __future__ import annotations

import csv
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .config import ExperimentConfig
from .dataset import load_split_cases
from .features import FeatureNormalizer
from .schema import CaseData
from .train import _case_to_tensors, load_trained_model, predict_acceleration_step, rollout_case_torch

STANDARD_GRAVITY_M_S2 = 9.80665


def compute_field_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    free_mask: np.ndarray,
    nonfinite_threshold: float = 1000.0,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Compute SI vector RMSE, component RMSE, normalized RMSE, and per-step horizon RMSE.

    pred, ref shape: (T, N, 3) on free_mask (N,).
    """
    if pred.shape != ref.shape or pred.ndim != 3 or pred.shape[2] != 3:
        raise ValueError(f"Expected matching (T, N, 3) arrays, got {pred.shape} and {ref.shape}.")

    finite_mask = np.isfinite(pred)
    if not np.all(finite_mask):
        bad_steps = np.flatnonzero(~np.all(finite_mask, axis=(1, 2)))
        return {
            "finite": False,
            "failure_reason": "nonfinite_values",
            "first_bad_step": int(bad_steps[0]) if bad_steps.size else 0,
        }
    if float(np.max(np.abs(pred))) > float(nonfinite_threshold):
        bad_steps = np.flatnonzero(np.max(np.abs(pred), axis=(1, 2)) > float(nonfinite_threshold))
        return {
            "finite": False,
            "failure_reason": f"exceeded_threshold_{nonfinite_threshold}",
            "first_bad_step": int(bad_steps[0]) if bad_steps.size else 0,
        }

    diff = pred[:, free_mask, :] - ref[:, free_mask, :]
    ref_f = ref[:, free_mask, :]

    vec_sq = np.sum(diff**2, axis=-1)              # (T, N_free)
    ref_vec_sq = np.sum(ref_f**2, axis=-1)         # (T, N_free)

    vec_rmse = float(np.sqrt(np.mean(vec_sq)))
    comp_rmse = float(np.sqrt(np.mean(diff**2)))
    denom_rms = float(np.sqrt(np.mean(ref_vec_sq)))
    denom_covered = bool(denom_rms > eps)
    nrmse = float(vec_rmse / denom_rms) if denom_covered else float("nan")

    horizon_vec_rmse = np.sqrt(np.mean(vec_sq, axis=1))   # (T,)
    horizon_denom = np.sqrt(np.mean(ref_vec_sq, axis=1))  # (T,)
    final_vec_rmse = float(horizon_vec_rmse[-1])
    final_nrmse = float(final_vec_rmse / horizon_denom[-1]) if horizon_denom[-1] > eps else float("nan")

    return {
        "finite": True,
        "vec_rmse": vec_rmse,
        "comp_rmse": comp_rmse,
        "denom_vec_rms": denom_rms,
        "denom_covered": denom_covered,
        "nrmse": nrmse,
        "final_vec_rmse": final_vec_rmse,
        "final_nrmse": final_nrmse,
        "horizon_vec_rmse": [float(x) for x in horizon_vec_rmse],
    }


def compute_probe_peak_metrics(
    pred_disp: np.ndarray,
    ref_disp: np.ndarray,
    times_s: np.ndarray,
    probe_node: int,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """Peak vector magnitude amplitude and peak time errors at the selected probe node."""
    p_mag = np.linalg.norm(pred_disp[:, probe_node, :], axis=-1)
    r_mag = np.linalg.norm(ref_disp[:, probe_node, :], axis=-1)
    p_idx = int(np.argmax(p_mag))
    r_idx = int(np.argmax(r_mag))
    p_peak = float(p_mag[p_idx])
    r_peak = float(r_mag[r_idx])
    amp_err = p_peak - r_peak
    rel_amp_err = float(abs(amp_err) / r_peak) if r_peak > eps else float("nan")
    t_err = float(times_s[p_idx] - times_s[r_idx])
    return {
        "probe_node": int(probe_node),
        "ref_peak_m": r_peak,
        "pred_peak_m": p_peak,
        "peak_amp_error_m": float(amp_err),
        "peak_amp_rel_error": rel_amp_err,
        "ref_peak_time_s": float(times_s[r_idx]),
        "pred_peak_time_s": float(times_s[p_idx]),
        "peak_time_error_s": t_err,
    }


def compute_hic_like_integral_demo(
    acc_m_s2: np.ndarray,
    dt_s: float,
    window_s: float = 0.015,
) -> Dict[str, Any]:
    """Pure numerical HIC15-like functional demo on a 1D non-negative acceleration magnitude series.

    WARNING: Strictly a mathematical demonstration of a windowed time-average functional.
    NOT an injury criterion, NOT a safety metric, NOT applicable to beam physics,
    and carries NO pass/fail threshold.
    """
    a = np.asarray(acc_m_s2, dtype=np.float64)
    if a.ndim != 1 or a.size < 2 or dt_s <= 0.0 or window_s <= 0.0:
        raise ValueError("Invalid input for compute_hic_like_integral_demo.")
    if not np.all(np.isfinite(a)):
        return {
            "value": float("nan"),
            "t1_s": float("nan"),
            "t2_s": float("nan"),
            "disclaimer": "mathematical_demo_only_not_injury_or_safety_metric",
        }
    a_g = np.abs(a) / STANDARD_GRAVITY_M_S2
    # Cumulative trapezoidal integral I[k] = integral_0^{k*dt} a_g(t) dt
    cum = np.zeros(a_g.size, dtype=np.float64)
    cum[1:] = np.cumsum(0.5 * (a_g[:-1] + a_g[1:]) * float(dt_s))
    max_span = max(1, int(math.floor(float(window_s) / float(dt_s))))

    best_val = 0.0
    best_i = 0
    best_j = 1
    n = a_g.size
    for i in range(n - 1):
        j_end = min(n, i + max_span + 1)
        for j in range(i + 1, j_end):
            span = (j - i) * float(dt_s)
            avg_g = (cum[j] - cum[i]) / span
            val = span * (avg_g**2.5)
            if val > best_val:
                best_val = float(val)
                best_i = i
                best_j = j

    return {
        "value": best_val,
        "window_s": float(window_s),
        "t1_s": float(best_i * dt_s),
        "t2_s": float(best_j * dt_s),
        "disclaimer": (
            "Mathematical demonstration only (windowed acceleration-magnitude integral). "
            "NOT an injury/safety prediction, NOT applicable to beam physics, NO threshold or pass/fail claim."
        ),
    }


def _rollout_const_vel(case: CaseData, steps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Physically simple zero-acceleration (constant-velocity) kinematic baseline."""
    dt = float(case.times_s[1] - case.times_s[0])
    n_nodes = case.rest_positions.shape[0]
    free = ~case.fixed_mask
    u = case.displacement_m[0].copy()
    v = case.velocity_m_s[0].copy()
    u[~free] = 0.0
    v[~free] = 0.0

    disp = np.zeros((steps, n_nodes, 3), dtype=np.float64)
    vel = np.zeros((steps, n_nodes, 3), dtype=np.float64)
    acc = np.zeros((steps, n_nodes, 3), dtype=np.float64)
    for t in range(steps):
        disp[t] = u
        vel[t] = v
        if t + 1 < steps:
            u = u.copy()
            u[free] = u[free] + dt * v[free]
    return disp, vel, acc


@torch.no_grad()
def _teacher_forced_torch(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    td: Dict[str, torch.Tensor],
    steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-step teacher-forced predictions using ground-truth (u_t, v_t) at each step."""
    free_f = td["free"].to(dtype=torch.float32).unsqueeze(-1)
    dt = td["dt"]
    disp_p: List[torch.Tensor] = [td["disp"][0] * free_f]
    vel_p: List[torch.Tensor] = [td["vel"][0] * free_f]
    acc_p: List[torch.Tensor] = []

    for t in range(steps):
        _, a_hat = predict_acceleration_step(
            model,
            normalizer,
            td["disp"][t],
            td["vel"][t],
            td["forces"][t],
            td["rest"],
            td["edge_index"],
            td["fixed"],
            td["mass"],
            td["mat"],
        )
        acc_p.append(a_hat)
        if t + 1 < steps:
            v_next = (td["vel"][t] + dt * a_hat) * free_f
            u_next = (td["disp"][t] + dt * v_next) * free_f
            vel_p.append(v_next)
            disp_p.append(u_next)

    return (
        torch.stack(disp_p, dim=0).numpy().astype(np.float64),
        torch.stack(vel_p, dim=0).numpy().astype(np.float64),
        torch.stack(acc_p, dim=0).numpy().astype(np.float64),
    )


def evaluate_predictions_on_case(
    case: CaseData,
    pred_disp: np.ndarray,
    pred_vel: np.ndarray,
    pred_acc: np.ndarray,
    steps: int,
    nonfinite_threshold: float = 1000.0,
    include_hic15_demo: bool = True,
) -> Dict[str, Any]:
    """Score one prediction trajectory against ground truth without silently dropping failures."""
    free = ~case.fixed_mask
    ref_d = case.displacement_m[:steps]
    ref_v = case.velocity_m_s[:steps]
    ref_a = case.acceleration_m_s2[:steps]
    times = case.times_s[:steps]

    md = compute_field_metrics(pred_disp, ref_d, free, nonfinite_threshold=nonfinite_threshold)
    mv = compute_field_metrics(pred_vel, ref_v, free, nonfinite_threshold=nonfinite_threshold)
    ma = compute_field_metrics(pred_acc, ref_a, free, nonfinite_threshold=nonfinite_threshold)

    all_finite = bool(md["finite"] and mv["finite"] and ma["finite"])
    entry: Dict[str, Any] = {
        "case_id": case.case_id,
        "split": case.split,
        "mesh_dims": list(case.geometry_meta["mesh_dims"]),
        "num_nodes": int(case.rest_positions.shape[0]),
        "num_steps": int(steps),
        "failed": not all_finite,
        "failure_reason": None,
        "disp": md,
        "vel": mv,
        "acc": ma,
    }
    if all_finite:
        entry["probe_peak"] = compute_probe_peak_metrics(
            pred_disp, ref_d, times, int(case.geometry_meta["probe_node"])
        )
        if include_hic15_demo:
            probe = int(case.geometry_meta["probe_node"])
            dt = float(times[1] - times[0])
            ref_a_mag = np.linalg.norm(ref_a[:, probe, :], axis=-1)
            pred_a_mag = np.linalg.norm(pred_acc[:, probe, :], axis=-1)
            entry["hic_like_demo_ref"] = compute_hic_like_integral_demo(ref_a_mag, dt)
            entry["hic_like_demo_pred"] = compute_hic_like_integral_demo(pred_a_mag, dt)
    else:
        reasons = [
            f"{k}:{m['failure_reason']}@{m['first_bad_step']}"
            for k, m in (("disp", md), ("vel", mv), ("acc", ma))
            if not m["finite"]
        ]
        entry["failure_reason"] = ";".join(reasons)
    return entry


def _aggregate_case_results(case_results: List[Dict[str, Any]], steps: int) -> Dict[str, Any]:
    total = len(case_results)
    finite_cases = [r for r in case_results if not r["failed"]]
    n_finite = len(finite_cases)
    n_failed = total - n_finite

    out: Dict[str, Any] = {
        "total_cases": total,
        "num_finite_cases": n_finite,
        "num_failed_cases": n_failed,
        "failure_rate": float(n_failed / max(total, 1)),
    }
    if n_finite == 0:
        return out

    for field_key in ("disp", "vel", "acc"):
        v_rmses = [r[field_key]["vec_rmse"] for r in finite_cases]
        c_rmses = [r[field_key]["comp_rmse"] for r in finite_cases]
        nrmses = [r[field_key]["nrmse"] for r in finite_cases if math.isfinite(r[field_key]["nrmse"])]
        f_rmses = [r[field_key]["final_vec_rmse"] for r in finite_cases]
        horizons = np.array([r[field_key]["horizon_vec_rmse"] for r in finite_cases], dtype=np.float64)
        denom_cov = sum(1 for r in finite_cases if r[field_key]["denom_covered"])
        out[field_key] = {
            "mean_vec_rmse": float(np.mean(v_rmses)),
            "median_vec_rmse": float(np.median(v_rmses)),
            "max_vec_rmse": float(np.max(v_rmses)),
            "mean_comp_rmse": float(np.mean(c_rmses)),
            "mean_nrmse": float(np.mean(nrmses)) if nrmses else float("nan"),
            "median_nrmse": float(np.median(nrmses)) if nrmses else float("nan"),
            "denom_covered_cases": denom_cov,
            "mean_final_vec_rmse": float(np.mean(f_rmses)),
            "mean_horizon_vec_rmse": [float(x) for x in np.mean(horizons, axis=0)[:steps]],
        }

    amp_errs = [abs(r["probe_peak"]["peak_amp_error_m"]) for r in finite_cases]
    rel_amp_errs = [
        r["probe_peak"]["peak_amp_rel_error"]
        for r in finite_cases
        if math.isfinite(r["probe_peak"]["peak_amp_rel_error"])
    ]
    t_errs = [abs(r["probe_peak"]["peak_time_error_s"]) for r in finite_cases]
    out["probe_peak"] = {
        "mean_abs_peak_amp_error_m": float(np.mean(amp_errs)),
        "mean_rel_peak_amp_error": float(np.mean(rel_amp_errs)) if rel_amp_errs else float("nan"),
        "mean_abs_peak_time_error_s": float(np.mean(t_errs)),
    }
    return out


def export_vtu(
    out_path: Union[str, Path],
    rest_positions: np.ndarray,
    tetra_cells: np.ndarray,
    displacement_m: np.ndarray,
    pred_displacement_m: Optional[np.ndarray] = None,
) -> Path:
    """Write a portable ASCII VTK XML UnstructuredGrid (.vtu) file for tetra mesh inspection.

    Uses standard public VTK cell type 10 (VTK_TETRA) with zero private dependencies.
    """
    n_pts = int(rest_positions.shape[0])
    n_cells = int(tetra_cells.shape[0])
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    vtk = ET.Element("VTKFile", type="UnstructuredGrid", version="0.1", byte_order="LittleEndian")
    ug = ET.SubElement(vtk, "UnstructuredGrid")
    piece = ET.SubElement(ug, "Piece", NumberOfPoints=str(n_pts), NumberOfCells=str(n_cells))

    pts = ET.SubElement(piece, "Points")
    pts_da = ET.SubElement(pts, "DataArray", type="Float64", NumberOfComponents="3", format="ascii")
    pts_da.text = " ".join(f"{val:.8e}" for val in rest_positions.reshape(-1))

    cells = ET.SubElement(piece, "Cells")
    conn_da = ET.SubElement(cells, "DataArray", type="Int32", Name="connectivity", format="ascii")
    conn_da.text = " ".join(str(int(v)) for v in tetra_cells.reshape(-1))

    offs = np.arange(1, n_cells + 1, dtype=np.int32) * 4
    offs_da = ET.SubElement(cells, "DataArray", type="Int32", Name="offsets", format="ascii")
    offs_da.text = " ".join(str(int(v)) for v in offs)

    types_da = ET.SubElement(cells, "DataArray", type="UInt8", Name="types", format="ascii")
    types_da.text = " ".join("10" for _ in range(n_cells))  # VTK_TETRA = 10

    pdata = ET.SubElement(piece, "PointData", Vectors="ref_displacement_m")
    ref_da = ET.SubElement(
        pdata, "DataArray", type="Float64", Name="ref_displacement_m", NumberOfComponents="3", format="ascii"
    )
    ref_da.text = " ".join(f"{val:.8e}" for val in displacement_m.reshape(-1))

    if pred_displacement_m is not None:
        pred_da = ET.SubElement(
            pdata, "DataArray", type="Float64", Name="pred_displacement_m", NumberOfComponents="3", format="ascii"
        )
        pred_da.text = " ".join(f"{val:.8e}" for val in pred_displacement_m.reshape(-1))
        err_mag = np.linalg.norm(pred_displacement_m - displacement_m, axis=-1)
        err_da = ET.SubElement(
            pdata, "DataArray", type="Float64", Name="disp_error_norm_m", NumberOfComponents="1", format="ascii"
        )
        err_da.text = " ".join(f"{val:.8e}" for val in err_mag)

    tree = ET.ElementTree(vtk)
    tree.write(p, encoding="utf-8", xml_declaration=True)
    return p


def _benchmark_rollout_ms(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    td: Dict[str, torch.Tensor],
    steps: int,
    warmup: int,
    repeats: int,
) -> Dict[str, Any]:
    """Explicitly scoped CPU rollout timing (excludes disk I/O & training)."""
    model.eval()
    with torch.no_grad():
        for _ in range(max(0, warmup)):
            rollout_case_torch(model, normalizer, td, steps)
        times_ms: List[float] = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            rollout_case_torch(model, normalizer, td, steps)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "device": "cpu",
        "num_threads": int(torch.get_num_threads()),
        "steps": int(steps),
        "preprocessing_included": False,
        "disk_io_included": False,
        "warmup_runs": int(warmup),
        "timed_repeats": int(repeats),
        "median_rollout_ms": float(np.median(times_ms)),
        "mean_rollout_ms": float(np.mean(times_ms)),
        "note": "Model rollout wall-clock on CPU only; NOT a speedup claim against commercial FEM.",
    }


def evaluate_all(
    cfg: ExperimentConfig,
    dataset_dir: Union[str, Path],
    run_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Evaluate GNN, node MLP, and constant-velocity baseline on val, test (ID), and ood separately."""
    torch.set_num_threads(max(1, int(cfg.num_threads)))
    r_dir = Path(run_dir)
    eval_dir = r_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = eval_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    steps = int(cfg.eval.rollout_steps)
    splits_to_eval = ("val", "test", "ood")
    split_cases = {s: load_split_cases(dataset_dir, s) for s in splits_to_eval}

    models_loaded: Dict[str, Tuple[nn.Module, FeatureNormalizer, Dict[str, Any]]] = {}
    for mname in ("gnn", "node_mlp"):
        mdir = r_dir / mname
        if (mdir / "best_checkpoint.pt").exists():
            models_loaded[mname] = load_trained_model(mdir)

    report: Dict[str, Any] = {
        "experiment_name": cfg.experiment_name,
        "units": dict(cfg.units),
        "rollout_steps": steps,
        "nonfinite_threshold": float(cfg.eval.nonfinite_threshold),
        "metric_definitions": {
            "vec_rmse": "sqrt(mean_{t, free nodes} ||pred - ref||_2^2)",
            "comp_rmse": "sqrt(mean_{t, free nodes, c in {x,y,z}} (pred_c - ref_c)^2)",
            "nrmse": "vec_rmse / sqrt(mean_{t, free nodes} ||ref||_2^2)",
        },
        "models": {},
        "benchmarks": {},
        "caveats": [
            "Synthetic linear small-strain isotropic tetrahedral FEM reference only.",
            "NOT industrial crash validation or physical certification.",
            "ID (test) and OOD metrics are strictly separated; model selection used ONLY val.",
        ],
    }

    csv_rows: List[Dict[str, Any]] = []
    all_model_names = list(models_loaded.keys()) + ["const_vel"]

    for mname in all_model_names:
        model_report: Dict[str, Any] = {
            "checkpoint_selection_split": "none (analytic baseline)" if mname == "const_vel" else str(models_loaded[mname][2]["selection_split"]),
            "rollout": {},
            "teacher_forced": {},
        }
        if mname != "const_vel" and split_cases["test"]:
            m_obj, m_norm, _ = models_loaded[mname]
            td0 = _case_to_tensors(split_cases["test"][0])
            report["benchmarks"][mname] = _benchmark_rollout_ms(
                m_obj,
                m_norm,
                td0,
                steps=steps,
                warmup=cfg.eval.benchmark_warmup,
                repeats=cfg.eval.benchmark_repeats,
            )

        for split_name in splits_to_eval:
            cases = split_cases[split_name]
            if not cases:
                continue
            roll_entries: List[Dict[str, Any]] = []
            tf_entries: List[Dict[str, Any]] = []

            for c in cases:
                if mname == "const_vel":
                    pd, pv, pa = _rollout_const_vel(c, steps)
                    tf_d, tf_v, tf_a = pd, pv, pa
                else:
                    m_obj, m_norm, _ = models_loaded[mname]
                    td = _case_to_tensors(c)
                    with torch.no_grad():
                        ud_t, uv_t, ua_t = rollout_case_torch(m_obj, m_norm, td, steps)
                    pd = ud_t.numpy().astype(np.float64)
                    pv = uv_t.numpy().astype(np.float64)
                    pa = ua_t.numpy().astype(np.float64)
                    tf_d, tf_v, tf_a = _teacher_forced_torch(m_obj, m_norm, td, steps)

                r_entry = evaluate_predictions_on_case(
                    c,
                    pd,
                    pv,
                    pa,
                    steps=steps,
                    nonfinite_threshold=cfg.eval.nonfinite_threshold,
                    include_hic15_demo=cfg.eval.include_hic15_demo,
                )
                roll_entries.append(r_entry)

                if mname != "const_vel":
                    t_entry = evaluate_predictions_on_case(
                        c,
                        tf_d,
                        tf_v,
                        tf_a,
                        steps=steps,
                        nonfinite_threshold=cfg.eval.nonfinite_threshold,
                        include_hic15_demo=False,
                    )
                    tf_entries.append(t_entry)

                # Save compact predictions NPZ for interactive viewer (allow_pickle=False safe)
                np.savez_compressed(
                    pred_dir / f"{mname}__{c.case_id}.npz",
                    pred_disp_m=pd.astype(np.float32),
                    pred_vel_m_s=pv.astype(np.float32),
                    pred_acc_m_s2=pa.astype(np.float32),
                )

                row: Dict[str, Any] = {
                    "model": mname,
                    "split": split_name,
                    "case_id": c.case_id,
                    "mesh_dims": "x".join(str(x) for x in c.geometry_meta["mesh_dims"]),
                    "failed": r_entry["failed"],
                    "disp_vec_rmse_m": r_entry["disp"].get("vec_rmse", float("nan")),
                    "disp_nrmse": r_entry["disp"].get("nrmse", float("nan")),
                    "disp_final_vec_rmse_m": r_entry["disp"].get("final_vec_rmse", float("nan")),
                    "vel_vec_rmse_m_s": r_entry["vel"].get("vec_rmse", float("nan")),
                    "acc_vec_rmse_m_s2": r_entry["acc"].get("vec_rmse", float("nan")),
                    "peak_amp_error_m": r_entry.get("probe_peak", {}).get("peak_amp_error_m", float("nan")),
                    "peak_time_error_s": r_entry.get("probe_peak", {}).get("peak_time_error_s", float("nan")),
                }
                csv_rows.append(row)

            model_report["rollout"][split_name] = {
                "summary": _aggregate_case_results(roll_entries, steps),
                "cases": roll_entries,
            }
            if tf_entries:
                model_report["teacher_forced"][split_name] = {
                    "summary": _aggregate_case_results(tf_entries, steps),
                }

        report["models"][mname] = model_report

    # Export portable VTU snapshots for first test case and first OOD case (GNN)
    if cfg.eval.export_vtu and "gnn" in models_loaded:
        vtu_dir = eval_dir / "vtu"
        vtu_dir.mkdir(parents=True, exist_ok=True)
        for split_name in ("test", "ood"):
            if split_cases[split_name]:
                c = split_cases[split_name][0]
                with np.load(pred_dir / f"gnn__{c.case_id}.npz", allow_pickle=False) as z:
                    p_disp = z["pred_disp_m"].astype(np.float64)
                export_vtu(
                    vtu_dir / f"gnn_{c.case_id}_step{steps-1:03d}.vtu",
                    c.rest_positions,
                    c.tetra_cells,
                    c.displacement_m[steps - 1],
                    pred_displacement_m=p_disp[steps - 1],
                )

    with (eval_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if csv_rows:
        with (eval_dir / "case_metrics.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    return report
