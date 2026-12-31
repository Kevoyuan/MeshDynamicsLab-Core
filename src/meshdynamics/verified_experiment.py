"""End-to-end runner and offline publication-grade plots for Verified Rollout (V0-V4)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .adaptive import benchmark_cold_vs_warm, run_policy_on_case, score_policy_output
from .risk import (
    MultiEvidenceScaler,
    calibrate_and_freeze_policy,
    collect_online_stream,
    evaluate_detectors_on_streams,
    verify_frozen_policy_against_calibration,
)
from .train import load_trained_model
from .verified_protocol import (
    load_group_cases,
    load_verified_config,
    prepare_verified_datasets,
    sha256_file,
    sha256_json,
    verify_frozen_baseline_hashes,
)

ALL_POLICIES = [
    "frozen_gnn",
    "full_fem",
    "periodic_fem_4",
    "periodic_fem_8",
    "periodic_fem_12",
    "periodic_fem_16",
    "residual_only_local",
    "residual_ema_local",
    "sampled_25_local",
    "multi_evidence_local",
    "multi_evidence_rollback",
]


def _make_plots(summary: Dict[str, Any], plots_dir: Path) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    # 1. Risk-Coverage curve on locked final holdout
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    det_res = summary["detection_final"]
    plot_dets = [
        ("residual_only", "Residual-only", "#1f77b4", "-"),
        ("residual_ema", "Residual EMA (0.5)", "#ff7f0e", "--"),
        ("sampled_25_residual", "Sampled 25% residual (approx)", "#2ca02c", ":"),
        ("multi_evidence", "Multi-evidence composite", "#d62728", "-"),
        ("energy_only", "Energy balance only", "#9467bd", "-."),
    ]
    for key, label, color, ls in plot_dets:
        if key not in det_res:
            continue
        curve = det_res[key]["risk_coverage_curve"]
        cov = [p["coverage"] for p in curve]
        risk = [p["unsafe_acceptance_rate"] for p in curve]
        ax.plot(cov, risk, label=f"{label} (AP={det_res[key]['pooled_pr_auc']:.3f})" if det_res[key]["pooled_pr_auc"] is not None else label, color=color, linestyle=ls, linewidth=2.0)
        # Mark frozen operating point
        op = det_res[key]["pooled_stats"]
        ax.scatter([op["coverage"]], [op["unsafe_acceptance_rate"]], color=color, s=45, zorder=5, edgecolor="white", linewidth=0.8)

    ax.axhline(summary["policy_cap_unsafe_acceptance"], color="#555555", linestyle="--", linewidth=1.2, label=f"Calib cap ({summary['policy_cap_unsafe_acceptance']:.2f})")
    ax.set_xlabel("Coverage (fraction of accepted GNN steps)")
    ax.set_ylabel("Unsafe acceptance rate (err > 0.15 mm among accepted)")
    ax.set_title("Risk-Coverage Curve (Locked Final Holdout, 40 cases × 56 steps)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, max(0.35, max((det_res[k]["pooled_stats"]["unsafe_acceptance_rate"] for k in det_res), default=0.2) * 1.25))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    p1 = plots_dir / "risk_coverage.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Error vs horizon (final pooled mean across representative policies)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    hor_data = summary["adaptive_final_horizons"]
    dt_ms = float(summary["dt_s"]) * 1000.0
    t_axis = np.arange(int(summary["num_steps"])) * dt_ms
    for pname, label, color, ls in [
        ("frozen_gnn", "Frozen GNN", "#1f77b4", "-"),
        ("periodic_fem_8", "Periodic FEM (every 8)", "#7f7f7f", "--"),
        ("periodic_fem_4", "Periodic FEM (every 4)", "#2ca02c", ":"),
        ("residual_only_local", "Residual-only adaptive (local)", "#ff7f0e", "-."),
        ("multi_evidence_local", "Multi-evidence adaptive (local)", "#d62728", "-"),
        ("multi_evidence_rollback", "Multi-evidence rollback", "#9467bd", "--"),
    ]:
        if pname in hor_data and hor_data[pname] is not None:
            ax.plot(t_axis, np.array(hor_data[pname]) * 1000.0, label=label, color=color, linestyle=ls, linewidth=2.0)
    ax.axhline(summary["disp_vec_rmse_tol_m"] * 1000.0, color="#333333", linestyle=":", linewidth=1.2, label="Illustrative tol (0.15 mm)")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Mean displacement vector RMSE [mm]")
    ax.set_title("Rollout Error vs Horizon (Locked Final Holdout, 40 cases)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    p2 = plots_dir / "error_vs_horizon.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Error vs Measured Wall-Clock Cost (warm & cold scatter)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4))
    pol_sum = summary["adaptive_final"]
    for pname, info in pol_sum.items():
        err_mm = info["mean_disp_vec_rmse_m"] * 1000.0 if info["mean_disp_vec_rmse_m"] is not None else float("nan")
        wall = info["mean_total_wall_ms"]
        f_steps = info["mean_fem_steps_total"]
        marker = "s" if pname == "full_fem" else ("^" if "periodic" in pname else ("*" if "multi" in pname else "o"))
        ax1.scatter([wall], [err_mm], s=70, marker=marker, label=pname)
        ax2.scatter([f_steps], [err_mm], s=70, marker=marker, label=pname)
    ax1.set_xlabel("Measured mean wall time [ms / case] (cold, 2 CPU threads)")
    ax1.set_ylabel("Mean displacement vector RMSE [mm]")
    ax1.set_title("Error vs Real Wall-Clock Cost")
    ax1.grid(True, alpha=0.3)
    ax2.set_xlabel("Mean FEM steps actually executed (incl. replay)")
    ax2.set_ylabel("Mean displacement vector RMSE [mm]")
    ax2.set_title("Error vs FEM Step Budget")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout()
    p3 = plots_dir / "error_vs_cost.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Intervention timeline (sample representative combined OOD case)
    tl = summary["sample_intervention_traces"]
    if tl:
        fig, ax = plt.subplots(figsize=(8.6, 3.6))
        src_code = {"GNN": 0, "LOCAL_CORRECTED": 1, "FEM_REPLAYED": 2, "FEM_ROLLBACK": 3, "FEM_FULL": 4}
        policy_order = [p for p in ("frozen_gnn", "periodic_fem_8", "residual_only_local", "multi_evidence_local", "multi_evidence_rollback", "full_fem") if p in tl]
        mat = np.array([[src_code.get(s, 0) for s in tl[p]["step_sources"]] for p in policy_order], dtype=np.float64)
        cmap = matplotlib.colors.ListedColormap(["#4c78a8", "#f58518", "#e45756", "#72b7b2", "#54a24b"])
        bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
        norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)
        ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_yticks(range(len(policy_order)))
        ax.set_yticklabels(policy_order, fontsize=8)
        ax.set_xlabel("Time step (0..55, dt = 1.0 ms)")
        ax.set_title(f"Intervention Timeline on {tl[policy_order[0]]['case_id']}")
        cbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, ticks=[0, 1, 2, 3, 4], pad=0.02)
        cbar.ax.set_yticklabels(["GNN", "LOCAL_CORR", "FEM_REPLAY", "FEM_ROLLBACK", "FEM_FULL"], fontsize=7)
        fig.tight_layout()
        p4 = plots_dir / "intervention_timeline.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved.append(p4.name)

    return saved


def run_verified_experiment(
    config_path: Union[str, Path],
    work_dir: Union[str, Path],
    repo_root: Union[str, Path] = ".",
    plots_dir: Union[str, Path, None] = None,
    replay_frozen: bool = False,
) -> Dict[str, Any]:
    """Execute locked V0->V2->V3->V4 pipeline strictly once without tuning on final."""
    root = Path(repo_root)
    out = Path(work_dir)
    cfg = load_verified_config(config_path)
    torch.set_num_threads(max(1, int(cfg["num_threads"])))

    # Ensure V0 dataset & protocol lock exist and verify hashes
    if not (out / "protocol_lock.json").exists():
        protocol_lock = prepare_verified_datasets(config_path, out, repo_root=root)
    else:
        with (out / "protocol_lock.json").open("r", encoding="utf-8") as f:
            protocol_lock = json.load(f)
        if sha256_file(config_path) != protocol_lock["config_sha256"]:
            raise ValueError("Config changed after protocol lock! Refusing to evaluate final holdout.")
        if sha256_file(out / "data" / "manifest.json") != protocol_lock["dataset_manifest_sha256"]:
            raise ValueError("Dataset manifest changed after protocol lock!")
        verify_frozen_baseline_hashes(cfg, root)

    model, norm, _ = load_trained_model(root / cfg["frozen_baseline"]["checkpoint_path"].rsplit("/", 1)[0])

    # V2: Calibrate and FREEZE policy strictly on calibration cases BEFORE loading final_*
    cal_cases, cal_entries = load_group_cases(out / "data", "calibration")
    policy_replay_info: Dict[str, Any]
    if replay_frozen:
        policy_lock, cal_streams, policy_replay_info = verify_frozen_policy_against_calibration(
            model,
            norm,
            cal_cases,
            cal_entries,
            cfg,
            protocol_lock,
            out / "policy_lock.json",
            allow_ap_metadata_diff=True,
        )
    else:
        policy_lock, cal_streams = calibrate_and_freeze_policy(
            model, norm, cal_cases, cal_entries, cfg, protocol_lock, out
        )
        policy_replay_info = {
            "replay_mode": "fresh_or_exact_match",
            "frozen_policy_sha256": policy_lock["policy_sha256"],
            "recomputed_policy_sha256": policy_lock["policy_sha256"],
            "ap_metadata_diffs": [],
        }
    # Re-verify hash immediately after freeze
    frozen_policy_hash = policy_lock["policy_sha256"]
    check_copy = dict(policy_lock)
    check_copy.pop("policy_sha256", None)
    assert sha256_json(check_copy) == frozen_policy_hash

    # NOW load locked final holdout (never used in training, norm, or calibration!)
    final_cases, final_entries = load_group_cases(out / "data", "final")
    scaler = MultiEvidenceScaler.from_dict(policy_lock["multi_evidence_scaler"])
    final_streams = [
        collect_online_stream(model, norm, c, e, cfg, scaler=scaler)
        for c, e in zip(final_cases, final_entries)
    ]

    ew_steps = int(cfg["risk_protocol"]["early_warning_steps"])
    det_cal = evaluate_detectors_on_streams(cal_streams, policy_lock, ew_steps)
    det_final = evaluate_detectors_on_streams(final_streams, policy_lock, ew_steps)

    # Save representative per-step detector stream (JSON) for auditability
    sample_dir = out / "traces"
    sample_dir.mkdir(parents=True, exist_ok=True)
    with (sample_dir / "final_streams_compact.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "note": "Online verifier scores and separate offline error labels for locked final cases.",
                "cases": [
                    {k: v for k, v in rec.items() if k != "raw_components"}
                    for rec in final_streams
                ],
            },
            f,
            indent=2,
        )

    # V3: Run adaptive integration comparison across ALL 40 final cases
    eps = float(cfg["risk_protocol"]["zero_denom_eps"])
    adaptive_summary: Dict[str, Any] = {}
    adaptive_by_group: Dict[str, Dict[str, Any]] = {}
    adaptive_horizons: Dict[str, Any] = {}
    sample_traces: Dict[str, Any] = {}

    # Choose first combined OOD case for intervention timeline visualization
    trace_case_id = next(
        (e["case_id"] for e in final_entries if e["group"] == "final_combined_ood"),
        final_entries[0]["case_id"],
    )

    for pname in ALL_POLICIES:
        case_rows = []
        horizons = []
        for c, e in zip(final_cases, final_entries):
            rec_trace = e["case_id"] == trace_case_id
            run_out = run_policy_on_case(
                pname, model, norm, c, cfg, policy_lock,
                preassembled=None, record_trace=rec_trace,
            )
            sc = score_policy_output(c, run_out, eps=eps)
            if rec_trace:
                sample_traces[pname] = {
                    "case_id": c.case_id,
                    "group": e["group"],
                    "step_sources": run_out["step_sources"],
                    "counts": run_out["counts"],
                    "timings_ms": run_out["timings_ms"],
                    "score": {k: v for k, v in sc.items() if k != "horizon_vec_rmse_m"},
                }
            row = {
                "case_id": c.case_id,
                "group": e["group"],
                "aborted": bool(run_out["aborted"]),
                "finite": bool(sc["finite"]),
                "disp_vec_rmse_m": sc["disp_vec_rmse_m"],
                "disp_nrmse": sc["disp_nrmse"],
                "final_disp_vec_rmse_m": sc["final_disp_vec_rmse_m"],
                **run_out["counts"],
                **run_out["timings_ms"],
            }
            case_rows.append(row)
            if sc["horizon_vec_rmse_m"] is not None:
                horizons.append(sc["horizon_vec_rmse_m"])

        fin_rows = [r for r in case_rows if r["finite"]]
        adaptive_summary[pname] = {
            "total_cases": len(case_rows),
            "finite_cases": len(fin_rows),
            "aborted_cases": sum(1 for r in case_rows if r["aborted"]),
            "mean_disp_vec_rmse_m": float(np.mean([r["disp_vec_rmse_m"] for r in fin_rows])) if fin_rows else None,
            "mean_disp_nrmse": float(np.mean([r["disp_nrmse"] for r in fin_rows if r["disp_nrmse"] is not None])) if fin_rows else None,
            "mean_final_disp_vec_rmse_m": float(np.mean([r["final_disp_vec_rmse_m"] for r in fin_rows])) if fin_rows else None,
            "mean_gnn_steps": float(np.mean([r["gnn_steps"] for r in case_rows])),
            "mean_fem_steps_total": float(np.mean([r["fem_steps_total"] for r in case_rows])),
            "mean_fem_replayed_steps": float(np.mean([r["fem_replayed_steps"] for r in case_rows])),
            "mean_wasted_gnn_steps": float(np.mean([r["wasted_gnn_steps"] for r in case_rows])),
            "mean_rollback_events": float(np.mean([r["rollback_events"] for r in case_rows])),
            "mean_hard_fail_events": float(np.mean([r["hard_fail_events"] for r in case_rows])),
            "mean_total_wall_ms": float(np.mean([r["total_wall_ms"] for r in case_rows])),
            "mean_fem_assembly_ms": float(np.mean([r["fem_assembly_ms"] for r in case_rows])),
            "mean_fem_integration_ms": float(np.mean([r["fem_integration_ms"] for r in case_rows])),
            "mean_verify_ms": float(np.mean([r["verify_ms"] for r in case_rows])),
            "mean_gnn_ms": float(np.mean([r["gnn_ms"] for r in case_rows])),
        }
        adaptive_horizons[pname] = [float(x) for x in np.mean(np.array(horizons), axis=0)] if horizons else None

        # Per-group breakdown
        adaptive_by_group[pname] = {}
        for g in sorted(set(e["group"] for e in final_entries)):
            gr = [r for r in case_rows if r["group"] == g and r["finite"]]
            ga = [r for r in case_rows if r["group"] == g]
            adaptive_by_group[pname][g] = {
                "finite_cases": len(gr),
                "total_cases": len(ga),
                "mean_disp_vec_rmse_m": float(np.mean([r["disp_vec_rmse_m"] for r in gr])) if gr else None,
                "mean_disp_nrmse": float(np.mean([r["disp_nrmse"] for r in gr if r["disp_nrmse"] is not None])) if gr else None,
                "mean_fem_steps_total": float(np.mean([r["fem_steps_total"] for r in ga])),
                "mean_total_wall_ms": float(np.mean([r["total_wall_ms"] for r in ga])),
            }

    # Explicit cold vs warm CPU benchmark on representative ID case (54-node if available)
    bench_case = next(
        (c for c, e in zip(final_cases, final_entries) if e["group"] == "final_id" and e["mesh_dims"] == [5, 2, 2]),
        final_cases[0],
    )
    bench_res = benchmark_cold_vs_warm(
        ["frozen_gnn", "full_fem", "periodic_fem_8", "residual_only_local", "multi_evidence_local", "multi_evidence_rollback", "sampled_25_local"],
        model,
        norm,
        bench_case,
        cfg,
        policy_lock,
        warmup=int(cfg["adaptive_protocol"]["benchmark_warmup"]),
        repeats=int(cfg["adaptive_protocol"]["benchmark_repeats"]),
    )

    summary: Dict[str, Any] = {
        "experiment_name": cfg["experiment_name"],
        "protocol_version": cfg["protocol_version"],
        "protocol_lock_hashes": {
            "config_sha256": protocol_lock["config_sha256"],
            "dataset_manifest_sha256": protocol_lock["dataset_manifest_sha256"],
            "frozen_baseline_hashes": protocol_lock["frozen_baseline_hashes"],
            "policy_sha256": frozen_policy_hash,
        },
        "policy_replay": policy_replay_info,
        "num_steps": int(cfg["simulation"]["num_steps"]),
        "num_state_advances": int(cfg["simulation"]["num_steps"]) - 1,
        "step_count_note": (
            f"{int(cfg['simulation']['num_steps'])} evaluated time states (t=0..{int(cfg['simulation']['num_steps'])-1}) "
            f"= {int(cfg['simulation']['num_steps'])-1} state advances + 1 terminal force/acceleration evaluation."
        ),
        "dt_s": float(cfg["simulation"]["dt_s"]),
        "disp_vec_rmse_tol_m": float(cfg["risk_protocol"]["disp_vec_rmse_tol_m"]),
        "policy_cap_unsafe_acceptance": float(cfg["risk_protocol"]["max_unsafe_acceptance_rate"]),
        "group_counts": protocol_lock["group_counts"],
        "detection_calibration": det_cal,
        "detection_final": det_final,
        "adaptive_final": adaptive_summary,
        "adaptive_final_by_group": adaptive_by_group,
        "adaptive_final_horizons": adaptive_horizons,
        "cold_vs_warm_benchmark": bench_res,
        "sample_intervention_traces": sample_traces,
        "caveats": [
            "Synthetic linear small-strain isotropic CST tetrahedral beams only.",
            "54-node FEM reference is already faster than CPU GNN; expect negative wall-clock speedup.",
            "LOCAL_CORRECTED steps use real numerical FEM from estimated state, NOT ground truth.",
            "No physical certification, no injury/safety claim, no novel hybrid-switching claim.",
        ],
    }

    # Legacy datasets carry sidecar hashes in a separately verified companion.
    # Preserve that companion's provenance in every regenerated report.
    companion_path = out / "sidecar_hashes.json"
    if companion_path.exists():
        companion = json.loads(companion_path.read_text(encoding="utf-8"))
        companion_digest = companion.pop("sidecar_doc_sha256")
        if sha256_json(companion) != companion_digest:
            raise ValueError("Companion digest changed before report emission.")
        if companion["manifest_sha256"] != protocol_lock["dataset_manifest_sha256"]:
            raise ValueError("Companion manifest binding changed before report emission.")
        summary["protocol_lock_hashes"]["sidecar_hashes_doc_sha256"] = companion_digest

    with (out / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (sample_dir / "intervention_sample.json").open("w", encoding="utf-8") as f:
        json.dump(sample_traces, f, indent=2)

    if plots_dir is not None:
        saved_plots = _make_plots(summary, Path(plots_dir))
        summary["saved_plots"] = saved_plots
        with (out / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return summary
