"""Unified command-line interface for MeshDynamics Lab."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

# Heavy / optional imports (config, dataset, eval, train -> torch, streamlit) are resolved
# lazily inside the branches that need them, so the dependency-light `fem` commands and a
# core-only install never import torch.


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="meshdynamics",
        description="Independent educational GNN surrogate framework for 3D elastic mesh dynamics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    from .engineering.cli import add_fem_subparser

    add_fem_subparser(sub)
    from .explainable_hl import add_hl_subparser
    add_hl_subparser(sub)

    p_gen = sub.add_parser("generate", help="Generate synthetic linear CST tetra FEM dataset.")
    p_gen.add_argument("--config", required=True, help="Path to JSON experiment config.")
    p_gen.add_argument("--data-dir", required=True, help="Output directory for dataset.")

    p_tr = sub.add_parser("train", help="Train GNN surrogate and no-neighbor node MLP baseline.")
    p_tr.add_argument("--config", required=True, help="Path to JSON experiment config.")
    p_tr.add_argument("--data-dir", required=True, help="Dataset directory.")
    p_tr.add_argument("--run-dir", required=True, help="Run output directory.")
    p_tr.add_argument("--models", nargs="+", default=["gnn", "node_mlp"], choices=["gnn", "node_mlp"])

    p_ev = sub.add_parser("eval", help="Evaluate rollout, teacher-forced, baselines, and export VTU.")
    p_ev.add_argument("--config", required=True, help="Path to JSON experiment config.")
    p_ev.add_argument("--data-dir", required=True, help="Dataset directory.")
    p_ev.add_argument("--run-dir", required=True, help="Run directory containing trained models.")

    p_all = sub.add_parser("run-all", help="Run generate + train + eval end-to-end.")
    p_all.add_argument("--config", required=True, help="Path to JSON experiment config.")
    p_all.add_argument("--work-dir", required=True, help="Root directory for data/ and run/.")

    p_app = sub.add_parser("app", help="Launch the local Streamlit interactive review app.")
    p_app.add_argument("--work-dir", required=True, help="Root directory containing data/ and run/.")
    p_app.add_argument("--port", type=int, default=8501)

    p_vp = sub.add_parser("verified-prepare", help="Prepare & lock V0 calibration/final datasets.")
    p_vp.add_argument("--config", default="configs/verified_rollout.json")
    p_vp.add_argument("--work-dir", default="artifacts/verified_rollout")

    p_vr = sub.add_parser("verified-run", help="Run locked V2 calibration -> V3 adaptive final experiment.")
    p_vr.add_argument("--config", default="configs/verified_rollout.json")
    p_vr.add_argument("--work-dir", default="artifacts/verified_rollout")
    p_vr.add_argument("--plots-dir", default="docs/assets/verified")
    p_vr.add_argument(
        "--replay-frozen",
        action="store_true",
        help="Replay against existing policy_lock.json; permits only verified calibration_pr_auc metadata diffs.",
    )

    p_np = sub.add_parser("nonlinear-pilot", help="Run v0.3 N0 developer pilot across 3 resolutions.")
    p_np.add_argument("--config", default="configs/nonlinear_v03.json")

    p_nr = sub.add_parser("nonlinear-run", help="Run v0.3 N2/N3/N4 nonlinear surrogate & Newton warm-start suite.")
    p_nr.add_argument("--config", default="configs/nonlinear_v03.json")
    p_nr.add_argument("--work-dir", default="artifacts/nonlinear_v03")
    p_nr.add_argument("--plots-dir", default="docs/assets/nonlinear_v03")

    p_nrep = sub.add_parser("nonlinear-replay", help="Strict frozen replay of v0.3 into a separate output dir.")
    p_nrep.add_argument("--config", default="configs/nonlinear_v03.json")
    p_nrep.add_argument("--work-dir", default="artifacts/nonlinear_v03")
    p_nrep.add_argument("--replay-out-dir", default="artifacts/nonlinear_v03_replay")
    p_nrep.add_argument("--plots-dir", default="docs/assets/nonlinear_v03")

    args = parser.parse_args(argv)

    if args.command == "hl":
        from .explainable_hl import run_hl
        return run_hl(args)

    if args.command == "fem":
        from .engineering.cli import run_fem

        return run_fem(args)

    if args.command == "generate":
        from .config import load_config
        from .dataset import generate_dataset

        cfg = load_config(args.config)
        manifest = generate_dataset(cfg, args.data_dir)
        print(json.dumps({"split_counts": manifest["split_counts"], "generation_time_s": manifest["generation_time_s"]}, indent=2))
        return 0

    if args.command == "train":
        from .config import load_config
        from .train import train_model

        cfg = load_config(args.config)
        out = {}
        for m in args.models:
            s = train_model(m, cfg, args.data_dir, args.run_dir)
            out[m] = {
                "best_epoch": s["best_epoch"],
                "best_val_metric": s["best_val_metric"],
                "train_time_s": s["train_time_s"],
                "num_parameters": s["num_parameters"],
            }
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "eval":
        from .config import load_config
        from .eval import evaluate_all

        cfg = load_config(args.config)
        report = evaluate_all(cfg, args.data_dir, args.run_dir)
        summary = {}
        for mname, mr in report["models"].items():
            summary[mname] = {
                s: mr["rollout"][s]["summary"]["disp"]["mean_vec_rmse"]
                for s in mr["rollout"]
                if "disp" in mr["rollout"][s]["summary"]
            }
        print(json.dumps({"rollout_mean_disp_vec_rmse_m": summary}, indent=2))
        return 0

    if args.command == "run-all":
        from .config import load_config
        from .dataset import generate_dataset
        from .eval import evaluate_all
        from .train import train_model

        cfg = load_config(args.config)
        work = Path(args.work_dir)
        data_dir = work / "data"
        run_dir = work / "run"
        manifest = generate_dataset(cfg, data_dir)
        train_summaries = {}
        for m in ("gnn", "node_mlp"):
            train_summaries[m] = train_model(m, cfg, data_dir, run_dir)
        report = evaluate_all(cfg, data_dir, run_dir)
        print(
            json.dumps(
                {
                    "experiment": cfg.experiment_name,
                    "split_counts": manifest["split_counts"],
                    "generation_time_s": round(manifest["generation_time_s"], 3),
                    "train_time_s": {m: round(s["train_time_s"], 3) for m, s in train_summaries.items()},
                    "best_val_disp_rmse_m": {m: s["best_val_metric"] for m, s in train_summaries.items()},
                    "test_mean_disp_vec_rmse_m": {
                        m: report["models"][m]["rollout"]["test"]["summary"]["disp"]["mean_vec_rmse"]
                        for m in report["models"]
                        if "disp" in report["models"][m]["rollout"]["test"]["summary"]
                    },
                    "ood_mean_disp_vec_rmse_m": {
                        m: report["models"][m]["rollout"]["ood"]["summary"]["disp"]["mean_vec_rmse"]
                        for m in report["models"]
                        if "disp" in report["models"][m]["rollout"]["ood"]["summary"]
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.command == "app":
        app_script = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_script),
            "--server.port",
            str(args.port),
            "--",
            "--work-dir",
            str(args.work_dir),
        ]
        return subprocess.call(cmd)

    if args.command == "verified-prepare":
        from .verified_protocol import prepare_verified_datasets

        lock = prepare_verified_datasets(args.config, args.work_dir, repo_root=".")
        print(json.dumps({
            "calibration_cases": len(lock["calibration_case_ids"]),
            "final_cases": len(lock["final_case_ids"]),
            "dataset_manifest_sha256": lock["dataset_manifest_sha256"],
        }, indent=2))
        return 0

    if args.command == "verified-run":
        from .verified_experiment import run_verified_experiment

        summary = run_verified_experiment(
            args.config,
            args.work_dir,
            repo_root=".",
            plots_dir=args.plots_dir,
            replay_frozen=bool(args.replay_frozen),
        )
        print(json.dumps({
            "policy_sha256": summary["protocol_lock_hashes"]["policy_sha256"],
            "policy_replay_mode": summary.get("policy_replay", {}).get("replay_mode"),
            "saved_plots": summary.get("saved_plots", []),
            "adaptive_final_disp_rmse_m": {k: v["mean_disp_vec_rmse_m"] for k, v in summary["adaptive_final"].items()},
        }, indent=2))
        return 0

    if args.command == "nonlinear-pilot":
        import numpy as np
        from .fem import assemble_fem_system, solve_static_linear
        from .nonlinear_data import load_nonlinear_config
        from .nonlinear_fem import NonlinearMeshCache, build_end_traction_force, solve_load_path

        cfg = load_nonlinear_config(args.config)
        beam = tuple(float(x) for x in cfg["coupon"]["beam_size_m"])
        rows = []
        for g in cfg["grids"]:
            c = NonlinearMeshCache.build_coupon(beam, tuple(int(x) for x in g["mesh_dims"]))
            e_pa = float(cfg["id_ranges"]["youngs_modulus_range_pa"][0])
            nu = 0.30
            f_pk = build_end_traction_force(c.mesh, float(cfg["id_ranges"]["peak_force_range_n"][1]), np.array([0.0, 0.0, -1.0]))
            lin = assemble_fem_system(c.mesh.rest_positions, c.mesh.tetra_cells, c.mesh.fixed_mask, e_pa, nu, 1100.0)
            u_lin = solve_static_linear(lin, f_pk)
            rs = solve_load_path(c, f_pk, e_pa, nu, num_increments=int(cfg["solver"]["num_increments"]), strategy="secant")
            rows.append({
                "grid": g["name"],
                "n_nodes": c.n_nodes,
                "converged": rs["converged"],
                "iters": rs["total_iters"],
                "wall_ms": round(rs["total_wall_ms"], 1),
                "tip_over_L": round(float(np.linalg.norm(rs["u_m"][-1, c.mesh.probe_node]) / beam[0]), 3),
                "nl_vs_lin_l2": round(float(np.linalg.norm(rs["u_m"][-1] - u_lin) / np.linalg.norm(rs["u_m"][-1])), 3),
            })
        print(json.dumps(rows, indent=2))
        return 0

    if args.command in ("nonlinear-run", "nonlinear-replay"):
        from .nonlinear_eval import run_nonlinear_experiment

        summary = run_nonlinear_experiment(
            args.config,
            args.work_dir,
            plots_dir=args.plots_dir,
            replay_frozen=(args.command == "nonlinear-replay"),
            replay_out_dir=getattr(args, "replay_out_dir", None),
        )
        prim = summary["grids"][summary["primary_grid"]]
        print(json.dumps({
            "primary_grid": summary["primary_grid"],
            "total_eval_runtime_s": round(summary["total_eval_runtime_s"], 2),
            "saved_plots": summary.get("saved_plots", []),
            "primary_methods": {
                k: {"err_rel_l2": v["mean_rel_l2"], "iters": v["mean_iters"], "med_ms": round(v["median_wall_ms"], 1) if v["median_wall_ms"] is not None else None}
                for k, v in prim["methods"].items()
            },
        }, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
