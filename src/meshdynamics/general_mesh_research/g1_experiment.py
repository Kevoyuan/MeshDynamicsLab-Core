"""Reproducible G1 experiment runner for paired cold benchmarks, ablations, and 20k/50k probes.

Enforces G0 immutability via canonical lock SHA-256 pinning and delegates all timed evaluations
to the protected cold-subprocess runner using custom_solver_specs (ZERO edits to G0 files).
Writes outputs strictly to ignored artifacts/general_mesh_v05/research/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .checker import check_general_solution_independently, compute_independent_energies_general
from .contract import (
    ExplicitMeshProblem,
    SolverSettings,
    machine_metadata,
    sha256_file,
    validate_explicit_mesh_problem,
)
from .g1_mechanisms import G1_CUSTOM_SOLVER_SPECS
from .geometry import (
    DEFAULT_LOAD_SCHEDULE_12,
    build_stepped_offset_coupon,
    build_tapered_coupon,
)
from .incumbent_v04 import INCUMBENT_NAME
from .profile import compute_general_bottleneck_profile
from .runner import (
    invoke_cold_subprocess,
    run_paired_general_benchmark,
    verify_manifest_integrity,
)

G0_CANONICAL_LOCK_SHA256 = "1b9deaaa6c0bb64da217b22db236bca671766ad27d00505f76e9d51bc85f364d"
G0_LOCK_FILE_SHA256 = "b470d69dbb3652fcf0e4547ed788155280f606e42de6a2b94a9cae4614ffff3a"
G0_MANIFEST_FILE_SHA256 = "18a144958a6cfd729ed178df0c8bd93266dabfe52d735c7365db4747166fd1f2"
G0_BENCHMARK_FILE_SHA256 = "5e05139bb6b68196cbba962d53776900020e5d997ec60783510a0b4f94d8782b"
G0_PROFILE_FILE_SHA256 = "61789eec34d916ed3a6e038949c6e176c1d68036d7af174c635ff17093e5e33e"


def verify_g0_freeze(dev_dir: Path, repo_root: Path = Path(".")) -> Dict[str, Any]:
    """Verify every frozen G0 artifact byte digest and protection lock before any G1 run."""
    manifest, errors = verify_manifest_integrity(
        dev_dir,
        repo_root=repo_root,
        require_lock=True,
        expected_lock_sha256=G0_CANONICAL_LOCK_SHA256,
        strict_certification=True,
    )
    if errors:
        raise RuntimeError(f"G0 integrity check failed: {errors}")

    checks = {
        "g0_protection_lock.json": G0_LOCK_FILE_SHA256,
        "dev_manifest.json": G0_MANIFEST_FILE_SHA256,
        "dev_benchmark.json": G0_BENCHMARK_FILE_SHA256,
        "dev_profile.json": G0_PROFILE_FILE_SHA256,
    }
    actual: Dict[str, str] = {}
    for fname, exp_sha in checks.items():
        got = sha256_file(dev_dir / fname)
        actual[fname] = got
        if got != exp_sha:
            raise RuntimeError(f"Frozen G0 artifact {fname} digest mismatch: got={got}, expected={exp_sha}")
    return {
        "verified": True,
        "canonical_lock_sha256": G0_CANONICAL_LOCK_SHA256,
        "artifact_file_sha256": actual,
        "manifest_cases": int(manifest["total_cases"]),
    }


def compute_paired_vs_incumbent(bench: Dict[str, Any], baseline_method: str = INCUMBENT_NAME) -> Dict[str, Any]:
    """Compute paired per-case speedup/reduction and P95 ratio against incumbent_v04_general."""
    per_case = [pc for pc in bench["per_case"] if pc["reference_valid"]]
    methods = list(bench["methods"].keys())
    if baseline_method not in methods:
        return {}
    b_s = np.array([pc["methods"][baseline_method]["median_scored_solver_ms"] for pc in per_case], dtype=np.float64)
    b_i = np.array([pc["methods"][baseline_method]["median_scored_solver_plus_import_ms"] for pc in per_case], dtype=np.float64)
    b_o = np.array([pc["methods"][baseline_method]["median_scored_outer_ms"] for pc in per_case], dtype=np.float64)
    b_p95 = float(np.percentile(b_s, 95))

    out: Dict[str, Any] = {}
    for mn in methods:
        c_s = np.array([pc["methods"][mn]["median_scored_solver_ms"] for pc in per_case], dtype=np.float64)
        c_i = np.array([pc["methods"][mn]["median_scored_solver_plus_import_ms"] for pc in per_case], dtype=np.float64)
        c_o = np.array([pc["methods"][mn]["median_scored_outer_ms"] for pc in per_case], dtype=np.float64)
        speedups = b_s / np.maximum(c_s, 1.0e-9)
        reductions = 1.0 - c_s / np.maximum(b_s, 1.0e-9)
        imp_red = 1.0 - c_i / np.maximum(b_i, 1.0e-9)
        outer_red = 1.0 - c_o / np.maximum(b_o, 1.0e-9)
        p95_ratio = float(np.percentile(c_s, 95) / max(b_p95, 1.0e-9))
        m_blk = bench["methods"][mn]
        passed_all = (m_blk["passed_cases_all_repeats"] == m_blk["n_cases"]) and (m_blk["n_cases"] == len(per_case))
        qualifies = bool(passed_all and (float(np.median(reductions)) >= 0.15) and (p95_ratio <= 1.05))
        out[mn] = {
            "baseline": baseline_method,
            "passed_cases_all_repeats": int(m_blk["passed_cases_all_repeats"]),
            "n_cases": int(m_blk["n_cases"]),
            "sum_median_solver_ms": float(np.sum(c_s)),
            "median_speedup_vs_incumbent": float(np.median(speedups)),
            "min_speedup_vs_incumbent": float(np.min(speedups)),
            "max_speedup_vs_incumbent": float(np.max(speedups)),
            "median_time_reduction_vs_incumbent": float(np.median(reductions)),
            "min_time_reduction_vs_incumbent": float(np.min(reductions)),
            "max_time_reduction_vs_incumbent": float(np.max(reductions)),
            "median_solver_plus_import_reduction_vs_incumbent": float(np.median(imp_red)),
            "median_outer_reduction_vs_incumbent": float(np.median(outer_red)),
            "p95_solver_ms": float(np.percentile(c_s, 95)),
            "p95_ratio_vs_incumbent": p95_ratio,
            "max_peak_rss_mb": float(m_blk["max_peak_rss_mb"]),
            "qualifies_g1_target": qualifies,
            "per_case_reductions": {
                pc["case_id"]: float(r) for pc, r in zip(per_case, reductions)
            },
        }
    return out


def run_g1_paired_eval(
    dev_dir: Path,
    out_json: Path,
    *,
    methods: Sequence[str],
    custom_specs: Dict[str, str],
    repeats: int = 3,
    warmup: int = 1,
    order_seed: int = 510801,
) -> Dict[str, Any]:
    """Run paired interleaved cold-subprocess benchmark via protected G0 runner with lock pinning."""
    freeze_info = verify_g0_freeze(dev_dir)
    bench = run_paired_general_benchmark(
        dev_dir,
        method_names=list(methods),
        custom_solver_specs=custom_specs,
        classical_baseline_names=["classical_newton_csc_colamd_quad"],
        repeats=repeats,
        warmup=warmup,
        order_seed=order_seed,
        repo_root=".",
        require_lock=True,
        expected_lock_sha256=G0_CANONICAL_LOCK_SHA256,
        strict_certification=False,  # required by G0 runner when custom_solver_specs is non-empty
    )
    bench["g0_freeze_verification"] = freeze_info
    bench["paired_vs_incumbent"] = compute_paired_vs_incumbent(bench)
    bench["g1_source_digests"] = {
        "g1_cache.py": sha256_file("src/meshdynamics/general_mesh_research/g1_cache.py"),
        "g1_mechanisms.py": sha256_file("src/meshdynamics/general_mesh_research/g1_mechanisms.py"),
        "g1_experiment.py": sha256_file("src/meshdynamics/general_mesh_research/g1_experiment.py"),
    }
    if Path("src/meshdynamics/general_mesh_research/g1_candidate.py").exists():
        bench["g1_source_digests"]["g1_candidate.py"] = sha256_file(
            "src/meshdynamics/general_mesh_research/g1_candidate.py"
        )
    bench["g1_profile"] = compute_general_bottleneck_profile(bench)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bench, indent=2, allow_nan=False), encoding="utf-8")
    return bench


def run_scaling_probes(
    research_dir: Path,
    *,
    include_50k: bool = True,
    candidate_method: str = "g1_reordered_adaptive_lbfgs",
    candidate_spec: Optional[str] = None,
) -> Dict[str, Any]:
    """Run resource-bounded ~20k and (if safe) ~50k cold-subprocess probes with independent checks.

    NEVER runs direct LU at ~50k. At each scale, runs independent fresh-NumPy verification on all
    13 requested states and compares against an independent comparator if it completes within
    120 s and 3,584 MiB; otherwise labels explicitly as DIAGNOSTIC_ONLY / NO_INDEPENDENT_COMPARATOR.
    """
    scale_dir = research_dir / "scaling_inputs"
    scale_dir.mkdir(parents=True, exist_ok=True)
    settings = SolverSettings(timeout_s=120.0, timeout_penalty_s=120.0, memory_cap_mb=3584.0, num_threads=2)
    cand_spec = candidate_spec or G1_CUSTOM_SOLVER_SPECS[candidate_method]

    # Benign ordinary synthetic civilian elastic specimens (never touching dev/ or holdout)
    probe_specs: List[Tuple[str, str, ExplicitMeshProblem, List[Tuple[str, str]]]] = []

    p20_taper, _ = build_tapered_coupon(
        length_m=1.0,
        root_yz_m=(0.24, 0.22),
        tip_yz_m=(0.16, 0.16),
        mesh_dims=(34, 13, 13),
        axial_grading=1.15,
        waist_bulge=0.05,
        youngs_modulus_pa=2.1e5,
        poissons_ratio=0.30,
        peak_force_n=85.0,
        force_direction=(0.05, -0.10, -1.0),
        load_schedule=DEFAULT_LOAD_SCHEDULE_12,
        euler_deg=(15.0, -12.0, 20.0),
        permute_seed=91020,
    )
    probe_specs.append(
        (
            "probe_20k_taper_rot_perm",
            "xlarge_20k",
            p20_taper,
            [
                ("classical_newton_csc_gmres_ilu", ""),
                ("incumbent_v04_general", ""),
                (candidate_method, cand_spec),
                ("g1_adaptive_krylov_rcm_ilu", G1_CUSTOM_SOLVER_SPECS["g1_adaptive_krylov_rcm_ilu"]),
            ],
        )
    )

    p20_step, _ = build_stepped_offset_coupon(
        length_m=1.00,
        width_y_m=0.24,
        height_z_m=0.24,
        mesh_dims=(36, 14, 14),
        step_x_frac=0.45,
        arm_y_slice=(0.18, 1.0),
        arm_z_slice=(0.28, 1.0),
        youngs_modulus_pa=2.2e5,
        poissons_ratio=0.30,
        peak_force_n=80.0,
        force_direction=(0.06, -0.12, -1.0),
        load_schedule=DEFAULT_LOAD_SCHEDULE_12,
        euler_deg=(-18.0, 14.0, -22.0),
        permute_seed=91021,
    )
    probe_specs.append(
        (
            "probe_20k_stepped_rot_perm",
            "xlarge_20k",
            p20_step,
            [
                ("classical_newton_csc_gmres_ilu", ""),
                ("incumbent_v04_general", ""),
                (candidate_method, cand_spec),
                ("g1_adaptive_krylov_rcm_ilu", G1_CUSTOM_SOLVER_SPECS["g1_adaptive_krylov_rcm_ilu"]),
            ],
        )
    )

    if include_50k:
        p50_taper, _ = build_tapered_coupon(
            length_m=1.0,
            root_yz_m=(0.24, 0.22),
            tip_yz_m=(0.16, 0.16),
            mesh_dims=(47, 18, 18),
            axial_grading=1.15,
            waist_bulge=0.05,
            youngs_modulus_pa=2.1e5,
            poissons_ratio=0.30,
            peak_force_n=85.0,
            force_direction=(0.05, -0.10, -1.0),
            load_schedule=DEFAULT_LOAD_SCHEDULE_12,
            euler_deg=(15.0, -12.0, 20.0),
            permute_seed=91050,
        )
        # NEVER run direct LU (or incumbent_v04 whose MMD ILU fails and falls back to splu!) at 50k!
        # Test candidate (which is strictly sparse-memory RCM-ILU >= 24k) and independent classical GMRES+ILU.
        probe_specs.append(
            (
                "probe_50k_taper_rot_perm",
                "xlarge_50k",
                p50_taper,
                [
                    (candidate_method, cand_spec),
                    ("classical_newton_csc_gmres_ilu", ""),
                ],
            )
        )

    results: List[Dict[str, Any]] = []
    for case_id, tier, prob, method_list in probe_specs:
        q = validate_explicit_mesh_problem(prob, check_geometric_intersections=False)
        inp_path = scale_dir / f"{case_id}.npz"
        inp_sha = prob.save_npz(inp_path)

        inv_map: Dict[str, Any] = {}
        chk_indep_map: Dict[str, Any] = {}
        for mn, spec in method_list:
            inv = invoke_cold_subprocess(
                mn,
                inp_path,
                settings,
                repo_root=".",
                expected_input_sha256=inp_sha,
                custom_solver_spec=spec,
            )
            chk_self = check_general_solution_independently(prob, settings, inv.output)
            inv_map[mn] = inv
            chk_indep_map[mn] = chk_self

        # Independent comparator check: if classical_newton_csc_gmres_ilu passed independent residual/balance/moment checks,
        # use it as an independent comparator (NOT a certified direct reference — explicitly labeled!)
        comp_name = "classical_newton_csc_gmres_ilu"
        comp_ok = comp_name in chk_indep_map and chk_indep_map[comp_name].passed
        comp_ref = None
        if comp_ok and inv_map[comp_name].output.u_m is not None and inv_map[comp_name].output.reaction_forces_n is not None:
            u_c = inv_map[comp_name].output.u_m
            r_c = inv_map[comp_name].output.reaction_forces_n
            w_c, pi_c = compute_independent_energies_general(prob, u_c)
            if np.all(np.isfinite(w_c)) and np.all(np.isfinite(pi_c)):
                comp_ref = (u_c, r_c, w_c, pi_c)
            else:
                comp_ok = False

        case_methods: Dict[str, Any] = {}
        for mn, _ in method_list:
            inv = inv_map[mn]
            chk_self = chk_indep_map[mn]
            chk_vs_comp = None
            if comp_ref is not None and mn != comp_name:
                chk_vs_comp = check_general_solution_independently(
                    prob,
                    settings,
                    inv.output,
                    ref_u_m=comp_ref[0],
                    ref_reactions_n=comp_ref[1],
                    ref_strain_energies_j=comp_ref[2],
                    ref_total_energies_j=comp_ref[3],
                    require_full_reference=True,
                )
            em = inv.output.extra_meta or {}
            case_methods[mn] = {
                "independent_residual_balance_passed": bool(chk_self.passed),
                "comparator_agreement_passed": bool(chk_vs_comp.passed) if chk_vs_comp is not None else (True if (mn == comp_name and comp_ok) else None),
                "status_label": (
                    "INDEPENDENT_RESIDUAL_AND_COMPARATOR_VERIFIED"
                    if (chk_self.passed and ((chk_vs_comp is not None and chk_vs_comp.passed) or (mn == comp_name and comp_ok)))
                    else ("DIAGNOSTIC_RESIDUAL_ONLY_NO_INDEPENDENT_COMPARATOR" if chk_self.passed else "FAILED")
                ),
                "solver_wall_ms": float(inv.output.total_wall_ms),
                "outer_process_wall_ms": float(inv.outer_process_wall_ms),
                "peak_rss_mb": float(inv.peak_rss_mb),
                "watchdog_peak_rss_mb": float(inv.watchdog_peak_rss_mb),
                "timed_out": bool(inv.output.timed_out),
                "memory_exceeded": bool(inv.output.memory_exceeded),
                "setup_ms": float(inv.output.setup_ms),
                "assembly_ms": float(inv.output.assembly_ms),
                "linear_solve_ms": float(inv.output.linear_solve_ms),
                "residual_ls_ms": float(inv.output.residual_ls_ms),
                "total_iters": int(inv.output.total_iters),
                "total_cutbacks": int(inv.output.total_cutbacks),
                "failure_reason": inv.output.failure_reason,
                "checker_self": chk_self.to_dict(),
                "checker_vs_comparator": chk_vs_comp.to_dict() if chk_vs_comp is not None else None,
                "extra_meta": em,
            }

        results.append(
            {
                "case_id": case_id,
                "tier": tier,
                "n_free_dofs": int(q.n_free_dofs),
                "n_tets": int(q.n_tets),
                "input_npz_sha256": inp_sha,
                "independent_comparator": comp_name if comp_ok else "NOT_AVAILABLE_IN_BUDGET",
                "direct_lu_50k_policy": "NOT_RUN_BY_SAFETY_POLICY" if tier == "xlarge_50k" else "TESTED_ONLY_WITH_REORDERED_COLAMD",
                "methods": case_methods,
            }
        )

    payload = {
        "scope": "G1_SCALING_PROBES_DIAGNOSTIC",
        "machine": machine_metadata(2),
        "settings": settings.to_dict(),
        "probes": results,
    }
    out_p = research_dir / "g1_scaling_probes.json"
    out_p.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="meshdynamics.general_mesh_research.g1_experiment")
    ap.add_argument("mode", choices=["main", "ablations", "scaling", "frozen_final"])
    ap.add_argument("--dev-dir", default="artifacts/general_mesh_v05/dev")
    ap.add_argument("--research-dir", default="artifacts/general_mesh_v05/research")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=510801)
    args = ap.parse_args(argv)

    dev_dir = Path(args.dev_dir).resolve()
    res_dir = Path(args.research_dir).resolve()

    if args.mode == "main":
        methods = [
            "classical_newton_csc_colamd_quad",
            INCUMBENT_NAME,
            "g1_reordered_adaptive_lbfgs",
            "g1_matrix_free_pcg_hybrid",
            "g1_adaptive_krylov_rcm_ilu",
        ]
        custom = {m: G1_CUSTOM_SOLVER_SPECS[m] for m in methods if m in G1_CUSTOM_SOLVER_SPECS}
        bench = run_g1_paired_eval(
            dev_dir,
            res_dir / "g1_main_paired_benchmark.json",
            methods=methods,
            custom_specs=custom,
            repeats=args.repeats,
            warmup=args.warmup,
            order_seed=args.seed,
        )
        print(json.dumps(bench["paired_vs_incumbent"], indent=2))
        return 0

    if args.mode == "ablations":
        methods = [
            INCUMBENT_NAME,
            "g1_reordered_adaptive_lbfgs",
            "g1_ablation_no_rcm",
            "g1_ablation_no_carryover",
            "g1_ablation_fixed_refresh",
            "g1_ablation_v04_threshold_4500",
        ]
        custom = {m: G1_CUSTOM_SOLVER_SPECS[m] for m in methods if m in G1_CUSTOM_SOLVER_SPECS}
        bench = run_g1_paired_eval(
            dev_dir,
            res_dir / "g1_ablations_paired_benchmark.json",
            methods=methods,
            custom_specs=custom,
            repeats=args.repeats,
            warmup=args.warmup,
            order_seed=args.seed + 100,
        )
        print(json.dumps(bench["paired_vs_incumbent"], indent=2))
        return 0

    if args.mode == "scaling":
        payload = run_scaling_probes(res_dir, include_50k=True)
        for pr in payload["probes"]:
            print(f"=== {pr['case_id']} (n_free={pr['n_free_dofs']}, comp={pr['independent_comparator']}) ===")
            for mn, mv in pr["methods"].items():
                print(
                    f"  {mn:30s}: {mv['status_label']:44s} "
                    f"sol={mv['solver_wall_ms']:8.1f}ms rss={mv['peak_rss_mb']:6.1f}MB "
                    f"it={mv['total_iters']:3d} fail={mv['failure_reason']}"
                )
        return 0

    if args.mode == "frozen_final":
        methods = [
            "classical_newton_csc_colamd_quad",
            INCUMBENT_NAME,
            "g1_frozen_candidate",
        ]
        custom = {"g1_frozen_candidate": "meshdynamics.general_mesh_research.g1_candidate:solve_g1_candidate"}
        bench = run_g1_paired_eval(
            dev_dir,
            res_dir / "g1_frozen_candidate_paired_benchmark.json",
            methods=methods,
            custom_specs=custom,
            repeats=args.repeats,
            warmup=args.warmup,
            order_seed=args.seed + 200,
        )
        print(json.dumps(bench["paired_vs_incumbent"], indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
