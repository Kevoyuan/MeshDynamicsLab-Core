"""v0.6 DEV-ONLY benchmark suite (distinct seed namespace 6107; ordinary benign synthetic coupons).

Adds two fresh ~10k-DOF specimens plus the three existing large DEV scaling probes, and builds a
lock-pinned manifest compatible with the untouched G0 paired cold-subprocess runner.
No holdout generation, no company/private data, no v0.5 G2 access.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..general_mesh_research.checker import (
    check_general_solution_independently,
    compute_independent_energies_general,
)
from ..general_mesh_research.contract import (
    IMMUTABLE_PRIOR_FILES,
    SCHEMA_VERSION_V05_G0,
    ExplicitMeshProblem,
    SolverSettings,
    machine_metadata,
    sha256_file,
    sha256_json,
    snapshot_file_hashes,
    validate_explicit_mesh_problem,
)
from ..general_mesh_research.geometry import build_tapered_coupon, build_warped_jittered_coupon
from ..general_mesh_research.runner import (
    G0_PROTECTED_FILES,
    invoke_cold_subprocess,
    write_g0_protection_lock,
)

V06_SEED_NAMESPACE = 6107

NEW_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "v06_dev_l02_taper_nu042_10k",
        "tier": "large_9k",
        "family": "tapered_nonprismatic_coupon",
        "topology_kind": "structured_mapped",
        "builder": "tapered",
        "description": "High-Poisson (nu=0.42) tapered coupon, rotated and node-permuted.",
        "kwargs": {
            "mesh_dims": (20, 12, 12),
            "length_m": 1.0,
            "root_yz_m": (0.26, 0.22),
            "tip_yz_m": (0.14, 0.13),
            "axial_grading": 1.15,
            "youngs_modulus_pa": 2.1e5,
            "poissons_ratio": 0.42,
            "peak_force_n": 70.0,
            "force_direction": (0.05, 0.09, -1.0),
            "euler_deg": (7.0, -11.0, 5.0),
            "permute_seed": V06_SEED_NAMESPACE + 2,
        },
    },
    {
        "case_id": "v06_dev_l03_jitter_highnl_10k",
        "tier": "large_9k",
        "family": "warped_jittered_coupon",
        "topology_kind": "jittered_structured",
        "builder": "jittered",
        "description": "Warped/twisted jittered coupon with strong geometric nonlinearity.",
        "kwargs": {
            "mesh_dims": (20, 12, 12),
            "length_m": 1.0,
            "root_yz_m": (0.24, 0.21),
            "tip_yz_m": (0.17, 0.16),
            "camber_z_m": 0.050,
            "twist_deg": 16.0,
            "jitter_fraction": 0.14,
            "jitter_seed": V06_SEED_NAMESPACE + 3,
            "youngs_modulus_pa": 1.9e5,
            "poissons_ratio": 0.33,
            "peak_force_n": 82.0,
            "force_direction": (0.06, -0.14, -1.0),
            "euler_deg": (-9.0, 6.0, 12.0),
            "permute_seed": V06_SEED_NAMESPACE + 4,
        },
    },
]

PROBE_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "probe_20k_taper_rot_perm",
        "tier": "xlarge_20k",
        "family": "tapered_nonprismatic_coupon",
        "topology_kind": "structured_mapped",
        "source": "artifacts/general_mesh_v05/research/scaling_inputs/probe_20k_taper_rot_perm.npz",
        "ref": "artifacts/multilevel_solver_v06/dev_refs/probe_20k_taper_rot_perm_ref.npz",
        "ref_report": "artifacts/multilevel_solver_v06/dev_refs/probe_20k_taper_rot_perm_report.json",
    },
    {
        "case_id": "probe_20k_stepped_rot_perm",
        "tier": "xlarge_20k",
        "family": "stepped_offset_coupon",
        "topology_kind": "structured_mapped",
        "source": "artifacts/general_mesh_v05/research/scaling_inputs/probe_20k_stepped_rot_perm.npz",
        "ref": "artifacts/multilevel_solver_v06/dev_refs/probe_20k_stepped_rot_perm_ref.npz",
        "ref_report": "artifacts/multilevel_solver_v06/dev_refs/probe_20k_stepped_rot_perm_report.json",
    },
    {
        "case_id": "probe_50k_taper_rot_perm",
        "tier": "xlarge_50k",
        "family": "tapered_nonprismatic_coupon",
        "topology_kind": "structured_mapped",
        "source": "artifacts/general_mesh_v05/research/scaling_inputs/probe_50k_taper_rot_perm.npz",
        "ref": "artifacts/multilevel_solver_v06/dev_refs/probe_50k_taper_rot_perm_ref.npz",
        "ref_report": "artifacts/multilevel_solver_v06/dev_refs/probe_50k_taper_rot_perm_report.json",
    },
]


def get_v06_dev_specs() -> Dict[str, Any]:
    return {"new_cases": NEW_CASES, "probe_cases": PROBE_CASES, "seed_namespace": V06_SEED_NAMESPACE}


def _build_new_case(spec: Dict[str, Any]):
    if spec["builder"] == "tapered":
        return build_tapered_coupon(**spec["kwargs"])
    if spec["builder"] == "jittered":
        return build_warped_jittered_coupon(**spec["kwargs"])
    raise ValueError(f"unknown builder {spec['builder']}")


def generate_v06_dev_suite(
    out_dir: str = "artifacts/multilevel_solver_v06/dev_suite",
    repo_root: str = ".",
    settings: Optional[SolverSettings] = None,
) -> Dict[str, Any]:
    """Build inputs, references, manifest and protection lock for the v0.6 DEV suite."""
    s = settings or SolverSettings()
    o_dir = Path(out_dir)
    if (o_dir / "dev_manifest.json").exists() or (o_dir / "g0_protection_lock.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing v0.6 manifest/lock in {o_dir}")
    inp_dir = o_dir / "inputs"
    ref_dir = o_dir / "refs"
    inp_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    prior_hashes = snapshot_file_hashes(IMMUTABLE_PRIOR_FILES, repo_root=repo_root, require_existing=True)
    g0_hashes = snapshot_file_hashes(G0_PROTECTED_FILES, repo_root=repo_root, require_existing=True)

    entries: List[Dict[str, Any]] = []
    ref_failures = 0

    for spec in NEW_CASES:
        problem, gen_meta = _build_new_case(spec)
        q_report = validate_explicit_mesh_problem(problem, check_geometric_intersections=True)
        inp_rel = f"inputs/{spec['case_id']}.npz"
        inp_path = o_dir / inp_rel
        inp_sha = problem.save_npz(inp_path)
        inv = invoke_cold_subprocess(
            "reference_exact_newton_splu", inp_path, s, repo_root=repo_root, expected_input_sha256=inp_sha
        )
        out_ref = inv.output
        chk = check_general_solution_independently(problem, s, out_ref)
        ref_rel = None
        ref_sha = None
        if out_ref.reported_converged and chk.passed and out_ref.u_m is not None:
            strain_e, total_e = compute_independent_energies_general(problem, out_ref.u_m)
            ref_rel = f"refs/{spec['case_id']}.npz"
            ref_path = o_dir / ref_rel
            np.savez_compressed(
                ref_path,
                u_m=out_ref.u_m.astype(np.float64, copy=False),
                reaction_forces_n=out_ref.reaction_forces_n.astype(np.float64, copy=False),
                strain_energies_j=strain_e.astype(np.float64, copy=False),
                total_energies_j=total_e.astype(np.float64, copy=False),
            )
            ref_sha = sha256_file(ref_path)
        else:
            ref_failures += 1
        entries.append(
            {
                "case_id": spec["case_id"],
                "tier": spec["tier"],
                "family": spec["family"],
                "topology_kind": spec["topology_kind"],
                "seed": int(spec["kwargs"].get("permute_seed", V06_SEED_NAMESPACE)),
                "description": spec["description"],
                "input_npz_relpath": inp_rel,
                "input_npz_sha256": inp_sha,
                "youngs_modulus_pa": float(problem.youngs_modulus_pa),
                "poissons_ratio": float(problem.poissons_ratio),
                "load_schedule_len": len(problem.load_schedule),
                "quality_report": q_report.to_dict(),
                "generator_meta": {k: v for k, v in gen_meta.items() if k != "quality"},
                "reference_valid": bool(ref_rel is not None),
                "reference_failure_reason": None if ref_rel else out_ref.failure_reason,
                "reference_check": chk.to_dict(),
                "reference_iters": int(out_ref.total_iters),
                "reference_cutbacks": int(out_ref.total_cutbacks),
                "reference_solver_wall_ms": float(out_ref.total_wall_ms),
                "reference_outer_process_wall_ms": float(inv.outer_process_wall_ms),
                "reference_disk_io_load_ms": float(inv.disk_io_load_ms),
                "reference_peak_rss_mb": float(inv.peak_rss_mb),
                "reference_max_disp_over_bbox_diag": None,
                "ref_npz_relpath": ref_rel,
                "ref_npz_sha256": ref_sha,
                "reference_source": "protected_reference_exact_newton_splu",
            }
        )

    for spec in PROBE_CASES:
        src_path = Path(repo_root) / spec["source"]
        inp_rel = f"inputs/{spec['case_id']}.npz"
        inp_path = o_dir / inp_rel
        shutil.copyfile(src_path, inp_path)
        inp_sha = sha256_file(inp_path)
        problem = ExplicitMeshProblem.load_npz(inp_path)
        q_report = validate_explicit_mesh_problem(problem, check_geometric_intersections=False)
        ref_src = Path(repo_root) / spec["ref"]
        ref_rel = None
        ref_sha = None
        ref_note = "comparator_missing"
        if ref_src.exists():
            ref_rel = f"refs/{spec['case_id']}.npz"
            ref_path = o_dir / ref_rel
            shutil.copyfile(ref_src, ref_path)
            ref_sha = sha256_file(ref_path)
            ref_note = "independent_exact_newton_rcm_gmres_comparator"
        else:
            ref_failures += 1
        rep_path = Path(repo_root) / spec["ref_report"]
        rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
        entries.append(
            {
                "case_id": spec["case_id"],
                "tier": spec["tier"],
                "family": spec["family"],
                "topology_kind": spec["topology_kind"],
                "seed": 0,
                "description": "Existing v0.5 DEV scaling probe (input bytes copied, never modified).",
                "input_npz_relpath": inp_rel,
                "input_npz_sha256": inp_sha,
                "youngs_modulus_pa": float(problem.youngs_modulus_pa),
                "poissons_ratio": float(problem.poissons_ratio),
                "load_schedule_len": len(problem.load_schedule),
                "quality_report": q_report.to_dict(),
                "generator_meta": {"source": spec["source"]},
                "reference_valid": bool(ref_rel is not None),
                "reference_failure_reason": None if ref_rel else ref_note,
                "reference_check": rep.get("checker_passed"),
                "reference_iters": rep.get("total_iters"),
                "reference_cutbacks": rep.get("total_cutbacks"),
                "reference_solver_wall_ms": rep.get("solver_wall_ms"),
                "reference_outer_process_wall_ms": None,
                "reference_disk_io_load_ms": None,
                "reference_peak_rss_mb": None,
                "reference_max_disp_over_bbox_diag": None,
                "ref_npz_relpath": ref_rel,
                "ref_npz_sha256": ref_sha,
                "reference_source": ref_note,
                "comparator_status": rep.get("status"),
            }
        )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V05_G0,
        "scope": "DEVELOPMENT_ONLY_NO_HOLDOUT",
        "machine": machine_metadata(s.num_threads),
        "worker_threadpool_info": [],
        "settings": s.to_dict(),
        "total_cases": len(entries),
        "reference_valid_cases": len(entries) - ref_failures,
        "reference_failed_cases": ref_failures,
        "skipped_tiers": [],
        "immutable_prior_hashes": prior_hashes,
        "g0_protected_source_hashes": g0_hashes,
        "cases": entries,
    }
    manifest["manifest_sha256"] = sha256_json(manifest)
    (o_dir / "dev_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    lock = write_g0_protection_lock(o_dir, repo_root=repo_root, allow_overwrite=False)
    manifest["protection_lock_sha256"] = lock["lock_sha256"]
    return manifest


if __name__ == "__main__":  # pragma: no cover
    m = generate_v06_dev_suite()
    print("cases", m["total_cases"], "valid_refs", m["reference_valid_cases"], "lock", m["protection_lock_sha256"])
