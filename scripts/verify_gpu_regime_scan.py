"""Phase 4 bounded multi-regime physical verification scan for the production FP64 CUDA backend.

Operates strictly within the existing supported homogeneous isotropic compressible neo-Hookean
static P1 tetrahedral contract (no new constitutive laws claimed). Sweeps:
  - Material parameters (E, nu) including near-incompressible (nu=0.45, 0.48), auxetic (nu=-0.20),
    and stiff structural scaling (E=20 MPa with scaled force)
  - Load directions (combined tension+shear+bending, compression+lateral, high-load finite strain)
    and varied strictly-increasing load schedules starting at 0.0
  - All four supported mesh families (tapered slender, warped high-twist, stepped offset, Delaunay)

Every case is independently checked against a verified CPU reference (NEWTON > CORE_CPU; never GPU
self-reference) across all load states. Optional PETSc/hypre is explicitly marked NOT_RUN unless
actually executed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from threadpoolctl import threadpool_limits

from meshdynamics.engineering import probe_cuda_availability, solve_problem, verify_solution
from meshdynamics.general_mesh_research.baselines import solve_classical_newton_csc_colamd_quad
from meshdynamics.general_mesh_research.checker import (
    check_general_solution_independently,
    compute_independent_energies_general,
)
from meshdynamics.general_mesh_research.contract import (
    ExplicitMeshProblem,
    SolverSettings,
    machine_metadata,
    sha256_file,
    validate_explicit_mesh_problem,
)
from meshdynamics.general_mesh_research.geometry import (
    build_stepped_offset_coupon,
    build_tapered_coupon,
    build_unstructured_delaunay_specimen,
    build_warped_jittered_coupon,
)

SETTINGS = SolverSettings(timeout_s=90.0, timeout_penalty_s=90.0, num_threads=2)

GRADED_9_SCHEDULE = (0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 1.0)
COARSENED_7_SCHEDULE = (0.0, 0.10, 0.25, 0.45, 0.65, 0.85, 1.0)


def regime_cases() -> List[Dict[str, Any]]:
    """Deterministic small-to-moderate multi-regime verification cases (fresh seeds 202707xxxx)."""
    return [
        {
            "case": "near_incomp_nu045_taper",
            "regime": "near_incompressible_nu_0.45",
            "builder": build_tapered_coupon,
            "run_newton_ref": True,
            "kwargs": dict(
                mesh_dims=(20, 6, 6), youngs_modulus_pa=1.2e5, poissons_ratio=0.45,
                peak_force_n=35.0, force_direction=(0.05, 0.05, -1.0),
                euler_deg=(10.0, -12.0, 8.0), permute_seed=20270701,
            ),
        },
        {
            "case": "near_incomp_nu048_stepped",
            "regime": "extreme_near_incompressible_nu_0.48",
            "builder": build_stepped_offset_coupon,
            "run_newton_ref": True,
            "kwargs": dict(
                mesh_dims=(18, 6, 6), youngs_modulus_pa=2.0e5, poissons_ratio=0.48,
                peak_force_n=40.0, force_direction=(0.0, 0.10, -1.0),
                euler_deg=(-9.0, 14.0, -6.0), permute_seed=20270702,
            ),
        },
        {
            "case": "auxetic_nu_neg020_delaunay",
            "regime": "auxetic_negative_poisson_delaunay",
            "builder": build_unstructured_delaunay_specimen,
            "run_newton_ref": True,
            "kwargs": dict(
                h_target_m=0.050, seed=20270703, lloyd_iters=6,
                youngs_modulus_pa=2.5e5, poissons_ratio=-0.20,
                peak_force_n=45.0, force_direction=(0.15, -0.10, -1.0),
                euler_deg=(7.0, 11.0, -15.0), permute_seed=20270703,
            ),
        },
        {
            "case": "stiff_20mpa_graded_schedule",
            "regime": "high_stiffness_20MPa_nonuniform_load_path",
            "builder": build_tapered_coupon,
            "run_newton_ref": True,
            "kwargs": dict(
                mesh_dims=(20, 6, 6), youngs_modulus_pa=2.0e7, poissons_ratio=0.31,
                peak_force_n=4500.0, force_direction=(0.20, 0.15, -0.95),
                load_schedule=GRADED_9_SCHEDULE,
                euler_deg=(-14.0, 6.0, 18.0), permute_seed=20270704,
            ),
        },
        {
            "case": "compression_lateral_warped",
            "regime": "axial_compression_plus_lateral_shear_warped",
            "builder": build_warped_jittered_coupon,
            "run_newton_ref": True,
            "kwargs": dict(
                mesh_dims=(20, 6, 6), jitter_fraction=0.09, jitter_seed=20270705,
                twist_deg=24.0, camber_z_m=0.035,
                youngs_modulus_pa=2.4e5, poissons_ratio=0.33,
                peak_force_n=55.0, force_direction=(-0.92, 0.12, -0.37),
                load_schedule=COARSENED_7_SCHEDULE,
                euler_deg=(12.0, -8.0, 15.0), permute_seed=20270705,
            ),
        },
        {
            "case": "slender_high_strain_taper",
            "regime": "slender_aspect_ratio_large_bending",
            "builder": build_tapered_coupon,
            "run_newton_ref": True,
            "kwargs": dict(
                length_m=1.40, root_yz_m=(0.20, 0.18), tip_yz_m=(0.11, 0.10),
                mesh_dims=(24, 5, 5), axial_grading=1.18, waist_bulge=0.02,
                youngs_modulus_pa=2.2e5, poissons_ratio=0.30,
                peak_force_n=32.0, force_direction=(0.10, 0.20, -1.0),
                euler_deg=(5.0, -16.0, 11.0), permute_seed=20270706,
            ),
        },
        {
            "case": "combined_tension_twist_28k",
            "regime": "moderate_28k_dof_combined_tension_bending_warped",
            "builder": build_warped_jittered_coupon,
            "run_newton_ref": False,  # Classical direct LU exceeds 90s above ~25k DOF; Core CPU is ref.
            "kwargs": dict(
                mesh_dims=(60, 12, 11), jitter_fraction=0.07, jitter_seed=20270707,
                twist_deg=20.0, camber_z_m=0.030,
                youngs_modulus_pa=3.1e5, poissons_ratio=0.34,
                peak_force_n=85.0, force_direction=(0.55, 0.25, -0.80),
                euler_deg=(-11.0, 14.0, -9.0), permute_seed=20270707,
            ),
        },
        {
            "case": "near_incomp_nu045_26k_stepped",
            "regime": "moderate_26k_dof_near_incompressible_stepped",
            "builder": build_stepped_offset_coupon,
            "run_newton_ref": False,
            "kwargs": dict(
                mesh_dims=(62, 13, 12), step_x_frac=0.46, arm_y_slice=(0.16, 0.84), arm_z_slice=(0.20, 0.90),
                youngs_modulus_pa=1.8e5, poissons_ratio=0.45,
                peak_force_n=45.0, force_direction=(0.05, 0.12, -1.0),
                euler_deg=(8.0, -10.0, 12.0), permute_seed=20270708,
            ),
        },
    ]


def _clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _clean(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(val) for val in v]
    if isinstance(v, np.generic):
        return _clean(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def run_scan(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    probe = probe_cuda_availability()
    if not probe.available:
        raise RuntimeError(f"CUDA unavailable for Phase 4 scan: {probe.reason}")

    petsc_status = (
        {"status": "NOT_RUN", "reason": "petsc_hypre_driver_not_configured"}
        if importlib.util.find_spec("petsc4py") is not None
        else {"status": "NOT_RUN", "reason": "petsc4py_not_installed"}
    )

    rows: List[Dict[str, Any]] = []
    with threadpool_limits(limits=SETTINGS.num_threads):
        for spec in regime_cases():
            name = spec["case"]
            prob, _meta = spec["builder"](**spec["kwargs"])
            q_rep = validate_explicit_mesh_problem(
                prob, check_geometric_intersections=True, geometry_broadphase="sphere_batched"
            )
            inp_path = out_dir / "inputs" / f"{name}.npz"
            sha = prob.save_npz(inp_path)
            n_free = int(3 * np.count_nonzero(~prob.clamped_nodes))
            bbox_diag = float(np.linalg.norm(prob.coordinates_m.max(axis=0) - prob.coordinates_m.min(axis=0)))

            # Build strictly CPU-only verified reference (NEWTON > CORE_CPU).
            ref_method: Optional[str] = None
            ref_out = None
            if spec["run_newton_ref"]:
                n_out = solve_classical_newton_csc_colamd_quad(prob, SETTINGS)
                n_chk = check_general_solution_independently(prob, SETTINGS, n_out)
                if n_chk.passed:
                    ref_method = "classical_newton_csc_colamd_quad"
                    ref_out = n_out

            t_cpu0 = time.perf_counter()
            cpu_out = solve_problem(prob, SETTINGS, method="adaptive_p1_injected", backend="cpu")
            cpu_call_ms = (time.perf_counter() - t_cpu0) * 1000.0 - float(
                (cpu_out.extra_meta or {}).get("geometry_preflight_ms") or 0.0
            )
            cpu_chk = verify_solution(prob, cpu_out, SETTINGS)
            if ref_out is None and cpu_chk.passed:
                ref_method = "core_cpu_v08_p1_injected"
                ref_out = cpu_out

            t_gpu0 = time.perf_counter()
            gpu_out = solve_problem(prob, SETTINGS, method="adaptive_p1_injected", backend="cuda")
            gpu_call_ms = (time.perf_counter() - t_gpu0) * 1000.0 - float(
                (gpu_out.extra_meta or {}).get("geometry_preflight_ms") or 0.0
            )
            gpu_chk = verify_solution(prob, gpu_out, SETTINGS)

            if ref_out is not None and ref_out.u_m is not None:
                ref_strain, ref_total = compute_independent_energies_general(prob, ref_out.u_m)
                gpu_ref_chk = check_general_solution_independently(
                    prob,
                    SETTINGS,
                    gpu_out,
                    ref_u_m=ref_out.u_m,
                    ref_reactions_n=ref_out.reaction_forces_n,
                    ref_strain_energies_j=ref_strain,
                    ref_total_energies_j=ref_total,
                    require_full_reference=True,
                )
                ref_status = "verified_cpu_reference"
            else:
                gpu_ref_chk = None
                ref_status = "NOT_RUN"

            gex = gpu_out.extra_meta or {}
            gt = gex.get("gpu_telemetry") or {}
            max_disp_m = float(np.max(np.linalg.norm(gpu_out.u_m[-1], axis=1))) if gpu_out.u_m is not None else float("nan")
            row = {
                "case": name,
                "regime": spec["regime"],
                "input_sha256": sha,
                "dof": n_free,
                "nodes": int(len(prob.coordinates_m)),
                "tets": int(len(prob.tetra_cells)),
                "n_states": int(len(prob.load_schedule)),
                "youngs_modulus_pa": float(prob.youngs_modulus_pa),
                "poissons_ratio": float(prob.poissons_ratio),
                "peak_force_n": float(q_rep.total_peak_force_n),
                "reference_status": ref_status,
                "reference_method": ref_method,
                "cpu_physical_pass": bool(cpu_chk.passed),
                "gpu_physical_pass": bool(gpu_chk.passed),
                "gpu_reference_pass": bool(gpu_ref_chk is not None and gpu_ref_chk.passed),
                "gpu_active_backend": gex.get("active_backend"),
                "gpu_kernels_executed": bool(int(gt.get("gpu_assembly", 0)) > 0 and int(gt.get("gpu_residual", 0)) > 0),
                "cpu_internal_ms": float(cpu_out.total_wall_ms),
                "cpu_call_ex_preflight_ms": float(max(0.0, cpu_call_ms)),
                "gpu_internal_ms": float(gpu_out.total_wall_ms),
                "gpu_call_ex_preflight_ms": float(max(0.0, gpu_call_ms)),
                "gpu_newton_iters": int(gpu_out.total_iters),
                "gpu_cutbacks": int(gpu_out.total_cutbacks),
                "gpu_krylov_iters": gex.get("krylov_iters_total"),
                "gpu_pcg_handoffs": gt.get("gpu_pcg_handoff"),
                "gpu_fgmres_calls": gt.get("gpu_fgmres"),
                "gpu_direct_coarse_uploads": gt.get("direct_coarse_uploads"),
                "gpu_lu_reconstruct_fallbacks": gt.get("lu_reconstruct_fallbacks"),
                "max_disp_over_bbox_diag": max_disp_m / max(bbox_diag, 1.0e-12),
                "min_j_overall": gpu_chk.min_j_overall,
                "max_res_abs_n": gpu_chk.max_res_abs_n,
                "max_res_rel": gpu_chk.max_res_rel,
                "max_disp_rel_vs_ref": None if gpu_ref_chk is None else gpu_ref_chk.max_disp_rel_vs_ref,
                "max_react_rel_vs_ref": None if gpu_ref_chk is None else gpu_ref_chk.max_react_rel_vs_ref,
                "max_strain_energy_rel_vs_ref": None if gpu_ref_chk is None else gpu_ref_chk.max_strain_energy_rel_vs_ref,
                "gpu_failure_reason": gpu_out.failure_reason,
                "gpu_check_reasons": gpu_chk.reasons if not gpu_chk.passed else [],
                "gpu_ref_check_reasons": [] if (gpu_ref_chk is None or gpu_ref_chk.passed) else gpu_ref_chk.reasons,
            }
            rows.append(row)
            print(
                f"SCAN {name:30s} dof={n_free:5d} nu={prob.poissons_ratio:+.2f} "
                f"ref={ref_method} phys={row['gpu_physical_pass']} ref_pass={row['gpu_reference_pass']} "
                f"minJ={row['min_j_overall']:.3f} u/L={row['max_disp_over_bbox_diag']:.3f} "
                f"kit={row['gpu_krylov_iters']} fgmres={row['gpu_fgmres_calls']} "
                f"disp={row['max_disp_rel_vs_ref']}",
                flush=True,
            )

    summary = {
        "schema": "meshdynamics.phase4.regime_scan.v1",
        "scope": "Bounded multi-regime verification within existing homogeneous isotropic compressible neo-Hookean static P1 tetra model (no new physical laws claimed).",
        "machine": machine_metadata(SETTINGS.num_threads),
        "cuda_probe": probe.to_dict(),
        "petsc_hypre": petsc_status,
        "settings": SETTINGS.to_dict(),
        "total_cases": len(rows),
        "all_physical_passed": all(r["gpu_physical_pass"] for r in rows),
        "all_reference_passed": all(r["gpu_reference_pass"] and r["gpu_kernels_executed"] for r in rows),
        "rows": rows,
    }
    (out_dir / "regime-scan-summary.json").write_text(
        json.dumps(_clean(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"PHASE4_DONE total={summary['total_cases']} phys_all={summary['all_physical_passed']} "
        f"ref_all={summary['all_reference_passed']}",
        flush=True,
    )
    return 0 if summary["all_reference_passed"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("artifacts/phase4-regime-scan"))
    args = ap.parse_args()
    return run_scan(args.out.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
