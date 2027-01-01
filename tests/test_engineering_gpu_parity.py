"""Opt-in real CUDA FP64 parity tests against CPU on fresh synthetic meshes.

Skipped by default on non-GPU CI runners. Enable explicitly with:
    MESHDYNAMICS_RUN_GPU_TESTS=1 pytest tests/test_engineering_gpu_parity.py
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from meshdynamics.engineering import (
    probe_cuda_availability,
    solve_problem,
    verify_solution,
)
from meshdynamics.engineering import cli as fem_cli
from meshdynamics.general_mesh_research.checker import (
    check_general_solution_independently,
    compute_independent_energies_general,
)
from meshdynamics.general_mesh_research.contract import SolverSettings
from meshdynamics.general_mesh_research.g1_cache import ReorderedMeshCache
from meshdynamics.general_mesh_research.geometry import (
    build_stepped_offset_coupon,
    build_tapered_coupon,
    build_unstructured_delaunay_specimen,
    build_warped_jittered_coupon,
)
from meshdynamics.multilevel_research import mechanisms as mech
from meshdynamics.multilevel_research import smoothers as S

pytestmark = pytest.mark.skipif(
    os.environ.get("MESHDYNAMICS_RUN_GPU_TESTS", "").strip() != "1",
    reason="Opt-in real GPU parity tests (set MESHDYNAMICS_RUN_GPU_TESTS=1 to run).",
)

SETTINGS = SolverSettings()


def _require_cuda() -> None:
    probe = probe_cuda_availability()
    if not probe.available:
        pytest.skip(f"CUDA unavailable on this host: {probe.reason}")


def _fresh_small_cases():
    p_taper, _ = build_tapered_coupon(
        mesh_dims=(10, 4, 4),
        axial_grading=1.12,
        waist_bulge=0.03,
        peak_force_n=42.0,
        euler_deg=(9.0, -13.0, 7.0),
        permute_seed=20270301,
    )
    p_warped, _ = build_warped_jittered_coupon(
        mesh_dims=(10, 4, 4),
        jitter_fraction=0.08,
        jitter_seed=20270302,
        twist_deg=12.0,
        camber_z_m=0.025,
        peak_force_n=44.0,
        euler_deg=(-8.0, 11.0, -15.0),
        permute_seed=20270302,
    )
    p_stepped, _ = build_stepped_offset_coupon(
        mesh_dims=(12, 5, 5),
        peak_force_n=38.0,
        euler_deg=(6.0, -9.0, 14.0),
        permute_seed=20270303,
    )
    p_delaunay, _ = build_unstructured_delaunay_specimen(
        h_target_m=0.068,
        seed=20270304,
        lloyd_iters=5,
        peak_force_n=40.0,
        euler_deg=(-11.0, 7.0, 10.0),
        permute_seed=20270304,
    )
    return [
        ("fresh_taper", p_taper),
        ("fresh_warped", p_warped),
        ("fresh_stepped", p_stepped),
        ("fresh_delaunay", p_delaunay),
    ]


@pytest.mark.parametrize("case_name,problem", _fresh_small_cases(), ids=lambda x: x if isinstance(x, str) else "")
def test_gpu_full_trajectory_parity_against_cpu(case_name, problem):
    _require_cuda()
    frozen_asm = ReorderedMeshCache.assemble_tangent_from_state
    frozen_res = ReorderedMeshCache.energy_and_force_with_state
    frozen_rho = S.estimate_spectral_radius
    frozen_pcg = mech.safeguarded_pcg
    frozen_fgmres = mech.right_fgmres

    out_cpu = solve_problem(problem, SETTINGS, method="adaptive_p1_injected", backend="cpu")
    out_gpu = solve_problem(problem, SETTINGS, method="adaptive_p1_injected", backend="cuda")

    chk_cpu = verify_solution(problem, out_cpu, SETTINGS)
    chk_gpu = verify_solution(problem, out_gpu, SETTINGS)
    assert chk_cpu.passed, f"{case_name} CPU check failed: {chk_cpu.reasons}"
    assert chk_gpu.passed, f"{case_name} GPU check failed: {chk_gpu.reasons}"

    strain_ref, total_ref = compute_independent_energies_general(problem, out_cpu.u_m)
    ref_chk = check_general_solution_independently(
        problem,
        SETTINGS,
        out_gpu,
        ref_u_m=out_cpu.u_m,
        ref_reactions_n=out_cpu.reaction_forces_n,
        ref_strain_energies_j=strain_ref,
        ref_total_energies_j=total_ref,
        require_full_reference=True,
    )
    assert ref_chk.passed, f"{case_name} full-trajectory parity failed: {ref_chk.reasons}"
    assert ref_chk.max_disp_rel_vs_ref is not None and ref_chk.max_disp_rel_vs_ref <= 1.0e-6
    assert ref_chk.max_react_rel_vs_ref is not None and ref_chk.max_react_rel_vs_ref <= 1.0e-6
    assert ref_chk.max_strain_energy_rel_vs_ref is not None and ref_chk.max_strain_energy_rel_vs_ref <= 1.0e-6

    meta = out_gpu.extra_meta
    assert meta["requested_backend"] == "cuda"
    assert meta["active_backend"] == "cuda"
    assert meta["attempted_backends"] == ["cuda"]
    assert meta["gpu_fallback_occurred"] is False
    telem = meta["gpu_telemetry"]
    assert telem["variant"] == "spectral_resident"
    assert telem["gpu_assembly"] > 0
    assert telem["gpu_residual"] > 0
    assert telem["gpu_rho"] > 0
    assert (telem["gpu_pcg"] + telem["gpu_fgmres_converged"]) > 0
    assert telem["resident_csr_reuse"] > 0

    assert ReorderedMeshCache.assemble_tangent_from_state is frozen_asm
    assert ReorderedMeshCache.energy_and_force_with_state is frozen_res
    assert S.estimate_spectral_radius is frozen_rho
    assert mech.safeguarded_pcg is frozen_pcg
    assert mech.right_fgmres is frozen_fgmres


def test_gpu_v06_multilevel_parity_and_concurrent_cpu_isolation():
    _require_cuda()
    problem, _ = build_tapered_coupon(mesh_dims=(10, 4, 4), permute_seed=20270305)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_gpu = pool.submit(solve_problem, problem, SETTINGS, method="v06_multilevel", backend="cuda")
        f_cpu = pool.submit(solve_problem, problem, SETTINGS, method="v06_multilevel", backend="cpu")
        out_gpu = f_gpu.result()
        out_cpu = f_cpu.result()

    assert verify_solution(problem, out_cpu, SETTINGS).passed
    strain_ref, total_ref = compute_independent_energies_general(problem, out_cpu.u_m)
    ref_chk = check_general_solution_independently(
        problem,
        SETTINGS,
        out_gpu,
        ref_u_m=out_cpu.u_m,
        ref_reactions_n=out_cpu.reaction_forces_n,
        ref_strain_energies_j=strain_ref,
        ref_total_energies_j=total_ref,
        require_full_reference=True,
    )
    assert ref_chk.passed, ref_chk.reasons
    assert out_gpu.extra_meta["active_backend"] == "cuda"
    assert out_cpu.extra_meta["active_backend"] == "cpu"


def test_gpu_cli_end_to_end_solve_verify_and_guarded(tmp_path, capsys):
    _require_cuda()
    prob_path = tmp_path / "fresh.npz"
    assert fem_cli.main(["example", "--out", str(prob_path), "--mesh-dims", "10", "4", "4"]) == 0
    capsys.readouterr()

    out_dir = tmp_path / "gpu_run"
    assert fem_cli.main([
        "solve",
        "--problem", str(prob_path),
        "--out-dir", str(out_dir),
        "--backend", "cuda",
    ]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "passed"
    assert summary["independent_check"]["passed"] is True
    assert summary["backend"]["active_backend"] == "cuda"
    assert summary["backend"]["gpu_telemetry"]["gpu_assembly"] > 0
    assert summary["backend"]["gpu_telemetry"]["gpu_residual"] > 0
    assert summary["backend"]["gpu_telemetry"]["gpu_rho"] > 0
    assert summary["backend"]["gpu_telemetry"]["resident_csr_reuse"] > 0
    assert fem_cli.main(["verify", "--problem", str(prob_path), "--solution", str(out_dir / "solution.npz")]) == 0
    capsys.readouterr()

    guarded_dir = tmp_path / "gpu_guarded"
    assert fem_cli.main([
        "solve",
        "--problem", str(prob_path),
        "--out-dir", str(guarded_dir),
        "--backend", "cuda",
        "--hard-timeout-s", "60",
        "--hard-rss-cap-mib", "4096",
    ]) == 0
    gsum = json.loads(capsys.readouterr().out)
    assert gsum["status"] == "passed"
    assert gsum["backend"]["active_backend"] == "cuda"
    assert fem_cli.main(["verify", "--problem", str(prob_path), "--solution", str(guarded_dir / "solution.npz")]) == 0
