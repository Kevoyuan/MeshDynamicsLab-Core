"""Unit and opt-in GPU parity tests for opt-in ``gpu_variant='resident_precond'``.

CPU-only tests run deterministically with ZERO CuPy import and validate:
- Default backend ('cpu') and default GPU variant ('spectral_resident') remain untouched
- Strict fail-closed gpu_variant validation
- Pure-NumPy mirrors of GPU primitives (CSR 3x3 diag slots, Sylvester SPD check & repair,
  nonfinite rejection, block-aggregate Galerkin exact parity including >4 aggregate spill,
  non-disjoint prolongator rejection, lazy device-state handle)
- Transparent small-grid dispatch & auto-fallback error contracts (OOM/device faults fall back
  with budget; numerical/fake/timeout errors never silently fall back)
- Zero global monkey-patching

Opt-in real GPU tests (MESHDYNAMICS_RUN_GPU_TESTS=1) verify:
- Exact small-grid dispatch & identical iteration counts vs baseline spectral_resident
- Forced resident_precond end-to-end 13-state nonlinear solve inside _MultilevelLinear with
  zero K/state D2H copies and independent fresh-NumPy + CPU reference parity < 1e-6
- Direct GPU primitive numerical parity vs CPU (diag3 inverse, non-SPD repair, Galerkin)
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from meshdynamics.engineering import (
    DEFAULT_BACKEND,
    DEFAULT_GPU_VARIANT,
    GPU_VARIANT_CHOICES,
    GPU_VARIANT_RESIDENT_PRECOND,
    RESIDENT_PRECOND_MIN_FREE_DOFS,
    CudaDeviceRuntimeError,
    CudaFakeExecutionError,
    CudaNumericalError,
    CudaOutOfMemoryError,
    CudaProbeResult,
    solve_problem,
    validate_gpu_variant,
    verify_solution,
)
from meshdynamics.engineering import cli as fem_cli
from meshdynamics.engineering import gpu_backend as gb
from meshdynamics.general_mesh_research.checker import (
    check_general_solution_independently,
    compute_independent_energies_general,
)
from meshdynamics.general_mesh_research.contract import SolverSettings
from meshdynamics.general_mesh_research.g1_cache import ReorderedMeshCache
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon
from meshdynamics.multilevel_research import hierarchy as H
from meshdynamics.multilevel_research import mechanisms as mech
from meshdynamics.multilevel_research import smoothers as S

FROZEN_ASM = ReorderedMeshCache.assemble_tangent_from_state
FROZEN_RES = ReorderedMeshCache.energy_and_force_with_state
FROZEN_BJ = S.fast_block_jacobi_inv
FROZEN_RHO = S.estimate_spectral_radius
FROZEN_PCG = mech.safeguarded_pcg
FROZEN_FGMRES = mech.right_fgmres


def _assert_globals_untouched() -> None:
    assert ReorderedMeshCache.assemble_tangent_from_state is FROZEN_ASM
    assert ReorderedMeshCache.energy_and_force_with_state is FROZEN_RES
    assert S.fast_block_jacobi_inv is FROZEN_BJ
    assert S.estimate_spectral_radius is FROZEN_RHO
    assert mech.safeguarded_pcg is FROZEN_PCG
    assert mech.right_fgmres is FROZEN_FGMRES


def _make_block3_spd(n_nodes: int = 10) -> sparse.csr_matrix:
    n = 3 * n_nodes
    main = np.full(n, 10.0, dtype=np.float64)
    off1 = np.full(n - 1, -1.0, dtype=np.float64)
    off3 = np.full(n - 3, -0.5, dtype=np.float64)
    k = sparse.diags([off3, off1, main, off1, off3], [-3, -1, 0, 1, 3], format="csr", dtype=np.float64)
    k.sort_indices()
    return k


@pytest.fixture(scope="module")
def small_tapered():
    prob, _meta = build_tapered_coupon(
        mesh_dims=(8, 3, 3),
        length_m=1.0,
        youngs_modulus_pa=210000.0,
        poissons_ratio=0.30,
        peak_force_n=45.0,
        force_direction=(0.04, -0.05, -1.0),
        permute_seed=20271101,
    )
    return prob


def test_defaults_untouched_and_gpu_variant_validation(small_tapered):
    assert DEFAULT_BACKEND == "cpu"
    assert DEFAULT_GPU_VARIANT == "spectral_resident"
    assert GPU_VARIANT_RESIDENT_PRECOND in GPU_VARIANT_CHOICES
    assert RESIDENT_PRECOND_MIN_FREE_DOFS >= 1024

    assert validate_gpu_variant("spectral_resident") == "spectral_resident"
    assert validate_gpu_variant("resident_precond") == "resident_precond"
    for bad in ("", "unknown", "CUDA", None, 123):
        with pytest.raises(ValueError, match="Unknown gpu_variant"):
            validate_gpu_variant(bad)  # type: ignore[arg-type]

    # Invalid gpu_variant fails closed even on CPU backend.
    with pytest.raises(ValueError, match="Unknown gpu_variant"):
        solve_problem(small_tapered, SolverSettings(), backend="cpu", gpu_variant="bogus")

    # CPU backend with opt-in gpu_variant never imports CuPy and solves cleanly.
    had_cupy = "cupy" in sys.modules
    out = solve_problem(small_tapered, SolverSettings(), backend="cpu", gpu_variant="resident_precond")
    assert out.reported_converged is True
    assert out.extra_meta["active_backend"] == "cpu"
    if not had_cupy:
        assert "cupy" not in sys.modules
    _assert_globals_untouched()


def test_fresh_subprocess_cpu_and_import_never_import_cupy():
    import subprocess
    from pathlib import Path

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    code = (
        "import sys; "
        "from meshdynamics.engineering import solve_problem; "
        "from meshdynamics.general_mesh_research.contract import SolverSettings; "
        "from meshdynamics.general_mesh_research.geometry import build_tapered_coupon; "
        "p, _ = build_tapered_coupon(mesh_dims=(6, 3, 3), permute_seed=20271102); "
        "out = solve_problem(p, SolverSettings(), backend='cpu', gpu_variant='resident_precond'); "
        "assert out.reported_converged; "
        "assert 'cupy' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr


def test_cpu_primitives_diag3_sylvester_and_block_agg_galerkin():
    k = _make_block3_spd(12)
    slots = gb.build_csr_diag3_slots(k.indptr, k.indices, int(k.shape[0]))
    inv, all_spd = gb.cpu_csr_diag3_inv_sylvester(k, slots)
    assert all_spd is True
    kd = k.toarray()
    for i in range(12):
        np.testing.assert_allclose(kd[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] @ inv[i], np.eye(3), atol=1e-13)

    # Indefinite 3x3 block triggers repair and sets all_spd=False.
    k_ind = k.tolil()
    k_ind[0, 0] = -5.0
    k_ind_csr = k_ind.tocsr()
    k_ind_csr.sort_indices()
    inv2, all_spd2 = gb.cpu_csr_diag3_inv_sylvester(k_ind_csr, slots)
    assert all_spd2 is False
    assert np.all(np.linalg.eigvalsh(inv2) > 0.0)

    # Nonfinite entry fails closed.
    k_nan = k.copy()
    k_nan.data[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        gb.cpu_csr_diag3_inv_sylvester(k_nan, slots)

    # Block-aggregate Galerkin exact parity (including >4 aggregate cache spill).
    rng = np.random.default_rng(19)
    coords = rng.uniform(0.0, 1.0, size=(18, 3))
    agg = np.repeat(np.arange(6, dtype=np.int64), 3)
    p0, _rb, col_off, _sc = H.build_tentative_prolongator(coords, agg, 6)
    a = rng.standard_normal((54, 54))
    k_full = sparse.csr_matrix(a.T @ a + 4.0 * np.eye(54))
    k_full.sort_indices()
    q_node, n_off, n_k, nc = gb.pack_tentative_prolongator_blocks(p0, agg, col_off)
    kc_blk = gb.cpu_galerkin_block_agg(k_full, q_node, n_off, n_k, nc)
    kc_ref = H.galerkin_coarse(k_full.tocsc(), p0).toarray()
    assert float(np.linalg.norm(kc_blk - kc_ref) / np.linalg.norm(kc_ref)) < 1.0e-13

    # Non-disjoint prolongator fails closed.
    p_bad = p0.tolil()
    p_bad[0, nc - 1] = 1.0
    with pytest.raises(ValueError, match="prolongator_not_disjoint"):
        gb.pack_tentative_prolongator_blocks(p_bad.tocsc(), agg, col_off)


def test_device_state_handle_and_failure_fallback_contracts(small_tapered):
    had_cupy = "cupy" in sys.modules
    class _FakeDev:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.float64)
            self.gets = 0

        def get(self):
            self.gets += 1
            return self._arr.copy()

    invt = _FakeDev(np.ones((3, 3, 3)))
    c1 = _FakeDev(np.zeros(3))
    h = gb._DeviceStateHandle(invt, c1)
    assert invt.gets == 0 and c1.gets == 0
    a, b = h.as_host()
    assert a.shape == (3, 3, 3) and b.shape == (3,)
    assert invt.gets == 1 and c1.gets == 1
    _a2, _b2 = tuple(h)
    assert invt.gets == 1

    probe_ok = CudaProbeResult(available=True, reason="ok", device_id=0, device_name="mock")

    def _cpu_runner(prob, cfg, method):
        return solve_problem(prob, cfg, method=method, backend="cpu")

    # 1. OOM on auto falls back transparently to CPU with reason recorded.
    def _oom_runner(*_a, **_kw):
        raise CudaOutOfMemoryError("mock_coarse_cholesky_oom")

    out_oom = gb.solve_with_backend(
        small_tapered,
        SolverSettings(),
        method="adaptive_p1_injected",
        backend="auto",
        gpu_variant="resident_precond",
        cpu_runner=_cpu_runner,
        _probe_fn=lambda **_kw: probe_ok,
        _gpu_runner=_oom_runner,
        _auto_min_free_dofs=0,
    )
    assert out_oom.reported_converged is True
    assert out_oom.extra_meta["active_backend"] == "cpu"
    assert out_oom.extra_meta["gpu_fallback_occurred"] is True
    assert "mock_coarse_cholesky_oom" in str(out_oom.extra_meta["gpu_fallback_reason"])

    # 2. Device runtime fault on auto also falls back transparently with budget.
    def _dev_fault_runner(*_a, **_kw):
        raise CudaDeviceRuntimeError("mock_galerkin_launch_fault")

    out_df = gb.solve_with_backend(
        small_tapered,
        SolverSettings(),
        method="adaptive_p1_injected",
        backend="auto",
        gpu_variant="resident_precond",
        cpu_runner=_cpu_runner,
        _probe_fn=lambda **_kw: probe_ok,
        _gpu_runner=_dev_fault_runner,
        _auto_min_free_dofs=0,
    )
    assert out_df.reported_converged is True
    assert out_df.extra_meta["gpu_fallback_occurred"] is True

    # 3. CudaNumericalError (e.g. nonfinite GPU Galerkin / Cholesky) NEVER silently falls back!
    def _num_err_runner(*_a, **_kw):
        raise CudaNumericalError("nonfinite_gpu_coarse_galerkin")

    with pytest.raises(CudaNumericalError, match="nonfinite_gpu_coarse_galerkin"):
        gb.solve_with_backend(
            small_tapered,
            SolverSettings(),
            method="adaptive_p1_injected",
            backend="auto",
            gpu_variant="resident_precond",
            cpu_runner=_cpu_runner,
            _probe_fn=lambda **_kw: probe_ok,
            _gpu_runner=_num_err_runner,
            _auto_min_free_dofs=0,
        )

    # 4. Fake GPU execution (zero GPU kernels) raises CudaFakeExecutionError, never masked!
    def _fake_runner(prob, cfg, **_kw):
        out_cpu = solve_problem(prob, cfg, backend="cpu")
        return out_cpu, {"gpu_assembly": 0, "gpu_residual": 0}

    with pytest.raises(CudaFakeExecutionError):
        gb.solve_with_backend(
            small_tapered,
            SolverSettings(),
            method="adaptive_p1_injected",
            backend="auto",
            gpu_variant="resident_precond",
            cpu_runner=_cpu_runner,
            _probe_fn=lambda **_kw: probe_ok,
            _gpu_runner=_fake_runner,
            _auto_min_free_dofs=0,
        )
    if not had_cupy:
        assert "cupy" not in sys.modules
    _assert_globals_untouched()


def _gpu_idle_for_opt_in_test() -> tuple[bool, str]:
    """Read-only GPU/queue guard for opt-in CUDA tests (never stops/restarts any service)."""
    try:
        with socket.create_connection(("127.0.0.1", 8199), timeout=0.4):
            port_open = True
    except OSError:
        port_open = False
    if port_open:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8199/queue", timeout=2.0) as resp:
                qdata = json.loads(resp.read().decode("utf-8"))
            if qdata.get("queue_running") or qdata.get("queue_pending"):
                return False, "local_gpu_queue_active"
        except Exception as exc:
            return False, f"local_gpu_queue_unreadable:{type(exc).__name__}"
    smi = shutil.which("nvidia-smi")
    if smi:
        proc = subprocess.run(
            [smi, "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            used, free = [float(x.strip()) for x in proc.stdout.strip().splitlines()[0].split(",")[:2]]
            if free < 6000.0 or used > 4000.0:
                return False, f"gpu_vram_busy:used={used:.0f}MiB,free={free:.0f}MiB"
    return True, "idle"


def test_cli_gpu_variant_help_defaults_invalid_and_cpu_auto_metadata(tmp_path: Path):
    """CLI --gpu-variant help, invalid flags, unsupported CUDA method, CPU/auto metadata, watchdog."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")

    # 1. --help exposes --gpu-variant choices and preserves defaults.
    help_proc = subprocess.run(
        [sys.executable, "-m", "meshdynamics.cli", "fem", "solve", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--gpu-variant" in help_proc.stdout
    assert "spectral_resident" in help_proc.stdout
    assert "resident_precond" in help_proc.stdout

    # 2. Invalid --gpu-variant fails closed with nonzero exit code.
    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "meshdynamics.cli",
            "fem",
            "solve",
            "--problem",
            str(tmp_path / "missing.npz"),
            "--out-dir",
            str(tmp_path / "bad_out"),
            "--gpu-variant",
            "bogus_variant",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_proc.returncode != 0
    assert "invalid choice" in bad_proc.stderr

    # Create a tiny deterministic synthetic problem via CLI `fem example`.
    prob_path = tmp_path / "small.npz"
    ex_proc = subprocess.run(
        [sys.executable, "-m", "meshdynamics.cli", "fem", "example", "--out", str(prob_path), "--mesh-dims", "6", "3", "3"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ex_proc.returncode == 0, ex_proc.stderr

    # 3. Default CLI solve remains CPU + spectral_resident with zero CuPy import.
    out_def = tmp_path / "run_default"
    rc_def = fem_cli.main(["solve", "--problem", str(prob_path), "--out-dir", str(out_def)])
    assert rc_def == 0
    meta_def = json.loads((out_def / "verification.json").read_text(encoding="utf-8"))
    assert meta_def["status"] == "passed"
    assert meta_def["backend"]["requested_backend"] == "cpu"
    assert meta_def["backend"]["active_backend"] == "cpu"
    assert meta_def["backend"]["requested_gpu_variant"] == "spectral_resident"
    assert meta_def["backend"]["effective_gpu_variant"] is None

    # 4. Explicit CPU + opt-in resident_precond records requested variant and runs CPU cleanly.
    out_cpu_rp = tmp_path / "run_cpu_rp"
    rc_cpu = fem_cli.main(
        [
            "solve",
            "--problem",
            str(prob_path),
            "--out-dir",
            str(out_cpu_rp),
            "--backend",
            "cpu",
            "--gpu-variant",
            "resident_precond",
        ]
    )
    assert rc_cpu == 0
    meta_cpu = json.loads((out_cpu_rp / "verification.json").read_text(encoding="utf-8"))
    assert meta_cpu["status"] == "passed"
    assert meta_cpu["backend"]["active_backend"] == "cpu"
    assert meta_cpu["backend"]["requested_gpu_variant"] == "resident_precond"
    assert meta_cpu["backend"]["effective_gpu_variant"] is None

    # 5. Unsupported CUDA method + resident_precond fails closed with exit 2 and NO solution.npz.
    out_unsup = tmp_path / "run_unsup"
    unsup_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "meshdynamics.cli",
            "fem",
            "solve",
            "--problem",
            str(prob_path),
            "--out-dir",
            str(out_unsup),
            "--method",
            "v05_direct",
            "--backend",
            "cuda",
            "--gpu-variant",
            "resident_precond",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert unsup_proc.returncode == 2
    unsup_json = json.loads(unsup_proc.stdout)
    assert unsup_json["status"] == "error"
    assert unsup_json["gpu_variant"] == "resident_precond"
    assert not (out_unsup / "solution.npz").exists()

    # 6. Auto backend + resident_precond + hard-timeout watchdog on small mesh routes to CPU cleanly.
    out_auto = tmp_path / "run_auto_guarded"
    auto_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "meshdynamics.cli",
            "fem",
            "solve",
            "--problem",
            str(prob_path),
            "--out-dir",
            str(out_auto),
            "--backend",
            "auto",
            "--gpu-variant",
            "resident_precond",
            "--hard-timeout-s",
            "60",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert auto_proc.returncode == 0, auto_proc.stderr
    meta_auto = json.loads((out_auto / "verification.json").read_text(encoding="utf-8"))
    assert meta_auto["status"] == "passed"
    assert meta_auto["backend"]["requested_backend"] == "auto"
    assert meta_auto["backend"]["active_backend"] == "cpu"
    assert meta_auto["backend"]["fallback_occurred"] is False
    assert meta_auto["backend"]["requested_gpu_variant"] == "resident_precond"
    assert (out_auto / "solution.npz").exists()


@pytest.mark.skipif(
    os.environ.get("MESHDYNAMICS_RUN_GPU_TESTS", "").strip() != "1",
    reason="Opt-in real GPU parity tests (set MESHDYNAMICS_RUN_GPU_TESTS=1 to run).",
)
def test_real_gpu_small_grid_dispatch_and_forced_resident_precond_parity(small_tapered):
    probe = gb.probe_cuda_availability()
    if not probe.available:
        pytest.skip(f"CUDA unavailable: {probe.reason}")
    ok_safe, safe_msg = _gpu_idle_for_opt_in_test()
    if not ok_safe:
        pytest.skip(f"GPU busy: {safe_msg}")

    settings = SolverSettings(timeout_s=60.0, memory_cap_mb=3584.0)
    out_cpu = solve_problem(small_tapered, settings, method="adaptive_p1_injected", backend="cpu")
    chk_cpu = verify_solution(small_tapered, out_cpu, settings)
    assert chk_cpu.passed, chk_cpu.reasons
    ref_se, ref_te = compute_independent_energies_general(small_tapered, out_cpu.u_m)

    # 1. Baseline spectral_resident on small mesh.
    out_base = solve_problem(
        small_tapered, settings, method="adaptive_p1_injected", backend="cuda", gpu_variant="spectral_resident"
    )
    assert out_base.reported_converged is True
    assert out_base.extra_meta["effective_gpu_variant"] == "spectral_resident"

    # 2. Opt-in resident_precond on small mesh MUST delegate to exact baseline spectral_resident
    #    with identical Newton & Krylov iteration counts.
    out_disp = solve_problem(
        small_tapered, settings, method="adaptive_p1_injected", backend="cuda", gpu_variant="resident_precond"
    )
    assert out_disp.reported_converged is True
    assert out_disp.extra_meta["requested_gpu_variant"] == "resident_precond"
    assert out_disp.extra_meta["effective_gpu_variant"] == "spectral_resident"
    assert "below_min_free_dofs" in str(out_disp.extra_meta["resident_precond_dispatch_reason"])
    assert out_disp.total_iters == out_base.total_iters
    assert out_disp.extra_meta["krylov_iters_total"] == out_base.extra_meta["krylov_iters_total"]

    # 3. Force resident_precond active (_resident_precond_min_free_dofs=0) inside _MultilevelLinear:
    #    verifies zero K/state D2H, real GPU block-Jacobi + Galerkin + Cholesky, and full CPU parity!
    out_rp = gb.solve_with_backend(
        small_tapered,
        settings,
        method="adaptive_p1_injected",
        backend="cuda",
        gpu_variant="resident_precond",
        cpu_runner=lambda p, c, m: solve_problem(p, c, method=m, backend="cpu"),
        _resident_precond_min_free_dofs=0,
    )
    assert out_rp.reported_converged is True, out_rp.failure_reason
    tel = out_rp.extra_meta["gpu_telemetry"]
    assert tel["effective_gpu_variant"] == "resident_precond"
    assert tel["k_d2h_copies"] == 0
    assert tel["state_d2h_copies"] == 0
    assert tel["gpu_diag_inv"] > 0
    assert tel["gpu_galerkin_build"] > 0
    assert tel["gpu_assembly"] > 0 and tel["gpu_residual"] > 0

    chk_rp = check_general_solution_independently(
        small_tapered,
        settings,
        out_rp,
        ref_u_m=out_cpu.u_m,
        ref_reactions_n=out_cpu.reaction_forces_n,
        ref_strain_energies_j=ref_se,
        ref_total_energies_j=ref_te,
        require_full_reference=True,
    )
    assert chk_rp.passed, chk_rp.reasons
    assert chk_rp.max_disp_rel_vs_ref is not None and chk_rp.max_disp_rel_vs_ref < 1.0e-6
    assert chk_rp.max_strain_energy_rel_vs_ref is not None and chk_rp.max_strain_energy_rel_vs_ref < 1.0e-6
    _assert_globals_untouched()


@pytest.mark.skipif(
    os.environ.get("MESHDYNAMICS_RUN_GPU_TESTS", "").strip() != "1",
    reason="Opt-in real GPU parity tests (set MESHDYNAMICS_RUN_GPU_TESTS=1 to run).",
)
def test_real_gpu_primitive_parity_diag3_non_spd_and_galerkin():
    import cupy as cp
    from cupyx.scipy import linalg as cplinalg
    from cupyx.scipy import sparse as csparse

    k = _make_block3_spd(18)
    slots = gb.build_csr_diag3_slots(k.indptr, k.indices, int(k.shape[0]))
    inv_cpu, ok_cpu = gb.cpu_csr_diag3_inv_sylvester(k, slots)
    assert ok_cpu is True

    kern_diag = cp.RawKernel(gb._CSR_DIAG3_INV_CUDA, "csr_diag3_inv", options=("--fmad=false",))
    raw_dev = cp.empty((18, 3, 3), dtype=cp.float64)
    inv_dev = cp.empty((18, 3, 3), dtype=cp.float64)
    flag_dev = cp.zeros(1, dtype=cp.int32)
    kern_diag(
        (1,),
        (256,),
        (
            np.int32(18),
            cp.asarray(k.data, dtype=cp.float64),
            cp.asarray(slots, dtype=cp.int32),
            raw_dev,
            inv_dev,
            flag_dev,
        ),
    )
    assert int(flag_dev.get().item()) == 0
    np.testing.assert_allclose(inv_dev.get(), inv_cpu, atol=1e-13, rtol=1e-13)

    # Inject indefinite 3x3 diagonal block -> GPU Sylvester flag must trip to 1.
    k_ind = k.tolil()
    k_ind[3, 3] = -2.0
    k_ind_csr = k_ind.tocsr()
    k_ind_csr.sort_indices()
    flag_dev.fill(0)
    kern_diag(
        (1,),
        (256,),
        (
            np.int32(18),
            cp.asarray(k_ind_csr.data, dtype=cp.float64),
            cp.asarray(slots, dtype=cp.int32),
            raw_dev,
            inv_dev,
            flag_dev,
        ),
    )
    assert int(flag_dev.get().item()) == 1

    # GPU block-aggregate Galerkin exact parity vs CPU H.galerkin_coarse (including >4 spill).
    rng = np.random.default_rng(23)
    coords = rng.uniform(0.0, 1.0, size=(18, 3))
    agg = np.repeat(np.arange(6, dtype=np.int64), 3)
    p0, _rb, col_off, h_agg = H.build_tentative_prolongator(coords, agg, 6)
    a = rng.standard_normal((54, 54))
    k_full = sparse.csr_matrix(a.T @ a + 4.0 * np.eye(54))
    k_full.sort_indices()
    kc_cpu = H.galerkin_coarse(k_full.tocsc(), p0).toarray()

    a_dev = csparse.csr_matrix(
        (
            cp.asarray(k_full.data, dtype=cp.float64),
            cp.asarray(k_full.indices, dtype=cp.int32),
            cp.asarray(k_full.indptr, dtype=cp.int32),
        ),
        shape=k_full.shape,
    )
    h_gpu = gb._GpuResidentPrecondHierarchy(
        cp,
        csparse.csr_matrix,
        cplinalg.solve_triangular,
        dinv_kernel=cp.RawKernel(gb._DINV3_CUDA, "dinv3", options=("--fmad=false",)),
        galerkin_kernel=cp.RawKernel(gb._GALERKIN_BLOCK_AGG_CUDA, "galerkin_block_agg_fp64", options=("--fmad=false",)),
        headroom_bytes=gb.MIN_DEVICE_HEADROOM_BYTES,
        n_fn=18,
        agg=agg,
        n_agg=6,
        radius=2,
    )
    try:
        h_gpu.upload_prolongator(p0, col_off, h_agg)
        h_gpu.refresh_galerkin_and_cholesky(a_dev, int(k_full.nnz))
        kc_gpu = (0.5 * (h_gpu.kc_dense_dev + h_gpu.kc_dense_dev.T)).get()
        rel_err = float(np.linalg.norm(kc_gpu - kc_cpu) / np.linalg.norm(kc_cpu))
        assert rel_err < 1.0e-13
    finally:
        h_gpu.close()
        cp.get_default_memory_pool().free_all_blocks()


@pytest.mark.skipif(
    os.environ.get("MESHDYNAMICS_RUN_GPU_TESTS", "").strip() != "1",
    reason="Opt-in real GPU parity tests (set MESHDYNAMICS_RUN_GPU_TESTS=1 to run).",
)
def test_real_gpu_cli_end_to_end_ab_and_independent_verify(tmp_path: Path):
    """End-to-end CLI solve + independent `fem verify` on a small synthetic mesh (spectral_resident vs resident_precond)."""
    probe = gb.probe_cuda_availability()
    if not probe.available:
        pytest.skip(f"CUDA unavailable: {probe.reason}")
    ok_safe, safe_msg = _gpu_idle_for_opt_in_test()
    if not ok_safe:
        pytest.skip(f"GPU busy: {safe_msg}")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    # 14x5x5 gives 1,512 free DOFs (< 2048 tiny-grid delegation) and 18x7x7 gives 2,940 free DOFs (>= 2048 active resident_precond!).
    prob_path = tmp_path / "cli_2940.npz"
    ex = subprocess.run(
        [sys.executable, "-m", "meshdynamics.cli", "fem", "example", "--out", str(prob_path), "--mesh-dims", "18", "7", "7"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ex.returncode == 0, ex.stderr

    for variant in ("spectral_resident", "resident_precond"):
        out_dir = tmp_path / f"run_{variant}"
        sp = subprocess.run(
            [
                sys.executable,
                "-m",
                "meshdynamics.cli",
                "fem",
                "solve",
                "--problem",
                str(prob_path),
                "--out-dir",
                str(out_dir),
                "--backend",
                "cuda",
                "--gpu-variant",
                variant,
                "--hard-timeout-s",
                "90",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert sp.returncode == 0, sp.stdout + sp.stderr
        meta = json.loads((out_dir / "verification.json").read_text(encoding="utf-8"))
        assert meta["status"] == "passed"
        assert meta["backend"]["active_backend"] == "cuda"
        assert meta["backend"]["fallback_occurred"] is False
        assert meta["backend"]["requested_gpu_variant"] == variant
        assert meta["backend"]["effective_gpu_variant"] == variant
        assert meta["independent_check"]["passed"] is True
        if variant == "resident_precond":
            assert meta["backend"]["gpu_telemetry"]["k_d2h_copies"] == 0
            assert meta["backend"]["gpu_telemetry"]["state_d2h_copies"] == 0
            assert meta["backend"]["gpu_telemetry"]["gpu_galerkin_build"] > 0

        vp = subprocess.run(
            [
                sys.executable,
                "-m",
                "meshdynamics.cli",
                "fem",
                "verify",
                "--problem",
                str(prob_path),
                "--solution",
                str(out_dir / "solution.npz"),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert vp.returncode == 0, vp.stdout + vp.stderr
        vmeta = json.loads(vp.stdout)
        assert vmeta["status"] == "passed"
        assert vmeta["independent_check"]["passed"] is True
