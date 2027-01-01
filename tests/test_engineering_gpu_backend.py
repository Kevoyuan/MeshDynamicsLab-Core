"""Non-GPU CI-safe tests for the optional CUDA backend, routing, fallback, and concurrency.

Every test in this file runs deterministically on CPU-only machines without CuPy or a GPU.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from meshdynamics.adaptive_solver_research.candidate import V07_MULTILEVEL_CONFIG
from meshdynamics.adaptive_solver_research.p1_injected import fused_cache_factory, injected_diag_inverse
from meshdynamics.engineering import (
    BACKEND_CHOICES,
    DEFAULT_BACKEND,
    CudaOutOfMemoryError,
    CudaProbeResult,
    CudaRuntimeError,
    CudaTimeoutError,
    CudaUnavailableError,
    solve_problem,
    verify_solution,
)
from meshdynamics.engineering import cli as fem_cli
from meshdynamics.engineering import gpu_backend as gb
from meshdynamics.general_mesh_research.contract import ExplicitMeshProblem, SolverOutput, SolverSettings
from meshdynamics.general_mesh_research.g1_cache import ReorderedMeshCache
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon
from meshdynamics.multilevel_research import krylov as K
from meshdynamics.multilevel_research import mechanisms as mech
from meshdynamics.multilevel_research import smoothers as S

SETTINGS = SolverSettings()
FROZEN_ASM = ReorderedMeshCache.assemble_tangent_from_state
FROZEN_RES = ReorderedMeshCache.energy_and_force_with_state
FROZEN_BJ = S.fast_block_jacobi_inv
FROZEN_RHO = S.estimate_spectral_radius
FROZEN_PCG = mech.safeguarded_pcg
FROZEN_FGMRES = mech.right_fgmres


@pytest.fixture(scope="module")
def small_problem() -> ExplicitMeshProblem:
    prob, _meta = build_tapered_coupon(mesh_dims=(6, 3, 3), permute_seed=20270201)
    return prob


def _assert_globals_untouched() -> None:
    assert ReorderedMeshCache.assemble_tangent_from_state is FROZEN_ASM
    assert ReorderedMeshCache.energy_and_force_with_state is FROZEN_RES
    assert S.fast_block_jacobi_inv is FROZEN_BJ
    assert S.estimate_spectral_radius is FROZEN_RHO
    assert mech.safeguarded_pcg is FROZEN_PCG
    assert mech.right_fgmres is FROZEN_FGMRES


def _fake_converged(problem: ExplicitMeshProblem, method: str = "fake_gpu") -> SolverOutput:
    n_states = len(problem.load_schedule)
    n_nodes = problem.coordinates_m.shape[0]
    return SolverOutput(
        method=method,
        reported_converged=True,
        u_m=np.zeros((n_states, n_nodes, 3), dtype=np.float64),
        reaction_forces_n=np.zeros((n_states, n_nodes, 3), dtype=np.float64),
        total_iters=4,
        total_cutbacks=0,
        total_substeps=1,
        total_ls_evals=4,
        rejected_initial_guesses=0,
        setup_ms=1.0,
        assembly_ms=2.0,
        linear_solve_ms=3.0,
        residual_ls_ms=1.0,
        total_wall_ms=7.0,
    )


def _cpu_runner(prob: ExplicitMeshProblem, cfg: SolverSettings, method: str) -> SolverOutput:
    return solve_problem(prob, cfg, method=method, backend="cpu")


# --- lazy import & hygiene ----------------------------------------------------


def test_cpu_path_never_imports_cupy_or_torch():
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src")
    code = (
        "import sys;"
        "from meshdynamics.general_mesh_research.geometry import build_tapered_coupon;"
        "from meshdynamics.engineering import solve_problem, verify_solution;"
        "import meshdynamics.engineering.cli, meshdynamics.engineering.gpu_backend;"
        "p, _ = build_tapered_coupon(mesh_dims=(4, 2, 2));"
        "o_cpu = solve_problem(p);"
        "o_auto = solve_problem(p, backend='auto');"
        "assert verify_solution(p, o_cpu).passed;"
        "assert verify_solution(p, o_auto).passed;"
        "assert 'cupy' not in sys.modules, 'cupy imported on CPU/small-auto path';"
        "assert 'torch' not in sys.modules, 'torch imported on CPU path';"
        "print('ok')"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "ok" in res.stdout


def test_gpu_backend_has_no_global_monkey_patching():
    src = Path("src/meshdynamics/engineering/gpu_backend.py").read_text(encoding="utf-8")
    for banned in (
        "fused_cache_factory =",
        "safeguarded_pcg =",
        "right_fgmres =",
        "estimate_spectral_radius =",
        "ReorderedMeshCache.assemble_tangent_from_state =",
        "ReorderedMeshCache.energy_and_force_with_state =",
        "p1_kernel_patch",
    ):
        assert banned not in src


def test_pyproject_gpu_extras_have_accurate_platform_and_python_markers():
    text = Path("pyproject.toml").read_text(encoding="utf-8")
    assert "cuda13 = [" in text
    assert "cupy-cuda13x[ctk]>=14.3,<15" in text
    assert "python_version >= '3.11'" in text
    assert "platform_system == 'Windows' or platform_system == 'Linux'" in text


# --- validation & explicit error contracts ------------------------------------


def test_backend_validation_and_defaults(small_problem):
    assert DEFAULT_BACKEND == "cpu"
    assert BACKEND_CHOICES == ("cpu", "cuda", "auto")
    for bad in ("gpu", "metal", "", None, 123):
        with pytest.raises(ValueError, match="Unknown backend"):
            solve_problem(small_problem, backend=bad)  # type: ignore[arg-type]


def test_explicit_cuda_rejects_cpu_only_methods(small_problem):
    for method in ("v05_direct", "adaptive_p0"):
        with pytest.raises(CudaUnavailableError, match="cuda_unsupported_for_method"):
            solve_problem(small_problem, method=method, backend="cuda")
    _assert_globals_untouched()


def test_explicit_cuda_rejects_noncanonical_settings(small_problem):
    bad = dataclasses.replace(SETTINGS, rel_tol=1.0e-3)
    with pytest.raises(ValueError, match="noncanonical numerical setting"):
        solve_problem(small_problem, bad, backend="cuda")
    with pytest.raises(ValueError, match="noncanonical numerical setting"):
        solve_problem(small_problem, bad, backend="auto")


def test_estimate_gpu_memory_scales_with_problem_size():
    small_b = gb.estimate_gpu_memory_bytes(100, 300, 270)
    med_b = gb.estimate_gpu_memory_bytes(20_000, 100_000, 50_000)
    large_b = gb.estimate_gpu_memory_bytes(200_000, 1_000_000, 500_000)
    assert 0 < small_b < med_b < large_b


# --- mocked unavailable / OOM / timeout / fake-GPU routes ---------------------


def test_explicit_cuda_raises_when_unavailable(small_problem):
    unavailable = CudaProbeResult(available=False, reason="cupy_import_failed:ModuleNotFoundError:No module named 'cupy'")
    with pytest.raises(CudaUnavailableError, match="cupy_import_failed"):
        gb.solve_with_backend(
            small_problem,
            SETTINGS,
            method="adaptive_p1_injected",
            backend="cuda",
            cpu_runner=_cpu_runner,
            _probe_fn=lambda **_kw: unavailable,
        )
    _assert_globals_untouched()


def test_explicit_cuda_raises_oom_on_preflight_and_runtime_without_cpu_fallback(small_problem):
    cpu_calls = {"count": 0}

    def _spy_cpu(prob, cfg, method):
        cpu_calls["count"] += 1
        return _cpu_runner(prob, cfg, method)

    low_mem = CudaProbeResult(
        available=False,
        reason="cuda_insufficient_free_memory:free=128.0MiB<required_plus_headroom=768.0MiB",
        free_bytes=128 * 1024 * 1024,
        total_bytes=4096 * 1024 * 1024,
    )
    with pytest.raises(CudaOutOfMemoryError, match="insufficient_free_memory"):
        gb.solve_with_backend(
            small_problem,
            SETTINGS,
            method="adaptive_p1_injected",
            backend="cuda",
            cpu_runner=_spy_cpu,
            _probe_fn=lambda **_kw: low_mem,
        )
    assert cpu_calls["count"] == 0

    ok_probe = CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)

    def _boom_oom(*_a, **_kw):
        raise CudaOutOfMemoryError("simulated_device_oom")

    with pytest.raises(CudaOutOfMemoryError, match="simulated_device_oom"):
        gb.solve_with_backend(
            small_problem,
            SETTINGS,
            method="adaptive_p1_injected",
            backend="cuda",
            cpu_runner=_spy_cpu,
            _probe_fn=lambda **_kw: ok_probe,
            _gpu_runner=_boom_oom,
        )
    assert cpu_calls["count"] == 0
    _assert_globals_untouched()


def test_explicit_cuda_rejects_fake_gpu_zero_kernel_execution(small_problem):
    ok_probe = CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)

    def _fake_gpu(prob, _cfg, **_kw):
        return _fake_converged(prob), {"gpu_assembly": 0, "gpu_residual": 0}

    with pytest.raises(CudaRuntimeError, match="cuda_no_gpu_kernels_executed"):
        gb.solve_with_backend(
            small_problem,
            SETTINGS,
            method="adaptive_p1_injected",
            backend="cuda",
            cpu_runner=_cpu_runner,
            _probe_fn=lambda **_kw: ok_probe,
            _gpu_runner=_fake_gpu,
        )


def test_auto_conservative_routing_skips_probe_for_small_mesh_and_cpu_methods(small_problem):
    probe_calls = {"count": 0}

    def _spy_probe(**_kw):
        probe_calls["count"] += 1
        return CudaProbeResult(available=True, reason="ok")

    out_small = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="adaptive_p1_injected",
        backend="auto",
        cpu_runner=_cpu_runner,
        _probe_fn=_spy_probe,
    )
    assert probe_calls["count"] == 0
    assert out_small.extra_meta["active_backend"] == "cpu"
    assert out_small.extra_meta["attempted_backends"] == ["cpu"]
    assert "below_min_dof_threshold" in out_small.extra_meta["backend_route_reason"]
    assert verify_solution(small_problem, out_small, SETTINGS).passed

    out_direct = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="v05_direct",
        backend="auto",
        cpu_runner=_cpu_runner,
        _probe_fn=_spy_probe,
        _auto_min_free_dofs=1,
    )
    assert probe_calls["count"] == 0
    assert out_direct.extra_meta["active_backend"] == "cpu"
    assert "method_unsupported" in out_direct.extra_meta["backend_route_reason"]
    assert verify_solution(small_problem, out_direct, SETTINGS).passed


def test_auto_preflight_unavailable_routes_cleanly_to_cpu(small_problem):
    unavailable = CudaProbeResult(available=False, reason="no_cuda_device")
    out = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="adaptive_p1_injected",
        backend="auto",
        cpu_runner=_cpu_runner,
        _probe_fn=lambda **_kw: unavailable,
        _auto_min_free_dofs=1,
    )
    assert verify_solution(small_problem, out, SETTINGS).passed
    meta = out.extra_meta
    assert meta["requested_backend"] == "auto"
    assert meta["active_backend"] == "cpu"
    assert meta["attempted_backends"] == ["cpu"]
    assert meta["gpu_fallback_occurred"] is False
    assert "no_cuda_device" in meta["backend_route_reason"]


def test_auto_runtime_oom_falls_back_to_cpu_with_recorded_reason_and_remaining_budget(small_problem):
    ok_probe = CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)
    seen_cpu_timeout = {}

    def _boom_oom(*_a, **_kw):
        time.sleep(0.02)
        raise CudaOutOfMemoryError("device_oom_mid_solve")

    def _spy_cpu(prob, cfg, method):
        seen_cpu_timeout["timeout_s"] = cfg.timeout_s
        return _cpu_runner(prob, cfg, method)

    out = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="adaptive_p1_injected",
        backend="auto",
        cpu_runner=_spy_cpu,
        _probe_fn=lambda **_kw: ok_probe,
        _gpu_runner=_boom_oom,
        _rss_fn=lambda: 128.0,
        _auto_min_free_dofs=1,
    )
    assert verify_solution(small_problem, out, SETTINGS).passed
    meta = out.extra_meta
    assert meta["requested_backend"] == "auto"
    assert meta["active_backend"] == "cpu"
    assert meta["attempted_backends"] == ["cuda", "cpu"]
    assert meta["gpu_fallback_occurred"] is True
    assert "CudaOutOfMemoryError:device_oom_mid_solve" in meta["gpu_fallback_reason"]
    assert meta["gpu_fallback_policy"] == "auto_defined_device_fault_only_with_remaining_budget"
    assert 0.0 < seen_cpu_timeout["timeout_s"] < SETTINGS.timeout_s
    assert meta["gpu_remaining_budget_s"] == pytest.approx(seen_cpu_timeout["timeout_s"], rel=1e-6)
    _assert_globals_untouched()


def test_auto_does_not_fallback_on_timeout_or_insufficient_budget_or_rss_cap(small_problem):
    ok_probe = CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)
    cpu_calls = {"count": 0}

    def _spy_cpu(prob, cfg, method):
        cpu_calls["count"] += 1
        return _cpu_runner(prob, cfg, method)

    # 1. Explicit GPU timeout -> no CPU fallback.
    out_to = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="adaptive_p1_injected",
        backend="auto",
        cpu_runner=_spy_cpu,
        _probe_fn=lambda **_kw: ok_probe,
        _gpu_runner=lambda *_a, **_kw: (_ for _ in ()).throw(CudaTimeoutError("gpu_timeout_exceeded:gpu_pcg")),
        _auto_min_free_dofs=1,
    )
    assert cpu_calls["count"] == 0
    assert out_to.timed_out is True
    assert out_to.reported_converged is False
    assert out_to.extra_meta["attempted_backends"] == ["cuda"]
    assert out_to.extra_meta["gpu_fallback_occurred"] is False
    assert not verify_solution(small_problem, out_to, SETTINGS).passed

    # 2. OOM after >75% of timeout budget consumed -> insufficient remaining budget -> no CPU fallback.
    tight = dataclasses.replace(SETTINGS, timeout_s=0.05, timeout_penalty_s=120.0)

    def _slow_oom(*_a, **_kw):
        time.sleep(0.045)
        raise CudaOutOfMemoryError("late_oom")

    out_budget = gb.solve_with_backend(
        small_problem,
        tight,
        method="adaptive_p1_injected",
        backend="auto",
        cpu_runner=_spy_cpu,
        _probe_fn=lambda **_kw: ok_probe,
        _gpu_runner=_slow_oom,
        _rss_fn=lambda: 128.0,
        _auto_min_free_dofs=1,
    )
    assert cpu_calls["count"] == 0
    assert out_budget.timed_out is True
    assert out_budget.reported_converged is False
    assert out_budget.extra_meta["gpu_fallback_occurred"] is False
    assert "insufficient_remaining_budget" in (out_budget.failure_reason or "")

    # 3. OOM when host RSS already exceeds memory_cap_mb -> fail closed without CPU fallback.
    out_rss = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="adaptive_p1_injected",
        backend="auto",
        cpu_runner=_spy_cpu,
        _probe_fn=lambda **_kw: ok_probe,
        _gpu_runner=lambda *_a, **_kw: (_ for _ in ()).throw(CudaOutOfMemoryError("oom_high_rss")),
        _rss_fn=lambda: SETTINGS.memory_cap_mb + 128.0,
        _auto_min_free_dofs=1,
    )
    assert cpu_calls["count"] == 0
    assert out_rss.memory_exceeded is True
    assert out_rss.reported_converged is False
    assert out_rss.extra_meta["gpu_fallback_occurred"] is False
    assert not verify_solution(small_problem, out_rss, SETTINGS).passed


# --- explicit per-solve injection seams & concurrency -------------------------


def test_explicit_per_solve_seams_are_isolated_under_concurrency(small_problem):
    """Injected spectral/PCG/FGMRES callables stay strictly local to their solve under concurrency."""
    ref_cpu = mech._solve_v06_impl(
        small_problem,
        SETTINGS,
        method_name="cpu_ref",
        config=dict(V07_MULTILEVEL_CONFIG),
        cache_factory=fused_cache_factory,
        diag_inverse=injected_diag_inverse,
    )
    assert ref_cpu.reported_converged

    def _run_instrumented():
        counts = {"rho": 0, "pcg": 0, "fgmres": 0}

        def _rho(matvec, inv_blks, seed=12345, n_iters=15, v0=None):
            counts["rho"] += 1
            return FROZEN_RHO(matvec, inv_blks, seed=seed, n_iters=n_iters, v0=v0)

        def _pcg(matvec, precond, rhs, *, rtol, atol, maxiter=60, x0=None):
            counts["pcg"] += 1
            return K.safeguarded_pcg(matvec, precond, rhs, rtol=rtol, atol=atol, maxiter=maxiter, x0=x0)

        def _fgmres(matvec, precond, rhs, *, rtol, atol, restart=50, maxiter=8, x0=None):
            counts["fgmres"] += 1
            return K.right_fgmres(matvec, precond, rhs, rtol=rtol, atol=atol, restart=restart, maxiter=maxiter, x0=x0)

        out = mech._solve_v06_impl(
            small_problem,
            SETTINGS,
            method_name="inst",
            config={**V07_MULTILEVEL_CONFIG, "mf_selector": False},
            cache_factory=fused_cache_factory,
            diag_inverse=injected_diag_inverse,
            spectral_radius=_rho,
            pcg_solver=_pcg,
            fgmres_solver=_fgmres,
        )
        return out, counts

    def _run_plain():
        return mech._solve_v06_impl(
            small_problem,
            SETTINGS,
            method_name="plain",
            config=dict(V07_MULTILEVEL_CONFIG),
            cache_factory=fused_cache_factory,
            diag_inverse=injected_diag_inverse,
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(_run_instrumented)
        f2 = pool.submit(_run_instrumented)
        f3 = pool.submit(_run_plain)
        (out1, c1), (out2, c2), out_plain = f1.result(), f2.result(), f3.result()

    assert c1["rho"] > 0 and c1["pcg"] > 0
    assert c1 == c2
    assert np.array_equal(out_plain.u_m, ref_cpu.u_m)
    assert np.array_equal(out1.u_m, out2.u_m)
    assert verify_solution(small_problem, out1, SETTINGS).passed
    _assert_globals_untouched()


def test_injected_seam_exception_leaves_globals_untouched(small_problem):
    def _boom_rho(*_a, **_kw):
        raise CudaRuntimeError("injected_rho_error")

    with pytest.raises(CudaRuntimeError, match="injected_rho_error"):
        mech._solve_v06_impl(
            small_problem,
            SETTINGS,
            method_name="boom",
            config={**V07_MULTILEVEL_CONFIG, "mf_selector": False},
            cache_factory=fused_cache_factory,
            diag_inverse=injected_diag_inverse,
            spectral_radius=_boom_rho,
        )
    _assert_globals_untouched()


# --- CLI & watchdog integration ----------------------------------------------


def test_cli_backend_cuda_unavailable_fails_closed_without_artifacts(tmp_path, capsys, monkeypatch):
    prob_path = tmp_path / "p.npz"
    assert fem_cli.main(["example", "--out", str(prob_path), "--mesh-dims", "4", "2", "2"]) == 0
    capsys.readouterr()

    monkeypatch.setattr(
        gb,
        "probe_cuda_availability",
        lambda **_kw: CudaProbeResult(available=False, reason="cupy_import_failed:simulated"),
    )
    out_dir = tmp_path / "cuda_fail"
    rc = fem_cli.main(["solve", "--problem", str(prob_path), "--out-dir", str(out_dir), "--backend", "cuda"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["backend"] == "cuda"
    assert "CudaUnavailableError" in payload["error"]
    assert not (out_dir / "solution.npz").exists()
    assert not (out_dir / "verification.json").exists()


def test_cli_backend_auto_and_guarded_summary_contain_backend_telemetry(tmp_path, capsys):
    prob_path = tmp_path / "p.npz"
    assert fem_cli.main(["example", "--out", str(prob_path), "--mesh-dims", "4", "2", "2"]) == 0
    capsys.readouterr()

    out_dir = tmp_path / "auto_run"
    rc = fem_cli.main(["solve", "--problem", str(prob_path), "--out-dir", str(out_dir), "--backend", "auto"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "passed"
    assert payload["backend"]["requested_backend"] == "auto"
    assert payload["backend"]["active_backend"] == "cpu"
    assert payload["backend"]["attempted_backends"] == ["cpu"]
    assert payload["backend"]["fallback_occurred"] is False

    guarded_dir = tmp_path / "guarded_auto"
    rc2 = fem_cli.main([
        "solve",
        "--problem", str(prob_path),
        "--out-dir", str(guarded_dir),
        "--backend", "auto",
        "--hard-timeout-s", "30",
    ])
    assert rc2 == 0
    gpayload = json.loads(capsys.readouterr().out)
    assert gpayload["status"] == "passed"
    assert gpayload["backend"]["requested_backend"] == "auto"
    assert gpayload["backend"]["active_backend"] == "cpu"
    assert fem_cli.main(["verify", "--problem", str(prob_path), "--solution", str(guarded_dir / "solution.npz")]) == 0


def test_cli_rejects_unknown_backend(tmp_path):
    with pytest.raises(SystemExit):
        fem_cli.main(["solve", "--problem", str(tmp_path / "p.npz"), "--out-dir", str(tmp_path / "r"), "--backend", "tpu"])


# --- targeted failure-policy, deadline, and post-solve memory guard tests -----


def test_auto_preserves_gpu_numerical_nonconvergence_without_cpu_fallback(small_problem):
    ok_probe = CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)
    cpu_calls = {"count": 0}

    def _spy_cpu(prob, cfg, method):
        cpu_calls["count"] += 1
        return _cpu_runner(prob, cfg, method)

    def _nonconv_gpu(prob, _cfg, **_kw):
        out = _fake_converged(prob, method="v08_p1_injected_cuda")
        out.reported_converged = False
        out.failure_reason = "inc_4:line_search_exhausted"
        return out, {"gpu_assembly": 10, "gpu_residual": 25}

    out = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="adaptive_p1_injected",
        backend="auto",
        cpu_runner=_spy_cpu,
        _probe_fn=lambda **_kw: ok_probe,
        _gpu_runner=_nonconv_gpu,
        _rss_fn=lambda: 128.0,
        _auto_min_free_dofs=1,
    )
    assert cpu_calls["count"] == 0
    assert out.reported_converged is False
    assert out.failure_reason == "inc_4:line_search_exhausted"
    assert out.extra_meta["active_backend"] == "cuda"
    assert out.extra_meta["attempted_backends"] == ["cuda"]
    assert out.extra_meta["gpu_fallback_occurred"] is False
    assert not verify_solution(small_problem, out, SETTINGS).passed


def test_auto_never_masks_numerical_error_or_fake_gpu_execution(small_problem):
    ok_probe = CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)
    cpu_calls = {"count": 0}

    def _spy_cpu(prob, cfg, method):
        cpu_calls["count"] += 1
        return _cpu_runner(prob, cfg, method)

    with pytest.raises(gb.CudaNumericalError, match="nonfinite_gpu_tangent_matrix"):
        gb.solve_with_backend(
            small_problem,
            SETTINGS,
            method="adaptive_p1_injected",
            backend="auto",
            cpu_runner=_spy_cpu,
            _probe_fn=lambda **_kw: ok_probe,
            _gpu_runner=lambda *_a, **_kw: (_ for _ in ()).throw(
                gb.CudaNumericalError("nonfinite_gpu_tangent_matrix")
            ),
            _rss_fn=lambda: 128.0,
            _auto_min_free_dofs=1,
        )
    assert cpu_calls["count"] == 0

    with pytest.raises(gb.CudaFakeExecutionError, match="cuda_no_gpu_kernels_executed"):
        gb.solve_with_backend(
            small_problem,
            SETTINGS,
            method="adaptive_p1_injected",
            backend="auto",
            cpu_runner=_spy_cpu,
            _probe_fn=lambda **_kw: ok_probe,
            _gpu_runner=lambda prob, _cfg, **_kw: (_fake_converged(prob), {"gpu_assembly": 0, "gpu_residual": 0}),
            _rss_fn=lambda: 128.0,
            _auto_min_free_dofs=1,
        )
    assert cpu_calls["count"] == 0


def test_auto_falls_back_on_defined_cuda_device_runtime_fault(small_problem):
    ok_probe = CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)

    def _device_fault(*_a, **_kw):
        raise gb.CudaDeviceRuntimeError("gpu_pcg:CUDARuntimeError:driver_reset")

    out = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="adaptive_p1_injected",
        backend="auto",
        cpu_runner=_cpu_runner,
        _probe_fn=lambda **_kw: ok_probe,
        _gpu_runner=_device_fault,
        _rss_fn=lambda: 128.0,
        _auto_min_free_dofs=1,
    )
    assert verify_solution(small_problem, out, SETTINGS).passed
    assert out.extra_meta["active_backend"] == "cpu"
    assert out.extra_meta["attempted_backends"] == ["cuda", "cpu"]
    assert out.extra_meta["gpu_fallback_occurred"] is True
    assert "CudaDeviceRuntimeError" in out.extra_meta["gpu_fallback_reason"]


def test_soft_deadline_during_probe_and_post_solve_host_rss_guards(small_problem):
    tight = dataclasses.replace(SETTINGS, timeout_s=0.02, timeout_penalty_s=120.0)

    def _slow_probe(**_kw):
        time.sleep(0.03)
        return CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)

    out_cuda = gb.solve_with_backend(
        small_problem,
        tight,
        method="adaptive_p1_injected",
        backend="cuda",
        cpu_runner=_cpu_runner,
        _probe_fn=_slow_probe,
        _gpu_runner=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not launch after probe timeout")),
        _rss_fn=lambda: 128.0,
    )
    assert out_cuda.timed_out is True and out_cuda.reported_converged is False
    assert "gpu_timeout_during_probe" in (out_cuda.failure_reason or "")

    # Post-solve host RSS cap enforcement on explicit CUDA.
    ok_probe = CudaProbeResult(available=True, reason="ok", free_bytes=8 * 1024**3, total_bytes=12 * 1024**3)
    rss_seq = iter([128.0, SETTINGS.memory_cap_mb + 256.0])
    out_rss = gb.solve_with_backend(
        small_problem,
        SETTINGS,
        method="adaptive_p1_injected",
        backend="cuda",
        cpu_runner=_cpu_runner,
        _probe_fn=lambda **_kw: ok_probe,
        _gpu_runner=lambda prob, _cfg, **_kw: (_fake_converged(prob), {"gpu_assembly": 5, "gpu_residual": 6}),
        _rss_fn=lambda: next(rss_seq),
    )
    assert out_rss.memory_exceeded is True
    assert out_rss.reported_converged is False
    assert "host_rss_cap_exceeded" in (out_rss.failure_reason or "")


def test_sparse_symmetry_and_coarse_lu_self_verification():
    from scipy import sparse as sp
    from scipy.sparse.linalg import splu

    a = sp.csc_matrix(np.array([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]], dtype=np.float64))
    assert gb._sparse_symmetry_ok(a) is True
    lu_exact = splu(a, permc_spec="COLAMD")
    assert gb._coarse_matches_lu(a, lu_exact) is True

    # Shifted factorization MUST fail the identity check so GPU falls back to L@U reconstruction.
    a_shifted = (a + sp.diags([1.0e-3, 1.0e-3, 1.0e-3], format="csc")).tocsc()
    lu_shifted = splu(a_shifted, permc_spec="COLAMD")
    assert gb._coarse_matches_lu(a, lu_shifted) is False

    # Asymmetric matrix MUST fail sparse symmetry check.
    asym = sp.csc_matrix(np.array([[4.0, 2.0], [0.0, 4.0]], dtype=np.float64))
    assert gb._sparse_symmetry_ok(asym) is False
