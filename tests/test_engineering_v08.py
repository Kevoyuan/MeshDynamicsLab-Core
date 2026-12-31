"""Source-only TDD suite for the v0.8 engineering preview.

No ignored artifacts, no torch, no benchmark: every case is generated deterministically from
the public coupon builder or built synthetically. Run from the repository root:

    PYTHONPATH=src pytest tests/test_engineering_v08.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from meshdynamics.adaptive_solver_research import candidate as cand
from meshdynamics.adaptive_solver_research import p1_candidate as p1
from meshdynamics.adaptive_solver_research import p1_injected as inj
from meshdynamics.adaptive_solver_research.candidate import (
    V07_MULTILEVEL_CONFIG,
    solve_adaptive_with_policy,
)
from meshdynamics.general_mesh_research.checker import check_general_solution_independently
from meshdynamics.general_mesh_research.contract import (
    ExplicitMeshProblem,
    SolverOutput,
    SolverSettings,
)
from meshdynamics.general_mesh_research.g1_cache import ReorderedMeshCache
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon
from meshdynamics.multilevel_research import smoothers as S
from meshdynamics.multilevel_research.mechanisms import _solve_v06_impl
from meshdynamics.nonlinear_fem import lame_parameters
from meshdynamics.adaptive_solver_research.selector import (
    ROUTE_V05_DIRECT,
    ROUTE_V06_MULTILEVEL,
)

SETTINGS = SolverSettings()
FROZEN_ASM = ReorderedMeshCache.assemble_tangent_from_state
FROZEN_BJ = S.fast_block_jacobi_inv


@pytest.fixture(scope="module")
def problem():
    prob, _meta = build_tapered_coupon(mesh_dims=(8, 3, 3))
    return prob


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    den = max(float(np.linalg.norm(b)), 1.0e-300)
    return float(np.linalg.norm(a - b)) / den


def _fake_output(converged: bool = True, method: str = "fake") -> SolverOutput:
    return SolverOutput(
        method=method,
        reported_converged=converged,
        u_m=np.zeros((1, 1, 3)),
        reaction_forces_n=np.zeros((1, 1, 3)),
        total_iters=1,
        total_cutbacks=0,
        total_substeps=1,
        total_ls_evals=1,
        rejected_initial_guesses=0,
        setup_ms=0.0,
        assembly_ms=0.0,
        linear_solve_ms=0.0,
        residual_ls_ms=0.0,
        total_wall_ms=1.0,
        failure_reason=None if converged else "fake_failure",
    )


def _synthetic_large_problem(n_nodes: int = 9000) -> ExplicitMeshProblem:
    """Cheap >=24k free-DOF problem; only the selector hard guard is exercised on it."""
    coords = np.zeros((n_nodes, 3), dtype=np.float64)
    coords[:, 0] = np.arange(n_nodes, dtype=np.float64)
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    clamped = np.zeros(n_nodes, dtype=bool)
    clamped[0] = True
    forces = np.zeros((n_nodes, 3), dtype=np.float64)
    return ExplicitMeshProblem(
        coordinates_m=coords,
        tetra_cells=tets,
        clamped_nodes=clamped,
        nodal_peak_forces_n=forces,
        youngs_modulus_pa=2.2e5,
        poissons_ratio=0.30,
        load_schedule=(0.0, 1.0),
    )


# --- hygiene / packaging -------------------------------------------------------


def test_package_version_is_a_preview():
    import meshdynamics

    assert meshdynamics.__version__ == "0.8.0.dev0"


def test_engineering_import_surface_does_not_import_torch():
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo / "src")
    code = (
        "import sys;"
        "import meshdynamics, meshdynamics.engineering, meshdynamics.engineering.cli;"
        "import meshdynamics.adaptive_solver_research.p1_injected;"
        "assert 'torch' not in sys.modules, 'torch imported on the dependency-light path';"
        "print('ok')"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "ok" in res.stdout


def test_no_runtime_global_patch_in_injected_module():
    src = Path("src/meshdynamics/adaptive_solver_research/p1_injected.py").read_text()
    for banned in ("p1_kernel_patch", "setattr(", "ReorderedMeshCache.assemble_tangent_from_state ="):
        assert banned not in src


def test_historical_p1_candidate_is_unchanged():
    """The v0.7 monkeypatch entry must still exist with its context manager."""
    assert hasattr(p1, "p1_kernel_patch")
    assert hasattr(p1, "solve_v07_p1_kernels")


# --- injection semantics -------------------------------------------------------


def test_injection_leaves_module_and_class_attributes_untouched(problem):
    out = inj.solve_v08_p1_injected(problem, SETTINGS, force_route=ROUTE_V06_MULTILEVEL)
    assert out.reported_converged
    assert ReorderedMeshCache.assemble_tangent_from_state is FROZEN_ASM
    assert S.fast_block_jacobi_inv is FROZEN_BJ
    assert out.extra_meta["kernel_injection"] == "per_solve_explicit"
    assert out.extra_meta["delegated_route"] == ROUTE_V06_MULTILEVEL


def test_injected_matches_historical_p1_exactly(problem):
    out_i = inj._delegate_injected(ROUTE_V06_MULTILEVEL, problem, SETTINGS)
    out_p = p1._delegate_p1(ROUTE_V06_MULTILEVEL, problem, SETTINGS)
    assert out_i.total_iters == out_p.total_iters
    assert out_i.total_cutbacks == out_p.total_cutbacks
    assert out_i.total_substeps == out_p.total_substeps
    assert out_i.total_ls_evals == out_p.total_ls_evals
    assert np.array_equal(out_i.u_m, out_p.u_m)
    assert np.array_equal(out_i.reaction_forces_n, out_p.reaction_forces_n)
    for key in ("tangent_assemblies", "krylov_iters_total", "smoother_refreshes", "hierarchy_builds"):
        assert out_i.extra_meta[key] == out_p.extra_meta[key], key


def test_injected_matches_frozen_v06_within_kernel_tolerance(problem):
    out_i = inj._delegate_injected(ROUTE_V06_MULTILEVEL, problem, SETTINGS)
    out_f = cand._delegate(ROUTE_V06_MULTILEVEL, problem, SETTINGS)
    assert out_i.total_iters == out_f.total_iters
    assert _rel(out_i.u_m, out_f.u_m) <= 1.0e-12
    assert _rel(out_i.reaction_forces_n, out_f.reaction_forces_n) <= 1.0e-12


def test_injected_solution_passes_independent_checker(problem):
    out = inj.solve_v08_p1_injected(problem, SETTINGS, force_route=ROUTE_V06_MULTILEVEL)
    chk = check_general_solution_independently(problem, SETTINGS, out)
    assert chk.passed, chk.reasons[:5]


def test_default_route_parity_with_historical_entry(problem):
    out_i = inj.solve_v08_p1_injected(problem, SETTINGS)
    out_p = p1.solve_v07_p1_kernels(problem, SETTINGS)
    assert out_i.extra_meta["delegated_route"] == out_p.extra_meta["delegated_route"]
    assert out_i.total_iters == out_p.total_iters
    assert np.array_equal(out_i.u_m, out_p.u_m)
    assert out_i.extra_meta["runtime_fallback"] == out_p.extra_meta["runtime_fallback"]


def test_default_injection_reproduces_frozen_engine_semantics(problem):
    """cache_factory/diag_inverse default to None -> frozen construction and frozen smoother."""
    out_default = _solve_v06_impl(
        problem, SETTINGS, method_name="t", config=dict(V07_MULTILEVEL_CONFIG)
    )
    out_explicit_none = _solve_v06_impl(
        problem,
        SETTINGS,
        method_name="t",
        config=dict(V07_MULTILEVEL_CONFIG),
        cache_factory=None,
        diag_inverse=None,
    )
    assert np.array_equal(out_default.u_m, out_explicit_none.u_m)
    assert out_default.total_iters == out_explicit_none.total_iters


def test_direct_route_uses_frozen_v05_entry_without_injection(problem, monkeypatch):
    calls = {"v05": 0, "v06": 0}

    def _fake_v05(p, s):
        calls["v05"] += 1
        return _fake_output()

    def _fake_v06(*a, **k):
        calls["v06"] += 1
        raise AssertionError("multilevel engine must not run on the direct route")

    monkeypatch.setattr(inj, "solve_g1_candidate", _fake_v05)
    monkeypatch.setattr(inj, "_solve_v06_impl", _fake_v06)
    inj._delegate_injected(ROUTE_V05_DIRECT, problem, SETTINGS)
    assert calls == {"v05": 1, "v06": 0}


def test_multilevel_route_passes_injection_and_keeps_regime_selector_disabled(problem, monkeypatch):
    seen = {}

    def _fake_v06(p, s, *, method_name, config=None, cache_factory=None, diag_inverse=None):
        seen["cache_factory"] = cache_factory
        seen["diag_inverse"] = diag_inverse
        seen["config"] = config
        return _fake_output()

    monkeypatch.setattr(inj, "_solve_v06_impl", _fake_v06)
    inj._delegate_injected(ROUTE_V06_MULTILEVEL, problem, SETTINGS)
    assert seen["cache_factory"] is inj.fused_cache_factory
    assert seen["diag_inverse"] is inj.injected_diag_inverse
    assert seen["config"]["regime_selector"] is False


def test_no_fine_direct_lu_at_or_above_24000(monkeypatch):
    big = _synthetic_large_problem()
    calls = {"v05": 0, "v06": 0}

    def _fake_v05(p, s):
        calls["v05"] += 1
        raise AssertionError("fine direct LU must never run at or above 24k free DOFs")

    def _fake_v06(p, s, *, method_name, config=None, cache_factory=None, diag_inverse=None):
        calls["v06"] += 1
        return _fake_output()

    monkeypatch.setattr(inj, "solve_g1_candidate", _fake_v05)
    monkeypatch.setattr(inj, "_solve_v06_impl", _fake_v06)
    out = inj.solve_v08_p1_injected(big, SETTINGS, force_route=ROUTE_V05_DIRECT)
    assert calls == {"v05": 0, "v06": 1}
    assert out.extra_meta["delegated_route"] == ROUTE_V06_MULTILEVEL
    assert out.extra_meta["route_decision"]["n_free_dofs"] >= 24000


def test_diag_inverse_uses_csc_gather_only_for_the_same_state(problem, monkeypatch):
    cache = inj.fused_cache_factory(problem)
    mu, lam = lame_parameters(problem.youngs_modulus_pa, problem.poissons_ratio)
    u = np.zeros(cache.n_dofs, dtype=np.float64)
    _e, _f, _minj, ok, st = cache.energy_and_force_with_state(u, mu, lam)
    assert ok and st is not None
    k, ok_a = cache.assemble_tangent_from_state(st, mu, lam)
    assert ok_a

    sentinel = {"calls": 0}

    def _sentinel(c, s, m, l):
        sentinel["calls"] += 1
        return FROZEN_BJ(c, s, m, l)

    monkeypatch.setattr(inj, "_FROZEN_DIAG_INVERSE", _sentinel)

    inv_same = inj.injected_diag_inverse(cache, st, mu, lam)
    assert sentinel["calls"] == 0
    ref = FROZEN_BJ(cache, st, mu, lam)
    assert _rel(inv_same, ref) <= 1.0e-15

    other_state = (st[0].copy(), st[1].copy())
    inv_other = inj.injected_diag_inverse(cache, other_state, mu, lam)
    assert sentinel["calls"] == 1
    assert _rel(inv_other, ref) <= 1.0e-15


def test_injected_failure_propagates_without_global_mutation(problem):
    def _boom(cache, state, mu, lam):
        raise RuntimeError("injected diag failure")

    with pytest.raises(RuntimeError, match="injected diag failure"):
        _solve_v06_impl(
            problem,
            SETTINGS,
            method_name="t",
            config=dict(V07_MULTILEVEL_CONFIG),
            cache_factory=inj.fused_cache_factory,
            diag_inverse=_boom,
        )
    assert ReorderedMeshCache.assemble_tangent_from_state is FROZEN_ASM
    assert S.fast_block_jacobi_inv is FROZEN_BJ

    def _bad_factory(p):
        raise ValueError("factory failure")

    with pytest.raises(ValueError, match="factory failure"):
        _solve_v06_impl(
            problem,
            SETTINGS,
            method_name="t",
            config=dict(V07_MULTILEVEL_CONFIG),
            cache_factory=_bad_factory,
        )
    assert ReorderedMeshCache.assemble_tangent_from_state is FROZEN_ASM
    assert S.fast_block_jacobi_inv is FROZEN_BJ


def test_concurrent_injected_solves_are_independent(problem):
    """Two injected solves in one process must not observe each other."""
    serial_a = inj._delegate_injected(ROUTE_V06_MULTILEVEL, problem, SETTINGS)
    serial_b = inj._delegate_injected(ROUTE_V06_MULTILEVEL, problem, SETTINGS)
    assert np.array_equal(serial_a.u_m, serial_b.u_m)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(inj._delegate_injected, ROUTE_V06_MULTILEVEL, problem, SETTINGS)
        fb = pool.submit(inj._delegate_injected, ROUTE_V06_MULTILEVEL, problem, SETTINGS)
        out_a, out_b = fa.result(), fb.result()

    for out in (out_a, out_b):
        assert out.total_iters == serial_a.total_iters
        assert np.array_equal(out.u_m, serial_a.u_m)
        assert out.reported_converged == serial_a.reported_converged
    assert ReorderedMeshCache.assemble_tangent_from_state is FROZEN_ASM
    assert S.fast_block_jacobi_inv is FROZEN_BJ


def test_concurrent_mixed_solves_keep_the_injected_path_isolated(problem):
    """The injected path must be unaffected by a concurrently patched historical solve.

    The frozen (non-injected) delegate is only held to kernel tolerance here: it reads module
    attributes at call time, so a concurrent historical patch may perturb it. That known
    hazard is exactly what the per-solve injection removes for the injected path.
    """
    tasks = {
        "injected": lambda: inj._delegate_injected(ROUTE_V06_MULTILEVEL, problem, SETTINGS),
        "p1_patch": lambda: p1._delegate_p1(ROUTE_V06_MULTILEVEL, problem, SETTINGS),
        "frozen": lambda: cand._delegate(ROUTE_V06_MULTILEVEL, problem, SETTINGS),
    }
    serial = {name: fn() for name, fn in tasks.items()}
    serial["frozen"] = tasks["frozen"]()  # determinism check of the unpatched engine
    assert np.array_equal(serial["frozen"].u_m, tasks["frozen"]().u_m)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {name: pool.submit(fn) for name, fn in tasks.items()}
        concurrent = {name: fut.result() for name, fut in futures.items()}

    for name in ("injected", "p1_patch"):
        assert concurrent[name].total_iters == serial[name].total_iters, name
        assert np.array_equal(concurrent[name].u_m, serial[name].u_m), name
        assert concurrent[name].reported_converged == serial[name].reported_converged, name

    assert concurrent["frozen"].total_iters == serial["frozen"].total_iters
    assert _rel(concurrent["frozen"].u_m, serial["frozen"].u_m) <= 1.0e-12

    assert ReorderedMeshCache.assemble_tangent_from_state is FROZEN_ASM
    assert S.fast_block_jacobi_inv is FROZEN_BJ


def test_injected_entry_matches_p0_entry_on_forced_multilevel(problem):
    out_i = inj.solve_v08_p1_injected(problem, SETTINGS, force_route=ROUTE_V06_MULTILEVEL)
    out_0 = solve_adaptive_with_policy(
        problem, SETTINGS, force_route=ROUTE_V06_MULTILEVEL
    )
    assert out_i.extra_meta["delegated_route"] == out_0.extra_meta["delegated_route"]
    assert out_i.total_iters == out_0.total_iters
    assert _rel(out_i.u_m, out_0.u_m) <= 1.0e-12


# --- CLI -----------------------------------------------------------------------


def _cli(*argv):
    from meshdynamics.engineering import cli as fem_cli

    return fem_cli.main(list(argv))


def test_cli_example_writes_npz_and_refuses_overwrite(tmp_path, capsys):
    out = tmp_path / "example.npz"
    assert _cli("example", "--out", str(out)) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert out.exists()
    assert payload["n_free_dofs"] > 0

    before = out.read_bytes()
    assert _cli("example", "--out", str(out)) == 2
    err = json.loads(capsys.readouterr().out)
    assert err["status"] == "error"
    assert "overwrite" in err["error"]
    assert out.read_bytes() == before


def test_cli_solve_writes_real_npz_and_json_and_refuses_overwrite(tmp_path, capsys):
    prob_path = tmp_path / "p.npz"
    assert _cli("example", "--out", str(prob_path)) == 0
    capsys.readouterr()

    out_dir = tmp_path / "run"
    assert _cli("solve", "--problem", str(prob_path), "--out-dir", str(out_dir)) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "passed"
    assert summary["independent_check"]["passed"] is True
    assert summary["solver"]["reported_converged"] is True
    assert "not a certification" in summary["note"]

    sol = out_dir / "solution.npz"
    ver = out_dir / "verification.json"
    assert sol.exists() and ver.exists()
    with np.load(sol, allow_pickle=False) as z:
        u = z["u_m"]
        assert u.dtype == np.float64
        assert np.all(np.isfinite(u))
        assert float(np.max(np.abs(u))) > 0.0
    assert json.loads(ver.read_text())["status"] == "passed"

    sol_before = sol.read_bytes()
    ver_before = ver.read_bytes()
    assert _cli("solve", "--problem", str(prob_path), "--out-dir", str(out_dir)) == 2
    capsys.readouterr()
    assert sol.read_bytes() == sol_before
    assert ver.read_bytes() == ver_before


def test_cli_verify_rechecks_saved_solution(tmp_path, capsys):
    prob_path = tmp_path / "p.npz"
    assert _cli("example", "--out", str(prob_path)) == 0
    out_dir = tmp_path / "run"
    assert _cli("solve", "--problem", str(prob_path), "--out-dir", str(out_dir)) == 0
    capsys.readouterr()
    assert _cli("verify", "--problem", str(prob_path), "--solution", str(out_dir / "solution.npz")) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "passed"
    assert payload["independent_check"]["passed"] is True


def test_cli_rejects_invalid_problem(tmp_path, capsys):
    bad = tmp_path / "bad.npz"
    bad.write_text("not an npz", encoding="utf-8")
    assert _cli("solve", "--problem", str(bad), "--out-dir", str(tmp_path / "run")) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["error"].startswith("invalid_problem:")
    assert not (tmp_path / "run" / "solution.npz").exists()


def test_cli_returns_nonzero_on_nonconverged(tmp_path, capsys, monkeypatch):
    from meshdynamics.engineering import cli as fem_cli

    prob_path = tmp_path / "p.npz"
    assert _cli("example", "--out", str(prob_path)) == 0
    capsys.readouterr()

    def _fake_solve(problem, settings, *, method):
        return _fake_output(converged=False, method=method)

    monkeypatch.setattr(fem_cli, "solve_problem", _fake_solve)
    out_dir = tmp_path / "run"
    assert _cli("solve", "--problem", str(prob_path), "--out-dir", str(out_dir)) == 2
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "failed"
    assert summary["solver"]["reported_converged"] is False
    assert summary["independent_check"]["passed"] is False


def test_cli_rejects_unknown_method(tmp_path, capsys):
    prob_path = tmp_path / "p.npz"
    assert _cli("example", "--out", str(prob_path)) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit):
        _cli("solve", "--problem", str(prob_path), "--out-dir", str(tmp_path / "r"), "--method", "nope")


def test_cli_rejects_non_npz_path_and_nonfinite_limits(tmp_path, capsys):
    assert _cli("example", "--out", str(tmp_path / "example")) == 2
    assert not (tmp_path / "example.npz").exists()
    capsys.readouterr()
    p = tmp_path / "p.npz"
    assert _cli("example", "--out", str(p)) == 0
    capsys.readouterr()
    for flag in ("--timeout-s", "--memory-cap-mb"):
        assert _cli("solve", "--problem", str(p), "--out-dir", str(tmp_path / "r"), flag, "nan") == 2
        assert json.loads(capsys.readouterr().out)["error"].startswith("invalid_limits:")


def test_api_solution_writer_refuses_overwrite(problem, tmp_path):
    from meshdynamics.engineering import write_solution_npz
    path = tmp_path / "result.npz"
    output = inj.solve_v08_p1_injected(problem, SETTINGS)
    write_solution_npz(path, problem, output)
    data = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_solution_npz(path, problem, output)
    assert path.read_bytes() == data


def test_cli_verify_rejects_mismatched_solution_metadata(tmp_path, capsys):
    p = tmp_path / "p.npz"
    assert _cli("example", "--out", str(p)) == 0
    capsys.readouterr()
    out = tmp_path / "run"
    assert _cli("solve", "--problem", str(p), "--out-dir", str(out)) == 0
    capsys.readouterr()
    with np.load(out / "solution.npz", allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    other = tmp_path / "other.npz"
    data["problem_sha256"] = np.asarray("0" * 64)
    np.savez_compressed(other, **data)
    assert _cli("verify", "--problem", str(p), "--solution", str(other)) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "solution_input_sha256_mismatch"
