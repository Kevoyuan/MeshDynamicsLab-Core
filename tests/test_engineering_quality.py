"""Public engineering boundary regressions, generated synthetic data only."""
import dataclasses
import json

import numpy as np
import pytest

from meshdynamics.engineering import solve_problem, verify_solution, write_solution_npz
from meshdynamics.engineering.cli import main
from meshdynamics.general_mesh_research.contract import ExplicitMeshProblem, SolverSettings
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon
from meshdynamics.general_mesh_research.g1_candidate import solve_g1_candidate


@pytest.fixture(scope="module")
def result():
    p, _ = build_tapered_coupon(mesh_dims=(4, 2, 2))
    return p, solve_problem(p)


def test_overlapping_mesh_never_passes_public_verify():
    p, _ = build_tapered_coupon(length_m=1., root_yz_m=(.05, .05),
        tip_yz_m=(.05, .05), mesh_dims=(25, 2, 2),
        youngs_modulus_pa=2e6, peak_force_n=.01)
    c = p.coordinates_m.copy()
    theta = c[:, 0] * 7.
    r = .15 + c[:, 1]
    c[:, 0] = r * np.sin(theta)
    c[:, 1] = r * np.cos(theta) - .15
    bad = dataclasses.replace(p, coordinates_m=c)
    output = solve_g1_candidate(bad, SolverSettings())
    assert output.reported_converged
    assert not verify_solution(bad, output).passed
    with pytest.raises(ValueError):
        solve_problem(bad)


@pytest.fixture
def bound_file(tmp_path, result):
    p, out = result
    problem_path = tmp_path / "problem.npz"
    digest = p.save_npz(problem_path)
    solution = tmp_path / "solution.npz"
    write_solution_npz(solution, p, out, problem_sha256=digest)
    return problem_path, solution


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(u_m=a["u_m"].astype(np.complex128)+1e6j),
    lambda a: a.update(reaction_forces_n=a["reaction_forces_n"].astype(np.float32)),
    lambda a: a.update(reported_converged=np.asarray("false")),
    lambda a: a.update(timed_out=np.asarray(0)),
    lambda a: a.update(total_iters=np.asarray(-99, dtype=np.int64)),
    lambda a: a.pop("problem_sha256"),
    lambda a: a.update(load_schedule=a["load_schedule"].astype(np.float32)),
    lambda a: a.update(method=np.asarray(["fake"])),
])
def test_cli_rejects_malformed_native_solution(bound_file, tmp_path, capsys, mutate):
    p, sol = bound_file
    with np.load(sol, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    mutate(a)
    bad = tmp_path / "bad.npz"
    np.savez_compressed(bad, **a)
    assert main(["verify", "--problem", str(p), "--solution", str(bad)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] != "passed"


def test_api_rejects_complex_output(result):
    p, out = result
    bad = dataclasses.replace(out, u_m=out.u_m.astype(np.complex128)+1e6j)
    assert not verify_solution(p, bad).passed


@pytest.mark.parametrize("kwargs", [
    {"num_threads": 0}, {"num_threads": 1.5}, {"memory_cap_mb": -1},
    {"timeout_s": float("nan")}, {"rel_tol": 1.0}, {"min_j_accept": 0.0},
])
def test_public_api_rejects_invalid_or_noncanonical_settings(result, kwargs):
    p, out = result
    settings = dataclasses.replace(SolverSettings(), **kwargs)
    with pytest.raises(ValueError):
        solve_problem(p, settings)
    with pytest.raises(ValueError):
        verify_solution(p, out, settings)


def test_direct_delegate_does_not_claim_injected_kernels(result):
    _, out = result
    assert out.extra_meta["delegated_route"] == "v05_direct_lbfgs"
    assert out.extra_meta["p1_kernels"] == []
    assert out.extra_meta["kernel_injection"] == "not_used"


def test_verify_reuses_strict_geometry_on_identical_input(result, monkeypatch):
    from meshdynamics.engineering import api
    p, out = result
    # Fresh equivalent content gets the same trusted validation result, but changed inputs do not.
    p2 = dataclasses.replace(p)
    assert verify_solution(p2, out).passed
    actual = api.validate_explicit_mesh_problem
    called = []
    def spy(*args, **kwargs):
        called.append(kwargs.get("check_geometric_intersections"))
        return actual(*args, **kwargs)
    monkeypatch.setattr(api, "validate_explicit_mesh_problem", spy)
    assert verify_solution(p2, out).passed
    assert not called
    changed = dataclasses.replace(p2, youngs_modulus_pa=p2.youngs_modulus_pa*1.1)
    assert not verify_solution(changed, out).passed
    assert called == [True]


def test_multilevel_kernel_telemetry_counts_real_calls(result):
    from meshdynamics.adaptive_solver_research.p1_injected import solve_v08_p1_injected
    from meshdynamics.adaptive_solver_research.selector import ROUTE_V06_MULTILEVEL
    p, _ = result
    out = solve_v08_p1_injected(p, SolverSettings(), force_route=ROUTE_V06_MULTILEVEL)
    assert out.reported_converged
    counts = out.extra_meta["p1_kernel_calls"]
    assert counts["fused_assemble_tangent"] > 0
    assert counts["csc_diag_block_gather"] > 0
    assert set(out.extra_meta["p1_kernels"]) == {k for k, v in counts.items() if v and k != "element_loop_diag_fallback"}


def test_guarded_cli_deadline_does_not_publish(bound_file, tmp_path, capsys):
    p, _ = bound_file
    out = tmp_path / "capped"
    assert main(["solve", "--problem", str(p), "--out-dir", str(out), "--hard-timeout-s", ".01"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "hard_wall_timeout"
    assert not (out / "solution.npz").exists()


def test_guarded_cli_memory_limit_does_not_publish(bound_file, tmp_path, capsys):
    pytest.importorskip("psutil")
    p, _ = bound_file
    out = tmp_path / "capped"
    assert main(["solve", "--problem", str(p), "--out-dir", str(out), "--hard-rss-cap-mib", "1"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "sampled_rss_cap_exceeded"
    assert not (out / "solution.npz").exists()


def test_guarded_cli_success_has_real_evidence(bound_file, tmp_path, capsys):
    pytest.importorskip("psutil")
    p, _ = bound_file
    out = tmp_path / "guarded"
    assert main(["solve", "--problem", str(p), "--out-dir", str(out),
                 "--hard-timeout-s", "30", "--hard-rss-cap-mib", "1024"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "passed"
    assert payload["resources"]["sampled_peak_rss_mib"] > 0
    assert payload["solution"]["path"] == str(out / "solution.npz")
    assert json.loads((out / "verification.json").read_text()) == payload
    assert main(["verify", "--problem", str(p), "--solution", str(out / "solution.npz")]) == 0


def test_unbound_api_solution_is_not_native_verification_pass(result, tmp_path, capsys):
    p, out = result
    problem_path = tmp_path / "p.npz"
    p.save_npz(problem_path)
    sol = tmp_path / "unbound.npz"
    write_solution_npz(sol, p, out)
    assert main(["verify", "--problem", str(problem_path), "--solution", str(sol)]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_invalid_api_writer_has_no_artifact(result, tmp_path):
    p, out = result
    path = tmp_path / "bad.npz"
    with pytest.raises(ValueError):
        write_solution_npz(path, p, dataclasses.replace(out, u_m=out.u_m.astype(np.complex128)))
    assert not path.exists()
    with pytest.raises(ValueError):
        write_solution_npz(path, p, out, problem_sha256="not-a-digest")
    assert not path.exists()


def test_empty_mesh_fails_closed(result):
    p, out = result
    empty = dataclasses.replace(p, coordinates_m=np.empty((0, 3), dtype=np.float64))
    assert not verify_solution(empty, out).passed
