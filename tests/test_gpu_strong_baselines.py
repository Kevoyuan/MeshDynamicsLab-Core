"""Contract and adversarial tests for the Phase 2 strong-baseline benchmark runner (CI-safe)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from meshdynamics.general_mesh_research.contract import SolverOutput

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_gpu_strong_baselines.py"
_spec = importlib.util.spec_from_file_location("benchmark_gpu_strong_baselines", SCRIPT)
bm2 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bm2
_spec.loader.exec_module(bm2)


def _dummy_output(method: str = "m") -> SolverOutput:
    return SolverOutput(
        method=method,
        reported_converged=True,
        u_m=np.zeros((2, 4, 3), dtype=np.float64),
        reaction_forces_n=np.zeros((2, 4, 3), dtype=np.float64),
        total_iters=3,
        total_cutbacks=0,
        total_substeps=1,
        total_ls_evals=3,
        rejected_initial_guesses=0,
        setup_ms=1.0,
        assembly_ms=1.0,
        linear_solve_ms=1.0,
        residual_ls_ms=1.0,
        total_wall_ms=4.0,
    )


def _row(
    method: str,
    repeat: int,
    internal_ms: float = 100.0,
    *,
    call_ms: float | None = None,
    outer_ms: float | None = None,
    status: str = "passed",
    ref_method: str | None = bm2.NEWTON,
    ref_passed: bool = True,
    active_backend: str | None = None,
    gpu_telemetry: dict | None = None,
):
    is_gpu = method == bm2.CORE_GPU
    return {
        "case": "tapered-med",
        "method": method,
        "repeat": repeat,
        "status": status,
        "internal_solver_ms": internal_ms,
        "solver_ms": internal_ms,
        "call_wall_ex_preflight_ms": internal_ms if call_ms is None else call_ms,
        "outer_ms": (internal_ms + 20.0) if outer_ms is None else outer_ms,
        "verify_ms": 15.0,
        "newton_iters": 4,
        "timed_out": False,
        "active_backend": ("cuda" if is_gpu else "cpu") if active_backend is None else active_backend,
        "gpu_telemetry": (
            {"gpu_assembly": 4, "gpu_residual": 5, "gpu_rho": 4}
            if (is_gpu and gpu_telemetry is None)
            else gpu_telemetry
        ),
        "physical_pass": status == "passed",
        "check": {"passed": status == "passed"},
        "reference_method": ref_method,
        "reference_check": {"passed": ref_passed, "max_disp_rel_vs_ref": 1.0e-15},
    }


def test_bounded_specs_are_deterministic_and_distinct_from_multimesh():
    specs = bm2.bounded_case_specs("bounded")
    assert len(specs) == 5
    assert len({c["case"] for c in specs}) == 5
    assert specs == bm2.bounded_case_specs("bounded")
    assert all(c["seed"] >= 2027050100 for c in specs)
    assert {"tapered", "stepped", "warped", "delaunay"}.issubset({c["family"] for c in specs})


def test_summary_computes_matched_speedups_across_all_timing_boundaries():
    cases = [{"case": "tapered-med", "family": "tapered", "tier": "medium", "dof": 3000, "nodes": 1000, "tets": 5000, "status": "generated"}]
    internal = {bm2.NEWTON: 200.0, bm2.PYAMG: 150.0, bm2.CORE_CPU: 100.0, bm2.CORE_GPU: 50.0}
    call_w = {bm2.NEWTON: 200.0, bm2.PYAMG: 150.0, bm2.CORE_CPU: 120.0, bm2.CORE_GPU: 80.0}
    outer = {bm2.NEWTON: 240.0, bm2.PYAMG: 180.0, bm2.CORE_CPU: 160.0, bm2.CORE_GPU: 120.0}
    rows = [
        _row(m, r, internal[m], call_ms=call_w[m], outer_ms=outer[m])
        for m in bm2.ACTIVE_METHODS
        for r in range(2)
    ]
    opt = {bm2.PETSC_HYPRE: {"available": False, "status": "NOT_RUN", "reason": "petsc4py_not_installed"}}
    out = bm2.summarize_results(cases, rows, repeats=2, optional_status=opt)[0]
    assert out["all_active_methods_complete"] is True
    assert out["reference_method"] == bm2.NEWTON
    assert out["reference_status"] == "verified_cpu_reference"
    assert out["gpu_speedup_vs_newton"] == 4.0
    assert out["gpu_speedup_vs_pyamg"] == 3.0
    assert out["gpu_speedup_vs_core_cpu"] == 2.0
    assert out["gpu_speedup_vs_newton_call_wall"] == 2.5
    assert out["gpu_speedup_vs_core_cpu_call_wall"] == 1.5
    assert out["gpu_speedup_vs_newton_outer"] == 2.0
    assert out["methods"][bm2.PETSC_HYPRE]["status"] == "NOT_RUN"


def test_adversarial_all_cpu_failed_forbids_gpu_self_reference():
    """If all CPU baselines fail, CORE_GPU must NEVER be chosen as reference or ranked."""
    case_rows = [
        {"method": bm2.NEWTON, "repeat": 0, "check": {"passed": False}, "_output_ref": None},
        {"method": bm2.PYAMG, "repeat": 0, "check": {"passed": False}, "_output_ref": None},
        {"method": bm2.CORE_CPU, "repeat": 0, "check": {"passed": False}, "_output_ref": None},
        {"method": bm2.CORE_GPU, "repeat": 0, "check": {"passed": True}, "_output_ref": _dummy_output(bm2.CORE_GPU)},
    ]
    assert bm2.select_verified_cpu_reference(case_rows) is None

    # Even if a malformed row claims reference_method == CORE_GPU, summarize_results rejects it.
    cases = [{"case": "tapered-med", "family": "tapered", "tier": "medium", "dof": 3000, "nodes": 1000, "tets": 5000, "status": "generated"}]
    self_ref_rows = [
        _row(bm2.CORE_GPU, r, 50.0, ref_method=bm2.CORE_GPU, ref_passed=True)
        for r in range(2)
    ]
    out = bm2.summarize_results(cases, self_ref_rows, repeats=2)[0]
    assert out["reference_status"] == "NOT_RUN"
    assert out["methods"][bm2.CORE_GPU]["physical_passed"] == 2
    assert out["methods"][bm2.CORE_GPU]["passed"] == 0
    assert out["methods"][bm2.CORE_GPU]["complete"] is False
    assert "gpu_speedup_vs_core_cpu" not in out


def test_adversarial_reference_selection_independent_of_reversed_order():
    """Strict preference NEWTON > PYAMG > CORE_CPU regardless of trial execution order."""
    reversed_all = [
        {"method": bm2.CORE_GPU, "repeat": 0, "check": {"passed": True}, "_output_ref": _dummy_output(bm2.CORE_GPU)},
        {"method": bm2.CORE_CPU, "repeat": 0, "check": {"passed": True}, "_output_ref": _dummy_output(bm2.CORE_CPU)},
        {"method": bm2.PYAMG, "repeat": 0, "check": {"passed": True}, "_output_ref": _dummy_output(bm2.PYAMG)},
        {"method": bm2.NEWTON, "repeat": 1, "check": {"passed": True}, "_output_ref": _dummy_output(bm2.NEWTON)},
        {"method": bm2.NEWTON, "repeat": 0, "check": {"passed": True}, "_output_ref": _dummy_output(bm2.NEWTON)},
    ]
    chosen = bm2.select_verified_cpu_reference(reversed_all)
    assert chosen is not None and chosen["method"] == bm2.NEWTON and chosen["repeat"] == 0

    # Without Newton, PyAMG beats Core CPU even if Core CPU ran first.
    no_newton = [r for r in reversed_all if r["method"] != bm2.NEWTON]
    chosen2 = bm2.select_verified_cpu_reference(no_newton)
    assert chosen2 is not None and chosen2["method"] == bm2.PYAMG

    # Without Newton or PyAMG, Core CPU is selected (never GPU).
    only_core = [r for r in no_newton if r["method"] != bm2.PYAMG]
    chosen3 = bm2.select_verified_cpu_reference(only_core)
    assert chosen3 is not None and chosen3["method"] == bm2.CORE_CPU


def test_adversarial_missing_gpu_evidence_duplicate_rows_and_invalid_metrics():
    cases = [{"case": "tapered-med", "family": "tapered", "tier": "medium", "dof": 3000, "nodes": 1000, "tets": 5000, "status": "generated"}]

    # 1. GPU row missing active_backend='cuda' or zero GPU kernel counts -> rejected.
    bad_gpu_backend = [
        _row(bm2.CORE_GPU, r, 50.0, active_backend="cpu")
        for r in range(2)
    ]
    out1 = bm2.summarize_results(cases, bad_gpu_backend, repeats=2)[0]
    assert out1["methods"][bm2.CORE_GPU]["complete"] is False
    assert out1["methods"][bm2.CORE_GPU]["passed"] == 0

    bad_gpu_kernels = [
        _row(bm2.CORE_GPU, r, 50.0, gpu_telemetry={"gpu_assembly": 0, "gpu_residual": 0})
        for r in range(2)
    ]
    out2 = bm2.summarize_results(cases, bad_gpu_kernels, repeats=2)[0]
    assert out2["methods"][bm2.CORE_GPU]["complete"] is False

    # 2. Malformed duplicate repeat rows -> rejected.
    dup_rows = [_row(bm2.CORE_CPU, 0, 100.0), _row(bm2.CORE_CPU, 0, 100.0)]
    out3 = bm2.summarize_results(cases, dup_rows, repeats=2)[0]
    assert out3["methods"][bm2.CORE_CPU]["duplicate_rows_detected"] is True
    assert out3["methods"][bm2.CORE_CPU]["complete"] is False

    # 3. Nonfinite / negative / zero metrics on any timing boundary -> rejected.
    for bad_kw in (
        {"internal_ms": float("nan")},
        {"internal_ms": -5.0},
        {"call_ms": 0.0},
        {"outer_ms": float("inf")},
    ):
        rows = [_row(bm2.NEWTON, 0, **bad_kw), _row(bm2.NEWTON, 1, 100.0)]
        out4 = bm2.summarize_results(cases, rows, repeats=2)[0]
        assert out4["methods"][bm2.NEWTON]["complete"] is False
