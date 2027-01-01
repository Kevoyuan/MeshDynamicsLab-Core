"""Contract tests for the Phase 2 strong-baseline benchmark runner (non-GPU CI-safe)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_gpu_strong_baselines.py"
_spec = importlib.util.spec_from_file_location("benchmark_gpu_strong_baselines", SCRIPT)
bm2 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bm2
_spec.loader.exec_module(bm2)


def _row(method: str, repeat: int, solver_ms: float = 100.0, status: str = "passed"):
    return {
        "case": "tapered-med",
        "method": method,
        "repeat": repeat,
        "status": status,
        "solver_ms": solver_ms,
        "outer_ms": solver_ms + 20.0,
        "verify_ms": 15.0,
        "timed_out": False,
        "check": {"passed": status == "passed"},
        "reference_check": {"passed": status == "passed", "max_disp_rel_vs_ref": 1.0e-15},
    }


def test_bounded_specs_are_deterministic_and_distinct_from_multimesh():
    specs = bm2.bounded_case_specs("bounded")
    assert len(specs) == 5
    assert len({c["case"] for c in specs}) == 5
    assert specs == bm2.bounded_case_specs("bounded")
    assert all(c["seed"] >= 2027050100 for c in specs)
    assert {"tapered", "stepped", "warped", "delaunay"}.issubset({c["family"] for c in specs})


def test_summary_computes_paired_speedups_and_records_petsc_not_run():
    cases = [{"case": "tapered-med", "family": "tapered", "tier": "medium", "dof": 3000, "nodes": 1000, "tets": 5000, "status": "generated"}]
    times = {
        bm2.NEWTON: 200.0,
        bm2.PYAMG: 150.0,
        bm2.CORE_CPU: 100.0,
        bm2.CORE_GPU: 50.0,
    }
    rows = [_row(m, r, times[m]) for m in bm2.ACTIVE_METHODS for r in range(2)]
    opt = {bm2.PETSC_HYPRE: {"available": False, "status": "NOT_RUN", "reason": "petsc4py_not_installed"}}
    out = bm2.summarize_results(cases, rows, repeats=2, optional_status=opt)[0]
    assert out["all_active_methods_complete"] is True
    assert out["gpu_speedup_vs_newton"] == 4.0
    assert out["gpu_speedup_vs_pyamg"] == 3.0
    assert out["gpu_speedup_vs_core_cpu"] == 2.0
    assert out["core_cpu_speedup_vs_newton"] == 2.0
    assert out["methods"][bm2.PETSC_HYPRE]["status"] == "NOT_RUN"


def test_summary_never_ranks_failed_or_nan_trials():
    cases = [{"case": "tapered-med", "family": "tapered", "tier": "medium", "dof": 3000, "nodes": 1000, "tets": 5000, "status": "generated"}]
    rows = [_row(m, r, 100.0) for m in bm2.ACTIVE_METHODS for r in range(2)]
    rows[0]["solver_ms"] = float("nan")
    out = bm2.summarize_results(cases, rows, repeats=2)[0]
    assert out["all_active_methods_complete"] is False
    assert "gpu_speedup_vs_newton" not in out
    assert "gpu_speedup_vs_core_cpu" in out
