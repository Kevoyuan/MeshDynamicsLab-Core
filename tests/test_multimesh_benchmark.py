"""Contract tests for the public benchmark reporter."""
from pathlib import Path
import importlib.util
import sys
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "benchmark_multimesh.py"
spec = importlib.util.spec_from_file_location("benchmark_multimesh", SCRIPT)
bm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = bm
spec.loader.exec_module(bm)

def row(method, repeat, elapsed=100.0, status="passed"):
    return {"case": "mesh-a", "method": method, "repeat": repeat, "status": status,
            "solver_ms": elapsed, "check": {"passed": status == "passed"},
            "reference_check": {"passed": status == "passed"},
            "outer_ms": elapsed + 10, "peak_rss_mib": 100.,
            "stages_ms": {"assembly": 20., "linear_solve": 50., "setup": 5., "residual_ls": 10.}}
def test_specs_are_unique_and_cover_topologies():
    specs = bm.case_specs()
    assert len(specs) == 12
    assert len({c["case"] for c in specs}) == 12
    assert {c["family"] for c in specs} == {"tapered", "stepped", "warped", "delaunay"}
    assert all(sum(c["family"] == f for c in specs) == 3 for f in {c["family"] for c in specs})
    assert specs == bm.case_specs()
def test_summary_requires_all_paired_verified_repeats():
    cases = [{"case": "mesh-a", "family": "tapered", "tier": "small", "dof": 1000, "status": "generated"}]
    rows = [row(m, i, 50. if m == bm.CORE else 100.) for m in bm.METHODS for i in range(3)]
    result = bm.summarize(cases, rows, 3)[0]
    assert result["speedup_vs_newton"] == 2.0
    assert result["speedup_vs_amg"] == 2.0
    for bad in (rows[:-1], [*rows, rows[0]], [dict(r, reference_check={"passed":False}) if r["method"]==bm.NEWTON and r["repeat"]==0 else r for r in rows]):
        out = bm.summarize(cases, bad, 3)[0]
        assert not out["all_methods_complete"]
def test_invalid_timing_cannot_be_ranked():
    cases = [{"case": "mesh-a", "family": "tapered", "tier": "small", "dof": 1000, "status": "generated"}]
    rows = [row(m, i) for m in bm.METHODS for i in range(3)]
    rows[0]["solver_ms"] = float("nan")
    out = bm.summarize(cases, rows, 3)[0]
    assert "speedup_vs_newton" not in out
def test_manifest_input_digest_mismatch(tmp_path):
    p = tmp_path / "input.npz"
    p.write_bytes(b"synthetic A")
    digest = bm.sha256_file(p)
    bm.assert_input_digest(p, digest)
    p.write_bytes(b"synthetic B")
    with pytest.raises(ValueError, match="digest"):
        bm.assert_input_digest(p, digest)

def test_locked_suite_refuses_manifest_digest_mismatch(tmp_path):
    suite=tmp_path/"suite"
    suite.mkdir()
    (suite/"manifest.json").write_text("{}")
    (suite/"manifest.sha256").write_text("0"*64)
    with pytest.raises(ValueError,match="digest"):
        bm.replay_locked_suite(tmp_path/"out",suite)
    assert not (tmp_path/"out").exists()
