"""Public synthetic multi-topology FEM solver benchmark (POSIX cold processes).
Run from the repository root with PYTHONPATH=src; install pyamg==5.2.1 separately.
Solver-only and isolated-process timings are separate; excludes mesh generation/validation,
independent verification and exports. All failed or incomplete cases remain in the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from meshdynamics.general_mesh_research.contract import (
    ExplicitMeshProblem, MeshContractError, SolverSettings, machine_metadata,
    sha256_file, validate_explicit_mesh_problem,
)
from meshdynamics.general_mesh_research.geometry import (
    build_tapered_coupon, build_stepped_offset_coupon, build_warped_jittered_coupon,
    build_unstructured_delaunay_specimen,
)
from meshdynamics.general_mesh_research.runner import invoke_cold_subprocess
from meshdynamics.general_mesh_research.checker import (
    check_general_solution_independently, compute_independent_energies_general,
)
from meshdynamics.adaptive_solver_research.p1_injected import V08_P1_INJECTED_SPEC

NEWTON = "classical_newton_csc_colamd_quad"
CORE = "v08_p1_injected"
AMG = "v06_external_pyamg_sa_gmres"
METHODS = (NEWTON, CORE, AMG)
SPECS = {
    NEWTON: "", CORE: V08_P1_INJECTED_SPEC,
    AMG: "meshdynamics.multilevel_research.amg_baseline:solve_pyamg_newton_baseline",
}
BUILDERS = {"tapered": build_tapered_coupon, "stepped": build_stepped_offset_coupon,
            "warped": build_warped_jittered_coupon, "delaunay": build_unstructured_delaunay_specimen}
SETTINGS = SolverSettings()
REPO = Path(__file__).resolve().parents[1]
# Distinct frozen synthetic inputs from the published v0.8 engineering pipeline and old holdouts.
SEED_BASE = 2027010200


def case_specs():
    rows = []
    for fi, family in enumerate(BUILDERS):
        for ti, (tier, dims, h) in enumerate((
            ("small", (12, 5, 5), .060),
            ("medium", (22, 7, 7), .040),
            ("large", (34, 9, 9), .030),
        )):
            seed = SEED_BASE + fi * 10 + ti
            rng = np.random.default_rng(seed)
            kwargs = {
                "length_m": float(rng.uniform(.96, 1.07)),
                "youngs_modulus_pa": float(rng.uniform(200000., 240000.)),
                "poissons_ratio": float(rng.uniform(.28, .32)),
                "peak_force_n": float(rng.uniform(40., 55.)),
                "force_direction": (0.05, 0.10, -1.0),
                "euler_deg": tuple(float(a) for a in rng.uniform(-25., 25., 3)),
                "translation_m": tuple(float(a) for a in rng.uniform(-.15, .15, 3)),
                "permute_seed": seed,
            }
            if family == "delaunay":
                kwargs.update(h_target_m=h, seed=seed, lloyd_iters=6)
            else:
                kwargs["mesh_dims"] = dims
            if family == "tapered":
                kwargs.update(axial_grading=1.15, waist_bulge=.04)
            elif family == "warped":
                kwargs.update(jitter_seed=seed, jitter_fraction=.12, camber_z_m=.035, twist_deg=10.)
            rows.append({"case": f"{family}-{tier}", "family": family, "tier": tier,
                         "seed": seed, "parameters": kwargs})
    # Interleave families by tier so early partial results cover all mesh types.
    return sorted(rows, key=lambda x: (("small","medium","large").index(x["tier"]), x["family"]))


def json_compatible(value):
    """JSON has no NaN or Infinity. Failure/error metrics remain explicitly null."""
    if isinstance(value, dict):
        return {str(k): json_compatible(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_compatible(v) for v in value]
    if isinstance(value, np.generic):
        return json_compatible(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(json_compatible(value), indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def assert_input_digest(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"input digest mismatch: {Path(path).name}")


def summarize(cases, rows, repeats):
    summary = []
    for case in cases:
        out = {k: case[k] for k in ("case","family","tier","status")}
        out["dof"] = case.get("dof")
        out["methods"] = {}
        for m in METHODS:
            rr = [r for r in rows if r["case"] == case["case"] and r["method"] == m]
            valid = [r for r in rr if r["status"] == "passed"
                     and r.get("check", {}).get("passed") is True
                     and r.get("reference_check", {}).get("passed") is True
                     and isinstance(r.get("solver_ms"), (float,int))
                     and math.isfinite(r["solver_ms"]) and r["solver_ms"] > 0]
            complete = len(rr)==len(valid)==repeats and sorted(r["repeat"] for r in valid)==list(range(repeats))
            stats = {"passed": len(valid), "expected": repeats, "attempted": len(rr), "complete": complete}
            if complete:
                vals = [r["solver_ms"] for r in valid]
                stats.update(median_solver_ms=statistics.median(vals), min_solver_ms=min(vals), max_solver_ms=max(vals),
                             median_outer_ms=statistics.median(r["outer_ms"] for r in valid),
                             median_peak_rss_mib=statistics.median(r["peak_rss_mib"] for r in valid),
                             median_stages_ms={k: statistics.median(r["stages_ms"][k] for r in valid)
                                               for k in valid[0]["stages_ms"]})
            out["methods"][m] = stats
        mm = out["methods"]
        out["all_methods_complete"] = case["status"]=="generated" and all(mm[m]["complete"] for m in METHODS)
        for baseline, key in ((NEWTON,"speedup_vs_newton"),(AMG,"speedup_vs_amg")):
            if case["status"]=="generated" and mm[CORE]["complete"] and mm[baseline]["complete"]:
                out[key] = mm[baseline]["median_solver_ms"]/mm[CORE]["median_solver_ms"]
        summary.append(out)
    return summary


def generate(root):
    root.mkdir(exist_ok=False, parents=True)
    (root/"inputs").mkdir()
    cases = []
    with threadpool_limits(limits=SETTINGS.num_threads):
        for c in case_specs():
            c = dict(c)
            try:
                p, _ = BUILDERS[c["family"]](**c["parameters"])
                old = validate_explicit_mesh_problem(p, geometry_broadphase="sphere")
                new = validate_explicit_mesh_problem(p, geometry_broadphase="sphere_batched")
                if old.to_dict() != new.to_dict():
                    raise MeshContractError("strict geometry reports disagree")
                path = root/"inputs"/(c["case"]+".npz")
                p.save_npz(path)
                c.update(status="generated", dof=int(3*np.count_nonzero(~p.clamped_nodes)),
                         nodes=len(p.coordinates_m), tets=len(p.tetra_cells), states=len(p.load_schedule),
                         input=str(path.relative_to(root)), sha256=sha256_file(path),
                         quality=old.to_dict())
            except (MeshContractError, ValueError) as exc:
                c.update(status="generator_rejected", reason=str(exc))
            cases.append(c)
            print("GEN",c["case"],c["status"],c.get("dof"),c.get("reason",""),flush=True)
            write_json(root/"cases-generation.json",cases)
    return cases



def replay_locked_suite(root, locked):
    """Reuse exact synthetic NPZ bytes from an existing manifest, not its timings."""
    locked = Path(locked).resolve()
    mp = locked / "manifest.json"
    expected = (locked / "manifest.sha256").read_text().strip()
    assert_input_digest(mp, expected)
    old = json.loads(mp.read_text())
    cases = old["cases"]
    if len(cases) != 12 or len({c["case"] for c in cases}) != 12:
        raise ValueError("locked manifest must contain twelve unique cases")
    if set(c["family"] for c in cases) != set(BUILDERS):
        raise ValueError("locked manifest topology coverage changed")
    if old["settings"] != SETTINGS.to_dict() or old["methods"] != list(METHODS):
        raise ValueError("locked manifest numerical settings or methods changed")
    root.mkdir(exist_ok=False, parents=True)
    (root/"inputs").mkdir()
    result=[]
    with threadpool_limits(limits=SETTINGS.num_threads):
        for c in cases:
            c=dict(c)
            if c["status"]!="generated":
                result.append(c);continue
            relative=Path(c["input"])
            if relative != Path("inputs")/(c["case"]+".npz") or relative.is_absolute() or ".." in relative.parts:
                raise ValueError("invalid input path")
            source=locked/relative
            if source.is_symlink() or source.resolve().parent != locked/"inputs":
                raise ValueError("input escapes locked suite")
            assert_input_digest(source,c["sha256"])
            target=root/relative
            shutil.copyfile(source,target)
            assert_input_digest(target,c["sha256"])
            p=ExplicitMeshProblem.load_npz(target)
            old_report=validate_explicit_mesh_problem(p, geometry_broadphase="sphere")
            new_report=validate_explicit_mesh_problem(p, geometry_broadphase="sphere_batched")
            if old_report.to_dict()!=new_report.to_dict():
                raise MeshContractError("strict geometry reports disagree on replay")
            if c["dof"]!=int(3*np.count_nonzero(~p.clamped_nodes)) or c["states"]!=len(p.load_schedule):
                raise ValueError("manifest problem dimensions changed")
            c["quality"]=old_report.to_dict()
            result.append(c)
            print("REPLAY",c["case"],c["status"],c["dof"],flush=True)
            write_json(root/"cases-generation.json",result)
    return result,expected


def source_hashes():
    paths = [Path(__file__).resolve(), *sorted((REPO/"src"/"meshdynamics").rglob("*.py"))]
    return {str(p.relative_to(REPO)): sha256_file(p) for p in paths}


def run(root, repeats, locked=None):
    if os.name != "posix":
        raise RuntimeError("cold runner requires POSIX; run on Linux/macOS")
    if repeats < 3:
        raise ValueError("at least 3 repeats required")
    import pyamg
    if pyamg.__version__ != "5.2.1":
        raise RuntimeError("install the pinned PyAMG 5.2.1 benchmark baseline")
    cases, origin_digest = replay_locked_suite(root, locked) if locked is not None else (generate(root), None)
    manifest = {"schema":"meshdynamics.public.multimesh.v1", "scope":"synthetic development benchmark, not industrial certification",
                "cases":cases, "replayed_input_manifest_sha256":origin_digest, "repeats":repeats, "methods":list(METHODS), "settings":SETTINGS.to_dict(),
                "source_hashes":source_hashes(), "machine":machine_metadata(SETTINGS.num_threads),
                "pyamg_version":pyamg.__version__, "ordering":"cyclic method order by repeat",
                "timing_boundary":"external solver call including setup and iterations; separate isolated outer process; generation, preflight and independent checks excluded"}
    write_json(root/"manifest.json",manifest)
    (root/"manifest.sha256").write_text(sha256_file(root/"manifest.json")+"\n")
    rows=[]
    for c in cases:
        if c["status"] != "generated":
            continue
        path = root/c["input"]
        assert_input_digest(path,c["sha256"])
        p = ExplicitMeshProblem.load_npz(path)
        # Exact input bytes are bound to a strict geometry report before any timed invocation.
        ref = None
        for rep in range(repeats):
            for m in METHODS[rep%len(METHODS):]+METHODS[:rep%len(METHODS)]:
                row={"case":c["case"],"method":m,"repeat":rep,"input_sha256":c["sha256"]}
                try:
                    assert_input_digest(path,c["sha256"])
                    inv = invoke_cold_subprocess(m,path,SETTINGS,repo_root=REPO,
                                expected_input_sha256=c["sha256"],custom_solver_spec=SPECS[m])
                    o = inv.output
                    with threadpool_limits(limits=SETTINGS.num_threads):
                        chk = check_general_solution_independently(p,SETTINGS,o)
                        if m==NEWTON and chk.passed and ref is None:
                            es, et = compute_independent_energies_general(p,o.u_m)
                            ref=(o.u_m.copy(),o.reaction_forces_n.copy(),es,et)
                        ref_chk = (check_general_solution_independently(p,SETTINGS,o,
                            ref_u_m=ref[0], ref_reactions_n=ref[1], ref_strain_energies_j=ref[2],
                            ref_total_energies_j=ref[3], require_full_reference=True) if ref is not None else None)
                    extra=o.extra_meta or {}
                    row.update(solver_ms=o.total_wall_ms, outer_ms=inv.outer_process_wall_ms,
                        import_ms=inv.import_resolve_ms, peak_rss_mib=inv.peak_rss_mb,
                        stages_ms={"assembly":o.assembly_ms,"linear_solve":o.linear_solve_ms,
                                  "setup":o.setup_ms,"residual_ls":o.residual_ls_ms},
                        newton_iters=o.total_iters, cutbacks=o.total_cutbacks, line_search_evals=o.total_ls_evals,
                        route=extra.get("delegated_route"), active_linear=extra.get("active_regime",extra.get("active_linear")),
                        kernel_calls=extra.get("p1_kernel_calls",{}),
                        krylov_iters=extra.get("krylov_total_iters",extra.get("krylov_iters")),
                        threads=inv.worker_threadpool_info, timed_out=o.timed_out, memory_exceeded=o.memory_exceeded,
                        check=chk.to_dict(),reference_check=ref_chk.to_dict() if ref_chk else {"passed":False,"reason":"no_verified_newton_reference"},
                        status="passed" if chk.passed and ref_chk is not None and ref_chk.passed else "failed",
                        failure=o.failure_reason)
                except Exception as exc:
                    row.update(status="failed",failure=f"{type(exc).__name__}: {exc}")
                rows.append(row)
                write_json(root/"trials.json",rows)
                write_json(root/"summary.json",summarize(cases,rows,repeats))
                print("RUN",c["case"],rep,m,row["status"],row.get("solver_ms"),flush=True)
    report=summarize(cases,rows,repeats)
    write_json(root/"summary.json",report)
    return 0 if all(c["all_methods_complete"] for c in report) else 2


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--locked-suite",type=Path,help="copy exact inputs from a hash-verified generated suite")
    a=ap.parse_args()
    sys.exit(run(a.out.resolve(),a.repeats,a.locked_suite))
