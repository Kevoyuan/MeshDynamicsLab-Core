"""Reproducible, cold-process Gmsh-to-verified-VTU benchmark (synthetic coupons only).

Baseline: existing strong classical consistent Newton, fresh CSC COLAMD factorization,
quadratic continuation. Both methods use identical input bytes, canonical tolerances,
independent verification, bound NPZ and VTU exports. Report stage times, not an
industrial/commercial solver comparison or new holdout qualification.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import meshio
import numpy as np
from threadpoolctl import threadpool_limits

from meshdynamics.engineering import solve_problem, verify_solution, write_solution_npz
from meshdynamics.engineering.api import _strict_preflight
from meshdynamics.engineering.mesh_io import read_gmsh_problem, write_vtu
from meshdynamics.general_mesh_research.baselines import solve_classical_newton_csc_colamd_quad
from meshdynamics.general_mesh_research.checker import (
    check_general_solution_independently, compute_independent_energies_general,
)
from meshdynamics.general_mesh_research.contract import (
    ExplicitMeshProblem, SolverOutput, SolverSettings, _analyze_faces_and_dual_graph, sha256_file,
)
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon

CASES = (
    ("small", (8, 3, 3), 1.0, 0.0),
    ("medium", (24, 5, 5), 1.15, 0.03),
    ("large", (36, 7, 7), 1.1, 0.02),
)
METHODS = ("classical_newton_csc_colamd_quad", "adaptive_p1_injected")
FORCE = [3., 5., -55.]
THREADS = 2


def generate_case(path, dims, grading, bulge):
    p, _ = build_tapered_coupon(mesh_dims=dims, axial_grading=grading, waist_bulge=bulge)
    f, _, _ = _analyze_faces_and_dual_graph(p.tetra_cells)
    x = p.coordinates_m[:, 0]
    left = f[np.all(np.isclose(x[f], x.min()), axis=1)]
    right = f[np.all(np.isclose(x[f], x.max()), axis=1)]
    tags = [np.full(len(left), 1), np.full(len(right), 2), np.full(len(p.tetra_cells), 3)]
    meshio.write(path, meshio.Mesh(p.coordinates_m * 1000,
        [("triangle", left), ("triangle", right), ("tetra", p.tetra_cells)],
        cell_data={"gmsh:physical": tags, "gmsh:geometrical": tags},
        field_data={"clamp": np.array([1, 2]), "load": np.array([2, 2]), "solid": np.array([3, 3])}),
        file_format="gmsh22", binary=True)
    return int(np.count_nonzero(~p.clamped_nodes)*3)


def worker(mesh, directory, method):
    directory.mkdir()
    timings = {}
    start = time.perf_counter()
    with threadpool_limits(limits=THREADS), contextlib.redirect_stdout(sys.stderr):
        t = time.perf_counter()
        p, _ = read_gmsh_problem(mesh, length_unit="mm", clamp="clamp", load="load",
                                 force_n=FORCE, young_pa=220000., poisson=.3, load_states=13)
        psha = p.save_npz(directory/"problem.npz")
        timings["import_validate_npz_s"] = time.perf_counter()-t
        t = time.perf_counter()
        if method == METHODS[0]:
            _strict_preflight(p)
            out = solve_classical_newton_csc_colamd_quad(p, SolverSettings())
        else:
            out = solve_problem(p)
        timings["solve_s"] = time.perf_counter()-t
        t = time.perf_counter()
        check = verify_solution(p, out)
        timings["verify_s"] = time.perf_counter()-t
        if not check.passed:
            raise RuntimeError(f"unverified solution: {check.reasons}")
        t = time.perf_counter()
        ssha = write_solution_npz(directory/"solution.npz", p, out, problem_sha256=psha)
        vsha = write_vtu(directory/"result.vtu", p, out, state=len(p.load_schedule)-1)
        reread = meshio.read(directory/"result.vtu")
        if not np.array_equal(reread.point_data["displacement_m"], out.u_m[-1]):
            raise RuntimeError("VTU readback mismatch")
        if sha256_file(directory/"solution.npz") != ssha or sha256_file(directory/"result.vtu") != vsha:
            raise RuntimeError("export digest mismatch")
        timings["export_vtu_npz_readback_s"] = time.perf_counter()-t
    timings["pipeline_s"] = time.perf_counter()-start
    return {"method": method, "dof": int(np.count_nonzero(~p.clamped_nodes)*3), "load_states":len(p.load_schedule),
            "timings":timings,"iters":out.total_iters,"check":check.to_dict(),
            "mesh_sha256":sha256_file(mesh),"problem_sha256":psha,"solution_sha256":ssha,"vtu_sha256":vsha,
            "actual_linear":(out.extra_meta or {}).get("active_linear",(out.extra_meta or {}).get("active_regime"))}


def output_from_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return SolverOutput(method=str(z["method"]), reported_converged=bool(z["reported_converged"]),
            u_m=z["u_m"], reaction_forces_n=z["reaction_forces_n"], total_iters=int(z["total_iters"]),
            total_cutbacks=0,total_substeps=0,total_ls_evals=0,rejected_initial_guesses=0,
            setup_ms=0.,assembly_ms=0.,linear_solve_ms=0.,residual_ls_ms=0.,total_wall_ms=0.)


def run(root, repeats):
    root.mkdir(exist_ok=False,parents=True)
    fixtures = root/"fixtures";fixtures.mkdir()
    rows=[]; manifest=[]
    for case,dims,grading,bulge in CASES:
        path=fixtures/(case+".msh")
        dof=generate_case(path,dims,grading,bulge)
        manifest.append({"case":case,"dims":dims,"grading":grading,"bulge":bulge,
                         "dof":dof,"mesh":str(path.relative_to(root)),"sha256":sha256_file(path)})
    (root/"manifest.json").write_text(json.dumps({"scope":"fresh synthetic development engineering pipeline, not industrial",
        "cases":manifest,"methods":METHODS,"repeats":repeats,"settings":SolverSettings().to_dict(),"force_N":FORCE,
        "platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,
        "meshio":meshio.__version__,"ordering":"alternating method order by repeat"},indent=2))
    env=dict(os.environ)
    env.update({k:str(THREADS) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS")})
    for c in manifest:
        mesh=(root/c["mesh"]).resolve()
        for rep in range(repeats):
            for method in (METHODS if rep%2==0 else METHODS[::-1]):
                directory=root/f'{c["case"]}-{rep}-{method}'
                t=time.perf_counter()
                try:
                    result=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",
                        "--mesh",str(mesh),"--out",str(directory),"--method",method],
                        env=env,capture_output=True,text=True,timeout=180,check=False)
                    outer=time.perf_counter()-t
                    if result.returncode:
                        raise RuntimeError(result.stderr[-2000:] or result.stdout[-2000:])
                    row=json.loads(result.stdout)
                    row["cold_outer_s"]=outer;row["status"]="passed"
                except Exception as exc:
                    row={"status":"failed","error":str(exc),"method":method,"cold_outer_s":time.perf_counter()-t}
                row.update(case=c["case"],repeat=rep,directory=str(directory.relative_to(root)))
                rows.append(row)
                (root/"trials.json").write_text(json.dumps(rows,indent=2))
                print(c["case"],rep,method,row["status"],row.get("cold_outer_s"),flush=True)
    # No timing is used for reference verification. Every candidate trial is independently
    # compared with the first verified classical solution, plus physical gates for each run.
    with threadpool_limits(limits=THREADS):
        for c in manifest:
            selected=[r for r in rows if r["case"]==c["case"]]
            ref=next((r for r in selected if r["method"]==METHODS[0] and r["status"]=="passed"),None)
            if ref is None: continue
            d=root/ref["directory"]
            p=ExplicitMeshProblem.load_npz(d/"problem.npz");ref_out=output_from_npz(d/"solution.npz")
            strain,total=compute_independent_energies_general(p,ref_out.u_m)
            for row in selected:
                if row["status"]!="passed": continue
                dd=root/row["directory"]
                if row["problem_sha256"] != ref["problem_sha256"]:
                    row["status"]="failed";row["error"]="problem_sha_mismatch";continue
                o=output_from_npz(dd/"solution.npz")
                check=check_general_solution_independently(p,SolverSettings(),o,ref_u_m=ref_out.u_m,
                    ref_reactions_n=ref_out.reaction_forces_n,ref_strain_energies_j=strain,
                    ref_total_energies_j=total,require_full_reference=True)
                row["reference_check"]=check.to_dict()
                if not check.passed: row["status"]="failed"
    (root/"trials.json").write_text(json.dumps(rows,indent=2))
    summary=[]
    for c in manifest:
        methods={}
        for m in METHODS:
            rr=[r for r in rows if r["case"]==c["case"] and r["method"]==m]
            good=[r for r in rr if r["status"]=="passed" and r.get("reference_check",{}).get("passed")]
            if len(good)!=repeats:
                methods[m]={"passed":len(good),"total":len(rr)}; continue
            methods[m]={"passed":len(good),"total":len(rr),"median_cold_outer_s":statistics.median(r["cold_outer_s"] for r in good),
                "median_stage_s":{k:statistics.median(r["timings"][k] for r in good) for k in good[0]["timings"]},
                "min_cold_outer_s":min(r["cold_outer_s"] for r in good),"max_cold_outer_s":max(r["cold_outer_s"] for r in good)}
        record={"case":c["case"],"dof":c["dof"],"methods":methods}
        if all(methods[m]["passed"]==repeats for m in METHODS):
            record["cold_speedup"]=methods[METHODS[0]]["median_cold_outer_s"]/methods[METHODS[1]]["median_cold_outer_s"]
        summary.append(record)
    (root/"summary.json").write_text(json.dumps(summary,indent=2))
    if not all(r["status"]=="passed" and r.get("reference_check",{}).get("passed") for r in rows): return 2
    return 0


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--worker",action="store_true");ap.add_argument("--mesh",type=Path)
    ap.add_argument("--method",choices=METHODS)
    a=ap.parse_args()
    if a.worker: print(json.dumps(worker(a.mesh,a.out,a.method)))
    else: sys.exit(run(a.out.resolve(),a.repeats))
