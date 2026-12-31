"""One real full-trajectory cProfile diagnostic on a public synthetic fixture.
This is explicitly not a timing benchmark; profiler overhead changes run times.
No private inputs and no changes to solver contracts. The independent physical check
does not replace an unavailable independent full reference for the 50k fixture.
"""
from __future__ import annotations
import argparse
import cProfile
import json
from pathlib import Path
import pstats

from threadpoolctl import threadpool_limits

from meshdynamics.adaptive_solver_research.p1_injected import solve_v08_p1_injected
from meshdynamics.general_mesh_research.contract import ExplicitMeshProblem, SolverSettings, sha256_file, machine_metadata
from meshdynamics.general_mesh_research.checker import check_general_solution_independently
from meshdynamics.general_mesh_research.runner import invoke_cold_subprocess

REPO = Path(__file__).resolve().parents[1]

def profiled_solver(problem, settings):
    prof=cProfile.Profile()
    out=prof.runcall(solve_v08_p1_injected,problem,settings)
    stats=pstats.Stats(prof)
    functions=[]
    for (path,line,name),(primitive,calls,tottime,cumtime,_) in stats.stats.items():
        functions.append({"module":Path(path).name,"line":line,"function":name,
                          "primitive_calls":primitive,"calls":calls,
                          "self_s":tottime,"cumulative_s":cumtime})
    out.extra_meta=dict(out.extra_meta or {})
    out.extra_meta["diagnostic_profile"]={
        "profile_total_s":stats.total_tt,
        "top_self":sorted(functions,key=lambda x:-x["self_s"])[:32],
        "top_cumulative":sorted(functions,key=lambda x:-x["cumulative_s"])[:32],
    }
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--input",type=Path,default=REPO/"fixtures/geometry-dev/inputs/probe_50k_taper_rot_perm.npz")
    a=ap.parse_args()
    settings=SolverSettings()
    p=ExplicitMeshProblem.load_npz(a.input)
    digest=sha256_file(a.input)
    inv=invoke_cold_subprocess("profile_v08_core",a.input,settings,repo_root=REPO,
        expected_input_sha256=digest,custom_solver_spec="profile_solver_internals:profiled_solver",
        extra_pythonpath=[Path(__file__).resolve().parent])
    o=inv.output
    with threadpool_limits(limits=2):
        chk=check_general_solution_independently(p,settings,o,check_geometric_intersections=True)
    data={"scope":"cProfile diagnostic only; not a speedup or full reference claim",
          "input":a.input.name,"sha256":digest,"machine":machine_metadata(2),
          "solver_ms_profiled":o.total_wall_ms,"peak_rss_mib":inv.peak_rss_mb,
          "stages_ms":{"setup":o.setup_ms,"assembly":o.assembly_ms,"linear_solve":o.linear_solve_ms,
                       "residual_ls":o.residual_ls_ms},"status":"passed" if chk.passed else "failed",
          "check":chk.to_dict(),"newton_iters":o.total_iters,"solver_metadata":o.extra_meta}
    from benchmark_multimesh import write_json
    write_json(a.out,data)
    print("PROFILE",data["status"],data["stages_ms"],flush=True)
    if not chk.passed:
        raise SystemExit(2)
