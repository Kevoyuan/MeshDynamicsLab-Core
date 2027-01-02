"""Two matched native/portable full CLI pipelines, synthetic Gmsh coupons only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import statistics
import numpy as np
import meshio
from benchmark_engineering_pipeline import generate_case

CASES=(("small",(7,3,3),1.0,0.),("medium",(19,6,6),1.13,.027),("large",(32,8,8),1.07,.037))
MODES=("portable","native")
STAGES=("import","solve","verify","export")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def run(root,repeats):
    root.mkdir(exist_ok=False,parents=True)
    env=dict(os.environ)
    env.update({k:"2" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS")})
    manifest=[]
    for name,dims,grading,bulge in CASES:
        path=root/(name+".msh")
        dof=generate_case(path,dims,grading,bulge)
        manifest.append(dict(name=name,dof=dof,sha256=sha(path),dims=dims,grading=grading,bulge=bulge))
    (root/"manifest.json").write_text(json.dumps(dict(platform=platform.platform(),python=platform.python_version(),cases=manifest,repeats=repeats,force=[3,5,-55],young_pa=220000,poisson=.3,load_states=13,threads=2),indent=2))
    rows=[]
    for c in manifest:
        mesh=(root/(c["name"]+".msh")).resolve()
        ref=None
        for rep in range(repeats):
            for mode in MODES[::(-1 if rep%2 else 1)]:
                d=root/f"{c['name']}-{rep}-{mode}";d.mkdir()
                p=d/"problem.npz";out=d/"solve";sol=out/"solution.npz";vtu=d/"result.vtu"
                args=[
                    ["import-msh","--mesh",str(mesh),"--out",str(p),"--length-unit","mm","--clamp","clamp","--load","load","--force-n","3","5","-55","--young-pa","220000","--poisson",".3","--load-states","13"],
                    ["solve","--problem",str(p),"--out-dir",str(out),"--threads","2","--hard-timeout-s","180","--hard-rss-cap-mib","2048"],
                    ["verify","--problem",str(p),"--solution",str(sol)],
                    ["export-vtu","--problem",str(p),"--solution",str(sol),"--out",str(vtu)]]
                row=dict(case=c["name"],dof=c["dof"],mode=mode,repeat=rep,timings={},status="failed")
                try:
                    for stage,cmd in zip(STAGES,args):
                        t=time.perf_counter()
                        r=subprocess.run([sys.executable,"-m","meshdynamics.engineering.cli",*cmd,"--geometry",mode],env=env,capture_output=True,text=True,timeout=240)
                        row["timings"][stage]=time.perf_counter()-t
                        (d/(stage+".stdout.json")).write_text(r.stdout,encoding="utf-8")
                        (d/(stage+".stderr.log")).write_text(r.stderr,encoding="utf-8")
                        if r.returncode:raise RuntimeError(f"{stage} exit {r.returncode}")
                        report=json.loads(r.stdout)
                        if report["status"] not in ("passed","ok"):raise RuntimeError(f"{stage} status")
                        actual=report["solver"]["geometry_preflight_mode"] if stage=="solve" else report["geometry_preflight_mode"]
                        with np.load(p,allow_pickle=False) as z:
                            n=len(z["tetra_cells"])
                        expected="sphere" if n<2048 else ("sphere_batched" if mode=="portable" else "native_resource_mesh_scoped")
                        if actual!=expected:raise RuntimeError(f"{stage} incorrect route: {actual} != {expected}")
                    with np.load(sol,allow_pickle=False) as z:
                        a=z["u_m"].copy();b=z["reaction_forces_n"].copy()
                    m=meshio.read(vtu)
                    if not np.array_equal(m.point_data["displacement_m"],a[-1]):raise RuntimeError("VTU readback mismatch")
                    row.update(exact_to_first=bool(ref is None or (np.array_equal(ref[0],a) and np.array_equal(ref[1],b))),states=len(a),geometry=expected,problem_sha=sha(p),solution_sha=sha(sol),vtu_sha=sha(vtu))
                    if ref is None:ref=a,b
                    if not row["exact_to_first"]:raise RuntimeError("solution arrays differ")
                    row["status"]="passed";row["total_s"]=sum(row["timings"].values())
                except Exception as e:row["error"]=str(e)
                rows.append(row)
                (root/"trials.json").write_text(json.dumps(rows,indent=2))
                print(row,flush=True)
    result=[]
    for c in manifest:
        rr=[r for r in rows if r["case"]==c["name"]]; passed=all(r["status"]=="passed" for r in rr)
        report=dict(case=c["name"],dof=c["dof"],passed=passed)
        if passed:
            report["median_s"]={m:statistics.median(r["total_s"] for r in rr if r["mode"]==m) for m in MODES}
            report["median_stage_s"]={m:{stage:statistics.median(r["timings"][stage] for r in rr if r["mode"]==m) for stage in STAGES} for m in MODES}
            report["speedup"]=report["median_s"]["portable"]/report["median_s"]["native"]
        result.append(report)
    (root/"summary.json").write_text(json.dumps(result,indent=2))
    return all(r["passed"] for r in result)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--repeats",type=int,default=2)
    a=p.parse_args()
    if a.repeats<1:raise SystemExit("positive repeats required")
    raise SystemExit(0 if run(a.out.resolve(),a.repeats) else 2)
