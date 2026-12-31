"""Cold-process comparison of the original sphere and conservative AABB-Linf broadphase."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

from meshdynamics.engineering.watchdog import peak_rss_mib
from meshdynamics.general_mesh_research.contract import (
    ExplicitMeshProblem, validate_explicit_mesh_problem, sha256_file,
)

MODES=("sphere","aabb_linf")
NAMES=("probe_20k_taper_rot_perm","probe_50k_taper_rot_perm")
def worker(path,mode):
    p=ExplicitMeshProblem.load_npz(path)
    with threadpool_limits(limits=2):
        t=time.perf_counter()
        q=validate_explicit_mesh_problem(p, geometry_broadphase=mode)
        elapsed=time.perf_counter()-t
    return {"mode":mode,"validate_s":elapsed,"peak_rss_mib":peak_rss_mib(),"quality":q.to_dict(),"sha256":sha256_file(path)}

def run(suite,out,repeats):
    out.mkdir(exist_ok=False,parents=True)
    manifest=json.loads((suite/"dev_manifest.json").read_text())
    rows=[]; summary=[]
    for name in NAMES:
        case=next(x for x in manifest["cases"] if x["case_id"]==name)
        p=suite/case["input_npz_relpath"]
        assert sha256_file(p)==case["input_npz_sha256"]
        for rep in range(repeats):
            for mode in (MODES if rep%2==0 else MODES[::-1]):
                t=time.perf_counter()
                result=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker","--path",str(p),
                    "--mode",mode,"--out",str(out)],capture_output=True,text=True,timeout=120,check=True)
                row=json.loads(result.stdout);row.update(case=name,repeat=rep,outer_s=time.perf_counter()-t)
                rows.append(row)
                (out/"trials.json").write_text(json.dumps(rows,indent=2))
                print(name,rep,mode,row["validate_s"],flush=True)
        rr=[r for r in rows if r["case"]==name]
        assert all(r["quality"]==rr[0]["quality"] for r in rr)
        a=[r for r in rr if r["mode"]==MODES[0]];b=[r for r in rr if r["mode"]==MODES[1]]
        av=statistics.median(r["validate_s"] for r in a);bv=statistics.median(r["validate_s"] for r in b)
        summary.append({"case":name,"dof":rr[0]["quality"]["n_free_dofs"],"sphere_s":av,MODES[1]+"_s":bv,
                       "median_reduction":1-bv/av,"sphere_peak_rss_mib":max(r["peak_rss_mib"] for r in a),
                       MODES[1]+"_peak_rss_mib":max(r["peak_rss_mib"] for r in b),"quality_identical":True})
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--suite",type=Path);ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--worker",action="store_true");ap.add_argument("--path",type=Path);ap.add_argument("--mode",choices=("sphere","aabb_linf","sphere_batched"));ap.add_argument("--candidate-mode",choices=("aabb_linf","sphere_batched"),default="aabb_linf")
    a=ap.parse_args()
    if a.worker: print(json.dumps(worker(a.path,a.mode)))
    else:
        MODES=("sphere",a.candidate_mode)
        run(a.suite,a.out,a.repeats)
