"""Reproducible, bounded paired-agent experiment: independent evaluator, no auto-promotion.

Candidate files are supplied by two isolated runs. This runner never invokes a
model, never changes either candidate, and cannot guarantee an agent did not see
external data. Review candidate code before execution. Use isolated accounts and
externally retained locks for stronger adversarial secrecy.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import secrets
import statistics
import subprocess
import sys
import time
import numpy as np

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    spec=importlib.util.spec_from_file_location("candidate_under_test",path)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def normalized(value,task):
    if task=="exterior_face_keys":
        if not isinstance(value,set):raise TypeError("expected exterior face set")
        if any(not isinstance(row,tuple) or len(row)!=3 or any(not isinstance(x,(int,np.integer)) for x in row) for row in value):
            raise TypeError("invalid face set")
        return np.array(sorted(value),dtype=np.int64).reshape(-1,3)
    if not isinstance(value,np.ndarray) or value.dtype!=np.float64 or value.ndim!=1:raise TypeError("invalid weight array")
    return value

def digest(value):
    a=np.ascontiguousarray(value)
    h=hashlib.sha256(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes());return h.hexdigest()

def reference(task,args):
    if task=="exterior_face_keys":
        counts=Counter()
        for row in args[0]:
            a,b,c,d=map(int,row)
            for face in ((a,b,c),(a,b,d),(a,c,d),(b,c,d)):
                counts[tuple(sorted(face))]+=1
        return {k for k,v in counts.items() if v==1}
    n,faces,area=args
    total=float(np.sum(area))
    weights=np.zeros(n,dtype=np.float64)
    for face,w in zip(faces,area/(3.*total)):
        for vertex in face:weights[vertex]+=w
    return weights

def read_case(p,task):
    with np.load(p,allow_pickle=False) as z:
        if task=="exterior_face_keys":return (z["tets"],)
        return int(z["nodes"]),z["faces"],z["area"]

def generate(root):
    seed=secrets.randbits(64);rng=np.random.default_rng(seed)
    cases=[]
    for task in ("exterior_face_keys","surface_weights"):
        for layout,n in (("empty",0),("tiny",32),("repeated",30000),("random",65000),("shared",120000),("extreme",22000)):
            path=root/f"{task}-{layout}.npz"
            if task=="exterior_face_keys":
                if layout=="shared":
                    a=rng.integers(0,n*2,(n,4),dtype=np.int64);a[:,0:2]=[0,1]
                elif layout=="repeated":
                    a=np.repeat(rng.integers(0,n//2,(n//3,4),dtype=np.int64),3,axis=0)
                    a[::3]=a[::3,::-1]
                else:a=rng.integers(0,max(n*2,100),(n,4),dtype=np.int64)
                if layout=="extreme":a+=np.iinfo(np.int64).max-n*3
                rng.shuffle(a)
                np.savez_compressed(path,tets=a)
            else:
                nodes=max(10,n//3);face=rng.integers(0,nodes,(n,3),dtype=np.int64)
                if layout=="repeated":face[:]=[1,2,1]
                if layout=="shared":face[:,0]=0
                area=(10.**rng.uniform(-130,130,n)).astype(np.float64) if layout=="extreme" else rng.lognormal(0,2,n).astype(np.float64)
                np.savez_compressed(path,nodes=nodes,faces=face,area=area)
            args=read_case(path,task)
            ref=normalized(reference(task,args),task)
            cases.append(dict(task=task,case=layout,n=n,file=path.name,sha256=sha(path),expected=digest(ref)))
    return seed,cases

def worker(source,case,task):
    mod=load(source);args=read_case(case,task)
    before=[digest(a) for a in args if isinstance(a,np.ndarray)]
    t=time.perf_counter();value=getattr(mod,task)(*args);elapsed=time.perf_counter()-t
    # Linux ru_maxrss can inherit the parent's pre-exec high-water mark.
    # Read this process's post-exec VmHWM instead; retain old pilot evidence.
    with open("/proc/self/status",encoding="ascii") as f:
        line=next(line for line in f if line.startswith("VmHWM:"))
    peak=int(line.split()[1])/1024.
    out=normalized(value,task)
    return dict(seconds=elapsed,peak_rss_mib=peak,output_sha256=digest(out),
                input_unchanged=before==[digest(a) for a in args if isinstance(a,np.ndarray)])

def evaluate(bundle,repeats):
    bundle.mkdir(exist_ok=True,parents=True)
    spec=json.loads((bundle/"protocol.json").read_text())
    mode_files={"baseline":bundle/"baseline.py","plain":bundle/"plain/candidate.py","xhl":bundle/"xhl/candidate.py"}
    if repeats!=spec["replicates"]:raise ValueError("fixed repeat count from protocol")
    lock={"schema":"meshdynamics.hl-paired.v1","protocol_sha256":sha(bundle/"protocol.json"),
          "scorer_sha256":sha(Path(__file__)),"sources":{m:sha(p) for m,p in mode_files.items()},
          "python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform()}
    with (bundle/"study-freeze.json").open("x") as f:json.dump(lock,f,indent=2)
    holdout=bundle/"sealed-holdout";holdout.mkdir()
    seed,cases=generate(holdout)
    (bundle/"study-manifest.json").write_text(json.dumps(dict(seed=seed,cases=cases,repeats=repeats),indent=2))
    env=dict(os.environ);env.update({k:"2" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")})
    rows=[]
    for c in cases:
        for i in range(repeats):
            modes=list(mode_files)
            modes=modes[i:]+modes[:i]
            for m in modes:
                path=mode_files[m]
                row=dict(task=c["task"],case=c["case"],n=c["n"],mode=m,repeat=i,source_sha256=sha(path),input_sha256=sha(holdout/c["file"]),status="failed")
                try:
                    r=subprocess.run([sys.executable,str(Path(__file__).resolve()),"worker",str(path.resolve()),str((holdout/c["file"]).resolve()),c["task"]],
                                     env=env,capture_output=True,text=True,timeout=45,check=False)
                    if r.returncode:raise RuntimeError(f"worker exit {r.returncode}: {r.stderr[-1000:]}")
                    row.update(json.loads(r.stdout))
                    row["status"]="passed" if row["source_sha256"]==lock["sources"][m] and row["input_sha256"]==c["sha256"] and row["output_sha256"]==c["expected"] and row["input_unchanged"] else "failed"
                except Exception as e:row["error"]=str(e)
                rows.append(row)
                (bundle/"study-trials.json").write_text(json.dumps(rows,indent=2))
                print(c["task"],c["case"],i,m,row["status"],row.get("seconds"),flush=True)
    return audit(bundle)

def audit(bundle):
    spec=json.loads((bundle/"protocol.json").read_text());lock=json.loads((bundle/"study-freeze.json").read_text())
    if sha(bundle/"protocol.json")!=lock["protocol_sha256"] or sha(Path(__file__))!=lock["scorer_sha256"]:raise ValueError("protocol/scorer changed")
    for mode,rel in (("baseline","baseline.py"),("plain","plain/candidate.py"),("xhl","xhl/candidate.py")):
        if sha(bundle/rel)!=lock["sources"][mode]:raise ValueError("candidate changed")
    man=json.loads((bundle/"study-manifest.json").read_text());rows=json.loads((bundle/"study-trials.json").read_text())
    if man["repeats"]!=spec["replicates"]:raise ValueError("wrong repeat count")
    cases={(v["task"],v["case"]):v for v in man["cases"]}
    if len(cases)!=len(man["cases"]):raise ValueError("duplicate cases")
    for c in cases.values():
        p=bundle/"sealed-holdout"/c["file"]
        if sha(p)!=c["sha256"] or digest(normalized(reference(c["task"],read_case(p,c["task"])),c["task"]))!=c["expected"]:raise ValueError("holdout/reference changed")
    expected={(c["task"],c["case"],m,i) for c in cases.values() for m in lock["sources"] for i in range(man["repeats"])}
    seen=set()
    for r in rows:
        key=(r["task"],r["case"],r["mode"],r["repeat"])
        if key not in expected or key in seen:raise ValueError("unexpected/duplicate trial")
        seen.add(key)
        c=cases[(r["task"],r["case"])]
        r["valid"]=r["status"]=="passed" and r["n"]==c["n"] and r["source_sha256"]==lock["sources"][r["mode"]] and r["input_sha256"]==c["sha256"] and r.get("output_sha256")==c["expected"] and r.get("input_unchanged") is True and all(type(r.get(k)) in (int,float) and math.isfinite(r[k]) and r[k]>0 for k in ("seconds","peak_rss_mib"))
    if seen!=expected:raise ValueError("incomplete trial grid")
    report={}
    for task in spec["tasks"]:
        report[task]={}
        for mode in ("plain","xhl"):
            per=[]
            for key,c in cases.items():
                if key[0]!=task:continue
                a=[r for r in rows if (r["task"],r["case"])==key and r["mode"]=="baseline"]
                b=[r for r in rows if (r["task"],r["case"])==key and r["mode"]==mode]
                row=dict(case=key[1],n=c["n"],exact=all(r["valid"] for r in a+b))
                if row["exact"]:
                    old=statistics.median(r["seconds"] for r in a);new=statistics.median(r["seconds"] for r in b)
                    row.update(time_reduction=1-new/old,baseline_s=old,candidate_s=new,
                               baseline_rss=max(r["peak_rss_mib"] for r in a),candidate_rss=max(r["peak_rss_mib"] for r in b))
                per.append(row)
            target=[r for r in per if r["n"]>=spec["target_min_n"]]
            exact=all(r["exact"] for r in per)
            reductions=[r["time_reduction"] for r in target if r["exact"]]
            gates=dict(exact=exact,performance=exact and statistics.median(reductions)>=spec["primary_gate"]["median_time_reduction"],
                       regression=exact and all(r["time_reduction"]>=-spec["primary_gate"]["max_time_regression"] for r in target),
                       rss=exact and all(r["candidate_rss"]<=r["baseline_rss"] for r in target))
            report[task][mode]=dict(gates=gates,eligible=all(gates.values()),median_reduction=statistics.median(reductions) if reductions else None,cases=per)
    out=dict(scope=spec["scope"],trial_count=len(rows),valid=sum(r["valid"] for r in rows),results=report,
             conclusion="A two-task paired pilot; no equal-token or statistical-superiority claim. No automatic promotion.")
    (bundle/"study-audit.json").write_text(json.dumps(out,indent=2));return out

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="worker":
        print(json.dumps(worker(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])));raise SystemExit(0)
    p=argparse.ArgumentParser();p.add_argument("action",choices=("evaluate","audit"));p.add_argument("--bundle",required=True,type=Path);p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    print(json.dumps(evaluate(a.bundle.resolve(),a.repeats) if a.action=="evaluate" else audit(a.bundle.resolve()),indent=2))
