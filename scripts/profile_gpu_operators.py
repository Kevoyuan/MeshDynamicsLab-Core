"""CUDA feasibility: exact FP64 sparse action of public synthetic elasticity tangents.

This is not a nonlinear solver speedup. Input and numerical operator are identical.
Compare CPU CSC/CSR/BSR3 against GPU CSR, including round trips and upload/refresh.
No changes to production code, no mixed-precision runtime.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import cupy as cp
from cupyx.scipy.sparse import csr_matrix as gpu_csr

from meshdynamics.general_mesh_research.contract import ExplicitMeshProblem, machine_metadata, sha256_file
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon
from meshdynamics.general_mesh_research.g1_cache import ReorderedMeshCache
from meshdynamics.adaptive_solver_research.kernels import FusedAssembler, affine_state
from meshdynamics.nonlinear_fem import lame_parameters

ROOT = Path(__file__).resolve().parents[1]
STREAM = cp.cuda.Stream.null
N=64
REPEATS=7

def med(values):
    return {"median_ms":statistics.median(values),"min_ms":min(values),"max_ms":max(values),"samples_ms":values}

def cpu_pass(matrix, vectors):
    t=time.perf_counter()
    for i in range(N):
        matrix.dot(vectors[i%len(vectors)])
    return (time.perf_counter()-t)*1000/N

def resident_pass(matrix,vectors):
    STREAM.synchronize()
    start=cp.cuda.Event();end=cp.cuda.Event()
    begin=time.perf_counter()
    start.record(STREAM)
    for i in range(N):
        y=matrix.dot(vectors[i%len(vectors)])
    end.record(STREAM)
    end.synchronize()
    return (time.perf_counter()-begin)*1000/N, cp.cuda.get_elapsed_time(start,end)/N

def transfer_pass(matrix,vectors):
    STREAM.synchronize()
    begin=time.perf_counter()
    for i in range(min(N,16)):
        matrix.dot(cp.asarray(vectors[i%len(vectors)])).get()
    STREAM.synchronize()
    return (time.perf_counter()-begin)*1000/min(N,16)

def upload(matrix):
    STREAM.synchronize()
    t=time.perf_counter()
    g=gpu_csr((cp.asarray(matrix.data),cp.asarray(matrix.indices),cp.asarray(matrix.indptr)),shape=matrix.shape)
    STREAM.synchronize()
    return g,(time.perf_counter()-t)*1000

def fp64_error(gpu,cpu):
    return float(np.linalg.norm(gpu-cpu)/max(np.linalg.norm(cpu),1e-300))

def probe(name,p,input_sha):
    t=time.perf_counter()
    cache=ReorderedMeshCache(p,ordering="rcm",build_csc_scatter=True)
    mu,lam=lame_parameters(p.youngs_modulus_pa,p.poissons_ratio)
    _,_,j,ok,st=affine_state(cache,p.coordinates_m,(1.06,.97,.985),mu,lam)
    if not ok or st is None: raise RuntimeError("invalid tangent state")
    k,ok=FusedAssembler(cache).assemble(st,mu,lam)
    if not ok: raise RuntimeError("tangent failed")
    k.sort_indices()
    csr=k.tocsr(); bsr=k.tobsr(blocksize=(3,3))
    setup_ms=(time.perf_counter()-t)*1000
    rng=np.random.default_rng(2027010401)
    vv=[rng.standard_normal(cache.n_free) for _ in range(8)]
    cv=[cp.asarray(v) for v in vv]
    gg,_=upload(csr)
    refs=[csr.dot(v) for v in vv]
    error=max(fp64_error(gg.dot(v).get(),r) for v,r in zip(cv,refs))
    if error>1e-12 or not math.isfinite(error):raise RuntimeError(f"FP64 sparse mismatch {error}")
    for m in (k,csr,bsr):
        for v in vv: m.dot(v)
    for v in cv: gg.dot(v)
    STREAM.synchronize()
    warm_until=time.perf_counter()+1.5
    while time.perf_counter()<warm_until: resident_pass(gg,cv)
    samples={m:[] for m in ("cpu_csc","cpu_csr","cpu_bsr3","gpu_resident_wall","gpu_resident_event","gpu_host_roundtrip","full_upload","numeric_refresh")}
    ops=("cpu_csc","cpu_csr","cpu_bsr3","gpu_resident","gpu_host_roundtrip")
    for r in range(REPEATS):
        order=ops[r%len(ops):]+ops[:r%len(ops)]
        for op in order:
            if op=="gpu_resident":
                wall,event=resident_pass(gg,cv)
                samples["gpu_resident_wall"].append(wall);samples["gpu_resident_event"].append(event)
            elif op=="gpu_host_roundtrip":samples[op].append(transfer_pass(gg,vv))
            else:samples[op].append(cpu_pass(dict(cpu_csc=k,cpu_csr=csr,cpu_bsr3=bsr)[op],vv))
        newg,elapsed=upload(csr)
        samples["full_upload"].append(elapsed)
        t=time.perf_counter();newg.data.set(csr.data);STREAM.synchronize()
        samples["numeric_refresh"].append((time.perf_counter()-t)*1000)
    # Diagnostic FP32 error, never a substitute for FP64 acceptance.
    gf32=gg.astype(cp.float32)
    e32=max(fp64_error(gf32.dot(v.astype(cp.float32)).get().astype(np.float64),r) for v,r in zip(cv,refs))
    result={k:med(v) for k,v in samples.items()}
    fastest=min(result[m]["median_ms"] for m in ("cpu_csc","cpu_csr","cpu_bsr3"))
    delta=fastest-result["gpu_resident_wall"]["median_ms"]
    return {"case":name,"input_sha256":input_sha,"dof":cache.n_free,"nnz":int(csr.nnz),"tets":cache.n_tets,
            "affine_min_j":j,"cpu_assembly_setup_ms":setup_ms,"fp64_max_rel_action_error":error,"fp32_diagnostic_rel_action_error":e32,
            "matrix_bytes":int(csr.data.nbytes+csr.indices.nbytes+csr.indptr.nbytes),
            "timings":result,"resident_speedup_vs_best_cpu":fastest/result["gpu_resident_wall"]["median_ms"],
            "roundtrip_speedup_vs_best_cpu":fastest/result["gpu_host_roundtrip"]["median_ms"],
            "full_upload_break_even_matvecs":result["full_upload"]["median_ms"]/delta if delta>0 else None,
            "numeric_refresh_break_even_matvecs":result["numeric_refresh"]["median_ms"]/delta if delta>0 else None}

def dense_probe():
    rng=np.random.default_rng(2027010402)
    a=rng.standard_normal((1024,1024));b=rng.standard_normal((1024,1024))
    ref=a@b; data={}
    for dt in (cp.float64,cp.float32):
        A=cp.asarray(a,dtype=dt); B=cp.asarray(b,dtype=dt)
        for _ in range(2):C=A@B
        STREAM.synchronize()
        vals=[]
        for _ in range(5):
            s=cp.cuda.Event();e=cp.cuda.Event();s.record(STREAM);C=A@B;e.record(STREAM);e.synchronize()
            vals.append(cp.cuda.get_elapsed_time(s,e))
        rel=fp64_error(C.get().astype(np.float64),ref)
        data[str(dt.__name__)]={"time":med(vals),"GFLOPS":2*1024**3/(statistics.median(vals)*1e6),"relative_error_vs_cpu_fp64":rel}
    if data["float64"]["relative_error_vs_cpu_fp64"]>1e-12:raise RuntimeError("FP64 GEMM failed")
    return data

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--out",required=True,type=Path);ap.add_argument("--reverse",action="store_true");args=ap.parse_args()
    prop=cp.cuda.runtime.getDeviceProperties(0)
    name=prop["name"].decode() if isinstance(prop["name"],bytes) else prop["name"]
    result={"scope":"synthetic linear operator and dense arithmetic diagnostic; not end-to-end FEM speedup",
            "GPU":name,"SM_count":int(prop["multiProcessorCount"]),"cuda_driver":cp.cuda.runtime.driverGetVersion(),
            "cuda_runtime":cp.cuda.runtime.runtimeGetVersion(),"cupy":cp.__version__,"machine":machine_metadata(2),
            "repeats":REPEATS,"resident_matvecs_per_repeat":N,"cases":[]}
    def save():args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with threadpool_limits(limits=2):
        result["dense_gpu_fp64_fp32"]=dense_probe();save()
        items=[(12,5,5),(36,7,7)]+sorted((ROOT/"fixtures/geometry-dev/inputs").glob("*.npz"))
        if args.reverse: items.reverse()
        result["reverse_order"]=args.reverse
        result["gpu_warmup_seconds_per_case"]=1.5
        for item in items:
            if isinstance(item,tuple):
                p,_=build_tapered_coupon(mesh_dims=item);r=probe("tapered-"+str(item),p,None)
            else:
                p=ExplicitMeshProblem.load_npz(item);r=probe(item.stem,p,sha256_file(item))
            result["cases"].append(r);save()
            print(r["case"],r["dof"],r["resident_speedup_vs_best_cpu"],r["roundtrip_speedup_vs_best_cpu"],r["fp64_max_rel_action_error"],flush=True)
