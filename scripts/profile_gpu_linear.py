"""Same FP64 block-Jacobi CG on CPU and CUDA, isolated linear systems only.
An independently recalculated CPU true residual and solution comparison decide
validity. The exact FEM tangent is unchanged; no claim about nonlinear solve.
"""
from pathlib import Path
import argparse,json,math,statistics,time
import numpy as np
import cupy as cp
from scipy.sparse.linalg import cg as cpu_cg, LinearOperator as CPUOperator
from cupyx.scipy.sparse.linalg import cg as gpu_cg, LinearOperator as GPUOperator
from threadpoolctl import threadpool_limits
from meshdynamics.adaptive_solver_research.kernels import FusedAssembler, affine_state, csc_diag_block_slots, csc_block_jacobi_inv
from meshdynamics.general_mesh_research.g1_cache import ReorderedMeshCache
from meshdynamics.general_mesh_research.contract import ExplicitMeshProblem,sha256_file,machine_metadata
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon
from meshdynamics.nonlinear_fem import lame_parameters
from profile_gpu_operators import upload

ROOT=Path(__file__).resolve().parents[1]
RTOL=1e-8
MAXITER=5000
REPEATS=3

def solve_trial(kind,A,rhs,inv):
    start=time.perf_counter()
    if kind=="gpu":
        ag,up=upload(A)
        bg=cp.asarray(rhs);dg=cp.asarray(inv)
        mg=GPUOperator(A.shape,matvec=lambda v:cp.einsum("nij,nj->ni",dg,v.reshape(-1,3)).reshape(-1),dtype=cp.float64)
        cp.cuda.Stream.null.synchronize()
        setup=(time.perf_counter()-start)*1000
        count=[0]
        def cb(_):count[0]+=1
        t=time.perf_counter();x,info=gpu_cg(ag,bg,rtol=RTOL,atol=0,maxiter=MAXITER,M=mg,callback=cb)
        cp.cuda.Stream.null.synchronize()
        solve_ms=(time.perf_counter()-t)*1000
        x=x.get()
    else:
        mc=CPUOperator(A.shape,matvec=lambda v:np.einsum("nij,nj->ni",inv,v.reshape(-1,3)).reshape(-1),dtype=np.float64)
        setup=(time.perf_counter()-start)*1000
        count=[0]
        def cb(_):count[0]+=1
        t=time.perf_counter();x,info=cpu_cg(A,rhs,rtol=RTOL,atol=0,maxiter=MAXITER,M=mc,callback=cb)
        solve_ms=(time.perf_counter()-t)*1000
    elapsed=(time.perf_counter()-start)*1000
    res=float(np.linalg.norm(A@x-rhs)/np.linalg.norm(rhs))
    return x,{"method":kind,"info":int(info),"iterations":count[0],"residual_rel":res,"setup_ms":setup,"solve_ms":solve_ms,"total_ms":elapsed,
           "valid_residual":bool(info==0 and np.isfinite(res) and res<=RTOL and np.all(np.isfinite(x)))}

def case(name,p,sha):
    c=ReorderedMeshCache(p,ordering="rcm",build_csc_scatter=True)
    mu,lam=lame_parameters(p.youngs_modulus_pa,p.poissons_ratio)
    _,_,j,ok,st=affine_state(c,p.coordinates_m,(1.02,.99,.995),mu,lam)
    if not ok or st is None:raise RuntimeError("invalid state")
    k,ok=FusedAssembler(c).assemble(st,mu,lam)
    if not ok:raise RuntimeError("assembly failed")
    k.sort_indices()
    inv,ok=csc_block_jacobi_inv(k,csc_diag_block_slots(c))
    if not ok or np.min(np.linalg.eigvalsh(inv))<=0:raise RuntimeError("preconditioner not SPD")
    A=k.tocsr()
    rhs=p.nodal_peak_forces_n.reshape(-1)[c.free_dofs].copy()
    if np.linalg.norm(rhs)<=0:raise RuntimeError("zero RHS")
    symmetry=A-A.T
    sym=float(np.linalg.norm(symmetry.data)/np.linalg.norm(A.data))
    if sym>1e-12:raise RuntimeError("tangent nonsymmetric")
    # Warm initialization on GPU, not included in setup/timing; no relaxed solve.
    ag,_=upload(A);v=cp.asarray(rhs)
    for _ in range(10):ag.dot(v)
    cp.cuda.Stream.null.synchronize()
    del ag,v
    ref=None;rows=[]
    for i in range(REPEATS):
        for method in (("cpu","gpu") if i%2==0 else ("gpu","cpu")):
            x,r=solve_trial(method,A,rhs,inv)
            r["repeat"]=i
            if method=="cpu" and r["valid_residual"] and ref is None:ref=x.copy()
            err=float(np.linalg.norm(x-ref)/max(np.linalg.norm(ref),1e-300)) if ref is not None else None
            r["solution_rel_vs_cpu"]=err
            r["passed"]=bool(r["valid_residual"] and err is not None and math.isfinite(err) and err<=1e-6)
            rows.append(r);print(name,method,i,r,flush=True)
    out={"case":name,"input_sha256":sha,"dof":c.n_free,"nnz":A.nnz,"affine_min_j":j,"symmetry_rel":sym,"trials":rows}
    if len(rows)==REPEATS*2 and all(r["passed"] for r in rows):
        out["speedup_total"]=statistics.median(r["total_ms"] for r in rows if r["method"]=="cpu")/statistics.median(r["total_ms"] for r in rows if r["method"]=="gpu")
        out["speedup_resident_solve"]=statistics.median(r["solve_ms"] for r in rows if r["method"]=="cpu")/statistics.median(r["solve_ms"] for r in rows if r["method"]=="gpu")
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--out",required=True,type=Path);args=ap.parse_args()
    result={"scope":"block-Jacobi CG linear solves only, same preconditioner and 1e-8 true residual; no nonlinear speedup",
            "machine":machine_metadata(2),"rtol":RTOL,"maxiter":MAXITER,"repeats":REPEATS,"cases":[]}
    def save():args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with threadpool_limits(limits=2):
        p,_=build_tapered_coupon(mesh_dims=(36,7,7));result["cases"].append(case("tapered-6912",p,None));save()
        for path in sorted((ROOT/"fixtures/geometry-dev/inputs").glob("*.npz")):
            p=ExplicitMeshProblem.load_npz(path);result["cases"].append(case(path.stem,p,sha256_file(path)));save()
