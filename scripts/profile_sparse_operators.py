"""Diagnostic microbench of fixed-topology tangent sparse storage, no solver speed claim.

All formats represent the same admissible P1 tetrahedral elasticity tangent.
Compare ordinary conversion versus precomputed symbolic numeric-slot refresh. Report
memory and setup-inclusive break-even; never alter the default production solver.
"""
from __future__ import annotations
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from meshdynamics.adaptive_solver_research.kernels import FusedAssembler, affine_state
from meshdynamics.general_mesh_research.contract import ExplicitMeshProblem, sha256_file, machine_metadata
from meshdynamics.general_mesh_research.g1_cache import ReorderedMeshCache
from meshdynamics.nonlinear_fem import lame_parameters

FORMATS = ("csc","csr","bsr3")
REPO = Path(__file__).resolve().parents[1]


def convert(k, kind):
    if kind == "csc":
        return k
    if kind == "csr":
        return k.tocsr()
    if kind == "bsr3":
        return k.tobsr(blocksize=(3,3))
    raise ValueError(f"unknown sparse format {kind}")


class SymbolicNumericRefresh:
    """Experimental fixed-pattern value scatter; stores one source-to-target index map.

    Own index arrays are copied and checked, including any padded BSR entries.
    The mutable destination must be exclusive to one solve; never return stale data.
    """
    def __init__(self, src, kind):
        if not sparse.isspmatrix_csc(src) or not src.has_canonical_format or not src.has_sorted_indices:
            raise ValueError("canonical sorted CSC required")
        if kind not in ("csr","bsr3"):
            raise ValueError("CSR or 3x3 BSR required")
        self.shape = src.shape
        self.indices = src.indices.copy()
        self.indptr = src.indptr.copy()
        labels = sparse.csc_matrix((np.arange(1,src.nnz+1,dtype=np.int64),
                                    self.indices.copy(),self.indptr.copy()),shape=src.shape)
        symbolic = convert(labels,kind)
        codes = symbolic.data.reshape(-1)
        ids = codes[codes>0] - 1
        if not np.array_equal(np.sort(ids),np.arange(src.nnz,dtype=np.int64)):
            raise ValueError("symbolic conversion did not preserve each source slot")
        self.padding = codes == 0
        self.mapping = np.maximum(codes-1,0).astype(np.intp,copy=True)
        self.target = convert(src,kind)
        # Sparse format constructors may preserve dtype/shape but order must be identical.
        if (not np.array_equal(self.target.indices,symbolic.indices)
                or not np.array_equal(self.target.indptr,symbolic.indptr)
                or self.target.data.shape != symbolic.data.shape):
            raise ValueError("numeric/symbolic layout differs")
        self.target.data = np.array(self.target.data,dtype=np.float64,copy=True,order="C")
        self.refresh(src)

    def refresh(self, src):
        if (not sparse.isspmatrix_csc(src) or src.shape != self.shape
                or not np.array_equal(src.indices,self.indices)
                or not np.array_equal(src.indptr,self.indptr)):
            raise ValueError("CSC structure changed")
        if src.nnz:
            flat = self.target.data.reshape(-1)
            np.take(src.data,self.mapping,out=flat,mode="clip")
            if self.padding.any():
                flat[self.padding] = 0.0
        return self.target

    @property
    def overhead_bytes(self):
        return sum(a.nbytes for a in (self.indices,self.indptr,self.mapping,self.padding))


def measure(fn,n):
    values=[]
    for _ in range(n):
        t=time.perf_counter()
        fn()
        values.append((time.perf_counter()-t)*1000.)
    return {"median_ms":statistics.median(values),"min_ms":min(values),"max_ms":max(values)}


def bytes_matrix(mat):
    return int(mat.data.nbytes+mat.indices.nbytes+mat.indptr.nbytes)


def probe(path,repeats):
    p=ExplicitMeshProblem.load_npz(path)
    c=ReorderedMeshCache(p,ordering="rcm",build_csc_scatter=True)
    mu,lam=lame_parameters(p.youngs_modulus_pa,p.poissons_ratio)
    _,_,j,ok,st=affine_state(c,p.coordinates_m,(1.06,.97,.985),mu,lam)
    if not ok or st is None:
        raise RuntimeError("affine tangent failed")
    k,ok=FusedAssembler(c).assemble(st,mu,lam)
    if not ok:
        raise RuntimeError("cannot assemble tangent")
    k.sort_indices()
    matrices={kind:convert(k,kind) for kind in FORMATS}
    rng=np.random.default_rng(2027010301)
    vectors=[rng.standard_normal(c.n_free) for _ in range(8)]
    reference=[k.dot(v) for v in vectors]
    errors={}
    for kind,a in matrices.items():
        errors[kind]=max(float(np.linalg.norm(a.dot(v)-r)/max(np.linalg.norm(r),1e-300))
                         for v,r in zip(vectors,reference))
        if errors[kind]>1e-12:
            raise RuntimeError(f"operator mismatch {kind}: {errors[kind]}")
    for a in matrices.values():
        for v in vectors:
            a.dot(v)
    # Interleave format order each repeat rather than benchmark one format in a block.
    samples={m:[] for m in FORMATS}
    for i in range(repeats):
        order=FORMATS[i%len(FORMATS):]+FORMATS[:i%len(FORMATS)]
        for kind in order:
            a=matrices[kind]
            t=time.perf_counter()
            for v in vectors:
                a.dot(v)
            samples[kind].append((time.perf_counter()-t)*1000./len(vectors))
    result={"input":path.name,"sha256":sha256_file(path),"dof":c.n_free,
            "nnz":k.nnz,"tets":c.n_tets,"min_j":j,"formats":{}}
    base=statistics.median(samples["csc"])
    for kind, a in matrices.items():
        s=samples[kind]
        r={"spmv_ms":{"median_ms":statistics.median(s),"min_ms":min(s),"max_ms":max(s)},
           "matrix_bytes":bytes_matrix(a),"max_relative_operator_error":errors[kind]}
        if kind!="csc":
            t=measure(lambda:convert(k,kind),repeats)
            t0=time.perf_counter()
            sym=SymbolicNumericRefresh(k,kind)
            symbolic_ms=(time.perf_counter()-t0)*1000.
            ref=convert(k,kind)
            if not np.array_equal(sym.target.data,ref.data):
                raise RuntimeError("symbolic refresh differs from ordinary conversion")
            # Verify refreshed values, not just initial layout, with a second admissible state.
            _,_,j2,ok2,st2=affine_state(c,p.coordinates_m,(1.02,.99,.995),mu,lam)
            if not ok2 or st2 is None:
                raise RuntimeError("second affine tangent failed")
            saved=k.data.copy()
            k2,ok2=FusedAssembler(c).assemble(st2,mu,lam)
            if not ok2:
                raise RuntimeError("second tangent assembly failed")
            converted=convert(k2,kind)
            refreshed=sym.refresh(k2)
            if not np.array_equal(refreshed.data,converted.data):
                raise RuntimeError("symbolic refresh stale or incorrect")
            k.data[:]=saved
            sym.refresh(k)
            rt=measure(lambda:sym.refresh(k),repeats)
            saving=base-r["spmv_ms"]["median_ms"]
            r.update(conversion_ms=t,symbolic_setup_ms=symbolic_ms,numeric_refresh_ms=rt,
                     extra_symbolic_bytes=sym.overhead_bytes,second_state_min_j=j2,
                     ordinary_break_even_matvecs=(t["median_ms"]/saving if saving>0 else None),
                     reusable_break_even_matvecs=(rt["median_ms"]/saving if saving>0 else None))
        result["formats"][kind]=r
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--repeats",type=int,default=9)
    ap.add_argument("--inputs",nargs="+",type=Path)
    a=ap.parse_args()
    if a.repeats<3: raise ValueError("minimum 3 repeats")
    paths=a.inputs or sorted((REPO/"fixtures/geometry-dev/inputs").glob("*.npz"))
    with threadpool_limits(limits=2):
        report={"scope":"development microbench, not full solver performance",
                "machine":machine_metadata(2),"repeats":a.repeats,
                "cases":[probe(p,a.repeats) for p in paths]}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for r in report["cases"]:
        print(r["input"],r["dof"],r["formats"],flush=True)
