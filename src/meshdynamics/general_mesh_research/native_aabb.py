"""Research-only native conservative AABB traversal. Explicit local build needed."""
from __future__ import annotations

import ctypes as C
import platform
from pathlib import Path
import numpy as np


def _load_native():
    suffix={"Linux":".so","Darwin":".dylib","Windows":".dll"}.get(platform.system())
    path=Path(__file__).with_name("_native_aabb"+suffix) if suffix else None
    if path is None or not path.is_file():
        raise RuntimeError("Native research broadphase is not built; run scripts/build_native_aabb_research.py.")
    lib=C.CDLL(str(path))
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
    i=np.ctypeslib.ndpointer(dtype=np.int64,flags=("C_CONTIGUOUS","ALIGNED"))
    lib.md_aabb_abi.argtypes=[];lib.md_aabb_abi.restype=C.c_int
    if lib.md_aabb_abi()!=1:raise RuntimeError("Native research broadphase ABI mismatch.")
    lib.md_aabb_create.argtypes=[d,d,i,C.c_int64,C.c_int64];lib.md_aabb_create.restype=C.c_void_p
    lib.md_aabb_destroy.argtypes=[C.c_void_p];lib.md_aabb_destroy.restype=None
    lib.md_aabb_query.argtypes=[C.c_void_p,d,d,i,C.c_int64,C.c_double,C.c_int,C.c_int64,i,i]
    lib.md_aabb_query.restype=C.c_int64
    return lib


def _bounds(lo,hi):
    lo=np.ascontiguousarray(lo,dtype=np.float64);hi=np.ascontiguousarray(hi,dtype=np.float64)
    if lo.ndim!=2 or lo.shape[1]!=3 or hi.shape!=lo.shape or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)) or np.any(lo>hi):
        raise ValueError("Invalid AABB bounds.")
    return lo,hi


def _vertices(v,n,width):
    arr=np.asarray(v)
    if arr.shape!=(n,width) or arr.dtype.kind not in ("i","u") or (arr.size and (np.min(arr)<0 or int(np.max(arr))>np.iinfo(np.int64).max)):
        raise ValueError("Invalid AABB topology.")
    return np.ascontiguousarray(arr,dtype=np.int64)


class NativeFaceHierarchy:
    _MAX_WORK=250_000
    _CHUNK=2048
    _LEAF=16

    def __init__(self, lo,hi,faces, *, leaf=None):
        self.lo,self.hi=_bounds(lo,hi)
        self.faces=_vertices(faces,len(self.lo),3)
        self.lib=_load_native()
        self.ptr=None
        leaf=self._LEAF if leaf is None else leaf
        if not isinstance(leaf,int) or isinstance(leaf,bool) or not 2<=leaf<=128 or len(self.lo)==0:
            raise ValueError("Invalid leaf size or empty face hierarchy.")
        self.ptr=self.lib.md_aabb_create(self.lo,self.hi,self.faces,len(self.lo),leaf)
        if not self.ptr:raise RuntimeError("Native hierarchy allocation/build failed.")

    def _destroy(self):
        self.lib.md_aabb_destroy(self.ptr)

    def _query(self,lo,hi,edges,n,tol,exclude,cap,ei,fi):
        return self.lib.md_aabb_query(self.ptr,lo,hi,edges,n,tol,exclude,cap,ei,fi)

    def close(self):
        if self.ptr:
            self._destroy();self.ptr=None

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def __del__(self):
        if getattr(self,"ptr",None):self.close()

    def _face_count(self):
        return len(self.lo)

    def _face_bounds(self,first,last):
        return self.lo[first:last],self.hi[first:last]

    def iter_query(self, lo,hi,edges,tol,*,exclude_incident=True):
        if not self.ptr:raise RuntimeError("Native hierarchy closed.")
        lo,hi=_bounds(lo,hi);edges=_vertices(edges,len(lo),2)
        if not np.isfinite(tol) or tol<0:raise ValueError("Invalid AABB tolerance.")
        def run(s,t):
            cap=min(self._MAX_WORK,(t-s)*self._face_count())
            ei=np.empty(cap,np.int64);fi=np.empty(cap,np.int64)
            count=self._query(lo[s:t],hi[s:t],edges[s:t],t-s,float(tol),int(exclude_incident),cap,ei,fi)
            if count==-1:
                del ei,fi
                if t-s>1:
                    mid=(s+t)//2
                    yield from run(s,mid);yield from run(mid,t);return
                # One edge, pathological density: exhaustively inspect bounded
                # face slices with the unchanged AABB/incident predicates.
                for first in range(0,self._face_count(),self._MAX_WORK):
                    last=min(first+self._MAX_WORK,self._face_count())
                    flo,fhi=self._face_bounds(first,last)
                    m=np.all(hi[s]>=flo-tol,axis=1)&np.all(fhi>=lo[s]-tol,axis=1)
                    if exclude_incident:
                        m &= np.all(self.faces[first:last,:,None]!=edges[s][None,None,:],axis=(1,2))
                    f=np.flatnonzero(m)+first
                    if len(f):yield np.full(len(f),s,dtype=np.int64),f
            elif count<0 or count>cap:raise RuntimeError("Native hierarchy returned invalid query status.")
            elif count:
                ei[:count]+=s
                yield ei[:count],fi[:count]
        for s in range(0,len(lo),self._CHUNK):
            yield from run(s,min(len(lo),s+self._CHUNK))

    def query(self, lo,hi,edges,tol,*,exclude_incident=True):
        rows=list(self.iter_query(lo,hi,edges,tol,exclude_incident=exclude_incident))
        if not rows:return np.empty(0,np.int64),np.empty(0,np.int64)
        return np.concatenate([r[0] for r in rows]),np.concatenate([r[1] for r in rows])


class CompactFaceHierarchy(NativeFaceHierarchy):
    """Research-only alternative layout with the same bounded traversal.

    Borrowed mode accepts only owned, read-only canonical arrays. Its internal
    caller must keep these arrays unmodified throughout the context. Python
    retains strong references, and the C++ object stores no borrowed pointers;
    synchronous query calls pass the original buffers explicitly. Do not use
    concurrent mutation or close/query on the same research object.
    """
    def __init__(self, lo,hi,faces,*,layout,leaf=None):
        self.ptr=None
        if layout not in ("indexed_owned","borrowed","packed64"):
            raise ValueError("Invalid research BVH layout.")
        self.layout=layout
        if layout=="borrowed":
            for arr,dt in ((lo,np.float64),(hi,np.float64),(faces,np.int64)):
                if not isinstance(arr,np.ndarray) or arr.dtype!=np.dtype(dt) or not arr.flags.c_contiguous or not arr.flags.aligned or not arr.flags.owndata or arr.flags.writeable:
                    raise ValueError("Borrowed research arrays must be owned, aligned and readonly.")
        self.lo,self.hi=_bounds(lo,hi);self.faces=_vertices(faces,len(self.lo),3)
        if layout=="borrowed" and (self.lo is not lo or self.hi is not hi or self.faces is not faces):
            raise ValueError("Borrowed research arrays must be canonical readonly buffers.")
        if layout=="packed64" and (len(self.lo)>np.iinfo(np.uint32).max or (self.faces.size and int(np.max(self.faces))>np.iinfo(np.uint32).max)):
            raise ValueError("Packed layout requires uint32 face and vertex indices.")
        self.lib=_load_native()
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
        i=np.ctypeslib.ndpointer(dtype=np.int64,flags=("C_CONTIGUOUS","ALIGNED"))
        leaf=self._LEAF if leaf is None else leaf
        if not isinstance(leaf,int) or isinstance(leaf,bool) or not 2<=leaf<=128 or len(self.lo)==0:
            raise ValueError("Invalid leaf size or empty face hierarchy.")
        if layout=="packed64":
            self.lib.md_aabb_packed_create.argtypes=[d,d,i,C.c_int64,C.c_int64];self.lib.md_aabb_packed_create.restype=C.c_void_p
            self.lib.md_aabb_packed_destroy.argtypes=[C.c_void_p];self.lib.md_aabb_packed_destroy.restype=None
            self.lib.md_aabb_packed_query.argtypes=[C.c_void_p,d,d,i,C.c_int64,C.c_double,C.c_int,C.c_int64,i,i];self.lib.md_aabb_packed_query.restype=C.c_int64
            self.ptr=self.lib.md_aabb_packed_create(self.lo,self.hi,self.faces,len(self.lo),leaf)
        else:
            self.lib.md_aabb_index_create.argtypes=[d,d,i,C.c_int64,C.c_int64,C.c_int];self.lib.md_aabb_index_create.restype=C.c_void_p
            self.lib.md_aabb_index_destroy.argtypes=[C.c_void_p];self.lib.md_aabb_index_destroy.restype=None
            self.lib.md_aabb_index_query.argtypes=[C.c_void_p,d,d,i,d,d,i,C.c_int64,C.c_double,C.c_int,C.c_int64,i,i];self.lib.md_aabb_index_query.restype=C.c_int64
            self.ptr=self.lib.md_aabb_index_create(self.lo,self.hi,self.faces,len(self.lo),leaf,int(layout=="indexed_owned"))
        if not self.ptr:raise RuntimeError("Compact native hierarchy allocation/build failed.")

    def _destroy(self):
        if self.layout=="packed64":self.lib.md_aabb_packed_destroy(self.ptr)
        else:self.lib.md_aabb_index_destroy(self.ptr)

    def _query(self,lo,hi,edges,n,tol,exclude,cap,ei,fi):
        if self.layout=="packed64":
            return self.lib.md_aabb_packed_query(self.ptr,lo,hi,edges,n,tol,exclude,cap,ei,fi)
        return self.lib.md_aabb_index_query(self.ptr,self.lo,self.hi,self.faces,lo,hi,edges,n,tol,exclude,cap,ei,fi)

class PackedDirectFaceHierarchy(CompactFaceHierarchy):
    """Construct owned packed records directly from original point triples.

    No full face-bound arrays are retained in Python. If the bounded output
    buffer overflows for a single edge, compute exact bounds only for each
    exhaustive original-index slice. The same packed traversal/query is used.
    """
    def __init__(self,points,faces,*,leaf=None):
        self.ptr=None;self.layout="packed64"
        self.points=np.ascontiguousarray(points,dtype=np.float64)
        if self.points.ndim!=3 or self.points.shape[1:]!=(3,3) or len(self.points)==0:
            raise ValueError("Invalid face point triples.")
        self.faces=_vertices(faces,len(self.points),3)
        if len(self.points)>np.iinfo(np.uint32).max or int(np.max(self.faces))>np.iinfo(np.uint32).max:
            raise ValueError("Packed layout requires uint32 face and vertex indices.")
        leaf=self._LEAF if leaf is None else leaf
        if not isinstance(leaf,int) or isinstance(leaf,bool) or not 2<=leaf<=128:
            raise ValueError("Invalid leaf size.")
        self.lib=_load_native()
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
        i=np.ctypeslib.ndpointer(dtype=np.int64,flags=("C_CONTIGUOUS","ALIGNED"))
        self.lib.md_aabb_packed_points_create.argtypes=[d,i,C.c_int64,C.c_int64];self.lib.md_aabb_packed_points_create.restype=C.c_void_p
        self.lib.md_aabb_packed_destroy.argtypes=[C.c_void_p];self.lib.md_aabb_packed_destroy.restype=None
        self.lib.md_aabb_packed_query.argtypes=[C.c_void_p,d,d,i,C.c_int64,C.c_double,C.c_int,C.c_int64,i,i];self.lib.md_aabb_packed_query.restype=C.c_int64
        self.ptr=self.lib.md_aabb_packed_points_create(self.points,self.faces,len(self.points),leaf)
        if not self.ptr:raise RuntimeError("Packed point hierarchy allocation/build failed (including nonfinite coordinates).")

    def _face_count(self):
        return len(self.points)

    def _face_bounds(self,first,last):
        f=self.points[first:last]
        return np.min(f,axis=1),np.max(f,axis=1)

class PackedMeshFaceHierarchy(CompactFaceHierarchy):
    """Build packed native records directly from original node coordinates.

    Avoid both the full coordinate gather and full face-bound arrays. The native
    record is owned (no pointer retained). Exact fallback gathers only the
    bounded original face-index slice. The caller must not mutate inputs during
    validation, as for the original geometry contract.
    """
    def __init__(self,coords,faces,*,leaf=None):
        self.ptr=None;self.layout="packed64"
        self.coords=np.ascontiguousarray(coords,dtype=np.float64)
        if self.coords.ndim!=2 or self.coords.shape[1]!=3 or len(self.coords)==0:
            raise ValueError("Invalid node coordinates.")
        self.faces=_vertices(faces,len(faces),3)
        if len(self.faces)==0 or len(self.faces)>np.iinfo(np.uint32).max or int(np.max(self.faces))>=len(self.coords) or int(np.max(self.faces))>np.iinfo(np.uint32).max:
            raise ValueError("Packed mesh layout requires in-range uint32 indices.")
        leaf=self._LEAF if leaf is None else leaf
        if not isinstance(leaf,int) or isinstance(leaf,bool) or not 2<=leaf<=128:
            raise ValueError("Invalid leaf size.")
        self.lib=_load_native()
        d=np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
        i=np.ctypeslib.ndpointer(dtype=np.int64,flags=("C_CONTIGUOUS","ALIGNED"))
        self.lib.md_aabb_packed_mesh_create.argtypes=[d,C.c_int64,i,C.c_int64,C.c_int64];self.lib.md_aabb_packed_mesh_create.restype=C.c_void_p
        self.lib.md_aabb_packed_destroy.argtypes=[C.c_void_p];self.lib.md_aabb_packed_destroy.restype=None
        self.lib.md_aabb_packed_query.argtypes=[C.c_void_p,d,d,i,C.c_int64,C.c_double,C.c_int,C.c_int64,i,i];self.lib.md_aabb_packed_query.restype=C.c_int64
        self.ptr=self.lib.md_aabb_packed_mesh_create(self.coords,len(self.coords),self.faces,len(self.faces),leaf)
        if not self.ptr:raise RuntimeError("Packed mesh hierarchy allocation/build failed (including nonfinite coordinates).")

    def _face_count(self):
        return len(self.faces)

    def _face_bounds(self,first,last):
        f=self.coords[self.faces[first:last]]
        return np.min(f,axis=1),np.max(f,axis=1)
