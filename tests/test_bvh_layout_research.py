import gc,weakref,dataclasses
import numpy as np
import pytest
from meshdynamics.general_mesh_research.native_aabb import NativeFaceHierarchy
from meshdynamics.general_mesh_research.contract import MeshContractError,validate_explicit_mesh_problem
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon

def owned_readonly(a):
    x=np.array(a,copy=True,order='C');x.setflags(write=False);return x

def construct(lo,hi,faces,layout,leaf=16):
    from meshdynamics.general_mesh_research.native_aabb import CompactFaceHierarchy
    if layout=='borrowed':
        lo,hi,faces=map(owned_readonly,(lo,hi,faces))
    return CompactFaceHierarchy(lo,hi,faces,layout=layout,leaf=leaf)

@pytest.mark.parametrize('layout',['indexed_owned','borrowed','packed64'])
@pytest.mark.parametrize('shift',[0.,1.e9,-1.e9])
@pytest.mark.parametrize('exclude',[False,True])
def test_layout_matches_exhaustive_and_original(layout,shift,exclude):
    rng=np.random.default_rng(41385)
    em=rng.normal(size=(80,3))+shift;ex=em+rng.uniform(0.,2.,size=(80,3))
    fm=rng.normal(size=(113,3))+shift;fx=fm+rng.uniform(0.,3.,size=(113,3))
    fm[:4]=ex[:4]+1e-9;fx[:4]=fm[:4]
    fv=rng.integers(0,20,size=(113,3),dtype=np.int64);ev=rng.integers(0,20,size=(80,2),dtype=np.int64)
    tol=1e-9
    with construct(fm,fx,fv,layout,leaf=7) as tree:e,f=tree.query(em,ex,ev,tol,exclude_incident=exclude)
    with NativeFaceHierarchy(fm,fx,fv,leaf=7) as old:oe,of=old.query(em,ex,ev,tol,exclude_incident=exclude)
    matches=np.all(ex[:,None,:]>=fm[None,:,:]-tol,axis=-1)&np.all(fx[None,:,:]>=em[:,None,:]-tol,axis=-1)
    if exclude:matches &= np.all(ev[:,None,:,None]!=fv[None,:,None,:],axis=(2,3))
    np.testing.assert_array_equal(np.column_stack((e,f)),np.argwhere(matches))
    np.testing.assert_array_equal(e,oe);np.testing.assert_array_equal(f,of)

def test_borrow_lifetime_and_contract():
    from meshdynamics.general_mesh_research.native_aabb import CompactFaceHierarchy
    fm=owned_readonly(np.zeros((10,3)));fx=owned_readonly(np.ones((10,3)));fv=owned_readonly(np.zeros((10,3),np.int64))
    with pytest.raises(ValueError,match='readonly'):CompactFaceHierarchy(fm.copy(),fx,fv,layout='borrowed')
    with pytest.raises(ValueError,match='readonly'):CompactFaceHierarchy(fm[:],fx,fv,layout='borrowed')
    refs=[weakref.ref(a) for a in (fm,fx,fv)]
    tree=CompactFaceHierarchy(fm,fx,fv,layout='borrowed')
    assert tree.lo is fm and tree.hi is fx and tree.faces is fv
    del fm,fx,fv;gc.collect();assert all(r() is not None for r in refs)
    e,f=tree.query(np.zeros((1,3)),np.ones((1,3)),np.ones((1,2),np.int64),1e-9)
    assert len(e)==10 and len(f)==10
    tree.close()
    with pytest.raises(RuntimeError,match='closed'):tree.query(np.zeros((1,3)),np.ones((1,3)),np.ones((1,2),np.int64),1e-9)

def test_packed_preserves_uint32_max_and_rejects_overflow():
    fm=np.zeros((1,3));fx=np.ones((1,3));v=np.array([[0,1,2**32-1]],np.int64)
    with construct(fm,fx,v,'packed64') as t:
        e,f=t.query(fm,fx,np.array([[2**32-1,2**32+7]],np.int64),0.)
        assert len(e)==0
        e,f=t.query(fm,fx,np.array([[2**32+1,2**32+7]],np.int64),0.)
        assert len(e)==1
    v[0,2]=2**32
    with pytest.raises(ValueError,match='uint32'):construct(fm,fx,v,'packed64')

@pytest.mark.parametrize('layout',['indexed_owned','borrowed','packed64'])
def test_layout_dense_fallback(layout):
    from meshdynamics.general_mesh_research.native_aabb import CompactFaceHierarchy
    class Tiny(CompactFaceHierarchy):_MAX_WORK=64
    fm=np.full((131,3),-1.);fx=-fm;fv=np.zeros((131,3),np.int64)
    if layout=='borrowed':fm,fx,fv=map(owned_readonly,(fm,fx,fv))
    em=np.full((5,3),-.1);ex=-em;ev=np.ones((5,2),np.int64)
    with Tiny(fm,fx,fv,layout=layout) as t:rows=list(t.iter_query(em,ex,ev,1e-9))
    assert all(len(e)<=64 for e,f in rows)
    np.testing.assert_array_equal(np.column_stack((np.concatenate([e for e,f in rows]),np.concatenate([f for e,f in rows]))),np.array([(e,f) for e in range(5) for f in range(131)]))

@pytest.mark.parametrize('builder',[build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon])
def test_layout_exact_full_report(builder):
    p,_=builder(mesh_dims=(9,4,4),peak_force_n=5.,permute_seed=2534)
    a=validate_explicit_mesh_problem(p,geometry_broadphase='native_resource_route').to_dict()
    for mode in ('native_resource_indexed','native_resource_borrowed','native_resource_packed'):
        assert validate_explicit_mesh_problem(p,geometry_broadphase=mode).to_dict()==a
