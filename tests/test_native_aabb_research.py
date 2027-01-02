"""Experimental native broadphase: exhaustive differential and geometry checks."""
import dataclasses
import numpy as np
import pytest
from scipy.spatial import cKDTree
from meshdynamics.general_mesh_research.contract import (
    MeshContractError, validate_explicit_mesh_problem, _validate_geometric_conformity,
)
from meshdynamics.general_mesh_research.geometry import (
    build_tapered_coupon, build_stepped_offset_coupon, build_warped_jittered_coupon,
)

def test_native_mode_same_geometry_report():
    p,_=build_tapered_coupon(mesh_dims=(8,3,3),peak_force_n=5.)
    assert validate_explicit_mesh_problem(p, geometry_broadphase="native_batched").to_dict() == validate_explicit_mesh_problem(p,geometry_broadphase="sphere_batched").to_dict()

@pytest.mark.parametrize("shift", [0.,1.e9,-1.e9])
@pytest.mark.parametrize("exclude", [False,True])
def test_native_matches_brute_force(shift,exclude):
    from meshdynamics.general_mesh_research.native_aabb import NativeFaceHierarchy
    rng=np.random.default_rng(8149)
    em=rng.normal(size=(80,3))+shift;ex=em+rng.uniform(0.,2.,size=(80,3))
    fm=rng.normal(size=(113,3))+shift;fx=fm+rng.uniform(0.,3.,size=(113,3))
    fm[:4]=ex[:4]+1e-9;fx[:4]=fm[:4]
    fv=rng.integers(0,20,size=(113,3));ev=rng.integers(0,20,size=(80,2))
    idx=rng.permutation(len(fm));fm=fm[idx];fx=fx[idx];fv=fv[idx]
    tol=1e-9
    with NativeFaceHierarchy(fm,fx,fv) as tree:
        e,f=tree.query(em,ex,ev,tol,exclude_incident=exclude)
    matches=np.all(ex[:,None,:]>=fm[None,:,:]-tol,axis=-1)&np.all(fx[None,:,:]>=em[:,None,:]-tol,axis=-1)
    if exclude:matches &= np.all(ev[:,None,:,None]!=fv[None,:,None,:],axis=(2,3))
    np.testing.assert_array_equal(np.column_stack((e,f)),np.argwhere(matches))

def test_native_dense_fallback():
    from meshdynamics.general_mesh_research.native_aabb import NativeFaceHierarchy
    class TinyWork(NativeFaceHierarchy):_MAX_WORK=64
    fm=np.full((131,3),-1.);fx=-fm
    em=np.full((5,3),-.1);ex=-em
    fv=np.zeros((131,3),np.int64);ev=np.full((5,2),1,np.int64)
    with TinyWork(fm,fx,fv) as tree:
        rows=list(tree.iter_query(em,ex,ev,1e-9))
    assert all(len(e)<=64 for e,f in rows)
    actual=np.column_stack((np.concatenate([e for e,f in rows]),np.concatenate([f for e,f in rows])))
    np.testing.assert_array_equal(actual,np.array([(e,f) for e in range(5) for f in range(131)]))

@pytest.mark.parametrize("builder", [build_warped_jittered_coupon,build_stepped_offset_coupon])
def test_native_same_valid_reports(builder):
    p,_=builder(mesh_dims=(8,3,3),peak_force_n=5.,permute_seed=307)
    assert validate_explicit_mesh_problem(p,geometry_broadphase="native_batched").to_dict()==validate_explicit_mesh_problem(p,geometry_broadphase="sphere_batched").to_dict()

def test_native_rejects_crossing_disjoint_edges():
    coords=np.array([[-2.,-.12,-.1],[-2.,.12,.1],[2.,-.12,.1],[2.,.12,-.1],
                     [-.12,-2.,-.1],[.12,-2.,.1],[-.12,2.,.1],[.12,2.,-.1]],dtype=np.float64)
    tets=np.array([[0,1,2,3],[4,5,6,7]],dtype=np.int64)
    with pytest.raises(MeshContractError, match="Self-intersecting"):
        _validate_geometric_conformity(coords,tets,cKDTree(coords),.5,geometry_broadphase="native_batched")

@pytest.mark.parametrize("delta", [-1e-12, -1e-14, 0., 1e-14, 1e-12])
def test_native_vertex_gate_unchanged(delta):
    coords=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[-1.0e-8+delta,.2,.2]],dtype=np.float64)
    tets=np.array([[0,1,2,3]],dtype=np.int64)
    outcomes=[]
    for mode in ("sphere","native_batched"):
        try:
            _validate_geometric_conformity(coords,tets,cKDTree(coords),1.,geometry_broadphase=mode)
            outcomes.append("passed")
        except MeshContractError as exc:
            outcomes.append(str(exc))
    assert outcomes[0]==outcomes[1]

def test_native_wrapped_invalid_mesh_rejected():
    p,_=build_tapered_coupon(length_m=1.,root_yz_m=(.05,.05),tip_yz_m=(.05,.05),
                            mesh_dims=(25,2,2),youngs_modulus_pa=2e6,peak_force_n=.01)
    c=p.coordinates_m.copy();theta=c[:,0]*7.;r=.15+c[:,1]
    c[:,0]=r*np.sin(theta);c[:,1]=r*np.cos(theta)-.15
    p=dataclasses.replace(p,coordinates_m=c)
    for mode in ("sphere_batched","native_batched"):
        with pytest.raises(MeshContractError):
            validate_explicit_mesh_problem(p,geometry_broadphase=mode)
