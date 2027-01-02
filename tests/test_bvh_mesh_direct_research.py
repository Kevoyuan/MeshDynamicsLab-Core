import dataclasses
import numpy as np
import pytest
from meshdynamics.general_mesh_research.native_aabb import NativeFaceHierarchy
from meshdynamics.general_mesh_research.contract import MeshContractError,validate_explicit_mesh_problem
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon

@pytest.mark.parametrize('shift',[0.,1.e9,-1.e9])
@pytest.mark.parametrize('exclude',[True,False])
def test_mesh_direct_exact_pairs(shift,exclude):
    from meshdynamics.general_mesh_research.native_aabb import PackedMeshFaceHierarchy
    rng=np.random.default_rng(57623)
    coords=rng.normal(size=(90,3))+shift;faces=rng.integers(0,len(coords),size=(120,3),dtype=np.int64)
    if shift==0:coords[0]=[-0.,0.,-0.]
    fp=coords[faces];flo=np.min(fp,axis=1);fhi=np.max(fp,axis=1)
    edges=rng.integers(0,len(coords),size=(69,2),dtype=np.int64);el=np.min(coords[edges],axis=1);eh=np.max(coords[edges],axis=1)
    with NativeFaceHierarchy(flo,fhi,faces,leaf=9) as old:oe,of=old.query(el,eh,edges,1e-9,exclude_incident=exclude)
    with PackedMeshFaceHierarchy(coords,faces,leaf=9) as new:
        e,f=new.query(el,eh,edges,1e-9,exclude_incident=exclude);assert not hasattr(new,'points') and not hasattr(new,'lo') and not hasattr(new,'hi')
    np.testing.assert_array_equal(e,oe);np.testing.assert_array_equal(f,of)

def test_mesh_direct_dense_fallback():
    from meshdynamics.general_mesh_research.native_aabb import PackedMeshFaceHierarchy
    class Tiny(PackedMeshFaceHierarchy):_MAX_WORK=64
    coords=np.array([[-1.,-1.,-1.],[1.,1.,1.],[0.,0.,0.],[-.1,-.1,-.1],[.1,.1,.1]])
    faces=np.tile(np.array([[0,1,2]],np.int64),(131,1));edges=np.tile(np.array([[3,4]],np.int64),(5,1))
    el=np.min(coords[edges],axis=1);eh=np.max(coords[edges],axis=1)
    with Tiny(coords,faces) as t:rows=list(t.iter_query(el,eh,edges,1e-9))
    np.testing.assert_array_equal(np.column_stack((np.concatenate([e for e,f in rows]),np.concatenate([f for e,f in rows]))),np.array([(e,f) for e in range(5) for f in range(131)]))

def test_mesh_direct_bad_index_and_nonfinite():
    from meshdynamics.general_mesh_research.native_aabb import PackedMeshFaceHierarchy
    coords=np.zeros((4,3));faces=np.array([[0,1,4]],np.int64)
    with pytest.raises(ValueError,match='in-range'):PackedMeshFaceHierarchy(coords,faces)
    faces[0,2]=3;coords[3,0]=np.inf
    with pytest.raises(RuntimeError,match='nonfinite'):PackedMeshFaceHierarchy(coords,faces)

@pytest.mark.parametrize('builder',[build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon])
def test_mesh_direct_full_report(builder):
    p,_=builder(mesh_dims=(12,5,4),peak_force_n=5.,permute_seed=257)
    assert validate_explicit_mesh_problem(p,geometry_broadphase='native_resource_mesh_direct').to_dict()==validate_explicit_mesh_problem(p,geometry_broadphase='native_resource_route').to_dict()

def test_mesh_direct_rejects_crossing_disjoint_edges():
    from scipy.spatial import cKDTree
    from meshdynamics.general_mesh_research.contract import _validate_geometric_conformity
    coords=np.array([[-2.,-.12,-.1],[-2.,.12,.1],[2.,-.12,.1],[2.,.12,-.1],
                     [-.12,-2.,-.1],[.12,-2.,.1],[-.12,2.,.1],[.12,2.,-.1]],dtype=np.float64)
    tets=np.array([[0,1,2,3],[4,5,6,7]],np.int64)
    msgs=[]
    for mode in ('original','mesh_direct'):
        with pytest.raises(MeshContractError,match='Self-intersecting') as e:
            _validate_geometric_conformity(coords,tets,cKDTree(coords),.5,geometry_broadphase='native_stream_quality',native_bvh_layout=mode)
        msgs.append(str(e.value))
    assert msgs[0]==msgs[1]
