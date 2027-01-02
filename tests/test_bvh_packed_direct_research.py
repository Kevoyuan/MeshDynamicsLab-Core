import dataclasses
import numpy as np
import pytest
from meshdynamics.general_mesh_research.native_aabb import NativeFaceHierarchy
from meshdynamics.general_mesh_research.contract import MeshContractError,validate_explicit_mesh_problem
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon

@pytest.mark.parametrize('shift',[0.,1.e9,-1.e9])
@pytest.mark.parametrize('exclude',[True,False])
def test_direct_exact_pairs_including_signed_zero(shift,exclude):
    from meshdynamics.general_mesh_research.native_aabb import PackedDirectFaceHierarchy
    rng=np.random.default_rng(5432);points=rng.normal(size=(129,3,3))+shift
    if shift==0:points[0]=[[-0.,0.,-0.],[0.,-0.,0.],[-0.,0.,-0.]]
    flo=np.min(points,axis=1);fhi=np.max(points,axis=1)
    el=rng.normal(size=(83,3))+shift;eh=el+rng.uniform(0.,2.,size=(83,3))
    el[:4]=fhi[:4];eh[:4]=fhi[:4]+1e-9
    fv=rng.integers(0,20,size=(129,3),dtype=np.int64);ev=rng.integers(0,20,size=(83,2),dtype=np.int64)
    with NativeFaceHierarchy(flo,fhi,fv,leaf=9) as old:oe,of=old.query(el,eh,ev,1e-9,exclude_incident=exclude)
    with PackedDirectFaceHierarchy(points,fv,leaf=9) as new:
        e,f=new.query(el,eh,ev,1e-9,exclude_incident=exclude)
        assert not hasattr(new,'lo') and not hasattr(new,'hi')
    np.testing.assert_array_equal(e,oe);np.testing.assert_array_equal(f,of)

def test_direct_dense_fallback():
    from meshdynamics.general_mesh_research.native_aabb import PackedDirectFaceHierarchy
    class Tiny(PackedDirectFaceHierarchy):_MAX_WORK=64
    points=np.tile(np.array([[[-1.,-1.,-1.],[1.,1.,1.],[0.,0.,0.]]]),(131,1,1))
    fv=np.zeros((131,3),np.int64);el=np.full((5,3),-.1);eh=-el;ev=np.ones((5,2),np.int64)
    with Tiny(points,fv) as t:rows=list(t.iter_query(el,eh,ev,1e-9))
    assert all(len(e)<=64 for e,f in rows)
    np.testing.assert_array_equal(np.column_stack((np.concatenate([e for e,f in rows]),np.concatenate([f for e,f in rows]))),np.array([(e,f) for e in range(5) for f in range(131)]))

def test_direct_rejects_nonfinite_and_index_overflow():
    from meshdynamics.general_mesh_research.native_aabb import PackedDirectFaceHierarchy
    points=np.zeros((1,3,3));v=np.zeros((1,3),np.int64)
    points[0,0,0]=np.nan
    with pytest.raises(RuntimeError,match='nonfinite'):PackedDirectFaceHierarchy(points,v)
    points[0,0,0]=0.;v[0,0]=2**32
    with pytest.raises(ValueError,match='uint32'):PackedDirectFaceHierarchy(points,v)

@pytest.mark.parametrize('builder',[build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon])
def test_direct_exact_quality_report(builder):
    p,_=builder(mesh_dims=(9,4,4),peak_force_n=5.,permute_seed=374)
    assert validate_explicit_mesh_problem(p,geometry_broadphase='native_resource_direct').to_dict()==validate_explicit_mesh_problem(p,geometry_broadphase='native_resource_route').to_dict()

def test_all_layouts_preserve_invalid_wrapped_mesh_diagnostic():
    p,_=build_tapered_coupon(length_m=1.,root_yz_m=(.05,.05),tip_yz_m=(.05,.05),
                            mesh_dims=(25,2,2),youngs_modulus_pa=2e6,peak_force_n=.01)
    c=p.coordinates_m.copy();theta=c[:,0]*7.;r=.15+c[:,1];c[:,0]=r*np.sin(theta);c[:,1]=r*np.cos(theta)-.15
    p=dataclasses.replace(p,coordinates_m=c)
    errors=[]
    for mode in ('native_resource_route','native_resource_indexed','native_resource_borrowed','native_resource_packed','native_resource_direct'):
        with pytest.raises(MeshContractError) as e:validate_explicit_mesh_problem(p,geometry_broadphase=mode)
        errors.append(str(e.value))
    assert len(set(errors))==1
