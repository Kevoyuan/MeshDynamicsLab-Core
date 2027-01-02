import dataclasses
import numpy as np
import pytest
from scipy.spatial import cKDTree
from meshdynamics.general_mesh_research.contract import (
    MeshContractError, validate_explicit_mesh_problem, _validate_geometric_conformity, _vertex_penetration_stream
)
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon

@pytest.mark.parametrize('builder',[build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon])
def test_stream_report_equal(builder):
    p,_=builder(mesh_dims=(20,6,6),peak_force_n=5.,permute_seed=2027012222)
    a=validate_explicit_mesh_problem(p,geometry_broadphase='native_batched').to_dict()
    for mode in ('native_stream_faces','native_stream_lifetimes'):
        assert validate_explicit_mesh_problem(p,geometry_broadphase=mode).to_dict()==a

@pytest.mark.parametrize('delta',[-1e-12,-1e-14,0.,1e-14,1e-12])
def test_stream_gate_exact_near_boundary(delta):
    coords=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[-1.e-8+delta,.2,.2]],dtype=np.float64)
    tets=np.array([[0,1,2,3]],np.int64)
    outcomes=[]
    for mode in ('native_batched','native_stream_faces','native_stream_lifetimes'):
        try:
            _validate_geometric_conformity(coords,tets,cKDTree(coords),1.,geometry_broadphase=mode);outcomes.append('passed')
        except MeshContractError as e: outcomes.append(str(e))
    assert outcomes[0]==outcomes[1]==outcomes[2]

def test_stream_diagnostic_preserves_global_tet_id():
    n=2050
    local=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    offsets=np.zeros((n,3));offsets[:,0]=np.arange(n)*5.
    coords=(local[None,:,:]+offsets[:,None,:]).reshape(-1,3)
    coords=np.vstack((coords,offsets[-1]+[.2,.2,.2]))
    tets=np.arange(4*n,dtype=np.int64).reshape(-1,4)
    t=cKDTree(coords);msg=[]
    for mode in ('native_batched','native_stream_faces','native_stream_lifetimes'):
        with pytest.raises(MeshContractError,match=f'tetrahedron {n-1}') as e:
            _validate_geometric_conformity(coords,tets,t,1.,geometry_broadphase=mode)
        msg.append(str(e.value))
    assert len(set(msg))==1

def test_stream_wrapped_reject():
    p,_=build_tapered_coupon(length_m=1.,root_yz_m=(.05,.05),tip_yz_m=(.05,.05),mesh_dims=(25,2,2),youngs_modulus_pa=2e6,peak_force_n=.01)
    c=p.coordinates_m.copy();theta=c[:,0]*7.;r=.15+c[:,1];c[:,0]=r*np.sin(theta);c[:,1]=r*np.cos(theta)-.15
    p=dataclasses.replace(p,coordinates_m=c)
    errors=[]
    for mode in ('native_batched','native_stream_faces','native_stream_lifetimes'):
        with pytest.raises(MeshContractError) as e:validate_explicit_mesh_problem(p,geometry_broadphase=mode)
        errors.append(str(e.value))
    assert len(set(errors))==1
