import dataclasses
import numpy as np
import pytest
from meshdynamics.general_mesh_research.contract import (
    MeshContractError, validate_explicit_mesh_problem, _analyze_faces_and_dual_graph, OUTWARD_TET_FACES
)
from meshdynamics.general_mesh_research.geometry import (
    build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon
)

@pytest.mark.parametrize('builder',[build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon])
def test_lifetime_and_face_reuse_reports(builder):
    p,_=builder(mesh_dims=(9,4,4),peak_force_n=5.,permute_seed=7354)
    baseline=validate_explicit_mesh_problem(p,geometry_broadphase='native_batched').to_dict()
    for mode in ('native_lifetimes','native_reuse_faces'):
        assert validate_explicit_mesh_problem(p,geometry_broadphase=mode).to_dict()==baseline

def test_reused_faces_match_canonical_faces_exactly():
    p,_=build_tapered_coupon(mesh_dims=(7,4,4),peak_force_n=5.,permute_seed=149)
    t=p.tetra_cells
    expected=np.unique(np.sort(np.concatenate([t[:,[a,b,c]] for a,b,c in OUTWARD_TET_FACES]),axis=1),axis=0)
    before=t.copy()
    ext,n,dual=_analyze_faces_and_dual_graph(t)
    ext2,n2,dual2,faces=_analyze_faces_and_dual_graph(t,return_canonical=True)
    np.testing.assert_array_equal(faces,expected)
    np.testing.assert_array_equal(ext2,ext)
    np.testing.assert_array_equal(dual2,dual)
    assert n==n2 and np.array_equal(t,before)

def test_research_modes_reject_duplicate_tets():
    p,_=build_tapered_coupon(mesh_dims=(4,3,3),peak_force_n=1.)
    bad=dataclasses.replace(p,tetra_cells=np.vstack((p.tetra_cells,p.tetra_cells[:1])))
    for mode in ('native_batched','native_lifetimes','native_reuse_faces'):
        with pytest.raises(MeshContractError,match='duplicate'):
            validate_explicit_mesh_problem(bad,geometry_broadphase=mode)

@pytest.mark.parametrize('delta',[-1e-12,-1e-14,0.,1e-14,1e-12])
def test_vertex_gate_exact_rejection_message(delta):
    from scipy.spatial import cKDTree
    from meshdynamics.general_mesh_research.contract import _validate_geometric_conformity
    coords=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[-1.e-8+delta,.2,.2]],dtype=np.float64)
    tets=np.array([[0,1,2,3]],np.int64)
    outcomes=[]
    for mode in ('native_batched','native_lifetimes','native_reuse_faces'):
        try:
            _validate_geometric_conformity(coords,tets,cKDTree(coords),1.,geometry_broadphase=mode)
            outcomes.append('passed')
        except MeshContractError as e: outcomes.append(str(e))
    assert outcomes[0]==outcomes[1]==outcomes[2]

def test_crossing_disjoint_edges_rejected_in_both_modes():
    from scipy.spatial import cKDTree
    from meshdynamics.general_mesh_research.contract import _validate_geometric_conformity
    coords=np.array([[-2.,-.12,-.1],[-2.,.12,.1],[2.,-.12,.1],[2.,.12,-.1],
                     [-.12,-2.,-.1],[.12,-2.,.1],[-.12,2.,.1],[.12,2.,-.1]],dtype=np.float64)
    tets=np.array([[0,1,2,3],[4,5,6,7]],np.int64)
    for mode in ('native_lifetimes','native_reuse_faces'):
        with pytest.raises(MeshContractError,match='Self-intersecting'):
            _validate_geometric_conformity(coords,tets,cKDTree(coords),.5,geometry_broadphase=mode)

def test_reused_faces_wrapped_mesh_rejects():
    p,_=build_tapered_coupon(length_m=1.,root_yz_m=(.05,.05),tip_yz_m=(.05,.05),
                            mesh_dims=(25,2,2),youngs_modulus_pa=2e6,peak_force_n=.01)
    c=p.coordinates_m.copy();theta=c[:,0]*7.;r=.15+c[:,1]
    c[:,0]=r*np.sin(theta);c[:,1]=r*np.cos(theta)-.15
    p=dataclasses.replace(p,coordinates_m=c)
    errors=[]
    for mode in ('native_batched','native_lifetimes','native_reuse_faces'):
        with pytest.raises(MeshContractError) as e:
            validate_explicit_mesh_problem(p,geometry_broadphase=mode)
        errors.append(str(e.value))
    assert len(set(errors))==1

def test_face_reuse_skip_geometry_preserves_original_report():
    p,_=build_tapered_coupon(mesh_dims=(8,3,3),peak_force_n=5.)
    baseline=validate_explicit_mesh_problem(p,geometry_broadphase='native_batched',check_geometric_intersections=False).to_dict()
    assert validate_explicit_mesh_problem(p,geometry_broadphase='native_reuse_faces',check_geometric_intersections=False).to_dict()==baseline
