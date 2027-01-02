import numpy as np
import pytest
from meshdynamics.general_mesh_research.contract import (
    _analyze_faces_and_dual_graph,_analyze_faces_compact,_compute_tet_quality_metrics,_compute_tet_quality_stream,
    compute_signed_tet_volumes, validate_explicit_mesh_problem, MeshContractError
)
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon

@pytest.mark.parametrize('builder',[build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon])
def test_compact_exact_face_partition(builder):
    p,_=builder(mesh_dims=(20,6,6),peak_force_n=5.,permute_seed=202701777)
    a=_analyze_faces_and_dual_graph(p.tetra_cells,return_canonical=True);b=_analyze_faces_compact(p.tetra_cells,return_canonical=True)
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    ref=validate_explicit_mesh_problem(p,geometry_broadphase='native_batched').to_dict()
    for mode in ('native_compact_partition','native_stream_quality','native_compact_nostream','native_quality_nostream'):
        assert validate_explicit_mesh_problem(p,geometry_broadphase=mode).to_dict()==ref

@pytest.mark.parametrize('tets',[
    np.array([[0,1,2,3],[0,1,2,4],[0,1,2,5]],np.int64),
    np.array([[0,1,2,3],[0,1,2,4]],np.int64),
])
def test_compact_preserves_nonmanifold_and_orientation_errors(tets):
    msgs=[]
    for f in (_analyze_faces_and_dual_graph,_analyze_faces_compact):
        with pytest.raises(MeshContractError) as e:f(tets,return_canonical=True)
        msgs.append(str(e.value))
    assert msgs[0]==msgs[1]

def test_stream_quality_order_statistics_bit_equal():
    # 20,001 independently distorted, positive tetrahedra exercise >=3 blocks,
    # including a non-full final block. No physical mesh claim for this primitive.
    rng=np.random.default_rng(202701777)
    n=20001
    points=rng.normal(size=(n,4,3))
    tets=np.arange(n*4,dtype=np.int64).reshape(-1,4)
    coords=points.reshape(-1,3)
    v=compute_signed_tet_volumes(coords,tets)
    neg=v<0
    tets[neg,1],tets[neg,2]=tets[neg,2].copy(),tets[neg,1].copy()
    v=compute_signed_tet_volumes(coords,tets)
    assert np.all(v>0)
    a=_compute_tet_quality_metrics(coords,tets,v);b=_compute_tet_quality_stream(coords,tets,v)
    assert a==b
    for k in a:assert np.float64(a[k]).tobytes()==np.float64(b[k]).tobytes()

def test_compact_cross_block_group_order():
    # Enough shared groups to cross several parity blocks; a strip of valid
    # tets from a synthetic regular volume with node and element permutation.
    p,_=build_tapered_coupon(mesh_dims=(26,13,13),peak_force_n=5.,permute_seed=323)
    a=_analyze_faces_and_dual_graph(p.tetra_cells,return_canonical=True);b=_analyze_faces_compact(p.tetra_cells,return_canonical=True)
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)

def test_stream_quality_invalid_mesh_same_error():
    import dataclasses
    p,_=build_tapered_coupon(length_m=1.,root_yz_m=(.05,.05),tip_yz_m=(.05,.05),
                            mesh_dims=(25,2,2),youngs_modulus_pa=2e6,peak_force_n=.01)
    c=p.coordinates_m.copy();theta=c[:,0]*7.;r=.15+c[:,1]
    c[:,0]=r*np.sin(theta);c[:,1]=r*np.cos(theta)-.15
    p=dataclasses.replace(p,coordinates_m=c)
    errors=[]
    for mode in ('native_batched','native_compact_partition','native_stream_quality','native_compact_nostream','native_quality_nostream'):
        with pytest.raises(MeshContractError) as e:
            validate_explicit_mesh_problem(p,geometry_broadphase=mode)
        errors.append(str(e.value))
    assert len(set(errors))==1

def test_compact_without_geometry_reuses_no_unchecked_faces():
    p,_=build_tapered_coupon(mesh_dims=(8,3,3),peak_force_n=5.)
    baseline=validate_explicit_mesh_problem(p,geometry_broadphase='native_batched',check_geometric_intersections=False).to_dict()
    for mode in ('native_compact_partition','native_stream_quality','native_compact_nostream','native_quality_nostream'):
        assert validate_explicit_mesh_problem(p,geometry_broadphase=mode,check_geometric_intersections=False).to_dict()==baseline
