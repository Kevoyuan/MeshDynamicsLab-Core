import pytest
from meshdynamics.general_mesh_research.contract import choose_native_bvh_research_layout,validate_explicit_mesh_problem
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon

@pytest.mark.parametrize('n,layout',[(1,'original'),(262143,'original'),(262144,'mesh_direct'),(1000000,'mesh_direct')])
def test_bvh_layout_route_reuses_existing_block_boundary(n,layout):
    assert choose_native_bvh_research_layout(n)==layout

def test_bvh_scoped_small_path_matches_current_accepted_route():
    p,_=build_tapered_coupon(mesh_dims=(12,5,4),peak_force_n=5.)
    assert validate_explicit_mesh_problem(p,geometry_broadphase='native_resource_mesh_scoped').to_dict()==validate_explicit_mesh_problem(p,geometry_broadphase='native_resource_route').to_dict()

def test_private_incompatible_direct_layout_fails_explicitly():
    import numpy as np
    from scipy.spatial import cKDTree
    from meshdynamics.general_mesh_research.contract import _validate_geometric_conformity
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    with pytest.raises(ValueError,match='low-memory'):
        _validate_geometric_conformity(x,np.array([[0,1,2,3]],np.int64),cKDTree(x),1.,geometry_broadphase='native_batched',native_bvh_layout='mesh_direct')
