import numpy as np
import pytest
from meshdynamics.general_mesh_research.contract import choose_geometry_research_mode,validate_explicit_mesh_problem
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon

@pytest.mark.parametrize('n,mode',[(1,'native_reuse_faces'),(262143,'native_reuse_faces'),(262144,'native_stream_quality'),(1000000,'native_stream_quality')])
def test_route_only_from_tet_count(n,mode):
    assert choose_geometry_research_mode(n)==mode

@pytest.mark.parametrize('n',[0,-1,True,1.5])
def test_route_rejects_bad_size(n):
    with pytest.raises(ValueError):choose_geometry_research_mode(n)

def test_small_route_exactly_matches_accepted_path():
    p,_=build_tapered_coupon(mesh_dims=(9,4,4),peak_force_n=5.)
    baseline=validate_explicit_mesh_problem(p,geometry_broadphase='native_reuse_faces').to_dict()
    assert validate_explicit_mesh_problem(p,geometry_broadphase='native_resource_route').to_dict()==baseline
