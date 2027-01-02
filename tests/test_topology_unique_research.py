import dataclasses
import numpy as np
import pytest
from scipy.spatial import cKDTree
from meshdynamics.general_mesh_research.contract import MeshContractError, validate_explicit_mesh_problem, _validate_geometric_conformity
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon

@pytest.mark.parametrize('builder',[build_tapered_coupon,build_warped_jittered_coupon,build_stepped_offset_coupon])
def test_native_lexsort_same_complete_geometry_report(builder):
    p,_=builder(mesh_dims=(8,3,3),peak_force_n=5.,permute_seed=493)
    old=validate_explicit_mesh_problem(p,geometry_broadphase='native_batched')
    assert validate_explicit_mesh_problem(p,geometry_broadphase='native_lexsort').to_dict()==old.to_dict()

@pytest.mark.parametrize('width',[2,3,4])
def test_topology_unique_exact_signed_int64_strided_and_empty(width):
    from meshdynamics.general_mesh_research.topology_unique import canonical_unique
    rng=np.random.default_rng(4130+width)
    v=np.array([np.iinfo(np.int64).min,np.iinfo(np.int64).max,-1,0,1,-17,77],dtype=np.int64)
    backing=v[rng.integers(0,len(v),size=(1000,2*width))]
    for a in (backing[:,::2],backing[:,:width],backing[:0,:width]):
        before=a.copy();out=canonical_unique(a)
        np.testing.assert_array_equal(out,np.unique(a,axis=0))
        assert out.dtype==a.dtype and np.array_equal(a,before)

def test_native_lexsort_rejects_duplicate_tets():
    p,_=build_tapered_coupon(mesh_dims=(4,3,3),peak_force_n=1.)
    bad=dataclasses.replace(p,tetra_cells=np.vstack((p.tetra_cells,p.tetra_cells[:1])))
    for mode in ('native_batched','native_lexsort'):
        with pytest.raises(MeshContractError,match='duplicate'):
            validate_explicit_mesh_problem(bad,geometry_broadphase=mode)
