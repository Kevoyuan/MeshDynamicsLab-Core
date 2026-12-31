"""Conservative AABB broadphase equivalence tests; unchanged narrowphase and physical gates."""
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


@pytest.mark.parametrize("shift", [0.0, 1.e9, -1.e9])
def test_linf_query_contains_every_aabb_overlap(shift):
    from meshdynamics.general_mesh_research.contract import _aabb_linf_candidates
    rng = np.random.default_rng(8149)
    emin = rng.normal(size=(80,3)) + shift
    emax = emin + rng.uniform(0, .8,size=(80,3))
    fmin = rng.normal(size=(100,3)) + shift
    fmax = fmin + rng.uniform(0, .6,size=(100,3))
    tol=1e-9
    found=_aabb_linf_candidates(emin,emax,fmin,fmax,tol)
    for i, ids in enumerate(found):
        expected=np.flatnonzero(np.all(emax[i] >= fmin-tol,axis=1) & np.all(fmax >= emin[i]-tol,axis=1))
        assert set(expected).issubset(ids)


@pytest.mark.parametrize("builder", [build_tapered_coupon, build_stepped_offset_coupon, build_warped_jittered_coupon])
def test_valid_mesh_reports_identical(builder):
    p,_=builder(mesh_dims=(8,3,3),peak_force_n=5.)
    legacy=validate_explicit_mesh_problem(p)
    candidate=validate_explicit_mesh_problem(p, geometry_broadphase="aabb_linf")
    assert candidate.to_dict()==legacy.to_dict()


def test_wrapped_mesh_still_fails():
    p,_=build_tapered_coupon(length_m=1.,root_yz_m=(.05,.05),tip_yz_m=(.05,.05),
                            mesh_dims=(25,2,2),youngs_modulus_pa=2e6,peak_force_n=.01)
    c=p.coordinates_m.copy(); theta=c[:,0]*7.;r=.15+c[:,1]
    c[:,0]=r*np.sin(theta);c[:,1]=r*np.cos(theta)-.15
    p=dataclasses.replace(p,coordinates_m=c)
    for mode in ("sphere","aabb_linf"):
        with pytest.raises(MeshContractError):
            validate_explicit_mesh_problem(p,geometry_broadphase=mode)


def test_disjoint_edges_cross_even_without_penetrating_vertices():
    # Two long, thin tetrahedra cross near their centres; no shared nodes or contained vertices.
    coords=np.array([[-2.,-.12,-.1],[-2.,.12,.1],[2.,-.12,.1],[2.,.12,-.1],
                     [-.12,-2.,-.1],[.12,-2.,.1],[-.12,2.,.1],[.12,2.,-.1]],dtype=np.float64)
    tets=np.array([[0,1,2,3],[4,5,6,7]],dtype=np.int64)
    # This direct geometric predicate test intentionally bypasses the separate topology gate.
    for mode in ("sphere","aabb_linf"):
        with pytest.raises(MeshContractError, match="Self-intersecting"):
            _validate_geometric_conformity(coords,tets,cKDTree(coords),.5,geometry_broadphase=mode)


@pytest.mark.parametrize("delta", [-1e-12, -1e-14, 0., 1e-14, 1e-12])
def test_batched_barycentric_near_gate_matches_legacy(delta):
    coords=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
                     [-1.0e-8+delta,.2,.2]],dtype=np.float64)
    tets=np.array([[0,1,2,3]],dtype=np.int64)
    outcomes=[]
    for mode in ("sphere","sphere_batched"):
        try:
            _validate_geometric_conformity(coords,tets,cKDTree(coords),1.,geometry_broadphase=mode)
            outcomes.append("passed")
        except MeshContractError as exc:
            outcomes.append(str(exc))
    assert outcomes[0]==outcomes[1]


def test_batched_mode_identical_valid_irregular_report():
    p,_=build_warped_jittered_coupon(mesh_dims=(12,4,4),peak_force_n=5.)
    assert validate_explicit_mesh_problem(p, geometry_broadphase="sphere_batched").to_dict() == validate_explicit_mesh_problem(p).to_dict()


def test_public_preflight_selects_qualified_batched_mode_for_large_mesh(monkeypatch):
    from meshdynamics.engineering import api
    p,_=build_tapered_coupon(mesh_dims=(11,6,6),peak_force_n=7.8)
    calls=[]; actual=api.validate_explicit_mesh_problem
    def spy(*args,**kw):
        calls.append(kw.get("geometry_broadphase"))
        return actual(*args,**kw)
    monkeypatch.setattr(api,"validate_explicit_mesh_problem",spy)
    assert api._strict_preflight(p) is False
    assert calls==["sphere_batched"]


def test_public_preflight_preserves_small_original_path(monkeypatch):
    from meshdynamics.engineering import api
    p,_=build_tapered_coupon(mesh_dims=(4,3,3),peak_force_n=7.4)
    calls=[]; actual=api.validate_explicit_mesh_problem
    def spy(*args,**kw):
        calls.append(kw.get("geometry_broadphase"))
        return actual(*args,**kw)
    monkeypatch.setattr(api,"validate_explicit_mesh_problem",spy)
    assert api._strict_preflight(p) is False
    assert calls==["sphere"]


def test_malformed_connectivity_keeps_structured_failed_check():
    from meshdynamics.engineering import solve_problem,verify_solution
    p,_=build_tapered_coupon(mesh_dims=(3,2,2),peak_force_n=5.)
    out=solve_problem(p)
    bad=dataclasses.replace(p,tetra_cells=np.asarray(0,dtype=np.int64))
    assert not verify_solution(bad,out).passed
