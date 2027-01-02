"""Public opt-in integration: same predicates, independent cache, explicit failure."""
import numpy as np
import pytest
from meshdynamics.engineering import api
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon

def test_opt_in_and_default_cache_are_separate(monkeypatch):
    p,_=build_tapered_coupon(mesh_dims=(11,6,6),peak_force_n=6.78)
    calls=[]
    actual=api.validate_explicit_mesh_problem
    def spy(*args,**kwargs):
        calls.append(kwargs["geometry_broadphase"])
        return actual(*args,**kwargs)
    monkeypatch.setattr(api,"validate_explicit_mesh_problem",spy)
    assert api._strict_preflight(p) is False
    assert api._strict_preflight(p,geometry="native") is False
    assert api._strict_preflight(p,geometry="native") is True
    assert api._strict_preflight(p) is True
    assert calls==["sphere_batched","native_resource_mesh_scoped"]

def test_opt_in_small_mesh_retains_sphere(monkeypatch):
    p,_=build_tapered_coupon(mesh_dims=(4,3,3),peak_force_n=6.79)
    actual=api.validate_explicit_mesh_problem
    modes=[]
    def spy(*args,**kwargs):
        modes.append(kwargs["geometry_broadphase"])
        return actual(*args,**kwargs)
    monkeypatch.setattr(api,"validate_explicit_mesh_problem",spy)
    api._strict_preflight(p,geometry="native")
    assert modes==["sphere"]

def test_unknown_geometry_rejected():
    p,_=build_tapered_coupon(mesh_dims=(3,2,2))
    with pytest.raises(ValueError,match="geometry"):
        api.solve_problem(p,geometry="unknown")

def test_native_failure_not_cached(monkeypatch):
    p,_=build_tapered_coupon(mesh_dims=(11,6,6),peak_force_n=6.81)
    attempts=[]
    def fail(*args,**kwargs):
        attempts.append(1)
        raise RuntimeError("native unavailable")
    monkeypatch.setattr(api,"validate_explicit_mesh_problem",fail)
    for _ in range(2):
        with pytest.raises(RuntimeError,match="native unavailable"):
            api._strict_preflight(p,geometry="native")
    assert len(attempts)==2

def test_real_solve_reports_geometry():
    p,_=build_tapered_coupon(mesh_dims=(11,6,6),peak_force_n=3.)
    a=api.solve_problem(p)
    b=api.solve_problem(p,geometry="native")
    assert a.extra_meta["geometry_preflight_mode"]=="sphere_batched"
    assert b.extra_meta["geometry_preflight_mode"]=="native_resource_mesh_scoped"
    assert b.extra_meta["geometry_preflight_cache_hit"] is False
    assert api.verify_solution(p,b,geometry="native").passed
    np.testing.assert_array_equal(a.u_m,b.u_m)
    np.testing.assert_array_equal(a.reaction_forces_n,b.reaction_forces_n)
