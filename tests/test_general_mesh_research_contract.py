"""Comprehensive G0 contract, mechanical admissibility, geometry/traction, patch, and checker tests."""

from __future__ import annotations

import numpy as np
import pytest

from meshdynamics.general_mesh_research.baselines import (
    solve_classical_newton_csc_colamd_quad,
    solve_classical_newton_csc_colamd_secant,
    solve_classical_newton_csc_gmres_ilu,
)
from meshdynamics.general_mesh_research.checker import (
    check_general_solution_independently,
    compute_independent_energies_general,
)
from meshdynamics.general_mesh_research.contract import (
    ExplicitMeshProblem,
    MeshContractError,
    SolverOutput,
    SolverSettings,
    validate_explicit_mesh_problem,
)
from meshdynamics.general_mesh_research.dev_cases import build_dev_case, get_dev_case_specs
from meshdynamics.general_mesh_research.geometry import (
    build_simple_shear_patch_fixture,
    build_stepped_offset_coupon,
    build_tapered_coupon,
    build_uniaxial_stretch_patch_fixture,
    build_unstructured_delaunay_specimen,
    build_warped_jittered_coupon,
    build_zero_load_fixture,
    integrate_surface_traction_total_force,
    permute_explicit_problem,
)
from meshdynamics.general_mesh_research.incumbent_v04 import solve_incumbent_v04
from meshdynamics.general_mesh_research.reference import solve_exact_newton_reference


def _tiny_valid_problem() -> ExplicitMeshProblem:
    prob, _ = build_tapered_coupon(
        mesh_dims=(3, 2, 2),
        peak_force_n=25.0,
        load_schedule=(0.0, 0.25, 0.5, 0.75, 1.0),
    )
    return prob


def test_problem_is_genuinely_immutable_and_strictly_typed() -> None:
    """M1 + M2: bytes-backed immutability (setflags(write=True) fails) and canonical dtypes."""
    prob = _tiny_valid_problem()
    for forbidden in ("case_id", "tier", "group", "seed", "family", "ref_u_m"):
        assert not hasattr(prob, forbidden)
    for arr in (prob.coordinates_m, prob.tetra_cells, prob.clamped_nodes, prob.nodal_peak_forces_n):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr.setflags(write=True)
    with pytest.raises((ValueError, TypeError)):
        prob.coordinates_m[0, 0] = 999.0

    # Strict canonical dtype rejections (no silent lossy conversion)
    with pytest.raises(MeshContractError, match="exact dtype float64"):
        ExplicitMeshProblem(
            prob.coordinates_m.astype(np.float32),
            prob.tetra_cells, prob.clamped_nodes, prob.nodal_peak_forces_n,
            prob.youngs_modulus_pa, prob.poissons_ratio, prob.load_schedule,
        )
    with pytest.raises(MeshContractError, match="exact dtype float64"):
        ExplicitMeshProblem(
            np.zeros_like(prob.coordinates_m, dtype=np.int64),
            prob.tetra_cells, prob.clamped_nodes, prob.nodal_peak_forces_n,
            prob.youngs_modulus_pa, prob.poissons_ratio, prob.load_schedule,
        )
    with pytest.raises(MeshContractError, match="single real scalar"):
        ExplicitMeshProblem(
            prob.coordinates_m, prob.tetra_cells, prob.clamped_nodes, prob.nodal_peak_forces_n,
            "2.0e5", prob.poissons_ratio, prob.load_schedule,  # type: ignore[arg-type]
        )
    with pytest.raises(MeshContractError, match="real scalar"):
        ExplicitMeshProblem(
            prob.coordinates_m, prob.tetra_cells, prob.clamped_nodes, prob.nodal_peak_forces_n,
            prob.youngs_modulus_pa, prob.poissons_ratio, (False, True),  # type: ignore[arg-type]
        )


def test_contract_rejects_partial_dof_heterogeneous_material_and_bad_permutations() -> None:
    prob = _tiny_valid_problem()
    n = prob.coordinates_m.shape[0]
    e = prob.tetra_cells.shape[0]

    partial_mask = np.zeros((n, 3), dtype=np.bool_)
    partial_mask[:, 0] = prob.clamped_nodes
    with pytest.raises(MeshContractError, match="partial-DOF"):
        ExplicitMeshProblem(
            prob.coordinates_m, prob.tetra_cells, partial_mask, prob.nodal_peak_forces_n,
            prob.youngs_modulus_pa, prob.poissons_ratio, prob.load_schedule,
        )

    with pytest.raises(MeshContractError, match="heterogeneity"):
        ExplicitMeshProblem(
            prob.coordinates_m, prob.tetra_cells, prob.clamped_nodes, prob.nodal_peak_forces_n,
            np.full(e, 2.0e5), prob.poissons_ratio, prob.load_schedule,  # type: ignore[arg-type]
        )

    with pytest.raises(MeshContractError, match="heterogeneity"):
        ExplicitMeshProblem(
            prob.coordinates_m, prob.tetra_cells, prob.clamped_nodes, prob.nodal_peak_forces_n,
            prob.youngs_modulus_pa, [0.30, 0.31], prob.load_schedule,  # type: ignore[arg-type]
        )

    # M3: negative/aliasing and float permutations rejected before indexing
    bad_perm = np.arange(n, dtype=np.int64)
    bad_perm[0] = -1
    bad_perm[1] = n - 1  # distinct values? wait: ensure distinct with aliasing: replace 0 -> -1 (aliases n-1)
    bad_perm_alias = np.concatenate(([-1], np.arange(n - 1, dtype=np.int64)))
    with pytest.raises(MeshContractError, match="bijection"):
        permute_explicit_problem(prob, bad_perm_alias)
    with pytest.raises(MeshContractError, match="integer dtype"):
        permute_explicit_problem(prob, np.arange(n, dtype=np.float64))


def test_validator_rejects_corrupt_and_mechanically_inadmissible_meshes() -> None:
    """H1 + H2 + contract validation: reject inverted, point/edge-connected, hanging-node, intersecting, corrupt meshes."""
    base = _tiny_valid_problem()

    def _replace(**kw) -> ExplicitMeshProblem:
        return ExplicitMeshProblem(
            coordinates_m=kw.get("coordinates_m", base.coordinates_m),
            tetra_cells=kw.get("tetra_cells", base.tetra_cells),
            clamped_nodes=kw.get("clamped_nodes", base.clamped_nodes),
            nodal_peak_forces_n=kw.get("nodal_peak_forces_n", base.nodal_peak_forces_n),
            youngs_modulus_pa=kw.get("youngs_modulus_pa", base.youngs_modulus_pa),
            poissons_ratio=kw.get("poissons_ratio", base.poissons_ratio),
            load_schedule=kw.get("load_schedule", base.load_schedule),
        )

    # 1. Negative signed volume (inverted tet) rejected without silent flip
    bad_tets = base.tetra_cells.copy()
    bad_tets[0, 1], bad_tets[0, 2] = bad_tets[0, 2], bad_tets[0, 1]
    with pytest.raises(MeshContractError, match="Inverted tetrahedra"):
        validate_explicit_mesh_problem(_replace(tetra_cells=bad_tets))

    # 2. Repeated/duplicate element (even with permuted vertices)
    dup_tets = np.vstack([base.tetra_cells, base.tetra_cells[0:1, [0, 2, 3, 1]]])
    with pytest.raises(MeshContractError, match="repeated/duplicate"):
        validate_explicit_mesh_problem(_replace(tetra_cells=dup_tets))

    # 3. Repeated vertex inside tet & out-of-range index
    self_tet = base.tetra_cells.copy()
    self_tet[0, 3] = self_tet[0, 0]
    with pytest.raises(MeshContractError, match="repeated vertex"):
        validate_explicit_mesh_problem(_replace(tetra_cells=self_tet))
    oor_tet = base.tetra_cells.copy()
    oor_tet[0, 0] = base.coordinates_m.shape[0]
    with pytest.raises(MeshContractError, match="out-of-range"):
        validate_explicit_mesh_problem(_replace(tetra_cells=oor_tet))

    # 4. Orphan node & coincident nodes
    orphan_coords = np.vstack([base.coordinates_m, np.array([[5.0, 5.0, 5.0]])])
    orphan_clamp = np.concatenate([base.clamped_nodes, [False]])
    orphan_force = np.vstack([base.nodal_peak_forces_n, np.zeros((1, 3))])
    with pytest.raises(MeshContractError, match="orphan"):
        validate_explicit_mesh_problem(
            _replace(coordinates_m=orphan_coords, clamped_nodes=orphan_clamp, nodal_peak_forces_n=orphan_force)
        )
    dup_coords = base.coordinates_m.copy()
    dup_coords[1] = dup_coords[0]
    with pytest.raises(MeshContractError, match="duplicate/coincident"):
        validate_explicit_mesh_problem(_replace(coordinates_m=dup_coords))

    # 5. H1 counterexample: point-connected 2-tet rigid-body mechanism (shares vertex 0 only)
    x_pt = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)]).astype(np.float64)
    p_pt = ExplicitMeshProblem(
        x_pt, np.array([[0, 1, 2, 3], [0, 5, 4, 6]], dtype=np.int64),
        np.arange(7) < 3, x_pt.copy(), 100.0, 0.3, (0.0, 1.0),
    )
    with pytest.raises(MeshContractError, match="face-connected"):
        validate_explicit_mesh_problem(p_pt)

    # 6. H1 counterexample: edge-connected hinge (2 tets sharing edge (0,1) only)
    x_edge = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        dtype=np.float64,
    )
    p_edge = ExplicitMeshProblem(
        x_edge, np.array([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=np.int64),
        np.array([True, True, True, False, False, False]), np.ones_like(x_edge), 100.0, 0.3, (0.0, 1.0),
    )
    with pytest.raises(MeshContractError, match="face-connected"):
        validate_explicit_mesh_problem(p_edge)

    # 7. H2 counterexample: hanging node / vertex penetration inside an adjacent tetrahedron
    # Two face-adjacent tets sharing (0,1,2) plus a third tet whose vertex penetrates tet 0
    x_hang = np.array(
        [
            [0.0, 0.0, 0.0],  # 0
            [1.0, 0.0, 0.0],  # 1
            [0.0, 1.0, 0.0],  # 2
            [0.0, 0.0, 1.0],  # 3 (tet 0: [0,1,2,3], vol > 0)
            [0.0, 0.0, -1.0],  # 4 (tet 1: [0,2,1,4], shares face (0,1,2), vol > 0)
            [0.2, 0.2, 0.2],  # 5 (strictly inside tet 0!)
        ],
        dtype=np.float64,
    )
    # Attach tet 2 on exterior face (0,1,4) with apex 5 penetrating tet 0: check sign of [0,1,4,5] -> orient positive
    t_hang = np.array([[0, 1, 2, 3], [0, 2, 1, 4], [0, 1, 4, 5]], dtype=np.int64)
    from meshdynamics.general_mesh_research.geometry import orient_tetrahedra_positive

    t_hang = orient_tetrahedra_positive(x_hang, t_hang)
    p_hang = ExplicitMeshProblem(
        x_hang, t_hang,
        np.array([True, True, True, False, False, False]),
        np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 1.0], [0, 0, 0], [0, 0, 0]], dtype=np.float64),
        100.0, 0.3, (0.0, 1.0),
    )
    with pytest.raises(MeshContractError, match="Non-conforming|Overlapping|Non-manifold|Self-intersecting"):
        validate_explicit_mesh_problem(p_hang)

    # 8. Disconnected components, collinear support, zero load, NaN, bad nu/schedule, zero volume
    n0 = base.coordinates_m.shape[0]
    c2 = np.vstack([base.coordinates_m, base.coordinates_m + np.array([[5.0, 0.0, 0.0]])])
    t2 = np.vstack([base.tetra_cells, base.tetra_cells + n0])
    cl2 = np.concatenate([base.clamped_nodes, base.clamped_nodes])
    f2 = np.vstack([base.nodal_peak_forces_n, base.nodal_peak_forces_n])
    with pytest.raises(MeshContractError, match="face-connected|Disconnected"):
        validate_explicit_mesh_problem(_replace(coordinates_m=c2, tetra_cells=t2, clamped_nodes=cl2, nodal_peak_forces_n=f2))

    collinear_clamp = np.zeros_like(base.clamped_nodes)
    collinear_idx = np.flatnonzero(
        (base.coordinates_m[:, 0] == 0.0) & (np.abs(base.coordinates_m[:, 1] - base.coordinates_m[0, 1]) < 1e-12)
    )
    collinear_clamp[collinear_idx] = True
    with pytest.raises(MeshContractError, match="Underconstrained support|Insufficient support"):
        validate_explicit_mesh_problem(_replace(clamped_nodes=collinear_clamp))

    with pytest.raises(MeshContractError, match="Zero load"):
        validate_explicit_mesh_problem(_replace(nodal_peak_forces_n=np.zeros_like(base.nodal_peak_forces_n)))

    nan_coords = base.coordinates_m.copy()
    nan_coords[0, 1] = np.nan
    with pytest.raises(MeshContractError, match="NaN"):
        validate_explicit_mesh_problem(_replace(coordinates_m=nan_coords))
    with pytest.raises(MeshContractError, match="poissons_ratio"):
        validate_explicit_mesh_problem(_replace(poissons_ratio=0.495))
    with pytest.raises(MeshContractError, match="strictly increasing"):
        validate_explicit_mesh_problem(_replace(load_schedule=(0.0, 0.5, 0.5, 1.0)))
    with pytest.raises(MeshContractError, match="start at exactly 0.0"):
        validate_explicit_mesh_problem(_replace(load_schedule=(0.1, 0.5, 1.0)))

    flat_coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64)
    flat_tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    flat_clamp = np.array([True, True, True, False], dtype=np.bool_)
    flat_force = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, -1.0]], dtype=np.float64)
    with pytest.raises(MeshContractError, match="degenerate tetrahedron volume|Zero"):
        validate_explicit_mesh_problem(
            ExplicitMeshProblem(flat_coords, flat_tets, flat_clamp, flat_force, 2e5, 0.3, (0.0, 1.0))
        )


def test_traction_surface_selectors_and_four_geometry_families_plus_dev_specs() -> None:
    """M4 + H3 + M5: independent area/centroid/moment verification, bad selectors rejected, all 10 dev specs valid."""
    p1, m1 = build_tapered_coupon(
        length_m=1.0, root_yz_m=(0.24, 0.20), tip_yz_m=(0.14, 0.12),
        mesh_dims=(6, 3, 3), peak_force_n=40.0, force_direction=(0.0, 0.0, -1.0),
    )
    p2, m2 = build_warped_jittered_coupon(
        length_m=1.0, root_yz_m=(0.22, 0.20), tip_yz_m=(0.16, 0.14),
        mesh_dims=(6, 3, 3), peak_force_n=40.0, force_direction=(0.0, 0.0, -1.0), permute_seed=11,
    )
    p3, m3 = build_stepped_offset_coupon(
        mesh_dims=(8, 4, 4), peak_force_n=40.0, force_direction=(0.0, 0.0, -1.0), permute_seed=12,
    )
    p4, m4 = build_unstructured_delaunay_specimen(
        length_m=1.0, root_yz_m=(0.24, 0.20), tip_yz_m=(0.16, 0.14),
        h_target_m=0.075, peak_force_n=40.0, force_direction=(0.0, 0.0, -1.0), permute_seed=13,
    )

    assert m1["topology_kind"] == "structured_mapped"
    assert m2["topology_kind"] == "jittered_structured"
    assert m3["topology_kind"] == "conforming_stepped_structured"
    assert m4["topology_kind"] == "unstructured_delaunay"
    assert m4["node_tet_degree_stats"]["std"] > 2.0
    assert m4["hull_vol_rel_err"] < 1e-11

    # Independent verification of tip area, centroid, force, and moment on p1 (unrotated tapered coupon)
    assert abs(m1["traction_info"]["selected_area_m2"] - 0.14 * 0.12) < 1e-12
    assert np.allclose(m1["traction_info"]["selected_centroid_m"], [1.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(p1.nodal_peak_forces_n.sum(axis=0), [0.0, 0.0, -40.0], atol=1e-11)
    # Resultant moment about origin = [1, 0, 0] x [0, 0, -40] = [0, +40, 0]
    assert np.allclose(np.cross(p1.coordinates_m, p1.nodal_peak_forces_n).sum(axis=0), [0.0, 40.0, 0.0], atol=1e-10)

    # Deliberately broken selectors (non-bool dtype, empty selection, clamped-face overlap) rejected
    with pytest.raises(MeshContractError, match="exact dtype bool"):
        integrate_surface_traction_total_force(
            p1.coordinates_m, p1.tetra_cells,
            lambda fp, c, n: np.ones(fp.shape[0], dtype=np.int64),
            [0.0, 0.0, -10.0], clamped_nodes=p1.clamped_nodes,
        )
    with pytest.raises(MeshContractError, match="zero exterior"):
        integrate_surface_traction_total_force(
            p1.coordinates_m, p1.tetra_cells,
            lambda fp, c, n: np.zeros(fp.shape[0], dtype=np.bool_),
            [0.0, 0.0, -10.0], clamped_nodes=p1.clamped_nodes,
        )
    with pytest.raises(MeshContractError, match="clamped"):
        integrate_surface_traction_total_force(
            p1.coordinates_m, p1.tetra_cells,
            lambda fp, c, n: np.all(np.abs(fp[:, :, 0]) < 1e-9, axis=1),
            [0.0, 0.0, -10.0], clamped_nodes=p1.clamped_nodes,
        )

    for p, m in ((p1, m1), (p2, m2), (p3, m3), (p4, m4)):
        q = validate_explicit_mesh_problem(p, check_geometric_intersections=True)
        assert q.n_face_connected_components == 1
        assert q.boundary_volume_rel_err < 1e-12
        assert abs(q.total_peak_force_n - 40.0) < 1e-11
        assert m["traction_info"]["total_force_err_n"] < 1e-12
        assert m["traction_info"]["total_moment_err_nm"] < 1e-11

    # Verify all 10 DEV-ONLY specs validate cleanly including >=2 cases at ~8-10k DOFs
    specs, skipped = get_dev_case_specs()
    assert 8 <= len(specs) <= 12
    assert any(t["tier"] == "xlarge_50k" and t["status"] == "NOT_RUN" for t in skipped)
    large_dofs = []
    for sp in specs:
        prob, meta = build_dev_case(sp)
        q = validate_explicit_mesh_problem(prob, check_geometric_intersections=True)
        assert q.n_face_connected_components == 1
        if sp.topology_kind == "unstructured_delaunay":
            assert q.min_radius_ratio >= 0.12
            assert meta["hull_vol_rel_err"] < 1e-10
        if sp.tier == "large_9k":
            large_dofs.append(q.n_free_dofs)
    assert len(large_dofs) >= 2
    assert all(7500 <= d <= 11500 for d in large_dofs), large_dofs


def test_analytic_patch_and_zero_load_fixtures_all_solvers() -> None:
    settings = SolverSettings()

    prob_sh, u_exact_sh, w_exact_sh = build_simple_shear_patch_fixture(
        h_target_m=0.14, shear_gamma=0.20, num_increments=4, unstructured=True
    )
    for fn in (
        solve_exact_newton_reference,
        solve_classical_newton_csc_colamd_secant,
        solve_classical_newton_csc_colamd_quad,
        solve_classical_newton_csc_gmres_ilu,
        solve_incumbent_v04,
    ):
        out = fn(prob_sh, settings)
        assert out.reported_converged, f"{out.method} failed: {out.failure_reason}"
        chk = check_general_solution_independently(prob_sh, settings, out)
        assert chk.passed, f"{out.method} checker fail: {chk.reasons}"
        assert chk.max_moment_err_nm < 1e-6
        assert np.max(np.abs(out.u_m - u_exact_sh)) < 1e-8
        w_num, _ = compute_independent_energies_general(prob_sh, out.u_m)
        assert np.max(np.abs(w_num - w_exact_sh)) / max(float(w_exact_sh[-1]), 1.0) < 1e-8

    prob_ux, u_final_ux, w_final_ux = build_uniaxial_stretch_patch_fixture(axial_strain=0.15, num_increments=4)
    out_ux = solve_incumbent_v04(prob_ux, settings)
    assert out_ux.reported_converged
    chk_ux = check_general_solution_independently(prob_ux, settings, out_ux)
    assert chk_ux.passed, chk_ux.reasons
    assert np.max(np.abs(out_ux.u_m[-1] - u_final_ux)) < 1e-10
    w_ux, _ = compute_independent_energies_general(prob_ux, out_ux.u_m)
    assert abs(float(w_ux[-1]) - w_final_ux) / abs(w_final_ux) < 1e-10

    prob_zero = build_zero_load_fixture(num_increments=3)
    with pytest.raises(MeshContractError, match="Zero load"):
        validate_explicit_mesh_problem(prob_zero, allow_zero_load=False)
    out_z = solve_exact_newton_reference(prob_zero, settings, allow_zero_load=True)
    assert out_z.reported_converged
    assert float(np.max(np.abs(out_z.u_m))) == 0.0
    chk_z = check_general_solution_independently(prob_zero, settings, out_z, allow_zero_load=True)
    assert chk_z.passed, chk_z.reasons
    assert chk_z.min_j_overall == pytest.approx(1.0)


def test_independent_checker_rejects_nan_refs_small_signal_moment_and_false_success() -> None:
    """H4 + M6 + L3: NaN references, incomplete refs, small-signal floor errors, moment imbalance, false success."""
    prob = _tiny_valid_problem()
    settings = SolverSettings()
    ref = solve_exact_newton_reference(prob, settings)
    assert ref.reported_converged
    w_ref, pi_ref = compute_independent_energies_general(prob, ref.u_m)
    assert check_general_solution_independently(
        prob, settings, ref,
        ref_u_m=ref.u_m, ref_reactions_n=ref.reaction_forces_n,
        ref_strain_energies_j=w_ref, ref_total_energies_j=pi_ref,
        require_full_reference=True,
    ).passed

    def _clone(u=None, r=None, conv=True, timed_out=False, mem_exc=False) -> SolverOutput:
        return SolverOutput(
            method="poison",
            reported_converged=conv,
            u_m=ref.u_m.copy() if u is None else u,
            reaction_forces_n=ref.reaction_forces_n.copy() if r is None else r,
            total_iters=1, total_cutbacks=0, total_substeps=1, total_ls_evals=0,
            rejected_initial_guesses=0, setup_ms=0.0, assembly_ms=0.0,
            linear_solve_ms=0.0, residual_ls_ms=0.0, total_wall_ms=1.0,
            timed_out=timed_out, memory_exceeded=mem_exc,
        )

    # H4: NaN references MUST ALWAYS FAIL (never bypassed by NaN > tol == False!)
    chk_nan_u = check_general_solution_independently(prob, settings, _clone(), ref_u_m=np.full_like(ref.u_m, np.nan))
    assert not chk_nan_u.passed and any("nonfinite_ref_u_m" in x for x in chk_nan_u.reasons)
    chk_nan_r = check_general_solution_independently(prob, settings, _clone(), ref_reactions_n=np.full_like(ref.reaction_forces_n, np.nan))
    assert not chk_nan_r.passed and any("nonfinite_ref_reactions_n" in x for x in chk_nan_r.reasons)
    chk_nan_w = check_general_solution_independently(prob, settings, _clone(), ref_strain_energies_j=np.full_like(w_ref, np.nan))
    assert not chk_nan_w.passed and any("nonfinite_ref_strain_energies_j" in x for x in chk_nan_w.reasons)
    chk_nan_pi = check_general_solution_independently(prob, settings, _clone(), ref_total_energies_j=np.full_like(pi_ref, np.inf))
    assert not chk_nan_pi.passed and any("nonfinite_ref_total_energies_j" in x for x in chk_nan_pi.reasons)

    # Incomplete reference bundle fails when require_full_reference=True
    chk_inc = check_general_solution_independently(prob, settings, _clone(), ref_u_m=ref.u_m, require_full_reference=True)
    assert not chk_inc.passed and any("incomplete_reference_bundle" in x for x in chk_inc.reasons)

    # M6: small-signal denominator floor check (error 1e-9 on 1e-10 energy with 1e-8 floor -> rel=0.1 > 1e-6 -> FAIL!)
    w_small = w_ref.copy()
    w_small[0] = 1.0e-10
    chk_small = check_general_solution_independently(prob, settings, _clone(), ref_strain_energies_j=w_small)
    assert not chk_small.passed and any("strain_energy_ref_mismatch" in x for x in chk_small.reasons)

    # False success with poisoned displacement, skipped state, BC violation, inverted J, reaction/moment error
    u_bad = ref.u_m.copy()
    free_idx = int(np.flatnonzero(~prob.clamped_nodes)[-1])
    u_bad[2, free_idx, 2] += 1e-3
    assert not check_general_solution_independently(prob, settings, _clone(u=u_bad), ref_u_m=ref.u_m).passed
    assert not check_general_solution_independently(prob, settings, _clone(u=ref.u_m[:-1]), ref_u_m=ref.u_m).passed

    u_bc = ref.u_m.copy()
    clamp_idx = int(np.flatnonzero(prob.clamped_nodes)[0])
    u_bc[1, clamp_idx, 0] = 1e-6
    r_bc = check_general_solution_independently(prob, settings, _clone(u=u_bc))
    assert not r_bc.passed and any("bc_violation" in x for x in r_bc.reasons)

    u_inv = ref.u_m.copy()
    u_inv[-1, :, 0] = -2.0 * prob.coordinates_m[:, 0]
    u_inv[-1, prob.clamped_nodes] = 0.0
    assert not check_general_solution_independently(prob, settings, _clone(u=u_inv)).passed

    # L3: zero-sum force dipole perturbation on two distinct clamped nodes keeps net force balance == 0 but breaks moment balance!
    cl_idxs = np.flatnonzero(prob.clamped_nodes)
    r_mom = ref.reaction_forces_n.copy()
    r_mom[-1, cl_idxs[0], 0] += 0.5
    r_mom[-1, cl_idxs[-1], 0] -= 0.5
    chk_mom = check_general_solution_independently(prob, settings, _clone(r=r_mom))
    assert not chk_mom.passed and any("net_moment_fail" in x for x in chk_mom.reasons)

    r_free = ref.reaction_forces_n.copy()
    r_free[-1, free_idx, 0] = 1e-3
    assert not check_general_solution_independently(prob, settings, _clone(r=r_free)).passed

    w_bad = w_ref.copy()
    w_bad[-1] += 0.5
    assert not check_general_solution_independently(prob, settings, _clone(), ref_strain_energies_j=w_bad).passed
    pi_bad = pi_ref.copy()
    pi_bad[-1] += 0.5
    assert not check_general_solution_independently(prob, settings, _clone(), ref_total_energies_j=pi_bad).passed

    assert not check_general_solution_independently(prob, settings, _clone(conv=False)).passed
    assert not check_general_solution_independently(prob, settings, _clone(timed_out=True)).passed
    assert not check_general_solution_independently(prob, settings, _clone(mem_exc=True)).passed
