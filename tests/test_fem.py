"""Unit tests for M1 linear small-strain isotropic tetrahedral FEM reference solver."""

from __future__ import annotations

import numpy as np
import pytest

from meshdynamics.fem import (
    assemble_fem_system,
    build_beam_tet_mesh,
    cst_element_b_matrix,
    make_smooth_pulse_forces,
    mechanical_energy,
    simulate_semi_implicit,
    solve_static_linear,
)


def test_beam_mesh_volumes_and_symmetry() -> None:
    mesh = build_beam_tet_mesh((0.6, 0.15, 0.15), (4, 2, 2))
    assert np.all(mesh.tet_volumes_m3 > 0.0)
    expected_vol = 0.6 * 0.15 * 0.15
    assert np.isclose(mesh.tet_volumes_m3.sum(), expected_vol, rtol=1e-12)
    assert np.isclose(mesh.load_weights.sum(), 1.0, rtol=1e-12)

    system = assemble_fem_system(
        mesh.rest_positions,
        mesh.tetra_cells,
        mesh.fixed_mask,
        youngs_modulus_pa=4.0e5,
        poissons_ratio=0.30,
        density_kg_m3=1100.0,
        damping_alpha_s_inv=0.0,
    )
    # Exact symmetry of global K
    diff = (system.stiffness_k - system.stiffness_k.T).data
    assert diff.size == 0 or np.max(np.abs(diff)) < 1e-12
    # Positive lumped mass summing to total beam mass
    assert np.all(system.node_mass_kg > 0.0)
    assert np.isclose(system.node_mass_kg.sum(), expected_vol * 1100.0, rtol=1e-12)


def test_rigid_translation_zero_strain_and_force_before_clamping() -> None:
    mesh = build_beam_tet_mesh((0.5, 0.15, 0.15), (3, 2, 2))
    # Verify element B matrix annihilates rigid translation
    coords = mesh.rest_positions[mesh.tetra_cells[0]]
    b_mat, _ = cst_element_b_matrix(coords)
    rigid_t = np.tile(np.array([0.12, -0.34, 0.56]), 4)
    assert np.allclose(b_mat @ rigid_t, 0.0, atol=1e-12)

    # Verify global K annihilates arbitrary rigid body translation AND infinitesimal rotation
    system = assemble_fem_system(
        mesh.rest_positions,
        mesh.tetra_cells,
        mesh.fixed_mask,
        youngs_modulus_pa=5.0e5,
        poissons_ratio=0.28,
        density_kg_m3=1050.0,
    )
    u_trans = np.tile(np.array([0.05, -0.02, 0.03]), mesh.rest_positions.shape[0])
    assert np.allclose(system.stiffness_k.dot(u_trans), 0.0, atol=1e-9)

    omega = np.array([0.01, -0.02, 0.015])
    u_rot = np.cross(omega[None, :], mesh.rest_positions).reshape(-1)
    assert np.allclose(system.stiffness_k.dot(u_rot), 0.0, atol=1e-9)


def test_static_linear_scaling_and_mesh_convergence() -> None:
    mesh1 = build_beam_tet_mesh((0.6, 0.15, 0.15), (4, 2, 2))
    sys1 = assemble_fem_system(
        mesh1.rest_positions, mesh1.tetra_cells, mesh1.fixed_mask, 4.0e5, 0.30, 1100.0
    )
    f1 = np.zeros_like(mesh1.rest_positions)
    f1[:, 2] = -10.0 * mesh1.load_weights
    u1 = solve_static_linear(sys1, f1)
    u2 = solve_static_linear(sys1, 2.0 * f1)
    assert np.allclose(u2, 2.0 * u1, rtol=1e-10, atol=1e-12)
    assert np.all(u1[mesh1.fixed_mask] == 0.0)
    # Tip moves in -z direction
    assert u1[mesh1.probe_node, 2] < 0.0

    # Finer mesh softens CST locking toward exact Euler-Bernoulli/Timoshenko solution
    mesh2 = build_beam_tet_mesh((0.6, 0.15, 0.15), (8, 2, 2))
    sys2 = assemble_fem_system(
        mesh2.rest_positions, mesh2.tetra_cells, mesh2.fixed_mask, 4.0e5, 0.30, 1100.0
    )
    f2 = np.zeros_like(mesh2.rest_positions)
    f2[:, 2] = -10.0 * mesh2.load_weights
    u_fine = solve_static_linear(sys2, f2)
    # Compare tip magnitude: CST is stiffer on coarser meshes -> |w_fine| >= |w_coarse|
    assert abs(u_fine[mesh2.probe_node, 2]) > abs(u1[mesh1.probe_node, 2])
    # And close to analytical Euler-Bernoulli cantilever tip deflection P*L^3 / (3*E*I)
    l, b, h = 0.6, 0.15, 0.15
    inertia = b * h**3 / 12.0
    w_eb = 10.0 * l**3 / (3.0 * 4.0e5 * inertia)
    rel_err_coarse = abs(abs(u1[mesh1.probe_node, 2]) - w_eb) / w_eb
    rel_err_fine = abs(abs(u_fine[mesh2.probe_node, 2]) - w_eb) / w_eb
    assert rel_err_fine < rel_err_coarse


def test_zero_force_rest_fixed_nodes_and_energy_stability() -> None:
    mesh = build_beam_tet_mesh((0.6, 0.15, 0.15), (4, 2, 2))
    system = assemble_fem_system(
        mesh.rest_positions, mesh.tetra_cells, mesh.fixed_mask, 4.0e5, 0.30, 1100.0, damping_alpha_s_inv=0.0
    )
    # Zero force stays identically at rest
    f_zero = np.zeros((30, mesh.rest_positions.shape[0], 3))
    _, u0, v0, a0 = simulate_semi_implicit(system, f_zero, dt_s=0.001, cfl_safety_factor=0.45)
    assert np.all(u0 == 0.0) and np.all(v0 == 0.0) and np.all(a0 == 0.0)

    # Undamped free vibration bounded energy (symplectic Euler)
    f_pulse, _ = make_smooth_pulse_forces(
        mesh, num_steps=60, dt_s=0.001, peak_force_n=12.0, direction=np.array([0.0, 0.0, -1.0]), pulse_duration_s=0.015
    )
    _, disp, vel, acc = simulate_semi_implicit(system, f_pulse, dt_s=0.001, cfl_safety_factor=0.45)
    assert np.all(disp[:, mesh.fixed_mask, :] == 0.0)
    assert np.all(vel[:, mesh.fixed_mask, :] == 0.0)
    assert np.all(acc[:, mesh.fixed_mask, :] == 0.0)

    # Energy after pulse ends (t >= 20) stays nearly constant
    energies = [mechanical_energy(system, disp[t], vel[t]) for t in range(20, 60)]
    e_min, e_max = min(energies), max(energies)
    assert e_min > 0.0
    assert (e_max - e_min) / e_max < 0.05

    # Reject unstable dt
    with pytest.raises(ValueError, match="Unstable"):
        simulate_semi_implicit(system, f_pulse, dt_s=system.dt_crit_s * 1.2, cfl_safety_factor=0.45)
