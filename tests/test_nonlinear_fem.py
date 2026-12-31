"""Independent N1 physics validation gates for compressible neo-Hookean P1 tetrahedra."""

from __future__ import annotations

import numpy as np
import pytest

from meshdynamics.fem import assemble_fem_system, solve_static_linear
from meshdynamics.nonlinear_fem import (
    NonlinearMeshCache,
    assemble_energy_and_internal_force,
    assemble_tangent_ff,
    build_end_traction_force,
    compute_deformation_gradients,
    lame_parameters,
    solve_load_path,
    solve_newton_step,
)


def _nontrivial_displacement(cache: NonlinearMeshCache, seed: int = 7, amp: float = 0.04) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos = cache.mesh.rest_positions
    lx = float(pos[:, 0].max())
    s = pos[:, 0] / max(lx, 1e-9)
    # Smooth finite bending + axial + slight noise, zero on fixed face
    u = np.zeros_like(pos)
    u[:, 0] = 0.08 * amp * s**2
    u[:, 1] = 0.15 * amp * s**2
    u[:, 2] = -amp * s**2
    u += rng.normal(0.0, 0.02 * amp, size=u.shape) * s[:, None]
    u[cache.mesh.fixed_mask] = 0.0
    return u


def test_finite_difference_energy_gradient_and_tangent_convergence() -> None:
    cache = NonlinearMeshCache.build_coupon((0.60, 0.15, 0.15), (4, 2, 2))
    e_pa, nu = 2.0e5, 0.30

    for seed in (1, 17, 42):
        u = _nontrivial_displacement(cache, seed=seed, amp=0.08)
        rng = np.random.default_rng(seed + 100)
        d_full = rng.normal(size=cache.n_dofs)
        d_full[cache.fixed_dofs] = 0.0
        d_full /= np.linalg.norm(d_full)
        d_f = d_full[cache.free_dofs]

        k_ff, _, f_int, min_j, ok = assemble_tangent_ff(cache, u, e_pa, nu)
        assert ok and min_j > 0.0

        # Exact symmetry of consistent tangent
        asym = (k_ff - k_ff.T).data
        assert asym.size == 0 or float(np.max(np.abs(asym))) < 1e-10 * float(np.max(np.abs(k_ff.data)))

        # Central FD directional derivative of energy -> internal force
        errs_g = []
        errs_k = []
        for eps in (1e-4, 1e-5, 1e-6):
            ep, fp, _, okp = assemble_energy_and_internal_force(cache, u + eps * d_full.reshape(-1, 3), e_pa, nu)
            em, fm, _, okm = assemble_energy_and_internal_force(cache, u - eps * d_full.reshape(-1, 3), e_pa, nu)
            assert okp and okm
            fd_g = (ep - em) / (2.0 * eps)
            an_g = float(np.dot(f_int[cache.free_dofs], d_f))
            errs_g.append(abs(fd_g - an_g) / max(abs(an_g), 1.0))

            fd_kv = (fp[cache.free_dofs] - fm[cache.free_dofs]) / (2.0 * eps)
            an_kv = k_ff.dot(d_f)
            errs_k.append(float(np.linalg.norm(fd_kv - an_kv) / max(np.linalg.norm(an_kv), 1.0)))

        # O(eps^2) central difference accuracy at eps=1e-6
        assert errs_g[-1] < 1e-7, f"Energy->force FD mismatch: {errs_g}"
        assert errs_k[-1] < 1e-7, f"Force->tangent FD mismatch: {errs_k}"
        assert errs_g[1] < errs_g[0]
        assert errs_k[1] < errs_k[0]


def test_frame_indifference_objectivity_and_rigid_motion() -> None:
    cache = NonlinearMeshCache.build_coupon((0.50, 0.14, 0.14), (3, 2, 2))
    e_pa, nu = 1.8e5, 0.28
    # Arbitrary proper rotation matrix Q in SO(3) via Rodrigues
    axis = np.array([0.3, -0.7, 0.5])
    axis /= np.linalg.norm(axis)
    theta = 1.15
    k_mat = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    q_rot = np.eye(3) + np.sin(theta) * k_mat + (1.0 - np.cos(theta)) * (k_mat @ k_mat)
    assert np.isclose(np.linalg.det(q_rot), 1.0, atol=1e-12)

    # Pure rigid motion from rest -> ZERO strain energy and ZERO internal force
    t_vec = np.array([0.4, -0.2, 0.9])
    u_rigid = (cache.mesh.rest_positions @ q_rot.T + t_vec[None, :]) - cache.mesh.rest_positions
    e0, f0, j0, ok0 = assemble_energy_and_internal_force(cache, u_rigid, e_pa, nu)
    assert ok0 and np.isclose(j0, 1.0, atol=1e-12)
    assert abs(e0) < 1e-12
    assert float(np.max(np.abs(f0))) < 1e-9

    # Superposed rigid rotation on nontrivial deformed state -> SAME strain energy & rotated internal forces
    u = _nontrivial_displacement(cache, seed=9, amp=0.10)
    x_def = cache.mesh.rest_positions + u
    u_rot = (x_def @ q_rot.T + t_vec[None, :]) - cache.mesh.rest_positions
    e1, f1, _, ok1 = assemble_energy_and_internal_force(cache, u, e_pa, nu)
    e2, f2, _, ok2 = assemble_energy_and_internal_force(cache, u_rot, e_pa, nu)
    assert ok1 and ok2
    assert np.isclose(e1, e2, rtol=1e-12)
    f1_rot = (f1.reshape(-1, 3) @ q_rot.T).reshape(-1)
    assert np.allclose(f2, f1_rot, rtol=1e-10, atol=1e-9)


def test_affine_uniaxial_homogeneous_stress_and_small_strain_linear_match() -> None:
    cache = NonlinearMeshCache.build_coupon((0.50, 0.15, 0.15), (3, 2, 2))
    e_pa, nu = 2.0e5, 0.30
    mu, lam = lame_parameters(e_pa, nu)

    # Exact uniaxial stretch F = diag(lam_x, 1, 1) -> analytical P_xx = mu*lam_x + (lam*log(lam_x) - mu)/lam_x
    lam_x = 1.25
    f_exact = np.diag([lam_x, 1.0, 1.0])
    u_aff = cache.mesh.rest_positions @ (f_exact - np.eye(3)).T
    f_mat, j_det, _ = compute_deformation_gradients(cache, u_aff)
    assert np.allclose(f_mat, f_exact[None, :, :], atol=1e-12)
    assert np.allclose(j_det, lam_x, atol=1e-12)

    p_xx_exact = mu * lam_x + (lam * np.log(lam_x) - mu) / lam_x
    _, f_int, _, ok = assemble_energy_and_internal_force(cache, u_aff, e_pa, nu)
    assert ok
    # Sum of x-internal forces on x == Lx end face equals P_xx * Area!
    area = 0.15 * 0.15
    f_x_end = float(np.sum(f_int.reshape(-1, 3)[cache.mesh.load_mask, 0]))
    assert np.isclose(f_x_end, p_xx_exact * area, rtol=1e-12)
    # Global force equilibrium sum(f_int) == 0
    assert np.allclose(f_int.reshape(-1, 3).sum(axis=0), 0.0, atol=1e-10)

    # Small-strain agreement with existing linear CST FEM (v0.1)
    lin_sys = assemble_fem_system(
        cache.mesh.rest_positions, cache.mesh.tetra_cells, cache.mesh.fixed_mask, e_pa, nu, 1100.0
    )
    f_tiny = build_end_traction_force(cache.mesh, peak_force_n=0.05, direction=np.array([0.0, 0.0, -1.0]))
    u_lin = solve_static_linear(lin_sys, f_tiny)
    nl_res = solve_newton_step(cache, f_tiny, e_pa, nu, u_init_m=np.zeros_like(u_lin))
    assert nl_res.converged
    rel_diff = np.linalg.norm(nl_res.u_m - u_lin) / np.linalg.norm(u_lin)
    assert rel_diff < 1e-3, f"Small-strain mismatch vs linear FEM: {rel_diff}"

    # Zero-load exact rest solution
    z_res = solve_newton_step(cache, np.zeros_like(f_tiny), e_pa, nu, u_init_m=np.zeros_like(u_lin))
    assert z_res.converged and float(np.max(np.abs(z_res.u_m))) == 0.0


def test_reaction_balance_refinement_and_adversarial_rejection() -> None:
    # Reaction balance on nonlinear bent coupon
    c_coarse = NonlinearMeshCache.build_coupon((0.60, 0.15, 0.15), (4, 2, 2))
    c_fine = NonlinearMeshCache.build_coupon((0.60, 0.15, 0.15), (8, 3, 3))
    f_peak_c = build_end_traction_force(c_coarse.mesh, peak_force_n=60.0, direction=np.array([0.0, 0.0, -1.0]))
    f_peak_f = build_end_traction_force(c_fine.mesh, peak_force_n=60.0, direction=np.array([0.0, 0.0, -1.0]))

    r_c = solve_load_path(c_coarse, f_peak_c, 2.0e5, 0.30, num_increments=6, strategy="secant")
    r_f = solve_load_path(c_fine, f_peak_f, 2.0e5, 0.30, num_increments=6, strategy="secant")
    assert r_c["converged"] and r_f["converged"]
    assert all(j > 0.0 for j in r_f["step_min_j"])
    # Reaction forces + external applied forces == 0 globally
    bal = r_f["reaction_forces_n"][-1].sum(axis=0) + f_peak_f.sum(axis=0)
    assert float(np.linalg.norm(bal)) < 1e-6

    # Finer P1 mesh softens bending locking -> larger tip deflection magnitude
    tip_c = float(np.abs(r_c["u_m"][-1, c_coarse.mesh.probe_node, 2]))
    tip_f = float(np.abs(r_f["u_m"][-1, c_fine.mesh.probe_node, 2]))
    assert tip_f > tip_c

    # Adversarial inverted initial guess is rejected and cleanly falls back to zero/valid state
    tet0 = c_coarse.mesh.tetra_cells[0]
    u_inv = np.zeros_like(c_coarse.mesh.rest_positions)
    u_inv[tet0[0]] += 3.0 * (c_coarse.mesh.rest_positions[tet0[1]] - c_coarse.mesh.rest_positions[tet0[0]])
    res_adv = solve_newton_step(c_coarse, f_peak_c * 0.2, 2.0e5, 0.30, u_init_m=u_inv, u_fallback_m=np.zeros_like(u_inv))
    assert res_adv.rejected_initial_guess is True
    assert res_adv.converged is True and res_adv.min_j > 0.0

    # Adversarial NaN initial guess rejected safely
    u_nan = np.zeros_like(u_inv)
    u_nan[c_coarse.mesh.probe_node, 0] = np.nan
    res_nan = solve_newton_step(c_coarse, f_peak_c * 0.2, 2.0e5, 0.30, u_init_m=u_nan)
    assert res_nan.rejected_initial_guess is True and res_nan.converged is True

    # Adversarial max_iter=1 exhaustion fails explicitly (does NOT silently return success)
    res_ex = solve_newton_step(c_coarse, f_peak_c, 2.0e5, 0.30, u_init_m=np.zeros_like(u_inv), max_iter=1)
    assert res_ex.converged is False and res_ex.failure_reason == "max_iter_exhausted"
