"""Standard linear small-strain isotropic tetrahedral FEM (CST) reference solver.

Uses textbook public continuum mechanics only:
- Conforming Freudenthal (Kuhn) 6-tetrahedra subdivision of structured hexahedral cells
- Constant-strain tetrahedron (CST) B matrix and isotropic Hooke's law D matrix
- Exact lumped nodal mass (row-sum of consistent mass: rho * V_e / 4 per node)
- Sparse global stiffness assembly K (scipy.sparse.csr_matrix)
- Generalized eigenvalue stability check for explicit semi-implicit (symplectic) Euler
- Optional mass-proportional viscous damping C = alpha * M
- Exact enforcement of homogeneous Dirichlet constraints on clamped DOFs at every step
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve

from .schema import (
    build_directed_edge_index,
    compute_tetra_volumes,
    extract_undirected_edges_from_tets,
)


@dataclass
class BeamMesh:
    """Structured rectangular beam discretized into conforming positive-volume tetrahedra."""

    rest_positions: np.ndarray        # (N, 3) float64 [m]
    tetra_cells: np.ndarray           # (E_tet, 4) int64
    undirected_edges: np.ndarray      # (E_u, 2) int64
    edge_index: np.ndarray            # (2, 2*E_u) int64
    fixed_mask: np.ndarray            # (N,) bool (x == 0 face)
    load_mask: np.ndarray             # (N,) bool (x == Lx face)
    load_weights: np.ndarray          # (N,) float64 summing to 1.0 on load_mask
    mesh_dims: Tuple[int, int, int]   # (nx, ny, nz)
    beam_size_m: Tuple[float, float, float]  # (Lx, Ly, Lz)
    probe_node: int
    tet_volumes_m3: np.ndarray        # (E_tet,) float64


@dataclass
class AssembledFEM:
    """Assembled global sparse stiffness and lumped mass for a linear elastic mesh."""

    stiffness_k: sparse.csr_matrix    # (3N, 3N) [N/m]
    node_mass_kg: np.ndarray          # (N,) [kg]
    dof_mass_kg: np.ndarray           # (3N,) [kg]
    free_dofs: np.ndarray             # (n_free,) int64
    fixed_dofs: np.ndarray            # (n_fixed,) int64
    max_eigenfreq_hz: float
    omega_max_rad_s: float
    dt_crit_s: float
    damping_alpha_s_inv: float


# Six Kuhn/Freudenthal tetrahedra sharing main cell diagonal (0,0,0) -> (1,1,1)
_KUHN_TETS = (
    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
)


def build_beam_tet_mesh(
    beam_size_m: Tuple[float, float, float],
    mesh_dims: Tuple[int, int, int],
) -> BeamMesh:
    """Generate a conforming tetrahedral mesh of a rectangular beam [0,Lx]x[-Ly/2,Ly/2]x[-Lz/2,Lz/2]."""
    lx, ly, lz = (float(beam_size_m[0]), float(beam_size_m[1]), float(beam_size_m[2]))
    nx, ny, nz = (int(mesh_dims[0]), int(mesh_dims[1]), int(mesh_dims[2]))
    if lx <= 0.0 or ly <= 0.0 or lz <= 0.0:
        raise ValueError(f"Beam dimensions must be strictly positive, got {beam_size_m}.")
    if nx < 1 or ny < 1 or nz < 1:
        raise ValueError(f"Mesh subdivisions must be >= 1, got {mesh_dims}.")

    xs = np.linspace(0.0, lx, nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1, dtype=np.float64)
    zs = np.linspace(-0.5 * lz, 0.5 * lz, nz + 1, dtype=np.float64)

    def node_id(i: int, j: int, k: int) -> int:
        return i * (ny + 1) * (nz + 1) + j * (nz + 1) + k

    positions = np.empty(((nx + 1) * (ny + 1) * (nz + 1), 3), dtype=np.float64)
    fixed_mask = np.zeros(positions.shape[0], dtype=np.bool_)
    load_mask = np.zeros(positions.shape[0], dtype=np.bool_)
    load_weights = np.zeros(positions.shape[0], dtype=np.float64)

    for i in range(nx + 1):
        for j in range(ny + 1):
            for k in range(nz + 1):
                nid = node_id(i, j, k)
                positions[nid, 0] = xs[i]
                positions[nid, 1] = ys[j]
                positions[nid, 2] = zs[k]
                if i == 0:
                    fixed_mask[nid] = True
                if i == nx:
                    load_mask[nid] = True
                    # Tributary area weight for uniform traction on rectangular end face
                    wy = 0.5 if (j == 0 or j == ny) else 1.0
                    wz = 0.5 if (k == 0 or k == nz) else 1.0
                    load_weights[nid] = wy * wz

    load_weights /= float(load_weights.sum())

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for tet_offsets in _KUHN_TETS:
                    nids = [node_id(i + di, j + dj, k + dk) for di, dj, dk in tet_offsets]
                    tets.append(nids)

    tetra_cells = np.asarray(tets, dtype=np.int64)
    vols = compute_tetra_volumes(positions, tetra_cells)
    # Orient any negatively signed tetrahedra consistently to positive volume
    neg = vols < 0.0
    if np.any(neg):
        tetra_cells[neg, 1], tetra_cells[neg, 2] = (
            tetra_cells[neg, 2].copy(),
            tetra_cells[neg, 1].copy(),
        )
        vols = compute_tetra_volumes(positions, tetra_cells)

    if np.any(vols <= 0.0):
        raise RuntimeError(f"Degenerate tetrahedron generated: min volume={float(vols.min()):.3e}.")

    undir = extract_undirected_edges_from_tets(tetra_cells)
    eidx = build_directed_edge_index(undir)

    # Probe node: loaded end face node closest to tip centerline (Lx, 0, 0)
    load_indices = np.flatnonzero(load_mask)
    target = np.array([lx, 0.0, 0.0], dtype=np.float64)
    dists = np.linalg.norm(positions[load_indices] - target[None, :], axis=1)
    probe_node = int(load_indices[int(np.argmin(dists))])

    return BeamMesh(
        rest_positions=positions,
        tetra_cells=tetra_cells,
        undirected_edges=undir,
        edge_index=eidx,
        fixed_mask=fixed_mask,
        load_mask=load_mask,
        load_weights=load_weights,
        mesh_dims=(nx, ny, nz),
        beam_size_m=(lx, ly, lz),
        probe_node=probe_node,
        tet_volumes_m3=vols,
    )


def isotropic_elasticity_matrix(youngs_modulus_pa: float, poissons_ratio: float) -> np.ndarray:
    """Return 6x6 isotropic linear elastic constitutive matrix D (engineering shear Voigt order)."""
    e = float(youngs_modulus_pa)
    nu = float(poissons_ratio)
    if e <= 0.0:
        raise ValueError("youngs_modulus_pa must be > 0.")
    if not (-0.5 < nu < 0.5):
        raise ValueError("poissons_ratio must be in (-0.5, 0.5).")
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = e / (2.0 * (1.0 + nu))
    d = np.zeros((6, 6), dtype=np.float64)
    d[:3, :3] = lam
    d[0, 0] = lam + 2.0 * mu
    d[1, 1] = lam + 2.0 * mu
    d[2, 2] = lam + 2.0 * mu
    d[3, 3] = mu
    d[4, 4] = mu
    d[5, 5] = mu
    return d


def cst_element_b_matrix(coords: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute constant-strain tetrahedron (CST) 6x12 B matrix and positive element volume.

    Voigt strain ordering: [eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_xz].
    """
    if coords.shape != (4, 3):
        raise ValueError(f"Expected coords shape (4, 3), got {coords.shape}.")
    m = np.ones((4, 4), dtype=np.float64)
    m[:, 1:] = coords
    det_m = float(np.linalg.det(m))
    vol = det_m / 6.0
    if vol <= 0.0:
        raise ValueError(f"Tetrahedron volume must be positive, got {vol:.3e}.")
    inv_m = np.linalg.inv(m)
    # Column a of inv_m contains [a_a, b_a, c_a, d_a]^T = shape function coefficients
    b_mat = np.zeros((6, 12), dtype=np.float64)
    for a in range(4):
        bx = inv_m[1, a]
        cy = inv_m[2, a]
        dz = inv_m[3, a]
        col = 3 * a
        b_mat[0, col + 0] = bx
        b_mat[1, col + 1] = cy
        b_mat[2, col + 2] = dz
        b_mat[3, col + 0] = cy
        b_mat[3, col + 1] = bx
        b_mat[4, col + 1] = dz
        b_mat[4, col + 2] = cy
        b_mat[5, col + 0] = dz
        b_mat[5, col + 2] = bx
    return b_mat, vol


def assemble_fem_system(
    rest_positions: np.ndarray,
    tetra_cells: np.ndarray,
    fixed_mask: np.ndarray,
    youngs_modulus_pa: float,
    poissons_ratio: float,
    density_kg_m3: float,
    damping_alpha_s_inv: float = 0.0,
) -> AssembledFEM:
    """Assemble sparse global stiffness K, lumped nodal mass M, and stability eigenfrequency bound."""
    if density_kg_m3 <= 0.0:
        raise ValueError("density_kg_m3 must be > 0.")
    if damping_alpha_s_inv < 0.0:
        raise ValueError("damping_alpha_s_inv must be >= 0.")

    n_nodes = int(rest_positions.shape[0])
    n_tets = int(tetra_cells.shape[0])
    d_mat = isotropic_elasticity_matrix(youngs_modulus_pa, poissons_ratio)

    node_mass = np.zeros(n_nodes, dtype=np.float64)
    rows = np.empty(n_tets * 144, dtype=np.int64)
    cols = np.empty(n_tets * 144, dtype=np.int64)
    vals = np.empty(n_tets * 144, dtype=np.float64)

    offset = 0
    for e in range(n_tets):
        nids = tetra_cells[e]
        coords = rest_positions[nids]
        b_mat, vol = cst_element_b_matrix(coords)
        k_e = vol * (b_mat.T @ d_mat @ b_mat)
        # Symmetrize floating-point roundoff exactly
        k_e = 0.5 * (k_e + k_e.T)

        elem_mass_share = 0.25 * float(density_kg_m3) * vol
        node_mass[nids] += elem_mass_share

        dof_idx = np.empty(12, dtype=np.int64)
        for a in range(4):
            base = 3 * int(nids[a])
            dof_idx[3 * a + 0] = base
            dof_idx[3 * a + 1] = base + 1
            dof_idx[3 * a + 2] = base + 2

        rr, cc = np.meshgrid(dof_idx, dof_idx, indexing="ij")
        rows[offset : offset + 144] = rr.ravel()
        cols[offset : offset + 144] = cc.ravel()
        vals[offset : offset + 144] = k_e.ravel()
        offset += 144

    n_dofs = 3 * n_nodes
    k_global = sparse.coo_matrix((vals, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    k_global = 0.5 * (k_global + k_global.T).tocsr()

    if np.any(node_mass <= 0.0):
        raise RuntimeError("Encountered non-positive lumped nodal mass.")

    dof_mass = np.repeat(node_mass, 3)
    fixed_dof_mask = np.repeat(fixed_mask.astype(np.bool_), 3)
    fixed_dofs = np.flatnonzero(fixed_dof_mask)
    free_dofs = np.flatnonzero(~fixed_dof_mask)

    if free_dofs.size == 0:
        raise ValueError("All DOFs are constrained; cannot compute dynamics.")

    omega_max = _compute_max_omega(k_global, dof_mass, free_dofs)
    max_freq_hz = omega_max / (2.0 * math.pi)
    dt_crit = 2.0 / omega_max

    return AssembledFEM(
        stiffness_k=k_global,
        node_mass_kg=node_mass,
        dof_mass_kg=dof_mass,
        free_dofs=free_dofs,
        fixed_dofs=fixed_dofs,
        max_eigenfreq_hz=max_freq_hz,
        omega_max_rad_s=omega_max,
        dt_crit_s=dt_crit,
        damping_alpha_s_inv=float(damping_alpha_s_inv),
    )


def _compute_max_omega(
    k_global: sparse.csr_matrix,
    dof_mass: np.ndarray,
    free_dofs: np.ndarray,
) -> float:
    """Compute max natural angular frequency sqrt(lambda_max(M_ff^-1 K_ff))."""
    k_ff = k_global[free_dofs, :][:, free_dofs].tocsr()
    inv_sqrt_m = 1.0 / np.sqrt(dof_mass[free_dofs])
    d_mat = sparse.diags(inv_sqrt_m, format="csr")
    a_ff = (d_mat @ k_ff @ d_mat).tocsr()
    a_ff = 0.5 * (a_ff + a_ff.T).tocsr()

    if free_dofs.size <= 120:
        lam_max = float(np.linalg.eigvalsh(a_ff.toarray())[-1])
    else:
        try:
            vals = eigsh(a_ff, k=1, which="LA", tol=1e-6, maxiter=500, return_eigenvectors=False)
            lam_max = float(vals[0])
        except Exception:
            # Conservative Gershgorin upper bound fallback
            lam_max = float(np.max(np.abs(a_ff).sum(axis=1)))

    if not math.isfinite(lam_max) or lam_max <= 0.0:
        raise RuntimeError(f"Invalid maximum generalized eigenvalue: {lam_max}.")
    return math.sqrt(lam_max)


def solve_static_linear(
    system: AssembledFEM,
    external_forces_n: np.ndarray,
) -> np.ndarray:
    """Solve K_ff u_f = f_f for small-strain static equilibrium with zero clamped DOFs."""
    n_nodes = system.node_mass_kg.shape[0]
    if external_forces_n.shape != (n_nodes, 3):
        raise ValueError(f"Expected external_forces_n shape ({n_nodes}, 3), got {external_forces_n.shape}.")
    f_vec = external_forces_n.reshape(-1)
    k_ff = system.stiffness_k[system.free_dofs, :][:, system.free_dofs].tocsr()
    u_vec = np.zeros_like(f_vec, dtype=np.float64)
    u_vec[system.free_dofs] = spsolve(k_ff, f_vec[system.free_dofs])
    return u_vec.reshape(n_nodes, 3)


def make_smooth_pulse_forces(
    mesh: BeamMesh,
    num_steps: int,
    dt_s: float,
    peak_force_n: float,
    direction: np.ndarray,
    pulse_duration_s: float,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Build smooth C^1 raised-sine force schedule on the beam free end face."""
    dir_vec = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(dir_vec))
    if norm <= 0.0:
        raise ValueError("Force direction must be non-zero.")
    dir_unit = dir_vec / norm

    times = np.arange(num_steps, dtype=np.float64) * float(dt_s)
    profile = np.zeros(num_steps, dtype=np.float64)
    if pulse_duration_s > 0.0:
        active = times <= float(pulse_duration_s)
        profile[active] = np.sin(math.pi * times[active] / float(pulse_duration_s)) ** 2

    # forces[t, node, c] = peak_force_n * profile[t] * load_weights[node] * dir_unit[c]
    forces = (
        float(peak_force_n)
        * profile[:, None, None]
        * mesh.load_weights[None, :, None]
        * dir_unit[None, None, :]
    )
    meta: Dict[str, object] = {
        "load_type": "smooth_sin2_end_traction_pulse",
        "peak_force_n": float(peak_force_n),
        "direction": [float(v) for v in dir_unit],
        "pulse_duration_s": float(pulse_duration_s),
    }
    return forces, meta


def simulate_semi_implicit(
    system: AssembledFEM,
    external_forces_n: np.ndarray,
    dt_s: float,
    cfl_safety_factor: float = 0.45,
    initial_displacement_m: Optional[np.ndarray] = None,
    initial_velocity_m_s: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run explicit semi-implicit (symplectic) Euler time integration.

    At step t:
        a_t = M^-1 (f_ext_t - K u_t - alpha * M * v_t)    (zero on fixed DOFs)
        v_{t+1} = v_t + dt * a_t                           (zero on fixed DOFs)
        u_{t+1} = u_t + dt * v_{t+1}                       (zero on fixed DOFs)

    Returns (times_s, displacement_m, velocity_m_s, acceleration_m_s2).
    """
    if dt_s <= 0.0:
        raise ValueError("dt_s must be > 0.")
    ratio = float(dt_s) / system.dt_crit_s
    if ratio >= float(cfl_safety_factor):
        raise ValueError(
            f"Unstable or overly aggressive time step: dt={dt_s:.3e} s, "
            f"dt_crit={system.dt_crit_s:.3e} s, ratio={ratio:.3f} >= safety={cfl_safety_factor:.3f}."
        )

    num_steps, n_nodes, three = external_forces_n.shape
    if three != 3 or n_nodes != system.node_mass_kg.shape[0]:
        raise ValueError("external_forces_n shape does not match assembled FEM system.")

    disp = np.zeros((num_steps, n_nodes, 3), dtype=np.float64)
    vel = np.zeros((num_steps, n_nodes, 3), dtype=np.float64)
    acc = np.zeros((num_steps, n_nodes, 3), dtype=np.float64)
    times = np.arange(num_steps, dtype=np.float64) * float(dt_s)

    u = np.zeros(3 * n_nodes, dtype=np.float64)
    v = np.zeros(3 * n_nodes, dtype=np.float64)
    if initial_displacement_m is not None:
        u = initial_displacement_m.reshape(-1).astype(np.float64, copy=True)
    if initial_velocity_m_s is not None:
        v = initial_velocity_m_s.reshape(-1).astype(np.float64, copy=True)
    u[system.fixed_dofs] = 0.0
    v[system.fixed_dofs] = 0.0

    k_mat = system.stiffness_k
    inv_m = 1.0 / system.dof_mass_kg
    alpha = system.damping_alpha_s_inv
    free = system.free_dofs
    fixed = system.fixed_dofs

    for t in range(num_steps):
        f_ext = external_forces_n[t].reshape(-1)
        f_int = k_mat.dot(u)
        a = np.zeros_like(u)
        a[free] = (f_ext[free] - f_int[free]) * inv_m[free] - alpha * v[free]
        a[fixed] = 0.0

        disp[t] = u.reshape(n_nodes, 3)
        vel[t] = v.reshape(n_nodes, 3)
        acc[t] = a.reshape(n_nodes, 3)

        if t + 1 < num_steps:
            v[free] = v[free] + float(dt_s) * a[free]
            v[fixed] = 0.0
            u[free] = u[free] + float(dt_s) * v[free]
            u[fixed] = 0.0

    if not (np.all(np.isfinite(disp)) and np.all(np.isfinite(vel)) and np.all(np.isfinite(acc))):
        raise RuntimeError("FEM simulation produced non-finite state values.")

    return times, disp, vel, acc


def mechanical_energy(system: AssembledFEM, u_m: np.ndarray, v_m_s: np.ndarray) -> float:
    """Total mechanical energy 0.5 * v^T M v + 0.5 * u^T K u [J] for conservation checks."""
    uv = u_m.reshape(-1)
    vv = v_m_s.reshape(-1)
    kinetic = 0.5 * float(np.dot(vv, system.dof_mass_kg * vv))
    potential = 0.5 * float(np.dot(uv, system.stiffness_k.dot(uv)))
    return kinetic + potential
