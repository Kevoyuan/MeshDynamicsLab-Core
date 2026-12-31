"""Original benign civilian elastic specimen generators, surface traction integration, and fixtures for v0.5 G0.

Explicitly distinguishes four conforming tetrahedral topology classes:
1. structured_mapped: Tapered / nonprismatic axially graded elastic coupon (Kuhn 6-tet mapped).
2. jittered_structured: Smoothly warped/cambered/twisted coupon with bounded interior jitter
   (structured Kuhn connectivity — explicitly distinguished from genuinely unstructured).
3. conforming_stepped_structured: Non-convex ordinary stepped/offset elastic bracket/coupon
   built from a connected Cartesian voxel subset subdivided uniformly with Kuhn 6-tet
   (strictly conforming, zero hanging nodes, zero self-intersections).
4. unstructured_delaunay: Truly unstructured 3D tetrahedral connectivity generated reproducibly
   from scipy.spatial.Delaunay of a bounded convex tapered frustum with staggered boundary/interior
   points, interior centroidal relaxation, targeted sliver exudation, strict coplanar-only zero-volume
   facet cleanup, independent analytic hull volume coverage check, and post-generation quality floor.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from .contract import (
    ExplicitMeshProblem,
    MeshContractError,
    compute_signed_tet_volumes,
    extract_exterior_faces,
    validate_explicit_mesh_problem,
)

_KUHN_TETS: Tuple[Tuple[Tuple[int, int, int], ...], ...] = (
    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
)

DEFAULT_LOAD_SCHEDULE_12: Tuple[float, ...] = tuple(float(v) for v in np.linspace(0.0, 1.0, 13))

# Post-generation quality acceptance floor for well-conditioned dev benchmark specimens (M5).
DELAUNAY_DEV_MIN_RADIUS_RATIO = 0.12
DELAUNAY_DEV_MIN_DIHEDRAL_DEG = 5.0


def orient_tetrahedra_positive(coords: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Documented generator-side orientation normalization step (run BEFORE validation).

    Swaps local vertices (1, 2) on negatively signed tetrahedra so every element has strictly
    positive signed volume. Raises MeshContractError if any element has zero volume.
    """
    out = np.array(tets, dtype=np.int64, copy=True)
    vols = compute_signed_tet_volumes(coords, out)
    neg = vols < 0.0
    if np.any(neg):
        out[neg, 1], out[neg, 2] = out[neg, 2].copy(), out[neg, 1].copy()
        vols = compute_signed_tet_volumes(coords, out)
    if np.any(vols <= 0.0):
        raise MeshContractError(
            f"Generator produced non-positive tetrahedron volume after orientation: min={float(np.min(vols)):.3e}."
        )
    return out


def rotation_matrix_from_euler(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Return proper 3x3 orthogonal rotation matrix R (det(R) = +1) for Z-Y-X Euler angles in degrees."""
    ax, ay, az = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def integrate_surface_traction_total_force(
    coords: np.ndarray,
    tets: np.ndarray,
    face_selector: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    total_force_vec_n: Sequence[float],
    clamped_nodes: Optional[np.ndarray] = None,
    *,
    allow_partial_clamped_face: bool = False,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Integrate uniform dead surface traction over explicitly selected exterior triangular faces by area / 3.

    face_selector(face_vertices (F,3,3), face_centroids (F,3), unit_outward_normals (F,3)) -> bool mask (F,).
    Requires exact boolean selector dtype (no silent coercion), verifies exact total force,
    and records selected area, surface centroid, and resultant moment for independent verification.
    """
    ext_faces, _ = extract_exterior_faces(tets)
    fp = coords[ext_faces]
    cross = np.cross(fp[:, 1, :] - fp[:, 0, :], fp[:, 2, :] - fp[:, 0, :])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    if np.any(areas <= 0.0):
        raise MeshContractError("Encountered zero-area exterior triangular face.")
    normals = cross / (2.0 * areas[:, None])
    centroids = np.mean(fp, axis=1)

    sel_raw = face_selector(fp, centroids, normals)
    if not isinstance(sel_raw, np.ndarray) or sel_raw.dtype != np.bool_:
        raise MeshContractError(
            f"face_selector must return an np.ndarray with exact dtype bool, got "
            f"{type(sel_raw).__name__}({getattr(sel_raw, 'dtype', None)})."
        )
    if sel_raw.shape != (ext_faces.shape[0],):
        raise MeshContractError(f"face_selector must return bool mask of shape ({ext_faces.shape[0]},).")
    n_sel = int(np.sum(sel_raw))
    if n_sel == 0:
        raise MeshContractError("Surface traction selector matched zero exterior triangular faces.")

    sel_faces = ext_faces[sel_raw]
    sel_areas = areas[sel_raw]
    sel_centroids = centroids[sel_raw]
    total_area = float(np.sum(sel_areas))
    if total_area <= 0.0:
        raise MeshContractError("Selected surface traction patch has non-positive area.")

    if clamped_nodes is not None:
        if np.all(clamped_nodes[sel_faces]):
            raise MeshContractError("All vertices of selected traction faces are clamped.")
        if (not allow_partial_clamped_face) and np.any(clamped_nodes[sel_faces]):
            raise MeshContractError("Selected traction surface overlaps clamped Dirichlet node(s).")

    f_tot = np.asarray(total_force_vec_n, dtype=np.float64)
    if f_tot.shape != (3,) or not np.all(np.isfinite(f_tot)):
        raise MeshContractError(f"total_force_vec_n must be finite shape (3,), got {f_tot}.")

    traction_pa = f_tot / total_area
    f_nodal = np.zeros((coords.shape[0], 3), dtype=np.float64)
    face_share = (sel_areas / 3.0)[:, None] * traction_pa[None, :]
    for local_v in range(3):
        np.add.at(f_nodal, sel_faces[:, local_v], face_share)

    sum_force = f_nodal.sum(axis=0)
    force_err = float(np.linalg.norm(sum_force - f_tot))
    tol = 1.0e-12 * max(float(np.linalg.norm(f_tot)), 1.0)
    if force_err > tol:
        raise MeshContractError(f"Integrated nodal force mismatch: err={force_err:.3e} > tol={tol:.3e}.")

    surf_centroid = np.sum(sel_areas[:, None] * sel_centroids, axis=0) / total_area
    expected_moment = np.cross(surf_centroid, f_tot)
    nodal_moment = np.cross(coords, f_nodal).sum(axis=0)
    moment_err = float(np.linalg.norm(nodal_moment - expected_moment))
    mom_tol = 1.0e-11 * max(float(np.linalg.norm(expected_moment)), float(np.linalg.norm(f_tot)), 1.0)
    if moment_err > mom_tol:
        raise MeshContractError(f"Integrated nodal moment mismatch: err={moment_err:.3e} > tol={mom_tol:.3e}.")

    info: Dict[str, object] = {
        "n_selected_faces": int(n_sel),
        "selected_area_m2": total_area,
        "selected_centroid_m": [float(v) for v in surf_centroid.tolist()],
        "total_force_err_n": force_err,
        "total_moment_err_nm": moment_err,
        "traction_norm_pa": float(np.linalg.norm(traction_pa)),
    }
    return f_nodal, info


def integrate_surface_traction_fn(
    coords: np.ndarray,
    tets: np.ndarray,
    traction_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Integrate piecewise-constant surface traction t(centroid, unit_normal) over exterior triangles by area / 3."""
    ext_faces, _ = extract_exterior_faces(tets)
    fp = coords[ext_faces]
    cross = np.cross(fp[:, 1, :] - fp[:, 0, :], fp[:, 2, :] - fp[:, 0, :])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    if np.any(areas <= 0.0):
        raise MeshContractError("Encountered zero-area exterior triangular face.")
    normals = cross / (2.0 * areas[:, None])
    centroids = np.mean(fp, axis=1)
    tractions = np.asarray(traction_fn(centroids, normals), dtype=np.float64)
    if tractions.shape != (ext_faces.shape[0], 3):
        raise MeshContractError(f"traction_fn must return shape ({ext_faces.shape[0]}, 3), got {tractions.shape}.")

    f_nodal = np.zeros((coords.shape[0], 3), dtype=np.float64)
    face_share = (areas / 3.0)[:, None] * tractions
    for local_v in range(3):
        np.add.at(f_nodal, ext_faces[:, local_v], face_share)
    return f_nodal


def _validate_bijection_perm(perm: np.ndarray, n: int, name: str) -> np.ndarray:
    arr = np.asarray(perm)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise MeshContractError(f"{name} must have shape ({n},), got {arr.shape}.")
    if arr.dtype.kind not in ("i", "u") or arr.dtype == np.bool_:
        raise MeshContractError(f"{name} must have integer dtype, got dtype={arr.dtype}.")
    arr64 = arr.astype(np.int64, copy=False)
    if not np.array_equal(np.sort(arr64), np.arange(n, dtype=np.int64)):
        raise MeshContractError(f"{name} must be a valid bijection of 0..{n - 1} (no negative, duplicate, or out-of-range indices).")
    return arr64


def permute_explicit_problem(
    problem: ExplicitMeshProblem,
    node_perm: np.ndarray,
    tet_perm: Optional[np.ndarray] = None,
) -> Tuple[ExplicitMeshProblem, np.ndarray, np.ndarray]:
    """Apply arbitrary strictly validated bijection permutations to node indices and element order."""
    n_nodes = problem.coordinates_m.shape[0]
    n_tets = problem.tetra_cells.shape[0]
    np_arr = _validate_bijection_perm(node_perm, n_nodes, "node_perm")
    inv_node_perm = np.empty(n_nodes, dtype=np.int64)
    inv_node_perm[np_arr] = np.arange(n_nodes, dtype=np.int64)

    if tet_perm is None:
        tp_arr = np.arange(n_tets, dtype=np.int64)
    else:
        tp_arr = _validate_bijection_perm(tet_perm, n_tets, "tet_perm")

    new_coords = np.ascontiguousarray(problem.coordinates_m[np_arr], dtype=np.float64)
    new_clamped = np.ascontiguousarray(problem.clamped_nodes[np_arr], dtype=np.bool_)
    new_forces = np.ascontiguousarray(problem.nodal_peak_forces_n[np_arr], dtype=np.float64)
    new_tets = np.ascontiguousarray(inv_node_perm[problem.tetra_cells[tp_arr]], dtype=np.int64)

    perm_prob = ExplicitMeshProblem(
        coordinates_m=new_coords,
        tetra_cells=new_tets,
        clamped_nodes=new_clamped,
        nodal_peak_forces_n=new_forces,
        youngs_modulus_pa=problem.youngs_modulus_pa,
        poissons_ratio=problem.poissons_ratio,
        load_schedule=problem.load_schedule,
    )
    return perm_prob, np_arr, inv_node_perm


def rotate_explicit_problem(
    problem: ExplicitMeshProblem,
    rot_matrix: np.ndarray,
    translation_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> ExplicitMeshProblem:
    """Apply a proper rigid-body transformation x' = R x + t and f' = R f (det(R) = +1)."""
    r = np.asarray(rot_matrix, dtype=np.float64)
    if r.shape != (3, 3):
        raise MeshContractError(f"rot_matrix must have shape (3, 3), got {r.shape}.")
    if np.max(np.abs(r.T @ r - np.eye(3))) > 1e-12 or abs(float(np.linalg.det(r)) - 1.0) > 1e-12:
        raise MeshContractError("rot_matrix must be a proper orthogonal matrix (R^T R = I, det(R) = +1).")
    t_vec = np.asarray(translation_m, dtype=np.float64)
    if t_vec.shape != (3,):
        raise MeshContractError("translation_m must have shape (3,).")
    return ExplicitMeshProblem(
        coordinates_m=np.ascontiguousarray(problem.coordinates_m @ r.T + t_vec[None, :], dtype=np.float64),
        tetra_cells=problem.tetra_cells,
        clamped_nodes=problem.clamped_nodes,
        nodal_peak_forces_n=np.ascontiguousarray(problem.nodal_peak_forces_n @ r.T, dtype=np.float64),
        youngs_modulus_pa=problem.youngs_modulus_pa,
        poissons_ratio=problem.poissons_ratio,
        load_schedule=problem.load_schedule,
    )


def _apply_optional_rigid_and_perm(
    problem: ExplicitMeshProblem,
    euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    permute_seed: Optional[int] = None,
) -> ExplicitMeshProblem:
    out = problem
    if any(abs(a) > 0.0 for a in euler_deg) or any(abs(t) > 0.0 for t in translation_m):
        r = rotation_matrix_from_euler(*euler_deg)
        out = rotate_explicit_problem(out, r, translation_m=translation_m)
    if permute_seed is not None:
        rng = np.random.default_rng(permute_seed)
        np_perm = rng.permutation(out.coordinates_m.shape[0])
        tp_perm = rng.permutation(out.tetra_cells.shape[0])
        out, _, _ = permute_explicit_problem(out, np_perm, tp_perm)
    return out


def _build_voxel_kuhn_mesh(
    voxel_mask: np.ndarray,
    grid_coords: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide a connected boolean voxel grid (nx, ny, nz) using conforming Kuhn 6-tet."""
    nx, ny, nz = voxel_mask.shape
    if grid_coords.shape != (nx + 1, ny + 1, nz + 1, 3):
        raise MeshContractError("grid_coords shape mismatch with voxel_mask.")

    active_voxels = np.argwhere(voxel_mask)
    if active_voxels.shape[0] == 0:
        raise MeshContractError("Empty voxel_mask.")

    node_id_grid = np.full((nx + 1, ny + 1, nz + 1), -1, dtype=np.int64)
    touched_ijk = np.zeros((nx + 1, ny + 1, nz + 1), dtype=np.bool_)
    vi, vj, vk = active_voxels[:, 0], active_voxels[:, 1], active_voxels[:, 2]
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                touched_ijk[vi + di, vj + dj, vk + dk] = True

    active_ijk = np.argwhere(touched_ijk)
    n_nodes = int(active_ijk.shape[0])
    node_id_grid[active_ijk[:, 0], active_ijk[:, 1], active_ijk[:, 2]] = np.arange(n_nodes, dtype=np.int64)
    coords = grid_coords[active_ijk[:, 0], active_ijk[:, 1], active_ijk[:, 2]].astype(np.float64, copy=True)

    n_vox = int(active_voxels.shape[0])
    tets = np.empty((6 * n_vox, 4), dtype=np.int64)
    for ti, tet_offs in enumerate(_KUHN_TETS):
        for local_v, (di, dj, dk) in enumerate(tet_offs):
            tets[ti::6, local_v] = node_id_grid[vi + di, vj + dj, vk + dk]

    tets = orient_tetrahedra_positive(coords, tets)
    return coords, tets, active_ijk


def build_tapered_coupon(
    *,
    length_m: float = 1.0,
    root_yz_m: Tuple[float, float] = (0.24, 0.20),
    tip_yz_m: Tuple[float, float] = (0.14, 0.14),
    mesh_dims: Tuple[int, int, int] = (12, 5, 5),
    axial_grading: float = 1.0,
    waist_bulge: float = 0.0,
    youngs_modulus_pa: float = 2.2e5,
    poissons_ratio: float = 0.30,
    peak_force_n: float = 65.0,
    force_direction: Tuple[float, float, float] = (0.05, 0.08, -1.0),
    load_schedule: Tuple[float, ...] = DEFAULT_LOAD_SCHEDULE_12,
    euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    permute_seed: Optional[int] = None,
) -> Tuple[ExplicitMeshProblem, Dict[str, object]]:
    """Family 1 (structured_mapped): Benign tapered/nonprismatic axially graded elastic coupon."""
    nx, ny, nz = (int(mesh_dims[0]), int(mesh_dims[1]), int(mesh_dims[2]))
    ly0, lz0 = float(root_yz_m[0]), float(root_yz_m[1])
    ly1, lz1 = float(tip_yz_m[0]), float(tip_yz_m[1])

    u_lin = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    s_ax = u_lin ** float(axial_grading)
    eta = np.linspace(-0.5, 0.5, ny + 1, dtype=np.float64)
    zeta = np.linspace(-0.5, 0.5, nz + 1, dtype=np.float64)

    grid = np.empty((nx + 1, ny + 1, nz + 1, 3), dtype=np.float64)
    for i, s in enumerate(s_ax):
        x = s * float(length_m)
        profile = 1.0 + float(waist_bulge) * math.sin(math.pi * s)
        ly = (ly0 + (ly1 - ly0) * s) * profile
        lz = (lz0 + (lz1 - lz0) * s) * profile
        grid[i, :, :, 0] = x
        grid[i, :, :, 1] = ly * eta[:, None]
        grid[i, :, :, 2] = lz * zeta[None, :]

    vox = np.ones((nx, ny, nz), dtype=np.bool_)
    coords, tets, ijk = _build_voxel_kuhn_mesh(vox, grid)
    clamped = ijk[:, 0] == 0

    d_vec = np.asarray(force_direction, dtype=np.float64)
    d_vec /= float(np.linalg.norm(d_vec))
    f_tot = float(peak_force_n) * d_vec

    def _tip_selector(fp: np.ndarray, _c: np.ndarray, nrm: np.ndarray) -> np.ndarray:
        return np.all(np.abs(fp[:, :, 0] - float(length_m)) <= 1e-10, axis=1) & (nrm[:, 0] > 0.9)

    f_nodal, tr_info = integrate_surface_traction_total_force(coords, tets, _tip_selector, f_tot, clamped_nodes=clamped)

    # Independently verify expected tip area == ly1 * lz1
    expected_tip_area = ly1 * lz1
    if abs(float(tr_info["selected_area_m2"]) - expected_tip_area) > 1e-10 * expected_tip_area:
        raise MeshContractError(
            f"Tapered coupon tip area mismatch: got {tr_info['selected_area_m2']}, expected {expected_tip_area}."
        )

    prob = ExplicitMeshProblem(
        coordinates_m=coords,
        tetra_cells=tets,
        clamped_nodes=clamped,
        nodal_peak_forces_n=f_nodal,
        youngs_modulus_pa=youngs_modulus_pa,
        poissons_ratio=poissons_ratio,
        load_schedule=load_schedule,
    )
    prob = _apply_optional_rigid_and_perm(prob, euler_deg=euler_deg, translation_m=translation_m, permute_seed=permute_seed)
    q = validate_explicit_mesh_problem(prob)
    meta: Dict[str, object] = {
        "family": "tapered_nonprismatic_coupon",
        "topology_kind": "structured_mapped",
        "expected_tip_area_m2": expected_tip_area,
        "traction_info": tr_info,
        "euler_deg": list(euler_deg),
        "permuted": permute_seed is not None,
        "quality": q.to_dict(),
    }
    return prob, meta


def build_warped_jittered_coupon(
    *,
    length_m: float = 1.0,
    root_yz_m: Tuple[float, float] = (0.22, 0.20),
    tip_yz_m: Tuple[float, float] = (0.17, 0.16),
    mesh_dims: Tuple[int, int, int] = (12, 5, 5),
    camber_z_m: float = 0.045,
    twist_deg: float = 14.0,
    jitter_fraction: float = 0.15,
    jitter_seed: int = 51071,
    youngs_modulus_pa: float = 1.9e5,
    poissons_ratio: float = 0.32,
    peak_force_n: float = 75.0,
    force_direction: Tuple[float, float, float] = (0.06, -0.14, -1.0),
    load_schedule: Tuple[float, ...] = DEFAULT_LOAD_SCHEDULE_12,
    euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    permute_seed: Optional[int] = None,
) -> Tuple[ExplicitMeshProblem, Dict[str, object]]:
    """Family 2 (jittered_structured): Smoothly cambered/twisted conforming mesh with bounded interior jitter."""
    nx, ny, nz = (int(mesh_dims[0]), int(mesh_dims[1]), int(mesh_dims[2]))
    ly0, lz0 = float(root_yz_m[0]), float(root_yz_m[1])
    ly1, lz1 = float(tip_yz_m[0]), float(tip_yz_m[1])

    s_ax = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    eta = np.linspace(-0.5, 0.5, ny + 1, dtype=np.float64)
    zeta = np.linspace(-0.5, 0.5, nz + 1, dtype=np.float64)

    grid = np.empty((nx + 1, ny + 1, nz + 1, 3), dtype=np.float64)
    for i, s in enumerate(s_ax):
        x = s * float(length_m)
        ly = ly0 + (ly1 - ly0) * s
        lz = lz0 + (lz1 - lz0) * s
        ang = math.radians(float(twist_deg)) * s
        ca, sa = math.cos(ang), math.sin(ang)
        z_camber = float(camber_z_m) * (s * s)
        yy = ly * eta[:, None]
        zz = lz * zeta[None, :]
        grid[i, :, :, 0] = x
        grid[i, :, :, 1] = ca * yy - sa * zz
        grid[i, :, :, 2] = sa * yy + ca * zz + z_camber

    if jitter_fraction > 0.0 and nx >= 2 and ny >= 2 and nz >= 2:
        rng = np.random.default_rng(jitter_seed)
        dx_h = float(length_m) / nx
        dy_h = min(ly0, ly1) / ny
        dz_h = min(lz0, lz1) / nz
        amp = float(jitter_fraction)
        noise = rng.uniform(-1.0, 1.0, size=(nx - 1, ny - 1, nz - 1, 3))
        grid[1:nx, 1:ny, 1:nz, 0] += amp * dx_h * noise[:, :, :, 0]
        grid[1:nx, 1:ny, 1:nz, 1] += amp * dy_h * noise[:, :, :, 1]
        grid[1:nx, 1:ny, 1:nz, 2] += amp * dz_h * noise[:, :, :, 2]

    vox = np.ones((nx, ny, nz), dtype=np.bool_)
    coords, tets, ijk = _build_voxel_kuhn_mesh(vox, grid)
    clamped = ijk[:, 0] == 0

    d_vec = np.asarray(force_direction, dtype=np.float64)
    d_vec /= float(np.linalg.norm(d_vec))
    f_tot = float(peak_force_n) * d_vec

    def _tip_selector(fp: np.ndarray, _c: np.ndarray, nrm: np.ndarray) -> np.ndarray:
        return np.all(np.abs(fp[:, :, 0] - float(length_m)) <= 1e-10, axis=1) & (nrm[:, 0] > 0.9)

    f_nodal, tr_info = integrate_surface_traction_total_force(coords, tets, _tip_selector, f_tot, clamped_nodes=clamped)

    expected_tip_area = ly1 * lz1
    if abs(float(tr_info["selected_area_m2"]) - expected_tip_area) > 1e-10 * expected_tip_area:
        raise MeshContractError(
            f"Warped coupon tip area mismatch: got {tr_info['selected_area_m2']}, expected {expected_tip_area}."
        )

    prob = ExplicitMeshProblem(
        coordinates_m=coords,
        tetra_cells=tets,
        clamped_nodes=clamped,
        nodal_peak_forces_n=f_nodal,
        youngs_modulus_pa=youngs_modulus_pa,
        poissons_ratio=poissons_ratio,
        load_schedule=load_schedule,
    )
    prob = _apply_optional_rigid_and_perm(prob, euler_deg=euler_deg, translation_m=translation_m, permute_seed=permute_seed)
    q = validate_explicit_mesh_problem(prob)
    meta: Dict[str, object] = {
        "family": "warped_jittered_coupon",
        "topology_kind": "jittered_structured",
        "jitter_fraction": float(jitter_fraction),
        "camber_z_m": float(camber_z_m),
        "twist_deg": float(twist_deg),
        "expected_tip_area_m2": expected_tip_area,
        "traction_info": tr_info,
        "euler_deg": list(euler_deg),
        "permuted": permute_seed is not None,
        "quality": q.to_dict(),
    }
    return prob, meta


def build_stepped_offset_coupon(
    *,
    length_m: float = 1.0,
    width_y_m: float = 0.24,
    height_z_m: float = 0.24,
    mesh_dims: Tuple[int, int, int] = (14, 6, 6),
    step_x_frac: float = 0.45,
    arm_y_slice: Tuple[float, float] = (0.20, 1.0),
    arm_z_slice: Tuple[float, float] = (0.33, 1.0),
    youngs_modulus_pa: float = 2.3e5,
    poissons_ratio: float = 0.28,
    peak_force_n: float = 60.0,
    force_direction: Tuple[float, float, float] = (-0.08, 0.12, -1.0),
    load_schedule: Tuple[float, ...] = DEFAULT_LOAD_SCHEDULE_12,
    euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    permute_seed: Optional[int] = None,
) -> Tuple[ExplicitMeshProblem, Dict[str, object]]:
    """Family 3 (conforming_stepped_structured): Ordinary non-convex stepped/offset elastic bracket/coupon."""
    nx, ny, nz = (int(mesh_dims[0]), int(mesh_dims[1]), int(mesh_dims[2]))
    i_step = max(2, min(nx - 2, int(round(float(step_x_frac) * nx))))
    j0 = max(0, min(ny - 2, int(round(float(arm_y_slice[0]) * ny))))
    j1 = max(j0 + 2, min(ny, int(round(float(arm_y_slice[1]) * ny))))
    k0 = max(0, min(nz - 2, int(round(float(arm_z_slice[0]) * nz))))
    k1 = max(k0 + 2, min(nz, int(round(float(arm_z_slice[1]) * nz))))

    vox = np.zeros((nx, ny, nz), dtype=np.bool_)
    vox[:i_step, :, :] = True
    vox[i_step:, j0:j1, k0:k1] = True

    xs = np.linspace(0.0, float(length_m), nx + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * float(width_y_m), 0.5 * float(width_y_m), ny + 1, dtype=np.float64)
    zs = np.linspace(-0.5 * float(height_z_m), 0.5 * float(height_z_m), nz + 1, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid = np.stack([gx, gy, gz], axis=-1)

    coords, tets, ijk = _build_voxel_kuhn_mesh(vox, grid)
    clamped = ijk[:, 0] == 0

    d_vec = np.asarray(force_direction, dtype=np.float64)
    d_vec /= float(np.linalg.norm(d_vec))
    f_tot = float(peak_force_n) * d_vec

    def _tip_selector(fp: np.ndarray, _c: np.ndarray, nrm: np.ndarray) -> np.ndarray:
        return np.all(np.abs(fp[:, :, 0] - float(length_m)) <= 1e-10, axis=1) & (nrm[:, 0] > 0.9)

    f_nodal, tr_info = integrate_surface_traction_total_force(coords, tets, _tip_selector, f_tot, clamped_nodes=clamped)

    expected_tip_area = float((ys[j1] - ys[j0]) * (zs[k1] - zs[k0]))
    if abs(float(tr_info["selected_area_m2"]) - expected_tip_area) > 1e-10 * expected_tip_area:
        raise MeshContractError(
            f"Stepped coupon tip area mismatch: got {tr_info['selected_area_m2']}, expected {expected_tip_area}."
        )

    prob = ExplicitMeshProblem(
        coordinates_m=coords,
        tetra_cells=tets,
        clamped_nodes=clamped,
        nodal_peak_forces_n=f_nodal,
        youngs_modulus_pa=youngs_modulus_pa,
        poissons_ratio=poissons_ratio,
        load_schedule=load_schedule,
    )
    prob = _apply_optional_rigid_and_perm(prob, euler_deg=euler_deg, translation_m=translation_m, permute_seed=permute_seed)
    q = validate_explicit_mesh_problem(prob)
    meta: Dict[str, object] = {
        "family": "stepped_offset_coupon",
        "topology_kind": "conforming_stepped_structured",
        "step_voxel_cut": [i_step, j0, j1, k0, k1],
        "expected_tip_area_m2": expected_tip_area,
        "traction_info": tr_info,
        "euler_deg": list(euler_deg),
        "permuted": permute_seed is not None,
        "quality": q.to_dict(),
    }
    return prob, meta


def _coplanar_frustum_facet_mask(
    pts: np.ndarray,
    tets: np.ndarray,
    lx: float,
    ly0: float,
    lz0: float,
    ly1: float,
    lz1: float,
    plane_tol: float,
) -> np.ndarray:
    """Return bool mask (E,) True iff ALL 4 vertices of tet e lie on the EXACT SAME frustum boundary plane."""
    p = pts[tets]  # (E, 4, 3)
    x = p[:, :, 0]
    y = p[:, :, 1]
    z = p[:, :, 2]
    s = x / lx
    hy = 0.5 * (ly0 + (ly1 - ly0) * s)
    hz = 0.5 * (lz0 + (lz1 - lz0) * s)

    on_x0 = np.all(np.abs(x) <= plane_tol, axis=1)
    on_xl = np.all(np.abs(x - lx) <= plane_tol, axis=1)
    on_yp = np.all(np.abs(y - hy) <= plane_tol, axis=1)
    on_ym = np.all(np.abs(y + hy) <= plane_tol, axis=1)
    on_zp = np.all(np.abs(z - hz) <= plane_tol, axis=1)
    on_zm = np.all(np.abs(z + hz) <= plane_tol, axis=1)
    return on_x0 | on_xl | on_yp | on_ym | on_zp | on_zm


def build_unstructured_delaunay_specimen(
    *,
    length_m: float = 1.0,
    root_yz_m: Tuple[float, float] = (0.24, 0.20),
    tip_yz_m: Tuple[float, float] = (0.16, 0.15),
    h_target_m: float = 0.056,
    seed: int = 5107,
    lloyd_iters: int = 6,
    min_radius_ratio_gate: float = DELAUNAY_DEV_MIN_RADIUS_RATIO,
    min_dihedral_deg_gate: float = DELAUNAY_DEV_MIN_DIHEDRAL_DEG,
    youngs_modulus_pa: float = 2.0e5,
    poissons_ratio: float = 0.31,
    peak_force_n: float = 65.0,
    force_direction: Tuple[float, float, float] = (0.04, -0.10, -1.0),
    load_schedule: Tuple[float, ...] = DEFAULT_LOAD_SCHEDULE_12,
    euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    translation_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    permute_seed: Optional[int] = None,
) -> Tuple[ExplicitMeshProblem, Dict[str, object]]:
    """Family 4 (unstructured_delaunay): Truly unstructured 3D tetrahedral mesh from scipy.spatial.Delaunay.

    Drops ONLY strictly zero-volume simplices proven to have all 4 vertices coplanar on one of the 6
    analytic frustum facets, verifies exact analytic frustum volume coverage (zero cavities or
    missing regions), verifies all exterior faces lie on the 6 hull planes, and enforces the
    post-generation quality acceptance gate (min_radius_ratio and min_dihedral_deg).
    """
    rng = np.random.default_rng(int(seed))
    lx = float(length_m)
    ly0, lz0 = float(root_yz_m[0]), float(root_yz_m[1])
    ly1, lz1 = float(tip_yz_m[0]), float(tip_yz_m[1])
    h = float(h_target_m)
    plane_tol = 1.0e-11 * max(lx, ly0, lz0, 1.0)

    def half_yz(x: float) -> Tuple[float, float]:
        s = x / lx
        return 0.5 * (ly0 + (ly1 - ly0) * s), 0.5 * (lz0 + (lz1 - lz0) * s)

    def map_pt(u: float, v: float, w: float) -> np.ndarray:
        x = u * lx
        hy, hz = half_yz(x)
        return np.array([x, v * hy, w * hz], dtype=np.float64)

    nx = max(4, int(round(lx / h)))
    bnd_pts = []
    # Fixed corners + edges first; track face-interior boundary nodes with exact plane parameterization (u, v, w)
    # so sliver exudation can slide face-interior vertices strictly along their exact flat plane!
    face_int_meta: Dict[int, Tuple[str, float, float, float]] = {}

    for u in (0.0, 1.0):
        for v in (-1.0, 1.0):
            for w in (-1.0, 1.0):
                bnd_pts.append(map_pt(u, v, w))
    for v in (-1.0, 1.0):
        for w in (-1.0, 1.0):
            for i in range(1, nx):
                bnd_pts.append(map_pt(i / nx, v, w))
    for u in (0.0, 1.0):
        hy_u, hz_u = half_yz(u * lx)
        ny_u = max(2, int(round(2.0 * hy_u / h)))
        nz_u = max(2, int(round(2.0 * hz_u / h)))
        for w in (-1.0, 1.0):
            for j in range(1, ny_u):
                bnd_pts.append(map_pt(u, -1.0 + 2.0 * j / ny_u, w))
        for v in (-1.0, 1.0):
            for k in range(1, nz_u):
                bnd_pts.append(map_pt(u, v, -1.0 + 2.0 * k / nz_u))

    for u in (0.0, 1.0):
        hy, hz = half_yz(u * lx)
        ny_f = max(2, int(round(2.0 * hy / h)))
        nz_f = max(2, int(round(2.0 * hz / h)))
        for j in range(1, ny_f):
            for k in range(1, nz_f):
                v = -1.0 + 2.0 * (j + (0.11 if k % 2 else -0.11) + rng.uniform(-0.12, 0.12)) / ny_f
                w = -1.0 + 2.0 * (k + rng.uniform(-0.12, 0.12)) / nz_f
                if abs(v) < 0.88 and abs(w) < 0.88:
                    face_int_meta[len(bnd_pts)] = ("u", float(u), float(v), float(w))
                    bnd_pts.append(map_pt(u, v, w))
    for v in (-1.0, 1.0):
        for i in range(1, nx):
            _, hz = half_yz((i / nx) * lx)
            nz_f = max(2, int(round(2.0 * hz / h)))
            for k in range(1, nz_f):
                uu = float(np.clip((i + rng.uniform(-0.18, 0.18)) / nx, 0.4 / nx, 1.0 - 0.4 / nx))
                ww = -1.0 + 2.0 * (k + (0.15 if i % 2 else -0.15) + rng.uniform(-0.10, 0.10)) / nz_f
                if abs(ww) < 0.86:
                    face_int_meta[len(bnd_pts)] = ("v", float(uu), float(v), float(ww))
                    bnd_pts.append(map_pt(uu, v, ww))
    for w in (-1.0, 1.0):
        for i in range(1, nx):
            hy, _ = half_yz((i / nx) * lx)
            ny_f = max(2, int(round(2.0 * hy / h)))
            for j in range(1, ny_f):
                uu = float(np.clip((i + rng.uniform(-0.18, 0.18)) / nx, 0.4 / nx, 1.0 - 0.4 / nx))
                vv = -1.0 + 2.0 * (j + (0.15 if i % 2 else -0.15) + rng.uniform(-0.10, 0.10)) / ny_f
                if abs(vv) < 0.86:
                    face_int_meta[len(bnd_pts)] = ("w", float(uu), float(vv), float(w))
                    bnd_pts.append(map_pt(uu, vv, w))

    bnd = np.asarray(bnd_pts, dtype=np.float64)
    n_bnd = int(bnd.shape[0])

    cand = []
    dx = 0.90 * h
    xs_i = np.arange(0.65 * h, lx - 0.65 * h + 1e-12, dx)
    for layer, x in enumerate(xs_i):
        hy, hz = half_yz(float(x))
        ys_i = np.arange(-hy + 0.60 * h, hy - 0.60 * h + 1e-12, dx)
        zs_i = np.arange(-hz + 0.60 * h, hz - 0.60 * h + 1e-12, dx)
        sh = 0.45 * dx if (layer % 2 == 1) else 0.0
        for y in ys_i:
            for z in zs_i:
                px = float(x) + float(rng.uniform(-0.22, 0.22)) * dx
                py = float(y) + (sh if float(y) + sh < hy - 0.55 * h else -sh) * 0.5 + float(rng.uniform(-0.22, 0.22)) * dx
                pz = float(z) + (sh if float(z) + sh < hz - 0.55 * h else -sh) * 0.5 + float(rng.uniform(-0.22, 0.22)) * dx
                hy_p, hz_p = half_yz(px)
                if 0.55 * h < px < lx - 0.55 * h and abs(py) < hy_p - 0.55 * h and abs(pz) < hz_p - 0.55 * h:
                    cand.append([px, py, pz])

    if cand:
        cand_arr = np.asarray(cand, dtype=np.float64)
        tree = cKDTree(bnd)
        d_b, _ = tree.query(cand_arr, k=1)
        cand_arr = cand_arr[d_b > 0.52 * h]
        all_pts = np.vstack([bnd, cand_arr])
    else:
        all_pts = bnd.copy()

    def _delaunay_clean_proven_coplanar(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
        """Drop ONLY strictly zero-volume simplices proven coplanar on one of the 6 frustum facets."""
        tri = Delaunay(p)
        t = tri.simplices.astype(np.int64)
        v = compute_signed_tet_volumes(p, t)
        abs_v = np.abs(v)
        mean_pos = float(np.mean(abs_v[abs_v > 0.0])) if np.any(abs_v > 0.0) else 1.0

        coplanar = _coplanar_frustum_facet_mask(p, t, lx, ly0, lz0, ly1, lz1, plane_tol)
        # Drop ONLY proven coplanar boundary simplices whose physical volume is numerically zero (~roundoff)
        drop_mask = coplanar & (abs_v <= 1.0e-12 * mean_pos)
        # Explicitly verify NO non-coplanar simplex has near-zero volume (never silently delete interior slivers!)
        interior_zero = (~coplanar) & (abs_v <= 1.0e-12 * mean_pos)
        if np.any(interior_zero):
            raise MeshContractError(
                f"Delaunay produced {int(np.sum(interior_zero))} degenerate non-boundary zero-volume simplex(es)."
            )
        n_dropped = int(np.sum(drop_mask))
        if n_dropped > 0:
            t = t[~drop_mask]
        t = orient_tetrahedra_positive(p, t)
        v = compute_signed_tet_volumes(p, t)
        return t, v, n_dropped

    for _ in range(int(lloyd_iters)):
        tets, vols, _ = _delaunay_clean_proven_coplanar(all_pts)
        if all_pts.shape[0] <= n_bnd:
            break
        acc = np.zeros_like(all_pts)
        wsum = np.zeros(all_pts.shape[0], dtype=np.float64)
        cent = np.mean(all_pts[tets], axis=1)
        for a in range(4):
            np.add.at(acc, tets[:, a], vols[:, None] * cent)
            np.add.at(wsum, tets[:, a], vols)
        tgt = acc / np.maximum(wsum[:, None], 1e-30)
        new_int = 0.45 * all_pts[n_bnd:] + 0.55 * tgt[n_bnd:]
        for idx_i in range(new_int.shape[0]):
            px, py, pz = float(new_int[idx_i, 0]), float(new_int[idx_i, 1]), float(new_int[idx_i, 2])
            hy_p, hz_p = half_yz(px)
            if 0.40 * h < px < lx - 0.40 * h and abs(py) < hy_p - 0.40 * h and abs(pz) < hz_p - 0.40 * h:
                all_pts[n_bnd + idx_i] = new_int[idx_i]

    for _ in range(28):
        tets, vols, _ = _delaunay_clean_proven_coplanar(all_pts)
        p = all_pts[tets]
        e01, e02, e03 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
        e12, e13 = p[:, 2] - p[:, 1], p[:, 3] - p[:, 1]
        n3 = np.cross(e02, e01)
        n2 = np.cross(e01, e03)
        n1 = np.cross(e03, e02)
        n0 = np.cross(e12, e13)
        a3 = 0.5 * np.linalg.norm(n3, axis=1)
        a2 = 0.5 * np.linalg.norm(n2, axis=1)
        a1 = 0.5 * np.linalg.norm(n1, axis=1)
        a0 = 0.5 * np.linalg.norm(n0, axis=1)
        r_in = 3.0 * vols / np.maximum(a0 + a1 + a2 + a3, 1e-30)
        l01 = np.linalg.norm(e01, axis=1)
        l02 = np.linalg.norm(e02, axis=1)
        l03 = np.linalg.norm(e03, axis=1)
        num_vec = (
            (l03 * l03)[:, None] * np.cross(e01, e02)
            + (l02 * l02)[:, None] * np.cross(e03, e01)
            + (l01 * l01)[:, None] * np.cross(e02, e03)
        )
        r_circ = np.linalg.norm(num_vec, axis=1) / np.maximum(12.0 * vols, 1e-30)
        rr = 3.0 * r_in / np.maximum(r_circ, 1e-30)

        # Compute min dihedral per tet as well so both radius ratio and dihedral targets are satisfied
        un = [
            n0 / np.maximum(2.0 * a0[:, None], 1e-30),
            n1 / np.maximum(2.0 * a1[:, None], 1e-30),
            n2 / np.maximum(2.0 * a2[:, None], 1e-30),
            n3 / np.maximum(2.0 * a3[:, None], 1e-30),
        ]
        min_dih_e = np.full(tets.shape[0], 180.0, dtype=np.float64)
        for ii in range(4):
            for jj in range(ii + 1, 4):
                cth = np.clip(-np.einsum("ek,ek->e", un[ii], un[jj]), -1.0, 1.0)
                min_dih_e = np.minimum(min_dih_e, np.degrees(np.arccos(cth)))

        rr_target = max(0.16, min_radius_ratio_gate + 0.02)
        dih_target = max(6.5, min_dihedral_deg_gate + 1.0)
        bad_mask = (rr < rr_target) | (min_dih_e < dih_target)
        if not np.any(bad_mask):
            break

        bad_nodes = np.unique(tets[bad_mask].ravel())
        moved_any = False
        for nid in bad_nodes:
            nid_i = int(nid)
            if nid_i >= n_bnd:
                all_pts[nid_i] += rng.uniform(-0.14, 0.14, size=3) * h
                px, py, pz = float(all_pts[nid_i, 0]), float(all_pts[nid_i, 1]), float(all_pts[nid_i, 2])
                hy_p, hz_p = half_yz(px)
                all_pts[nid_i, 0] = float(np.clip(px, 0.35 * h, lx - 0.35 * h))
                all_pts[nid_i, 1] = float(np.clip(py, -(hy_p - 0.35 * h), hy_p - 0.35 * h))
                all_pts[nid_i, 2] = float(np.clip(pz, -(hz_p - 0.35 * h), hz_p - 0.35 * h))
                moved_any = True
            elif nid_i in face_int_meta:
                # Slide face-interior boundary vertex strictly tangent to its exact flat frustum plane!
                fkind, u0, v0, w0 = face_int_meta[nid_i]
                if fkind == "u":
                    v_new = float(np.clip(v0 + rng.uniform(-0.15, 0.15) * (h / max(min(ly0, ly1), 1e-6)), -0.82, 0.82))
                    w_new = float(np.clip(w0 + rng.uniform(-0.15, 0.15) * (h / max(min(lz0, lz1), 1e-6)), -0.82, 0.82))
                    face_int_meta[nid_i] = (fkind, u0, v_new, w_new)
                    all_pts[nid_i] = map_pt(u0, v_new, w_new)
                elif fkind == "v":
                    u_new = float(np.clip(u0 + rng.uniform(-0.15, 0.15) * (h / lx), 0.35 / nx, 1.0 - 0.35 / nx))
                    w_new = float(np.clip(w0 + rng.uniform(-0.15, 0.15) * (h / max(min(lz0, lz1), 1e-6)), -0.82, 0.82))
                    face_int_meta[nid_i] = (fkind, u_new, v0, w_new)
                    all_pts[nid_i] = map_pt(u_new, v0, w_new)
                else:
                    u_new = float(np.clip(u0 + rng.uniform(-0.15, 0.15) * (h / lx), 0.35 / nx, 1.0 - 0.35 / nx))
                    v_new = float(np.clip(v0 + rng.uniform(-0.15, 0.15) * (h / max(min(ly0, ly1), 1e-6)), -0.82, 0.82))
                    face_int_meta[nid_i] = (fkind, u_new, v_new, w0)
                    all_pts[nid_i] = map_pt(u_new, v_new, w0)
                moved_any = True
        if not moved_any:
            break

    tets, final_vols, n_dropped_coplanar = _delaunay_clean_proven_coplanar(all_pts)

    # Independent analytic hull volume verification for tapered rectangular frustum:
    # V(x) = integral_0^lx (ly0 + (ly1-ly0)*s) * (lz0 + (lz1-lz0)*s) dx
    exact_hull_vol = lx * (
        ly0 * lz0 + 0.5 * (ly0 * (lz1 - lz0) + lz0 * (ly1 - ly0)) + (ly1 - ly0) * (lz1 - lz0) / 3.0
    )
    mesh_vol = float(np.sum(final_vols))
    hull_vol_rel_err = abs(mesh_vol - exact_hull_vol) / exact_hull_vol
    if hull_vol_rel_err > 1.0e-10:
        raise MeshContractError(
            f"Delaunay domain coverage mismatch: mesh_vol={mesh_vol:.10e}, analytic_frustum_vol={exact_hull_vol:.10e}, "
            f"rel_err={hull_vol_rel_err:.3e}."
        )

    # Independently verify every exterior face lies on one of the 6 analytic frustum planes
    ext_f, _ = extract_exterior_faces(tets)
    fp = all_pts[ext_f]
    fx, fy, fz = fp[:, :, 0], fp[:, :, 1], fp[:, :, 2]
    fs = fx / lx
    fhy = 0.5 * (ly0 + (ly1 - ly0) * fs)
    fhz = 0.5 * (lz0 + (lz1 - lz0) * fs)
    on_any_plane = (
        np.all(np.abs(fx) <= 10.0 * plane_tol, axis=1)
        | np.all(np.abs(fx - lx) <= 10.0 * plane_tol, axis=1)
        | np.all(np.abs(fy - fhy) <= 10.0 * plane_tol, axis=1)
        | np.all(np.abs(fy + fhy) <= 10.0 * plane_tol, axis=1)
        | np.all(np.abs(fz - fhz) <= 10.0 * plane_tol, axis=1)
        | np.all(np.abs(fz + fhz) <= 10.0 * plane_tol, axis=1)
    )
    if not np.all(on_any_plane):
        raise MeshContractError(
            f"Delaunay exterior surface contains {int(np.sum(~on_any_plane))} face(s) off the analytic frustum hull."
        )

    clamped = all_pts[:, 0] <= 1.0e-10

    d_vec = np.asarray(force_direction, dtype=np.float64)
    d_vec /= float(np.linalg.norm(d_vec))
    f_tot = float(peak_force_n) * d_vec

    def _tip_selector(fp_s: np.ndarray, _c: np.ndarray, nrm: np.ndarray) -> np.ndarray:
        return np.all(np.abs(fp_s[:, :, 0] - lx) <= 1e-9, axis=1) & (nrm[:, 0] > 0.9)

    f_nodal, tr_info = integrate_surface_traction_total_force(
        all_pts, tets, _tip_selector, f_tot, clamped_nodes=clamped
    )

    expected_tip_area = ly1 * lz1
    if abs(float(tr_info["selected_area_m2"]) - expected_tip_area) > 1e-10 * expected_tip_area:
        raise MeshContractError(
            f"Delaunay frustum tip area mismatch: got {tr_info['selected_area_m2']}, expected {expected_tip_area}."
        )

    prob = ExplicitMeshProblem(
        coordinates_m=all_pts,
        tetra_cells=tets,
        clamped_nodes=clamped,
        nodal_peak_forces_n=f_nodal,
        youngs_modulus_pa=youngs_modulus_pa,
        poissons_ratio=poissons_ratio,
        load_schedule=load_schedule,
    )
    prob = _apply_optional_rigid_and_perm(prob, euler_deg=euler_deg, translation_m=translation_m, permute_seed=permute_seed)
    q = validate_explicit_mesh_problem(prob)

    # Post-generation dev-fixture quality acceptance floor (M5)
    if q.min_radius_ratio < min_radius_ratio_gate or q.min_dihedral_deg < min_dihedral_deg_gate:
        raise MeshContractError(
            f"Delaunay specimen failed post-generation quality floor: "
            f"min_radius_ratio={q.min_radius_ratio:.4f} (gate>={min_radius_ratio_gate}), "
            f"min_dihedral_deg={q.min_dihedral_deg:.2f} (gate>={min_dihedral_deg_gate})."
        )

    deg = np.bincount(prob.tetra_cells.ravel(), minlength=prob.coordinates_m.shape[0])
    meta: Dict[str, object] = {
        "family": "unstructured_delaunay_frustum",
        "topology_kind": "unstructured_delaunay",
        "h_target_m": h,
        "n_dropped_coplanar_boundary_simplices": n_dropped_coplanar,
        "exact_analytic_hull_vol_m3": exact_hull_vol,
        "hull_vol_rel_err": hull_vol_rel_err,
        "expected_tip_area_m2": expected_tip_area,
        "node_tet_degree_stats": {
            "min": int(np.min(deg)),
            "median": float(np.median(deg)),
            "max": int(np.max(deg)),
            "std": float(np.std(deg)),
        },
        "traction_info": tr_info,
        "euler_deg": list(euler_deg),
        "permuted": permute_seed is not None,
        "quality": q.to_dict(),
    }
    return prob, meta


def build_simple_shear_patch_fixture(
    *,
    size_m: Tuple[float, float, float] = (0.60, 0.30, 0.25),
    h_target_m: float = 0.12,
    shear_gamma: float = 0.20,
    youngs_modulus_pa: float = 2.0e5,
    poissons_ratio: float = 0.30,
    num_increments: int = 4,
    unstructured: bool = True,
    seed: int = 9001,
    euler_deg: Tuple[float, float, float] = (15.0, -20.0, 30.0),
    permute_seed: Optional[int] = 9002,
) -> Tuple[ExplicitMeshProblem, np.ndarray, np.ndarray]:
    """Analytic finite-strain neo-Hookean simple-shear patch test on an unstructured/rotated/permuted mesh."""
    lx, ly, lz = (float(size_m[0]), float(size_m[1]), float(size_m[2]))
    if unstructured:
        base_prob, _ = build_unstructured_delaunay_specimen(
            length_m=lx,
            root_yz_m=(ly, lz),
            tip_yz_m=(ly, lz),
            h_target_m=h_target_m,
            seed=seed,
            youngs_modulus_pa=youngs_modulus_pa,
            poissons_ratio=poissons_ratio,
            peak_force_n=1.0,
            force_direction=(0.0, 1.0, 0.0),
            load_schedule=tuple(float(v) for v in np.linspace(0.0, 1.0, num_increments + 1)),
        )
        coords = base_prob.coordinates_m.copy()
        tets = base_prob.tetra_cells.copy()
        clamped = base_prob.clamped_nodes.copy()
    else:
        base_prob, _ = build_warped_jittered_coupon(
            length_m=lx,
            root_yz_m=(ly, lz),
            tip_yz_m=(ly, lz),
            mesh_dims=(4, 2, 2),
            camber_z_m=0.0,
            twist_deg=0.0,
            jitter_fraction=0.14,
            jitter_seed=seed,
            youngs_modulus_pa=youngs_modulus_pa,
            poissons_ratio=poissons_ratio,
            peak_force_n=1.0,
            force_direction=(0.0, 1.0, 0.0),
            load_schedule=tuple(float(v) for v in np.linspace(0.0, 1.0, num_increments + 1)),
        )
        coords = base_prob.coordinates_m.copy()
        tets = base_prob.tetra_cells.copy()
        clamped = base_prob.clamped_nodes.copy()

    mu = float(youngs_modulus_pa) / (2.0 * (1.0 + float(poissons_ratio)))
    p_mat = np.array(
        [
            [0.0, mu * float(shear_gamma), 0.0],
            [mu * float(shear_gamma), 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    def _traction(_cent: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return normals @ p_mat.T

    f_nodal = integrate_surface_traction_fn(coords, tets, _traction)
    f_nodal[clamped] = 0.0

    sched = tuple(float(v) for v in np.linspace(0.0, 1.0, num_increments + 1))
    prob = ExplicitMeshProblem(
        coordinates_m=coords,
        tetra_cells=tets,
        clamped_nodes=clamped,
        nodal_peak_forces_n=f_nodal,
        youngs_modulus_pa=youngs_modulus_pa,
        poissons_ratio=poissons_ratio,
        load_schedule=sched,
    )

    n_states = len(sched)
    u_exact = np.zeros((n_states, coords.shape[0], 3), dtype=np.float64)
    total_vol = float(np.sum(compute_signed_tet_volumes(coords, tets)))
    w_exact = np.zeros(n_states, dtype=np.float64)
    for k, gk in enumerate(sched):
        u_exact[k, :, 1] = gk * float(shear_gamma) * coords[:, 0]
        w_exact[k] = 0.5 * mu * ((gk * float(shear_gamma)) ** 2) * total_vol

    if any(abs(a) > 0.0 for a in euler_deg):
        r = rotation_matrix_from_euler(*euler_deg)
        prob = rotate_explicit_problem(prob, r)
        u_exact = np.einsum("ij,knj->kni", r, u_exact)

    if permute_seed is not None:
        rng = np.random.default_rng(permute_seed)
        np_perm = rng.permutation(prob.coordinates_m.shape[0])
        tp_perm = rng.permutation(prob.tetra_cells.shape[0])
        prob, _, _ = permute_explicit_problem(prob, np_perm, tp_perm)
        u_exact = u_exact[:, np_perm, :]

    validate_explicit_mesh_problem(prob)
    return prob, u_exact, w_exact


def build_uniaxial_stretch_patch_fixture(
    *,
    size_m: Tuple[float, float, float] = (0.50, 0.25, 0.25),
    axial_strain: float = 0.15,
    youngs_modulus_pa: float = 2.2e5,
    poissons_ratio: float = 0.30,
    num_increments: int = 4,
    seed: int = 9101,
) -> Tuple[ExplicitMeshProblem, np.ndarray, float]:
    """Analytic genuinely nonlinear (J = 1 + eps != 1) uniaxial finite-strain patch test at final load g=1."""
    lx, ly, lz = (float(size_m[0]), float(size_m[1]), float(size_m[2]))
    base_prob, _ = build_warped_jittered_coupon(
        length_m=lx,
        root_yz_m=(ly, lz),
        tip_yz_m=(ly, lz),
        mesh_dims=(4, 2, 2),
        camber_z_m=0.0,
        twist_deg=0.0,
        jitter_fraction=0.14,
        jitter_seed=seed,
        youngs_modulus_pa=youngs_modulus_pa,
        poissons_ratio=poissons_ratio,
        peak_force_n=1.0,
        force_direction=(1.0, 0.0, 0.0),
        load_schedule=tuple(float(v) for v in np.linspace(0.0, 1.0, num_increments + 1)),
    )
    coords = base_prob.coordinates_m.copy()
    tets = base_prob.tetra_cells.copy()
    clamped = base_prob.clamped_nodes.copy()

    mu = float(youngs_modulus_pa) / (2.0 * (1.0 + float(poissons_ratio)))
    lam = float(youngs_modulus_pa) * float(poissons_ratio) / (
        (1.0 + float(poissons_ratio)) * (1.0 - 2.0 * float(poissons_ratio))
    )
    j = 1.0 + float(axial_strain)
    log_j = math.log(j)
    p00 = mu * j + (lam * log_j - mu) / j
    p11 = lam * log_j
    p_mat = np.diag([p00, p11, p11])

    def _traction(_cent: np.ndarray, normals: np.ndarray) -> np.ndarray:
        return normals @ p_mat.T

    f_nodal = integrate_surface_traction_fn(coords, tets, _traction)
    f_nodal[clamped] = 0.0

    prob = ExplicitMeshProblem(
        coordinates_m=coords,
        tetra_cells=tets,
        clamped_nodes=clamped,
        nodal_peak_forces_n=f_nodal,
        youngs_modulus_pa=youngs_modulus_pa,
        poissons_ratio=poissons_ratio,
        load_schedule=base_prob.load_schedule,
    )
    validate_explicit_mesh_problem(prob)

    u_final = np.zeros_like(coords)
    u_final[:, 0] = float(axial_strain) * coords[:, 0]
    total_vol = float(np.sum(compute_signed_tet_volumes(coords, tets)))
    i1 = j * j + 2.0
    w_final = (0.5 * mu * (i1 - 3.0) - mu * log_j + 0.5 * lam * (log_j * log_j)) * total_vol
    return prob, u_final, float(w_final)


def build_zero_load_fixture(
    *,
    num_increments: int = 4,
    seed: int = 9201,
) -> ExplicitMeshProblem:
    """Separately documented verification-only zero-load fixture (requires allow_zero_load=True)."""
    base_prob, _ = build_tapered_coupon(
        mesh_dims=(4, 2, 2),
        peak_force_n=10.0,
        load_schedule=tuple(float(v) for v in np.linspace(0.0, 1.0, num_increments + 1)),
        permute_seed=seed,
    )
    zero_prob = ExplicitMeshProblem(
        coordinates_m=base_prob.coordinates_m,
        tetra_cells=base_prob.tetra_cells,
        clamped_nodes=base_prob.clamped_nodes,
        nodal_peak_forces_n=np.zeros_like(base_prob.nodal_peak_forces_n),
        youngs_modulus_pa=base_prob.youngs_modulus_pa,
        poissons_ratio=base_prob.poissons_ratio,
        load_schedule=base_prob.load_schedule,
    )
    validate_explicit_mesh_problem(zero_prob, allow_zero_load=True)
    return zero_prob


def explicit_problem_from_v04_coupon(case, num_increments: int = 12) -> ExplicitMeshProblem:
    """Read-only bridge converting a v0.4 structured CouponCase into an exact ExplicitMeshProblem."""
    from ..fem import build_beam_tet_mesh
    from ..nonlinear_fem import build_end_traction_force

    mesh = build_beam_tet_mesh(case.beam_size_m, case.mesh_dims)
    f_peak = build_end_traction_force(mesh, case.peak_force_n, np.asarray(case.force_direction, dtype=np.float64))
    sched = tuple(float(v) for v in np.linspace(0.0, 1.0, int(num_increments) + 1))
    prob = ExplicitMeshProblem(
        coordinates_m=mesh.rest_positions,
        tetra_cells=mesh.tetra_cells,
        clamped_nodes=mesh.fixed_mask,
        nodal_peak_forces_n=f_peak,
        youngs_modulus_pa=case.youngs_modulus_pa,
        poissons_ratio=case.poissons_ratio,
        load_schedule=sched,
    )
    validate_explicit_mesh_problem(prob)
    return prob
