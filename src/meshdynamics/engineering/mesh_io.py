"""Small opt-in Gmsh/VTU bridge for the verified static tetrahedral engineering contract.

Gmsh physical surfaces identify whole-node clamping and a uniform dead traction with
an explicit total force vector. No automatic units, materials, contacts or loads are inferred.
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from ..general_mesh_research.contract import (
    ExplicitMeshProblem, MeshContractError, SolverOutput,
    compute_signed_tet_volumes, sha256_file,
)
from .api import DEFAULT_GEOMETRY, _strict_preflight, geometry_preflight_mode, verify_solution

LENGTH_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def _meshio():
    try:
        import meshio
        return meshio
    except ImportError as exc:
        raise ValueError('Install the optional mesh I/O extra: pip install "meshdynamics[io]"') from exc


def _exterior_face_keys(tets):
    faces = np.vstack([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]],
                       tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    keys, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    return {tuple(row) for row in keys[counts == 1]}


def read_gmsh_problem(
    path: Path, *, length_unit: str, clamp: str, load: str, force_n: Sequence[float],
    young_pa: float, poisson: float, load_states: int = 13, geometry: str = DEFAULT_GEOMETRY,
) -> Tuple[ExplicitMeshProblem, Dict]:
    """Read Gmsh P1 tetrahedra and named physical triangle surfaces without guessing units."""
    if length_unit not in LENGTH_UNITS:
        raise ValueError("length_unit must be m, cm or mm")
    if clamp == load or not clamp or not load:
        raise ValueError("clamp and load must be distinct named physical surfaces")
    if not isinstance(load_states, int) or isinstance(load_states, bool) or not 2 <= load_states <= 1000:
        raise ValueError("load_states must be an integer in [2,1000]")
    force = np.asarray(force_n)
    if force.shape != (3,) or force.dtype.kind not in "fiu":
        raise ValueError("force_n must be a real three-vector")
    force = force.astype(np.float64)
    if not np.all(np.isfinite(force)) or not np.any(force):
        raise ValueError("force_n must be finite and nonzero")
    path = Path(path)
    if path.suffix.lower() != ".msh":
        raise ValueError("Gmsh input must have .msh suffix")
    with path.open("rb") as f:
        if f.readline().strip() != b"$MeshFormat":
            raise ValueError("expected native Gmsh mesh format header")
        header = f.readline().split()
    if len(header) != 3 or header[0] not in (b"2.2", b"4.1") or header[1] not in (b"0", b"1"):
        raise ValueError("supported Gmsh MSH versions are 2.2 and 4.1")
    version = header[0].decode("ascii")
    try:
        mesh = _meshio().read(path, file_format="gmsh")
    except SystemExit as exc:
        raise ValueError("Gmsh reader rejected the input") from exc
    points = np.asarray(mesh.points)
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind != "f" or not np.all(np.isfinite(points)):
        raise ValueError("mesh points must be finite three-dimensional real coordinates")
    coords = np.ascontiguousarray(points, dtype=np.float64) * LENGTH_UNITS[length_unit]
    if not np.all(np.isfinite(coords)):
        raise ValueError("coordinates overflowed after SI conversion")
    groups = {}
    for name in (clamp, load):
        data = np.asarray(mesh.field_data.get(name, []))
        if data.shape != (2,) or data.dtype.kind not in "iu" or int(data[1]) != 2 or int(data[0]) <= 0:
            raise ValueError(f"missing named 2D physical surface: {name}")
        groups[name] = int(data[0])
    if groups[clamp] == groups[load]:
        raise ValueError("clamp and load refer to the same physical tag")
    physical = mesh.cell_data.get("gmsh:physical")
    if version == "2.2" and (physical is None or len(physical) != len(mesh.cells)):
        raise ValueError("missing Gmsh physical tags")
    # MSH 4.1 may assign multiple physical groups per entity. meshio cell_data retains
    # only its first tag; named cell_sets retain every named group. Use those, never
    # silently fall back to the first tag.
    if version == "4.1" and any(name not in mesh.cell_sets or len(mesh.cell_sets[name]) != len(mesh.cells)
                              for name in (clamp, load)):
        raise ValueError("MSH 4.1 physical cell-set membership is missing")
    tet_blocks = []
    selected = {clamp: [], load: []}
    sizes = {"vertex": 1, "line": 2, "triangle": 3, "tetra": 4}
    for i, block in enumerate(mesh.cells):
        typ, cells = block.type, np.asarray(block.data)
        if typ not in sizes:
            raise ValueError(f"unsupported element type: {typ}; use first-order tetrahedra/triangles")
        if cells.ndim != 2 or cells.shape[1] != sizes[typ] or cells.dtype.kind not in "iu":
            raise ValueError(f"invalid {typ} connectivity")
        if cells.size and (np.min(cells) < 0 or np.max(cells) >= len(coords)):
            raise ValueError(f"invalid {typ} node index")
        cells = cells.astype(np.int64)
        if typ == "tetra":
            tet_blocks.append(cells)
        if typ != "triangle":
            continue
        for name, tag in groups.items():
            if version == "4.1":
                ids = np.asarray(mesh.cell_sets[name][i])
                if ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids.size and
                        (np.min(ids) < 0 or np.max(ids) >= len(cells))):
                    raise ValueError(f"invalid physical cell-set membership: {name}")
                chosen = cells[ids]
            else:
                tags = np.asarray(physical[i])
                if tags.shape != (len(cells),) or tags.dtype.kind not in "iu":
                    raise ValueError("invalid physical tags for triangle block")
                chosen = cells[tags == tag]
            if chosen.size:
                selected[name].append(chosen)
    if not tet_blocks or not all(selected.values()):
        raise ValueError("mesh must contain tetrahedra and nonempty clamp/load surfaces")
    tets = np.concatenate(tet_blocks)
    if not len(tets):
        raise ValueError("no tetrahedral elements")
    volumes = compute_signed_tet_volumes(coords, tets)
    if not np.all(np.isfinite(volumes)) or np.any(volumes == 0):
        raise ValueError("zero/nonfinite tetrahedron volume")
    negative = volumes < 0
    flips = int(np.sum(negative))
    # Gmsh export orientation may vary; perform explicit conversion and report it.
    tets[negative, :2] = tets[negative, :2][:, ::-1]
    exterior = _exterior_face_keys(tets)
    faces = {}
    seen = set()
    for name, blocks in selected.items():
        a = np.concatenate(blocks)
        keys = [tuple(row) for row in np.sort(a, axis=1)]
        if len(set(keys)) != len(keys) or seen.intersection(keys) or not set(keys).issubset(exterior):
            raise ValueError(f"surface {name} has duplicated/overlapping/non-exterior triangles")
        seen.update(keys)
        faces[name] = a
    clamp_nodes = np.unique(faces[clamp])
    load_nodes = np.unique(faces[load])
    if np.intersect1d(clamp_nodes, load_nodes).size:
        raise ValueError("loaded and clamped nodes overlap")
    mask = np.zeros(len(coords), dtype=np.bool_)
    mask[clamp_nodes] = True
    tri = coords[faces[load]]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * .5
    total_area = float(np.sum(area))
    if not np.all(np.isfinite(area)) or np.any(area <= 0) or not math.isfinite(total_area) or total_area <= 0:
        raise ValueError("invalid loaded surface area")
    weights = np.zeros(len(coords), dtype=np.float64)
    np.add.at(weights, faces[load].ravel(), np.repeat(area / (3.0 * total_area), 3))
    forces = weights[:, None] * force
    if not np.allclose(forces.sum(axis=0), force, rtol=1e-12, atol=1e-14):
        raise ValueError("integrated force mismatch")
    problem = ExplicitMeshProblem(coords, tets, mask, forces, young_pa, poisson,
                                  tuple(np.linspace(0.0, 1.0, load_states)))
    _strict_preflight(problem, geometry=geometry)
    return problem, {
        "geometry_preflight_mode": geometry_preflight_mode(problem, geometry),
        "msh_version": version, "source_length_unit": length_unit,
        "orientation_flips": flips, "clamp_surface": clamp, "load_surface": load,
        "clamped_nodes": int(mask.sum()), "load_face_count": len(area),
        "load_surface_area_m2": total_area, "applied_total_force_N": forces.sum(axis=0).tolist(),
        "load_model": "uniform_reference_surface_dead_traction",
    }


def cell_stress_fields(problem: ExplicitMeshProblem, u: np.ndarray) -> Dict[str, np.ndarray]:
    """Element-wise Cauchy stress and invariants at a verified P1 displacement state."""
    if not isinstance(u, np.ndarray) or u.dtype != np.float64 or u.shape != problem.coordinates_m.shape or not np.all(np.isfinite(u)):
        raise ValueError("displacement must be a finite float64 node vector")
    X = problem.coordinates_m[problem.tetra_cells]
    x = X + u[problem.tetra_cells]
    Dm = np.transpose(X[:, 1:] - X[:, :1], (0, 2, 1))
    Ds = np.transpose(x[:, 1:] - x[:, :1], (0, 2, 1))
    F = Ds @ np.linalg.inv(Dm)
    J = np.linalg.det(F)
    if not np.all(np.isfinite(J)) or np.any(J <= 0.0):
        raise ValueError("invalid deformation Jacobian during stress evaluation")
    mu = problem.youngs_modulus_pa / (2 * (1 + problem.poissons_ratio))
    lam = problem.youngs_modulus_pa * problem.poissons_ratio / (
        (1 + problem.poissons_ratio) * (1 - 2 * problem.poissons_ratio))
    B = F @ np.transpose(F, (0, 2, 1))
    eye = np.eye(3)
    logJ = np.log(J)
    sigma = (mu * (B-eye) + (lam * logJ)[:, None, None] * eye) / J[:, None, None]
    dev = sigma - (np.trace(sigma, axis1=1, axis2=2)/3.0)[:, None, None]*eye
    vm = np.sqrt(1.5*np.sum(dev*dev, axis=(1, 2)))
    W = .5*mu*(np.trace(B, axis1=1, axis2=2)-3) - mu*logJ + .5*lam*logJ**2
    fields = {"cauchy_stress_Pa": sigma.reshape(-1, 9), "von_mises_Pa": vm,
              "jacobian_J": J, "strain_energy_density_J_per_m3": W}
    if not all(np.all(np.isfinite(v)) for v in fields.values()):
        raise ValueError("nonfinite derived cell fields")
    return fields


def write_vtu(path: Path, problem: ExplicitMeshProblem, output: SolverOutput, *, state: int, geometry: str = DEFAULT_GEOMETRY) -> str:
    """Write independently verified state on reference coordinates; Warp By Vector in ParaView."""
    path = Path(path)
    if path.suffix.lower() != ".vtu":
        raise ValueError("VTU output must end in .vtu")
    if path.exists():
        raise FileExistsError("refusing to overwrite existing VTU")
    if not isinstance(state, int) or isinstance(state, bool) or not 0 <= state < len(problem.load_schedule):
        raise ValueError("state index outside load schedule")
    check = verify_solution(problem, output, geometry=geometry)
    if not check.passed:
        raise ValueError(f"independent_solution_check_failed: {check.reasons}")
    meshio = _meshio()
    u = output.u_m[state]
    fields = cell_stress_fields(problem, u)
    mesh = meshio.Mesh(problem.coordinates_m.copy(), [("tetra", problem.tetra_cells.copy())],
        point_data={"displacement_m": u, "reaction_force_N": output.reaction_forces_n[state],
                    "applied_nodal_force_N": problem.load_schedule[state]*problem.nodal_peak_forces_n,
                    "clamped_node": problem.clamped_nodes.astype(np.uint8),
                    "load_multiplier": np.full(len(problem.coordinates_m), problem.load_schedule[state])},
        cell_data={key: [value] for key, value in fields.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "state.vtu"
        meshio.write(staged, mesh, file_format="vtu")
        digest = sha256_file(staged)
        os.link(staged, path)
    return digest
