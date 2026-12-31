"""Public Gmsh/VTU interoperability on synthetic ordinary coupons."""
from __future__ import annotations

import json
from pathlib import Path

import meshio
import numpy as np
import pytest

from meshdynamics.engineering.cli import main
from meshdynamics.general_mesh_research.contract import ExplicitMeshProblem, _analyze_faces_and_dual_graph
from meshdynamics.general_mesh_research.geometry import build_tapered_coupon


def coupon_mesh():
    p, _ = build_tapered_coupon(mesh_dims=(4, 2, 2))
    coords = p.coordinates_m
    exterior, _, _ = _analyze_faces_and_dual_graph(p.tetra_cells)
    left = exterior[np.all(np.isclose(coords[exterior, 0], coords[:, 0].min()), axis=1)]
    right = exterior[np.all(np.isclose(coords[exterior, 0], coords[:, 0].max()), axis=1)]
    return p, left, right


def gmsh22(path, *, binary=False, overlap=False, wrong_type=False):
    p, left, right = coupon_mesh()
    if overlap:
        right = left.copy()
    tets = p.tetra_cells.copy()
    tets[0, [0, 1]] = tets[0, [1, 0]]  # importer explicitly normalizes signed orientation
    cells = [("triangle", left), ("triangle", right), ("tetra", tets)]
    tags = [np.full(len(left), 1), np.full(len(right), 2), np.full(len(tets), 3)]
    if wrong_type:
        cells.append(("hexahedron", np.arange(8).reshape(1, 8)))
        tags.append(np.asarray([3]))
    meshio.write(path, meshio.Mesh(p.coordinates_m * 1000, cells,
                 cell_data={"gmsh:physical": tags, "gmsh:geometrical": tags},
                 field_data={"clamp": np.array([1, 2]), "load": np.array([2, 2]), "solid": np.array([3, 3])}),
                 file_format="gmsh22", binary=binary)
    return p


def gmsh41(path):
    p, left, right = coupon_mesh()
    points = p.coordinates_m * 1000
    ne = len(left) + len(right) + len(p.tetra_cells)
    lines = ["$MeshFormat", "4.1 0 8", "$EndMeshFormat", "$PhysicalNames", "3",
             '2 1 "clamp"', '2 2 "load"', '3 3 "solid"', "$EndPhysicalNames", "$Entities",
             "0 0 2 1", "1 0 -1000 -1000 0 1000 1000 1 1 0",
             "2 1000 -1000 -1000 1000 1000 1000 1 2 0",
             "1 0 -1000 -1000 1000 1000 1000 1 3 0", "$EndEntities",
             "$Nodes", f"1 {len(points)} 1 {len(points)}", f"3 1 0 {len(points)}"]
    lines += [str(i + 1) for i in range(len(points))]
    lines += [" ".join(map(str, v)) for v in points]
    lines += ["$EndNodes", "$Elements", f"3 {ne} 1 {ne}"]
    elem_idx = 1
    for dim, tag, typ, a in [(2, 1, 2, left), (2, 2, 2, right), (3, 1, 4, p.tetra_cells)]:
        lines += [f"{dim} {tag} {typ} {len(a)}"]
        for row in a:
            lines += [f"{elem_idx} " + " ".join(str(int(v)+1) for v in row)]
            elem_idx += 1
    lines += ["$EndElements"]
    path.write_text("\n".join(lines)+"\n")
    return p


def import_args(source, out, *, group="load"):
    return ["import-msh", "--mesh", str(source), "--out", str(out), "--length-unit", "mm",
            "--clamp", "clamp", "--load", group, "--force-n", "0", "0", "-1",
            "--young-pa", "210000", "--poisson", ".3", "--load-states", "3"]


@pytest.mark.parametrize("kind", ["msh22-ascii", "msh22-binary", "msh41-ascii"])
def test_gmsh_import_si_and_total_load(kind, tmp_path, capsys):
    msh = tmp_path / "mesh.msh"
    original = gmsh41(msh) if kind == "msh41-ascii" else gmsh22(msh, binary=kind.endswith("binary"))
    out = tmp_path / "problem.npz"
    assert main(import_args(msh, out)) == 0
    payload = json.loads(capsys.readouterr().out)
    p = ExplicitMeshProblem.load_npz(out)
    assert np.allclose(p.coordinates_m, original.coordinates_m, rtol=0, atol=1e-14)
    assert np.array_equal(p.clamped_nodes, original.clamped_nodes)
    assert np.allclose(p.nodal_peak_forces_n.sum(axis=0), [0, 0, -1], rtol=0, atol=1e-14)
    assert p.load_schedule == (0., .5, 1.)
    assert payload["source_sha256"]
    assert payload["orientation_flips"] == (0 if kind == "msh41-ascii" else 1)
    assert payload["source_length_unit"] == "mm"
    old = out.read_bytes()
    assert main(import_args(msh, out)) == 2
    assert out.read_bytes() == old


@pytest.mark.parametrize("problem", ["missing_group", "overlap", "unsupported"])
def test_import_fails_closed(problem, tmp_path, capsys):
    msh = tmp_path / "mesh.msh"
    gmsh22(msh, overlap=problem == "overlap", wrong_type=problem == "unsupported")
    out = tmp_path / "problem.npz"
    assert main(import_args(msh, out, group="missing" if problem == "missing_group" else "load")) == 2
    assert not out.exists()


def test_vtu_export_requires_valid_bound_solution(tmp_path, capsys):
    msh = tmp_path / "mesh.msh"; gmsh22(msh)
    ppath = tmp_path / "p.npz"
    assert main(import_args(msh, ppath)) == 0
    run = tmp_path / "run"
    assert main(["solve", "--problem", str(ppath), "--out-dir", str(run)]) == 0
    capsys.readouterr()
    sol = run / "solution.npz"
    vtu = tmp_path / "result.vtu"
    assert main(["export-vtu", "--problem", str(ppath), "--solution", str(sol), "--out", str(vtu)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "passed"
    actual = meshio.read(vtu)
    p = ExplicitMeshProblem.load_npz(ppath)
    with np.load(sol, allow_pickle=False) as z:
        assert np.array_equal(actual.point_data["displacement_m"], z["u_m"][-1])
        assert np.array_equal(actual.point_data["reaction_force_N"], z["reaction_forces_n"][-1])
    assert np.array_equal(actual.points, p.coordinates_m)
    assert np.array_equal(actual.cells[0].data, p.tetra_cells)
    assert np.all(actual.cell_data["jacobian_J"][0] > 0)
    assert np.all(np.isfinite(actual.cell_data["von_mises_Pa"][0]))
    assert np.max(actual.cell_data["von_mises_Pa"][0]) > 0
    # Zero load step has identity deformation and zero stress.
    zero = tmp_path / "zero.vtu"
    assert main(["export-vtu", "--problem", str(ppath), "--solution", str(sol), "--state", "0", "--out", str(zero)]) == 0
    assert np.max(np.abs(meshio.read(zero).cell_data["von_mises_Pa"][0])) < 1e-8
    with np.load(sol, allow_pickle=False) as z:
        bad = {k: z[k] for k in z.files}
    bad["u_m"] = bad["u_m"].astype(np.complex128)+1j
    invalid = tmp_path / "bad.npz"; np.savez(invalid, **bad)
    target = tmp_path / "bad.vtu"
    assert main(["export-vtu", "--problem", str(ppath), "--solution", str(invalid), "--out", str(target)]) == 2
    assert not target.exists()


def test_homogeneous_deformation_cauchy_stress_formula():
    from meshdynamics.engineering.mesh_io import cell_stress_fields
    p, _, _ = coupon_mesh()
    F = np.diag([1.1, .95, .95])
    u = p.coordinates_m @ (F-np.eye(3)).T
    fields = cell_stress_fields(p, u)
    mu = p.youngs_modulus_pa / (2*(1+p.poissons_ratio))
    lam = p.youngs_modulus_pa*p.poissons_ratio/((1+p.poissons_ratio)*(1-2*p.poissons_ratio))
    J = np.linalg.det(F)
    expected = (mu*(F@F.T-np.eye(3))+lam*np.log(J)*np.eye(3))/J
    np.testing.assert_allclose(fields["cauchy_stress_Pa"].reshape(-1,3,3), np.broadcast_to(expected,(len(p.tetra_cells),3,3)),atol=1e-8,rtol=1e-10)
    np.testing.assert_allclose(fields["jacobian_J"], J, atol=1e-12)


def test_msh41_multiple_physical_memberships_not_silently_truncated(tmp_path):
    p = tmp_path / "multi.msh"
    gmsh41(p)
    text = p.read_text()
    # The clamped surface now belongs to BOTH named groups. Gmsh4.1 cell_data
    # stores only the first physical id, so using it alone would miss this conflict.
    text = text.replace("1 0 -1000 -1000 0 1000 1000 1 1 0",
                        "1 0 -1000 -1000 0 1000 1000 2 1 2 0")
    p.write_text(text)
    out = tmp_path / "out.npz"
    assert main(import_args(p, out)) == 2
    assert not out.exists()


def test_vtu_export_refuses_wrong_state_and_overwrite(tmp_path, capsys):
    msh = tmp_path / "mesh.msh"; gmsh22(msh)
    p = tmp_path / "p.npz"
    assert main(import_args(msh, p)) == 0
    run = tmp_path / "run"
    assert main(["solve", "--problem", str(p), "--out-dir", str(run)]) == 0
    sol = run / "solution.npz"; output = tmp_path / "state.vtu"
    cmd = ["export-vtu", "--problem", str(p), "--solution", str(sol), "--out", str(output)]
    assert main(cmd + ["--state", "-1"]) == 2
    assert not output.exists()
    assert main(cmd) == 0
    before = output.read_bytes()
    assert main(cmd) == 2
    assert output.read_bytes() == before
