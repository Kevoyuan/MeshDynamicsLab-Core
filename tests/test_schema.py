"""Unit tests for M0 config and versioned case schema validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from meshdynamics.config import load_config
from meshdynamics.schema import (
    SCHEMA_VERSION,
    SI_UNITS,
    CaseData,
    SchemaValidationError,
    build_directed_edge_index,
    extract_undirected_edges_from_tets,
)


def _make_single_tet_case(case_id: str = "unit_tet_0001") -> CaseData:
    rest = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
        ],
        dtype=np.float64,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    undir = extract_undirected_edges_from_tets(tets)
    eidx = build_directed_edge_index(undir)
    t = np.linspace(0.0, 0.004, 5)
    zeros = np.zeros((5, 4, 3), dtype=np.float64)
    return CaseData(
        case_id=case_id,
        split="train",
        seed=1,
        rest_positions=rest,
        tetra_cells=tets,
        undirected_edges=undir,
        edge_index=eidx,
        fixed_mask=np.array([True, False, False, False]),
        load_mask=np.array([False, True, False, False]),
        node_mass_kg=np.full((4,), 0.05, dtype=np.float64),
        times_s=t,
        external_forces_n=zeros.copy(),
        displacement_m=zeros.copy(),
        velocity_m_s=zeros.copy(),
        acceleration_m_s2=zeros.copy(),
        material={
            "youngs_modulus_pa": 4.0e5,
            "poissons_ratio": 0.3,
            "density_kg_m3": 1100.0,
            "damping_alpha_s_inv": 1.0,
        },
        geometry_meta={"mesh_dims": [1, 1, 1], "beam_size_m": [0.1, 0.1, 0.1], "probe_node": 1},
        load_meta={"load_type": "none", "peak_force_n": 0.0, "direction": [0.0, 0.0, -1.0], "pulse_duration_s": 0.0},
        solver_meta={"method": "unit_test", "dt_s": 0.001},
        units=dict(SI_UNITS),
        schema_version=SCHEMA_VERSION,
    )


def test_config_files_load_and_validate() -> None:
    repo = Path(__file__).resolve().parents[1]
    for name in ("smoke.json", "standard.json"):
        cfg = load_config(repo / "configs" / name)
        assert cfg.units == SI_UNITS
        assert cfg.data.num_steps >= 40
        assert cfg.eval.rollout_steps >= 40


def test_case_roundtrip_safe_npz(tmp_path: Path) -> None:
    case = _make_single_tet_case()
    npz_name, json_name = case.save(tmp_path)
    assert "/" not in npz_name and "/" not in json_name
    loaded = CaseData.load(tmp_path / npz_name, tmp_path / json_name)
    assert loaded.case_id == case.case_id
    assert loaded.schema_version == SCHEMA_VERSION
    assert np.allclose(loaded.rest_positions, case.rest_positions)
    assert np.array_equal(loaded.edge_index, case.edge_index)
    # Check allow_pickle=False safety: pickle-bearing object array rejected
    bad_npz = tmp_path / "bad.npz"
    np.savez(bad_npz, obj=np.array([{"a": 1}], dtype=object))
    with pytest.raises(ValueError):
        np.load(bad_npz, allow_pickle=False)["obj"]


def test_schema_rejects_bad_inputs() -> None:
    # Non-finite displacement
    c1 = _make_single_tet_case()
    c1.displacement_m[2, 1, 0] = np.nan
    with pytest.raises(SchemaValidationError):
        c1.validate()

    # Non-zero displacement on fixed node
    c2 = _make_single_tet_case()
    c2.displacement_m[1, 0, 2] = 1e-4
    with pytest.raises(SchemaValidationError):
        c2.validate()

    # Inverted tetra volume
    c3 = _make_single_tet_case()
    c3.tetra_cells = np.array([[0, 2, 1, 3]], dtype=np.int64)
    with pytest.raises(SchemaValidationError):
        c3.validate()

    # Path separator in case_id
    c4 = _make_single_tet_case(case_id="../escape")
    with pytest.raises(SchemaValidationError):
        c4.validate()

    # Non-canonical undirected edge
    c5 = _make_single_tet_case()
    c5.undirected_edges[0] = c5.undirected_edges[0, ::-1]
    with pytest.raises(SchemaValidationError):
        c5.validate()

    # Wrong schema version
    c6 = _make_single_tet_case()
    c6.schema_version = "9.9.9"
    with pytest.raises(SchemaValidationError):
        c6.validate()

    # Negative mass
    c7 = _make_single_tet_case()
    c7.node_mass_kg[2] = -0.1
    with pytest.raises(SchemaValidationError):
        c7.validate()
