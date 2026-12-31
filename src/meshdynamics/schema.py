"""Versioned case schema, strict validation, and safe NPZ/JSON persistence."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np

SCHEMA_VERSION = "1.0.0"

ALLOWED_SPLITS = ("train", "val", "test", "ood")

SI_UNITS: Dict[str, str] = {
    "length": "m",
    "time": "s",
    "mass": "kg",
    "force": "N",
    "stress": "Pa",
    "density": "kg/m^3",
    "displacement": "m",
    "velocity": "m/s",
    "acceleration": "m/s^2",
}

_CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class SchemaValidationError(ValueError):
    """Raised when a case payload violates the MeshDynamics Lab schema."""


def _require_finite(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        bad = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
        raise SchemaValidationError(f"{name} contains {bad} non-finite value(s).")


def build_directed_edge_index(undirected_edges: np.ndarray) -> np.ndarray:
    """Build directed adjacency (2, 2*E_u) from canonical undirected edges (E_u, 2)."""
    if undirected_edges.ndim != 2 or undirected_edges.shape[1] != 2:
        raise SchemaValidationError(f"undirected_edges must have shape (E_u, 2), got {undirected_edges.shape}.")
    u = undirected_edges[:, 0]
    v = undirected_edges[:, 1]
    src = np.concatenate([u, v], axis=0).astype(np.int64, copy=False)
    dst = np.concatenate([v, u], axis=0).astype(np.int64, copy=False)
    return np.stack([src, dst], axis=0)


def extract_undirected_edges_from_tets(tetra_cells: np.ndarray) -> np.ndarray:
    """Extract sorted unique canonical undirected edges (u < v) from tetra connectivity."""
    if tetra_cells.ndim != 2 or tetra_cells.shape[1] != 4:
        raise SchemaValidationError(f"tetra_cells must have shape (E_tet, 4), got {tetra_cells.shape}.")
    pairs = []
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        e = np.stack([tetra_cells[:, a], tetra_cells[:, b]], axis=1)
        e_sorted = np.sort(e, axis=1)
        pairs.append(e_sorted)
    all_edges = np.concatenate(pairs, axis=0).astype(np.int64, copy=False)
    unique_edges = np.unique(all_edges, axis=0)
    return unique_edges


def compute_tetra_volumes(rest_positions: np.ndarray, tetra_cells: np.ndarray) -> np.ndarray:
    """Compute signed volumes of tetrahedra from rest coordinates."""
    p0 = rest_positions[tetra_cells[:, 0]]
    p1 = rest_positions[tetra_cells[:, 1]]
    p2 = rest_positions[tetra_cells[:, 2]]
    p3 = rest_positions[tetra_cells[:, 3]]
    return np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0)) / 6.0


@dataclass
class CaseData:
    """In-memory representation of one synthetic elastic mesh dynamics trajectory."""

    case_id: str
    split: str
    seed: int
    rest_positions: np.ndarray        # (N, 3) float64 [m]
    tetra_cells: np.ndarray           # (E_tet, 4) int64
    undirected_edges: np.ndarray      # (E_u, 2) int64, u < v unique
    edge_index: np.ndarray            # (2, 2*E_u) int64
    fixed_mask: np.ndarray            # (N,) bool
    load_mask: np.ndarray             # (N,) bool
    node_mass_kg: np.ndarray          # (N,) float64 [kg]
    times_s: np.ndarray               # (T,) float64 [s]
    external_forces_n: np.ndarray     # (T, N, 3) float64 [N]
    displacement_m: np.ndarray        # (T, N, 3) float64 [m]
    velocity_m_s: np.ndarray          # (T, N, 3) float64 [m/s]
    acceleration_m_s2: np.ndarray     # (T, N, 3) float64 [m/s^2]
    material: Dict[str, float]        # youngs_modulus_pa, poissons_ratio, density_kg_m3, damping_alpha_s_inv
    geometry_meta: Dict[str, Any]     # mesh_dims, beam_size_m, probe_node
    load_meta: Dict[str, Any]         # load_type, peak_force_n, direction, pulse_duration_s
    solver_meta: Dict[str, Any]       # method, dt_s, max_eigenfreq_hz, stability_ratio, etc.
    units: Dict[str, str]
    schema_version: str = SCHEMA_VERSION

    def validate(self, check_tetra_volume: bool = True) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaValidationError(
                f"Unsupported schema_version '{self.schema_version}'; expected '{SCHEMA_VERSION}'."
            )
        if not isinstance(self.case_id, str) or not _CASE_ID_RE.match(self.case_id):
            raise SchemaValidationError(
                f"Invalid case_id '{self.case_id}'; must match {_CASE_ID_RE.pattern} (no path separators)."
            )
        if self.split not in ALLOWED_SPLITS:
            raise SchemaValidationError(f"Invalid split '{self.split}'; must be one of {ALLOWED_SPLITS}.")
        if self.units != SI_UNITS:
            raise SchemaValidationError(f"Units mismatch: expected {SI_UNITS}, got {self.units}.")

        # Geometry checks
        if self.rest_positions.ndim != 2 or self.rest_positions.shape[1] != 3:
            raise SchemaValidationError(f"rest_positions must have shape (N, 3), got {self.rest_positions.shape}.")
        n_nodes = int(self.rest_positions.shape[0])
        if n_nodes < 4:
            raise SchemaValidationError(f"Mesh must have at least 4 nodes, got {n_nodes}.")
        _require_finite("rest_positions", self.rest_positions)

        if self.tetra_cells.ndim != 2 or self.tetra_cells.shape[1] != 4 or self.tetra_cells.shape[0] < 1:
            raise SchemaValidationError(f"tetra_cells must have shape (E_tet>=1, 4), got {self.tetra_cells.shape}.")
        if not np.issubdtype(self.tetra_cells.dtype, np.integer):
            raise SchemaValidationError(f"tetra_cells must have integer dtype, got {self.tetra_cells.dtype}.")
        if self.tetra_cells.min() < 0 or self.tetra_cells.max() >= n_nodes:
            raise SchemaValidationError("tetra_cells contains out-of-range node index.")

        if check_tetra_volume:
            vols = compute_tetra_volumes(self.rest_positions, self.tetra_cells)
            _require_finite("tetra_volumes", vols)
            if np.any(vols <= 0.0):
                raise SchemaValidationError(
                    f"All tetrahedra must have strictly positive volume; min={float(vols.min()):.3e} m^3."
                )

        # Edge checks
        if self.undirected_edges.ndim != 2 or self.undirected_edges.shape[1] != 2:
            raise SchemaValidationError(
                f"undirected_edges must have shape (E_u, 2), got {self.undirected_edges.shape}."
            )
        if not np.issubdtype(self.undirected_edges.dtype, np.integer):
            raise SchemaValidationError("undirected_edges must have integer dtype.")
        e_u = int(self.undirected_edges.shape[0])
        if e_u < 1:
            raise SchemaValidationError("undirected_edges must be non-empty.")
        if np.any(self.undirected_edges[:, 0] >= self.undirected_edges[:, 1]):
            raise SchemaValidationError("undirected_edges must be canonical with u < v.")
        if self.undirected_edges.min() < 0 or self.undirected_edges.max() >= n_nodes:
            raise SchemaValidationError("undirected_edges contains out-of-range node index.")
        unique_check = np.unique(self.undirected_edges, axis=0)
        if unique_check.shape[0] != e_u:
            raise SchemaValidationError("undirected_edges contains duplicate entries.")

        expected_edge_index = build_directed_edge_index(self.undirected_edges)
        if self.edge_index.shape != expected_edge_index.shape or not np.array_equal(
            self.edge_index, expected_edge_index
        ):
            raise SchemaValidationError("edge_index does not match bidirectional undirected_edges.")

        # Masks & mass
        for name, mask in (("fixed_mask", self.fixed_mask), ("load_mask", self.load_mask)):
            if mask.shape != (n_nodes,) or mask.dtype != np.bool_:
                raise SchemaValidationError(f"{name} must have shape ({n_nodes},) and dtype bool.")
        if not np.any(self.fixed_mask):
            raise SchemaValidationError("At least one node must be constrained (fixed_mask).")
        if np.all(self.fixed_mask):
            raise SchemaValidationError("Not all nodes can be constrained.")

        if self.node_mass_kg.shape != (n_nodes,):
            raise SchemaValidationError(f"node_mass_kg must have shape ({n_nodes},).")
        _require_finite("node_mass_kg", self.node_mass_kg)
        if np.any(self.node_mass_kg <= 0.0):
            raise SchemaValidationError("node_mass_kg must be strictly positive for every node.")

        # Time & states
        if self.times_s.ndim != 1 or self.times_s.shape[0] < 2:
            raise SchemaValidationError("times_s must be 1D with at least 2 time steps.")
        t_steps = int(self.times_s.shape[0])
        _require_finite("times_s", self.times_s)
        dts = np.diff(self.times_s)
        if np.any(dts <= 0.0):
            raise SchemaValidationError("times_s must be strictly increasing.")

        expected_state_shape = (t_steps, n_nodes, 3)
        for name, arr in (
            ("external_forces_n", self.external_forces_n),
            ("displacement_m", self.displacement_m),
            ("velocity_m_s", self.velocity_m_s),
            ("acceleration_m_s2", self.acceleration_m_s2),
        ):
            if arr.shape != expected_state_shape:
                raise SchemaValidationError(f"{name} must have shape {expected_state_shape}, got {arr.shape}.")
            _require_finite(name, arr)

        # Clamped DOF enforcement check
        fixed = self.fixed_mask
        for name, arr in (
            ("displacement_m", self.displacement_m),
            ("velocity_m_s", self.velocity_m_s),
            ("acceleration_m_s2", self.acceleration_m_s2),
        ):
            if np.any(arr[:, fixed, :] != 0.0):
                raise SchemaValidationError(f"{name} has non-zero value on constrained (fixed_mask) nodes.")

        # Material checks
        for key in ("youngs_modulus_pa", "poissons_ratio", "density_kg_m3", "damping_alpha_s_inv"):
            if key not in self.material:
                raise SchemaValidationError(f"material missing required key '{key}'.")
            val = float(self.material[key])
            if not np.isfinite(val):
                raise SchemaValidationError(f"material['{key}'] is non-finite.")
        if float(self.material["youngs_modulus_pa"]) <= 0.0:
            raise SchemaValidationError("material['youngs_modulus_pa'] must be > 0.")
        nu = float(self.material["poissons_ratio"])
        if not (-0.5 < nu < 0.5):
            raise SchemaValidationError("material['poissons_ratio'] must be in (-0.5, 0.5).")
        if float(self.material["density_kg_m3"]) <= 0.0:
            raise SchemaValidationError("material['density_kg_m3'] must be > 0.")
        if float(self.material["damping_alpha_s_inv"]) < 0.0:
            raise SchemaValidationError("material['damping_alpha_s_inv'] must be >= 0.")

        # Probe node check
        probe = int(self.geometry_meta.get("probe_node", -1))
        if probe < 0 or probe >= n_nodes:
            raise SchemaValidationError(f"geometry_meta['probe_node']={probe} out of range [0, {n_nodes}).")

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "split": self.split,
            "seed": int(self.seed),
            "units": dict(self.units),
            "num_nodes": int(self.rest_positions.shape[0]),
            "num_tetra_cells": int(self.tetra_cells.shape[0]),
            "num_undirected_edges": int(self.undirected_edges.shape[0]),
            "num_directed_edges": int(self.edge_index.shape[1]),
            "num_fixed_nodes": int(np.count_nonzero(self.fixed_mask)),
            "num_load_nodes": int(np.count_nonzero(self.load_mask)),
            "num_steps": int(self.times_s.shape[0]),
            "dt_s": float(self.times_s[1] - self.times_s[0]),
            "material": {k: float(v) for k, v in self.material.items()},
            "geometry_meta": dict(self.geometry_meta),
            "load_meta": dict(self.load_meta),
            "solver_meta": dict(self.solver_meta),
        }

    def save(self, directory: Union[str, Path]) -> Tuple[str, str]:
        """Validate and write <case_id>.npz and <case_id>.json inside directory.

        Returns relative filenames (not absolute paths) for portable manifests.
        """
        self.validate()
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_name = f"{self.case_id}.npz"
        json_name = f"{self.case_id}.json"

        np.savez_compressed(
            out_dir / npz_name,
            rest_positions=self.rest_positions.astype(np.float64, copy=False),
            tetra_cells=self.tetra_cells.astype(np.int64, copy=False),
            undirected_edges=self.undirected_edges.astype(np.int64, copy=False),
            edge_index=self.edge_index.astype(np.int64, copy=False),
            fixed_mask=self.fixed_mask.astype(np.bool_, copy=False),
            load_mask=self.load_mask.astype(np.bool_, copy=False),
            node_mass_kg=self.node_mass_kg.astype(np.float64, copy=False),
            times_s=self.times_s.astype(np.float64, copy=False),
            external_forces_n=self.external_forces_n.astype(np.float64, copy=False),
            displacement_m=self.displacement_m.astype(np.float64, copy=False),
            velocity_m_s=self.velocity_m_s.astype(np.float64, copy=False),
            acceleration_m_s2=self.acceleration_m_s2.astype(np.float64, copy=False),
        )
        with (out_dir / json_name).open("w", encoding="utf-8") as f:
            json.dump(self.to_metadata_dict(), f, indent=2)
        return npz_name, json_name

    @classmethod
    def load(cls, npz_path: Union[str, Path], json_path: Union[str, Path]) -> "CaseData":
        """Load and strictly validate a case with allow_pickle=False."""
        with Path(json_path).open("r", encoding="utf-8") as f:
            meta = json.load(f)
        with np.load(Path(npz_path), allow_pickle=False) as z:
            required_keys = (
                "rest_positions",
                "tetra_cells",
                "undirected_edges",
                "edge_index",
                "fixed_mask",
                "load_mask",
                "node_mass_kg",
                "times_s",
                "external_forces_n",
                "displacement_m",
                "velocity_m_s",
                "acceleration_m_s2",
            )
            missing = [k for k in required_keys if k not in z.files]
            if missing:
                raise SchemaValidationError(f"NPZ archive missing required arrays: {missing}.")
            case = cls(
                case_id=str(meta["case_id"]),
                split=str(meta["split"]),
                seed=int(meta["seed"]),
                rest_positions=z["rest_positions"].astype(np.float64, copy=True),
                tetra_cells=z["tetra_cells"].astype(np.int64, copy=True),
                undirected_edges=z["undirected_edges"].astype(np.int64, copy=True),
                edge_index=z["edge_index"].astype(np.int64, copy=True),
                fixed_mask=z["fixed_mask"].astype(np.bool_, copy=True),
                load_mask=z["load_mask"].astype(np.bool_, copy=True),
                node_mass_kg=z["node_mass_kg"].astype(np.float64, copy=True),
                times_s=z["times_s"].astype(np.float64, copy=True),
                external_forces_n=z["external_forces_n"].astype(np.float64, copy=True),
                displacement_m=z["displacement_m"].astype(np.float64, copy=True),
                velocity_m_s=z["velocity_m_s"].astype(np.float64, copy=True),
                acceleration_m_s2=z["acceleration_m_s2"].astype(np.float64, copy=True),
                material={k: float(v) for k, v in meta["material"].items()},
                geometry_meta=dict(meta["geometry_meta"]),
                load_meta=dict(meta["load_meta"]),
                solver_meta=dict(meta["solver_meta"]),
                units=dict(meta["units"]),
                schema_version=str(meta["schema_version"]),
            )
        case.validate()
        return case
