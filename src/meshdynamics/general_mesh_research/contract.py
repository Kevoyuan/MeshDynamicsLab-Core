"""Explicit immutable general-mesh FEM contract, strict validator, and integrity hashing for v0.5 G0.

No case IDs, seeds, tier labels, or reference outputs are ever included on ExplicitMeshProblem.
All arrays on ExplicitMeshProblem are backed by immutable Python bytes buffers (genuinely read-only;
even arr.setflags(write=True) raises ValueError).
Validation NEVER silently repairs corrupted geometry (orientation normalization belongs strictly
to documented generator utilities executed before validation).
"""

from __future__ import annotations

import hashlib
from itertools import chain
import json
import math
import os
import platform
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SCHEMA_VERSION_V05_G0 = "general_mesh_research_v05_g0_1.0.0"
DEV_SEED_NAMESPACE_V05 = 5107  # Strictly distinct from v0.1-v0.4 namespaces

# Frozen legacy v0.1-v0.4 files whose SHA-256 digests must remain byte-for-byte immutable.
IMMUTABLE_PRIOR_FILES: Tuple[str, ...] = (
    # v0.1 - v0.3 kernels & configs & frozen artifacts
    "src/meshdynamics/fem.py",
    "src/meshdynamics/nonlinear_fem.py",
    "src/meshdynamics/nonlinear_data.py",
    "src/meshdynamics/nonlinear_models.py",
    "src/meshdynamics/nonlinear_eval.py",
    "configs/standard.json",
    "configs/verified_rollout.json",
    "configs/nonlinear_v03.json",
    "artifacts/standard_run/run/gnn/best_checkpoint.pt",
    "artifacts/verified_rollout/data/manifest.json",
    "artifacts/verified_rollout/policy_lock.json",
    "artifacts/nonlinear_v03/protocol_lock.json",
    "artifacts/nonlinear_v03/data/manifest.json",
    "artifacts/nonlinear_v03/summary.json",
    # v0.4 solver research kernels, frozen candidate, root lock, and final artifacts
    "src/meshdynamics/solver_research/__init__.py",
    "src/meshdynamics/solver_research/schema.py",
    "src/meshdynamics/solver_research/checker.py",
    "src/meshdynamics/solver_research/baselines.py",
    "src/meshdynamics/solver_research/runner.py",
    "src/meshdynamics/solver_research/profile.py",
    "src/meshdynamics/solver_research/cli.py",
    "src/meshdynamics/solver_research/candidate.py",
    "tests/test_solver_research.py",
    "tests/test_solver_research_candidate.py",
    "artifacts/solver_research_v04/m0_root_lock.json",
    "artifacts/solver_research_v04/research/candidate_freeze.json",
    "artifacts/solver_research_v04/final/final_manifest.json",
    "artifacts/solver_research_v04/final/final_report.json",
)

# Outward-oriented local face vertex triples for a positively oriented tetrahedron (v0, v1, v2, v3)
# satisfying det([v1 - v0, v2 - v0, v3 - v0]) > 0.
OUTWARD_TET_FACES: Tuple[Tuple[int, int, int], ...] = (
    (0, 2, 1),  # opposite v3
    (0, 1, 3),  # opposite v2
    (0, 3, 2),  # opposite v1
    (1, 2, 3),  # opposite v0
)

# 6 local edges of a tetrahedron
_TET_LOCAL_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
)

# Hard degeneracy thresholds (validation rejects below these; warnings fire earlier).
MIN_RADIUS_RATIO_REJECT = 1.0e-5
MIN_REL_VOLUME_REJECT = 1.0e-12
MIN_NODE_DIST_REL_REJECT = 1.0e-12
MAX_BOUNDARY_VOL_REL_ERR = 1.0e-9

# Quality diagnostic warning thresholds (mesh still valid, warning explicitly reported).
WARN_MIN_RADIUS_RATIO = 0.15
WARN_MIN_DIHEDRAL_DEG = 10.0
WARN_MAX_DIHEDRAL_DEG = 165.0
WARN_VOLUME_RATIO = 50.0


class MeshContractError(ValueError):
    """Raised when an explicit mesh problem violates the v0.5 physical or topological contract."""


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def snapshot_file_hashes(
    rel_paths: Sequence[str],
    repo_root: Union[str, Path] = ".",
    *,
    require_existing: bool = True,
) -> Dict[str, str]:
    """Compute SHA-256 digests for all specified repository-relative paths.

    Raises FileNotFoundError when require_existing=True and any file is missing.
    """
    root = Path(repo_root)
    out: Dict[str, str] = {}
    missing: List[str] = []
    for rel in rel_paths:
        p = root / rel
        if p.exists() and p.is_file():
            out[rel] = sha256_file(p)
        else:
            missing.append(rel)
            out[rel] = "MISSING"
    if require_existing and missing:
        raise FileNotFoundError(f"Required protected file(s) missing: {missing}")
    return out


def verify_file_hashes(expected: Dict[str, str], repo_root: Union[str, Path] = ".") -> List[str]:
    actual = snapshot_file_hashes(list(expected.keys()), repo_root=repo_root, require_existing=False)
    mismatches: List[str] = []
    for k, exp in expected.items():
        if exp == "MISSING" or actual.get(k) == "MISSING" or actual.get(k) != exp:
            mismatches.append(f"{k}: expected={exp}, actual={actual.get(k)}")
    return mismatches


def query_threadpool_info() -> List[Dict[str, Any]]:
    """Query actual active BLAS/OpenMP threadpool configuration via threadpoolctl if available."""
    try:
        import scipy.linalg  # noqa: F401
        import scipy.sparse.linalg  # noqa: F401
        import threadpoolctl

        info = threadpoolctl.threadpool_info()
        cleaned: List[Dict[str, Any]] = []
        for entry in info:
            cleaned.append(
                {
                    "user_api": entry.get("user_api"),
                    "internal_api": entry.get("internal_api"),
                    "prefix": entry.get("prefix"),
                    "num_threads": entry.get("num_threads"),
                    "version": entry.get("version"),
                    "threading_layer": entry.get("threading_layer"),
                    "architecture": entry.get("architecture"),
                }
            )
        return cleaned
    except Exception:
        return []


def machine_metadata(num_threads: int = 2) -> Dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "num_threads_configured": int(num_threads),
        "env_threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS", "unset"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", "unset"),
        },
        "threadpool_info": query_threadpool_info(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "dtype": "float64",
    }


@dataclass(frozen=True)
class SolverSettings:
    """Fixed numerical tolerances, limits, and resource bounds passed identically to every solver."""

    abs_tol_n: float = 1.0e-8
    rel_tol: float = 1.0e-8
    force_norm_floor_n: float = 1.0e-6
    max_iter: int = 30
    max_cutbacks: int = 4
    min_j_accept: float = 1.0e-4
    armijo_c1: float = 1.0e-4
    max_line_search: int = 15
    timeout_s: float = 120.0
    timeout_penalty_s: float = 120.0
    memory_cap_mb: float = 3584.0  # Conservative < 4 GiB per-process RSS cap on 16 GiB Mac
    num_threads: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SolverSettings":
        allowed = set(cls.__dataclass_fields__.keys())
        unknown = set(d.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown SolverSettings key(s): {sorted(unknown)}")
        missing = allowed - set(d.keys())
        if missing:
            raise ValueError(f"Missing SolverSettings key(s): {sorted(missing)}")
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})


def validate_certified_g0_settings(settings: SolverSettings) -> List[str]:
    """Check that SolverSettings strictly match the frozen G0 numerical certification contract."""
    ref = SolverSettings()
    errs: List[str] = []
    for fld in (
        "abs_tol_n",
        "rel_tol",
        "force_norm_floor_n",
        "max_iter",
        "max_cutbacks",
        "min_j_accept",
        "armijo_c1",
        "max_line_search",
        "num_threads",
    ):
        if getattr(settings, fld) != getattr(ref, fld):
            errs.append(f"non_canonical_setting:{fld}={getattr(settings, fld)}!=expected:{getattr(ref, fld)}")
    if settings.memory_cap_mb <= 0.0 or settings.memory_cap_mb >= 4096.0:
        errs.append(f"memory_cap_mb_out_of_bounds:{settings.memory_cap_mb}")
    if settings.timeout_s <= 0.0 or settings.timeout_penalty_s < settings.timeout_s:
        errs.append(f"invalid_timeout_penalty:timeout={settings.timeout_s},penalty={settings.timeout_penalty_s}")
    return errs


def _is_strict_real_scalar(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        return False
    return isinstance(val, (int, float, np.integer, np.floating))


def _make_immutable_bytes_array(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Create a genuinely immutable NumPy array backed by a read-only Python bytes buffer.

    Unlike arr.setflags(write=False) on an owned array, a bytes-backed buffer permanently
    rejects arr.setflags(write=True) with ValueError.
    """
    contig = np.ascontiguousarray(arr, dtype=dtype)
    raw = contig.tobytes()
    view = np.frombuffer(raw, dtype=dtype).reshape(contig.shape)
    assert not view.flags.writeable
    return view


@dataclass(frozen=True)
class ExplicitMeshProblem:
    """Immutable pure-physical explicit tetrahedral mesh problem passed to solvers.

    Deliberately contains ZERO case IDs, seeds, tier/family labels, or reference outputs.
    Requires canonical dtypes (float64 coordinates/forces, signed integer connectivity, bool mask)
    with no silent lossy coercion, and stores all arrays in immutable bytes-backed buffers.
    """

    coordinates_m: np.ndarray           # (N, 3) float64, immutable bytes-backed
    tetra_cells: np.ndarray             # (E, 4) int64, immutable bytes-backed, positively oriented
    clamped_nodes: np.ndarray           # (N,) bool, immutable bytes-backed, whole-node mask
    nodal_peak_forces_n: np.ndarray     # (N, 3) float64, immutable bytes-backed, dead nodal forces
    youngs_modulus_pa: float            # uniform isotropic scalar E > 0
    poissons_ratio: float               # uniform isotropic scalar nu in (-0.5, 0.49)
    load_schedule: Tuple[float, ...]    # fixed requested load multipliers, starting at 0.0

    def __post_init__(self) -> None:
        # 1. Reject unsupported material heterogeneity and non-scalar / string / bool values
        if isinstance(self.youngs_modulus_pa, (np.ndarray, list, tuple, dict)) or not _is_strict_real_scalar(
            self.youngs_modulus_pa
        ):
            raise MeshContractError(
                "Unsupported material heterogeneity or invalid type: youngs_modulus_pa must be a single real scalar."
            )
        if isinstance(self.poissons_ratio, (np.ndarray, list, tuple, dict)) or not _is_strict_real_scalar(
            self.poissons_ratio
        ):
            raise MeshContractError(
                "Unsupported material heterogeneity or invalid type: poissons_ratio must be a single real scalar."
            )

        # 2. Require canonical float64 for coordinates and forces (no silent lossy conversion!)
        if not isinstance(self.coordinates_m, np.ndarray) or self.coordinates_m.dtype != np.float64:
            raise MeshContractError(
                f"coordinates_m must be an np.ndarray with exact dtype float64, got "
                f"{type(self.coordinates_m).__name__}({getattr(self.coordinates_m, 'dtype', None)})."
            )
        if not isinstance(self.nodal_peak_forces_n, np.ndarray) or self.nodal_peak_forces_n.dtype != np.float64:
            raise MeshContractError(
                f"nodal_peak_forces_n must be an np.ndarray with exact dtype float64, got "
                f"{type(self.nodal_peak_forces_n).__name__}({getattr(self.nodal_peak_forces_n, 'dtype', None)})."
            )

        # 3. Require signed integer connectivity (int32 or int64; reject float, bool, uint64, object)
        if not isinstance(self.tetra_cells, np.ndarray) or self.tetra_cells.dtype not in (np.int32, np.int64):
            raise MeshContractError(
                f"tetra_cells must be an np.ndarray with exact signed integer dtype (int32 or int64), got "
                f"{type(self.tetra_cells).__name__}({getattr(self.tetra_cells, 'dtype', None)})."
            )

        # 4. Reject partial-DOF constraints explicitly and require 1D bool mask
        if not isinstance(self.clamped_nodes, np.ndarray):
            raise MeshContractError(
                f"clamped_nodes must be a 1D boolean np.ndarray of shape (N,), got {type(self.clamped_nodes).__name__}."
            )
        if self.clamped_nodes.ndim == 2 and self.clamped_nodes.shape[1] == 3:
            raise MeshContractError(
                "Unsupported partial-DOF constraints: clamped_nodes must be a 1D whole-node boolean mask of shape (N,)."
            )
        if self.clamped_nodes.dtype != np.bool_:
            raise MeshContractError(
                f"clamped_nodes must be a 1D boolean mask of shape (N,), got dtype={self.clamped_nodes.dtype}."
            )

        # 5. Validate load_schedule elements strictly (no strings, bools, or nested arrays)
        if not isinstance(self.load_schedule, (tuple, list, np.ndarray)) or isinstance(self.load_schedule, (str, bytes)):
            raise MeshContractError("load_schedule must be a sequence of finite real scalars.")
        sched_list: List[float] = []
        for g in self.load_schedule:
            if not _is_strict_real_scalar(g):
                raise MeshContractError(f"load_schedule entry must be a real scalar, got {type(g).__name__}: {g!r}")
            sched_list.append(float(g))

        object.__setattr__(self, "coordinates_m", _make_immutable_bytes_array(self.coordinates_m, np.dtype(np.float64)))
        object.__setattr__(self, "tetra_cells", _make_immutable_bytes_array(self.tetra_cells, np.dtype(np.int64)))
        object.__setattr__(self, "clamped_nodes", _make_immutable_bytes_array(self.clamped_nodes, np.dtype(np.bool_)))
        object.__setattr__(
            self, "nodal_peak_forces_n", _make_immutable_bytes_array(self.nodal_peak_forces_n, np.dtype(np.float64))
        )
        object.__setattr__(self, "youngs_modulus_pa", float(self.youngs_modulus_pa))
        object.__setattr__(self, "poissons_ratio", float(self.poissons_ratio))
        object.__setattr__(self, "load_schedule", tuple(sched_list))

    def save_npz(self, path: Union[str, Path]) -> str:
        """Write pure physical problem arrays to an anonymous compressed NPZ and return SHA-256."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            coordinates_m=self.coordinates_m,
            tetra_cells=self.tetra_cells,
            clamped_nodes=self.clamped_nodes,
            nodal_peak_forces_n=self.nodal_peak_forces_n,
            youngs_modulus_pa=np.asarray(self.youngs_modulus_pa, dtype=np.float64),
            poissons_ratio=np.asarray(self.poissons_ratio, dtype=np.float64),
            load_schedule=np.asarray(self.load_schedule, dtype=np.float64),
        )
        return sha256_file(p)

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "ExplicitMeshProblem":
        """Load pure physical problem from anonymous NPZ (allow_pickle=False, strict canonical dtypes)."""
        with np.load(Path(path), allow_pickle=False) as z:
            required = {
                "coordinates_m",
                "tetra_cells",
                "clamped_nodes",
                "nodal_peak_forces_n",
                "youngs_modulus_pa",
                "poissons_ratio",
                "load_schedule",
            }
            missing = required - set(z.files)
            if missing:
                raise MeshContractError(f"Explicit mesh NPZ missing keys: {sorted(missing)}")
            extra = set(z.files) - required
            if extra:
                raise MeshContractError(f"Unexpected non-physical metadata keys in explicit mesh NPZ: {sorted(extra)}")
            e_arr = z["youngs_modulus_pa"]
            nu_arr = z["poissons_ratio"]
            sched_arr = z["load_schedule"]
            if e_arr.ndim != 0 or e_arr.dtype != np.float64:
                raise MeshContractError("youngs_modulus_pa must be a 0D float64 scalar in NPZ.")
            if nu_arr.ndim != 0 or nu_arr.dtype != np.float64:
                raise MeshContractError("poissons_ratio must be a 0D float64 scalar in NPZ.")
            if sched_arr.ndim != 1 or sched_arr.dtype != np.float64:
                raise MeshContractError("load_schedule must be a 1D float64 array in NPZ.")
            return cls(
                coordinates_m=z["coordinates_m"],
                tetra_cells=z["tetra_cells"],
                clamped_nodes=z["clamped_nodes"],
                nodal_peak_forces_n=z["nodal_peak_forces_n"],
                youngs_modulus_pa=float(e_arr.item()),
                poissons_ratio=float(nu_arr.item()),
                load_schedule=tuple(float(v) for v in sched_arr.tolist()),
            )


@dataclass(frozen=True)
class MeshQualityReport:
    """Explicit mesh validity, topology, grading, and geometric quality diagnostics."""

    n_nodes: int
    n_tets: int
    n_clamped_nodes: int
    n_free_nodes: int
    n_free_dofs: int
    n_boundary_faces: int
    n_connected_components: int
    n_face_connected_components: int
    clamped_support_rank: int
    total_volume_m3: float
    boundary_volume_rel_err: float
    min_tet_volume_m3: float
    max_tet_volume_m3: float
    volume_ratio_max_min: float
    min_edge_length_m: float
    max_edge_length_m: float
    edge_ratio_max_min: float
    min_radius_ratio: float
    p05_radius_ratio: float
    median_radius_ratio: float
    min_dihedral_deg: float
    max_dihedral_deg: float
    total_peak_force_n: float
    free_peak_force_norm_n: float
    quality_warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["quality_warnings"] = list(self.quality_warnings)
        return d


def compute_signed_tet_volumes(coords: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed volumes det([x1-x0, x2-x0, x3-x0]) / 6 for each tetrahedron."""
    p = coords[tets]  # (E, 4, 3)
    e1 = p[:, 1, :] - p[:, 0, :]
    e2 = p[:, 2, :] - p[:, 0, :]
    e3 = p[:, 3, :] - p[:, 0, :]
    return np.einsum("ei,ei->e", np.cross(e1, e2), e3) / 6.0


def _analyze_faces_and_dual_graph(tets: np.ndarray, *, return_canonical: bool = False) -> Union[Tuple[np.ndarray, int, np.ndarray], Tuple[np.ndarray, int, np.ndarray, np.ndarray]]:
    """Extract outward exterior faces, verify manifold interior faces, and return dual face-adjacency pairs.

    Returns (ext_faces (F_ext, 3), n_interior_faces, dual_tet_pairs (F_int, 2)).
    """
    n_tets = int(tets.shape[0])
    all_faces = np.empty((4 * n_tets, 3), dtype=np.int64)
    owner_tet = np.empty(4 * n_tets, dtype=np.int64)
    tet_ids = np.arange(n_tets, dtype=np.int64)
    for fi, (a, b, c) in enumerate(OUTWARD_TET_FACES):
        sl = slice(fi * n_tets, (fi + 1) * n_tets)
        all_faces[sl, 0] = tets[:, a]
        all_faces[sl, 1] = tets[:, b]
        all_faces[sl, 2] = tets[:, c]
        owner_tet[sl] = tet_ids

    sorted_faces = np.sort(all_faces, axis=1)
    f0, f1, f2 = all_faces[:, 0], all_faces[:, 1], all_faces[:, 2]
    inv_cnt = (f0 > f1).astype(np.int8) + (f0 > f2).astype(np.int8) + (f1 > f2).astype(np.int8)
    parity = np.where((inv_cnt % 2) == 0, 1, -1).astype(np.int8)

    order = np.lexsort((sorted_faces[:, 2], sorted_faces[:, 1], sorted_faces[:, 0]))
    sf_ord = sorted_faces[order]
    af_ord = all_faces[order]
    par_ord = parity[order]
    own_ord = owner_tet[order]

    diff = np.any(sf_ord[1:] != sf_ord[:-1], axis=1)
    starts = np.concatenate(([0], np.flatnonzero(diff) + 1))
    ends = np.concatenate((starts[1:], [sf_ord.shape[0]]))
    counts = ends - starts

    if np.any(counts > 2):
        bad_idx = int(starts[int(np.flatnonzero(counts > 2)[0])])
        raise MeshContractError(
            f"Non-manifold tetrahedral topology: face {sf_ord[bad_idx].tolist()} shared by >2 tetrahedra."
        )

    pair_mask = counts == 2
    if np.any(pair_mask):
        p_starts = starts[pair_mask]
        same_orient = (par_ord[p_starts] + par_ord[p_starts + 1]) != 0
        if np.any(same_orient):
            bad_pos = int(p_starts[int(np.flatnonzero(same_orient)[0])])
            raise MeshContractError(
                f"Overlapping/inconsistent tetrahedral orientation across shared interior face "
                f"{sf_ord[bad_pos].tolist()}."
            )
        dual_pairs = np.stack([own_ord[p_starts], own_ord[p_starts + 1]], axis=1)
    else:
        dual_pairs = np.empty((0, 2), dtype=np.int64)

    ext_starts = starts[counts == 1]
    ext_faces = af_ord[ext_starts].copy()
    if return_canonical:
        # Every group begins with exactly one lexicographically sorted face.
        return ext_faces, int(dual_pairs.shape[0]), dual_pairs, sf_ord[starts].copy()
    return ext_faces, int(dual_pairs.shape[0]), dual_pairs


def _analyze_faces_compact(tets: np.ndarray, *, return_canonical: bool = False):
    """Same stable face groups without all oriented/owner/reordered arrays.

    With face-major layout, row r encodes owner r % n_tets and local face
    r // n_tets. Reconstruct orientation only where used, in bounded blocks.
    Exact canonical rows and lexsort ordering match the reference.
    """
    n_tets = int(tets.shape[0])
    local_faces = np.asarray(OUTWARD_TET_FACES, dtype=np.int64)
    sorted_faces = np.empty((4 * n_tets, 3), dtype=np.int64)
    for fi, (a, b, c) in enumerate(OUTWARD_TET_FACES):
        sl = slice(fi * n_tets, (fi + 1) * n_tets)
        sorted_faces[sl] = np.sort(tets[:, [a, b, c]], axis=1)
    order = np.lexsort((sorted_faces[:, 2], sorted_faces[:, 1], sorted_faces[:, 0]))
    sf_ord = sorted_faces[order]
    del sorted_faces
    diff = np.any(sf_ord[1:] != sf_ord[:-1], axis=1)
    starts = np.concatenate(([0], np.flatnonzero(diff) + 1))
    ends = np.concatenate((starts[1:], [sf_ord.shape[0]]))
    counts = ends - starts
    del diff, ends
    if np.any(counts > 2):
        bad_idx = int(starts[int(np.flatnonzero(counts > 2)[0])])
        raise MeshContractError(
            f"Non-manifold tetrahedral topology: face {sf_ord[bad_idx].tolist()} shared by >2 tetrahedra."
        )
    def reconstruct(slots):
        return tets[(slots % n_tets)[..., None], local_faces[slots // n_tets]]
    def parity(f):
        f0, f1, f2 = f[..., 0], f[..., 1], f[..., 2]
        inv_cnt = (f0 > f1).astype(np.int8) + (f0 > f2).astype(np.int8) + (f1 > f2).astype(np.int8)
        return np.where((inv_cnt % 2) == 0, 1, -1).astype(np.int8)

    p_starts = starts[counts == 2]
    dual_pairs = np.empty((len(p_starts), 2), dtype=np.int64)
    for start in range(0, len(p_starts), 16384):
        end = min(start + 16384, len(p_starts))
        positions = p_starts[start:end]
        slots0, slots1 = order[positions], order[positions + 1]
        same_orient = (parity(reconstruct(slots0)) + parity(reconstruct(slots1))) != 0
        if np.any(same_orient):
            bad_pos = int(positions[int(np.flatnonzero(same_orient)[0])])
            raise MeshContractError(
                f"Overlapping/inconsistent tetrahedral orientation across shared interior face "
                f"{sf_ord[bad_pos].tolist()}."
            )
        dual_pairs[start:end, 0] = slots0 % n_tets
        dual_pairs[start:end, 1] = slots1 % n_tets
    ext_faces = reconstruct(order[starts[counts == 1]])
    if return_canonical:
        return ext_faces, int(dual_pairs.shape[0]), dual_pairs, sf_ord[starts]
    return ext_faces, int(dual_pairs.shape[0]), dual_pairs


def extract_exterior_faces(tets: np.ndarray) -> Tuple[np.ndarray, int]:
    """Extract strictly exterior outward-oriented triangular faces (F_ext, 3) and verify manifold conformity."""
    ext_faces, n_int, _ = _analyze_faces_and_dual_graph(tets)
    return ext_faces, n_int


def _validate_boundary_2manifold(ext_faces: np.ndarray) -> None:
    """Verify the exterior triangular surface is a closed orientable 2-manifold (no pinched edges/vertices)."""
    n_f = int(ext_faces.shape[0])
    # 3 directed half-edges per exterior triangle
    u = np.concatenate([ext_faces[:, 0], ext_faces[:, 1], ext_faces[:, 2]])
    v = np.concatenate([ext_faces[:, 1], ext_faces[:, 2], ext_faces[:, 0]])
    e_min = np.minimum(u, v)
    e_max = np.maximum(u, v)
    dir_sign = np.where(u < v, 1, -1).astype(np.int8)

    order = np.lexsort((e_max, e_min))
    em0 = e_min[order]
    em1 = e_max[order]
    ds = dir_sign[order]

    diff = (em0[1:] != em0[:-1]) | (em1[1:] != em1[:-1])
    starts = np.concatenate(([0], np.flatnonzero(diff) + 1))
    ends = np.concatenate((starts[1:], [em0.size]))
    counts = ends - starts

    if np.any(counts != 2):
        bad = int(starts[int(np.flatnonzero(counts != 2)[0])])
        raise MeshContractError(
            f"Non-manifold or open exterior boundary edge ({int(em0[bad])}, {int(em1[bad])}) "
            f"with incidence count={int(counts[int(np.flatnonzero(counts != 2)[0])])}; expected 2."
        )
    if np.any((ds[starts] + ds[starts + 1]) != 0):
        bad_g = int(np.flatnonzero((ds[starts] + ds[starts + 1]) != 0)[0])
        bad = int(starts[bad_g])
        raise MeshContractError(
            f"Inconsistent exterior surface orientation across boundary edge ({int(em0[bad])}, {int(em1[bad])})."
        )

    # Check vertex umbrella manifoldness: every boundary vertex's incident triangles must form a single cycle
    vert_to_tris: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    f0, f1, f2 = ext_faces[:, 0].tolist(), ext_faces[:, 1].tolist(), ext_faces[:, 2].tolist()
    for a, b, c in zip(f0, f1, f2):
        vert_to_tris[a].append((b, c))
        vert_to_tris[b].append((c, a))
        vert_to_tris[c].append((a, b))

    for vid, links in vert_to_tris.items():
        # In an oriented 2-manifold, link edges (p -> q) around vid form one single closed cycle of length len(links)
        next_map: Dict[int, int] = {}
        for p_n, q_n in links:
            if p_n in next_map:
                raise MeshContractError(f"Non-manifold pinched boundary vertex {vid} (branching vertex link).")
            next_map[p_n] = q_n
        start = links[0][0]
        cur = start
        visited = 0
        while visited < len(links):
            if cur not in next_map:
                raise MeshContractError(f"Open/broken boundary vertex link at vertex {vid}.")
            cur = next_map[cur]
            visited += 1
            if cur == start:
                break
        if visited != len(links) or cur != start:
            raise MeshContractError(
                f"Non-manifold pinched boundary vertex {vid}: incident exterior faces split into multiple umbrellas."
            )


def _aabb_linf_candidates(
    e_min: np.ndarray,
    e_max: np.ndarray,
    f_min: np.ndarray,
    f_max: np.ndarray,
    tol: float,
    *,
    face_tree: Optional[cKDTree] = None,
    max_face_half: Optional[np.ndarray] = None,
    roundoff_guard: Optional[float] = None,
) -> Any:
    """Conservative Chebyshev query for all edge/face boxes passing the original AABB gate.

    If the boxes overlap within tol, each midpoint component differs by at most
    edge_half[axis] + face_half[axis] + tol. The maximum over axes and over all
    face half extents is a conservative scalar L-infinity radius. The floating
    guard only enlarges the broadphase; the unchanged exact AABB and narrowphase
    predicates retain their original tolerances.
    """
    if face_tree is None:
        face_tree = cKDTree(0.5 * (f_min + f_max))
    if max_face_half is None:
        max_face_half = np.max(0.5 * (f_max - f_min), axis=0)
    if roundoff_guard is None:
        scale = max(1.0, *(float(np.max(np.abs(a))) for a in (e_min,e_max,f_min,f_max)))
        roundoff_guard = 64.0 * np.finfo(np.float64).eps * scale
    radius = np.max(0.5 * (e_max - e_min) + max_face_half, axis=1) + tol + roundoff_guard
    if not np.all(np.isfinite(radius)):
        raise MeshContractError("Nonfinite AABB broadphase radius.")
    return face_tree.query_ball_point(0.5 * (e_min + e_max), r=radius, p=np.inf)


def _vertex_penetration_legacy(coords, tets, inv_m, cand_lists, indices, *, index_offset=0):
    """Original barycentric predicate and diagnostic, including operation order."""
    for e in indices:
        cands = cand_lists[e]
        if len(cands) <= 4:
            continue
        t0, t1, t2, t3 = int(tets[e, 0]), int(tets[e, 1]), int(tets[e, 2]), int(tets[e, 3])
        extras = [v for v in cands if v != t0 and v != t1 and v != t2 and v != t3]
        if not extras:
            continue
        pts = coords[extras]
        bary = inv_m[e, 0, :][None, :] + pts @ inv_m[e, 1:4, :]
        if np.any(np.min(bary, axis=1) >= -1.0e-8):
            bad_k = int(np.flatnonzero(np.min(bary, axis=1) >= -1.0e-8)[0])
            raise MeshContractError(
                f"Non-conforming mesh or overlapping tetrahedron: node {extras[bad_k]} lies inside/on "
                f"tetrahedron {e + index_offset} (vertices {[t0, t1, t2, t3]}, bary={bary[bad_k].tolist()})."
            )


def _vertex_penetration_batched(coords, tets, inv_m, cand_lists, *, index_offset=0):
    """Vectorized conservative rejection screen, exact original fallback for borderline pairs.

    The mathematical barycentric dot products use the same matrix coefficients as legacy.
    The screen only excludes a pair when at least one coordinate is below the gate even
    after a conservative IEEE-754 rounding envelope (64 eps times absolute operand products).
    Any possible hit, borderline or nonfinite computation is recomputed by the original
    per-tetrahedron predicate, including its original BLAS call and ordering.
    """
    eps = np.finfo(np.float64).eps
    chunk = 2048
    for start in range(0, len(tets), chunk):
        end = min(start + chunk, len(tets))
        lists = cand_lists[start:end]
        counts = np.fromiter((len(v) for v in lists), dtype=np.int64, count=end-start)
        n = int(np.sum(counts))
        if not n:
            continue
        if n > 250_000:
            _vertex_penetration_legacy(coords, tets, inv_m, cand_lists, range(start,end), index_offset=index_offset)
            continue
        tet_ids = np.repeat(np.arange(start,end,dtype=np.int64), counts)
        node_ids = np.fromiter(chain.from_iterable(lists), dtype=np.int64,count=n)
        mask = np.all(node_ids[:,None] != tets[tet_ids],axis=1)
        tet_ids = tet_ids[mask]
        node_ids = node_ids[mask]
        if not len(tet_ids):
            continue
        pts=coords[node_ids]
        matrix=inv_m[tet_ids,1:4,:]
        offset=inv_m[tet_ids,0,:]
        with np.errstate(over="ignore", invalid="ignore"):
            bary=offset+np.einsum("ni,nij->nj",pts,matrix)
            magnitude=np.abs(offset)+np.einsum("ni,nij->nj",np.abs(pts),np.abs(matrix))
            envelope=64*eps*np.maximum(1.,magnitude)
            upper=bary+envelope
            possible=(~np.all(np.isfinite(upper),axis=1)) | np.all(upper>=-1.0e-8,axis=1)
        if np.any(possible):
            _vertex_penetration_legacy(coords,tets,inv_m,cand_lists,np.unique(tet_ids[possible]),index_offset=index_offset)


def _vertex_penetration_stream(coords, tets, tree, tol_geom):
    """Same 2048-tet blocks and conservative/legacy predicates, lazy input creation.

    Every tetrahedron is checked once in original index order. The per-block
    coordinates, matrix inverse, KD-tree candidates and diagnostic index are
    identical to the corresponding original slice; only their lifetime changes.
    Dense blocks still use the original exact fallback. This bounds concurrent
    stencil/list storage by a block (not by a global pair count for pathological density).
    """
    for start in range(0, len(tets), 2048):
        local = tets[start:start + 2048]
        points = coords[local]
        matrix = np.ones((len(local), 4, 4), dtype=np.float64)
        matrix[:, :, 1:] = points
        inverse = np.linalg.inv(matrix)
        lo = np.min(points, axis=1)
        hi = np.max(points, axis=1)
        mid = 0.5 * (lo + hi)
        rad = 0.5 * np.linalg.norm(hi - lo, axis=1) + tol_geom
        del points, matrix, lo, hi
        candidates = tree.query_ball_point(mid, r=rad)
        _vertex_penetration_batched(coords, local, inverse, candidates, index_offset=start)
        del inverse, mid, rad, candidates


def _validate_geometric_conformity(
    coords: np.ndarray,
    tets: np.ndarray,
    tree: cKDTree,
    median_edge: float,
    *,
    geometry_broadphase: str = "sphere",
    canonical_faces: Optional[np.ndarray] = None,
    native_bvh_layout: str = "original",
) -> None:
    """Detect hanging nodes, vertex-in-tet penetrations, and disjoint-vertex edge-face self-intersections.

    Uses C-accelerated cKDTree spatial filtering + fully vectorized NumPy barycentric and
    Moller-Trumbore segment-triangle intersection tests across ALL unique edges and ALL unique faces.
    """
    if geometry_broadphase not in ("sphere", "aabb_linf", "sphere_batched", "native_batched", "native_lexsort", "native_lifetimes", "native_reuse_faces", "native_stream_faces", "native_stream_lifetimes", "native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream"):
        raise ValueError(f"Unknown geometry broadphase: {geometry_broadphase}")
    if native_bvh_layout not in ("original","indexed_owned","borrowed","packed64","packed_direct","mesh_direct") or (native_bvh_layout != "original" and not geometry_broadphase.startswith("native_")):
        raise ValueError("Invalid native BVH layout for geometry mode.")
    lowmem = geometry_broadphase in ("native_lifetimes", "native_reuse_faces", "native_stream_faces", "native_stream_lifetimes", "native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream")
    if native_bvh_layout in ("packed_direct","mesh_direct") and not lowmem:
        raise ValueError("Direct layouts require a low-memory native geometry mode.")
    lex = geometry_broadphase in ("native_lexsort", "native_lifetimes", "native_reuse_faces", "native_stream_faces", "native_stream_lifetimes", "native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream")
    n_tets = int(tets.shape[0])
    tol_geom = 1.0e-9 * max(median_edge, 1.0)
    if geometry_broadphase in ("native_stream_faces", "native_stream_lifetimes", "native_compact_partition", "native_stream_quality"):
        _vertex_penetration_stream(coords, tets, tree, tol_geom)
    else:
        p = coords[tets]  # (E, 4, 3)

        # 1. Exact barycentric check: no non-incident node may lie inside/on any tetrahedron
        #    (catches hanging nodes on faces/edges AND penetrating vertices).
        m_ref = np.ones((n_tets, 4, 4), dtype=np.float64)
        m_ref[:, :, 1:] = p
        inv_m = np.linalg.inv(m_ref)

        tet_min = np.min(p, axis=1)
        tet_max = np.max(p, axis=1)
        tet_mid = 0.5 * (tet_min + tet_max)
        tet_rad = 0.5 * np.linalg.norm(tet_max - tet_min, axis=1) + tol_geom
        if lowmem:
            del p, m_ref, tet_min, tet_max
        cand_lists = tree.query_ball_point(tet_mid, r=tet_rad)

        if geometry_broadphase in ("sphere_batched", "native_batched", "native_lexsort", "native_lifetimes", "native_reuse_faces", "native_stream_faces", "native_stream_lifetimes", "native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream"):
            _vertex_penetration_batched(coords, tets, inv_m, cand_lists)
        else:
            _vertex_penetration_legacy(coords, tets, inv_m, cand_lists, range(n_tets))
        if lowmem:
            del inv_m, cand_lists, tet_mid, tet_rad

    # 2. Vectorized disjoint-vertex edge-vs-face intersection check across ALL unique edges and unique faces.
    all_e = np.empty((6 * n_tets, 2), dtype=np.int64)
    for idx_e, (a, b) in enumerate(_TET_LOCAL_EDGES):
        sl = slice(idx_e * n_tets, (idx_e + 1) * n_tets)
        all_e[sl, 0] = np.minimum(tets[:, a], tets[:, b])
        all_e[sl, 1] = np.maximum(tets[:, a], tets[:, b])
    if lex:
        from .topology_unique import canonical_unique
        u_edges = canonical_unique(all_e)
    else:
        u_edges = np.unique(all_e, axis=0)

    if lowmem:
        del all_e
    if geometry_broadphase in ("native_reuse_faces", "native_stream_faces", "native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream") and canonical_faces is not None:
        # The validated face partition contains every canonical tetrahedral face.
        u_faces = canonical_faces
    else:
        all_f = np.empty((4 * n_tets, 3), dtype=np.int64)
        for idx_f, (a, b, c) in enumerate(OUTWARD_TET_FACES):
            sl = slice(idx_f * n_tets, (idx_f + 1) * n_tets)
            all_f[sl, 0] = tets[:, a]
            all_f[sl, 1] = tets[:, b]
            all_f[sl, 2] = tets[:, c]
        if lex:
            u_faces = canonical_unique(np.sort(all_f, axis=1))
        else:
            u_faces = np.unique(np.sort(all_f, axis=1), axis=0)

        if lowmem:
            del all_f

    ep0 = coords[u_edges[:, 0]]
    ep1 = coords[u_edges[:, 1]]
    e_min = np.minimum(ep0, ep1)
    e_max = np.maximum(ep0, ep1)
    if not lowmem:
        e_mid = 0.5 * (ep0 + ep1)
        e_rad = 0.5 * np.linalg.norm(ep1 - ep0, axis=1)

    if native_bvh_layout in ("packed64", "packed_direct", "mesh_direct") and (len(u_faces)>np.iinfo(np.uint32).max or len(coords)>np.iinfo(np.uint32).max):
        native_bvh_layout = "original"
    # Mesh-direct records are constructed from canonical vertex indices and
    # original coordinates; narrowphase gathers the same points on demand.
    if native_bvh_layout != "mesh_direct":
        fp = coords[u_faces]  # (Nf, 3, 3)
    # Direct packed layouts construct exact extrema in native records.
    if native_bvh_layout not in ("packed_direct","mesh_direct"):
        f_min = np.min(fp, axis=1)
        f_max = np.max(fp, axis=1)
    if not lowmem:
        f_mid = 0.5 * (f_min + f_max)
        f_rad = 0.5 * np.linalg.norm(f_max - f_min, axis=1)
        max_f_rad = float(np.max(f_rad))

    def edge_face_candidates():
        if geometry_broadphase in ("native_batched", "native_lexsort", "native_lifetimes", "native_reuse_faces", "native_stream_faces", "native_stream_lifetimes", "native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream"):
            from .native_aabb import NativeFaceHierarchy, CompactFaceHierarchy, PackedDirectFaceHierarchy, PackedMeshFaceHierarchy
            if native_bvh_layout == "mesh_direct":
                hierarchy = PackedMeshFaceHierarchy(coords, u_faces)
            elif native_bvh_layout == "packed_direct":
                hierarchy = PackedDirectFaceHierarchy(fp, u_faces)
            elif native_bvh_layout == "original":
                hierarchy = NativeFaceHierarchy(f_min, f_max, u_faces)
            else:
                if native_bvh_layout == "borrowed":
                    # f_min/f_max and the canonical partition are private arrays.
                    # They have no subsequent writers; borrow only canonical owned buffers.
                    for arr in (f_min, f_max, u_faces):
                        arr.setflags(write=False)
                hierarchy = CompactFaceHierarchy(f_min, f_max, u_faces, layout=native_bvh_layout)
            with hierarchy:
                yield from hierarchy.iter_query(e_min, e_max, u_edges, tol_geom)
            return
        face_tree = cKDTree(f_mid)
        if geometry_broadphase == "aabb_linf":
            max_face_half = np.max(0.5 * (f_max - f_min), axis=0)
            roundoff_guard = 64.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(coords))))
        # Process edges in chunks so memory stays tiny even on 10k-DOF meshes
        chunk_size = 4096
        n_edges = int(u_edges.shape[0])
        for start in range(0, n_edges, chunk_size):
            end = min(start + chunk_size, n_edges)
            if geometry_broadphase == "aabb_linf":
                nbrs = _aabb_linf_candidates(
                    e_min[start:end], e_max[start:end], f_min, f_max, tol_geom,
                    face_tree=face_tree, max_face_half=max_face_half, roundoff_guard=roundoff_guard,
                )
            else:
                nbrs = face_tree.query_ball_point(e_mid[start:end], r=e_rad[start:end] + max_f_rad + tol_geom)
            counts = np.fromiter((len(lst) for lst in nbrs), dtype=np.int64, count=end - start)
            total_pairs = int(np.sum(counts))
            if total_pairs == 0:
                continue
            e_idx = np.repeat(np.arange(start, end, dtype=np.int64), counts)
            if geometry_broadphase == "sphere_batched":
                f_idx = np.fromiter(chain.from_iterable(nbrs), dtype=np.int64, count=total_pairs)
            else:
                f_idx = np.concatenate([np.asarray(lst, dtype=np.int64) for lst in nbrs if lst])

            # Fast vectorized AABB overlap filter
            aabb_ok = (
                (e_max[e_idx, 0] >= f_min[f_idx, 0] - tol_geom)
                & (f_max[f_idx, 0] >= e_min[e_idx, 0] - tol_geom)
                & (e_max[e_idx, 1] >= f_min[f_idx, 1] - tol_geom)
                & (f_max[f_idx, 1] >= e_min[e_idx, 1] - tol_geom)
                & (e_max[e_idx, 2] >= f_min[f_idx, 2] - tol_geom)
                & (f_max[f_idx, 2] >= e_min[e_idx, 2] - tol_geom)
            )
            if not np.any(aabb_ok):
                continue
            e_idx = e_idx[aabb_ok]
            f_idx = f_idx[aabb_ok]

            yield e_idx, f_idx

    for e_idx, f_idx in edge_face_candidates():
        # Vertex-disjoint filter (edges touching a triangle vertex cannot properly cross that triangle)
        ev0 = u_edges[e_idx, 0]
        ev1 = u_edges[e_idx, 1]
        fv0 = u_faces[f_idx, 0]
        fv1 = u_faces[f_idx, 1]
        fv2 = u_faces[f_idx, 2]
        disjoint = (
            (ev0 != fv0) & (ev0 != fv1) & (ev0 != fv2)
            & (ev1 != fv0) & (ev1 != fv1) & (ev1 != fv2)
        )
        if not np.any(disjoint):
            continue
        e_idx = e_idx[disjoint]
        f_idx = f_idx[disjoint]

        # Vectorized Moller-Trumbore segment-triangle intersection test
        p0 = ep0[e_idx]
        d = ep1[e_idx] - p0
        if native_bvh_layout == "mesh_direct":
            t0 = coords[u_faces[f_idx, 0]]
            e1 = coords[u_faces[f_idx, 1]] - t0
            e2 = coords[u_faces[f_idx, 2]] - t0
        else:
            t0 = fp[f_idx, 0, :]
            e1 = fp[f_idx, 1, :] - t0
            e2 = fp[f_idx, 2, :] - t0
        h = np.cross(d, e2)
        det = np.einsum("ki,ki->k", e1, h)
        non_par = np.abs(det) > 1.0e-12 * (median_edge ** 3 + 1.0e-18)
        if not np.any(non_par):
            continue
        e_idx = e_idx[non_par]
        f_idx = f_idx[non_par]
        p0 = p0[non_par]
        d = d[non_par]
        t0 = t0[non_par]
        e1 = e1[non_par]
        e2 = e2[non_par]
        h = h[non_par]
        inv_det = 1.0 / det[non_par]

        s = p0 - t0
        u = inv_det * np.einsum("ki,ki->k", s, h)
        ok_u = (u >= -1.0e-9) & (u <= 1.0 + 1.0e-9)
        if not np.any(ok_u):
            continue
        q = np.cross(s[ok_u], e1[ok_u])
        v = inv_det[ok_u] * np.einsum("ki,ki->k", d[ok_u], q)
        u_sub = u[ok_u]
        ok_v = (v >= -1.0e-9) & (u_sub + v <= 1.0 + 1.0e-9)
        if not np.any(ok_v):
            continue
        t_param = inv_det[ok_u][ok_v] * np.einsum("ki,ki->k", e2[ok_u][ok_v], q[ok_v])
        hit = (t_param >= -1.0e-9) & (t_param <= 1.0 + 1.0e-9)
        if np.any(hit):
            hit_pos = int(np.flatnonzero(hit)[0])
            bad_e = int(e_idx[ok_u][ok_v][hit_pos])
            bad_f = int(f_idx[ok_u][ok_v][hit_pos])
            raise MeshContractError(
                f"Self-intersecting mesh detected: edge {u_edges[bad_e].tolist()} intersects "
                f"vertex-disjoint face {u_faces[bad_f].tolist()}."
            )


def _compute_tet_quality_metrics(coords: np.ndarray, tets: np.ndarray, vols: np.ndarray) -> Dict[str, float]:
    """Compute textbook tetrahedral radius ratio (3*r_in/r_circ), edge lengths, and dihedral angles."""
    p = coords[tets]  # (E, 4, 3)
    p0, p1, p2, p3 = p[:, 0, :], p[:, 1, :], p[:, 2, :], p[:, 3, :]

    e01, e02, e03 = p1 - p0, p2 - p0, p3 - p0
    e12, e13, e23 = p2 - p1, p3 - p1, p3 - p2

    l01 = np.linalg.norm(e01, axis=1)
    l02 = np.linalg.norm(e02, axis=1)
    l03 = np.linalg.norm(e03, axis=1)
    l12 = np.linalg.norm(e12, axis=1)
    l13 = np.linalg.norm(e13, axis=1)
    l23 = np.linalg.norm(e23, axis=1)
    all_l = np.stack([l01, l02, l03, l12, l13, l23], axis=1)
    min_edge = float(np.min(all_l))
    max_edge = float(np.max(all_l))
    med_edge = float(np.median(all_l))

    n3 = np.cross(e02, e01)
    n2 = np.cross(e01, e03)
    n1 = np.cross(e03, e02)
    n0 = np.cross(e12, e13)

    a3 = 0.5 * np.linalg.norm(n3, axis=1)
    a2 = 0.5 * np.linalg.norm(n2, axis=1)
    a1 = 0.5 * np.linalg.norm(n1, axis=1)
    a0 = 0.5 * np.linalg.norm(n0, axis=1)
    surf_area = a0 + a1 + a2 + a3
    if np.any(surf_area <= 0.0):
        raise MeshContractError("Degenerate tetrahedron with zero surface area.")

    r_in = 3.0 * vols / surf_area
    num_vec = (
        (l03 * l03)[:, None] * np.cross(e01, e02)
        + (l02 * l02)[:, None] * np.cross(e03, e01)
        + (l01 * l01)[:, None] * np.cross(e02, e03)
    )
    r_circ = np.linalg.norm(num_vec, axis=1) / (12.0 * vols)
    radius_ratio = np.where(r_circ > 0.0, 3.0 * r_in / r_circ, 0.0)

    u_normals = [
        n0 / np.maximum(2.0 * a0[:, None], 1e-30),
        n1 / np.maximum(2.0 * a1[:, None], 1e-30),
        n2 / np.maximum(2.0 * a2[:, None], 1e-30),
        n3 / np.maximum(2.0 * a3[:, None], 1e-30),
    ]
    dihedrals = []
    for i in range(4):
        for j in range(i + 1, 4):
            cos_th = np.clip(-np.einsum("ek,ek->e", u_normals[i], u_normals[j]), -1.0, 1.0)
            dihedrals.append(np.degrees(np.arccos(cos_th)))
    all_dih = np.stack(dihedrals, axis=1)

    return {
        "min_edge_length_m": min_edge,
        "median_edge_length_m": med_edge,
        "max_edge_length_m": max_edge,
        "edge_ratio_max_min": float(max_edge / max(min_edge, 1e-30)),
        "min_radius_ratio": float(np.min(radius_ratio)),
        "p05_radius_ratio": float(np.percentile(radius_ratio, 5)),
        "median_radius_ratio": float(np.median(radius_ratio)),
        "min_dihedral_deg": float(np.min(all_dih)),
        "max_dihedral_deg": float(np.max(all_dih)),
    }


def _tet_quality_block(coords: np.ndarray, tets: np.ndarray, vols: np.ndarray):
    """Same rowwise FP64 primitives as the reference; no global reduction here."""
    p = coords[tets]  # (E, 4, 3)
    p0, p1, p2, p3 = p[:, 0, :], p[:, 1, :], p[:, 2, :], p[:, 3, :]

    e01, e02, e03 = p1 - p0, p2 - p0, p3 - p0
    e12, e13, e23 = p2 - p1, p3 - p1, p3 - p2

    l01 = np.linalg.norm(e01, axis=1)
    l02 = np.linalg.norm(e02, axis=1)
    l03 = np.linalg.norm(e03, axis=1)
    l12 = np.linalg.norm(e12, axis=1)
    l13 = np.linalg.norm(e13, axis=1)
    l23 = np.linalg.norm(e23, axis=1)
    all_l = np.stack([l01, l02, l03, l12, l13, l23], axis=1)

    n3 = np.cross(e02, e01)
    n2 = np.cross(e01, e03)
    n1 = np.cross(e03, e02)
    n0 = np.cross(e12, e13)

    a3 = 0.5 * np.linalg.norm(n3, axis=1)
    a2 = 0.5 * np.linalg.norm(n2, axis=1)
    a1 = 0.5 * np.linalg.norm(n1, axis=1)
    a0 = 0.5 * np.linalg.norm(n0, axis=1)
    surf_area = a0 + a1 + a2 + a3
    if np.any(surf_area <= 0.0):
        raise MeshContractError("Degenerate tetrahedron with zero surface area.")

    r_in = 3.0 * vols / surf_area
    num_vec = (
        (l03 * l03)[:, None] * np.cross(e01, e02)
        + (l02 * l02)[:, None] * np.cross(e03, e01)
        + (l01 * l01)[:, None] * np.cross(e02, e03)
    )
    r_circ = np.linalg.norm(num_vec, axis=1) / (12.0 * vols)
    radius_ratio = np.where(r_circ > 0.0, 3.0 * r_in / r_circ, 0.0)

    u_normals = [
        n0 / np.maximum(2.0 * a0[:, None], 1e-30),
        n1 / np.maximum(2.0 * a1[:, None], 1e-30),
        n2 / np.maximum(2.0 * a2[:, None], 1e-30),
        n3 / np.maximum(2.0 * a3[:, None], 1e-30),
    ]
    dihedrals = []
    for i in range(4):
        for j in range(i + 1, 4):
            cos_th = np.clip(-np.einsum("ek,ek->e", u_normals[i], u_normals[j]), -1.0, 1.0)
            dihedrals.append(np.degrees(np.arccos(cos_th)))
    all_dih = np.stack(dihedrals, axis=1)

    return all_l, radius_ratio, float(np.min(all_dih)), float(np.max(all_dih))


def _compute_tet_quality_stream(coords: np.ndarray, tets: np.ndarray, vols: np.ndarray) -> Dict[str, float]:
    """Retain exact global order statistics, stream only per-element temporaries.

    Edge lengths and radius ratios still use the full original arrays (no sampled
    percentile). The extrema of all local dihedral extrema equal the global extrema.
    """
    n = len(tets)
    lengths = np.empty((n, 6), dtype=np.float64)
    radii = np.empty(n, dtype=np.float64)
    min_dih, max_dih = np.inf, -np.inf
    for start in range(0, n, 8192):
        end = min(start + 8192, n)
        block_l, block_r, block_min, block_max = _tet_quality_block(coords, tets[start:end], vols[start:end])
        lengths[start:end] = block_l
        radii[start:end] = block_r
        min_dih = np.minimum(min_dih, block_min)
        max_dih = np.maximum(max_dih, block_max)
    min_edge = float(np.min(lengths))
    max_edge = float(np.max(lengths))
    med_edge = float(np.median(lengths, overwrite_input=True))
    del lengths
    min_radius = float(np.min(radii))
    p05_radius = float(np.percentile(radii, 5, overwrite_input=True))
    median_radius = float(np.median(radii, overwrite_input=True))
    return {
        "min_edge_length_m": min_edge,
        "median_edge_length_m": med_edge,
        "max_edge_length_m": max_edge,
        "edge_ratio_max_min": float(max_edge / max(min_edge, 1e-30)),
        "min_radius_ratio": min_radius,
        "p05_radius_ratio": p05_radius,
        "median_radius_ratio": median_radius,
        "min_dihedral_deg": float(min_dih),
        "max_dihedral_deg": float(max_dih),
    }




def choose_geometry_research_mode(n_tets: int) -> str:
    """Transparent research-only resource route; no case identity or geometry tags.

    Full quality statistics stream in 8192-tet blocks. Use the extra streaming
    machinery only for >=32 such blocks, where fixed batch overhead is amortized
    and the large live-array working set may dominate RSS. Otherwise reuse the
    independently accepted face partition path. This is a prospective size-scoped
    hypothesis, not a promotion of the rejected all-size candidate.
    """
    if type(n_tets) is not int or n_tets < 1:
        raise ValueError("n_tets must be a positive integer")
    return "native_stream_quality" if n_tets >= 32 * 8192 else "native_reuse_faces"


def choose_native_bvh_research_layout(n_tets: int) -> str:
    """Reuse the already validated resource-route boundary, not a new fit.

    Large jobs select mesh-direct Native BVH only; small jobs retain exact
    original layout. Candidate eligibility is evaluated on a new scoped holdout.
    """
    return "mesh_direct" if choose_geometry_research_mode(n_tets) == "native_stream_quality" else "original"


def validate_explicit_mesh_problem(
    problem: ExplicitMeshProblem,
    *,
    allow_zero_load: bool = False,
    check_geometric_intersections: bool = True,
    geometry_broadphase: str = "sphere",
) -> MeshQualityReport:
    """Strictly validate an ExplicitMeshProblem without silently repairing corrupted geometry."""
    coords = problem.coordinates_m
    tets = problem.tetra_cells
    clamped = problem.clamped_nodes
    forces = problem.nodal_peak_forces_n

    # 1. Shapes and finiteness
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] < 4:
        raise MeshContractError(f"coordinates_m must have shape (N>=4, 3), got {coords.shape}.")
    if not np.all(np.isfinite(coords)):
        raise MeshContractError("coordinates_m contains NaN or Inf.")

    n_nodes = int(coords.shape[0])
    if tets.ndim != 2 or tets.shape[1] != 4 or tets.shape[0] < 1:
        raise MeshContractError(f"tetra_cells must have shape (E>=1, 4), got {tets.shape}.")
    n_tets = int(tets.shape[0])
    native_bvh_layout = "original"
    layouts = {"native_resource_indexed": "indexed_owned", "native_resource_borrowed": "borrowed", "native_resource_packed": "packed64", "native_resource_direct": "packed_direct", "native_resource_mesh_direct": "mesh_direct"}
    if geometry_broadphase == "native_resource_mesh_scoped":
        native_bvh_layout = choose_native_bvh_research_layout(n_tets)
        geometry_broadphase = choose_geometry_research_mode(n_tets)
    elif geometry_broadphase in layouts:
        native_bvh_layout = layouts[geometry_broadphase]
        geometry_broadphase = choose_geometry_research_mode(n_tets)
    elif geometry_broadphase == "native_resource_route":
        geometry_broadphase = choose_geometry_research_mode(n_tets)

    if clamped.ndim != 1 or clamped.shape[0] != n_nodes:
        raise MeshContractError(f"clamped_nodes must have shape ({n_nodes},), got {clamped.shape}.")
    if forces.ndim != 2 or forces.shape != (n_nodes, 3):
        raise MeshContractError(f"nodal_peak_forces_n must have shape ({n_nodes}, 3), got {forces.shape}.")
    if not np.all(np.isfinite(forces)):
        raise MeshContractError("nodal_peak_forces_n contains NaN or Inf.")

    # 2. Material scalar ranges
    e_pa = float(problem.youngs_modulus_pa)
    nu = float(problem.poissons_ratio)
    if not math.isfinite(e_pa) or e_pa <= 0.0:
        raise MeshContractError(f"youngs_modulus_pa must be finite and > 0, got {e_pa}.")
    if not math.isfinite(nu) or not (-0.5 < nu < 0.49):
        raise MeshContractError(f"poissons_ratio must be finite and in (-0.5, 0.49), got {nu}.")

    # 3. Fixed load schedule
    sched = problem.load_schedule
    if len(sched) < 2:
        raise MeshContractError(f"load_schedule must contain at least 2 entries, got {len(sched)}.")
    if any(not math.isfinite(g) for g in sched):
        raise MeshContractError("load_schedule contains NaN or Inf.")
    if abs(sched[0]) > 0.0:
        raise MeshContractError(f"load_schedule must start at exactly 0.0, got {sched[0]}.")
    for k in range(1, len(sched)):
        if sched[k] <= sched[k - 1]:
            raise MeshContractError(
                f"load_schedule must be strictly increasing; entry {k} ({sched[k]}) <= entry {k-1} ({sched[k-1]})."
            )

    # 4. Valid indices, distinct vertices per tet, no orphan nodes
    if int(np.min(tets)) < 0 or int(np.max(tets)) >= n_nodes:
        raise MeshContractError(
            f"tetra_cells contains out-of-range node indices: min={int(np.min(tets))}, max={int(np.max(tets))}, N={n_nodes}."
        )
    dup_in_tet = (
        (tets[:, 0] == tets[:, 1])
        | (tets[:, 0] == tets[:, 2])
        | (tets[:, 0] == tets[:, 3])
        | (tets[:, 1] == tets[:, 2])
        | (tets[:, 1] == tets[:, 3])
        | (tets[:, 2] == tets[:, 3])
    )
    if np.any(dup_in_tet):
        bad_e = int(np.flatnonzero(dup_in_tet)[0])
        raise MeshContractError(f"Tetrahedron {bad_e} has repeated vertex indices: {tets[bad_e].tolist()}.")

    touched = np.zeros(n_nodes, dtype=np.bool_)
    touched[tets.ravel()] = True
    if not np.all(touched):
        n_orphan = int(np.sum(~touched))
        raise MeshContractError(f"Mesh contains {n_orphan} unreferenced/orphan node(s) not belonging to any tetrahedron.")

    # 5. Distinct node coordinates (reject coincident/duplicate nodes)
    bbox_diag = float(np.linalg.norm(np.max(coords, axis=0) - np.min(coords, axis=0)))
    if bbox_diag <= 0.0:
        raise MeshContractError("Degenerate mesh with zero bounding-box diameter.")
    tree = cKDTree(coords)
    dists, _ = tree.query(coords, k=2)
    min_node_dist = float(np.min(dists[:, 1]))
    if min_node_dist <= MIN_NODE_DIST_REL_REJECT * bbox_diag:
        raise MeshContractError(
            f"Mesh contains duplicate/coincident nodes: min pairwise distance={min_node_dist:.3e} m "
            f"(bbox_diag={bbox_diag:.3e} m)."
        )

    # 6. No repeated/duplicate elements (even under vertex permutation)
    sorted_tets = np.sort(tets, axis=1)
    lowmem = geometry_broadphase in ("native_lifetimes", "native_reuse_faces", "native_stream_faces", "native_stream_lifetimes", "native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream")
    if geometry_broadphase in ("native_lexsort", "native_lifetimes", "native_reuse_faces", "native_stream_faces", "native_stream_lifetimes", "native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream"):
        from .topology_unique import canonical_unique
        uniq_tets = canonical_unique(sorted_tets)
    else:
        uniq_tets = np.unique(sorted_tets, axis=0)
    if uniq_tets.shape[0] != n_tets:
        raise MeshContractError(
            f"Mesh contains {n_tets - int(uniq_tets.shape[0])} repeated/duplicate tetrahedral element(s)."
        )

    if lowmem:
        del sorted_tets, uniq_tets, touched, dup_in_tet, dists

    # 7. Strictly positive signed volume (NO silent repair!)
    vols = compute_signed_tet_volumes(coords, tets)
    min_vol = float(np.min(vols))
    max_vol = float(np.max(vols))
    if min_vol < 0.0:
        n_neg = int(np.sum(vols < 0.0))
        raise MeshContractError(
            f"Inverted tetrahedra detected: {n_neg}/{n_tets} have negative signed volume (min={min_vol:.3e} m^3). "
            "Validation does not silently reorient corrupted meshes."
        )
    if min_vol == 0.0 or min_vol <= MIN_REL_VOLUME_REJECT * float(np.mean(vols)):
        raise MeshContractError(
            f"Zero or numerically degenerate tetrahedron volume: min={min_vol:.3e} m^3, mean={float(np.mean(vols)):.3e} m^3."
        )
    total_vol = float(np.sum(vols))

    # 8. Conforming interior faces, dual face-connected components, and closed 2-manifold exterior boundary
    canonical_faces = None
    if geometry_broadphase in ("native_compact_partition", "native_stream_quality", "native_compact_nostream", "native_quality_nostream"):
        if check_geometric_intersections:
            ext_faces, _, dual_pairs, canonical_faces = _analyze_faces_compact(tets, return_canonical=True)
        else:
            ext_faces, _, dual_pairs = _analyze_faces_compact(tets)
    elif geometry_broadphase in ("native_reuse_faces", "native_stream_faces") and check_geometric_intersections:
        ext_faces, _, dual_pairs, canonical_faces = _analyze_faces_and_dual_graph(tets, return_canonical=True)
    else:
        ext_faces, _, dual_pairs = _analyze_faces_and_dual_graph(tets)
    if ext_faces.shape[0] < 4:
        raise MeshContractError(f"Invalid exterior boundary with only {ext_faces.shape[0]} faces.")

    if n_tets == 1:
        n_face_comp = 1
    else:
        if dual_pairs.shape[0] == 0:
            n_face_comp = n_tets
        else:
            dual_adj = sparse.coo_matrix(
                (np.ones(dual_pairs.shape[0], dtype=np.int8), (dual_pairs[:, 0], dual_pairs[:, 1])),
                shape=(n_tets, n_tets),
            )
            dual_adj = dual_adj + dual_adj.T
            n_face_comp, _ = connected_components(dual_adj, directed=False, return_labels=True)
    if n_face_comp != 1:
        raise MeshContractError(
            f"Mechanically disconnected or hinge/point-connected mesh detected: "
            f"{n_face_comp} face-connected tetrahedral components (point/edge-only connections leave rigid-body mechanisms)."
        )

    if lowmem:
        del dual_pairs
        if n_tets > 1 and n_face_comp == 1:
            del dual_adj
    _validate_boundary_2manifold(ext_faces)

    fp = coords[ext_faces]
    origin = np.mean(coords, axis=0)
    fp0 = fp[:, 0, :] - origin
    fp1 = fp[:, 1, :] - origin
    fp2 = fp[:, 2, :] - origin
    bnd_vol = float(np.sum(np.einsum("fi,fi->f", np.cross(fp0, fp1), fp2)) / 6.0)
    bnd_vol_rel_err = abs(bnd_vol - total_vol) / max(abs(total_vol), 1e-30)
    if bnd_vol_rel_err > MAX_BOUNDARY_VOL_REL_ERR:
        raise MeshContractError(
            f"Boundary-to-volume consistency check failed: sum(V_e)={total_vol:.6e}, "
            f"boundary_vol={bnd_vol:.6e}, rel_err={bnd_vol_rel_err:.3e}."
        )

    if lowmem:
        del fp, fp0, fp1, fp2

    # 9. Geometric quality metrics and degeneracy gate
    if geometry_broadphase in ("native_stream_quality", "native_quality_nostream"):
        q = _compute_tet_quality_stream(coords, tets, vols)
    else:
        q = _compute_tet_quality_metrics(coords, tets, vols)
    if q["min_radius_ratio"] < MIN_RADIUS_RATIO_REJECT:
        raise MeshContractError(
            f"Severely degenerate sliver tetrahedron: min_radius_ratio={q['min_radius_ratio']:.3e} < {MIN_RADIUS_RATIO_REJECT:.1e}."
        )

    # 10. Geometric conformity: reject hanging nodes, vertex-in-tet penetrations, and self-intersections
    if check_geometric_intersections:
        _validate_geometric_conformity(coords, tets, tree, q["median_edge_length_m"],
                                      geometry_broadphase=geometry_broadphase, canonical_faces=canonical_faces, native_bvh_layout=native_bvh_layout)
    if lowmem:
        del canonical_faces, vols

    # 11. Node-graph connected components and rigid-body support validation
    edges_i = []
    edges_j = []
    for a, b in _TET_LOCAL_EDGES:
        edges_i.append(tets[:, a])
        edges_j.append(tets[:, b])
    ei = np.concatenate(edges_i)
    ej = np.concatenate(edges_j)
    adj = sparse.coo_matrix((np.ones(ei.size, dtype=np.int8), (ei, ej)), shape=(n_nodes, n_nodes))
    adj = adj + adj.T
    n_comp, comp_labels = connected_components(adj, directed=False, return_labels=True)
    if n_comp != 1:
        comp_summary = []
        for c in range(n_comp):
            c_mask = comp_labels == c
            comp_summary.append(f"comp{c}:nodes={int(np.sum(c_mask))},clamped={int(np.sum(c_mask & clamped))}")
        raise MeshContractError(f"Disconnected mesh detected ({n_comp} components): " + "; ".join(comp_summary))

    n_clamped = int(np.sum(clamped))
    n_free = n_nodes - n_clamped
    if n_free < 1:
        raise MeshContractError("All nodes are clamped; zero free DOFs remain.")
    if n_clamped < 3:
        raise MeshContractError(
            f"Insufficient support: whole-node clamping requires at least 3 non-collinear clamped nodes to constrain "
            f"all 6 rigid-body modes, got {n_clamped}."
        )
    clamped_pts = coords[clamped]
    centered = clamped_pts - np.mean(clamped_pts, axis=0, keepdims=True)
    svals = np.linalg.svd(centered, compute_uv=False)
    tol_rank = 1.0e-8 * bbox_diag
    support_rank = int(np.sum(svals > tol_rank))
    if support_rank < 2:
        raise MeshContractError(
            f"Underconstrained support: clamped nodes are collinear/coincident (singular values={svals.tolist()}), "
            "leaving unconstrained rigid-body rotation mode(s)."
        )

    # 12. Nonzero load check (unless allow_zero_load=True for verification-only zero-load fixture)
    free_force_norm = float(np.linalg.norm(forces[~clamped]))
    total_force_norm = float(np.linalg.norm(forces.sum(axis=0)))
    if not allow_zero_load:
        if free_force_norm <= 1.0e-15:
            raise MeshContractError(
                "Zero load on free DOFs: nodal_peak_forces_n must apply nonzero force on at least one free node."
            )

    # 13. Explicit quality diagnostics warnings
    warnings: List[str] = []
    vol_ratio = max_vol / max(min_vol, 1e-30)
    if q["min_radius_ratio"] < WARN_MIN_RADIUS_RATIO:
        warnings.append(f"low_min_radius_ratio:{q['min_radius_ratio']:.4f}")
    if q["min_dihedral_deg"] < WARN_MIN_DIHEDRAL_DEG:
        warnings.append(f"small_min_dihedral_deg:{q['min_dihedral_deg']:.2f}")
    if q["max_dihedral_deg"] > WARN_MAX_DIHEDRAL_DEG:
        warnings.append(f"large_max_dihedral_deg:{q['max_dihedral_deg']:.2f}")
    if vol_ratio > WARN_VOLUME_RATIO:
        warnings.append(f"strong_volume_grading:{vol_ratio:.1f}")

    return MeshQualityReport(
        n_nodes=n_nodes,
        n_tets=n_tets,
        n_clamped_nodes=n_clamped,
        n_free_nodes=n_free,
        n_free_dofs=3 * n_free,
        n_boundary_faces=int(ext_faces.shape[0]),
        n_connected_components=int(n_comp),
        n_face_connected_components=int(n_face_comp),
        clamped_support_rank=support_rank,
        total_volume_m3=total_vol,
        boundary_volume_rel_err=float(bnd_vol_rel_err),
        min_tet_volume_m3=min_vol,
        max_tet_volume_m3=max_vol,
        volume_ratio_max_min=float(vol_ratio),
        min_edge_length_m=q["min_edge_length_m"],
        max_edge_length_m=q["max_edge_length_m"],
        edge_ratio_max_min=q["edge_ratio_max_min"],
        min_radius_ratio=q["min_radius_ratio"],
        p05_radius_ratio=q["p05_radius_ratio"],
        median_radius_ratio=q["median_radius_ratio"],
        min_dihedral_deg=q["min_dihedral_deg"],
        max_dihedral_deg=q["max_dihedral_deg"],
        total_peak_force_n=total_force_norm,
        free_peak_force_norm_n=free_force_norm,
        quality_warnings=tuple(warnings),
    )


@dataclass
class SolverOutput:
    """Standard solver output contract across baselines, general-mesh v0.4 incumbent, and future candidates."""

    method: str
    reported_converged: bool
    u_m: Optional[np.ndarray]                    # (len(load_schedule), N, 3) float64
    reaction_forces_n: Optional[np.ndarray]      # (len(load_schedule), N, 3) float64
    total_iters: int
    total_cutbacks: int
    total_substeps: int
    total_ls_evals: int
    rejected_initial_guesses: int
    setup_ms: float
    assembly_ms: float
    linear_solve_ms: float
    residual_ls_ms: float
    total_wall_ms: float
    failure_reason: Optional[str] = None
    timed_out: bool = False
    memory_exceeded: bool = False
    step_iters: Optional[List[int]] = None
    extra_meta: Optional[Dict[str, Any]] = None
