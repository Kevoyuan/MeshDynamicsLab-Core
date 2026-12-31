"""Public solver-research case schema, settings, outputs, and dev-only manifest generator."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy

SCHEMA_VERSION_V04_M0 = "solver_research_v04_m0_1.0.0"
DEV_SEED_NAMESPACE = 4099  # Strictly distinct from v0.1 (2026), v0.2 (2037), v0.3 (3047)

# Fixed legacy files whose SHA-256 hashes must remain untouched
LEGACY_PROTECTED_FILES: Tuple[str, ...] = (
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
)


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def snapshot_legacy_hashes(repo_root: Union[str, Path] = ".") -> Dict[str, str]:
    root = Path(repo_root)
    out: Dict[str, str] = {}
    for rel in LEGACY_PROTECTED_FILES:
        p = root / rel
        if p.exists():
            out[rel] = sha256_file(p)
        else:
            out[rel] = "MISSING"
    return out


def verify_legacy_hashes(expected: Dict[str, str], repo_root: Union[str, Path] = ".") -> List[str]:
    actual = snapshot_legacy_hashes(repo_root)
    mismatches = []
    for k, exp in expected.items():
        if actual.get(k) != exp:
            mismatches.append(f"{k}: expected={exp}, actual={actual.get(k)}")
    return mismatches


def machine_metadata(num_threads: int = 2) -> Dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count(),
        "num_threads_configured": int(num_threads),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "dtype": "float64",
    }


@dataclass(frozen=True)
class SolverSettings:
    """Fixed numerical tolerances and controls passed identically to every solver."""

    num_increments: int = 12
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
    num_threads: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CouponCase:
    """Pure physical specification passed to solve(case, settings) — NO reference outputs or labels."""

    case_id: str
    tier: str
    group: str
    seed: int
    beam_size_m: Tuple[float, float, float]
    mesh_dims: Tuple[int, int, int]
    youngs_modulus_pa: float
    poissons_ratio: float
    peak_force_n: float
    force_direction: Tuple[float, float, float]
    support_type: str = "cantilever_x0_clamped"

    def anonymize_for_solver(self) -> "CouponCase":
        """Strip case_id, tier, group, and seed so solvers see ONLY physical inputs."""
        return CouponCase(
            case_id="anon",
            tier="anon",
            group="anon",
            seed=0,
            beam_size_m=self.beam_size_m,
            mesh_dims=self.mesh_dims,
            youngs_modulus_pa=self.youngs_modulus_pa,
            poissons_ratio=self.poissons_ratio,
            peak_force_n=self.peak_force_n,
            force_direction=self.force_direction,
            support_type=self.support_type,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "tier": self.tier,
            "group": self.group,
            "seed": int(self.seed),
            "beam_size_m": [float(x) for x in self.beam_size_m],
            "mesh_dims": [int(x) for x in self.mesh_dims],
            "youngs_modulus_pa": float(self.youngs_modulus_pa),
            "poissons_ratio": float(self.poissons_ratio),
            "peak_force_n": float(self.peak_force_n),
            "force_direction": [float(x) for x in self.force_direction],
            "support_type": self.support_type,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CouponCase":
        return cls(
            case_id=str(d["case_id"]),
            tier=str(d["tier"]),
            group=str(d["group"]),
            seed=int(d["seed"]),
            beam_size_m=(float(d["beam_size_m"][0]), float(d["beam_size_m"][1]), float(d["beam_size_m"][2])),
            mesh_dims=(int(d["mesh_dims"][0]), int(d["mesh_dims"][1]), int(d["mesh_dims"][2])),
            youngs_modulus_pa=float(d["youngs_modulus_pa"]),
            poissons_ratio=float(d["poissons_ratio"]),
            peak_force_n=float(d["peak_force_n"]),
            force_direction=(float(d["force_direction"][0]), float(d["force_direction"][1]), float(d["force_direction"][2])),
            support_type=str(d.get("support_type", "cantilever_x0_clamped")),
        )


@dataclass
class SolverOutput:
    """Standard return contract for every baseline and future candidate solver."""

    method: str
    reported_converged: bool
    u_m: Optional[np.ndarray]                    # (num_increments+1, N, 3) float64
    reaction_forces_n: Optional[np.ndarray]      # (num_increments+1, N, 3) float64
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
    step_iters: Optional[List[int]] = None
    extra_meta: Optional[Dict[str, Any]] = None


def build_dev_cases() -> Tuple[List[CouponCase], List[Dict[str, Any]]]:
    """Build deterministic DEVELOPMENT-ONLY benign synthetic elastic coupon cases.

    - small: ~1.3k free DOFs, 8 cases (12, 5, 5) -> 468 nodes, 1296 free DOFs, 1800 tets
    - medium: ~3.1k free DOFs, 4 cases (16, 7, 7) -> 1088 nodes, 3072 free DOFs, 4704 tets
    - large: ~7.2k / ~10k free DOFs tier recorded cleanly (evaluated if within local cap)
    """
    cases: List[CouponCase] = []
    skipped_tiers: List[Dict[str, Any]] = []

    # Small tier: 8 varied cases (aspect ratio, E, nu, load amplitude, oblique direction)
    small_specs = [
        ("dev_s00_low_nl", "low_nl", (1.00, 0.20, 0.20), (12, 5, 5), 2.8e5, 0.28, 30.0, (0.00, 0.00, -1.0)),
        ("dev_s01_mod_bend", "mod_nl", (1.00, 0.20, 0.20), (12, 5, 5), 2.2e5, 0.30, 65.0, (0.05, 0.08, -1.0)),
        ("dev_s02_strong_bend", "strong_nl", (1.00, 0.20, 0.20), (12, 5, 5), 1.8e5, 0.32, 110.0, (0.08, -0.15, -1.0)),
        ("dev_s03_high_nl_oblique", "high_nl", (1.00, 0.20, 0.20), (12, 5, 5), 1.6e5, 0.33, 140.0, (-0.12, 0.22, -1.0)),
        ("dev_s04_slender", "aspect_slender", (1.25, 0.18, 0.18), (12, 5, 5), 2.4e5, 0.29, 55.0, (0.04, 0.10, -1.0)),
        ("dev_s05_stocky", "aspect_stocky", (0.75, 0.24, 0.20), (12, 5, 5), 2.0e5, 0.34, 150.0, (0.10, -0.12, -1.0)),
        ("dev_s06_torsion_like", "oblique_lateral", (1.00, 0.26, 0.16), (12, 5, 5), 2.1e5, 0.26, 85.0, (-0.06, 0.30, -1.0)),
        ("dev_s07_compress_bend", "axial_compress", (1.00, 0.20, 0.20), (12, 5, 5), 1.9e5, 0.31, 95.0, (-0.25, 0.05, -1.0)),
    ]
    for idx, (cid, grp, size, dims, e_pa, nu, f_pk, fdir) in enumerate(small_specs):
        dn = float(np.linalg.norm(fdir))
        cases.append(
            CouponCase(
                case_id=cid,
                tier="small_1.3k",
                group=grp,
                seed=DEV_SEED_NAMESPACE * 10000 + 100 + idx,
                beam_size_m=size,
                mesh_dims=dims,
                youngs_modulus_pa=e_pa,
                poissons_ratio=nu,
                peak_force_n=f_pk,
                force_direction=(fdir[0] / dn, fdir[1] / dn, fdir[2] / dn),
            )
        )

    # Medium tier: 4 varied cases (~3,072 free DOFs)
    med_specs = [
        ("dev_m00_mod_bend", "mod_nl", (1.00, 0.20, 0.20), (16, 7, 7), 2.3e5, 0.30, 70.0, (0.04, 0.06, -1.0)),
        ("dev_m01_strong_bend", "strong_nl", (1.00, 0.20, 0.20), (16, 7, 7), 1.9e5, 0.32, 120.0, (0.08, -0.12, -1.0)),
        ("dev_m02_slender_oblique", "aspect_slender", (1.20, 0.19, 0.19), (16, 7, 7), 2.1e5, 0.27, 80.0, (-0.10, 0.20, -1.0)),
        ("dev_m03_high_nl_stocky", "high_nl", (0.85, 0.23, 0.20), (16, 7, 7), 1.7e5, 0.34, 150.0, (0.12, 0.15, -1.0)),
    ]
    for idx, (cid, grp, size, dims, e_pa, nu, f_pk, fdir) in enumerate(med_specs):
        dn = float(np.linalg.norm(fdir))
        cases.append(
            CouponCase(
                case_id=cid,
                tier="medium_3.1k",
                group=grp,
                seed=DEV_SEED_NAMESPACE * 10000 + 200 + idx,
                beam_size_m=size,
                mesh_dims=dims,
                youngs_modulus_pa=e_pa,
                poissons_ratio=nu,
                peak_force_n=f_pk,
                force_direction=(fdir[0] / dn, fdir[1] / dn, fdir[2] / dn),
            )
        )

    # Large ~10k free-DOF tier: 1 bounded probe case (28, 10, 10) -> 3509 nodes, 10164 free DOFs, 16800 tets
    fdir = (0.05, -0.10, -1.0)
    dn = float(np.linalg.norm(fdir))
    cases.append(
        CouponCase(
            case_id="dev_l00_mod_bend",
            tier="large_10.2k",
            group="mod_nl_scale",
            seed=DEV_SEED_NAMESPACE * 10000 + 300,
            beam_size_m=(1.00, 0.20, 0.20),
            mesh_dims=(28, 10, 10),
            youngs_modulus_pa=2.2e5,
            poissons_ratio=0.30,
            peak_force_n=90.0,
            force_direction=(fdir[0] / dn, fdir[1] / dn, fdir[2] / dn),
        )
    )

    # 50k free-DOF tier honestly skipped for local 2-thread CPU / RAM budget
    skipped_tiers.append(
        {
            "tier": "xlarge_50k",
            "estimated_mesh_dims": [48, 17, 17],
            "estimated_free_dofs": 48 * 18 * 18 * 3,
            "status": "NOT_RUN",
            "reason": "Exceeds bounded local 2-thread CPU / sparse direct LU memory budget for M0 dev benchmarking.",
        }
    )
    return cases, skipped_tiers


def coupon_mesh_stats(case: CouponCase) -> Dict[str, Any]:
    nx, ny, nz = case.mesh_dims
    lx, ly, lz = case.beam_size_m
    n_nodes = (nx + 1) * (ny + 1) * (nz + 1)
    n_fixed = (ny + 1) * (nz + 1)
    n_free = n_nodes - n_fixed
    n_tets = 6 * nx * ny * nz
    area = ly * lz
    return {
        "n_nodes": n_nodes,
        "n_fixed_nodes": n_fixed,
        "n_free_dofs": 3 * n_free,
        "n_tets": n_tets,
        "volume_m3": float(lx * ly * lz),
        "end_area_m2": float(area),
        "nondim_F_over_EA": float(case.peak_force_n / (case.youngs_modulus_pa * area)),
    }
