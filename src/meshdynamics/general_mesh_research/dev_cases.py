"""Deterministic DEV-ONLY general-mesh case suite for v0.5 G0 (10 diverse benign civilian cases).

NO holdout cases are defined or generated here.
Covers 3 DOF tiers (~1k, ~3k, and 2 cases at ~8-10k free DOFs) across all 4 topology classes:
- structured_mapped (tapered / axially graded / flared-waist)
- jittered_structured (warped / twisted / bounded interior jitter)
- conforming_stepped_structured (non-convex offset stepped bracket/coupon)
- unstructured_delaunay (truly unstructured 3D SciPy Delaunay convex frustum)
with varied taper, 3D orientation, load amplitude/direction, material (E, nu), and node/tet permutations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from .contract import DEV_SEED_NAMESPACE_V05, ExplicitMeshProblem
from .geometry import (
    DEFAULT_LOAD_SCHEDULE_12,
    build_stepped_offset_coupon,
    build_tapered_coupon,
    build_unstructured_delaunay_specimen,
    build_warped_jittered_coupon,
)


@dataclass(frozen=True)
class DevCaseSpec:
    case_id: str
    tier: str
    family: str
    topology_kind: str
    seed: int
    description: str
    builder_kind: str
    kwargs: Dict[str, Any]


def get_dev_case_specs() -> Tuple[List[DevCaseSpec], List[Dict[str, Any]]]:
    """Return 10 deterministic DEV-ONLY case specifications and honestly skipped larger tiers."""
    ns = DEV_SEED_NAMESPACE_V05 * 1000
    specs: List[DevCaseSpec] = [
        # --- Tier 1: small_1k (~1,100 - 1,600 free DOFs, 4 cases) ---
        DevCaseSpec(
            case_id="v05_dev_s00_taper_graded",
            tier="small_1k",
            family="tapered_nonprismatic_coupon",
            topology_kind="structured_mapped",
            seed=ns + 100,
            description="Tapered axially graded elastic coupon under moderate oblique bending.",
            builder_kind="tapered",
            kwargs=dict(
                length_m=1.00,
                root_yz_m=(0.24, 0.20),
                tip_yz_m=(0.14, 0.14),
                mesh_dims=(12, 5, 5),
                axial_grading=1.25,
                waist_bulge=0.0,
                youngs_modulus_pa=2.4e5,
                poissons_ratio=0.28,
                peak_force_n=55.0,
                force_direction=(0.05, 0.08, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(0.0, 0.0, 0.0),
                permute_seed=None,
            ),
        ),
        DevCaseSpec(
            case_id="v05_dev_s01_jitter_rot_perm",
            tier="small_1k",
            family="warped_jittered_coupon",
            topology_kind="jittered_structured",
            seed=ns + 101,
            description="Cambered twisted jittered conforming coupon, 3D rotated and permuted, strong oblique load.",
            builder_kind="jittered",
            kwargs=dict(
                length_m=1.05,
                root_yz_m=(0.22, 0.20),
                tip_yz_m=(0.17, 0.16),
                mesh_dims=(12, 5, 5),
                camber_z_m=0.045,
                twist_deg=14.0,
                jitter_fraction=0.16,
                jitter_seed=ns + 101,
                youngs_modulus_pa=1.9e5,
                poissons_ratio=0.33,
                peak_force_n=80.0,
                force_direction=(-0.10, 0.18, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(18.0, -24.0, 32.0),
                translation_m=(0.15, -0.08, 0.04),
                permute_seed=ns + 1101,
            ),
        ),
        DevCaseSpec(
            case_id="v05_dev_s02_stepped_offset",
            tier="small_1k",
            family="stepped_offset_coupon",
            topology_kind="conforming_stepped_structured",
            seed=ns + 102,
            description="Non-convex stepped/offset elastic bracket, permuted, compressive oblique load.",
            builder_kind="stepped",
            kwargs=dict(
                length_m=0.95,
                width_y_m=0.24,
                height_z_m=0.24,
                mesh_dims=(14, 6, 6),
                step_x_frac=0.45,
                arm_y_slice=(0.18, 1.0),
                arm_z_slice=(0.33, 1.0),
                youngs_modulus_pa=2.2e5,
                poissons_ratio=0.30,
                peak_force_n=60.0,
                force_direction=(-0.14, 0.12, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(0.0, 0.0, 0.0),
                permute_seed=ns + 1102,
            ),
        ),
        DevCaseSpec(
            case_id="v05_dev_s03_delaunay_unstruct",
            tier="small_1k",
            family="unstructured_delaunay_frustum",
            topology_kind="unstructured_delaunay",
            seed=ns + 103,
            description="Truly unstructured SciPy Delaunay convex tapered frustum, 3D rotated and permuted.",
            builder_kind="delaunay",
            kwargs=dict(
                length_m=1.00,
                root_yz_m=(0.24, 0.20),
                tip_yz_m=(0.16, 0.15),
                h_target_m=0.056,
                seed=ns + 103,
                youngs_modulus_pa=2.0e5,
                poissons_ratio=0.31,
                peak_force_n=70.0,
                force_direction=(0.08, -0.14, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(-14.0, 22.0, -28.0),
                translation_m=(-0.05, 0.12, -0.03),
                permute_seed=ns + 1103,
            ),
        ),
        # --- Tier 2: medium_3k (~2,800 - 3,500 free DOFs, 4 cases) ---
        DevCaseSpec(
            case_id="v05_dev_m00_taper_waist_rot",
            tier="medium_3k",
            family="tapered_nonprismatic_coupon",
            topology_kind="structured_mapped",
            seed=ns + 200,
            description="Nonprismatic waisted tapered coupon, 3D rotated and permuted, strong bending.",
            builder_kind="tapered",
            kwargs=dict(
                length_m=1.10,
                root_yz_m=(0.25, 0.22),
                tip_yz_m=(0.15, 0.15),
                mesh_dims=(16, 7, 7),
                axial_grading=1.20,
                waist_bulge=0.14,
                youngs_modulus_pa=2.0e5,
                poissons_ratio=0.32,
                peak_force_n=90.0,
                force_direction=(0.06, -0.12, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(25.0, 16.0, -35.0),
                translation_m=(0.08, 0.05, -0.10),
                permute_seed=ns + 1200,
            ),
        ),
        DevCaseSpec(
            case_id="v05_dev_m01_jitter_high_nl",
            tier="medium_3k",
            family="warped_jittered_coupon",
            topology_kind="jittered_structured",
            seed=ns + 201,
            description="Twisted cambered jittered conforming coupon, permuted, high nonlinearity compressive load.",
            builder_kind="jittered",
            kwargs=dict(
                length_m=0.95,
                root_yz_m=(0.23, 0.21),
                tip_yz_m=(0.18, 0.17),
                mesh_dims=(16, 7, 7),
                camber_z_m=-0.050,
                twist_deg=-18.0,
                jitter_fraction=0.16,
                jitter_seed=ns + 201,
                youngs_modulus_pa=1.75e5,
                poissons_ratio=0.34,
                peak_force_n=110.0,
                force_direction=(-0.18, 0.15, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(0.0, 0.0, 0.0),
                permute_seed=ns + 1201,
            ),
        ),
        DevCaseSpec(
            case_id="v05_dev_m02_stepped_rot_perm",
            tier="medium_3k",
            family="stepped_offset_coupon",
            topology_kind="conforming_stepped_structured",
            seed=ns + 202,
            description="Non-convex offset stepped bracket, 3D rotated and permuted, oblique lateral load.",
            builder_kind="stepped",
            kwargs=dict(
                length_m=1.05,
                width_y_m=0.25,
                height_z_m=0.23,
                mesh_dims=(20, 8, 8),
                step_x_frac=0.45,
                arm_y_slice=(0.0, 0.75),
                arm_z_slice=(0.25, 1.0),
                youngs_modulus_pa=2.3e5,
                poissons_ratio=0.27,
                peak_force_n=75.0,
                force_direction=(0.10, 0.24, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(-20.0, -15.0, 40.0),
                translation_m=(0.04, -0.09, 0.06),
                permute_seed=ns + 1202,
            ),
        ),
        DevCaseSpec(
            case_id="v05_dev_m03_delaunay_unstruct",
            tier="medium_3k",
            family="unstructured_delaunay_frustum",
            topology_kind="unstructured_delaunay",
            seed=ns + 203,
            description="Truly unstructured SciPy Delaunay tapered frustum (~2.9k free DOFs), rotated and permuted.",
            builder_kind="delaunay",
            kwargs=dict(
                length_m=1.00,
                root_yz_m=(0.24, 0.20),
                tip_yz_m=(0.16, 0.15),
                h_target_m=0.040,
                seed=ns + 203,
                youngs_modulus_pa=2.1e5,
                poissons_ratio=0.29,
                peak_force_n=85.0,
                force_direction=(-0.06, -0.18, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(12.0, -28.0, 19.0),
                permute_seed=ns + 1203,
            ),
        ),
        # --- Tier 3: large_9k (~8,000 - 9,600 free DOFs, 2 cases) ---
        DevCaseSpec(
            case_id="v05_dev_l00_stepped_9k",
            tier="large_9k",
            family="stepped_offset_coupon",
            topology_kind="conforming_stepped_structured",
            seed=ns + 300,
            description="Non-convex stepped/offset bracket (~8.8k free DOFs), 3D rotated and permuted.",
            builder_kind="stepped",
            kwargs=dict(
                length_m=1.00,
                width_y_m=0.24,
                height_z_m=0.24,
                mesh_dims=(28, 11, 11),
                step_x_frac=0.46,
                arm_y_slice=(0.18, 1.0),
                arm_z_slice=(0.27, 1.0),
                youngs_modulus_pa=2.2e5,
                poissons_ratio=0.30,
                peak_force_n=80.0,
                force_direction=(0.06, -0.12, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(22.0, -18.0, 27.0),
                translation_m=(0.10, -0.05, 0.02),
                permute_seed=ns + 1300,
            ),
        ),
        DevCaseSpec(
            case_id="v05_dev_l01_delaunay_9k",
            tier="large_9k",
            family="unstructured_delaunay_frustum",
            topology_kind="unstructured_delaunay",
            seed=ns + 301,
            description="Truly unstructured SciPy Delaunay tapered frustum (~8.1k free DOFs), rotated and permuted.",
            builder_kind="delaunay",
            kwargs=dict(
                length_m=1.00,
                root_yz_m=(0.24, 0.20),
                tip_yz_m=(0.16, 0.15),
                h_target_m=0.0275,
                seed=ns + 301,
                youngs_modulus_pa=2.05e5,
                poissons_ratio=0.31,
                peak_force_n=85.0,
                force_direction=(-0.05, 0.14, -1.0),
                load_schedule=DEFAULT_LOAD_SCHEDULE_12,
                euler_deg=(-16.0, 20.0, -25.0),
                translation_m=(-0.06, 0.07, -0.04),
                permute_seed=ns + 1301,
            ),
        ),
    ]

    skipped_tiers: List[Dict[str, Any]] = [
        {
            "tier": "xlarge_20k",
            "estimated_free_dofs": 20000,
            "status": "NOT_RUN",
            "reason": "Deferred to G1 resource-safe exploration after G0 root acceptance.",
        },
        {
            "tier": "xlarge_50k",
            "estimated_free_dofs": 50000,
            "status": "NOT_RUN",
            "reason": "Sparse direct LU exceeds conservative <4 GiB per-process laptop memory cap; do not run 50k direct blindly.",
        },
    ]
    return specs, skipped_tiers


def build_dev_case(spec: DevCaseSpec) -> Tuple[ExplicitMeshProblem, Dict[str, Any]]:
    """Construct a single DEV-ONLY ExplicitMeshProblem and its generator metadata."""
    if spec.builder_kind == "tapered":
        return build_tapered_coupon(**spec.kwargs)
    if spec.builder_kind == "jittered":
        return build_warped_jittered_coupon(**spec.kwargs)
    if spec.builder_kind == "stepped":
        return build_stepped_offset_coupon(**spec.kwargs)
    if spec.builder_kind == "delaunay":
        return build_unstructured_delaunay_specimen(**spec.kwargs)
    raise ValueError(f"Unknown builder_kind: {spec.builder_kind}")
