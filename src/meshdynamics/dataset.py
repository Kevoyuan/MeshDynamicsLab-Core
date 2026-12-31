"""Procedural synthetic dataset generation with strictly disjoint splits and portable manifests."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np

from .config import ExperimentConfig
from .fem import (
    assemble_fem_system,
    build_beam_tet_mesh,
    make_smooth_pulse_forces,
    simulate_semi_implicit,
    solve_static_linear,
)
from .schema import SCHEMA_VERSION, SI_UNITS, CaseData


def _sample_case(
    case_id: str,
    split: str,
    seed: int,
    cfg: ExperimentConfig,
    is_ood: bool,
) -> CaseData:
    rng = np.random.default_rng(seed)
    d = cfg.data

    disc_pool = d.ood_discretizations if (is_ood and d.ood_discretizations) else d.discretizations
    disc_idx = int(rng.integers(0, len(disc_pool)))
    nx, ny, nz = (int(disc_pool[disc_idx][0]), int(disc_pool[disc_idx][1]), int(disc_pool[disc_idx][2]))

    lx = float(rng.uniform(*d.beam_length_range_m))
    ly = float(rng.uniform(*d.beam_width_range_m))
    lz = float(rng.uniform(*d.beam_height_range_m))

    e_range = d.ood_youngs_modulus_range_pa if is_ood else d.youngs_modulus_range_pa
    youngs = float(rng.uniform(*e_range))
    nu = float(rng.uniform(*d.poissons_ratio_range))
    rho = float(rng.uniform(*d.density_range_kg_m3))
    alpha = float(rng.uniform(*d.damping_alpha_range_s_inv))

    f_range = d.ood_peak_force_range_n if is_ood else d.peak_force_range_n
    peak_force = float(rng.uniform(*f_range))
    sign_z = -1.0 if float(rng.random()) < 0.5 else 1.0
    axial = float(rng.uniform(*d.axial_fraction_range))
    lateral = float(rng.uniform(*d.lateral_fraction_range))
    direction = np.array([axial, lateral, sign_z], dtype=np.float64)

    total_time = d.dt_s * float(d.num_steps - 1)
    pulse_duration = float(rng.uniform(*d.pulse_fraction_range)) * total_time

    mesh = build_beam_tet_mesh((lx, ly, lz), (nx, ny, nz))
    system = assemble_fem_system(
        rest_positions=mesh.rest_positions,
        tetra_cells=mesh.tetra_cells,
        fixed_mask=mesh.fixed_mask,
        youngs_modulus_pa=youngs,
        poissons_ratio=nu,
        density_kg_m3=rho,
        damping_alpha_s_inv=alpha,
    )

    forces, load_meta = make_smooth_pulse_forces(
        mesh=mesh,
        num_steps=d.num_steps,
        dt_s=d.dt_s,
        peak_force_n=peak_force,
        direction=direction,
        pulse_duration_s=pulse_duration,
    )

    times, disp, vel, acc = simulate_semi_implicit(
        system=system,
        external_forces_n=forces,
        dt_s=d.dt_s,
        cfl_safety_factor=d.cfl_safety_factor,
    )

    # Static peak-force reference deflection (small-strain check)
    peak_t = int(np.argmax(np.linalg.norm(forces.sum(axis=1), axis=1)))
    u_static = solve_static_linear(system, forces[peak_t])
    static_max_disp = float(np.linalg.norm(u_static, axis=1).max())
    dynamic_max_disp = float(np.linalg.norm(disp, axis=2).max())

    case = CaseData(
        case_id=case_id,
        split=split,
        seed=seed,
        rest_positions=mesh.rest_positions,
        tetra_cells=mesh.tetra_cells,
        undirected_edges=mesh.undirected_edges,
        edge_index=mesh.edge_index,
        fixed_mask=mesh.fixed_mask,
        load_mask=mesh.load_mask,
        node_mass_kg=system.node_mass_kg,
        times_s=times,
        external_forces_n=forces,
        displacement_m=disp,
        velocity_m_s=vel,
        acceleration_m_s2=acc,
        material={
            "youngs_modulus_pa": youngs,
            "poissons_ratio": nu,
            "density_kg_m3": rho,
            "damping_alpha_s_inv": alpha,
        },
        geometry_meta={
            "mesh_dims": [nx, ny, nz],
            "beam_size_m": [lx, ly, lz],
            "probe_node": int(mesh.probe_node),
            "min_tet_volume_m3": float(mesh.tet_volumes_m3.min()),
            "max_tet_volume_m3": float(mesh.tet_volumes_m3.max()),
        },
        load_meta=load_meta,
        solver_meta={
            "method": "linear_cst_tetra_fem_semi_implicit_euler",
            "dt_s": float(d.dt_s),
            "dt_crit_s": float(system.dt_crit_s),
            "stability_ratio": float(d.dt_s / system.dt_crit_s),
            "max_eigenfreq_hz": float(system.max_eigenfreq_hz),
            "static_max_disp_m": static_max_disp,
            "dynamic_max_disp_m": dynamic_max_disp,
            "max_disp_over_length": float(dynamic_max_disp / lx),
        },
        units=dict(SI_UNITS),
        schema_version=SCHEMA_VERSION,
    )
    case.validate()
    return case


def generate_dataset(
    cfg: ExperimentConfig,
    output_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Generate disjoint train/val/test/ood splits and write a portable JSON manifest.

    No absolute file paths are written into the manifest.
    """
    cfg.validate()
    out_dir = Path(output_dir)
    cases_dir = out_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    split_specs = [
        ("train", cfg.data.num_train, 10000, False),
        ("val", cfg.data.num_val, 20000, False),
        ("test", cfg.data.num_test, 30000, False),
        ("ood", cfg.data.num_ood, 40000, True),
    ]

    entries: List[Dict[str, Any]] = []
    split_ids: Dict[str, List[str]] = {"train": [], "val": [], "test": [], "ood": []}
    split_seeds: Dict[str, List[int]] = {"train": [], "val": [], "test": [], "ood": []}

    for split_name, count, seed_offset, is_ood in split_specs:
        for i in range(count):
            case_id = f"{split_name}_{i:04d}"
            case_seed = int(cfg.seed * 100000 + seed_offset + i)
            case = _sample_case(case_id=case_id, split=split_name, seed=case_seed, cfg=cfg, is_ood=is_ood)
            npz_name, json_name = case.save(cases_dir)
            split_ids[split_name].append(case_id)
            split_seeds[split_name].append(case_seed)
            entries.append(
                {
                    "case_id": case_id,
                    "split": split_name,
                    "seed": case_seed,
                    "npz_relpath": f"cases/{npz_name}",
                    "json_relpath": f"cases/{json_name}",
                    "num_nodes": int(case.rest_positions.shape[0]),
                    "num_tetra_cells": int(case.tetra_cells.shape[0]),
                    "num_directed_edges": int(case.edge_index.shape[1]),
                    "mesh_dims": list(case.geometry_meta["mesh_dims"]),
                    "youngs_modulus_pa": float(case.material["youngs_modulus_pa"]),
                    "peak_force_n": float(case.load_meta["peak_force_n"]),
                    "stability_ratio": float(case.solver_meta["stability_ratio"]),
                    "max_disp_over_length": float(case.solver_meta["max_disp_over_length"]),
                }
            )

    # Verify strict ID and seed disjointness across splits
    all_ids = [e["case_id"] for e in entries]
    all_seeds = [e["seed"] for e in entries]
    if len(set(all_ids)) != len(all_ids):
        raise RuntimeError("Duplicate case_id detected across dataset splits.")
    if len(set(all_seeds)) != len(all_seeds):
        raise RuntimeError("Duplicate seed detected across dataset splits.")

    elapsed_s = float(time.perf_counter() - t0)
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_name": cfg.experiment_name,
        "base_seed": int(cfg.seed),
        "units": dict(SI_UNITS),
        "reference_method": "linear_cst_tetra_fem_semi_implicit_euler",
        "num_steps": int(cfg.data.num_steps),
        "dt_s": float(cfg.data.dt_s),
        "split_counts": {k: len(v) for k, v in split_ids.items()},
        "split_case_ids": split_ids,
        "generation_time_s": elapsed_s,
        "note": (
            "Synthetic ordinary civilian rectangular elastic beams under smooth distributed end loads. "
            "Not measured data, not crash validation, and not a proprietary solver."
        ),
        "cases": entries,
    }
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_manifest(dataset_dir: Union[str, Path]) -> Dict[str, Any]:
    with (Path(dataset_dir) / "manifest.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_split_cases(dataset_dir: Union[str, Path], split: str) -> List[CaseData]:
    """Load all validated cases belonging to a single split."""
    d_dir = Path(dataset_dir)
    manifest = load_manifest(d_dir)
    cases: List[CaseData] = []
    for entry in manifest["cases"]:
        if entry["split"] == split:
            cases.append(CaseData.load(d_dir / entry["npz_relpath"], d_dir / entry["json_relpath"]))
    return cases
