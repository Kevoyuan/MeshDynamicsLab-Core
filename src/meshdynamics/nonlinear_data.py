"""N0 dataset generation, SHA-256 locking, and fail-closed loaders for nonlinear v0.3."""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy
import torch

from .fem import assemble_fem_system, solve_static_linear
from .nonlinear_fem import NonlinearMeshCache, build_end_traction_force, solve_load_path
from .verified_protocol import _safe_resolve_under, sha256_file, sha256_json

SCHEMA_VERSION_V03 = "nonlinear_v03_1.0.0"


@dataclass
class NonlinearCase:
    case_id: str
    grid_name: str
    group: str
    role: str
    seed: int
    mesh_dims: Tuple[int, int, int]
    beam_size_m: Tuple[float, float, float]
    material: Dict[str, float]
    load_meta: Dict[str, Any]
    gammas: np.ndarray                 # (M+1,)
    f_ext_peak_n: np.ndarray           # (N, 3)
    u_m: np.ndarray                    # (M+1, N, 3) converged equilibrium states
    reaction_forces_n: np.ndarray      # (M+1, N, 3)
    u_linear_peak_m: np.ndarray        # (N, 3) linear CST comparison at gamma=1.0
    solver_meta: Dict[str, Any]


def load_nonlinear_config(path: Union[str, Path]) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if int(cfg["seed_namespace"]) in (2026, 2037):
        raise ValueError("v0.3 seed_namespace must be distinct from v0.1 (2026) and v0.2 (2037).")
    return cfg


def hardware_info(num_threads: int) -> Dict[str, Any]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "num_threads_configured": int(num_threads),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch_version": torch.__version__,
    }


def _save_case(case: NonlinearCase, cases_dir: Path) -> Tuple[str, str, str, str]:
    cases_dir.mkdir(parents=True, exist_ok=True)
    npz_name = f"{case.grid_name}__{case.case_id}.npz"
    json_name = f"{case.grid_name}__{case.case_id}.json"
    npz_path = cases_dir / npz_name
    json_path = cases_dir / json_name

    np.savez_compressed(
        npz_path,
        gammas=case.gammas.astype(np.float64, copy=False),
        f_ext_peak_n=case.f_ext_peak_n.astype(np.float64, copy=False),
        u_m=case.u_m.astype(np.float64, copy=False),
        reaction_forces_n=case.reaction_forces_n.astype(np.float64, copy=False),
        u_linear_peak_m=case.u_linear_peak_m.astype(np.float64, copy=False),
    )
    meta = {
        "schema_version": SCHEMA_VERSION_V03,
        "case_id": case.case_id,
        "grid_name": case.grid_name,
        "group": case.group,
        "role": case.role,
        "seed": int(case.seed),
        "mesh_dims": list(case.mesh_dims),
        "beam_size_m": list(case.beam_size_m),
        "material": case.material,
        "load_meta": case.load_meta,
        "num_states": int(case.u_m.shape[0]),
        "num_increments": int(case.u_m.shape[0] - 1),
        "solver_meta": case.solver_meta,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return npz_name, json_name, sha256_file(npz_path), sha256_file(json_path)


def generate_nonlinear_datasets(
    config_path: Union[str, Path],
    work_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Generate isolated v0.3 nonlinear datasets for all configured grids and write protocol_lock.json."""
    cfg = load_nonlinear_config(config_path)
    cfg_sha = sha256_file(config_path)
    out = Path(work_dir)
    data_dir = out / "data"
    cases_dir = data_dir / "cases"
    lock_path = out / "protocol_lock.json"

    if lock_path.exists():
        with lock_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("config_sha256") != cfg_sha:
            raise ValueError(
                f"Existing protocol_lock.json config mismatch ({existing.get('config_sha256')} != {cfg_sha}); refusing overwrite."
            )
        if sha256_file(data_dir / "manifest.json") != existing.get("manifest_sha256"):
            raise ValueError("Existing nonlinear manifest SHA-256 mismatch against protocol_lock.json!")
        return existing

    cases_dir.mkdir(parents=True, exist_ok=True)
    beam_size = tuple(float(x) for x in cfg["coupon"]["beam_size_m"])
    solver_cfg = cfg["solver"]
    id_r = cfg["id_ranges"]
    ood_r = cfg["ood_ranges"]
    seed_ns = int(cfg["seed_namespace"])
    t_all = time.perf_counter()

    entries: List[Dict[str, Any]] = []
    all_keys: List[str] = []
    all_seeds: List[int] = []
    grid_summary: Dict[str, Any] = {}

    for g_spec in cfg["grids"]:
        g_name = str(g_spec["name"])
        dims = tuple(int(x) for x in g_spec["mesh_dims"])
        cache = NonlinearMeshCache.build_coupon(beam_size, dims)  # type: ignore[arg-type]
        g_t0 = time.perf_counter()
        g_fail = 0
        g_count = 0

        for grp in g_spec["groups"]:
            grp_name = str(grp["name"])
            role = str(grp["role"])
            cnt = int(grp["count"])
            offset = int(grp["seed_offset"])
            s_mat = bool(grp["shift_material"])
            s_load = bool(grp["shift_load"])

            for i in range(cnt):
                cid = f"{grp_name}_{i:03d}"
                c_seed = int(seed_ns * 100000 + offset + i)
                rng = np.random.default_rng(c_seed)

                e_rng = ood_r["youngs_modulus_range_pa"] if s_mat else id_r["youngs_modulus_range_pa"]
                f_rng = ood_r["peak_force_range_n"] if s_load else id_r["peak_force_range_n"]
                e_pa = float(rng.uniform(*e_rng))
                nu = float(rng.uniform(*id_r["poissons_ratio_range"]))
                peak_f = float(rng.uniform(*f_rng))
                axial = float(rng.uniform(*id_r["axial_fraction_range"]))
                lateral = float(rng.uniform(*id_r["lateral_fraction_range"]))
                sign_z = float(id_r["transverse_sign"])
                direction = np.array([axial, lateral, sign_z], dtype=np.float64)
                direction /= np.linalg.norm(direction)

                f_peak = build_end_traction_force(cache.mesh, peak_f, direction)
                # Reference nonlinear load path with strong secant baseline
                res_nl = solve_load_path(
                    cache,
                    f_peak,
                    e_pa,
                    nu,
                    num_increments=int(solver_cfg["num_increments"]),
                    strategy=str(solver_cfg["default_baseline_strategy"]),
                    abs_tol_n=float(solver_cfg["abs_tol_n"]),
                    rel_tol=float(solver_cfg["rel_tol"]),
                    force_norm_floor_n=float(solver_cfg["force_norm_floor_n"]),
                    max_iter=int(solver_cfg["max_iter"]),
                    max_cutbacks=int(solver_cfg["max_cutbacks"]),
                )
                # Linear elastic reference at gamma = 1.0 (for nonlinearity quantification)
                lin_sys = assemble_fem_system(
                    cache.mesh.rest_positions, cache.mesh.tetra_cells, cache.mesh.fixed_mask, e_pa, nu, 1100.0
                )
                u_lin = solve_static_linear(lin_sys, f_peak)
                nl_end = res_nl["u_m"][-1]
                nl_vs_lin = float(np.linalg.norm(nl_end - u_lin) / max(np.linalg.norm(nl_end), 1e-12))
                tip_over_l = float(np.linalg.norm(nl_end[cache.mesh.probe_node]) / beam_size[0])
                area = beam_size[1] * beam_size[2]

                if not res_nl["converged"]:
                    g_fail += 1
                g_count += 1

                case = NonlinearCase(
                    case_id=cid,
                    grid_name=g_name,
                    group=grp_name,
                    role=role,
                    seed=c_seed,
                    mesh_dims=dims,  # type: ignore[arg-type]
                    beam_size_m=beam_size,  # type: ignore[arg-type]
                    material={"youngs_modulus_pa": e_pa, "poissons_ratio": nu},
                    load_meta={
                        "peak_force_n": peak_f,
                        "direction": [float(x) for x in direction],
                        "nondim_force_F_over_EA": float(peak_f / (e_pa * area)),
                        "shift_material": s_mat,
                        "shift_load": s_load,
                    },
                    gammas=res_nl["gammas"],
                    f_ext_peak_n=f_peak,
                    u_m=res_nl["u_m"],
                    reaction_forces_n=res_nl["reaction_forces_n"],
                    u_linear_peak_m=u_lin,
                    solver_meta={
                        "converged": bool(res_nl["converged"]),
                        "failure_reason": res_nl["failure_reason"],
                        "strategy": res_nl["strategy"],
                        "total_iters": int(res_nl["total_iters"]),
                        "step_iters": res_nl["step_iters"],
                        "total_ls_evals": int(res_nl["total_ls_evals"]),
                        "total_substeps": int(res_nl["total_substeps"]),
                        "total_cutbacks": int(res_nl["total_cutbacks"]),
                        "min_j_overall": float(min(res_nl["step_min_j"])),
                        "max_res_rel": float(max(res_nl["step_res_rel"])),
                        "total_wall_ms": float(res_nl["total_wall_ms"]),
                        "total_asm_ms": float(res_nl["total_asm_ms"]),
                        "total_solve_ms": float(res_nl["total_solve_ms"]),
                        "tip_disp_over_length": tip_over_l,
                        "nl_vs_lin_l2_rel": nl_vs_lin,
                    },
                )
                npz_name, json_name, npz_sha, json_sha = _save_case(case, cases_dir)
                full_key = f"{g_name}__{cid}"
                all_keys.append(full_key)
                all_seeds.append(c_seed)
                entries.append(
                    {
                        "key": full_key,
                        "grid_name": g_name,
                        "case_id": cid,
                        "group": grp_name,
                        "role": role,
                        "seed": c_seed,
                        "mesh_dims": list(dims),
                        "npz_relpath": f"cases/{npz_name}",
                        "json_relpath": f"cases/{json_name}",
                        "npz_sha256": npz_sha,
                        "json_sha256": json_sha,
                        "converged": bool(res_nl["converged"]),
                        "youngs_modulus_pa": e_pa,
                        "poissons_ratio": nu,
                        "peak_force_n": peak_f,
                        "nondim_force_F_over_EA": float(peak_f / (e_pa * area)),
                        "tip_disp_over_length": tip_over_l,
                        "nl_vs_lin_l2_rel": nl_vs_lin,
                        "min_j_overall": float(min(res_nl["step_min_j"])),
                        "total_iters": int(res_nl["total_iters"]),
                        "total_wall_ms": float(res_nl["total_wall_ms"]),
                        "shift_material": s_mat,
                        "shift_load": s_load,
                    }
                )

        grid_summary[g_name] = {
            "mesh_dims": list(dims),
            "n_nodes": cache.n_nodes,
            "n_tets": cache.n_tets,
            "total_cases": g_count,
            "failed_cases": g_fail,
            "generation_time_s": float(time.perf_counter() - g_t0),
        }

    if len(set(all_keys)) != len(all_keys):
        raise RuntimeError("Duplicate case key detected.")
    if len(set(all_seeds)) != len(all_seeds):
        raise RuntimeError("Duplicate seed detected.")

    manifest = {
        "schema_version": SCHEMA_VERSION_V03,
        "experiment_name": cfg["experiment_name"],
        "seed_namespace": seed_ns,
        "units": cfg["units"],
        "hardware": hardware_info(int(cfg["num_threads"])),
        "coupon_beam_size_m": list(beam_size),
        "num_increments": int(solver_cfg["num_increments"]),
        "num_states": int(solver_cfg["num_increments"]) + 1,
        "step_count_note": (
            f"{int(solver_cfg['num_increments'])+1} equilibrium states (gamma=0..1) "
            f"= {int(solver_cfg['num_increments'])} load increments + u=0 reference state."
        ),
        "grid_summary": grid_summary,
        "total_generation_time_s": float(time.perf_counter() - t_all),
        "cases": entries,
    }
    manifest_path = data_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    m_sha = sha256_file(manifest_path)

    lock = {
        "schema_version": SCHEMA_VERSION_V03,
        "experiment_name": cfg["experiment_name"],
        "config_sha256": cfg_sha,
        "manifest_sha256": m_sha,
        "hardware": manifest["hardware"],
        "grid_summary": grid_summary,
        "total_cases": len(entries),
        "failed_reference_cases": sum(1 for e in entries if not e["converged"]),
    }
    lock["protocol_sha256"] = sha256_json(lock)
    with lock_path.open("w", encoding="utf-8") as f:
        json.dump(lock, f, indent=2)
    return lock


def load_grid_cases(
    work_dir: Union[str, Path],
    grid_name: str,
    role: Optional[str] = None,
    verify_integrity: bool = True,
) -> Tuple[List[NonlinearCase], List[Dict[str, Any]]]:
    """Fail-closed loader verifying manifest, path safety, NPZ/JSON SHA-256, and metadata bindings."""
    w_dir = Path(work_dir)
    d_dir = w_dir / "data"
    manifest_path = d_dir / "manifest.json"
    lock_path = w_dir / "protocol_lock.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    if verify_integrity and lock_path.exists():
        with lock_path.open("r", encoding="utf-8") as f:
            plock = json.load(f)
        if sha256_file(manifest_path) != plock.get("manifest_sha256"):
            raise ValueError("manifest.json SHA-256 mismatch against protocol_lock.json!")

    cases: List[NonlinearCase] = []
    entries: List[Dict[str, Any]] = []
    for e in manifest["cases"]:
        if e["grid_name"] != grid_name:
            continue
        if role is not None and e["role"] != role:
            continue
        npz_path = _safe_resolve_under(d_dir, e["npz_relpath"])
        json_path = _safe_resolve_under(d_dir, e["json_relpath"])
        if verify_integrity:
            if not e.get("npz_sha256") or sha256_file(npz_path) != e["npz_sha256"]:
                raise ValueError(f"NPZ SHA-256 mismatch for {e['key']}.")
            if not e.get("json_sha256") or sha256_file(json_path) != e["json_sha256"]:
                raise ValueError(f"JSON sidecar SHA-256 mismatch for {e['key']}.")

        with json_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if verify_integrity:
            if (
                meta.get("case_id") != e["case_id"]
                or meta.get("grid_name") != e["grid_name"]
                or meta.get("role") != e["role"]
                or meta.get("group") != e["group"]
                or int(meta.get("seed", -1)) != int(e["seed"])
            ):
                raise ValueError(f"Metadata binding mismatch for {e['key']}.")

        with np.load(npz_path, allow_pickle=False) as z:
            case = NonlinearCase(
                case_id=str(meta["case_id"]),
                grid_name=str(meta["grid_name"]),
                group=str(meta["group"]),
                role=str(meta["role"]),
                seed=int(meta["seed"]),
                mesh_dims=tuple(int(x) for x in meta["mesh_dims"]),  # type: ignore[assignment]
                beam_size_m=tuple(float(x) for x in meta["beam_size_m"]),  # type: ignore[assignment]
                material={k: float(v) for k, v in meta["material"].items()},
                load_meta=dict(meta["load_meta"]),
                gammas=z["gammas"].astype(np.float64, copy=True),
                f_ext_peak_n=z["f_ext_peak_n"].astype(np.float64, copy=True),
                u_m=z["u_m"].astype(np.float64, copy=True),
                reaction_forces_n=z["reaction_forces_n"].astype(np.float64, copy=True),
                u_linear_peak_m=z["u_linear_peak_m"].astype(np.float64, copy=True),
                solver_meta=dict(meta["solver_meta"]),
            )
        cases.append(case)
        entries.append(e)
    return cases, entries
