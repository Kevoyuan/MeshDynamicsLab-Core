"""V0 protocol freezing, SHA-256 verification, and locked calibration/final dataset builder."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .fem import (
    assemble_fem_system,
    build_beam_tet_mesh,
    make_smooth_pulse_forces,
    simulate_semi_implicit,
    solve_static_linear,
)
from .schema import SCHEMA_VERSION, SI_UNITS, CaseData


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside base_dir; reject absolute paths, '..' traversal, and symlink escapes."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"Invalid relative path entry: {rel_path!r}")
    p_rel = Path(rel_path)
    if p_rel.is_absolute() or ".." in p_rel.parts:
        raise ValueError(f"Unsafe path rejected (absolute or traversal): {rel_path!r}")
    base_resolved = base_dir.resolve()
    candidate = (base_dir / p_rel).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes dataset root (possible symlink traversal): {rel_path!r}") from exc
    return candidate


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_verified_config(path: Union[str, Path]) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("units") != SI_UNITS:
        raise ValueError(f"verified_rollout config units must match SI_UNITS={SI_UNITS}.")
    if int(cfg["seed_namespace"]) == 2026:
        raise ValueError("seed_namespace must be distinct from the frozen v0.1 seed 2026.")
    return cfg


def verify_frozen_baseline_hashes(cfg: Dict[str, Any], repo_root: Union[str, Path]) -> Dict[str, str]:
    root = Path(repo_root)
    fb = cfg["frozen_baseline"]
    checks = [
        ("checkpoint", fb["checkpoint_path"], fb["expected_checkpoint_sha256"]),
        ("normalizer", fb["normalizer_path"], fb["expected_normalizer_sha256"]),
        ("standard_config", fb["standard_config_path"], fb["expected_standard_config_sha256"]),
    ]
    actual: Dict[str, str] = {}
    for label, rel, expected in checks:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Frozen baseline {label} not found: {p}")
        digest = sha256_file(p)
        if digest != expected:
            raise ValueError(
                f"Frozen baseline {label} hash mismatch! expected={expected}, actual={digest}"
            )
        actual[f"{label}_sha256"] = digest
    return actual


def _sample_group_case(
    case_id: str,
    group: Dict[str, Any],
    seed: int,
    cfg: Dict[str, Any],
) -> CaseData:
    rng = np.random.default_rng(seed)
    sim = cfg["simulation"]
    id_r = cfg["id_ranges"]
    ood_r = cfg["ood_ranges"]

    disc_pool = ood_r["discretizations"] if group["shift_mesh"] else id_r["discretizations"]
    disc_idx = int(rng.integers(0, len(disc_pool)))
    nx, ny, nz = (int(disc_pool[disc_idx][0]), int(disc_pool[disc_idx][1]), int(disc_pool[disc_idx][2]))

    lx = float(rng.uniform(*sim["beam_length_range_m"]))
    ly = float(rng.uniform(*sim["beam_width_range_m"]))
    lz = float(rng.uniform(*sim["beam_height_range_m"]))

    e_range = ood_r["youngs_modulus_range_pa"] if group["shift_material"] else id_r["youngs_modulus_range_pa"]
    youngs = float(rng.uniform(*e_range))
    nu = float(rng.uniform(*sim["poissons_ratio_range"]))
    rho = float(rng.uniform(*sim["density_range_kg_m3"]))
    alpha = float(rng.uniform(*sim["damping_alpha_range_s_inv"]))

    f_range = ood_r["peak_force_range_n"] if group["shift_load"] else id_r["peak_force_range_n"]
    peak_force = float(rng.uniform(*f_range))
    sign_z = -1.0 if float(rng.random()) < 0.5 else 1.0
    axial = float(rng.uniform(*sim["axial_fraction_range"]))
    lateral = float(rng.uniform(*sim["lateral_fraction_range"]))
    direction = np.array([axial, lateral, sign_z], dtype=np.float64)

    num_steps = int(sim["num_steps"])
    dt_s = float(sim["dt_s"])
    total_time = dt_s * float(num_steps - 1)
    pulse_duration = float(rng.uniform(*sim["pulse_fraction_range"])) * total_time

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
        num_steps=num_steps,
        dt_s=dt_s,
        peak_force_n=peak_force,
        direction=direction,
        pulse_duration_s=pulse_duration,
    )
    times, disp, vel, acc = simulate_semi_implicit(
        system=system,
        external_forces_n=forces,
        dt_s=dt_s,
        cfl_safety_factor=float(sim["cfl_safety_factor"]),
    )
    peak_t = int(np.argmax(np.linalg.norm(forces.sum(axis=1), axis=1)))
    u_static = solve_static_linear(system, forces[peak_t])
    static_max_disp = float(np.linalg.norm(u_static, axis=1).max())
    dynamic_max_disp = float(np.linalg.norm(disp, axis=2).max())

    # Store group name inside geometry_meta/load_meta while keeping schema split valid
    schema_split = "val" if group["role"] == "calibration" else (
        "test" if group["name"] == "final_id" else "ood"
    )
    case = CaseData(
        case_id=case_id,
        split=schema_split,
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
            "group": str(group["name"]),
            "role": str(group["role"]),
        },
        load_meta={
            **load_meta,
            "shift_mesh": bool(group["shift_mesh"]),
            "shift_material": bool(group["shift_material"]),
            "shift_load": bool(group["shift_load"]),
        },
        solver_meta={
            "method": "linear_cst_tetra_fem_semi_implicit_euler",
            "dt_s": dt_s,
            "dt_crit_s": float(system.dt_crit_s),
            "stability_ratio": float(dt_s / system.dt_crit_s),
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


def prepare_verified_datasets(
    config_path: Union[str, Path],
    output_dir: Union[str, Path],
    repo_root: Union[str, Path] = ".",
) -> Dict[str, Any]:
    """Verify frozen v0.1 hashes, generate disjoint calibration & final datasets, write protocol_lock.json."""
    cfg = load_verified_config(config_path)
    baseline_hashes = verify_frozen_baseline_hashes(cfg, repo_root)
    config_hash = sha256_file(config_path)

    out_dir = Path(output_dir)
    cases_dir = out_dir / "data" / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    seed_ns = int(cfg["seed_namespace"])
    entries: List[Dict[str, Any]] = []
    group_counts: Dict[str, int] = {}
    all_seeds: List[int] = []
    all_ids: List[str] = []

    for group in cfg["groups"]:
        gname = str(group["name"])
        gcount = int(group["count"])
        offset = int(group["seed_offset"])
        group_counts[gname] = gcount

        for i in range(gcount):
            case_id = f"{gname}_{i:03d}"
            case_seed = int(seed_ns * 100000 + offset + i)
            case = _sample_group_case(case_id=case_id, group=group, seed=case_seed, cfg=cfg)
            npz_name, json_name = case.save(cases_dir)
            case_sha = sha256_file(cases_dir / npz_name)
            json_sha = sha256_file(cases_dir / json_name)
            all_ids.append(case_id)
            all_seeds.append(case_seed)
            entries.append(
                {
                    "case_id": case_id,
                    "group": gname,
                    "role": str(group["role"]),
                    "split": case.split,
                    "seed": case_seed,
                    "npz_relpath": f"cases/{npz_name}",
                    "json_relpath": f"cases/{json_name}",
                    "npz_sha256": case_sha,
                    "json_sha256": json_sha,
                    "num_nodes": int(case.rest_positions.shape[0]),
                    "num_tetra_cells": int(case.tetra_cells.shape[0]),
                    "mesh_dims": list(case.geometry_meta["mesh_dims"]),
                    "youngs_modulus_pa": float(case.material["youngs_modulus_pa"]),
                    "peak_force_n": float(case.load_meta["peak_force_n"]),
                    "stability_ratio": float(case.solver_meta["stability_ratio"]),
                    "max_disp_over_length": float(case.solver_meta["max_disp_over_length"]),
                    "shift_mesh": bool(group["shift_mesh"]),
                    "shift_material": bool(group["shift_material"]),
                    "shift_load": bool(group["shift_load"]),
                }
            )

    if len(set(all_ids)) != len(all_ids):
        raise RuntimeError("Duplicate case_id detected.")
    if len(set(all_seeds)) != len(all_seeds):
        raise RuntimeError("Duplicate seed detected.")

    # Confirm zero overlap with standard v0.1 seed space (2026 * 100000 + ...)
    v01_seed_lo = 2026 * 100000
    v01_seed_hi = 2027 * 100000
    if any(v01_seed_lo <= s < v01_seed_hi for s in all_seeds):
        raise RuntimeError("Seed overlap with frozen v0.1 dataset detected!")

    elapsed_s = float(time.perf_counter() - t0)
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_name": cfg["experiment_name"],
        "protocol_version": cfg["protocol_version"],
        "seed_namespace": seed_ns,
        "units": dict(SI_UNITS),
        "num_steps": int(cfg["simulation"]["num_steps"]),
        "dt_s": float(cfg["simulation"]["dt_s"]),
        "group_counts": group_counts,
        "role_counts": {
            "calibration": sum(1 for e in entries if e["role"] == "calibration"),
            "final": sum(1 for e in entries if e["role"] == "final"),
        },
        "exclusions": [],
        "generation_time_s": elapsed_s,
        "cases": entries,
    }
    manifest_path = out_dir / "data" / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    manifest_sha = sha256_file(manifest_path)

    lock = {
        "protocol_version": cfg["protocol_version"],
        "experiment_name": cfg["experiment_name"],
        "config_sha256": config_hash,
        "frozen_baseline_hashes": baseline_hashes,
        "dataset_manifest_sha256": manifest_sha,
        "calibration_case_ids": [e["case_id"] for e in entries if e["role"] == "calibration"],
        "final_case_ids": [e["case_id"] for e in entries if e["role"] == "final"],
        "group_counts": group_counts,
        "predeclared_metrics": {
            "disp_vec_rmse_tol_m": float(cfg["risk_protocol"]["disp_vec_rmse_tol_m"]),
            "disp_nrmse_tol": float(cfg["risk_protocol"]["disp_nrmse_tol"]),
            "early_warning_steps": int(cfg["risk_protocol"]["early_warning_steps"]),
            "max_unsafe_acceptance_rate": float(cfg["risk_protocol"]["max_unsafe_acceptance_rate"]),
            "zero_denom_eps": float(cfg["risk_protocol"]["zero_denom_eps"]),
        },
        "note": (
            "Protocol locked BEFORE evaluating any final_* holdout case. "
            "No model training, normalization fitting, or threshold tuning may use final_* cases."
        ),
    }
    lock_path = out_dir / "protocol_lock.json"
    with lock_path.open("w", encoding="utf-8") as f:
        json.dump(lock, f, indent=2)
    return lock


def _verify_sidecar_doc(
    sc_doc: Dict[str, Any],
    manifest: Dict[str, Any],
    manifest_path: Path,
) -> Dict[str, Dict[str, Any]]:
    """Strictly verify companion sidecar_hashes.json self-digest, manifest digest, exact case set, and bindings."""
    if "sidecar_doc_sha256" not in sc_doc or not isinstance(sc_doc["sidecar_doc_sha256"], str):
        raise ValueError("sidecar_hashes.json missing required 'sidecar_doc_sha256'.")
    body = {k: v for k, v in sc_doc.items() if k != "sidecar_doc_sha256"}
    recomputed = sha256_json(body)
    if sc_doc["sidecar_doc_sha256"] != recomputed:
        raise ValueError(
            f"sidecar_hashes.json canonical self-digest mismatch: "
            f"recorded={sc_doc['sidecar_doc_sha256']}, computed={recomputed}"
        )

    expected_m_sha = sc_doc.get("manifest_sha256")
    if not isinstance(expected_m_sha, str) or not expected_m_sha:
        raise ValueError("sidecar_hashes.json missing required 'manifest_sha256'.")
    actual_m_sha = sha256_file(manifest_path)
    if actual_m_sha != expected_m_sha:
        raise ValueError(
            f"Dataset manifest SHA-256 mismatch against sidecar_hashes.json: "
            f"expected={expected_m_sha}, actual={actual_m_sha}"
        )

    cases_obj = sc_doc.get("cases")
    if not isinstance(cases_obj, dict):
        raise ValueError("sidecar_hashes.json 'cases' field must be an object mapping case_id -> record.")
    manifest_entries = manifest["cases"]
    manifest_ids = [e["case_id"] for e in manifest_entries]
    if len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Manifest contains duplicate case_id entries.")
    if int(sc_doc.get("num_cases", -1)) != len(manifest_entries):
        raise ValueError(
            f"sidecar_hashes.json num_cases mismatch: recorded={sc_doc.get('num_cases')}, manifest={len(manifest_entries)}"
        )
    if set(cases_obj.keys()) != set(manifest_ids):
        missing = sorted(set(manifest_ids) - set(cases_obj.keys()))
        extra = sorted(set(cases_obj.keys()) - set(manifest_ids))
        raise ValueError(f"sidecar_hashes.json case set mismatch: missing={missing}, extra={extra}")

    for e in manifest_entries:
        cid = e["case_id"]
        rec = cases_obj[cid]
        if not isinstance(rec, dict):
            raise ValueError(f"sidecar_hashes.json record for {cid} must be an object.")
        jsha = rec.get("json_sha256")
        if not isinstance(jsha, str) or not jsha:
            raise ValueError(f"sidecar_hashes.json missing json_sha256 for {cid}.")
        if e.get("json_sha256") is not None and e["json_sha256"] != jsha:
            raise ValueError(f"sidecar_hashes.json json_sha256 conflicts with manifest for {cid}.")
        if rec.get("npz_sha256") != e.get("npz_sha256"):
            raise ValueError(f"sidecar_hashes.json npz_sha256 mismatch with manifest for {cid}.")
        if int(rec.get("seed", -1)) != int(e["seed"]):
            raise ValueError(f"sidecar_hashes.json seed mismatch with manifest for {cid}.")
        if rec.get("split") != e["split"]:
            raise ValueError(f"sidecar_hashes.json split mismatch with manifest for {cid}.")
        if rec.get("role") != e["role"]:
            raise ValueError(f"sidecar_hashes.json role mismatch with manifest for {cid}.")
        if rec.get("group") != e["group"]:
            raise ValueError(f"sidecar_hashes.json group mismatch with manifest for {cid}.")
    return cases_obj


def load_group_cases(
    data_dir: Union[str, Path],
    role: str,
    verify_integrity: bool = True,
    sidecar_hashes_path: Optional[Union[str, Path]] = None,
) -> Tuple[List[CaseData], List[Dict[str, Any]]]:
    """Load cases for one role with fail-closed path, SHA-256, companion-digest, and metadata binding checks."""
    d_dir = Path(data_dir)
    manifest_path = d_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    manifest_ids = [e["case_id"] for e in manifest["cases"]]
    if len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Manifest contains duplicate case_id entries.")

    sidecar_map: Dict[str, Dict[str, Any]] = {}
    if sidecar_hashes_path is not None:
        sp: Optional[Path] = Path(sidecar_hashes_path)
        if verify_integrity and not sp.exists():
            raise ValueError(f"Explicit sidecar_hashes_path does not exist: {sp}")
    else:
        default_sp = d_dir.parent / "sidecar_hashes.json"
        sp = default_sp if default_sp.exists() else None

    if sp is not None and sp.exists():
        with sp.open("r", encoding="utf-8") as f:
            sc_doc = json.load(f)
        if verify_integrity:
            sidecar_map = _verify_sidecar_doc(sc_doc, manifest, manifest_path)
        else:
            sidecar_map = dict(sc_doc.get("cases", {}))

    cases: List[CaseData] = []
    entries: List[Dict[str, Any]] = []
    for e in manifest["cases"]:
        if e["role"] != role:
            continue
        npz_path = _safe_resolve_under(d_dir, e["npz_relpath"])
        json_path = _safe_resolve_under(d_dir, e["json_relpath"])

        if verify_integrity:
            if not npz_path.exists():
                raise ValueError(f"Missing NPZ file for {e['case_id']}: {e['npz_relpath']}")
            if not json_path.exists():
                raise ValueError(f"Missing JSON sidecar for {e['case_id']}: {e['json_relpath']}")

            expected_npz_sha = e.get("npz_sha256")
            if not isinstance(expected_npz_sha, str) or not expected_npz_sha:
                raise ValueError(f"Manifest missing npz_sha256 for {e['case_id']}.")
            actual_npz_sha = sha256_file(npz_path)
            if actual_npz_sha != expected_npz_sha:
                raise ValueError(
                    f"NPZ hash mismatch for {e['case_id']}: expected={expected_npz_sha}, actual={actual_npz_sha}"
                )

            expected_json_sha = e.get("json_sha256")
            if expected_json_sha is None and e["case_id"] in sidecar_map:
                expected_json_sha = sidecar_map[e["case_id"]].get("json_sha256")
            if not isinstance(expected_json_sha, str) or not expected_json_sha:
                raise ValueError(
                    f"Missing expected json_sha256 for {e['case_id']} "
                    "(not in manifest and no valid companion sidecar_hashes.json record)."
                )
            actual_json_sha = sha256_file(json_path)
            if actual_json_sha != expected_json_sha:
                raise ValueError(
                    f"JSON sidecar hash mismatch for {e['case_id']}: "
                    f"expected={expected_json_sha}, actual={actual_json_sha}"
                )

        case = CaseData.load(npz_path, json_path)

        if verify_integrity:
            if case.case_id != e["case_id"]:
                raise ValueError(f"case_id mismatch: manifest={e['case_id']}, sidecar={case.case_id}")
            if int(case.seed) != int(e["seed"]):
                raise ValueError(f"seed mismatch for {case.case_id}: manifest={e['seed']}, sidecar={case.seed}")
            if case.split != e["split"]:
                raise ValueError(f"split mismatch for {case.case_id}: manifest={e['split']}, sidecar={case.split}")
            if case.units != manifest["units"]:
                raise ValueError(f"units mismatch for {case.case_id}: manifest={manifest['units']}, sidecar={case.units}")
            if case.geometry_meta.get("role") != e["role"]:
                raise ValueError(
                    f"role mismatch for {case.case_id}: manifest={e['role']}, sidecar={case.geometry_meta.get('role')}"
                )
            if case.geometry_meta.get("group") != e["group"]:
                raise ValueError(
                    f"group mismatch for {case.case_id}: manifest={e['group']}, sidecar={case.geometry_meta.get('group')}"
                )

        cases.append(case)
        entries.append(e)
    return cases, entries


def write_sidecar_hashes(work_dir: Union[str, Path]) -> Dict[str, Any]:
    """Create non-destructive companion sidecar_hashes.json; refuses silent overwrite unless identical."""
    w_dir = Path(work_dir)
    d_dir = w_dir / "data"
    manifest_path = d_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    m_sha = sha256_file(manifest_path)

    manifest_ids = [e["case_id"] for e in manifest["cases"]]
    if len(set(manifest_ids)) != len(manifest_ids):
        raise ValueError("Manifest contains duplicate case_id entries.")

    case_records: Dict[str, Dict[str, Any]] = {}
    for e in manifest["cases"]:
        npz_path = _safe_resolve_under(d_dir, e["npz_relpath"])
        json_path = _safe_resolve_under(d_dir, e["json_relpath"])
        expected_npz_sha = e.get("npz_sha256")
        if not isinstance(expected_npz_sha, str) or not expected_npz_sha:
            raise ValueError(f"Manifest missing npz_sha256 for {e['case_id']}.")
        actual_npz_sha = sha256_file(npz_path)
        if actual_npz_sha != expected_npz_sha:
            raise ValueError(
                f"Existing NPZ hash mismatch for {e['case_id']}: expected={expected_npz_sha}, actual={actual_npz_sha}"
            )
        actual_json_sha = sha256_file(json_path)
        if e.get("json_sha256") is not None and actual_json_sha != e["json_sha256"]:
            raise ValueError(
                f"Existing JSON sidecar hash mismatch for {e['case_id']}: "
                f"expected={e['json_sha256']}, actual={actual_json_sha}"
            )
        # Validate JSON sidecar bindings immediately
        case = CaseData.load(npz_path, json_path)
        if (
            case.case_id != e["case_id"]
            or int(case.seed) != int(e["seed"])
            or case.split != e["split"]
            or case.units != manifest["units"]
            or case.geometry_meta.get("role") != e["role"]
            or case.geometry_meta.get("group") != e["group"]
        ):
            raise ValueError(f"Sidecar metadata binding failed for {e['case_id']}.")
        case_records[e["case_id"]] = {
            "npz_sha256": actual_npz_sha,
            "json_sha256": actual_json_sha,
            "seed": int(e["seed"]),
            "split": str(e["split"]),
            "role": str(e["role"]),
            "group": str(e["group"]),
        }

    doc: Dict[str, Any] = {
        "schema": "sidecar_hashes_v1",
        "manifest_sha256": m_sha,
        "manifest_modified": False,
        "num_cases": len(case_records),
        "cases": case_records,
    }
    doc["sidecar_doc_sha256"] = sha256_json(doc)
    out_path = w_dir / "sidecar_hashes.json"
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        _verify_sidecar_doc(existing, manifest, manifest_path)
        if existing.get("sidecar_doc_sha256") != doc["sidecar_doc_sha256"] or existing != doc:
            raise ValueError(
                f"Refusing to silently overwrite existing sidecar_hashes.json with differing content: {out_path}"
            )
        return existing
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return doc
