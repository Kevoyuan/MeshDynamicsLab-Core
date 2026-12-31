"""N2/N3/N4 runner with strict frozen replay preflight, matched cutbacks, and honest accounting."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .fem import assemble_fem_system, solve_static_linear
from .nonlinear_data import NonlinearCase, generate_nonlinear_datasets, load_grid_cases, load_nonlinear_config
from .nonlinear_fem import (
    NonlinearMeshCache,
    assemble_energy_and_internal_force,
    compute_sampled_residual_norm,
    make_sampled_dof_scheme,
    solve_load_path,
    solve_newton_step,
)
from .nonlinear_models import (
    ECSWWeights,
    NonlinearGNNBundle,
    PODBasis,
    PODRidgeModel,
    fit_ecsw_element_weights,
    fit_pod_basis,
    fit_pod_ridge,
    load_nonlinear_gnn,
    solve_pod_galerkin_path,
    train_nonlinear_gnn,
)
from .risk import _binary_detection_stats, _pr_auc
from .verified_protocol import sha256_file, sha256_json

# Methods that enforce exact nonlinear equilibrium tolerance (r_abs <= tol or r_rel <= tol, J > 0)
EXACT_EQUILIBRIUM_METHODS = {
    "ref_newton_previous",
    "ref_newton_secant",
    "ws_pod_ridge_newton",
    "ws_gnn_newton",
}


def _rel_l2(pred: np.ndarray, ref: np.ndarray, eps: float = 1e-12) -> float:
    denom = float(np.linalg.norm(ref))
    if denom <= eps:
        return 0.0 if float(np.linalg.norm(pred)) <= eps else float("nan")
    return float(np.linalg.norm(pred - ref) / denom)


def _case_path_metrics(u_pred: np.ndarray, u_ref: np.ndarray) -> Dict[str, float]:
    errs_rel = [_rel_l2(u_pred[k], u_ref[k]) for k in range(1, u_ref.shape[0])]
    errs_abs = [float(np.linalg.norm(u_pred[k] - u_ref[k])) for k in range(1, u_ref.shape[0])]
    return {
        "mean_rel_l2": float(np.mean(errs_rel)),
        "max_rel_l2": float(np.max(errs_rel)),
        "end_rel_l2": float(errs_rel[-1]),
        "mean_abs_l2_m": float(np.mean(errs_abs)),
        "end_abs_l2_m": float(errs_abs[-1]),
    }


def build_post_hoc_integrity_manifest(
    source_dir: Union[str, Path],
    config_path: Union[str, Path],
) -> Dict[str, Any]:
    """Build an immutable post-hoc snapshot integrity manifest over existing frozen v0.3 artifacts.

    Does NOT modify any file inside source_dir.
    """
    src = Path(source_dir)
    cfg = load_nonlinear_config(config_path)
    cfg_sha = sha256_file(config_path)

    plock_path = src / "protocol_lock.json"
    with plock_path.open("r", encoding="utf-8") as f:
        plock = json.load(f)
    plock_body = {k: v for k, v in plock.items() if k != "protocol_sha256"}
    if sha256_json(plock_body) != plock.get("protocol_sha256"):
        raise ValueError("protocol_lock.json canonical protocol_sha256 self-digest mismatch!")
    if plock.get("config_sha256") != cfg_sha:
        raise ValueError("config_sha256 mismatch against protocol_lock.json!")

    manifest_path = src / "data" / "manifest.json"
    m_sha = sha256_file(manifest_path)
    if m_sha != plock.get("manifest_sha256"):
        raise ValueError("data/manifest.json SHA-256 mismatch against protocol_lock.json!")

    files: Dict[str, str] = {
        "protocol_lock.json": sha256_file(plock_path),
        "data/manifest.json": m_sha,
    }
    for opt_file in ("summary.json", "sample_traces.json"):
        p = src / opt_file
        if p.exists():
            files[opt_file] = sha256_file(p)

    grids_info: Dict[str, Any] = {}
    for g_spec in cfg["grids"]:
        gname = str(g_spec["name"])
        gdir = src / "models" / gname
        pol_p = gdir / "policy_lock.json"
        npz_p = gdir / "pod_and_ecsw.npz"
        if not pol_p.exists() or not npz_p.exists():
            raise ValueError(f"Missing required model artifacts for grid '{gname}' in {gdir}.")
        with pol_p.open("r", encoding="utf-8") as f:
            pol = json.load(f)
        pol_body = {k: v for k, v in pol.items() if k != "policy_sha256"}
        if sha256_json(pol_body) != pol.get("policy_sha256"):
            raise ValueError(f"policy_lock.json canonical self-digest mismatch for {gname}!")

        files[f"models/{gname}/policy_lock.json"] = sha256_file(pol_p)
        files[f"models/{gname}/pod_and_ecsw.npz"] = sha256_file(npz_p)

        gnn_status = pol.get("gnn_status", "NOT_RUN")
        gnn_pt = gdir / "nonlinear_gnn.pt"
        gnn_meta = gdir / "gnn_meta.json"
        if gnn_status == "TRAINED":
            if not gnn_pt.exists() or not gnn_meta.exists():
                raise ValueError(f"Missing GNN checkpoint/meta for trained grid '{gname}'.")
            files[f"models/{gname}/nonlinear_gnn.pt"] = sha256_file(gnn_pt)
            files[f"models/{gname}/gnn_meta.json"] = sha256_file(gnn_meta)

        grids_info[gname] = {
            "policy_sha256": pol["policy_sha256"],
            "gnn_status": gnn_status,
            "selected_rank": pol["pod_ridge_selection"]["selected_rank"],
            "selected_alpha": pol["pod_ridge_selection"]["selected_alpha"],
        }

    doc: Dict[str, Any] = {
        "schema": "nonlinear_v03_artifact_integrity_v1",
        "provenance_type": "post_hoc_frozen_snapshot_manifest",
        "note": (
            "Created post-hoc to cryptographically lock original frozen v0.3 artifacts "
            "before strict separate-directory replay. Original v0.3 bytes were not modified."
        ),
        "config_sha256": cfg_sha,
        "protocol_sha256": plock["protocol_sha256"],
        "manifest_sha256": m_sha,
        "files_sha256": files,
        "grids": grids_info,
    }
    doc["integrity_manifest_sha256"] = sha256_json(doc)
    return doc


def verify_nonlinear_replay_preflight(
    source_dir: Union[str, Path],
    config_path: Union[str, Path],
    integrity_manifest: Dict[str, Any],
) -> None:
    """Fail-closed preflight verification of every file and canonical self-digest before replay."""
    src = Path(source_dir)
    if "integrity_manifest_sha256" not in integrity_manifest:
        raise ValueError("Integrity manifest missing 'integrity_manifest_sha256'.")
    body = {k: v for k, v in integrity_manifest.items() if k != "integrity_manifest_sha256"}
    if sha256_json(body) != integrity_manifest["integrity_manifest_sha256"]:
        raise ValueError("Integrity manifest canonical self-digest mismatch!")
    if sha256_file(config_path) != integrity_manifest.get("config_sha256"):
        raise ValueError("Config SHA-256 mismatch against integrity manifest!")

    for rel, expected_sha in integrity_manifest["files_sha256"].items():
        p = src / rel
        if not p.exists():
            raise ValueError(f"Replay preflight failed — missing file: {rel}")
        actual = sha256_file(p)
        if actual != expected_sha:
            raise ValueError(f"Replay preflight SHA-256 mismatch for {rel}: expected={expected_sha}, actual={actual}")

    # Verify canonical self-digests on protocol_lock and every policy_lock
    with (src / "protocol_lock.json").open("r", encoding="utf-8") as f:
        plock = json.load(f)
    if sha256_json({k: v for k, v in plock.items() if k != "protocol_sha256"}) != plock.get("protocol_sha256"):
        raise ValueError("protocol_lock.json self-digest mismatch during replay preflight!")
    if plock.get("protocol_sha256") != integrity_manifest.get("protocol_sha256"):
        raise ValueError("protocol_sha256 mismatch against integrity manifest!")

    for gname, ginfo in integrity_manifest["grids"].items():
        pol_p = src / "models" / gname / "policy_lock.json"
        with pol_p.open("r", encoding="utf-8") as f:
            pol = json.load(f)
        if sha256_json({k: v for k, v in pol.items() if k != "policy_sha256"}) != pol.get("policy_sha256"):
            raise ValueError(f"policy_lock.json self-digest mismatch for {gname}!")
        if pol.get("policy_sha256") != ginfo["policy_sha256"]:
            raise ValueError(f"policy_sha256 mismatch for {gname} against integrity manifest!")


def _evaluate_detector_calibration(
    cache: NonlinearMeshCache,
    pod_ridge: PODRidgeModel,
    cal_cases: List[NonlinearCase],
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    for c in cal_cases:
        if c.role not in ("val_cal", "val_tune"):
            raise ValueError(f"Risk calibration leakage guard: got role='{c.role}'.")

    rp = cfg["risk_policy"]
    floor_n = float(cfg["solver"]["force_norm_floor_n"])
    rel_tol_err = float(rp["rel_l2_error_tol"])
    abs_tol_err = float(rp["abs_l2_error_floor_m"])
    max_u_acc = float(rp["max_unsafe_acceptance_rate"])
    n_cand = int(rp["num_threshold_candidates"])
    id_r = cfg["id_ranges"]

    schemes = {
        f"sampled_{int(round(cov * 100))}_residual": make_sampled_dof_scheme(cache, float(cov))
        for cov in rp["sampled_coverages"]
    }

    y_list: List[bool] = []
    score_lists: Dict[str, List[float]] = {
        "full_residual": [],
        **{k: [] for k in schemes},
        "input_ood_flag": [],
    }
    for c in cal_cases:
        e_pa = float(c.material["youngs_modulus_pa"])
        nu = float(c.material["poissons_ratio"])
        f_pk = float(c.load_meta["peak_force_n"])
        ood = 1.0 if (
            not (id_r["youngs_modulus_range_pa"][0] <= e_pa <= id_r["youngs_modulus_range_pa"][1])
            or f_pk > id_r["peak_force_range_n"][1] * 1.001
        ) else 0.0
        for k in range(1, c.u_m.shape[0]):
            gk = float(c.gammas[k])
            f_ext = gk * c.f_ext_peak_n
            u_p = pod_ridge.predict_state(c, gk)
            _, f_int, min_j, ok = assemble_energy_and_internal_force(cache, u_p, e_pa, nu)
            if ok and min_j > 1e-4:
                r_v = f_int[cache.free_dofs] - f_ext.reshape(-1)[cache.free_dofs]
                r_full = float(np.linalg.norm(r_v) / max(float(np.linalg.norm(f_ext.reshape(-1)[cache.free_dofs])), floor_n))
            else:
                r_full = 10.0
            score_lists["full_residual"].append(r_full)

            for sname, (sdofs, selems) in schemes.items():
                _, srel, sminj, sok = compute_sampled_residual_norm(cache, u_p, f_ext, e_pa, nu, sdofs, selems, floor_n)
                score_lists[sname].append(float(srel) if (sok and sminj > 1e-4 and math.isfinite(srel)) else 10.0)
            score_lists["input_ood_flag"].append(ood)

            rel_e = _rel_l2(u_p, c.u_m[k])
            abs_e = float(np.linalg.norm(u_p - c.u_m[k]))
            bad_err = (not math.isfinite(rel_e)) or (not math.isfinite(abs_e))
            y_list.append(bool(bad_err or (rel_e > rel_tol_err and abs_e > abs_tol_err) or (not ok) or min_j <= 0.0))

    y_arr = np.asarray(y_list, dtype=np.bool_)
    det_locks: Dict[str, Any] = {}
    for dname, sl in score_lists.items():
        s_arr = np.asarray(sl, dtype=np.float64)
        lo, hi = float(np.min(s_arr)), float(np.max(s_arr))
        grid = np.unique(np.concatenate([[lo - 1e-12], np.quantile(s_arr, np.linspace(0.0, 1.0, n_cand)), [hi + 1e-12]]))
        feasible = []
        for thr in grid:
            st = _binary_detection_stats(y_arr, s_arr >= float(thr))
            if st["unsafe_acceptance_rate"] <= max_u_acc:
                feasible.append((st["coverage"], -st["unsafe_acceptance_rate"], float(thr), st))
        ap = _pr_auc(y_arr, s_arr)
        if not feasible:
            det_locks[dname] = {
                "abstained": True,
                "threshold": float(lo - 1e-12),
                "calibration_ap": ap,
                "calibration_stats": _binary_detection_stats(y_arr, np.ones_like(y_arr)),
            }
        else:
            feasible.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            best = feasible[0]
            det_locks[dname] = {
                "abstained": False,
                "threshold": best[2],
                "calibration_ap": ap,
                "calibration_stats": best[3],
            }
    return det_locks, schemes


def _run_warmstart_path(
    cache: NonlinearMeshCache,
    case: NonlinearCase,
    predictor_kind: str,
    cfg: Dict[str, Any],
    pod_ridge: Optional[PODRidgeModel] = None,
    gnn: Optional[NonlinearGNNBundle] = None,
    accept_scheme: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
    max_cutbacks: Optional[int] = None,
) -> Dict[str, Any]:
    """Safeguarded warm-start Newton (with MATCHED adaptive load cutbacks) or risk-gated approximate accept.

    Charges EVERY failed parent attempt, cutback substep, prediction, check, assembly, solve, and line search.
    """
    t_total = time.perf_counter()
    sc = cfg["solver"]
    cb_limit = int(sc["max_cutbacks"]) if max_cutbacks is None else int(max_cutbacks)
    e_pa = float(case.material["youngs_modulus_pa"])
    nu = float(case.material["poissons_ratio"])
    gammas = case.gammas
    n_states = int(gammas.size)

    u_out = np.zeros((n_states, cache.n_nodes, 3), dtype=np.float64)
    u_prev = np.zeros((cache.n_nodes, 3), dtype=np.float64)
    f_prev = np.zeros((cache.n_nodes, 3), dtype=np.float64)

    pred_ms = 0.0
    check_ms = 0.0
    asm_ms = 0.0
    solve_ms = 0.0
    ls_ms = 0.0
    total_iters = 0
    total_ls_evals = 0
    total_substeps = 0
    total_cutbacks = 0
    rejected_inits = 0
    accepted_approx = 0
    fallback_newton = 0
    step_iters = [0]
    step_mode = ["INIT"]
    converged = True
    fail_reason = None

    def _predict_u(gk: float, u_lo: np.ndarray, f_lo: np.ndarray, f_hi: np.ndarray) -> np.ndarray:
        nonlocal pred_ms
        t0 = time.perf_counter()
        if predictor_kind == "pod_ridge":
            assert pod_ridge is not None
            up = pod_ridge.predict_state(case, gk)
        elif predictor_kind == "gnn":
            assert gnn is not None
            up = gnn.predict_increment(u_lo, f_hi, f_lo, e_pa, nu)
        else:
            raise ValueError(predictor_kind)
        pred_ms += (time.perf_counter() - t0) * 1000.0
        return up

    def _solve_interval(g_lo: float, g_hi: float, u_lo: np.ndarray, f_lo: np.ndarray, u_init: np.ndarray, depth: int):
        nonlocal total_substeps, total_cutbacks, rejected_inits, asm_ms, solve_ms, ls_ms, total_ls_evals
        f_hi = g_hi * case.f_ext_peak_n
        res = solve_newton_step(
            cache,
            f_hi,
            e_pa,
            nu,
            u_init_m=u_init,
            u_fallback_m=u_lo,
            abs_tol_n=float(sc["abs_tol_n"]),
            rel_tol=float(sc["rel_tol"]),
            force_norm_floor_n=float(sc["force_norm_floor_n"]),
            max_iter=int(sc["max_iter"]),
            min_j_accept=float(sc["min_j_accept"]),
        )
        total_substeps += 1
        asm_ms += res.assembly_ms
        solve_ms += res.solve_ms
        ls_ms += res.energy_ls_ms
        total_ls_evals += res.line_search_evals
        if res.rejected_initial_guess:
            rejected_inits += 1
        if res.converged or depth >= cb_limit:
            return res, res.iterations
        # Cutback: bisect load interval starting from last converged u_lo (identical policy to ref_newton!)
        total_cutbacks += 1
        g_mid = 0.5 * (g_lo + g_hi)
        u_mid_guess = u_lo if depth > 0 else _predict_u(g_mid, u_lo, f_lo, g_mid * case.f_ext_peak_n)
        r1, it1 = _solve_interval(g_lo, g_mid, u_lo, f_lo, u_mid_guess, depth + 1)
        if not r1.converged:
            return r1, res.iterations + it1
        f_mid = g_mid * case.f_ext_peak_n
        r2, it2 = _solve_interval(g_mid, g_hi, r1.u_m, f_mid, r1.u_m, depth + 1)
        return r2, res.iterations + it1 + it2

    for k in range(1, n_states):
        g_prev = float(gammas[k - 1])
        gk = float(gammas[k])
        f_curr = gk * case.f_ext_peak_n
        u_prop = _predict_u(gk, u_prev, f_prev, f_curr)

        # Risk-calibrated approximate acceptance (Method E, explicitly NOT exact equilibrium!)
        if accept_scheme is not None:
            sdofs, selems, thr = accept_scheme
            t0 = time.perf_counter()
            raw_ok = (
                np.all(np.isfinite(u_prop))
                and float(np.max(np.abs(u_prop[cache.mesh.fixed_mask]))) <= 1e-12
            )
            if raw_ok:
                _, srel, sminj, sok = compute_sampled_residual_norm(
                    cache, u_prop, f_curr, e_pa, nu, sdofs, selems, float(sc["force_norm_floor_n"])
                )
                accept_ok = bool(sok and sminj > float(sc["min_j_accept"]) and math.isfinite(srel) and srel < thr)
            else:
                accept_ok = False
            check_ms += (time.perf_counter() - t0) * 1000.0
            if accept_ok:
                u_out[k] = u_prop
                u_prev = u_prop
                f_prev = f_curr
                accepted_approx += 1
                step_iters.append(0)
                step_mode.append("APPROX_ACCEPT")
                continue

        fallback_newton += 1
        res, it_k = _solve_interval(g_prev, gk, u_prev, f_prev, u_prop, 0)
        total_iters += int(it_k)
        step_iters.append(int(it_k))
        if res.converged:
            step_mode.append(
                "WS_NEWTON_CUTBACK" if total_cutbacks > 0 and it_k != res.iterations else (
                    "WS_NEWTON_REJECTED_FALLBACK" if res.rejected_initial_guess else "WS_NEWTON"
                )
            )
        else:
            step_mode.append("FAILED")
        u_out[k] = res.u_m
        if not res.converged:
            converged = False
            fail_reason = f"inc_{k}:{res.failure_reason}"
            break
        u_prev = res.u_m
        f_prev = f_curr

    # Exact global J positivity check on returned path (even for approx-accepted steps!)
    global_positive_j = True
    if converged:
        for k in range(1, n_states):
            _, _, mj, ok = assemble_energy_and_internal_force(cache, u_out[k], e_pa, nu)
            if not ok or mj <= 0.0:
                global_positive_j = False
                break

    return {
        "converged": converged,
        "global_positive_j": global_positive_j,
        "failure_reason": fail_reason,
        "u_m": u_out,
        "total_iters": total_iters,
        "total_ls_evals": total_ls_evals,
        "total_substeps": total_substeps,
        "total_cutbacks": total_cutbacks,
        "rejected_initial_guesses": rejected_inits,
        "accepted_approx_steps": accepted_approx,
        "full_newton_steps": fallback_newton,
        "step_iters": step_iters,
        "step_mode": step_mode,
        "pred_ms": float(pred_ms),
        "check_ms": float(check_ms),
        "asm_ms": float(asm_ms),
        "solve_ms": float(solve_ms),
        "ls_ms": float(ls_ms),
        "total_wall_ms": float((time.perf_counter() - t_total) * 1000.0),
    }


def _aggregate_method_rows(mname: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Converged-only accuracy/timing aggregation alongside explicit failure & path-completion counts."""
    is_exact_eq = mname in EXACT_EQUILIBRIUM_METHODS
    # For uncorrected predictors, finite completion != equilibrium convergence!
    completed_rows = [r for r in rows if r["path_completed"]]
    eq_rows = [r for r in rows if r["equilibrium_converged"]]
    stat_rows = eq_rows if is_exact_eq else completed_rows

    r_l2 = [r["mean_rel_l2"] for r in stat_rows if r["mean_rel_l2"] is not None and math.isfinite(r["mean_rel_l2"])]
    walls_stat = [r["total_wall_ms"] for r in stat_rows]
    walls_all = [r["total_wall_ms"] for r in rows]
    its_stat = [r["total_iters"] for r in stat_rows]

    agg: Dict[str, Any] = {
        "method_class": "exact_equilibrium" if is_exact_eq else (
            "approx_equilibrium_rom" if "galerkin" in mname else (
                "approx_risk_accepted" if "risk_accept" in mname else (
                    "oracle" if "oracle" in mname else "uncorrected_predictor"
                )
            )
        ),
        "total_cases": len(rows),
        "path_completed_cases": len(completed_rows),
        "equilibrium_converged_cases": len(eq_rows),
        "failed_cases": len(rows) - (len(eq_rows) if is_exact_eq else len(completed_rows)),
        "mean_rel_l2": float(np.mean(r_l2)) if r_l2 else None,
        "min_case_rel_l2": float(np.min(r_l2)) if r_l2 else None,
        "max_case_rel_l2": float(np.max(r_l2)) if r_l2 else None,
        "mean_wall_ms": float(np.mean(walls_stat)) if walls_stat else None,
        "median_wall_ms": float(np.median(walls_stat)) if walls_stat else None,
        "mean_wall_ms_all_incl_failed": float(np.mean(walls_all)),
        "mean_iters": float(np.mean(its_stat)) if its_stat else None,
        "min_iters": int(np.min(its_stat)) if its_stat else None,
        "max_iters": int(np.max(its_stat)) if its_stat else None,
    }
    if "rejected_inits" in rows[0]:
        agg["total_rejected_inits"] = int(sum(r["rejected_inits"] for r in rows))
    if "total_cutbacks" in rows[0]:
        agg["total_cutbacks"] = int(sum(r["total_cutbacks"] for r in rows))
    if "accepted_approx_steps" in rows[0]:
        agg["mean_accepted_approx_steps"] = float(np.mean([r["accepted_approx_steps"] for r in rows]))

    # Converged/completed-only per-group breakdown with case-level min/max ranges
    by_grp: Dict[str, Any] = {}
    for g in sorted(set(r["group"] for r in rows)):
        gr_all = [r for r in rows if r["group"] == g]
        gr_ok = [r for r in gr_all if (r["equilibrium_converged"] if is_exact_eq else r["path_completed"])]
        gr_l2 = [r["mean_rel_l2"] for r in gr_ok if r["mean_rel_l2"] is not None and math.isfinite(r["mean_rel_l2"])]
        by_grp[g] = {
            "n_total": len(gr_all),
            "n_path_completed": sum(1 for r in gr_all if r["path_completed"]),
            "n_equilibrium_converged": sum(1 for r in gr_all if r["equilibrium_converged"]),
            "n_failed": len(gr_all) - len(gr_ok),
            "mean_rel_l2": float(np.mean(gr_l2)) if gr_l2 else None,
            "min_rel_l2": float(np.min(gr_l2)) if gr_l2 else None,
            "max_rel_l2": float(np.max(gr_l2)) if gr_l2 else None,
            "mean_iters": float(np.mean([r["total_iters"] for r in gr_ok])) if gr_ok else None,
            "mean_wall_ms": float(np.mean([r["total_wall_ms"] for r in gr_ok])) if gr_ok else None,
            "mean_wall_ms_all_incl_failed": float(np.mean([r["total_wall_ms"] for r in gr_all])),
        }
    agg["by_group"] = by_grp
    return agg


def _replay_or_fit_grid(
    g_spec: Dict[str, Any],
    cfg: Dict[str, Any],
    source_dir: Path,
    out_dir: Path,
    run_gnn: bool,
    replay_frozen: bool,
    protocol_lock: Dict[str, Any],
) -> Dict[str, Any]:
    g_name = str(g_spec["name"])
    is_primary = bool(g_spec["is_primary"])
    dims = tuple(int(x) for x in g_spec["mesh_dims"])
    beam_size = tuple(float(x) for x in cfg["coupon"]["beam_size_m"])
    cache = NonlinearMeshCache.build_coupon(beam_size, dims)  # type: ignore[arg-type]

    train_cases, _ = load_grid_cases(source_dir, g_name, role="train")
    val_tune_cases, _ = load_grid_cases(source_dir, g_name, role="val_tune")
    cal_cases, _ = load_grid_cases(source_dir, g_name, role="val_cal")
    if not cal_cases:
        if is_primary:
            raise ValueError(f"Primary grid '{g_name}' requires disjoint val_cal split.")
        cal_cases = val_tune_cases

    src_gdir = source_dir / "models" / g_name
    out_gdir = out_dir / "models" / g_name
    out_gdir.mkdir(parents=True, exist_ok=True)

    # Fit deterministically from TRAIN + VAL_TUNE ONLY
    pod = fit_pod_basis(cache, train_cases, max_rank=max(cfg["pod"]["rank_candidates"]))
    pod_ridge, pr_meta = fit_pod_ridge(
        pod, train_cases, val_tune_cases,
        cfg["pod"]["rank_candidates"],
        cfg["pod"]["ridge_alpha_candidates"],
        degree=int(cfg["pod"]["poly_degree"]),
    )
    sel_rank = int(pr_meta["selected_rank"])
    ecsw = fit_ecsw_element_weights(cache, pod, sel_rank, train_cases, target_fraction=0.25)

    # On strict replay, compare regenerated POD/ECSW arrays & policy against original frozen files — NEVER overwrite source!
    if replay_frozen:
        orig_npz_p = src_gdir / "pod_and_ecsw.npz"
        orig_pol_p = src_gdir / "policy_lock.json"
        if not orig_npz_p.exists() or not orig_pol_p.exists():
            raise ValueError(f"Strict replay missing frozen artifacts in {src_gdir}.")
        with np.load(orig_npz_p, allow_pickle=False) as z:
            if not np.allclose(pod.phi_full, z["phi_full"], rtol=1e-12, atol=1e-12):
                raise ValueError(f"POD phi_full mismatch against frozen artifact for {g_name}!")
            if not np.allclose(pod.singular_values, z["singular_values"], rtol=1e-12, atol=1e-12):
                raise ValueError(f"POD singular_values mismatch for {g_name}!")
            if not np.array_equal(ecsw.elem_indices, z["ecsw_elem_indices"]):
                raise ValueError(f"ECSW elem_indices mismatch for {g_name}!")
            if not np.allclose(ecsw.weights, z["ecsw_weights"], rtol=1e-11, atol=1e-11):
                raise ValueError(f"ECSW weights mismatch for {g_name}!")
        with orig_pol_p.open("r", encoding="utf-8") as f:
            policy_doc = json.load(f)
        if sha256_json({k: v for k, v in policy_doc.items() if k != "policy_sha256"}) != policy_doc.get("policy_sha256"):
            raise ValueError(f"Frozen policy_lock.json self-digest mismatch for {g_name}!")
        if policy_doc["pod_ridge_selection"]["selected_rank"] != sel_rank:
            raise ValueError(f"POD rank mismatch against frozen policy for {g_name}!")
        if float(policy_doc["pod_ridge_selection"]["selected_alpha"]) != float(pr_meta["selected_alpha"]):
            raise ValueError(f"POD alpha mismatch against frozen policy for {g_name}!")
        det_locks = policy_doc["detectors"]
        schemes = {
            f"sampled_{int(round(cov * 100))}_residual": make_sampled_dof_scheme(cache, float(cov))
            for cov in cfg["risk_policy"]["sampled_coverages"]
        }

        # Load frozen GNN checkpoint — NEVER retrain if missing!
        if policy_doc.get("gnn_status") == "TRAINED":
            gnn_pt = src_gdir / "nonlinear_gnn.pt"
            if not gnn_pt.exists():
                raise ValueError(f"Strict replay missing trained GNN checkpoint: {gnn_pt}")
            gnn_bundle: Optional[NonlinearGNNBundle] = load_nonlinear_gnn(cache, src_gdir)
            with (src_gdir / "gnn_meta.json").open("r", encoding="utf-8") as f:
                gnn_meta = json.load(f)
        else:
            gnn_bundle = None
            gnn_meta = {"status": "NOT_RUN", "reason": "not_trained_in_frozen_run"}
    else:
        det_locks, schemes = _evaluate_detector_calibration(cache, pod_ridge, cal_cases, cfg)
        if run_gnn:
            gnn_bundle, gnn_meta = train_nonlinear_gnn(
                cache, train_cases, val_tune_cases, cfg["gnn"],
                seed=int(cfg["seed_namespace"]) + (1 if is_primary else 2),
                num_threads=int(cfg["num_threads"]),
                save_dir=out_gdir,
            )
            gnn_meta["status"] = "TRAINED"
        else:
            gnn_bundle = None
            gnn_meta = {"status": "NOT_RUN", "reason": "budget_cap_reserved_for_low_and_primary"}

        policy_doc = {
            "grid_name": g_name,
            "protocol_manifest_sha256": protocol_lock["manifest_sha256"],
            "pod_ridge_selection": {
                "selected_rank": sel_rank,
                "selected_alpha": pr_meta["selected_alpha"],
                "degree": pr_meta["degree"],
                "val_tune_mean_rel_l2": pr_meta["val_tune_mean_rel_l2"],
            },
            "ecsw_info": {
                "sample_fraction": ecsw.sample_fraction,
                "n_selected_elems": int(ecsw.elem_indices.size),
                "total_elems": cache.n_tets,
                "train_rel_residual": ecsw.train_rel_residual,
            },
            "gnn_status": gnn_meta["status"],
            "calibration_role": cal_cases[0].role,
            "calibration_case_ids": [c.case_id for c in cal_cases],
            "detectors": det_locks,
        }
        policy_doc["policy_sha256"] = sha256_json(policy_doc)
        pol_out = out_gdir / "policy_lock.json"
        if pol_out.exists():
            with pol_out.open("r", encoding="utf-8") as f:
                ex = json.load(f)
            if ex.get("policy_sha256") != policy_doc["policy_sha256"]:
                raise ValueError(f"Refusing to overwrite {pol_out}; policy_sha256 differs!")
        else:
            with pol_out.open("w", encoding="utf-8") as f:
                json.dump(policy_doc, f, indent=2)
        # Fresh runs must save the full basis and hyper-reduction weights
        # required by strict replay preflight.
        np.savez_compressed(
            out_gdir / "pod_and_ecsw.npz",
            phi_full=pod.phi_full,
            singular_values=pod.singular_values,
            energy_cum=pod.energy_cum,
            ecsw_elem_indices=ecsw.elem_indices,
            ecsw_weights=ecsw.weights,
        )

    # Persist exact POD-ridge coefficients & sampling schemes into out_gdir (separate replay dir when replaying)
    np.savez_compressed(
        out_gdir / "pod_ridge_params.npz",
        weights=pod_ridge.weights,
        x_mean=pod_ridge.x_mean,
        x_std=pod_ridge.x_std,
        rank=np.array([pod_ridge.rank], dtype=np.int64),
        alpha=np.array([pod_ridge.alpha], dtype=np.float64),
        degree=np.array([pod_ridge.degree], dtype=np.int64),
    )
    scheme_arrays = {}
    for sname, (sdofs, selems) in schemes.items():
        scheme_arrays[f"{sname}_dofs"] = sdofs
        scheme_arrays[f"{sname}_elems"] = selems
    np.savez_compressed(out_gdir / "sampling_schemes.npz", **scheme_arrays)

    # Now load locked FINAL cases (strictly after model & policy verification!)
    final_cases, final_entries = load_grid_cases(source_dir, g_name, role="final")
    sc = cfg["solver"]
    rp = cfg["risk_policy"]
    floor_n = float(sc["force_norm_floor_n"])
    s25_dofs, s25_elems = schemes["sampled_25_residual"]
    s25_thr = float(det_locks["sampled_25_residual"]["threshold"])
    matched_cb = int(sc["max_cutbacks"])

    methods: Dict[str, List[Dict[str, Any]]] = {}
    def _rec(mname: str, row: Dict[str, Any]) -> None:
        methods.setdefault(mname, []).append(row)

    final_det_y: List[bool] = []
    final_det_scores: Dict[str, List[float]] = {k: [] for k in det_locks}
    id_r = cfg["id_ranges"]
    sample_payload: Optional[Dict[str, Any]] = None

    for c, e in zip(final_cases, final_entries):
        e_pa = float(c.material["youngs_modulus_pa"])
        nu = float(c.material["poissons_ratio"])
        gammas = c.gammas
        u_ref = c.u_m

        # Oracle POD projection (ORACLE, not deployed method)
        u_ora = np.zeros_like(u_ref)
        for k in range(1, u_ref.shape[0]):
            u_ora[k] = pod.project(u_ref[k], sel_rank)
        _rec("oracle_pod_proj", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": True, "equilibrium_converged": False,
            **_case_path_metrics(u_ora, u_ref), "total_iters": 0, "total_wall_ms": 0.0,
        })

        # (A1) Reference Newton - previous (cutbacks=4)
        rp_res = solve_load_path(
            cache, c.f_ext_peak_n, e_pa, nu,
            num_increments=int(sc["num_increments"]), strategy="previous",
            abs_tol_n=float(sc["abs_tol_n"]), rel_tol=float(sc["rel_tol"]),
            force_norm_floor_n=floor_n, max_iter=int(sc["max_iter"]), max_cutbacks=matched_cb,
        )
        _rec("ref_newton_previous", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": rp_res["converged"], "equilibrium_converged": rp_res["converged"],
            **_case_path_metrics(rp_res["u_m"], u_ref),
            "total_iters": rp_res["total_iters"], "total_cutbacks": rp_res["total_cutbacks"],
            "total_wall_ms": rp_res["total_wall_ms"],
        })

        # (A2) Reference Newton - strong secant (cutbacks=4)
        rs_res = solve_load_path(
            cache, c.f_ext_peak_n, e_pa, nu,
            num_increments=int(sc["num_increments"]), strategy="secant",
            abs_tol_n=float(sc["abs_tol_n"]), rel_tol=float(sc["rel_tol"]),
            force_norm_floor_n=floor_n, max_iter=int(sc["max_iter"]), max_cutbacks=matched_cb,
        )
        _rec("ref_newton_secant", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": rs_res["converged"], "equilibrium_converged": rs_res["converged"],
            **_case_path_metrics(rs_res["u_m"], u_ref),
            "total_iters": rs_res["total_iters"], "total_cutbacks": rs_res["total_cutbacks"],
            "total_wall_ms": rs_res["total_wall_ms"],
        })

        # (B1) Cheap linear elastic predictor (path completion != nonlinear equilibrium!)
        t0 = time.perf_counter()
        lin_sys = assemble_fem_system(
            cache.mesh.rest_positions, cache.mesh.tetra_cells, cache.mesh.fixed_mask, e_pa, nu, 1100.0
        )
        u_lin_pk = solve_static_linear(lin_sys, c.f_ext_peak_n)
        u_lin_path = gammas[:, None, None] * u_lin_pk[None, :, :]
        lin_ms = (time.perf_counter() - t0) * 1000.0
        _rec("linear_pred", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": bool(np.all(np.isfinite(u_lin_path))), "equilibrium_converged": False,
            **_case_path_metrics(u_lin_path, u_ref), "total_iters": 0, "total_wall_ms": lin_ms,
        })

        # (B2) Uncorrected POD-ridge predictor (path completion != nonlinear equilibrium!)
        t0 = time.perf_counter()
        u_pr_path = np.zeros_like(u_ref)
        for k in range(1, u_ref.shape[0]):
            u_pr_path[k] = pod_ridge.predict_state(c, float(gammas[k]))
        pr_ms = (time.perf_counter() - t0) * 1000.0
        _rec("pod_ridge_uncorr", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": bool(np.all(np.isfinite(u_pr_path))), "equilibrium_converged": False,
            **_case_path_metrics(u_pr_path, u_ref), "total_iters": 0, "total_wall_ms": pr_ms,
        })

        # Final risk-detector evaluation on raw pod_ridge proposals
        ood = 1.0 if (
            not (id_r["youngs_modulus_range_pa"][0] <= e_pa <= id_r["youngs_modulus_range_pa"][1])
            or float(c.load_meta["peak_force_n"]) > id_r["peak_force_range_n"][1] * 1.001
        ) else 0.0
        for k in range(1, u_ref.shape[0]):
            f_ext = float(gammas[k]) * c.f_ext_peak_n
            _, f_int, min_j, ok = assemble_energy_and_internal_force(cache, u_pr_path[k], e_pa, nu)
            r_full = float(
                np.linalg.norm(f_int[cache.free_dofs] - f_ext.reshape(-1)[cache.free_dofs])
                / max(float(np.linalg.norm(f_ext.reshape(-1)[cache.free_dofs])), floor_n)
            ) if (ok and min_j > 1e-4) else 10.0
            final_det_scores["full_residual"].append(r_full)
            for sname, (sdofs, selems) in schemes.items():
                _, srel, sminj, sok = compute_sampled_residual_norm(cache, u_pr_path[k], f_ext, e_pa, nu, sdofs, selems, floor_n)
                final_det_scores[sname].append(float(srel) if (sok and sminj > 1e-4 and math.isfinite(srel)) else 10.0)
            final_det_scores["input_ood_flag"].append(ood)
            rel_e = _rel_l2(u_pr_path[k], u_ref[k])
            abs_e = float(np.linalg.norm(u_pr_path[k] - u_ref[k]))
            bad_err = (not math.isfinite(rel_e)) or (not math.isfinite(abs_e))
            final_det_y.append(bool(bad_err or (rel_e > float(rp["rel_l2_error_tol"]) and abs_e > float(rp["abs_l2_error_floor_m"])) or (not ok) or min_j <= 0.0))

        # (B3) Uncorrected GNN predictor (path completion != nonlinear equilibrium!)
        if gnn_bundle is not None:
            t0 = time.perf_counter()
            u_gnn_path = gnn_bundle.predict_path(c)
            gnn_ms = (time.perf_counter() - t0) * 1000.0
            _rec("gnn_uncorr", {
                "case_id": c.case_id, "group": c.group,
                "path_completed": bool(np.all(np.isfinite(u_gnn_path))), "equilibrium_converged": False,
                **_case_path_metrics(u_gnn_path, u_ref), "total_iters": 0, "total_wall_ms": gnn_ms,
            })

        # (C1) POD-Galerkin exact reduced subspace Newton (approximate wrt full equilibrium!)
        pg_res = solve_pod_galerkin_path(cache, pod, sel_rank, c.f_ext_peak_n, gammas, e_pa, nu, ecsw=None)
        _rec("pod_galerkin_exact", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": pg_res["converged"], "equilibrium_converged": False,
            **_case_path_metrics(pg_res["u_m"], u_ref),
            "total_iters": pg_res["total_iters"], "total_wall_ms": pg_res["total_wall_ms"],
        })

        # (C2) POD-Galerkin approximate ECSW
        pe_res = solve_pod_galerkin_path(cache, pod, sel_rank, c.f_ext_peak_n, gammas, e_pa, nu, ecsw=ecsw)
        _rec("pod_galerkin_ecsw_approx", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": pe_res["converged"], "equilibrium_converged": False,
            **_case_path_metrics(pe_res["u_m"], u_ref),
            "total_iters": pe_res["total_iters"], "total_wall_ms": pe_res["total_wall_ms"],
        })

        # (D1) Safeguarded POD-ridge warm-start + FULL EXACT Newton (MATCHED max_cutbacks=4!)
        ws_pr = _run_warmstart_path(cache, c, "pod_ridge", cfg, pod_ridge=pod_ridge, max_cutbacks=matched_cb)
        _rec("ws_pod_ridge_newton", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": ws_pr["converged"], "equilibrium_converged": ws_pr["converged"],
            **_case_path_metrics(ws_pr["u_m"], u_ref),
            "total_iters": ws_pr["total_iters"], "total_cutbacks": ws_pr["total_cutbacks"],
            "total_wall_ms": ws_pr["total_wall_ms"], "rejected_inits": ws_pr["rejected_initial_guesses"],
            "step_iters": ws_pr["step_iters"],
        })

        # (D2) Safeguarded GNN warm-start + FULL EXACT Newton (MATCHED max_cutbacks=4!)
        ws_gnn = None
        if gnn_bundle is not None:
            ws_gnn = _run_warmstart_path(cache, c, "gnn", cfg, gnn=gnn_bundle, max_cutbacks=matched_cb)
            _rec("ws_gnn_newton", {
                "case_id": c.case_id, "group": c.group,
                "path_completed": ws_gnn["converged"], "equilibrium_converged": ws_gnn["converged"],
                **_case_path_metrics(ws_gnn["u_m"], u_ref),
                "total_iters": ws_gnn["total_iters"], "total_cutbacks": ws_gnn["total_cutbacks"],
                "total_wall_ms": ws_gnn["total_wall_ms"], "rejected_inits": ws_gnn["rejected_initial_guesses"],
                "step_iters": ws_gnn["step_iters"],
            })

        # (E) Risk-calibrated approximate acceptance (path_completed != exact equilibrium!)
        ra_res = _run_warmstart_path(
            cache, c, "pod_ridge", cfg, pod_ridge=pod_ridge,
            accept_scheme=(s25_dofs, s25_elems, s25_thr), max_cutbacks=matched_cb,
        )
        _rec("risk_accept_pod_s25", {
            "case_id": c.case_id, "group": c.group,
            "path_completed": ra_res["converged"],
            "equilibrium_converged": bool(ra_res["converged"] and ra_res["accepted_approx_steps"] == 0),
            **_case_path_metrics(ra_res["u_m"], u_ref),
            "total_iters": ra_res["total_iters"], "total_cutbacks": ra_res["total_cutbacks"],
            "total_wall_ms": ra_res["total_wall_ms"],
            "accepted_approx_steps": ra_res["accepted_approx_steps"],
            "full_newton_steps": ra_res["full_newton_steps"],
            "rejected_inits": ra_res["rejected_initial_guesses"],
        })

        if is_primary and c.group == "final_combined_ood" and sample_payload is None:
            probe = cache.mesh.probe_node
            sample_payload = {
                "case_id": c.case_id,
                "group": c.group,
                "gammas": gammas.tolist(),
                "peak_force_n": float(c.load_meta["peak_force_n"]),
                "youngs_modulus_pa": e_pa,
                "nl_tip_z_m": u_ref[:, probe, 2].tolist(),
                "lin_tip_z_m": u_lin_path[:, probe, 2].tolist(),
                "pod_ridge_tip_z_m": u_pr_path[:, probe, 2].tolist(),
                "rest_positions": cache.mesh.rest_positions.tolist(),
                "u_ref_end": u_ref[-1].tolist(),
                "u_pod_ridge_end": u_pr_path[-1].tolist(),
                "step_mode_risk_accept": ra_res["step_mode"],
                "step_iters_prev": rp_res["step_iters"],
                "step_iters_secant": rs_res["step_iters"],
                "step_iters_ws_pod": ws_pr["step_iters"],
                "step_iters_ws_gnn": ws_gnn["step_iters"] if ws_gnn is not None else None,
            }

    method_agg = {mname: _aggregate_method_rows(mname, rows) for mname, rows in methods.items()}

    # Repeated matched timing benchmark (1 warmup + 3 repeats on representative final_id case, same 2 CPU threads!)
    bench_case = next((c for c in final_cases if c.group == "final_id"), final_cases[0])
    bench_warmup = int(cfg["benchmark"]["warmup_runs"])
    bench_repeats = int(cfg["benchmark"]["timed_repeats"])
    matched_bench: Dict[str, Any] = {}
    bench_list = ["ref_newton_previous", "ref_newton_secant", "ws_pod_ridge_newton", "risk_accept_pod_s25"]
    if gnn_bundle is not None:
        bench_list.append("ws_gnn_newton")
    for bm in bench_list:
        def _once():
            if bm == "ref_newton_previous":
                return solve_load_path(cache, bench_case.f_ext_peak_n, float(bench_case.material["youngs_modulus_pa"]), float(bench_case.material["poissons_ratio"]), num_increments=int(sc["num_increments"]), strategy="previous", abs_tol_n=float(sc["abs_tol_n"]), rel_tol=float(sc["rel_tol"]), force_norm_floor_n=floor_n, max_iter=int(sc["max_iter"]), max_cutbacks=matched_cb)
            if bm == "ref_newton_secant":
                return solve_load_path(cache, bench_case.f_ext_peak_n, float(bench_case.material["youngs_modulus_pa"]), float(bench_case.material["poissons_ratio"]), num_increments=int(sc["num_increments"]), strategy="secant", abs_tol_n=float(sc["abs_tol_n"]), rel_tol=float(sc["rel_tol"]), force_norm_floor_n=floor_n, max_iter=int(sc["max_iter"]), max_cutbacks=matched_cb)
            if bm == "ws_pod_ridge_newton":
                return _run_warmstart_path(cache, bench_case, "pod_ridge", cfg, pod_ridge=pod_ridge, max_cutbacks=matched_cb)
            if bm == "ws_gnn_newton":
                return _run_warmstart_path(cache, bench_case, "gnn", cfg, gnn=gnn_bundle, max_cutbacks=matched_cb)
            return _run_warmstart_path(cache, bench_case, "pod_ridge", cfg, pod_ridge=pod_ridge, accept_scheme=(s25_dofs, s25_elems, s25_thr), max_cutbacks=matched_cb)

        for _ in range(bench_warmup):
            _once()
        times_ms = []
        conv_ok = True
        for _ in range(bench_repeats):
            r = _once()
            times_ms.append(float(r["total_wall_ms"]))
            conv_ok = conv_ok and bool(r["converged"])
        matched_bench[bm] = {
            "case_id": bench_case.case_id,
            "warmup": bench_warmup,
            "repeats": bench_repeats,
            "num_threads": int(cfg["num_threads"]),
            "converged_all_repeats": conv_ok,
            "median_wall_ms": float(np.median(times_ms)),
            "min_wall_ms": float(np.min(times_ms)),
            "max_wall_ms": float(np.max(times_ms)),
        }

    # Grouped distinct-score AP & explicit false-negative / reject-all denominators
    y_f = np.asarray(final_det_y, dtype=np.bool_)
    final_det: Dict[str, Any] = {}
    for dname, sl in final_det_scores.items():
        s_f = np.asarray(sl, dtype=np.float64)
        thr = float(det_locks[dname]["threshold"])
        st = _binary_detection_stats(y_f, s_f >= thr)
        grid = np.unique(np.quantile(s_f, np.linspace(0.0, 1.0, 41)))
        rc_curve = [
            {
                "coverage": _binary_detection_stats(y_f, s_f >= float(gt))["coverage"],
                "unsafe_acceptance_rate": _binary_detection_stats(y_f, s_f >= float(gt))["unsafe_acceptance_rate"],
            }
            for gt in grid
        ]
        final_det[dname] = {
            "frozen_threshold": thr,
            "abstained_in_calibration": bool(det_locks[dname]["abstained"]),
            "ap": _pr_auc(y_f, s_f),
            "stats": st,
            "rejected_fraction_of_all": float(st["num_alarms"] / max(st["num_steps"], 1)),
            "fn_rate_of_unsafe": float(st["fn_missed_alarms"] / max(st["num_unsafe_steps"], 1)) if st["num_unsafe_steps"] > 0 else None,
            "risk_coverage_curve": rc_curve,
        }

    # Strict break-even rule: NO positive savings reported unless ALL cases achieve exact equilibrium target!
    sec_agg = method_agg["ref_newton_secant"]
    sec_ms = sec_agg["median_wall_ms"]
    breakeven: Dict[str, Any] = {}
    for mname in ("ws_pod_ridge_newton", "ws_gnn_newton", "pod_galerkin_exact", "pod_galerkin_ecsw_approx", "risk_accept_pod_s25"):
        if mname not in method_agg:
            continue
        ma = method_agg[mname]
        if ma["equilibrium_converged_cases"] != ma["total_cases"]:
            breakeven[mname] = {
                "status": "not_eligible_incomplete_or_approx_equilibrium",
                "equilibrium_converged_cases": ma["equilibrium_converged_cases"],
                "total_cases": ma["total_cases"],
            }
            continue
        m_ms = ma["median_wall_ms"]
        saving = sec_ms - m_ms
        if saving > 0.0:
            breakeven[mname] = {
                "saving_ms_per_query": float(saving),
                "speedup_ratio": float(sec_ms / m_ms),
                "status": "positive_savings_matched_equilibrium",
            }
        else:
            breakeven[mname] = {
                "saving_ms_per_query": float(saving),
                "speedup_ratio": float(sec_ms / max(m_ms, 1e-9)),
                "status": "no_positive_savings",
            }

    return {
        "grid_name": g_name,
        "mesh_dims": list(dims),
        "n_nodes": cache.n_nodes,
        "n_tets": cache.n_tets,
        "is_primary": is_primary,
        "matched_max_cutbacks": matched_cb,
        "pod_energy_cum_at_selected_rank": float(pod.energy_cum[sel_rank - 1]),
        "pod_ridge_meta": pr_meta,
        "ecsw_meta": {
            "sample_fraction": ecsw.sample_fraction,
            "n_selected_elems": int(ecsw.elem_indices.size),
            "total_elems": cache.n_tets,
            "train_rel_residual": ecsw.train_rel_residual,
            "build_time_s": ecsw.build_time_s,
        },
        "gnn_meta": gnn_meta,
        "policy_sha256": policy_doc["policy_sha256"],
        "methods": method_agg,
        "matched_benchmark_1w_3r": matched_bench,
        "detection_final": final_det,
        "breakeven_vs_secant": breakeven,
        "sample_payload": sample_payload,
    }


def _make_nonlinear_plots(summary: Dict[str, Any], plots_dir: Path) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []
    prim_name = summary["primary_grid"]
    prim = summary["grids"][prim_name]
    sample = prim["sample_payload"]

    if sample:
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        loads = np.array(sample["gammas"]) * sample["peak_force_n"]
        ax.plot(np.abs(sample["nl_tip_z_m"]), loads, "o-", label="Nonlinear neo-Hookean FEM", linewidth=2.2)
        ax.plot(np.abs(sample["lin_tip_z_m"]), loads, "--", label="Linear elastic CST FEM", linewidth=2.0)
        ax.plot(np.abs(sample["pod_ridge_tip_z_m"]), loads, ":", label="POD-ridge predictor (uncorr.)", linewidth=2.0)
        ax.set_xlabel("|Tip transverse displacement z| [m]")
        ax.set_ylabel("Applied end force [N]")
        ax.set_title(f"Nonlinear vs Linear Load-Displacement ({sample['case_id']}, {prim_name})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p = plots_dir / "load_displacement_nl_vs_lin.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

        rest = np.array(sample["rest_positions"])
        u_ref = np.array(sample["u_ref_end"])
        u_pr = np.array(sample["u_pod_ridge_end"])
        def_ref = rest + u_ref
        err = np.linalg.norm(u_pr - u_ref, axis=1)
        fig = plt.figure(figsize=(8.0, 4.8))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(rest[:, 0], rest[:, 1], rest[:, 2], c="#bbbbbb", s=8, alpha=0.35, label="Rest coupon")
        sc_p = ax.scatter(def_ref[:, 0], def_ref[:, 1], def_ref[:, 2], c=err, cmap="YlOrRd", s=16, label="Deformed (error color)")
        fig.colorbar(sc_p, ax=ax, shrink=0.7, label="|u_POD_ridge - u_ref| [m]")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title(f"3D Finite-Strain Coupon & Error Localization ({sample['case_id']})")
        fig.tight_layout()
        p = plots_dir / "deformed_3d_error.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.2), sharex=True)
        incs = np.arange(1, len(sample["gammas"]))
        ax1.plot(incs, sample["step_iters_prev"][1:], "o-", label="ref_previous (cb=4)", linewidth=1.8)
        ax1.plot(incs, sample["step_iters_secant"][1:], "s-", label="ref_secant (cb=4)", linewidth=1.8)
        ax1.plot(incs, sample["step_iters_ws_pod"][1:], "^--", label="ws_pod_ridge_newton (cb=4)", linewidth=1.8)
        if sample.get("step_iters_ws_gnn"):
            ax1.plot(incs, sample["step_iters_ws_gnn"][1:], "d:", label="ws_gnn_newton (cb=4)", linewidth=1.8)
        ax1.set_ylabel("Newton iterations")
        ax1.set_title(f"Per-Increment Iterations (matched cutbacks=4, {sample['case_id']})")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

        code_map = {"APPROX_ACCEPT": 0, "WS_NEWTON": 1, "WS_NEWTON_CUTBACK": 2, "WS_NEWTON_REJECTED_FALLBACK": 3}
        modes = [code_map.get(m, 1) for m in sample["step_mode_risk_accept"][1:]]
        colors = ["#2ca02c", "#ff7f0e", "#9467bd", "#d62728"]
        ax2.bar(incs, [1] * len(incs), color=[colors[m] for m in modes], width=0.6)
        ax2.set_yticks([])
        ax2.set_xlabel("Load increment k (1..12)")
        ax2.set_title("risk_accept_pod_s25: green=APPROX_ACCEPT, orange=WS_NEWTON, purple=CUTBACK, red=REJECTED", fontsize=8.5)
        fig.tight_layout()
        p = plots_dir / "newton_iterations_timeline.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        saved.append(p.name)

    grid_names = list(summary["grids"].keys())
    fig, axes = plt.subplots(1, len(grid_names), figsize=(4.4 * len(grid_names), 4.2))
    if len(grid_names) == 1:
        axes = [axes]
    plot_methods = [
        ("ref_newton_previous", "s", "prev"),
        ("ref_newton_secant", "s", "secant"),
        ("pod_ridge_uncorr", "o", "POD-ridge"),
        ("gnn_uncorr", "d", "GNN"),
        ("pod_galerkin_exact", "^", "Galerkin"),
        ("pod_galerkin_ecsw_approx", "v", "ECSW"),
        ("ws_pod_ridge_newton", "*", "WS-POD (cb=4)"),
        ("ws_gnn_newton", "P", "WS-GNN (cb=4)"),
        ("risk_accept_pod_s25", "X", "Risk-s25"),
    ]
    for ax, gname in zip(axes, grid_names):
        gm = summary["grids"][gname]["methods"]
        for mk, marker, lbl in plot_methods:
            if mk not in gm or gm[mk]["mean_rel_l2"] is None or gm[mk]["median_wall_ms"] is None:
                continue
            err = max(gm[mk]["mean_rel_l2"], 1e-12)
            wt = gm[mk]["median_wall_ms"]
            ax.scatter([wt], [err], s=65, marker=marker, label=lbl)
        ax.set_yscale("log")
        ax.set_xlabel("Median wall time [ms / case] (converged/completed)")
        ax.set_ylabel("Mean rel L2 error (log)")
        ax.set_title(f"{gname} (N={summary['grids'][gname]['n_nodes']})")
        ax.grid(True, which="both", alpha=0.25)
    axes[-1].legend(fontsize=7, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    fig.tight_layout()
    p = plots_dir / "error_vs_wall_time_scaling.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p.name)

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for dname, lbl, ls in (
        ("full_residual", "Full free-DOF residual", "-"),
        ("sampled_25_residual", "Sampled 25% residual (approx)", "--"),
        ("sampled_10_residual", "Sampled 10% residual (approx)", ":"),
        ("input_ood_flag", "Input OOD flag", "-."),
    ):
        dd = prim["detection_final"].get(dname)
        if not dd:
            continue
        cov = [x["coverage"] for x in dd["risk_coverage_curve"]]
        ur = [x["unsafe_acceptance_rate"] for x in dd["risk_coverage_curve"]]
        ap_s = f"{dd['ap']:.3f}" if dd["ap"] is not None else "N/A"
        ax.plot(cov, ur, linestyle=ls, linewidth=2.0, label=f"{lbl} (AP={ap_s})")
        ax.scatter([dd["stats"]["coverage"]], [dd["stats"]["unsafe_acceptance_rate"]], s=40, zorder=5)
    ax.axhline(summary["max_unsafe_acceptance_rate"], color="#555555", linestyle="--", linewidth=1.1, label="Cal cap (0.05)")
    ax.set_xlabel("Coverage (accepted increments)")
    ax.set_ylabel("Unsafe acceptance rate")
    ax.set_title(f"Risk-Coverage ({prim_name}, locked final 16 cases)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = plots_dir / "risk_coverage_nonlinear.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    saved.append(p.name)

    return saved


def run_nonlinear_experiment(
    config_path: Union[str, Path],
    work_dir: Union[str, Path],
    plots_dir: Union[str, Path, None] = None,
    replay_frozen: bool = False,
    replay_out_dir: Union[str, Path, None] = None,
) -> Dict[str, Any]:
    """Run fresh v0.3 experiment OR strict immutable frozen replay into a separate directory."""
    cfg = load_nonlinear_config(config_path)
    src_dir = Path(work_dir)
    out_dir = Path(replay_out_dir) if (replay_frozen and replay_out_dir is not None) else src_dir
    torch.set_num_threads(max(1, int(cfg["num_threads"])))

    integrity_manifest: Optional[Dict[str, Any]] = None
    if replay_frozen:
        if out_dir.resolve() == src_dir.resolve():
            raise ValueError("Strict frozen replay requires a separate replay_out_dir so source artifacts stay untouched.")
        out_dir.mkdir(parents=True, exist_ok=True)
        # Build or verify post-hoc integrity manifest against source_dir (read-only!)
        im_path = out_dir / "artifact_integrity_manifest.json"
        if im_path.exists():
            with im_path.open("r", encoding="utf-8") as f:
                integrity_manifest = json.load(f)
        else:
            integrity_manifest = build_post_hoc_integrity_manifest(src_dir, config_path)
            with im_path.open("w", encoding="utf-8") as f:
                json.dump(integrity_manifest, f, indent=2)
        verify_nonlinear_replay_preflight(src_dir, config_path, integrity_manifest)
        with (src_dir / "protocol_lock.json").open("r", encoding="utf-8") as f:
            protocol_lock = json.load(f)
    else:
        if (src_dir / "summary.json").exists():
            raise ValueError("Completed nonlinear experiment exists; use a new work_dir or nonlinear-replay.")
        if not (src_dir / "protocol_lock.json").exists():
            protocol_lock = generate_nonlinear_datasets(config_path, src_dir)
        else:
            with (src_dir / "protocol_lock.json").open("r", encoding="utf-8") as f:
                protocol_lock = json.load(f)
            if sha256_file(config_path) != protocol_lock["config_sha256"]:
                raise ValueError("Config changed after protocol_lock.json! Refusing run.")

    t_all = time.perf_counter()
    grid_results: Dict[str, Any] = {}
    for g_spec in cfg["grids"]:
        g_name = str(g_spec["name"])
        run_gnn = g_name in ("low_6x3x3", "mid_12x4x4")
        grid_results[g_name] = _replay_or_fit_grid(
            g_spec, cfg, src_dir, out_dir,
            run_gnn=run_gnn, replay_frozen=replay_frozen, protocol_lock=protocol_lock,
        )

    primary_name = str(cfg["coupon"]["primary_grid"])
    summary: Dict[str, Any] = {
        "experiment_name": cfg["experiment_name"],
        "mode": "strict_frozen_replay_matched_cutbacks" if replay_frozen else "full_run",
        "protocol_sha256": protocol_lock["protocol_sha256"],
        "config_sha256": protocol_lock["config_sha256"],
        "manifest_sha256": protocol_lock["manifest_sha256"],
        "integrity_manifest_sha256": integrity_manifest["integrity_manifest_sha256"] if integrity_manifest else None,
        "hardware": protocol_lock["hardware"],
        "primary_grid": primary_name,
        "num_increments": int(cfg["solver"]["num_increments"]),
        "num_states": int(cfg["solver"]["num_increments"]) + 1,
        "matched_max_cutbacks": int(cfg["solver"]["max_cutbacks"]),
        "solver_policy_note": (
            "Original v0.3 summary used max_cutbacks=4 on ref_newton_* only; "
            "this matched evaluation applies max_cutbacks=4 identically to ref_newton_* and ws_*_newton, "
            "charging every failed parent attempt, cutback substep, prediction, check, and solve."
        ),
        "max_unsafe_acceptance_rate": float(cfg["risk_policy"]["max_unsafe_acceptance_rate"]),
        "total_eval_runtime_s": float(time.perf_counter() - t_all),
        "grids": grid_results,
    }

    if plots_dir is not None:
        saved_plots = _make_nonlinear_plots(summary, Path(plots_dir))
        summary["saved_plots"] = saved_plots

    sp_out = {}
    for gname, gres in summary["grids"].items():
        if gres.get("sample_payload") is not None:
            sp_out[gname] = gres.pop("sample_payload")
    with (out_dir / "sample_traces.json").open("w", encoding="utf-8") as f:
        json.dump(sp_out, f)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
