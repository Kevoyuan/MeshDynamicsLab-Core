"""V2 online physics-evidence streaming, risk calibration, and detection evaluation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .features import FeatureNormalizer
from .schema import CaseData
from .train import _case_to_tensors, rollout_case_torch
from .verified_protocol import sha256_json
from .verify import StateSnapshot, VerificationContext, verify_state

MULTI_COMPONENT_KEYS = (
    "log_eom_res_rel",
    "log_eom_ema_rel",
    "log_energy_res_rel",
    "tet_vol_distortion_max",
    "input_ood_flag",
)


def _safe_log10(val: Optional[float], eps: float = 1e-12) -> float:
    if val is None or not math.isfinite(float(val)):
        return math.log10(1.0 + eps)
    return math.log10(max(float(val), 0.0) + eps)


def _pr_auc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Compute tie-order-invariant grouped distinct-score Average Precision (AP).

    Mathematically equivalent to sklearn.metrics.average_precision_score:
        Sort samples descending by score, aggregate TP/FP across each entire
        tie group of equal score before computing (R_g - R_{g-1}) * P_g.
    Returns None if either class is absent. Raises ValueError on non-finite scores.
    """
    y = np.asarray(y_true, dtype=np.bool_)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {y.shape} and {s.shape}.")
    if not np.all(np.isfinite(s)):
        raise ValueError("Cannot compute AP with non-finite score(s).")
    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None

    # Sort descending by score; group boundaries identify distinct score thresholds
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Last index of each distinct score group
    distinct_mask = np.empty(s_sorted.size, dtype=np.bool_)
    distinct_mask[:-1] = s_sorted[:-1] != s_sorted[1:]
    distinct_mask[-1] = True
    group_ends = np.flatnonzero(distinct_mask)

    tp_cum = np.cumsum(y_sorted, dtype=np.float64)[group_ends]
    total_cum = (group_ends + 1).astype(np.float64)
    prec = tp_cum / total_cum
    rec = tp_cum / float(n_pos)
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec))


def _binary_detection_stats(
    y_unsafe: np.ndarray,
    alarm: np.ndarray,
) -> Dict[str, Any]:
    """Compute coverage, unsafe acceptance rate, precision, recall, missed & false alarms."""
    y = np.asarray(y_unsafe, dtype=np.bool_)
    a = np.asarray(alarm, dtype=np.bool_)
    n = int(y.size)
    accepted = ~a
    n_acc = int(np.count_nonzero(accepted))
    coverage = float(n_acc / max(n, 1))

    tp = int(np.count_nonzero(a & y))
    fp = int(np.count_nonzero(a & (~y)))
    fn = int(np.count_nonzero(accepted & y))
    tn = int(np.count_nonzero(accepted & (~y)))

    unsafe_acc_rate = float(fn / n_acc) if n_acc > 0 else 0.0
    unsafe_rate_overall = float(int(np.count_nonzero(y)) / max(n, 1))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    return {
        "num_steps": n,
        "num_unsafe_steps": int(np.count_nonzero(y)),
        "unsafe_rate_overall": unsafe_rate_overall,
        "num_accepted": n_acc,
        "num_alarms": int(np.count_nonzero(a)),
        "coverage": coverage,
        "unsafe_acceptance_rate": unsafe_acc_rate,
        "tp_alarms": tp,
        "fp_false_alarms": fp,
        "fn_missed_alarms": fn,
        "tn_safe_accepted": tn,
        "precision": precision,
        "recall": recall,
    }


def _lead_time_stats(
    case_records: List[Dict[str, Any]],
    detector: str,
    threshold: float,
    early_warning_steps: int,
) -> Dict[str, Any]:
    """Per-case early warning lead time before first unsafe tolerance crossing."""
    cases_with_crossing = 0
    warned_before_or_at = 0
    warned_in_window = 0
    lead_times: List[int] = []
    cases_false_alarm_only = 0

    for cr in case_records:
        y = np.asarray(cr["unsafe_labels"], dtype=np.bool_)
        s = np.asarray(cr["scores"][detector], dtype=np.float64)
        alarm = s >= threshold
        if not np.any(y):
            if np.any(alarm):
                cases_false_alarm_only += 1
            continue
        cases_with_crossing += 1
        t_cross = int(np.flatnonzero(y)[0])
        alarm_idx = np.flatnonzero(alarm)
        if alarm_idx.size > 0:
            t_alarm = int(alarm_idx[0])
            lead = t_cross - t_alarm  # >= 0 means warned at or before crossing
            lead_times.append(lead)
            if lead >= 0:
                warned_before_or_at += 1
            if 0 <= lead <= early_warning_steps:
                warned_in_window += 1

    return {
        "cases_with_crossing": cases_with_crossing,
        "cases_warned_before_or_at": warned_before_or_at,
        "cases_warned_in_early_window": warned_in_window,
        "cases_false_alarm_no_crossing": cases_false_alarm_only,
        "mean_lead_steps": float(np.mean(lead_times)) if lead_times else None,
        "median_lead_steps": float(np.median(lead_times)) if lead_times else None,
    }


@dataclass
class MultiEvidenceScaler:
    mean: Dict[str, float]
    std: Dict[str, float]
    weights: Dict[str, float]

    def score_step(self, raw_components: Dict[str, float]) -> float:
        total = 0.0
        for k in MULTI_COMPONENT_KEYS:
            z = (raw_components[k] - self.mean[k]) / self.std[k]
            total += self.weights[k] * z
        return float(total)

    def to_dict(self) -> Dict[str, Any]:
        return {"mean": self.mean, "std": self.std, "weights": self.weights}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MultiEvidenceScaler":
        return cls(
            mean={k: float(v) for k, v in d["mean"].items()},
            std={k: float(v) for k, v in d["std"].items()},
            weights={k: float(v) for k, v in d["weights"].items()},
        )


def collect_online_stream(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    case: CaseData,
    entry: Dict[str, Any],
    cfg: Dict[str, Any],
    scaler: Optional[MultiEvidenceScaler] = None,
) -> Dict[str, Any]:
    """Run free-running GNN rollout + V1 verifier (NO future truth used by detector)."""
    td = _case_to_tensors(case)
    steps = int(cfg["simulation"]["num_steps"])
    with torch.no_grad():
        ud_t, uv_t, ua_t = rollout_case_torch(model, normalizer, td, steps)
    pred_u = ud_t.numpy().astype(np.float64)
    pred_v = uv_t.numpy().astype(np.float64)
    pred_a = ua_t.numpy().astype(np.float64)

    ctx = VerificationContext.from_case_inputs(
        case,
        verify_cfg=cfg["verification"],
        id_param_bounds=cfg["id_ranges"],
    )
    ema_alpha = float(cfg["risk_protocol"]["ema_alpha"])
    eps = float(cfg["risk_protocol"]["zero_denom_eps"])
    tol_m = float(cfg["risk_protocol"]["disp_vec_rmse_tol_m"])
    tol_nrmse = float(cfg["risk_protocol"]["disp_nrmse_tol"])

    # Online signals from verifier ONLY (no truth accessed)
    raw_comps: List[Dict[str, float]] = []
    det_scores: Dict[str, List[float]] = {
        "residual_only": [],
        "residual_ema": [],
        "sampled_10_residual": [],
        "sampled_25_residual": [],
        "energy_only": [],
        "tet_distort_only": [],
        "input_ood_only": [],
    }
    verify_ms: List[float] = []
    hard_fails: List[bool] = []
    ema_val = 0.0

    for t in range(steps):
        snap = StateSnapshot(
            u_m=pred_u[t],
            v_m_s=pred_v[t],
            a_m_s2=pred_a[t],
            f_ext_n=case.external_forces_n[t],
            step=t,
            time_s=float(case.times_s[t]),
            prev_u_m=pred_u[t - 1] if t > 0 else None,
            prev_v_m_s=pred_v[t - 1] if t > 0 else None,
            prev_a_m_s2=pred_a[t - 1] if t > 0 else None,
            prev_f_ext_n=case.external_forces_n[t - 1] if t > 0 else None,
        )
        rep = verify_state(ctx, snap, run_full_residual=True, run_sampled_residuals=True, run_energy_balance=True)
        verify_ms.append(rep.total_verify_ms)
        hard_fails.append(bool(rep.hard_fail))
        sig = rep.signals

        eom_val = sig.get("eom_res_rel")
        eom_rel = float(eom_val) if (not rep.hard_fail and eom_val is not None and math.isfinite(float(eom_val))) else 1.0
        ema_val = eom_rel if t == 0 else (ema_alpha * eom_rel + (1.0 - ema_alpha) * ema_val)
        s10_val = sig.get("eom_sampled_10pct_rel")
        s10 = float(s10_val) if (not rep.hard_fail and s10_val is not None and math.isfinite(float(s10_val))) else 1.0
        s25_val = sig.get("eom_sampled_25pct_rel")
        s25 = float(s25_val) if (not rep.hard_fail and s25_val is not None and math.isfinite(float(s25_val))) else 1.0
        en_raw = sig.get("energy_res_rel")
        en_rel = float(en_raw) if (en_raw is not None and not rep.hard_fail and math.isfinite(float(en_raw))) else 0.0
        td_raw = sig.get("tet_vol_distortion_max")
        tet_d = float(td_raw) if (td_raw is not None and not rep.hard_fail and math.isfinite(float(td_raw))) else 1.0
        ood_f = float(sig.get("input_ood_flag") or 0.0)

        det_scores["residual_only"].append(eom_rel)
        det_scores["residual_ema"].append(ema_val)
        det_scores["sampled_10_residual"].append(s10)
        det_scores["sampled_25_residual"].append(s25)
        det_scores["energy_only"].append(en_rel)
        det_scores["tet_distort_only"].append(tet_d)
        det_scores["input_ood_only"].append(ood_f)

        raw_comps.append(
            {
                "log_eom_res_rel": _safe_log10(eom_rel),
                "log_eom_ema_rel": _safe_log10(ema_val),
                "log_energy_res_rel": _safe_log10(en_rel),
                "tet_vol_distortion_max": tet_d,
                "input_ood_flag": ood_f,
            }
        )

    if scaler is not None:
        det_scores["multi_evidence"] = [scaler.score_step(rc) for rc in raw_comps]

    # Offline truth used STRICTLY for error labels (separate from policy signals!)
    free = ~case.fixed_mask
    diff = pred_u[:, free, :] - case.displacement_m[:steps, free, :]
    ref_f = case.displacement_m[:steps, free, :]
    step_vec_rmse = np.sqrt(np.mean(np.sum(diff**2, axis=-1), axis=1))
    step_ref_rms = np.sqrt(np.mean(np.sum(ref_f**2, axis=-1), axis=1))
    step_nrmse = np.where(step_ref_rms > eps, step_vec_rmse / np.maximum(step_ref_rms, eps), np.nan)
    unsafe_labels = (step_vec_rmse > tol_m) | np.isnan(step_vec_rmse) | np.asarray(hard_fails, dtype=np.bool_)
    unsafe_nrmse = np.where(np.isfinite(step_nrmse), step_nrmse > tol_nrmse, False)

    return {
        "case_id": case.case_id,
        "group": str(entry["group"]),
        "role": str(entry["role"]),
        "mesh_dims": list(entry["mesh_dims"]),
        "num_steps": steps,
        "scores": det_scores,
        "raw_components": raw_comps,
        "hard_fails": hard_fails,
        "verify_ms_mean": float(np.mean(verify_ms)),
        "assembly_ms": float(ctx.assembly_ms),
        # Offline labels (strictly separate from detector inputs)
        "step_disp_vec_rmse_m": [float(x) for x in step_vec_rmse],
        "step_disp_nrmse": [None if not math.isfinite(float(x)) else float(x) for x in step_nrmse],
        "unsafe_labels": [bool(x) for x in unsafe_labels],
        "unsafe_nrmse_labels": [bool(x) for x in unsafe_nrmse],
    }


def fit_multi_evidence_scaler(cal_streams: List[Dict[str, Any]]) -> MultiEvidenceScaler:
    """Fit composite feature standardization strictly on calibration records."""
    for rec in cal_streams:
        if rec["role"] != "calibration":
            raise ValueError(f"Calibration leakage guard: got role='{rec['role']}' ({rec['case_id']}).")
    mean: Dict[str, float] = {}
    std: Dict[str, float] = {}
    # Fixed transparent equal weights (no overfitting on small calibration pool)
    weights: Dict[str, float] = {
        "log_eom_res_rel": 0.25,
        "log_eom_ema_rel": 0.25,
        "log_energy_res_rel": 0.20,
        "tet_vol_distortion_max": 0.15,
        "input_ood_flag": 0.15,
    }
    for k in MULTI_COMPONENT_KEYS:
        vals = np.array([rc[k] for rec in cal_streams for rc in rec["raw_components"]], dtype=np.float64)
        mean[k] = float(np.mean(vals))
        s = float(np.std(vals))
        std[k] = s if s > 1e-8 else 1.0
    return MultiEvidenceScaler(mean=mean, std=std, weights=weights)


def select_threshold_on_calibration(
    cal_streams: List[Dict[str, Any]],
    detector: str,
    max_unsafe_acceptance_rate: float,
    num_candidates: int = 41,
) -> Dict[str, Any]:
    """Select detector threshold strictly on calibration set with deterministic tie-breaking.

    Rule: maximize coverage subject to unsafe_acceptance_rate <= max_unsafe_acceptance_rate.
    Abstains explicitly if no candidate satisfies the cap.
    """
    for rec in cal_streams:
        if rec["role"] != "calibration":
            raise ValueError(f"Calibration leakage guard violated by {rec['case_id']}.")

    y_all = np.concatenate([np.asarray(r["unsafe_labels"], dtype=np.bool_) for r in cal_streams])
    s_all = np.concatenate([np.asarray(r["scores"][detector], dtype=np.float64) for r in cal_streams])
    if not np.all(np.isfinite(s_all)):
        raise ValueError(f"Non-finite calibration score(s) detected for detector '{detector}'.")

    lo, hi = float(np.min(s_all)), float(np.max(s_all))
    # Include sentinel slightly below min (always alarm) and above max (never alarm)
    grid = np.unique(
        np.concatenate([
            [lo - 1e-12],
            np.quantile(s_all, np.linspace(0.0, 1.0, max(5, num_candidates))),
            [hi + 1e-12],
        ])
    )

    curve: List[Dict[str, Any]] = []
    feasible: List[Tuple[float, float, float, Dict[str, Any]]] = []
    for thr in grid:
        thr_f = float(thr)
        alarm = s_all >= thr_f
        st = _binary_detection_stats(y_all, alarm)
        row = {"threshold": thr_f, **st}
        curve.append(row)
        if st["unsafe_acceptance_rate"] <= max_unsafe_acceptance_rate:
            # Maximize coverage, tie-break by lower unsafe_acc_rate, then higher threshold
            feasible.append((st["coverage"], -st["unsafe_acceptance_rate"], thr_f, row))

    pr_auc = _pr_auc(y_all, s_all)
    if not feasible:
        return {
            "detector": detector,
            "abstained": True,
            "reason": f"no_threshold_met_unsafe_acc_cap_{max_unsafe_acceptance_rate}",
            "threshold": float(lo - 1e-12),  # conservative always-alarm fallback
            "calibration_pr_auc": pr_auc,
            "calibration_selected_stats": curve[0],
            "calibration_curve": curve,
        }

    feasible.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    best_row = feasible[0][3]
    return {
        "detector": detector,
        "abstained": False,
        "reason": "max_coverage_under_unsafe_acceptance_cap",
        "threshold": float(best_row["threshold"]),
        "calibration_pr_auc": pr_auc,
        "calibration_selected_stats": best_row,
        "calibration_curve": curve,
    }


def evaluate_detectors_on_streams(
    streams: List[Dict[str, Any]],
    policy_lock: Dict[str, Any],
    early_warning_steps: int,
) -> Dict[str, Any]:
    """Evaluate frozen calibrated detectors on held-out streams (grouped + pooled)."""
    thresholds = {k: float(v["threshold"]) for k, v in policy_lock["detectors"].items()}
    groups = sorted(set(r["group"] for r in streams))
    results: Dict[str, Any] = {}

    for det, thr in thresholds.items():
        y_pool = np.concatenate([np.asarray(r["unsafe_labels"], dtype=np.bool_) for r in streams])
        s_pool = np.concatenate([np.asarray(r["scores"][det], dtype=np.float64) for r in streams])
        alarm_pool = s_pool >= thr

        per_case_cov = [
            float(np.mean(np.asarray(r["scores"][det]) < thr)) for r in streams
        ]
        per_group: Dict[str, Any] = {}
        for g in groups:
            sub = [r for r in streams if r["group"] == g]
            yg = np.concatenate([np.asarray(r["unsafe_labels"], dtype=np.bool_) for r in sub])
            sg = np.concatenate([np.asarray(r["scores"][det], dtype=np.float64) for r in sub])
            per_group[g] = {
                "num_cases": len(sub),
                "pr_auc": _pr_auc(yg, sg),
                "stats": _binary_detection_stats(yg, sg >= thr),
                "lead_time": _lead_time_stats(sub, det, thr, early_warning_steps),
            }

        # Risk-coverage curve on pooled holdout (for plotting)
        grid = np.unique(np.quantile(s_pool, np.linspace(0.0, 1.0, 41)))
        rc_curve = []
        for g_thr in grid:
            st = _binary_detection_stats(y_pool, s_pool >= float(g_thr))
            rc_curve.append(
                {
                    "threshold": float(g_thr),
                    "coverage": st["coverage"],
                    "unsafe_acceptance_rate": st["unsafe_acceptance_rate"],
                    "recall": st["recall"],
                }
            )

        results[det] = {
            "frozen_threshold": thr,
            "abstained_in_calibration": bool(policy_lock["detectors"][det]["abstained"]),
            "pooled_pr_auc": _pr_auc(y_pool, s_pool),
            "pooled_stats": _binary_detection_stats(y_pool, alarm_pool),
            "per_case_coverage_mean": float(np.mean(per_case_cov)),
            "per_case_coverage_std": float(np.std(per_case_cov)),
            "lead_time": _lead_time_stats(streams, det, thr, early_warning_steps),
            "per_group": per_group,
            "risk_coverage_curve": rc_curve,
        }
    return results


def calibrate_and_freeze_policy(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    cal_cases: List[CaseData],
    cal_entries: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    protocol_lock: Dict[str, Any],
    out_dir: Union[str, Path],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run V2 calibration strictly on calibration cases and write frozen policy_lock.json."""
    # First pass collects raw components for multi-evidence scaler (verify case/entry alignment!)
    for c, e in zip(cal_cases, cal_entries):
        if c.case_id != e["case_id"] or e["role"] != "calibration":
            raise ValueError(f"Calibration alignment/leakage guard failed for case={c.case_id}, entry={e.get('case_id')}, role={e.get('role')}.")
        if c.geometry_meta.get("role", "calibration") != "calibration":
            raise ValueError(f"Case metadata role mismatch for {c.case_id}: expected 'calibration'.")
    raw_streams = [
        collect_online_stream(model, normalizer, c, e, cfg, scaler=None)
        for c, e in zip(cal_cases, cal_entries)
    ]
    scaler = fit_multi_evidence_scaler(raw_streams)
    # Attach multi_evidence score deterministically
    for rec in raw_streams:
        rec["scores"]["multi_evidence"] = [scaler.score_step(rc) for rc in rec["raw_components"]]

    max_u_acc = float(cfg["risk_protocol"]["max_unsafe_acceptance_rate"])
    n_cand = int(cfg["risk_protocol"]["num_threshold_candidates"])
    detectors = [
        "residual_only",
        "residual_ema",
        "sampled_10_residual",
        "sampled_25_residual",
        "energy_only",
        "tet_distort_only",
        "input_ood_only",
        "multi_evidence",
    ]
    det_results = {
        d: select_threshold_on_calibration(raw_streams, d, max_u_acc, n_cand)
        for d in detectors
    }
    policy_lock: Dict[str, Any] = {
        "protocol_dataset_manifest_sha256": protocol_lock["dataset_manifest_sha256"],
        "protocol_config_sha256": protocol_lock["config_sha256"],
        "calibration_case_ids": [e["case_id"] for e in cal_entries],
        "max_unsafe_acceptance_rate": max_u_acc,
        "ema_alpha": float(cfg["risk_protocol"]["ema_alpha"]),
        "disp_vec_rmse_tol_m": float(cfg["risk_protocol"]["disp_vec_rmse_tol_m"]),
        "multi_evidence_scaler": scaler.to_dict(),
        "detectors": det_results,
    }
    policy_lock["policy_sha256"] = sha256_json(policy_lock)

    o_dir = Path(out_dir)
    o_dir.mkdir(parents=True, exist_ok=True)
    lock_path = o_dir / "policy_lock.json"
    if lock_path.exists():
        with lock_path.open("r", encoding="utf-8") as f:
            existing = json.load(f)
        if existing.get("policy_sha256") != policy_lock["policy_sha256"]:
            raise ValueError(
                "Refusing to silently overwrite existing policy_lock.json with a different policy! "
                f"existing={existing.get('policy_sha256')}, computed={policy_lock['policy_sha256']}."
            )
        return existing, raw_streams
    with lock_path.open("w", encoding="utf-8") as f:
        json.dump(policy_lock, f, indent=2)
    return policy_lock, raw_streams


def _collect_policy_diffs(
    frozen: Any,
    recomputed: Any,
    path: str = "",
) -> List[Tuple[str, Any, Any]]:
    """Return exact leaf-level diffs between two JSON-like policy objects."""
    diffs: List[Tuple[str, Any, Any]] = []
    if type(frozen) is not type(recomputed):
        diffs.append((path, frozen, recomputed))
    elif isinstance(frozen, dict):
        for k in sorted(set(frozen) | set(recomputed)):
            sub = f"{path}.{k}" if path else k
            if k not in frozen or k not in recomputed:
                diffs.append((sub, frozen.get(k, "<MISSING>"), recomputed.get(k, "<MISSING>")))
            else:
                diffs.extend(_collect_policy_diffs(frozen[k], recomputed[k], sub))
    elif isinstance(frozen, list):
        if len(frozen) != len(recomputed):
            diffs.append((path, f"len={len(frozen)}", f"len={len(recomputed)}"))
        else:
            for i, (x, y) in enumerate(zip(frozen, recomputed)):
                diffs.extend(_collect_policy_diffs(x, y, f"{path}[{i}]"))
    elif frozen != recomputed:
        diffs.append((path, frozen, recomputed))
    return diffs


def verify_frozen_policy_against_calibration(
    model: nn.Module,
    normalizer: FeatureNormalizer,
    cal_cases: List[CaseData],
    cal_entries: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    protocol_lock: Dict[str, Any],
    policy_lock_path: Union[str, Path],
    allow_ap_metadata_diff: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """Verify an existing frozen policy_lock.json against independent calibration-only recomputation.

    NEVER modifies policy_lock.json. Always verifies:
    - Canonical self-digest (`policy_sha256`) of the frozen file.
    - Exact match on protocol hashes, calibration IDs, scaler, weights, thresholds,
      abstention flags, reasons, selected stats, and calibration curves.
    - Only when allow_ap_metadata_diff=True are diffs strictly limited to
      `detectors.<name>.calibration_pr_auc` (plus resulting `policy_sha256`) permitted,
      for exact replay of legacy pre-grouped-AP policy artifacts.
    """
    lp = Path(policy_lock_path)
    if not lp.exists():
        raise ValueError(f"Frozen policy_lock.json not found for replay: {lp}")
    with lp.open("r", encoding="utf-8") as f:
        frozen = json.load(f)

    recorded_sha = frozen.get("policy_sha256")
    if not isinstance(recorded_sha, str) or not recorded_sha:
        raise ValueError("Frozen policy_lock.json missing 'policy_sha256'.")
    frozen_body = {k: v for k, v in frozen.items() if k != "policy_sha256"}
    computed_frozen_sha = sha256_json(frozen_body)
    if recorded_sha != computed_frozen_sha:
        raise ValueError(
            f"Frozen policy_lock.json canonical self-digest mismatch: "
            f"recorded={recorded_sha}, computed={computed_frozen_sha}"
        )

    # Independently recompute strictly from calibration split in memory (no overwrite!)
    for c, e in zip(cal_cases, cal_entries):
        if c.case_id != e["case_id"] or e["role"] != "calibration":
            raise ValueError(f"Calibration alignment/leakage guard failed for case={c.case_id}.")
        if c.geometry_meta.get("role", "calibration") != "calibration":
            raise ValueError(f"Case metadata role mismatch for {c.case_id}: expected 'calibration'.")

    raw_streams = [
        collect_online_stream(model, normalizer, c, e, cfg, scaler=None)
        for c, e in zip(cal_cases, cal_entries)
    ]
    scaler = fit_multi_evidence_scaler(raw_streams)
    for rec in raw_streams:
        rec["scores"]["multi_evidence"] = [scaler.score_step(rc) for rc in rec["raw_components"]]

    max_u_acc = float(cfg["risk_protocol"]["max_unsafe_acceptance_rate"])
    n_cand = int(cfg["risk_protocol"]["num_threshold_candidates"])
    detectors = [
        "residual_only",
        "residual_ema",
        "sampled_10_residual",
        "sampled_25_residual",
        "energy_only",
        "tet_distort_only",
        "input_ood_only",
        "multi_evidence",
    ]
    det_results = {
        d: select_threshold_on_calibration(raw_streams, d, max_u_acc, n_cand)
        for d in detectors
    }
    recomputed: Dict[str, Any] = {
        "protocol_dataset_manifest_sha256": protocol_lock["dataset_manifest_sha256"],
        "protocol_config_sha256": protocol_lock["config_sha256"],
        "calibration_case_ids": [e["case_id"] for e in cal_entries],
        "max_unsafe_acceptance_rate": max_u_acc,
        "ema_alpha": float(cfg["risk_protocol"]["ema_alpha"]),
        "disp_vec_rmse_tol_m": float(cfg["risk_protocol"]["disp_vec_rmse_tol_m"]),
        "multi_evidence_scaler": scaler.to_dict(),
        "detectors": det_results,
    }
    recomputed["policy_sha256"] = sha256_json(recomputed)

    diffs = _collect_policy_diffs(frozen, recomputed)
    if not diffs:
        return frozen, raw_streams, {
            "replay_mode": "exact_match",
            "frozen_policy_sha256": recorded_sha,
            "recomputed_policy_sha256": recomputed["policy_sha256"],
            "ap_metadata_diffs": [],
        }

    def _is_ap_metadata_only(field_path: str) -> bool:
        if field_path == "policy_sha256":
            return True
        parts = field_path.split(".")
        return len(parts) == 3 and parts[0] == "detectors" and parts[2] == "calibration_pr_auc"

    disallowed = [d for d in diffs if not _is_ap_metadata_only(d[0])]
    if disallowed:
        preview = "; ".join(f"{p}: {a!r} vs {b!r}" for p, a, b in disallowed[:5])
        raise ValueError(
            f"Frozen policy_lock.json differs from calibration recomputation on non-AP field(s): {preview}"
        )
    if not allow_ap_metadata_diff:
        raise ValueError(
            f"Frozen policy_lock.json hash mismatch ({recorded_sha} vs {recomputed['policy_sha256']}) "
            "due to calibration_pr_auc metadata only. Pass replay_frozen=True / --replay-frozen "
            "to explicitly replay with the preserved legacy policy."
        )

    ap_diffs = [
        {"field": p, "frozen": a, "recomputed": b}
        for p, a, b in diffs
        if p != "policy_sha256"
    ]
    return frozen, raw_streams, {
        "replay_mode": "legacy_ap_metadata_only_permitted",
        "frozen_policy_sha256": recorded_sha,
        "recomputed_policy_sha256": recomputed["policy_sha256"],
        "ap_metadata_diffs": ap_diffs,
    }
