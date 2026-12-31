"""Locked benchmark runner for v0.4 M0 — clean separation from candidate solve(case, settings)."""

from __future__ import annotations

import json
import os
import resource
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .baselines import BASELINES, solve_newton_secant_direct
from .checker import CheckResult, check_solution_independently, compute_independent_energies
from .schema import (
    SCHEMA_VERSION_V04_M0,
    CouponCase,
    SolverOutput,
    SolverSettings,
    build_dev_cases,
    coupon_mesh_stats,
    machine_metadata,
    sha256_file,
    sha256_json,
    snapshot_legacy_hashes,
    verify_legacy_hashes,
)

SolverFn = Callable[[CouponCase, SolverSettings], SolverOutput]


class _TimeoutError(BaseException):
    """Inherits from BaseException so broad 'except Exception:' handlers cannot swallow timeouts."""


def _rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    return float(ru / (1024.0 * 1024.0)) if sys.platform == "darwin" else float(ru / 1024.0)


def invoke_with_timeout(
    solver_fn: SolverFn,
    case: CouponCase,
    settings: SolverSettings,
    method_name: str,
) -> SolverOutput:
    """Call solver_fn(case, settings) with a real sub-second ITIMER_REAL timeout on Unix.

    Candidate receives ONLY pure physical CouponCase and SolverSettings (never reference outputs).
    """
    timeout_s = float(settings.timeout_s)
    penalty_ms = float(settings.timeout_penalty_s) * 1000.0

    def _handler(_signum, _frame):
        raise _TimeoutError(f"exceeded timeout_s={timeout_s}")

    prev_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    t_ext_start = time.perf_counter()
    try:
        # Pass anonymized physical-only CouponCase (no case_id, tier, group, seed)
        out = solver_fn(case.anonymize_for_solver(), settings)
        ext_wall_ms = (time.perf_counter() - t_ext_start) * 1000.0
    except _TimeoutError:
        return SolverOutput(
            method=method_name,
            reported_converged=False,
            u_m=None,
            reaction_forces_n=None,
            total_iters=0,
            total_cutbacks=0,
            total_substeps=0,
            total_ls_evals=0,
            rejected_initial_guesses=0,
            setup_ms=0.0,
            assembly_ms=0.0,
            linear_solve_ms=0.0,
            residual_ls_ms=0.0,
            total_wall_ms=penalty_ms,
            failure_reason=f"timeout_after_{timeout_s}s",
            timed_out=True,
        )
    except Exception as exc:
        return SolverOutput(
            method=method_name,
            reported_converged=False,
            u_m=None,
            reaction_forces_n=None,
            total_iters=0,
            total_cutbacks=0,
            total_substeps=0,
            total_ls_evals=0,
            rejected_initial_guesses=0,
            setup_ms=0.0,
            assembly_ms=0.0,
            linear_solve_ms=0.0,
            residual_ls_ms=0.0,
            total_wall_ms=penalty_ms,
            failure_reason=f"exception:{type(exc).__name__}:{exc}",
            timed_out=False,
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)
    # Runner-measured external wall time overrides solver-reported total_wall_ms!
    reported_ms = float(out.total_wall_ms)
    out.total_wall_ms = float(ext_wall_ms)
    out.extra_meta = dict(out.extra_meta or {})
    out.extra_meta["solver_reported_wall_ms"] = reported_ms
    return out


def generate_dev_manifest_and_refs(
    out_dir: Union[str, Path],
    settings: Optional[SolverSettings] = None,
    repo_root: Union[str, Path] = ".",
    cases_override: Optional[List[CouponCase]] = None,
) -> Dict[str, Any]:
    """Generate DEV-ONLY manifest, trusted exact Newton references, and legacy hash snapshot."""
    s = settings or SolverSettings()
    o_dir = Path(out_dir)
    ref_dir = o_dir / "refs"
    if (o_dir / "dev_manifest.json").exists():
        raise FileExistsError("Refusing to overwrite an existing manifest; use a fresh directory.")
    ref_dir.mkdir(parents=True, exist_ok=True)

    if cases_override is None:
        cases, skipped_tiers = build_dev_cases()
    else:
        cases, skipped_tiers = list(cases_override), []

    legacy_hashes = snapshot_legacy_hashes(repo_root)
    entries: List[Dict[str, Any]] = []
    ref_failures = 0

    for case in cases:
        stats = coupon_mesh_stats(case)
        out_ref = solve_newton_secant_direct(case, s)
        chk = check_solution_independently(case, s, out_ref)
        energies = None
        ref_relpath = None
        ref_sha = None

        if out_ref.reported_converged and chk.passed and out_ref.u_m is not None and out_ref.reaction_forces_n is not None:
            energies = compute_independent_energies(case, s, out_ref.u_m)
            # Linear comparison at gamma=1.0 for nonlinearity reporting
            ref_name = f"{case.case_id}.npz"
            ref_path = ref_dir / ref_name
            np.savez_compressed(
                ref_path,
                u_m=out_ref.u_m.astype(np.float64, copy=False),
                reaction_forces_n=out_ref.reaction_forces_n.astype(np.float64, copy=False),
                energies_j=energies.astype(np.float64, copy=False),
            )
            ref_relpath = f"refs/{ref_name}"
            ref_sha = sha256_file(ref_path)
            tip_disp = float(np.linalg.norm(out_ref.u_m[-1, stats["n_fixed_nodes"] :]))
            # More exact probe node tip displacement: max nodal displacement / Lx
            max_disp_over_l = float(np.max(np.linalg.norm(out_ref.u_m[-1], axis=1)) / case.beam_size_m[0])
        else:
            ref_failures += 1
            max_disp_over_l = float("nan")

        entries.append(
            {
                **case.to_dict(),
                "mesh_stats": stats,
                "reference_valid": bool(out_ref.reported_converged and chk.passed),
                "reference_failure_reason": out_ref.failure_reason if not chk.passed else None,
                "reference_check": chk.to_dict(),
                "reference_iters": int(out_ref.total_iters),
                "reference_cutbacks": int(out_ref.total_cutbacks),
                "reference_wall_ms": float(out_ref.total_wall_ms),
                "reference_max_disp_over_L": max_disp_over_l if np.isfinite(max_disp_over_l) else None,
                "ref_npz_relpath": ref_relpath,
                "ref_npz_sha256": ref_sha,
            }
        )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V04_M0,
        "scope": "DEVELOPMENT_ONLY_NO_HOLDOUT",
        "machine": machine_metadata(s.num_threads),
        "settings": s.to_dict(),
        "total_cases": len(entries),
        "reference_valid_cases": len(entries) - ref_failures,
        "reference_failed_cases": ref_failures,
        "skipped_tiers": skipped_tiers,
        "legacy_protected_hashes": legacy_hashes,
        "cases": entries,
    }
    manifest["manifest_sha256"] = sha256_json(manifest)
    with (o_dir / "dev_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def run_paired_benchmark(
    manifest_dir: Union[str, Path],
    solvers: Optional[Dict[str, SolverFn]] = None,
    repeats: int = 3,
    warmup: int = 1,
    order_seed: int = 409901,
    tier_filter: Optional[List[str]] = None,
    repo_root: Union[str, Path] = ".",
    baseline_name_for_speedup: Optional[str] = None,
    classical_baseline_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Paired randomized/interleaved cold-per-call benchmark with independent post-hoc verification."""
    m_dir = Path(manifest_dir)
    with (m_dir / "dev_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    claimed_digest = manifest.get("manifest_sha256")
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if claimed_digest != sha256_json(unsigned):
        raise ValueError("Manifest SHA-256 mismatch")
    ids = [e["case_id"] for e in manifest["cases"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case IDs")
    if repeats < 1 or warmup < 0:
        raise ValueError("Invalid repeat or warm-up count")
    # Verify legacy files untouched BEFORE running benchmark
    legacy_mismatches = verify_legacy_hashes(manifest["legacy_protected_hashes"], repo_root)
    if legacy_mismatches:
        raise ValueError(f"Protected legacy file hash mismatch: {legacy_mismatches}")

    settings = SolverSettings(**manifest["settings"])
    solver_map = solvers if solvers is not None else BASELINES
    method_names = list(solver_map.keys())
    rng = np.random.default_rng(order_seed)

    selected_entries = [
        e for e in manifest["cases"]
        if (tier_filter is None or e["tier"] in tier_filter)
    ]

    # Load references strictly for POST-TIMING independent checking (NEVER passed to solvers!)
    loaded_cases: List[Tuple[CouponCase, Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]] = []
    for e in selected_entries:
        case = CouponCase.from_dict(e)
        ref_u = ref_r = ref_e = None
        if e["reference_valid"] and e["ref_npz_relpath"] is not None:
            rp = (m_dir / e["ref_npz_relpath"]).resolve()
            if m_dir.resolve() not in rp.parents:
                raise ValueError("Reference path escapes manifest directory")
            if sha256_file(rp) != e["ref_npz_sha256"]:
                raise ValueError(f"Reference NPZ SHA-256 mismatch for {case.case_id}")
            with np.load(rp, allow_pickle=False) as z:
                ref_u = z["u_m"].astype(np.float64, copy=True)
                ref_r = z["reaction_forces_n"].astype(np.float64, copy=True)
                ref_e = z["energies_j"].astype(np.float64, copy=True)
        loaded_cases.append((case, e, ref_u, ref_r, ref_e))

    # Untimed warm-up (1 run per method on first case if available)
    if loaded_cases and warmup > 0:
        w_case = loaded_cases[0][0]
        for _ in range(warmup):
            for mn in rng.permutation(method_names):
                invoke_with_timeout(solver_map[str(mn)], w_case, settings, str(mn))

    # Paired randomized/interleaved timed trials (cold cache creation inside every solve call!)
    rss_start_mb = _rss_mb()
    raw_trials: List[Dict[str, Any]] = []
    # Map (method, case_id) -> lists across ALL repeats (never overwrite with last repeat!)
    per_mc_times: Dict[Tuple[str, str], List[float]] = {}
    per_mc_pass: Dict[Tuple[str, str], List[bool]] = {}
    per_mc_iters: Dict[Tuple[str, str], List[int]] = {}
    per_mc_cutbacks: Dict[Tuple[str, str], List[int]] = {}
    per_mc_setup: Dict[Tuple[str, str], List[float]] = {}
    per_mc_asm: Dict[Tuple[str, str], List[float]] = {}
    per_mc_lin: Dict[Tuple[str, str], List[float]] = {}
    per_mc_res: Dict[Tuple[str, str], List[float]] = {}
    penalty_ms = float(settings.timeout_penalty_s) * 1000.0

    for rep in range(int(repeats)):
        case_order = rng.permutation(len(loaded_cases))
        for ci in case_order:
            case, entry, ref_u, ref_r, ref_e = loaded_cases[int(ci)]
            m_order = rng.permutation(method_names)
            for mn_raw in m_order:
                mn = str(mn_raw)
                # Timed region: ONLY solver call (external wall clock enforced by invoke_with_timeout)
                out = invoke_with_timeout(solver_map[mn], case, settings, mn)
                # Independent post-hoc verification OUTSIDE timed region!
                chk = check_solution_independently(
                    case, settings, out,
                    ref_u_m=ref_u, ref_reactions_n=ref_r, ref_energies_j=ref_e,
                )
                passed = bool(chk.passed) if entry["reference_valid"] else bool(out.reported_converged and chk.passed)
                # Penalty time applied to ANY failure/timeout/checker-reject so fast failures never look like speedups!
                raw_wall_ms = float(out.total_wall_ms)
                wall_ms = raw_wall_ms if passed else max(raw_wall_ms, penalty_ms)

                raw_trials.append(
                    {
                        "repeat": rep,
                        "case_id": case.case_id,
                        "tier": case.tier,
                        "method": mn,
                        "reference_valid": bool(entry["reference_valid"]),
                        "passed_checker": passed,
                        "timed_out": bool(out.timed_out),
                        "reported_converged": bool(out.reported_converged),
                        "failure_reason": out.failure_reason if not passed else None,
                        "checker_reasons": chk.reasons[:5],
                        "wall_ms": wall_ms,
                        "raw_wall_ms": raw_wall_ms,
                        "setup_ms": float(out.setup_ms),
                        "assembly_ms": float(out.assembly_ms),
                        "linear_solve_ms": float(out.linear_solve_ms),
                        "residual_ls_ms": float(out.residual_ls_ms),
                        "total_iters": int(out.total_iters),
                        "total_cutbacks": int(out.total_cutbacks),
                        "total_substeps": int(out.total_substeps),
                        "total_ls_evals": int(out.total_ls_evals),
                        "max_res_rel": chk.to_dict()["max_res_rel"],
                        "max_disp_rel_vs_ref": chk.to_dict()["max_disp_rel_vs_ref"],
                        "min_j_overall": chk.to_dict()["min_j_overall"],
                        "extra_meta": out.extra_meta,
                    }
                )
                key = (mn, case.case_id)
                per_mc_times.setdefault(key, []).append(wall_ms)
                per_mc_pass.setdefault(key, []).append(passed)
                per_mc_iters.setdefault(key, []).append(int(out.total_iters))
                per_mc_cutbacks.setdefault(key, []).append(int(out.total_cutbacks))
                per_mc_setup.setdefault(key, []).append(float(out.setup_ms))
                per_mc_asm.setdefault(key, []).append(float(out.assembly_ms))
                per_mc_lin.setdefault(key, []).append(float(out.linear_solve_ms))
                per_mc_res.setdefault(key, []).append(float(out.residual_ls_ms))

    rss_peak_mb = _rss_mb()

    # Aggregate per method (overall + per tier); NEVER drop failed/timed-out cases from denominator!
    method_summaries: Dict[str, Any] = {}
    ref_valid_ids = [e["case_id"] for e in selected_entries if e["reference_valid"]]
    for mn in method_names:
        case_meds = [float(np.median(per_mc_times[(mn, cid)])) for cid in ref_valid_ids]
        case_pass_all = [all(per_mc_pass[(mn, cid)]) for cid in ref_valid_ids]
        all_trial_times = [t["wall_ms"] for t in raw_trials if t["method"] == mn and t["reference_valid"]]
        timeouts = sum(1 for t in raw_trials if t["method"] == mn and t["reference_valid"] and t["timed_out"])
        failures = sum(1 for ok in case_pass_all if not ok)

        by_tier: Dict[str, Any] = {}
        for tier in sorted(set(e["tier"] for e in selected_entries)):
            t_ids = [e["case_id"] for e in selected_entries if e["tier"] == tier and e["reference_valid"]]
            if not t_ids:
                continue
            tm = [float(np.median(per_mc_times[(mn, cid)])) for cid in t_ids]
            tp = [all(per_mc_pass[(mn, cid)]) for cid in t_ids]
            by_tier[tier] = {
                "n_cases": len(t_ids),
                "passed_cases": int(sum(tp)),
                "failed_cases": int(len(t_ids) - sum(tp)),
                "median_wall_ms": float(np.median(tm)),
                "p95_wall_ms": float(np.percentile(tm, 95)),
                "mean_iters": float(np.mean([np.mean(per_mc_iters[(mn, cid)]) for cid in t_ids])),
                "mean_setup_ms": float(np.mean([np.mean(per_mc_setup[(mn, cid)]) for cid in t_ids])),
                "mean_assembly_ms": float(np.mean([np.mean(per_mc_asm[(mn, cid)]) for cid in t_ids])),
                "mean_linear_solve_ms": float(np.mean([np.mean(per_mc_lin[(mn, cid)]) for cid in t_ids])),
                "mean_residual_ls_ms": float(np.mean([np.mean(per_mc_res[(mn, cid)]) for cid in t_ids])),
            }

        method_summaries[mn] = {
            "total_ref_valid_cases": len(ref_valid_ids),
            "passed_cases_all_repeats": int(sum(case_pass_all)),
            "failed_cases": int(failures),
            "timeout_trials": int(timeouts),
            "median_case_wall_ms": float(np.median(case_meds)) if case_meds else None,
            "p95_case_wall_ms": float(np.percentile(case_meds, 95)) if case_meds else None,
            "total_suite_median_ms": float(np.sum(case_meds)) if case_meds else None,
            "mean_iters": float(np.mean([np.mean(per_mc_iters[(mn, cid)]) for cid in ref_valid_ids])) if ref_valid_ids else None,
            "total_cutbacks": int(sum(np.sum(per_mc_cutbacks[(mn, cid)]) for cid in ref_valid_ids)),
            "all_trial_median_ms": float(np.median(all_trial_times)) if all_trial_times else None,
            "by_tier": by_tier,
        }

    # Select strongest valid CLASSICAL baseline on dev (never include non-classical candidates!)
    eligible_set = set(classical_baseline_names) if classical_baseline_names is not None else set(BASELINES.keys())
    valid_methods = [
        (ms["total_suite_median_ms"], ms["p95_case_wall_ms"], mn)
        for mn, ms in method_summaries.items()
        if mn in eligible_set and ms["failed_cases"] == 0 and ms["total_suite_median_ms"] is not None
    ]
    valid_methods.sort()
    if baseline_name_for_speedup is not None:
        if baseline_name_for_speedup not in method_summaries or method_summaries[baseline_name_for_speedup]["failed_cases"] != 0:
            raise ValueError(f"Explicit baseline '{baseline_name_for_speedup}' is missing or failed validation.")
        strongest: Optional[str] = baseline_name_for_speedup
    else:
        strongest = valid_methods[0][2] if valid_methods else None

    # Paired per-case speedup ratios relative to strongest valid baseline
    if strongest is not None:
        for mn in method_names:
            ratios = []
            for cid in ref_valid_ids:
                base_t = float(np.median(per_mc_times[(strongest, cid)]))
                cand_t = float(np.median(per_mc_times[(mn, cid)]))
                ratios.append(base_t / max(cand_t, 1e-9))
            method_summaries[mn]["paired_speedup_vs_strongest"] = {
                "baseline": strongest,
                "median_ratio": float(np.median(ratios)) if ratios else None,
                "min_ratio": float(np.min(ratios)) if ratios else None,
                "max_ratio": float(np.max(ratios)) if ratios else None,
            }

    return {
        "schema_version": SCHEMA_VERSION_V04_M0,
        "scope": "DEVELOPMENT_ONLY_NO_HOLDOUT",
        "machine": machine_metadata(settings.num_threads),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "repeats": int(repeats),
        "warmup": int(warmup),
        "order_seed": int(order_seed),
        "rss_start_mb": rss_start_mb,
        "rss_peak_mb": rss_peak_mb,
        "strongest_valid_baseline": strongest,
        "env_threads": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        },
        "methods": method_summaries,
        "raw_trials": raw_trials,
    }
