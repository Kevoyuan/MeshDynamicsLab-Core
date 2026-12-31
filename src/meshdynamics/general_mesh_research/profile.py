"""Bottleneck profiler, Amdahl upper bounds, failure-cost separation, and v0.4 structured delta."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np


def _stage_profile(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n_trials": 0, "n_cases": 0}
    setup = float(np.mean([r["setup_ms"] for r in rows]))
    asm = float(np.mean([r["assembly_ms"] for r in rows]))
    lin = float(np.mean([r["linear_solve_ms"] for r in rows]))
    res_ls = float(np.mean([r["residual_ls_ms"] for r in rows]))
    solver_wall = float(np.mean([r["solver_wall_ms"] for r in rows]))
    comp_sum = setup + asm + lin + res_ls
    unattributed = max(0.0, solver_wall - comp_sum)
    denom = max(solver_wall, comp_sum, 1e-9)

    shares = {
        "setup": setup / denom,
        "assembly": asm / denom,
        "linear_solve": lin / denom,
        "residual_ls": res_ls / denom,
        "unattributed": unattributed / denom,
    }
    stage_only = {k: shares[k] for k in ("setup", "assembly", "linear_solve", "residual_ls")}
    dom_stage = max(stage_only.items(), key=lambda kv: kv[1])[0]

    extra_facs = [int((r.get("extra_meta") or {}).get("factorizations", 0)) for r in rows]
    extra_reuse = [int((r.get("extra_meta") or {}).get("factor_reuses", 0)) for r in rows]
    extra_kry = [int((r.get("extra_meta") or {}).get("krylov_iters_total", 0)) for r in rows]
    extra_fb = [int((r.get("extra_meta") or {}).get("fallback_direct_count", 0)) for r in rows]
    return {
        "n_trials": len(rows),
        "n_cases": len(set(r["case_id"] for r in rows)),
        "mean_solver_wall_ms": solver_wall,
        "mean_solver_plus_import_ms": float(np.mean([r.get("solver_plus_import_ms", r["solver_wall_ms"]) for r in rows])),
        "mean_outer_process_wall_ms": float(np.mean([r["outer_process_wall_ms"] for r in rows])),
        "mean_disk_io_load_ms": float(np.mean([r["disk_io_load_ms"] for r in rows])),
        "max_peak_rss_mb": float(np.max([r["peak_rss_mb"] for r in rows])),
        "mean_iters": float(np.mean([r["total_iters"] for r in rows])),
        "mean_factorizations": float(np.mean(extra_facs)),
        "mean_factor_reuses": float(np.mean(extra_reuse)),
        "mean_krylov_iters": float(np.mean(extra_kry)),
        "total_direct_fallbacks": int(np.sum(extra_fb)),
        "components_ms": {
            "setup": setup,
            "assembly": asm,
            "linear_solve": lin,
            "residual_ls": res_ls,
            "unattributed_wall": unattributed,
            "reported_sum_ms": comp_sum,
            "external_solver_wall_ms": solver_wall,
        },
        "shares": shares,
        "dominant_stage": dom_stage,
        "amdahl_upper_bound_if_dominant_eliminated": float(1.0 / max(1.0 - shares[dom_stage], 1e-6)),
        "amdahl_upper_bound_if_linear_solve_eliminated": float(1.0 / max(1.0 - shares["linear_solve"], 1e-6)),
        "amdahl_upper_bound_if_assembly_eliminated": float(1.0 / max(1.0 - shares["assembly"], 1e-6)),
    }


def _failure_profile(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n_failed_trials": 0}
    return {
        "n_failed_trials": len(rows),
        "n_timeout_trials": sum(1 for r in rows if r.get("timed_out")),
        "n_memory_exceeded_trials": sum(1 for r in rows if r.get("memory_exceeded")),
        "mean_raw_wall_ms": float(np.mean([r["solver_wall_ms"] for r in rows])),
        "mean_scored_wall_ms": float(np.mean([r["scored_solver_wall_ms"] for r in rows])),
        "max_peak_rss_mb": float(np.max([r["peak_rss_mb"] for r in rows])),
        "failure_reasons": sorted(set(str(r.get("failure_reason") or "checker_reject") for r in rows)),
    }


def compute_general_bottleneck_profile(
    benchmark: Dict[str, Any],
    v04_dev_profile_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Build per-method, per-tier, and per-topology bottleneck profiles separating passed vs failed trials."""
    trials = [t for t in benchmark["raw_trials"] if t.get("reference_valid", True)]
    methods = list(benchmark["methods"].keys())

    profiles: Dict[str, Any] = {}
    for mn in methods:
        m_all = [t for t in trials if t["method"] == mn]
        m_pass = [t for t in m_all if t.get("passed_checker")]
        m_fail = [t for t in m_all if not t.get("passed_checker")]

        by_tier: Dict[str, Any] = {}
        for tier in sorted(set(t["tier"] for t in m_all)):
            by_tier[tier] = _stage_profile([t for t in m_pass if t["tier"] == tier])

        by_topology: Dict[str, Any] = {}
        for topo in sorted(set(t["topology_kind"] for t in m_all)):
            by_topology[topo] = _stage_profile([t for t in m_pass if t["topology_kind"] == topo])

        profiles[mn] = {
            "passed_trials_count": len(m_pass),
            "failed_trials_profile": _failure_profile(m_fail),
            "by_tier": by_tier,
            "by_topology": by_topology,
        }

    v04_comparison: Optional[Dict[str, Any]] = None
    if v04_dev_profile_path is not None and Path(v04_dev_profile_path).exists():
        v04_raw = json.loads(Path(v04_dev_profile_path).read_text(encoding="utf-8"))
        v04_splu = (v04_raw.get("profiles") or {}).get("newton_secant_splu", {}).get("by_tier", {})
        v04_comparison = {
            "v04_reference_method": "newton_secant_splu",
            "v04_structured_by_tier": {
                tier: {
                    "dominant_stage": td.get("dominant_stage"),
                    "shares": td.get("shares"),
                    "mean_iters": td.get("mean_iters"),
                }
                for tier, td in v04_splu.items()
            },
        }

    return {
        "strongest_valid_classical_baseline": benchmark.get("strongest_valid_classical_baseline"),
        "strongest_valid_classical_by_tier": benchmark.get("strongest_valid_classical_by_tier"),
        "profiles": profiles,
        "v04_structured_reference_profile": v04_comparison,
    }
