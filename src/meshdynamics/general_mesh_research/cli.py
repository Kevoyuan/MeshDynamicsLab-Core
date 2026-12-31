"""Runnable CLI entry point for v0.5 G0 general-mesh benchmark, integrity check, and audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

from .contract import SolverSettings
from .incumbent_v04 import diff_audit_against_v04_candidate
from .profile import compute_general_bottleneck_profile
from .runner import (
    generate_dev_manifest_and_refs,
    run_paired_general_benchmark,
    verify_manifest_integrity,
)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="meshdynamics.general_mesh_research.cli")
    sub = ap.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-dev", help="Generate DEV-ONLY explicit meshes, exact refs, and protection lock.")
    p_gen.add_argument("--out-dir", default="artifacts/general_mesh_v05/dev")
    p_gen.add_argument("--timeout-s", type=float, default=120.0)
    p_gen.add_argument("--memory-cap-mb", type=float, default=3584.0)

    p_b = sub.add_parser("benchmark", help="Run cold-subprocess paired interleaved G0 benchmark + bottleneck profile.")
    p_b.add_argument("--manifest-dir", default="artifacts/general_mesh_v05/dev")
    p_b.add_argument("--repeats", type=int, default=3)
    p_b.add_argument("--warmup", type=int, default=1)
    p_b.add_argument("--seed", type=int, default=510701)
    p_b.add_argument("--tiers", nargs="*", default=None)
    p_b.add_argument("--methods", nargs="*", default=None)
    p_b.add_argument("--expected-lock-sha256", default=None)
    p_b.add_argument("--diagnostic", action="store_true", help="Relax strict G0 certification gates (marks output DIAGNOSTIC_ONLY).")
    p_b.add_argument("--v04-profile", default="artifacts/solver_research_v04/dev/dev_profile.json")

    p_v = sub.add_parser("verify-integrity", help="Verify prior v0.1-v0.4 immutability and G0 lock/manifest/input/ref digests.")
    p_v.add_argument("--manifest-dir", default="artifacts/general_mesh_v05/dev")
    p_v.add_argument("--expected-lock-sha256", default=None)
    p_v.add_argument("--strict-certification", action="store_true")

    sub.add_parser("audit-incumbent", help="Print automated allowlisted diff audit between frozen v0.4 candidate and general incumbent.")

    args = ap.parse_args(argv)

    if args.command == "generate-dev":
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "2")
        settings = SolverSettings(
            timeout_s=float(args.timeout_s),
            timeout_penalty_s=float(args.timeout_s),
            memory_cap_mb=float(args.memory_cap_mb),
            num_threads=2,
        )
        m = generate_dev_manifest_and_refs(args.out_dir, settings=settings, repo_root=".")
        print(
            json.dumps(
                {
                    "total_cases": m["total_cases"],
                    "reference_valid_cases": m["reference_valid_cases"],
                    "reference_failed_cases": m["reference_failed_cases"],
                    "skipped_tiers": m["skipped_tiers"],
                    "manifest_sha256": m["manifest_sha256"],
                    "protection_lock_sha256": m["protection_lock_sha256"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "benchmark":
        m_dir = Path(args.manifest_dir)
        bench = run_paired_general_benchmark(
            m_dir,
            method_names=args.methods,
            repeats=args.repeats,
            warmup=args.warmup,
            order_seed=args.seed,
            tier_filter=args.tiers,
            repo_root=".",
            require_lock=True,
            expected_lock_sha256=args.expected_lock_sha256,
            strict_certification=not bool(args.diagnostic),
        )
        (m_dir / "dev_benchmark.json").write_text(json.dumps(bench, indent=2, allow_nan=False), encoding="utf-8")

        prof = compute_general_bottleneck_profile(bench, v04_dev_profile_path=args.v04_profile)
        (m_dir / "dev_profile.json").write_text(json.dumps(prof, indent=2, allow_nan=False), encoding="utf-8")

        summary = {
            "certification_mode": bench["certification_mode"],
            "protection_lock_sha256": bench["protection_lock_sha256"],
            "strongest_valid_classical_baseline": bench["strongest_valid_classical_baseline"],
            "strongest_valid_classical_by_tier": bench["strongest_valid_classical_by_tier"],
            "reference_valid_cases": bench["reference_valid_cases"],
            "reference_failed_case_ids": bench["reference_failed_case_ids"],
            "methods": {
                mn: {
                    "passed": f"{v.get('passed_cases_all_repeats', 0)}/{v.get('n_cases', 0)}",
                    "sum_median_solver_ms": round(v["sum_case_median_solver_ms"], 1) if "sum_case_median_solver_ms" in v else None,
                    "sum_median_outer_ms": round(v["sum_case_median_outer_ms"], 1) if "sum_case_median_outer_ms" in v else None,
                    "p95_solver_ms": round(v["p95_case_solver_ms"], 1) if "p95_case_solver_ms" in v else None,
                    "max_peak_rss_mb": round(v["max_peak_rss_mb"], 1) if "max_peak_rss_mb" in v else None,
                    "paired_vs_strongest_speedup": (
                        round(v["paired_vs_strongest_classical"]["median_speedup"], 3)
                        if v.get("paired_vs_strongest_classical") and v["paired_vs_strongest_classical"].get("median_speedup") is not None
                        else None
                    ),
                }
                for mn, v in bench["methods"].items()
            },
            "speedup_decomposition": bench["speedup_decomposition"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "verify-integrity":
        _, errors = verify_manifest_integrity(
            args.manifest_dir,
            repo_root=".",
            require_lock=True,
            expected_lock_sha256=args.expected_lock_sha256,
            strict_certification=bool(args.strict_certification),
        )
        if errors:
            print(json.dumps({"ok": False, "errors": errors}, indent=2))
            return 1
        print(json.dumps({"ok": True, "manifest_dir": str(args.manifest_dir)}, indent=2))
        return 0

    if args.command == "audit-incumbent":
        audit = diff_audit_against_v04_candidate()
        print(json.dumps(audit, indent=2))
        return 0 if audit["exact_allowlisted_adapter_only"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
