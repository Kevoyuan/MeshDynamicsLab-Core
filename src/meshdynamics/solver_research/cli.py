"""Runnable CLI entry point for v0.4 M0 solver research benchmark."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

from .profile import compute_bottleneck_profile
from .runner import generate_dev_manifest_and_refs, run_paired_benchmark
from .schema import SolverSettings, verify_legacy_hashes


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="meshdynamics.solver_research.cli")
    sub = ap.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-dev", help="Generate DEV-ONLY manifest and trusted exact Newton refs.")
    p_gen.add_argument("--out-dir", default="artifacts/solver_research_v04/dev")
    p_gen.add_argument("--timeout-s", type=float, default=120.0)

    p_b = sub.add_parser("benchmark", help="Run paired randomized classical baseline benchmark + profile.")
    p_b.add_argument("--manifest-dir", default="artifacts/solver_research_v04/dev")
    p_b.add_argument("--repeats", type=int, default=3)
    p_b.add_argument("--warmup", type=int, default=1)
    p_b.add_argument("--seed", type=int, default=409901)
    p_b.add_argument("--tiers", nargs="*", default=None, help="Optional subset of tiers (e.g. small_1.3k medium_3.1k).")

    p_v = sub.add_parser("verify-legacy", help="Verify protected legacy v0.1-v0.3 file hashes.")
    p_v.add_argument("--manifest-dir", default="artifacts/solver_research_v04/dev")

    args = ap.parse_args(argv)

    if args.command == "generate-dev":
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
        settings = SolverSettings(timeout_s=args.timeout_s, timeout_penalty_s=args.timeout_s)
        m = generate_dev_manifest_and_refs(args.out_dir, settings=settings, repo_root=".")
        print(json.dumps({
            "total_cases": m["total_cases"],
            "reference_valid_cases": m["reference_valid_cases"],
            "reference_failed_cases": m["reference_failed_cases"],
            "skipped_tiers": m["skipped_tiers"],
            "manifest_sha256": m["manifest_sha256"],
        }, indent=2))
        return 0

    if args.command == "benchmark":
        m_dir = Path(args.manifest_dir)
        bench = run_paired_benchmark(
            m_dir,
            repeats=args.repeats,
            warmup=args.warmup,
            order_seed=args.seed,
            tier_filter=args.tiers,
            repo_root=".",
        )
        with (m_dir / "dev_benchmark.json").open("w", encoding="utf-8") as f:
            json.dump(bench, f, indent=2)

        strongest = bench["strongest_valid_baseline"]
        profiles = {
            mn: compute_bottleneck_profile(bench, mn)
            for mn in bench["methods"]
        }
        with (m_dir / "dev_profile.json").open("w", encoding="utf-8") as f:
            json.dump({"strongest_valid_baseline": strongest, "profiles": profiles}, f, indent=2)

        print(json.dumps({
            "strongest_valid_baseline": strongest,
            "rss_peak_mb": round(bench["rss_peak_mb"], 1),
            "methods": {
                mn: {
                    "passed": f"{v['passed_cases_all_repeats']}/{v['total_ref_valid_cases']}",
                    "suite_median_ms": round(v["total_suite_median_ms"], 1) if v["total_suite_median_ms"] is not None else None,
                    "p95_ms": round(v["p95_case_wall_ms"], 1) if v["p95_case_wall_ms"] is not None else None,
                    "paired_speedup": round(v["paired_speedup_vs_strongest"]["median_ratio"], 3) if v.get("paired_speedup_vs_strongest") else None,
                }
                for mn, v in bench["methods"].items()
            },
        }, indent=2))
        return 0

    if args.command == "verify-legacy":
        m_dir = Path(args.manifest_dir)
        with (m_dir / "dev_manifest.json").open("r", encoding="utf-8") as f:
            m = json.load(f)
        bad = verify_legacy_hashes(m["legacy_protected_hashes"], repo_root=".")
        if bad:
            print(json.dumps({"ok": False, "mismatches": bad}, indent=2))
            return 1
        print(json.dumps({"ok": True, "checked_files": len(m["legacy_protected_hashes"])}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
