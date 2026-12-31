"""Lock-pinned experiment CLI for v0.6 H1 (wraps the untouched G0 cold-subprocess runner).

Subcommands
-----------
verify_lock   : fail-closed verification of the 182-file v0.5 freeze.
bench         : paired interleaved cold-subprocess benchmark on a manifest dir.
score         : exact H1 qualification metrics from saved raw trials.
screen        : cheap 1-repeat subset screen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..general_mesh_research.runner import run_paired_general_benchmark
from .freeze_guard import verify_v05_root_lock

V05_INCUMBENT = "g1_frozen_candidate"
V06_CANDIDATE = "v06_frozen_candidate"
PYAMG_BASELINE = "v06_external_pyamg_sa_gmres"

CUSTOM_SPECS: Dict[str, str] = {
    V05_INCUMBENT: "meshdynamics.general_mesh_research.g1_candidate:solve_g1_candidate",
    V06_CANDIDATE: "meshdynamics.multilevel_research.candidate:solve_v06_candidate",
    PYAMG_BASELINE: "meshdynamics.multilevel_research.amg_baseline:solve_pyamg_newton_baseline",
    "v06_mech_a1_sa_cheb": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_a1_cheb",
    "v06_mech_a2_sa_schwarz": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_a2_schwarz",
    "v06_mech_a3_sa_light_ilu": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_a3_light_ilu",
    "v06_mech_b_adaptive_ml": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_b_adaptive",
    "v06_mech_c_guarded_ml_nl": "meshdynamics.multilevel_research.mechanisms:solve_v06_mech_c_guarded_ml_nl",
    "v06_abl_no_deformed_rbm": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_no_deformed_rbm",
    "v06_abl_unsmoothed_p": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_unsmoothed_p",
    "v06_abl_no_regime_selector": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_no_regime_selector",
    "v06_abl_no_mf_selector": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_no_mf_selector",
    "v06_abl_fixed_refresh": "meshdynamics.multilevel_research.mechanisms:solve_v06_abl_fixed_refresh",
}


def _lock_sha(manifest_dir: str) -> str:
    p = Path(manifest_dir) / "g0_protection_lock.json"
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cmd_bench(args: argparse.Namespace) -> int:
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    specs = {m: CUSTOM_SPECS[m] for m in methods if m in CUSTOM_SPECS}
    t0 = time.perf_counter()
    res = run_paired_general_benchmark(
        args.manifest_dir,
        method_names=methods,
        custom_solver_specs=specs,
        repeats=args.repeats,
        warmup=args.warmup,
        repo_root=args.repo_root,
        require_lock=True,
        expected_lock_sha256=_lock_sha(args.manifest_dir),
        strict_certification=False,
        tier_filter=[t.strip() for t in args.tiers.split(",")] if args.tiers else None,
    )
    res["harness_wall_s"] = float(time.perf_counter() - t0)
    res["manifest_dir"] = str(args.manifest_dir)
    res["methods"] = methods
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {out} trials={len(res.get('raw_trials', []))} wall={res['harness_wall_s']:.1f}s")
    return 0


def _case_medians(trials: Sequence[Dict[str, Any]], method: str) -> Dict[str, float]:
    by_case: Dict[str, List[float]] = {}
    for t in trials:
        if t["method"] != method:
            continue
        by_case.setdefault(t["case_id"], []).append(float(t["scored_solver_wall_ms"]))
    return {c: float(np.median(v)) for c, v in by_case.items()}


def score_trials(
    trials: Sequence[Dict[str, Any]],
    incumbent: str = V05_INCUMBENT,
    candidate: str = V06_CANDIDATE,
    large_dof_threshold: int = 9000,
) -> Dict[str, Any]:
    """Exact H1 qualification metrics (docs/v06_h0_execution.md section 10)."""
    valid_cases = sorted({t["case_id"] for t in trials if t["reference_valid"]})
    dofs = {}
    for t in trials:
        dofs[t["case_id"]] = int(t["n_free_dofs"])
    inc = _case_medians(trials, incumbent)
    cand = _case_medians(trials, candidate)
    shared = [c for c in valid_cases if c in inc and c in cand]
    large = [c for c in shared if dofs[c] >= large_dof_threshold]

    def _red(cs: List[str]) -> Optional[float]:
        if not cs:
            return None
        return float(np.median([1.0 - cand[c] / max(inc[c], 1e-9) for c in cs]))

    def _p95_ratio(cs: List[str]) -> Optional[float]:
        if not cs:
            return None
        b = float(np.percentile([inc[c] for c in cs], 95))
        a = float(np.percentile([cand[c] for c in cs], 95))
        return float(a / max(b, 1e-9))

    passed = {
        m: sorted({t["case_id"] for t in trials if t["method"] == m and t["passed_checker"]})
        for m in {t["method"] for t in trials}
    }
    all_pass = {
        m: all(
            t["passed_checker"]
            for t in trials
            if t["method"] == m and t["case_id"] in valid_cases
        )
        for m in passed
    }
    per_case = {
        c: {
            "n_free_dofs": dofs[c],
            "incumbent_median_scored_ms": inc[c],
            "candidate_median_scored_ms": cand[c],
            "reduction": float(1.0 - cand[c] / max(inc[c], 1e-9)),
        }
        for c in shared
    }
    med_large = _red(large)
    p95_large = _p95_ratio(large)
    qualify = bool(
        med_large is not None
        and med_large >= 0.20
        and p95_large is not None
        and p95_large <= 1.05
        and all_pass.get(candidate, False)
        and all_pass.get(incumbent, False)
    )
    return {
        "incumbent": incumbent,
        "candidate": candidate,
        "valid_reference_cases": valid_cases,
        "large_cases": large,
        "median_reduction_large": med_large,
        "p95_ratio_large": p95_large,
        "median_reduction_all": _red(shared),
        "p95_ratio_all": _p95_ratio(shared),
        "candidate_all_repeats_pass": bool(all_pass.get(candidate, False)),
        "incumbent_all_repeats_pass": bool(all_pass.get(incumbent, False)),
        "qualifies_h1_targets": qualify,
        "per_case": per_case,
    }


def cmd_score(args: argparse.Namespace) -> int:
    trials: List[Dict[str, Any]] = []
    for p in args.trials.split(","):
        doc = json.loads(Path(p).read_text(encoding="utf-8"))
        trials.extend(doc.get("raw_trials", []))
    res = score_trials(trials, incumbent=args.incumbent, candidate=args.candidate)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_case"}, indent=2))
    return 0


def cmd_verify_lock(args: argparse.Namespace) -> int:
    rep = verify_v05_root_lock(args.repo_root)
    print(json.dumps(rep, indent=2))
    return 0 if rep["verified"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m meshdynamics.multilevel_research.experiment")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("verify_lock")
    s.add_argument("--repo-root", default=".")
    s.set_defaults(func=cmd_verify_lock)

    s = sub.add_parser("bench")
    s.add_argument("--manifest-dir", required=True)
    s.add_argument("--methods", default=f"{V05_INCUMBENT},{V06_CANDIDATE}")
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--tiers", default="")
    s.add_argument("--repo-root", default=".")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("score")
    s.add_argument("--trials", required=True, help="comma-separated benchmark JSON paths")
    s.add_argument("--incumbent", default=V05_INCUMBENT)
    s.add_argument("--candidate", default=V06_CANDIDATE)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_score)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
