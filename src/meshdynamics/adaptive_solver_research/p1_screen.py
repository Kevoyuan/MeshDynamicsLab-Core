"""v0.7 N2/P1 stage-3 screen: 1-repeat paired cold subprocess, P0 vs P1 only.

Predeclared cases (docs/v07_n0_execution.md section 4): l00_9k, l02_nu042_10k, probe_20k_taper_rot_perm,
probe_50k_taper_rot_perm. Identical settings, preconditioner and all 13 requested states; no
duplicate baselines and no H2 access. Adoption rule (N0 section 4.3):
  full-trajectory reduction >= 8% on the 20k/50k cases, OR >= 5% median on the >= 9k cases,
  with zero checker failures and <= 2% maximum single-case regression.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import experiment as X
from .p1_candidate import V07_P1_METHOD, V07_P1_SPEC

P0_METHOD = "v07_p0_alg_cost"
SCREEN_CASES = (
    "v05_dev_l00_stepped_9k",
    "v06_dev_l02_taper_nu042_10k",
    "probe_20k_taper_rot_perm",
    "probe_50k_taper_rot_perm",
)
# Predeclared 20k/50k tier cases (tier label, not a DOF threshold: probe_20k has 19,992 DOF).
BIG_CASES = ("probe_20k_taper_rot_perm", "probe_50k_taper_rot_perm")


def _adoption(raw: List[Dict[str, Any]]) -> Dict[str, Any]:
    med: Dict[str, Dict[str, float]] = {}
    fails: Dict[str, int] = {}
    dofs: Dict[str, int] = {}
    routes: Dict[str, Any] = {}
    for t in raw:
        key = f"{t['method']}::{t['case_id']}"
        med.setdefault(key, []).append(float(t["scored_solver_wall_ms"]))
        fails[key] = fails.get(key, 0) + (0 if t["passed_checker"] else 1)
        dofs[t["case_id"]] = int(t["n_free_dofs"])
        if t["method"] == V07_P1_METHOD:
            routes[t["case_id"]] = t.get("route")

    per_case: Dict[str, Dict[str, float]] = {}
    for c in dofs:
        p0 = float(np.median(med[f"{P0_METHOD}::{c}"]))
        p1 = float(np.median(med[f"{V07_P1_METHOD}::{c}"]))
        per_case[c] = {
            "n_free_dofs": dofs[c],
            "p0_ms": p0,
            "p1_ms": p1,
            "reduction_pct": 100.0 * (1.0 - p1 / p0),
            "p1_route": routes.get(c),
        }
    big = [v["reduction_pct"] for c, v in per_case.items() if c in BIG_CASES]
    ge9k = [v["reduction_pct"] for v in per_case.values() if v["n_free_dofs"] >= 9000]
    worst = min(v["reduction_pct"] for v in per_case.values())  # most negative = worst case
    total_fail = sum(fails.values())
    adopt_big = bool(big) and min(big) >= 8.0
    adopt_med = bool(ge9k) and float(np.median(ge9k)) >= 5.0
    return {
        "per_case": per_case,
        "reduction_20k_50k_pct": big,
        "reduction_ge9k_pct": ge9k,
        "median_reduction_ge9k_pct": float(np.median(ge9k)) if ge9k else None,
        "max_single_case_regression_pct": max(0.0, -worst),
        "failures_total": int(total_fail),
        "criterion_ge8pct_on_20k_50k": adopt_big,
        "criterion_ge5pct_median_ge9k": adopt_med,
        "zero_failures": total_fail == 0,
        "no_case_regression_over_2pct": worst >= -2.0,
        "adopt_p1": bool((adopt_big or adopt_med) and total_fail == 0 and worst >= -2.0),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v0.7 P1 stage-3 apples-to-apples screen")
    ap.add_argument("--cases", default=",".join(SCREEN_CASES))
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--from-artifact",
        default="",
        help="recompute the adoption block from an existing screen artifact (no new benchmark)",
    )
    args = ap.parse_args(argv)

    if args.from_artifact:
        art = json.loads(Path(args.from_artifact).read_text())
        art["adoption"] = _adoption(art["raw_trials"])
        out = Path(args.out)
        out.write_text(json.dumps(art, indent=2, sort_keys=True, allow_nan=False) + chr(10))
        print(json.dumps(art["adoption"], indent=2, sort_keys=True))
        return 0

    X.V07_METHOD_SPECS[V07_P1_METHOD] = V07_P1_SPEC  # runtime registry only; no file change
    methods = [P0_METHOD, V07_P1_METHOD]
    art = X.run_paired(
        [X.V05_DEV_DIR, X.V06_DEV_DIR],
        methods=methods,
        case_ids=[c.strip() for c in args.cases.split(",") if c.strip()],
        repeats=int(args.repeats),
        warmup=0,
    )
    art["schema_version"] = "adaptive_solver_v07_p1_screen_1.0.0"
    art["scope"] = "H1 development only; P0 vs P1 kernels, no duplicate baselines, no H2"
    art["lock_audit"] = X.verify_lock(Path("."))
    art["score_vs_p0"] = X.score(art, baseline=P0_METHOD)
    art["adoption"] = _adoption(art["raw_trials"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(art, indent=2, sort_keys=True, allow_nan=False) + chr(10))
    print(json.dumps(art["adoption"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
