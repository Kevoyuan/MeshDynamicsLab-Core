"""v0.7 P0 experiment harness: lock verifier, paired cold-subprocess runner, H1-dev scorer.

Reuses the frozen v0.5 harness primitives (invoke_cold_subprocess, manifest integrity,
independent reference checker). Nothing in v0.1-v0.6 is modified.

Commands:
  verify-lock   308-file v0.6 lock + H2 hygiene + new-file-only audit
  screen        bounded 1-repeat paired screen on representative locked H1 dev cases
  bench         reproducible paired cold benchmark (repeats/warmup configurable)
  score         score a bench/screen artifact against the frozen v0.5 baseline
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..general_mesh_research.checker import check_general_solution_independently
from ..general_mesh_research.contract import ExplicitMeshProblem, SolverSettings
from ..general_mesh_research.runner import invoke_cold_subprocess, verify_manifest_integrity

LOCK_PATH = Path("artifacts/adaptive_solver_v07/v06_root_lock.json")
V05_DEV_DIR = Path("artifacts/general_mesh_v05/dev")
V06_DEV_DIR = Path("artifacts/multilevel_solver_v06/dev_suite")
FORBIDDEN_H2_TOKENS = ("multilevel_solver_v06/final", "v06_multilevel_final")
ALLOWED_NEW_PREFIXES = (
    "src/meshdynamics/adaptive_solver_research/",
    "tests/test_adaptive_solver_research",
    "docs/v07",
    "artifacts/adaptive_solver_v07/",
)
V07_METHOD_SPECS: Dict[str, str] = {
    "g1_frozen_candidate": "meshdynamics.general_mesh_research.g1_candidate:solve_g1_candidate",
    "v06_frozen_candidate": "meshdynamics.multilevel_research.candidate:solve_v06_candidate",
    "v07_p0_rule": "meshdynamics.adaptive_solver_research.candidate:solve_v07_p0_rule",
    "v07_p0_alg_cost": "meshdynamics.adaptive_solver_research.candidate:solve_v07_p0_alg_cost",
    "v07_p0_coarse_probe": "meshdynamics.adaptive_solver_research.candidate:solve_v07_p0_coarse_probe",
}
BASELINE_METHOD = "g1_frozen_candidate"
SCREEN_CASES = (
    "v05_dev_s01_jitter_rot_perm",
    "v05_dev_m00_taper_waist_rot",
    "v05_dev_l01_delaunay_9k",
    "v05_dev_l00_stepped_9k",
    "v06_dev_l02_taper_nu042_10k",
    "probe_20k_taper_rot_perm",
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_not_h2(path: Path) -> None:
    s = str(path).replace("\\", "/")
    for tok in FORBIDDEN_H2_TOKENS:
        if tok in s:
            raise RuntimeError(f"H2 hygiene violation: refusing to read {s}")


def verify_lock(repo_root: Path = Path(".")) -> Dict[str, Any]:
    """Verify the immutable 308-file v0.6 lock and audit that only allowed new files exist."""
    lock_file = repo_root / LOCK_PATH
    lock = json.loads(lock_file.read_text())
    expected: Dict[str, str] = lock["sha256"]
    mismatches: List[str] = []
    missing: List[str] = []
    for rel, sha in expected.items():
        p = repo_root / rel
        if not p.exists():
            missing.append(rel)
            continue
        if _sha256_file(p) != sha:
            mismatches.append(rel)
    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=str(repo_root), capture_output=True, text=True, check=False
        ).stdout.splitlines()
    except Exception:  # noqa: BLE001
        dirty = []
    changed = [ln[3:].strip() for ln in dirty if ln.strip()]
    disallowed = [
        c
        for c in changed
        if not any(c.startswith(pref) for pref in ALLOWED_NEW_PREFIXES)
        and not c.startswith("artifacts/adaptive_solver_v07/")
    ]
    return {
        "lock_file": str(LOCK_PATH),
        "lock_file_sha256": _sha256_file(lock_file),
        "locked_file_count": len(expected),
        "mismatches": mismatches,
        "missing": missing,
        "changed_paths": changed,
        "disallowed_changed_paths": disallowed,
        "ok": (not mismatches) and (not missing) and (not disallowed),
    }


def _protected_registry_names() -> set:
    from ..general_mesh_research.baselines import G0_SOLVER_REGISTRY

    return set(G0_SOLVER_REGISTRY.keys()) | {"reference_exact_newton_splu"}


def _load_cases(
    manifest_dirs: Sequence[Path], case_ids: Optional[Sequence[str]], repo_root: Path
) -> List[Tuple[Dict[str, Any], Path, ExplicitMeshProblem, Optional[Tuple[np.ndarray, ...]]]]:
    loaded = []
    for mdir in manifest_dirs:
        _assert_not_h2(mdir)
        m_path = repo_root / mdir
        manifest, errors = verify_manifest_integrity(
            m_path, repo_root=repo_root, require_lock=True, strict_certification=False
        )
        if errors:
            raise ValueError(f"Manifest integrity check failed for {mdir}: {errors[:5]}")
        for e in manifest["cases"]:
            if case_ids is not None and e["case_id"] not in case_ids:
                continue
            inp = (m_path / e["input_npz_relpath"]).resolve()
            prob = ExplicitMeshProblem.load_npz(inp)
            ref_tuple = None
            if e.get("reference_valid") and e.get("ref_npz_relpath"):
                with np.load(m_path / e["ref_npz_relpath"], allow_pickle=False) as z:
                    ref_tuple = (
                        z["u_m"].astype(np.float64, copy=True),
                        z["reaction_forces_n"].astype(np.float64, copy=True),
                        z["strain_energies_j"].astype(np.float64, copy=True),
                        z["total_energies_j"].astype(np.float64, copy=True),
                    )
            loaded.append((e, inp, prob, ref_tuple))
    if case_ids is not None:
        found = {e["case_id"] for e, _, _, _ in loaded}
        missing = [c for c in case_ids if c not in found]
        if missing:
            raise ValueError(f"Requested case ids not found in manifests: {missing}")
    return loaded


def run_paired(
    manifest_dirs: Sequence[Path],
    *,
    methods: Sequence[str],
    case_ids: Optional[Sequence[str]] = None,
    repeats: int = 1,
    warmup: int = 0,
    order_seed: int = 510701,
    repo_root: Path = Path("."),
) -> Dict[str, Any]:
    """Paired interleaved cold-subprocess benchmark over frozen harness primitives."""
    if repeats < 1 or warmup < 0:
        raise ValueError("Invalid repeats/warmup")
    loaded = _load_cases(manifest_dirs, case_ids, repo_root)
    if not loaded:
        raise ValueError("No cases selected")
    settings = SolverSettings.from_dict(
        json.loads((repo_root / manifest_dirs[0] / "dev_manifest.json").read_text())["settings"]
    )
    protected = _protected_registry_names()
    specs = {m: V07_METHOD_SPECS[m] for m in methods if m in V07_METHOD_SPECS and m not in protected}
    unknown = [m for m in methods if m not in V07_METHOD_SPECS and m not in protected]
    if unknown:
        raise ValueError(f"Unknown method(s) without a solver spec: {unknown}")

    rng = np.random.default_rng(int(order_seed))
    if warmup > 0:
        for _ in range(int(warmup)):
            for e, inp, _, _ in loaded[:1]:
                for mn in rng.permutation(list(methods)):
                    invoke_cold_subprocess(
                        str(mn),
                        inp,
                        settings,
                        repo_root=repo_root,
                        expected_input_sha256=e["input_npz_sha256"],
                        custom_solver_spec=specs.get(str(mn), ""),
                    )

    penalty_ms = float(settings.timeout_penalty_s) * 1000.0
    raw_trials: List[Dict[str, Any]] = []
    for rep in range(int(repeats)):
        for ci in rng.permutation(len(loaded)):
            entry, inp, prob, ref_tuple = loaded[int(ci)]
            for mn_raw in rng.permutation(list(methods)):
                mn = str(mn_raw)
                inv = invoke_cold_subprocess(
                    mn,
                    inp,
                    settings,
                    repo_root=repo_root,
                    expected_input_sha256=entry["input_npz_sha256"],
                    custom_solver_spec=specs.get(mn, ""),
                )
                out = inv.output
                if ref_tuple is not None:
                    chk = check_general_solution_independently(
                        prob,
                        settings,
                        out,
                        ref_u_m=ref_tuple[0],
                        ref_reactions_n=ref_tuple[1],
                        ref_strain_energies_j=ref_tuple[2],
                        ref_total_energies_j=ref_tuple[3],
                        require_full_reference=True,
                    )
                else:
                    chk = check_general_solution_independently(prob, settings, out)
                passed = bool(chk.passed)
                raw_ms = float(out.total_wall_ms)
                em = dict(out.extra_meta or {})
                rd = em.get("route_decision") or {}
                raw_trials.append(
                    {
                        "repeat": int(rep),
                        "case_id": entry["case_id"],
                        "tier": entry["tier"],
                        "n_free_dofs": int(entry["quality_report"]["n_free_dofs"]),
                        "n_tets": int(entry["quality_report"]["n_tets"]),
                        "method": mn,
                        "passed_checker": passed,
                        "timed_out": bool(out.timed_out),
                        "memory_exceeded": bool(out.memory_exceeded),
                        "reported_converged": bool(out.reported_converged),
                        "failure_reason": out.failure_reason if not passed else None,
                        "checker_reasons": chk.reasons[:6],
                        "solver_wall_ms": raw_ms,
                        "scored_solver_wall_ms": raw_ms if passed else max(raw_ms, penalty_ms),
                        "import_resolve_ms": float(inv.import_resolve_ms),
                        "outer_process_wall_ms": float(inv.outer_process_wall_ms),
                        "peak_rss_mb": float(inv.peak_rss_mb),
                        "total_iters": int(out.total_iters),
                        "setup_ms": float(out.setup_ms),
                        "selector_ms": float(em.get("selector_ms", 0.0) or 0.0),
                        "route": rd.get("route"),
                        "route_reason": rd.get("reason"),
                        "route_policy": rd.get("policy"),
                        "predicted_ratio": rd.get("predicted_ratio"),
                        "runtime_fallback": bool(em.get("runtime_fallback", False)),
                        "extra_meta": em,
                    }
                )
    return {
        "schema_version": "adaptive_solver_v07_p0_bench_1.0.0",
        "scope": "H1 development only; no H2 holdout access",
        "manifest_dirs": [str(m) for m in manifest_dirs],
        "methods": list(methods),
        "repeats": int(repeats),
        "warmup": int(warmup),
        "order_seed": int(order_seed),
        "settings": settings.to_dict(),
        "raw_trials": raw_trials,
    }


def _case_medians(raw: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for t in raw:
        key = f"{t['method']}::{t['case_id']}"
        d = out.setdefault(key, {"vals": [], "fails": 0, "n": 0})
        d["vals"].append(float(t["scored_solver_wall_ms"]))
        d["fails"] += 0 if t["passed_checker"] else 1
        d["n"] += 1
    return {
        k: {
            "median_ms": float(np.median(v["vals"])),
            "failures": int(v["fails"]),
            "trials": int(v["n"]),
        }
        for k, v in out.items()
    }


def score(artifact: Dict[str, Any], baseline: str = BASELINE_METHOD) -> Dict[str, Any]:
    """Score a bench/screen artifact against the frozen v0.5 baseline (dev-only metrics)."""
    raw = artifact["raw_trials"]
    med = _case_medians(raw)
    methods = list(artifact["methods"])
    cases = sorted({t["case_id"] for t in raw})
    dofs = {t["case_id"]: int(t["n_free_dofs"]) for t in raw}
    report: Dict[str, Any] = {"baseline": baseline, "cases": cases, "per_method": {}}
    base = {c: med.get(f"{baseline}::{c}", {}).get("median_ms") for c in cases}
    for m in methods:
        ratios = {}
        for c in cases:
            mv = med.get(f"{m}::{c}", {}).get("median_ms")
            if mv is None or not base.get(c):
                continue
            ratios[c] = mv / base[c]
        large = [r for c, r in ratios.items() if dofs[c] >= 9000]
        small_med = [r for c, r in ratios.items() if dofs[c] < 9000]
        xlarge = [r for c, r in ratios.items() if dofs[c] >= 24000]
        fails = sum(med.get(f"{m}::{c}", {}).get("failures", 0) for c in cases)
        routes = [
            {"case": t["case_id"], "route": t.get("route"), "reason": t.get("route_reason"),
             "selector_ms": t.get("selector_ms"), "runtime_fallback": t.get("runtime_fallback")}
            for t in raw
            if t["method"] == m and t.get("route")
        ]
        sel = [float(t.get("selector_ms") or 0.0) for t in raw if t["method"] == m]
        report["per_method"][m] = {
            "per_case_ratio_vs_baseline": ratios,
            "median_reduction_large_ge9k": (1.0 - float(np.median(large))) if large else None,
            "median_reduction_all": (1.0 - float(np.median(list(ratios.values())))) if ratios else None,
            "median_overhead_small_medium_lt9k": (float(np.median(small_med)) - 1.0) if small_med else None,
            "max_overhead_small_medium_lt9k": (max(small_med) - 1.0) if small_med else None,
            "median_overhead_ge24k_vs_v05": (float(np.median(xlarge)) - 1.0) if xlarge else None,
            "p95_ratio": float(np.percentile(list(ratios.values()), 95.0)) if ratios else None,
            "failures": int(fails),
            "route_decisions": routes,
            "selector_ms_max": max(sel) if sel else None,
            "selector_ms_median": float(np.median(sel)) if sel else None,
        }
    return report


def _write(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v0.7 P0 experiment harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lock = sub.add_parser("verify-lock")
    p_lock.add_argument("--out", default="")

    p_screen = sub.add_parser("screen")
    p_screen.add_argument("--methods", default=",".join(V07_METHOD_SPECS.keys()))
    p_screen.add_argument("--cases", default=",".join(SCREEN_CASES))
    p_screen.add_argument("--out", required=True)

    p_bench = sub.add_parser("bench")
    p_bench.add_argument("--manifest-dirs", default=f"{V05_DEV_DIR},{V06_DEV_DIR}")
    p_bench.add_argument("--methods", default=",".join(V07_METHOD_SPECS.keys()))
    p_bench.add_argument("--cases", default="")
    p_bench.add_argument("--repeats", type=int, default=3)
    p_bench.add_argument("--warmup", type=int, default=1)
    p_bench.add_argument("--order-seed", type=int, default=510701)
    p_bench.add_argument("--out", required=True)

    p_score = sub.add_parser("score")
    p_score.add_argument("--inp", required=True)
    p_score.add_argument("--out", required=True)
    p_score.add_argument("--baseline", default=BASELINE_METHOD)

    args = ap.parse_args(argv)
    repo_root = Path(".")

    if args.cmd == "verify-lock":
        res = verify_lock(repo_root)
        if args.out:
            _write(Path(args.out), res)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.cmd in ("screen", "bench"):
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
        if args.cmd == "screen":
            case_ids = [c.strip() for c in args.cases.split(",") if c.strip()]
            art = run_paired(
                [V05_DEV_DIR, V06_DEV_DIR],
                methods=methods,
                case_ids=case_ids,
                repeats=1,
                warmup=0,
                repo_root=repo_root,
            )
        else:
            dirs = [Path(d.strip()) for d in args.manifest_dirs.split(",") if d.strip()]
            case_ids = [c.strip() for c in args.cases.split(",") if c.strip()] or None
            art = run_paired(
                dirs,
                methods=methods,
                case_ids=case_ids,
                repeats=int(args.repeats),
                warmup=int(args.warmup),
                order_seed=int(args.order_seed),
                repo_root=repo_root,
            )
        art["lock_audit"] = verify_lock(repo_root)
        art["score"] = score(art)
        _write(Path(args.out), art)
        print(json.dumps(art["score"], indent=2))
        return 0

    if args.cmd == "score":
        art = json.loads(Path(args.inp).read_text())
        rep = score(art, baseline=args.baseline)
        _write(Path(args.out), rep)
        print(json.dumps(rep, indent=2))
        return 0

    raise ValueError(f"Unhandled command {args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
