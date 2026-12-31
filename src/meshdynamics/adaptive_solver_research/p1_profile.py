"""v0.7 N2/P1 stage-2 micro-profile: fused assembly, CSC diagonal gather, fused exact JVP.

Measures setup, apply and memory for the frozen v0.5/v0.6 kernels against the P1 kernels on the
locked H1 development fixtures only (no H2 access). Break-even is the predeclared N0 formula
    k* = (t_asm + t_bj + n_rho * t_spmv - t_mf_set) / (t_mf - t_spmv)
with n_rho = rho_iters_warm of the frozen configuration. Repeat protocol: 2 warmup calls per
kernel, then interleaved frozen/P1 repeats (median of repeats reported, min/max kept).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..general_mesh_research.contract import ExplicitMeshProblem
from ..general_mesh_research.g1_cache import ReorderedMeshCache
from ..multilevel_research import smoothers as S
from ..multilevel_research.mechanisms import DEFAULT_CONFIG
from ..nonlinear_fem import lame_parameters
from .kernels import FusedAssembler, FusedJVP, affine_state, csc_block_jacobi_inv, csc_diag_block_slots

V05_DEV = Path("artifacts/general_mesh_v05/dev")
V06_DEV = Path("artifacts/multilevel_solver_v06/dev_suite")
DEFAULT_CASES = (
    ("artifacts/general_mesh_v05/dev", "v05_dev_l00_stepped_9k"),
    ("artifacts/multilevel_solver_v06/dev_suite", "probe_20k_taper_rot_perm"),
    ("artifacts/multilevel_solver_v06/dev_suite", "probe_50k_taper_rot_perm"),
)
STRETCH = (1.06, 0.97, 0.985)


def _load(manifest_dir: Path, case_id: str) -> ExplicitMeshProblem:
    manifest = json.loads((manifest_dir / "dev_manifest.json").read_text())
    entry = next(e for e in manifest["cases"] if e["case_id"] == case_id)
    return ExplicitMeshProblem.load_npz(manifest_dir / entry["input_npz_relpath"])


def _median(vals: List[float]) -> float:
    return float(np.median(np.asarray(vals, dtype=np.float64)))


def _timed(fn, repeats: int, warmup: int) -> Dict[str, float]:
    for _ in range(int(warmup)):
        fn()
    vals: List[float] = []
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1000.0)
    return {"median_ms": _median(vals), "min_ms": float(min(vals)), "max_ms": float(max(vals))}


def profile_case(
    manifest_dir: Path,
    case_id: str,
    *,
    repeats: int = 7,
    warmup: int = 2,
) -> Dict[str, Any]:
    prob = _load(manifest_dir, case_id)
    mu, lam = lame_parameters(prob.youngs_modulus_pa, prob.poissons_ratio)

    t0 = time.perf_counter()
    cache = ReorderedMeshCache(prob, ordering="rcm", build_csc_scatter=True)
    cache_ms = (time.perf_counter() - t0) * 1000.0

    _e, _f, min_j, ok, st = affine_state(cache, prob.coordinates_m, STRETCH, mu, lam)
    if not ok or st is None:
        raise RuntimeError(f"deformed state failed for {case_id} (min_j={min_j})")

    rng = np.random.default_rng(7)
    v = rng.standard_normal(cache.n_free)
    v /= np.linalg.norm(v)

    # --- setup (one-time per solve) ---
    t0 = time.perf_counter()
    slots = csc_diag_block_slots(cache)
    slots_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    asm_p1 = FusedAssembler(cache)
    asm_setup_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    jvp_p1 = FusedJVP(cache)
    jvp_ctor_ms = (time.perf_counter() - t0) * 1000.0

    # --- apply ---
    k_frozen, _ = cache.assemble_tangent_from_state(st, mu, lam)
    ref_data = np.array(k_frozen.data, copy=True)
    k_p1, _ = asm_p1.assemble(st, mu, lam)
    asm_diff = float(np.linalg.norm(np.asarray(k_p1.data) - ref_data) / max(np.linalg.norm(ref_data), 1e-300))
    cache.k_csc.data = ref_data  # keep a known tangent for the smoother / SpMV timings

    t_asm_frozen = _timed(lambda: cache.assemble_tangent_from_state(st, mu, lam), repeats, warmup)
    cache.k_csc.data = ref_data
    t_asm_p1 = _timed(lambda: asm_p1.assemble(st, mu, lam), repeats, warmup)
    cache.k_csc.data = ref_data

    inv_ref = S.fast_block_jacobi_inv(cache, st, mu, lam)
    inv_p1, ok_b = csc_block_jacobi_inv(cache.k_csc, slots)
    bj_diff = float(np.linalg.norm(inv_p1 - inv_ref) / max(np.linalg.norm(inv_ref), 1e-300))

    t_bj_frozen = _timed(lambda: S.fast_block_jacobi_inv(cache, st, mu, lam), repeats, warmup)
    t_bj_p1 = _timed(lambda: csc_block_jacobi_inv(cache.k_csc, slots), repeats, warmup)

    t_spmv = _timed(lambda: cache.k_csc.dot(v), repeats, warmup)

    def _mf_set_frozen():
        return cache.make_matrix_free_matvec(st, mu, lam)

    def _mf_set_p1():
        return jvp_p1.matvec(st, mu, lam)

    t_mf_set_frozen = _timed(_mf_set_frozen, repeats, warmup)
    t_mf_set_p1 = _timed(_mf_set_p1, repeats, warmup)
    mv_frozen = _mf_set_frozen()
    mv_p1 = _mf_set_p1()
    mv_diff = float(
        np.linalg.norm(mv_p1(v) - mv_frozen(v)) / max(np.linalg.norm(mv_frozen(v)), 1e-300)
    )
    mv_vs_csc = float(
        np.linalg.norm(mv_p1(v) - cache.k_csc.dot(v)) / max(np.linalg.norm(cache.k_csc.dot(v)), 1e-300)
    )
    t_mf_frozen = _timed(lambda: mv_frozen(v), repeats, warmup)
    t_mf_p1 = _timed(lambda: mv_p1(v), repeats, warmup)

    n_rho = float(DEFAULT_CONFIG["rho_iters_warm"])

    def _k_star(t_asm: float, t_bj: float, t_mf_set: float, t_mf: float) -> Optional[float]:
        den = t_mf - t_spmv["median_ms"]
        num = t_asm + t_bj + n_rho * t_spmv["median_ms"] - t_mf_set
        if den <= 0.0:
            return None  # matrix-free never costs more than assembled SpMV
        return float(num / den)

    asm_bj_frozen = t_asm_frozen["median_ms"] + t_bj_frozen["median_ms"]
    asm_bj_p1 = t_asm_p1["median_ms"] + t_bj_p1["median_ms"]
    return {
        "case_id": case_id,
        "manifest_dir": str(manifest_dir),
        "n_free_dofs": int(cache.n_free),
        "n_free_nodes": int(cache.n_free_nodes),
        "n_tets": int(cache.n_tets),
        "csc_nnz": int(cache.csc_nnz),
        "deformed_min_j": float(min_j),
        "setup_ms": {
            "reordered_cache": cache_ms,
            "diag_slots": slots_ms,
            "fused_assembler_ctor": asm_setup_ms,
            "fused_jvp_ctor": jvp_ctor_ms,
            "p1_setup_total": slots_ms + asm_setup_ms + jvp_ctor_ms,
        },
        "apply_ms": {
            "asm_frozen": t_asm_frozen,
            "asm_p1": t_asm_p1,
            "bj_frozen": t_bj_frozen,
            "bj_p1": t_bj_p1,
            "spmv": t_spmv,
            "mf_set_frozen": t_mf_set_frozen,
            "mf_set_p1": t_mf_set_p1,
            "mf_apply_frozen": t_mf_frozen,
            "mf_apply_p1": t_mf_p1,
        },
        "exactness": {
            "asm_rel_diff_vs_frozen": asm_diff,
            "bj_rel_diff_vs_frozen": bj_diff,
            "bj_ok": bool(ok_b),
            "mf_rel_diff_vs_frozen": mv_diff,
            "mf_rel_diff_vs_csc": mv_vs_csc,
        },
        "derived": {
            "asm_plus_bj_frozen_ms": asm_bj_frozen,
            "asm_plus_bj_p1_ms": asm_bj_p1,
            "asm_plus_bj_reduction_pct": 100.0 * (1.0 - asm_bj_p1 / asm_bj_frozen),
            "asm_only_reduction_pct": 100.0
            * (1.0 - t_asm_p1["median_ms"] / t_asm_frozen["median_ms"]),
            "bj_only_reduction_pct": 100.0
            * (1.0 - t_bj_p1["median_ms"] / t_bj_frozen["median_ms"]),
            "k_star_frozen": _k_star(
                t_asm_frozen["median_ms"],
                t_bj_frozen["median_ms"],
                t_mf_set_frozen["median_ms"],
                t_mf_frozen["median_ms"],
            ),
            "k_star_p1": _k_star(
                t_asm_p1["median_ms"],
                t_bj_p1["median_ms"],
                t_mf_set_p1["median_ms"],
                t_mf_p1["median_ms"],
            ),
            "n_rho_used": n_rho,
        },
        "memory": {
            "p1_scratch_bytes": int(
                slots.nbytes
                + asm_p1._blk.nbytes
                + asm_p1._tmp.nbytes
                + jvp_p1._df.nbytes
                + jvp_p1._tmp.nbytes
                + jvp_p1._m.nbytes
            ),
            "process_peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0),
        },
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="v0.7 P1 kernel micro-profile")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cases = [profile_case(Path(d), c, repeats=args.repeats, warmup=args.warmup) for d, c in DEFAULT_CASES]
    payload = {
        "schema_version": "adaptive_solver_v07_p1_microprofile_1.0.0",
        "scope": "H1 development fixtures only; no H2 access; micro-profile of kernels, not a solver run",
        "protocol": {
            "warmup_calls_per_kernel": int(args.warmup),
            "timed_repeats_per_kernel": int(args.repeats),
            "statistic": "median of repeats (min/max retained)",
            "state": f"deterministic affine deformation u=(diag{STRETCH}-I)x, no solver run, no FD",
            "threads": {k: os.environ.get(k, "") for k in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )},
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "cases": cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + chr(10))
    for c in cases:
        d = c["derived"]
        print(
            f"{c['case_id']:34s} n={c['n_free_dofs']:6d} "
            f"asm+bj {d['asm_plus_bj_frozen_ms']:8.2f} -> {d['asm_plus_bj_p1_ms']:8.2f} ms "
            f"({d['asm_plus_bj_reduction_pct']:5.1f}%)  k*_p1={d['k_star_p1']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
