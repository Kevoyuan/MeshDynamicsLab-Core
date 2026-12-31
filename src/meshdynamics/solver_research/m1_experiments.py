"""Reproducible M1 paired experiment & ablation driver (uses locked runner.py)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

from .baselines import solve_newton_secant_gmres_ilu, solve_newton_secant_splu
from .candidate_lab import VariantConfig, make_variant_fn
from .runner import run_paired_benchmark
from .schema import sha256_json

MANIFEST_DIR = Path("artifacts/solver_research_v04/dev")
OUT_DIR = Path("artifacts/solver_research_v04/research")


def build_batch_a_configs() -> List[VariantConfig]:
    """Chronological progression + exact ablation on small_1.3k + medium_3.1k."""
    return [
        VariantConfig(
            name="e1_fast_csc_full",
            description="C1a: node-level fixed CSC pattern + batched matmul (16 blocks, COLAMD)",
            fast_asm=True, upper_tri_asm=False, fast_res=True, skip_redundant_fe=False,
        ),
        VariantConfig(
            name="e2_fast_csc_utri",
            description="C1b: upper-triangular 10-block symmetric CSC + skip redundant f_int/E",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
        ),
        VariantConfig(
            name="e3_utri_mmd",
            description="C1c: e2 + symmetric fill-reducing ordering MMD_AT_PLUS_A",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            permc_spec="MMD_AT_PLUS_A",
        ),
        VariantConfig(
            name="e4_utri_modified",
            description="C2: e2 + adaptive modified Newton reusing cached splu LU (within increment)",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            reuse_mode="modified", max_reuse=6, rho_reuse=0.40,
        ),
        VariantConfig(
            name="e5_utri_lbfgs",
            description="C3a: e2 + inverse L-BFGS on reused splu LU (within increment, secant)",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            reuse_mode="lbfgs", max_reuse=8, rho_reuse=0.55, lbfgs_m=8,
        ),
        VariantConfig(
            name="e6_utri_lbfgs_xi_sec",
            description="C3b: e5 + cross-increment LU reuse (secant predictor)",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            reuse_mode="lbfgs", max_reuse=8, rho_reuse=0.55, lbfgs_m=8, cross_inc_reuse=True,
        ),
        VariantConfig(
            name="e7_utri_lbfgs_xi_q",
            description="C3+C5: e6 + 3-point Lagrange quadratic predictor (COLAMD)",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            reuse_mode="lbfgs", max_reuse=8, rho_reuse=0.55, lbfgs_m=8, cross_inc_reuse=True,
            predictor="quadratic",
        ),
        VariantConfig(
            name="e8_utri_lbfgs_xi_mmd_q",
            description="C1+C3+C5+MMD: e7 + MMD_AT_PLUS_A ordering",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            permc_spec="MMD_AT_PLUS_A",
            reuse_mode="lbfgs", max_reuse=8, rho_reuse=0.55, lbfgs_m=8, cross_inc_reuse=True,
            predictor="quadratic",
        ),
        VariantConfig(
            name="e8b_utri_lbfgs_xi_mmd_q_m10",
            description="C3 ablation: e8 with wider reuse (max_reuse=10, rho=0.60, lbfgs_m=8)",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            permc_spec="MMD_AT_PLUS_A",
            reuse_mode="lbfgs", max_reuse=10, rho_reuse=0.60, lbfgs_m=8, cross_inc_reuse=True,
            predictor="quadratic",
        ),
        VariantConfig(
            name="e9_gmres_ew_mmd_q",
            description="C4: right-precond GMRES + reused spilu(MMD) + Eisenstat-Walker + quad pred",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            linear_solver="gmres_ilu", ilu_drop_tol=1e-3, ilu_fill_factor=10.0,
            ilu_permc_spec="MMD_AT_PLUS_A", ilu_reuse_max=10, ilu_krylov_refresh=90,
            ew_inexact=True, predictor="quadratic",
        ),
    ]


def build_batch_b_configs() -> List[VariantConfig]:
    """Large_10.2k (dev_l00_mod_bend) ablation isolating each C4 mechanism."""
    return [
        VariantConfig(
            name="e2_fast_csc_utri",
            description="C1 only (exact SPLU, COLAMD) on large_10.2k",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
        ),
        VariantConfig(
            name="e8_utri_lbfgs_xi_mmd_q",
            description="C1+C3+C5+MMD (L-BFGS reused SPLU) on large_10.2k",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            permc_spec="MMD_AT_PLUS_A",
            reuse_mode="lbfgs", max_reuse=8, rho_reuse=0.55, lbfgs_m=8, cross_inc_reuse=True,
            predictor="quadratic",
        ),
        VariantConfig(
            name="e9_gmres_ew_mmd_q",
            description="C4 full: GMRES + reused spilu(MMD) + Eisenstat-Walker + quad pred",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            linear_solver="gmres_ilu", ilu_drop_tol=1e-3, ilu_fill_factor=10.0,
            ilu_permc_spec="MMD_AT_PLUS_A", ilu_reuse_max=10, ilu_krylov_refresh=90,
            ew_inexact=True, predictor="quadratic",
        ),
        VariantConfig(
            name="e9_ablate_no_ew",
            description="Ablation: e9 without Eisenstat-Walker (fixed rtol=1e-9)",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            linear_solver="gmres_ilu", ilu_drop_tol=1e-3, ilu_fill_factor=10.0,
            ilu_permc_spec="MMD_AT_PLUS_A", ilu_reuse_max=10, ilu_krylov_refresh=90,
            ew_inexact=False, krylov_rtol_fixed=1e-9, predictor="quadratic",
        ),
        VariantConfig(
            name="e9_ablate_no_ilu_reuse",
            description="Ablation: e9 without ILU reuse (fresh spilu every Newton step)",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            linear_solver="gmres_ilu", ilu_drop_tol=1e-3, ilu_fill_factor=10.0,
            ilu_permc_spec="MMD_AT_PLUS_A", ilu_reuse_max=0, ilu_krylov_refresh=90,
            ew_inexact=True, predictor="quadratic",
        ),
        VariantConfig(
            name="e9_ablate_colamd",
            description="Ablation: e9 with COLAMD instead of MMD_AT_PLUS_A",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            linear_solver="gmres_ilu", ilu_drop_tol=1e-3, ilu_fill_factor=10.0,
            ilu_permc_spec="COLAMD", ilu_reuse_max=10, ilu_krylov_refresh=90,
            ew_inexact=True, predictor="quadratic",
        ),
        VariantConfig(
            name="e9_ablate_secant",
            description="Ablation: e9 with secant instead of quadratic predictor",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            linear_solver="gmres_ilu", ilu_drop_tol=1e-3, ilu_fill_factor=10.0,
            ilu_permc_spec="MMD_AT_PLUS_A", ilu_reuse_max=10, ilu_krylov_refresh=90,
            ew_inexact=True, predictor="secant",
        ),
        VariantConfig(
            name="e9_reject_cg_ilu",
            description="Rejected hypothesis: CG with nonsymmetric spilu preconditioner",
            fast_asm=True, upper_tri_asm=True, fast_res=True, skip_redundant_fe=True,
            linear_solver="cg_ilu", ilu_drop_tol=1e-3, ilu_fill_factor=10.0,
            ilu_permc_spec="COLAMD", ilu_reuse_max=10, ilu_krylov_refresh=90,
            ew_inexact=True, predictor="secant",
        ),
    ]


def _print_summary(title: str, res: Dict) -> None:
    print(f"\n=== {title} | strongest={res['strongest_valid_baseline']} | peak_rss={res['rss_peak_mb']:.1f}MB ===")
    for mn, ms in res["methods"].items():
        sp = ms.get("paired_speedup_vs_strongest", {})
        s_med = sp.get("median_ratio", 0.0) or 0.0
        s_min = sp.get("min_ratio", 0.0) or 0.0
        s_max = sp.get("max_ratio", 0.0) or 0.0
        print(
            f"  {mn:28s}: pass={ms['passed_cases_all_repeats']:2d}/{ms['total_ref_valid_cases']:2d} "
            f"suite={ms['total_suite_median_ms']:8.1f}ms p95={ms['p95_case_wall_ms']:7.1f}ms "
            f"it={ms['mean_iters']:5.1f} | paired={s_med:4.2f}x [{s_min:4.2f}..{s_max:4.2f}]"
        )
        for tn, ts in sorted(ms["by_tier"].items()):
            print(
                f"      {tn:12s}: med={ts['median_wall_ms']:7.1f}ms p95={ts['p95_wall_ms']:7.1f}ms "
                f"it={ts['mean_iters']:5.1f} (setup={ts['mean_setup_ms']:.1f} asm={ts['mean_assembly_ms']:.1f} "
                f"lin={ts['mean_linear_solve_ms']:.1f} ls={ts['mean_residual_ls_ms']:.1f})"
            )


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "batch_a"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if mode == "batch_a":
        cfgs = build_batch_a_configs()
        solvers = {"newton_secant_splu": solve_newton_secant_splu}
        for c in cfgs:
            solvers[c.name] = make_variant_fn(c)
        res = run_paired_benchmark(
            MANIFEST_DIR,
            solvers=solvers,
            repeats=3,
            warmup=1,
            order_seed=409911,
            tier_filter=["small_1.3k", "medium_3.1k"],
            baseline_name_for_speedup="newton_secant_splu",
            classical_baseline_names=["newton_secant_splu"],
        )
        res["variant_configs"] = {c.name: c.to_dict() for c in cfgs}
        res["batch_wall_s"] = time.perf_counter() - t0
        res["configs_sha256"] = sha256_json(res["variant_configs"])
        out_path = OUT_DIR / "batch_a_small_medium.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        _print_summary(f"BATCH A ({res['batch_wall_s']:.1f}s)", res)

    elif mode == "batch_b":
        cfgs = build_batch_b_configs()
        # Exclude cg_ilu from 3-repeat to keep wall budget tight (it runs once separately below)
        main_cfgs = [c for c in cfgs if c.name != "e9_reject_cg_ilu"]
        solvers = {
            "newton_secant_splu": solve_newton_secant_splu,
            "newton_secant_gmres_ilu": solve_newton_secant_gmres_ilu,
        }
        for c in main_cfgs:
            solvers[c.name] = make_variant_fn(c)
        res = run_paired_benchmark(
            MANIFEST_DIR,
            solvers=solvers,
            repeats=2,
            warmup=0,
            order_seed=409922,
            tier_filter=["large_10.2k"],
            baseline_name_for_speedup="newton_secant_gmres_ilu",
            classical_baseline_names=["newton_secant_splu", "newton_secant_gmres_ilu"],
        )
        res["variant_configs"] = {c.name: c.to_dict() for c in main_cfgs}
        res["batch_wall_s"] = time.perf_counter() - t0
        res["configs_sha256"] = sha256_json(res["variant_configs"])
        out_path = OUT_DIR / "batch_b_large_ablation.json"
        out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        _print_summary(f"BATCH B ({res['batch_wall_s']:.1f}s)", res)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
