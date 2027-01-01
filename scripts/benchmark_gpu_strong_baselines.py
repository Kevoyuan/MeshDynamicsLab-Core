"""Phase 2 paired strong-baseline benchmark runner (cross-platform cold subprocesses).

Compares on identical SHA-256-verified fresh synthetic geometries, canonical SolverSettings,
and hardware/device with clear separated timing boundaries:
  1. classical_newton_csc_colamd_quad  (CPU classical consistent-tangent Newton + COLAMD LU)
  2. v06_external_pyamg_sa_gmres       (CPU tuned PyAMG smoothed aggregation + splu coarse + GMRES)
  3. core_cpu_v08_p1_injected          (MeshDynamicsLab Core CPU adaptive solver, backend='cpu')
  4. core_gpu_spectral_resident        (MeshDynamicsLab Core GPU FP64 backend, backend='cuda')
  5. petsc_hypre                       (optional; recorded as NOT_RUN unless petsc4py is actually run)

Timing boundaries:
  - solver_ms: inside isolated cold worker around the solver call only (for GPU this honestly
    includes lazy CuPy import, CUDA init, topology upload, kernels, copies, and cleanup).
  - outer_ms: full isolated cold subprocess wall time.
  - verify_ms: independent fresh-NumPy check in parent process (excluded from solver_ms).

All failed, timed-out, or incomplete runs remain explicitly recorded in trials.json and summary.json.
This is a synthetic engineering benchmark, not a commercial FEM certification.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from threadpoolctl import threadpool_limits

from meshdynamics.engineering.api import solve_problem
from meshdynamics.engineering.gpu_backend import probe_cuda_availability
from meshdynamics.engineering.watchdog import peak_rss_mib
from meshdynamics.general_mesh_research.baselines import solve_classical_newton_csc_colamd_quad
from meshdynamics.general_mesh_research.checker import (
    check_general_solution_independently,
    compute_independent_energies_general,
)
from meshdynamics.general_mesh_research.contract import (
    ExplicitMeshProblem,
    MeshContractError,
    SolverOutput,
    SolverSettings,
    machine_metadata,
    sha256_file,
    validate_explicit_mesh_problem,
)
from meshdynamics.general_mesh_research.geometry import (
    build_stepped_offset_coupon,
    build_tapered_coupon,
    build_unstructured_delaunay_specimen,
    build_warped_jittered_coupon,
)
from meshdynamics.multilevel_research.amg_baseline import solve_pyamg_newton_baseline

NEWTON = "classical_newton_csc_colamd_quad"
PYAMG = "v06_external_pyamg_sa_gmres"
CORE_CPU = "core_cpu_v08_p1_injected"
CORE_GPU = "core_gpu_spectral_resident"
PETSC_HYPRE = "petsc_hypre"

ACTIVE_METHODS: Tuple[str, ...] = (NEWTON, PYAMG, CORE_CPU, CORE_GPU)
REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_BASE = 2027050100  # Distinct from published multimesh (2027010200) and Phase 1 tests.

BUILDERS = {
    "tapered": build_tapered_coupon,
    "stepped": build_stepped_offset_coupon,
    "warped": build_warped_jittered_coupon,
    "delaunay": build_unstructured_delaunay_specimen,
}


def bounded_case_specs(profile: str = "bounded") -> List[Dict[str, Any]]:
    """Deterministic fresh synthetic benchmark cases (distinct seeds from all prior suites)."""
    if profile not in ("smoke", "bounded"):
        raise ValueError(f"Unknown profile: {profile!r}")
    if profile == "smoke":
        raw = [
            ("tapered-smoke", "tapered", "small", dict(mesh_dims=(10, 4, 4), axial_grading=1.12, waist_bulge=0.03)),
            ("delaunay-smoke", "delaunay", "small", dict(h_target_m=0.068, lloyd_iters=5)),
        ]
    else:
        raw = [
            ("tapered-med", "tapered", "medium", dict(mesh_dims=(20, 6, 6), axial_grading=1.14, waist_bulge=0.035)),
            ("stepped-med", "stepped", "medium", dict(mesh_dims=(20, 7, 7))),
            ("delaunay-med", "delaunay", "medium", dict(h_target_m=0.045, lloyd_iters=6)),
            ("tapered-28k", "tapered", "large_28k", dict(mesh_dims=(60, 12, 11), axial_grading=1.12, waist_bulge=0.025)),
            ("warped-26k", "warped", "large_26k", dict(mesh_dims=(56, 12, 11), jitter_fraction=0.07, camber_z_m=0.028, twist_deg=14.0)),
        ]

    specs: List[Dict[str, Any]] = []
    for idx, (name, family, tier, extra_kw) in enumerate(raw):
        seed = SEED_BASE + idx * 17
        rng = np.random.default_rng(seed)
        kwargs: Dict[str, Any] = {
            "length_m": float(rng.uniform(0.97, 1.05)),
            "youngs_modulus_pa": float(rng.uniform(205000.0, 235000.0)),
            "poissons_ratio": float(rng.uniform(0.285, 0.315)),
            "peak_force_n": float(rng.uniform(42.0, 52.0)),
            "force_direction": (0.04, 0.08, -1.0),
            "euler_deg": tuple(float(a) for a in rng.uniform(-20.0, 20.0, 3)),
            "translation_m": tuple(float(a) for a in rng.uniform(-0.12, 0.12, 3)),
            "permute_seed": seed,
            **extra_kw,
        }
        if family == "delaunay":
            kwargs["seed"] = seed
        if family == "warped":
            kwargs["jitter_seed"] = seed
        specs.append({
            "case": name,
            "family": family,
            "tier": tier,
            "seed": seed,
            "parameters": kwargs,
        })
    return specs


def json_clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_clean(v) for v in value]
    if isinstance(value, np.generic):
        return json_clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_clean(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def check_optional_baselines() -> Dict[str, Dict[str, Any]]:
    """Inspect real availability of optional external baselines (no fabricated status)."""
    out: Dict[str, Dict[str, Any]] = {}
    if importlib.util.find_spec("pyamg") is not None:
        import pyamg

        out[PYAMG] = {"available": True, "version": getattr(pyamg, "__version__", "unknown")}
    else:
        out[PYAMG] = {"available": False, "status": "NOT_RUN", "reason": "pyamg_not_installed"}

    if importlib.util.find_spec("petsc4py") is not None:
        try:
            import petsc4py  # type: ignore[import-not-found]

            out[PETSC_HYPRE] = {
                "available": True,
                "status": "NOT_RUN",
                "version": getattr(petsc4py, "__version__", "unknown"),
                "reason": "petsc_hypre_driver_not_configured",
            }
        except Exception as exc:
            out[PETSC_HYPRE] = {
                "available": False,
                "status": "NOT_RUN",
                "reason": f"petsc4py_import_failed:{type(exc).__name__}:{exc}",
            }
    else:
        out[PETSC_HYPRE] = {
            "available": False,
            "status": "NOT_RUN",
            "reason": "petsc4py_not_installed",
        }
    return out


def _run_worker_in_process(method: str, problem_path: Path, out_npz: Path, settings: SolverSettings) -> int:
    """Isolated child worker entry: loads problem, runs one solver, saves raw output + timings."""
    problem = ExplicitMeshProblem.load_npz(problem_path)
    with threadpool_limits(limits=settings.num_threads):
        t0 = time.perf_counter()
        if method == NEWTON:
            output = solve_classical_newton_csc_colamd_quad(problem, settings)
        elif method == PYAMG:
            output = solve_pyamg_newton_baseline(problem, settings)
        elif method == CORE_CPU:
            output = solve_problem(problem, settings, method="adaptive_p1_injected", backend="cpu")
        elif method == CORE_GPU:
            output = solve_problem(problem, settings, method="adaptive_p1_injected", backend="cuda")
        else:
            raise ValueError(f"Unknown method: {method}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # For solve_problem, exclude geometry_preflight_ms from solver-only timing so all four
    # methods share the exact same solver-only boundary (geometry was validated at generation).
    preflight_ms = float((output.extra_meta or {}).get("geometry_preflight_ms") or 0.0)
    solver_only_ms = float(output.total_wall_ms) if output.total_wall_ms > 0.0 else max(0.0, elapsed_ms - preflight_ms)

    meta = {
        "method": str(output.method),
        "reported_converged": bool(output.reported_converged),
        "timed_out": bool(output.timed_out),
        "memory_exceeded": bool(output.memory_exceeded),
        "failure_reason": output.failure_reason,
        "total_iters": int(output.total_iters),
        "total_cutbacks": int(output.total_cutbacks),
        "total_substeps": int(output.total_substeps),
        "total_ls_evals": int(output.total_ls_evals),
        "rejected_initial_guesses": int(output.rejected_initial_guesses),
        "setup_ms": float(output.setup_ms),
        "assembly_ms": float(output.assembly_ms),
        "linear_solve_ms": float(output.linear_solve_ms),
        "residual_ls_ms": float(output.residual_ls_ms),
        "solver_wall_ms": solver_only_ms,
        "worker_call_wall_ms": float(elapsed_ms),
        "preflight_ms": preflight_ms,
        "peak_rss_mib": peak_rss_mib(),
        "step_iters": output.step_iters,
        "extra_meta": json_clean(output.extra_meta or {}),
    }
    np.savez_compressed(
        out_npz,
        u_m=output.u_m if output.u_m is not None else np.empty((0,), dtype=np.float64),
        reaction_forces_n=(
            output.reaction_forces_n if output.reaction_forces_n is not None else np.empty((0,), dtype=np.float64)
        ),
        meta_json=np.asarray(json.dumps(json_clean(meta), allow_nan=False)),
    )
    return 0


def invoke_cold_worker(
    method: str,
    problem_path: Path,
    settings: SolverSettings,
    *,
    hard_grace_s: float = 15.0,
) -> Dict[str, Any]:
    """Launch one fresh cold Python subprocess with pinned thread env and hard wall deadline."""
    with tempfile.TemporaryDirectory(prefix="mdl-p2-") as tmp:
        tdir = Path(tmp)
        out_npz = tdir / "worker_out.npz"
        env = dict(os.environ)
        nt = str(int(settings.num_threads))
        env["OMP_NUM_THREADS"] = nt
        env["OPENBLAS_NUM_THREADS"] = nt
        env["VECLIB_MAXIMUM_THREADS"] = nt
        env["MKL_NUM_THREADS"] = nt
        env["NUMEXPR_NUM_THREADS"] = nt
        # Preserve existing PYTHONPATH (e.g. scratch testdeps for pyamg) while ensuring repo src is first.
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(REPO_ROOT / "src"), env.get("PYTHONPATH")))
        )
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--worker-method", method,
            "--worker-problem", str(problem_path.resolve()),
            "--worker-out", str(out_npz),
            "--timeout-s", str(settings.timeout_s),
            "--threads", str(settings.num_threads),
        ]
        t_outer = time.perf_counter()
        timed_out = False
        stderr_tail = ""
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=float(settings.timeout_s) + float(hard_grace_s),
                check=False,
            )
            rc = int(proc.returncode)
            stderr_tail = (proc.stderr or "")[-1200:]
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -9
            raw_err = exc.stderr
            stderr_tail = (
                raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else str(raw_err or "")
            )[-1200:]
        outer_ms = (time.perf_counter() - t_outer) * 1000.0

        if timed_out:
            return {
                "timed_out": True,
                "returncode": rc,
                "outer_ms": outer_ms,
                "stderr_tail": stderr_tail,
                "output": SolverOutput(
                    method=method,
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
                    total_wall_ms=outer_ms,
                    failure_reason=f"hard_subprocess_timeout_after_{settings.timeout_s}s",
                    timed_out=True,
                ),
                "meta": {},
            }

        if rc != 0 or not out_npz.exists():
            return {
                "timed_out": False,
                "returncode": rc,
                "outer_ms": outer_ms,
                "stderr_tail": stderr_tail,
                "output": SolverOutput(
                    method=method,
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
                    total_wall_ms=outer_ms,
                    failure_reason=f"worker_exit_code:{rc}",
                ),
                "meta": {},
            }

        with np.load(out_npz, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
            u_raw = z["u_m"].astype(np.float64, copy=True)
            r_raw = z["reaction_forces_n"].astype(np.float64, copy=True)

        solver_ms = float(meta["solver_wall_ms"])
        post_timeout = solver_ms > float(settings.timeout_s) * 1000.0
        output = SolverOutput(
            method=str(meta["method"]),
            reported_converged=bool(meta["reported_converged"]) and not post_timeout,
            u_m=u_raw if u_raw.size > 0 else None,
            reaction_forces_n=r_raw if r_raw.size > 0 else None,
            total_iters=int(meta["total_iters"]),
            total_cutbacks=int(meta["total_cutbacks"]),
            total_substeps=int(meta["total_substeps"]),
            total_ls_evals=int(meta["total_ls_evals"]),
            rejected_initial_guesses=int(meta["rejected_initial_guesses"]),
            setup_ms=float(meta["setup_ms"]),
            assembly_ms=float(meta["assembly_ms"]),
            linear_solve_ms=float(meta["linear_solve_ms"]),
            residual_ls_ms=float(meta["residual_ls_ms"]),
            total_wall_ms=solver_ms,
            failure_reason=(
                f"solver_exceeded_timeout:{solver_ms:.1f}ms"
                if post_timeout
                else meta.get("failure_reason")
            ),
            timed_out=bool(meta.get("timed_out", False)) or post_timeout,
            memory_exceeded=bool(meta.get("memory_exceeded", False)),
            step_iters=meta.get("step_iters"),
            extra_meta=meta.get("extra_meta") or {},
        )
        return {
            "timed_out": output.timed_out,
            "returncode": rc,
            "outer_ms": outer_ms,
            "stderr_tail": stderr_tail,
            "output": output,
            "meta": meta,
        }


def summarize_results(
    cases: Sequence[Dict[str, Any]],
    rows: Sequence[Dict[str, Any]],
    repeats: int,
    methods: Sequence[str] = ACTIVE_METHODS,
    optional_status: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Aggregate paired verified trials without hiding failures or fabricating speedups."""
    summary: List[Dict[str, Any]] = []
    for case in cases:
        out: Dict[str, Any] = {k: case[k] for k in ("case", "family", "tier", "status")}
        out["dof"] = case.get("dof")
        out["nodes"] = case.get("nodes")
        out["tets"] = case.get("tets")
        out["methods"] = {}
        for m in methods:
            rr = [r for r in rows if r["case"] == case["case"] and r["method"] == m]
            valid = [
                r
                for r in rr
                if r.get("status") == "passed"
                and r.get("check", {}).get("passed") is True
                and r.get("reference_check", {}).get("passed") is True
                and isinstance(r.get("solver_ms"), (int, float))
                and math.isfinite(float(r["solver_ms"]))
                and float(r["solver_ms"]) > 0.0
            ]
            complete = (
                len(rr) == len(valid) == repeats
                and sorted(int(r["repeat"]) for r in valid) == list(range(repeats))
            )
            stats: Dict[str, Any] = {
                "passed": len(valid),
                "expected": repeats,
                "attempted": len(rr),
                "complete": complete,
                "timed_out_count": sum(1 for r in rr if r.get("timed_out")),
            }
            if complete:
                vals = [float(r["solver_ms"]) for r in valid]
                stats.update(
                    median_solver_ms=statistics.median(vals),
                    min_solver_ms=min(vals),
                    max_solver_ms=max(vals),
                    median_outer_ms=statistics.median(float(r["outer_ms"]) for r in valid),
                    median_verify_ms=statistics.median(float(r["verify_ms"]) for r in valid),
                    max_disp_rel_vs_ref=max(
                        float(r["reference_check"]["max_disp_rel_vs_ref"])
                        for r in valid
                        if r["reference_check"].get("max_disp_rel_vs_ref") is not None
                    ),
                )
            elif rr:
                stats["failures"] = [r.get("failure") for r in rr if r.get("status") != "passed"]
            out["methods"][m] = stats

        if optional_status and PETSC_HYPRE in optional_status:
            out["methods"][PETSC_HYPRE] = dict(optional_status[PETSC_HYPRE])

        mm = out["methods"]
        out["all_active_methods_complete"] = (
            case["status"] == "generated" and all(mm[m]["complete"] for m in methods)
        )
        # Compute paired speedup ratios ONLY when both methods completed all repeats and passed checks.
        if case["status"] == "generated" and CORE_GPU in mm and mm[CORE_GPU]["complete"]:
            gpu_med = float(mm[CORE_GPU]["median_solver_ms"])
            for base_m, key in (
                (NEWTON, "gpu_speedup_vs_newton"),
                (PYAMG, "gpu_speedup_vs_pyamg"),
                (CORE_CPU, "gpu_speedup_vs_core_cpu"),
            ):
                if base_m in mm and mm[base_m]["complete"]:
                    out[key] = float(mm[base_m]["median_solver_ms"]) / gpu_med
        if case["status"] == "generated" and CORE_CPU in mm and mm[CORE_CPU]["complete"]:
            cpu_med = float(mm[CORE_CPU]["median_solver_ms"])
            for base_m, key in (
                (NEWTON, "core_cpu_speedup_vs_newton"),
                (PYAMG, "core_cpu_speedup_vs_pyamg"),
            ):
                if base_m in mm and mm[base_m]["complete"]:
                    out[key] = float(mm[base_m]["median_solver_ms"]) / cpu_med
        summary.append(out)
    return summary


def generate_cases(root: Path, profile: str, num_threads: int) -> List[Dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir()
    cases: List[Dict[str, Any]] = []
    with threadpool_limits(limits=num_threads):
        for spec in bounded_case_specs(profile):
            entry = dict(spec)
            try:
                prob, _meta = BUILDERS[entry["family"]](**entry["parameters"])
                q_report = validate_explicit_mesh_problem(
                    prob, check_geometric_intersections=True, geometry_broadphase="sphere_batched"
                )
                path = root / "inputs" / f"{entry['case']}.npz"
                digest = prob.save_npz(path)
                entry.update(
                    status="generated",
                    dof=int(3 * np.count_nonzero(~prob.clamped_nodes)),
                    nodes=int(prob.coordinates_m.shape[0]),
                    tets=int(prob.tetra_cells.shape[0]),
                    states=int(len(prob.load_schedule)),
                    input=str(path.relative_to(root)),
                    sha256=digest,
                    quality=q_report.to_dict(),
                )
            except (MeshContractError, ValueError) as exc:
                entry.update(status="generator_rejected", reason=str(exc))
            cases.append(entry)
            print("GEN", entry["case"], entry["status"], entry.get("dof"), entry.get("reason", ""), flush=True)
            write_json(root / "cases-generation.json", cases)
    return cases


def run_benchmark(
    root: Path,
    *,
    repeats: int = 2,
    timeout_s: float = 120.0,
    profile: str = "bounded",
    include_methods: Optional[Sequence[str]] = None,
) -> int:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    settings = dataclasses.replace(
        SolverSettings(),
        timeout_s=float(timeout_s),
        timeout_penalty_s=float(max(timeout_s, 120.0)),
    )
    opt = check_optional_baselines()
    cuda_probe = probe_cuda_availability()

    methods = list(ACTIVE_METHODS if include_methods is None else include_methods)
    if PYAMG in methods and not opt[PYAMG]["available"]:
        raise RuntimeError("PyAMG is not available in this Python environment.")
    if CORE_GPU in methods and not cuda_probe.available:
        raise RuntimeError(f"CUDA is not available in this Python environment: {cuda_probe.reason}")

    cases = generate_cases(root, profile, settings.num_threads)
    manifest = {
        "schema": "meshdynamics.phase2.strong_baselines.v1",
        "scope": "Bounded fresh-mesh paired baseline benchmark (synthetic neo-Hookean coupons; not a commercial FEM benchmark or industrial certification).",
        "profile": profile,
        "repeats": int(repeats),
        "methods": methods,
        "optional_baselines": opt,
        "cuda_probe": cuda_probe.to_dict(),
        "settings": settings.to_dict(),
        "machine": machine_metadata(settings.num_threads),
        "timing_boundaries": {
            "solver_ms": "Cold-subprocess solver entry call only (excludes disk load, geometry preflight, independent checker, and export; GPU honestly includes lazy CuPy import, CUDA init, topology upload, kernels, copies, and cleanup).",
            "outer_ms": "Complete cold subprocess wall time.",
            "verify_ms": "Parent-process independent fresh-NumPy checker (excluded from solver_ms).",
        },
        "ordering": "cyclic method order by repeat",
        "cases": cases,
    }
    write_json(root / "manifest.json", manifest)
    (root / "manifest.sha256").write_text(sha256_file(root / "manifest.json") + "\n", encoding="utf-8")

    rows: List[Dict[str, Any]] = []
    for case in cases:
        if case["status"] != "generated":
            continue
        prob_path = root / case["input"]
        prob = ExplicitMeshProblem.load_npz(prob_path)

        # Store first verified reference (prefer classical Newton; fall back to Core CPU only if
        # classical Newton fails/times out, explicitly recording reference_method).
        ref_bundle: Optional[Dict[str, Any]] = None
        case_rows: List[Dict[str, Any]] = []

        for rep in range(repeats):
            order = methods[rep % len(methods) :] + methods[: rep % len(methods)]
            for m in order:
                if sha256_file(prob_path) != case["sha256"]:
                    raise ValueError(f"input digest changed mid-run: {case['case']}")
                inv = invoke_cold_worker(m, prob_path, settings)
                o: SolverOutput = inv["output"]
                t_ver = time.perf_counter()
                with threadpool_limits(limits=settings.num_threads):
                    chk = check_general_solution_independently(prob, settings, o)
                verify_ms = (time.perf_counter() - t_ver) * 1000.0

                if chk.passed and o.u_m is not None and o.reaction_forces_n is not None:
                    if ref_bundle is None or (m == NEWTON and ref_bundle["method"] != NEWTON):
                        es, et = compute_independent_energies_general(prob, o.u_m)
                        ref_bundle = {
                            "method": m,
                            "u_m": o.u_m.copy(),
                            "reaction_forces_n": o.reaction_forces_n.copy(),
                            "strain_energies_j": es,
                            "total_energies_j": et,
                        }

                extra = o.extra_meta or {}
                row: Dict[str, Any] = {
                    "case": case["case"],
                    "method": m,
                    "repeat": rep,
                    "input_sha256": case["sha256"],
                    "solver_ms": o.total_wall_ms,
                    "outer_ms": inv["outer_ms"],
                    "verify_ms": verify_ms,
                    "peak_rss_mib": inv["meta"].get("peak_rss_mib"),
                    "stages_ms": {
                        "setup": o.setup_ms,
                        "assembly": o.assembly_ms,
                        "linear_solve": o.linear_solve_ms,
                        "residual_ls": o.residual_ls_ms,
                    },
                    "newton_iters": o.total_iters,
                    "cutbacks": o.total_cutbacks,
                    "line_search_evals": o.total_ls_evals,
                    "timed_out": o.timed_out,
                    "memory_exceeded": o.memory_exceeded,
                    "active_backend": extra.get("active_backend", "cpu"),
                    "gpu_telemetry": extra.get("gpu_telemetry"),
                    "check": chk.to_dict(),
                    "failure": o.failure_reason,
                    "returncode": inv["returncode"],
                    "_output_ref": o if chk.passed else None,
                }
                case_rows.append(row)
                print(
                    "RUN",
                    case["case"],
                    f"rep={rep}",
                    m,
                    "check=" + ("PASS" if chk.passed else "FAIL"),
                    f"solver_ms={o.total_wall_ms:.1f}",
                    f"outer_ms={inv['outer_ms']:.1f}",
                    o.failure_reason or "",
                    flush=True,
                )

        # Backfill reference_check consistently against the best verified reference for this case.
        for row in case_rows:
            o_ok = row.pop("_output_ref")
            if ref_bundle is not None and o_ok is not None:
                with threadpool_limits(limits=settings.num_threads):
                    ref_chk = check_general_solution_independently(
                        prob,
                        settings,
                        o_ok,
                        ref_u_m=ref_bundle["u_m"],
                        ref_reactions_n=ref_bundle["reaction_forces_n"],
                        ref_strain_energies_j=ref_bundle["strain_energies_j"],
                        ref_total_energies_j=ref_bundle["total_energies_j"],
                        require_full_reference=True,
                    )
                row["reference_method"] = ref_bundle["method"]
                row["reference_check"] = ref_chk.to_dict()
                row["status"] = "passed" if (row["check"]["passed"] and ref_chk.passed) else "failed"
            else:
                row["reference_method"] = None if ref_bundle is None else ref_bundle["method"]
                row["reference_check"] = {"passed": False, "reason": "solver_or_reference_failed"}
                row["status"] = "failed"
            rows.append(row)

        write_json(root / "trials.json", rows)
        write_json(root / "summary.json", summarize_results(cases, rows, repeats, methods, opt))

    report = summarize_results(cases, rows, repeats, methods, opt)
    write_json(root / "summary.json", report)
    return 0 if all(c["all_active_methods_complete"] for c in report) else 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--worker-method", type=str, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-problem", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, default=None, help="Output directory (must not exist).")
    ap.add_argument("--repeats", type=int, default=2, help="Paired interleaved repeats per method.")
    ap.add_argument("--timeout-s", type=float, default=120.0, help="Per-solve timeout budget in seconds.")
    ap.add_argument("--threads", type=int, default=2, help="CPU BLAS/OpenMP thread cap.")
    ap.add_argument("--profile", choices=("smoke", "bounded"), default="bounded")
    args = ap.parse_args(argv)

    if args.worker:
        cfg = dataclasses.replace(
            SolverSettings(),
            timeout_s=float(args.timeout_s),
            timeout_penalty_s=float(max(args.timeout_s, 120.0)),
            num_threads=int(args.threads),
        )
        return _run_worker_in_process(args.worker_method, args.worker_problem, args.worker_out, cfg)

    if args.out is None:
        ap.error("--out is required")
    return run_benchmark(args.out.resolve(), repeats=args.repeats, timeout_s=args.timeout_s, profile=args.profile)


if __name__ == "__main__":
    raise SystemExit(main())
