"""`meshdynamics fem` subcommands: example / solve / verify.

Dependency-light (NumPy/SciPy/threadpoolctl only). Every command writes real arrays to disk,
runs the independent fresh-NumPy checker, prints one JSON document, and returns a nonzero exit
code on invalid input, a refused overwrite, a non-converged solve or a failed check.
No command overwrites an existing output file, and no command claims certification.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import time
import json
import os
import tempfile
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..general_mesh_research.contract import (
    ExplicitMeshProblem,
    SolverOutput,
    SolverSettings,
    sha256_file,
)
from .api import (
    BACKEND_CHOICES,
    DEFAULT_BACKEND,
    DEFAULT_GPU_VARIANT,
    DEFAULT_GEOMETRY,
    GEOMETRY_CHOICES,
    geometry_preflight_mode,
    DEFAULT_METHOD,
    GPU_VARIANT_CHOICES,
    PREVIEW_NOTE,
    SOLVER_METHODS,
    SOLUTION_SCHEMA,
    CudaBackendError,
    load_problem,
    settings_with_limits,
    solution_summary,
    solve_problem,
    validate_gpu_variant,
    verify_solution,
    write_solution_npz,
)

EXIT_OK = 0
EXIT_FAILED = 2


def _emit(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str, allow_nan=False))


def _fail(error: str, **extra: Any) -> int:
    payload: Dict[str, Any] = {"status": "error", "error": error, "note": PREVIEW_NOTE}
    payload.update(extra)
    _emit(payload)
    return EXIT_FAILED


def _thread_limits(num_threads: int):
    try:
        from threadpoolctl import threadpool_limits
    except Exception:  # noqa: BLE001 - thread limiting is best effort, never a correctness gate
        return nullcontext()
    return threadpool_limits(limits=int(num_threads))


def _package_version() -> Optional[str]:
    try:
        from .. import __version__

        return str(__version__)
    except Exception:  # noqa: BLE001
        return None


def _refuse_existing(paths: List[Path]) -> Optional[str]:
    for p in paths:
        if p.exists():
            return f"refusing to overwrite existing output: {p}"
    return None


def _cmd_example(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if out.suffix.lower() != ".npz":
        return _fail("example output must end in .npz")
    conflict = _refuse_existing([out])
    if conflict is not None:
        return _fail(conflict)
    from ..general_mesh_research.geometry import build_tapered_coupon

    dims = tuple(int(v) for v in args.mesh_dims)
    if min(dims) < 1:
        return _fail("mesh-dims entries must be >= 1", mesh_dims=list(dims))
    try:
        problem, _meta = build_tapered_coupon(mesh_dims=dims)
    except Exception as exc:  # noqa: BLE001
        return _fail(f"example_build_failed:{type(exc).__name__}:{exc}")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            generated = Path(tmp) / "problem.npz"
            digest = problem.save_npz(generated)
            os.link(generated, out)  # Atomic no-overwrite publication on the same filesystem.
    except Exception as exc:  # noqa: BLE001
        return _fail(f"example_write_failed:{type(exc).__name__}:{exc}")
    n_free = int((~problem.clamped_nodes).sum())
    _emit(
        {
            "status": "ok",
            "note": PREVIEW_NOTE,
            "path": str(out),
            "sha256": digest,
            "n_nodes": int(problem.coordinates_m.shape[0]),
            "n_tets": int(problem.tetra_cells.shape[0]),
            "n_free_dofs": 3 * n_free,
            "n_load_states": int(len(problem.load_schedule)),
        }
    )
    return EXIT_OK


def _read_problem_snapshot(path):
    # Parse and hash the same private snapshot, not multiple opens of the source pathname.
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "problem.npz"
        shutil.copyfile(path, snapshot)
        digest = sha256_file(snapshot)
        problem = load_problem(snapshot)
        if sha256_file(path) != digest:
            raise ValueError("problem_changed_during_read")
        return problem, digest


def _read_bound_solution(path, problem, problem_digest):
    import numpy as np

    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        required = {"schema_version", "binding", "problem_sha256", "u_m",
                    "reaction_forces_n", "load_schedule", "method", "reported_converged",
                    "timed_out", "memory_exceeded", "total_iters"}
        if len(z.files) != len(required) or set(z.files) != required:
            raise ValueError("solution_schema_keys_mismatch")
        def string(key):
            a = z[key]
            if a.ndim != 0 or a.dtype.kind != "U" or not str(a.item()):
                raise ValueError(f"{key}_must_be_scalar_string")
            return str(a.item())
        if string("schema_version") != SOLUTION_SCHEMA or string("binding") != "bound":
            raise ValueError("unsupported_or_unbound_solution_schema")
        if string("problem_sha256") != problem_digest:
            raise ValueError("solution_input_sha256_mismatch")
        expected = (len(problem.load_schedule), problem.coordinates_m.shape[0], 3)
        arrays = {}
        for key in ("u_m", "reaction_forces_n"):
            a = z[key]
            if a.dtype != np.float64 or a.shape != expected or not np.all(np.isfinite(a)):
                raise ValueError(f"invalid_{key}_dtype_shape_or_values")
            arrays[key] = a
        schedule = z["load_schedule"]
        if schedule.dtype != np.float64 or not np.array_equal(schedule, np.asarray(problem.load_schedule)):
            raise ValueError("solution_load_schedule_mismatch")
        for key in ("reported_converged", "timed_out", "memory_exceeded"):
            a = z[key]
            if a.ndim != 0 or a.dtype != np.bool_:
                raise ValueError(f"{key}_must_be_scalar_bool")
            arrays[key] = bool(a.item())
        iters = z["total_iters"]
        if iters.ndim != 0 or iters.dtype != np.int64 or iters.item() < 0:
            raise ValueError("total_iters_must_be_nonnegative_scalar_int64")
        arrays["total_iters"] = int(iters.item())
        arrays["method"] = string("method")
    return arrays, digest


def _cmd_solve(args: argparse.Namespace) -> int:
    from .watchdog import guarded_solve, peak_rss_mib
    if args.hard_timeout_s is not None or args.hard_rss_cap_mib is not None:
        try:
            return guarded_solve(args, _fail, _emit)
        except (OSError, ValueError) as exc:
            return _fail(f"guarded_solve_failed:{exc}")
    out_dir = Path(args.out_dir)
    sol_path = out_dir / "solution.npz"
    json_path = out_dir / "verification.json"
    conflict = _refuse_existing([sol_path, json_path])
    if conflict is not None:
        return _fail(conflict)

    try:
        problem, problem_digest = _read_problem_snapshot(args.problem)
    except Exception as exc:  # noqa: BLE001
        return _fail(f"invalid_problem:{type(exc).__name__}:{exc}", problem=str(args.problem))

    try:
        settings = settings_with_limits(
            timeout_s=args.timeout_s, memory_cap_mb=args.memory_cap_mb, num_threads=args.threads
        )
    except ValueError as exc:
        return _fail(f"invalid_limits:{exc}")

    geometry = getattr(args, "geometry", DEFAULT_GEOMETRY)
    geometry_kw = {} if geometry == DEFAULT_GEOMETRY else {"geometry": geometry}
    backend = getattr(args, "backend", DEFAULT_BACKEND)
    try:
        gpu_variant = validate_gpu_variant(getattr(args, "gpu_variant", DEFAULT_GPU_VARIANT))
    except ValueError as exc:
        return _fail(f"invalid_gpu_variant:{exc}", method=args.method, backend=backend)
    try:
        with _thread_limits(settings.num_threads):
            if backend == DEFAULT_BACKEND and gpu_variant == DEFAULT_GPU_VARIANT:
                output = solve_problem(problem, settings, method=args.method, **geometry_kw)
            elif gpu_variant == DEFAULT_GPU_VARIANT:
                output = solve_problem(problem, settings, method=args.method, backend=backend, **geometry_kw)
            else:
                output = solve_problem(
                    problem, settings, method=args.method, backend=backend, gpu_variant=gpu_variant, **geometry_kw
                )
    except CudaBackendError as exc:
        return _fail(
            f"cuda_backend_error:{type(exc).__name__}:{exc}",
            method=args.method,
            backend=backend,
            gpu_variant=gpu_variant,
        )
    except Exception as exc:  # noqa: BLE001
        return _fail(f"solve_raised:{type(exc).__name__}:{exc}", method=args.method)

    check_start = time.perf_counter()
    check = verify_solution(problem, output, settings, geometry=getattr(args, "geometry", DEFAULT_GEOMETRY))
    check_ms = (time.perf_counter() - check_start) * 1000

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        if sha256_file(args.problem) != problem_digest:
            return _fail("problem_changed_during_solve")
        # Do not publish a native solution artifact when the independent gate fails.
        export_start = time.perf_counter()
        sol_sha = (write_solution_npz(sol_path, problem, output, problem_sha256=problem_digest)
                   if check.passed else None)
        export_ms = (time.perf_counter() - export_start) * 1000
    except Exception as exc:  # noqa: BLE001
        return _fail(f"solution_write_failed:{type(exc).__name__}:{exc}")

    summary = solution_summary(
        problem,
        output,
        check,
        method=args.method,
        problem_path=str(args.problem),
        problem_sha256=problem_digest,
        solution_path=str(sol_path) if sol_sha is not None else None,
        solution_sha256=sol_sha,
        package_version=_package_version(),
    )
    extra_meta = dict(output.extra_meta or {})
    gpu_tel = extra_meta.get("gpu_telemetry") or {}
    summary["backend"]["requested_gpu_variant"] = extra_meta.get(
        "requested_gpu_variant", gpu_tel.get("requested_gpu_variant", gpu_variant)
    )
    summary["backend"]["effective_gpu_variant"] = extra_meta.get(
        "effective_gpu_variant", gpu_tel.get("effective_gpu_variant")
    )
    summary["backend"]["resident_precond_dispatch_reason"] = extra_meta.get(
        "resident_precond_dispatch_reason", gpu_tel.get("resident_precond_dispatch_reason")
    )
    summary["settings"] = settings.to_dict()
    summary["process_peak_rss_mib"] = peak_rss_mib()
    summary["timings_ms"] = {"geometry_preflight": (output.extra_meta or {}).get("geometry_preflight_ms"),
                             "solver": output.total_wall_ms, "independent_verify": check_ms,
                             "solution_export": export_ms}
    try:
        with json_path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(summary, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n")
    except Exception as exc:  # noqa: BLE001
        return _fail(f"summary_write_failed:{type(exc).__name__}:{exc}")

    _emit(summary)
    return EXIT_OK if summary["status"] == "passed" else EXIT_FAILED



def _output_from_bound_values(values):
    return SolverOutput(
        **values,
        total_cutbacks=0, total_substeps=0, total_ls_evals=0,
        rejected_initial_guesses=0, setup_ms=0.0, assembly_ms=0.0,
        linear_solve_ms=0.0, residual_ls_ms=0.0, total_wall_ms=0.0,
    )


def _cmd_import_msh(args):
    from .mesh_io import read_gmsh_problem
    source, target = Path(args.mesh), Path(args.out)
    if target.suffix.lower() != ".npz" or target.exists():
        return _fail("expected a new .npz output")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            snapshot = Path(tmp) / "source.msh"
            shutil.copyfile(source, snapshot)
            source_digest = sha256_file(snapshot)
            if source.suffix.lower() != ".msh":
                raise ValueError("expected .msh input")
            with redirect_stdout(sys.stderr), _thread_limits(2):
                problem, meta = read_gmsh_problem(
                    snapshot, length_unit=args.length_unit, clamp=args.clamp,
                    load=args.load, force_n=args.force_n, young_pa=args.young_pa,
                    poisson=args.poisson, load_states=args.load_states, geometry=getattr(args, "geometry", DEFAULT_GEOMETRY))
            generated = Path(tmp) / "problem.npz"
            digest = problem.save_npz(generated)
            if sha256_file(source) != source_digest:
                return _fail("mesh_changed_during_import")
            os.link(generated, target)
    except Exception as exc:
        return _fail(f"mesh_import_failed:{type(exc).__name__}:{exc}")
    _emit({"status": "ok", "source_sha256": source_digest, "sha256": digest,
           "path": str(target), "note": PREVIEW_NOTE, **meta})
    return EXIT_OK


def _cmd_export_vtu(args):
    from .mesh_io import write_vtu
    target = Path(args.out)
    if target.suffix.lower() != ".vtu" or target.exists():
        return _fail("expected a new .vtu output")
    try:
        problem, problem_digest = _read_problem_snapshot(args.problem)
        values, solution_digest = _read_bound_solution(args.solution, problem, problem_digest)
        output = _output_from_bound_values(values)
        state = len(problem.load_schedule)-1 if args.state is None else args.state
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp)/"state.vtu"
            with redirect_stdout(sys.stderr), _thread_limits(2):
                digest = write_vtu(staged, problem, output, state=state, geometry=getattr(args, "geometry", DEFAULT_GEOMETRY))
            if sha256_file(args.problem) != problem_digest or sha256_file(args.solution) != solution_digest:
                return _fail("input_changed_during_vtu_export")
            os.link(staged, target)
    except Exception as exc:
        return _fail(f"vtu_export_failed:{type(exc).__name__}:{exc}")
    _emit({"status": "passed", "path": str(target), "sha256": digest,
           "problem_sha256": problem_digest, "solution_sha256": solution_digest,
           "state": state, "load_multiplier": problem.load_schedule[state],
           "geometry": "reference_coordinates_m", "geometry_preflight_mode": geometry_preflight_mode(problem, getattr(args, "geometry", DEFAULT_GEOMETRY)), "note": PREVIEW_NOTE})
    return EXIT_OK

def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        problem, problem_digest = _read_problem_snapshot(args.problem)
    except Exception as exc:
        return _fail(f"invalid_problem:{type(exc).__name__}:{exc}", problem=str(args.problem))
    try:
        values, solution_digest = _read_bound_solution(args.solution, problem, problem_digest)
    except Exception as exc:
        if str(exc) in ("solution_input_sha256_mismatch", "solution_load_schedule_mismatch"):
            return _fail(str(exc))
        return _fail(f"invalid_solution:{type(exc).__name__}:{exc}", solution=str(args.solution))
    output = _output_from_bound_values(values)
    settings = SolverSettings()
    check = verify_solution(problem, output, settings, geometry=getattr(args, "geometry", DEFAULT_GEOMETRY))
    try:
        if sha256_file(args.problem) != problem_digest or sha256_file(args.solution) != solution_digest:
            return _fail("input_changed_during_verify")
    except OSError as exc:
        return _fail(f"input_changed_during_verify:{exc}")
    ok = bool(check.passed and output.reported_converged and not output.timed_out and not output.memory_exceeded)
    _emit(
        {
            "status": "passed" if ok else "failed",
            "note": PREVIEW_NOTE,
            "problem": str(args.problem),
            "problem_sha256": problem_digest,
            "solution": str(args.solution),
            "solution_sha256": solution_digest,
            "reported_converged": output.reported_converged,
            "geometry_preflight_mode": geometry_preflight_mode(problem, getattr(args, "geometry", DEFAULT_GEOMETRY)),
            "independent_check": check.to_dict(),
        }
    )
    return EXIT_OK if ok else EXIT_FAILED


def _add_fem_commands(fem_sub: Any) -> None:
    p_ex = fem_sub.add_parser("example", help="Write a small deterministic explicit SI mesh problem NPZ.")
    p_ex.add_argument("--out", required=True, help="Output NPZ path (must not exist).")
    p_ex.add_argument(
        "--mesh-dims",
        nargs=3,
        type=int,
        default=[8, 3, 3],
        metavar=("NX", "NY", "NZ"),
        help="Structured coupon mesh dimensions (default: 8 3 3).",
    )

    p_so = fem_sub.add_parser("solve", help="Solve an explicit SI mesh problem NPZ and verify it independently.")
    p_so.add_argument("--problem", required=True, help="Input explicit mesh problem NPZ.")
    p_so.add_argument("--out-dir", required=True, help="Output directory (solution.npz + verification.json).")
    p_so.add_argument("--method", default=DEFAULT_METHOD, choices=list(SOLVER_METHODS))
    p_so.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        choices=list(BACKEND_CHOICES),
        help="Execution backend: cpu (default), cuda (explicit FP64 GPU), or auto (conservative).",
    )
    p_so.add_argument(
        "--gpu-variant",
        default=DEFAULT_GPU_VARIANT,
        choices=list(GPU_VARIANT_CHOICES),
        help="Optional CUDA preconditioner variant: spectral_resident (default) or resident_precond (opt-in experimental).",
    )
    p_so.add_argument("--timeout-s", type=float, default=None, help="Solver soft wall-time budget; not a hard process watchdog.")
    p_so.add_argument("--memory-cap-mb", type=float, default=None, help="Solver routing memory budget; not a hard RSS cap.")
    p_so.add_argument("--threads", type=int, default=None)
    p_so.add_argument("--hard-timeout-s", type=float, default=None,
                      help="Wall deadline for isolated solve/check/export subprocess.")
    p_so.add_argument("--hard-rss-cap-mib", type=float, default=None,
                      help="Sampled subprocess RSS watchdog (requires guard extra, not OS-enforced).")

    p_ve = fem_sub.add_parser("verify", help="Re-check a saved solution NPZ with the independent checker.")
    p_ve.add_argument("--problem", required=True)
    p_ve.add_argument("--solution", required=True)

    p_im = fem_sub.add_parser("import-msh", help="Convert named Gmsh P1 tetra mesh and boundary surfaces to SI problem NPZ.")
    p_im.add_argument("--mesh", required=True)
    p_im.add_argument("--out", required=True)
    p_im.add_argument("--length-unit", required=True, choices=["m", "cm", "mm"])
    p_im.add_argument("--clamp", required=True, help="Name of physical clamped triangle surface.")
    p_im.add_argument("--load", required=True, help="Name of physical loaded triangle surface.")
    p_im.add_argument("--force-n", required=True, nargs=3, type=float, metavar=("FX", "FY", "FZ"),
                      help="Total peak dead force vector in N, distributed by reference surface area.")
    p_im.add_argument("--young-pa", type=float, required=True)
    p_im.add_argument("--poisson", type=float, required=True)
    p_im.add_argument("--load-states", type=int, default=13)

    p_vtu = fem_sub.add_parser("export-vtu", help="Independently verify and export one load state to ParaView VTU.")
    p_vtu.add_argument("--problem", required=True)
    p_vtu.add_argument("--solution", required=True)
    p_vtu.add_argument("--out", required=True)
    p_vtu.add_argument("--state", type=int, default=None, help="Zero-based load state; default final.")
    for parser in (p_so, p_ve, p_im, p_vtu):
        parser.add_argument("--geometry", choices=GEOMETRY_CHOICES, default=DEFAULT_GEOMETRY,
                            help="portable (default) or native (explicit local build, experimental).")


def add_fem_subparser(subparsers: Any) -> None:
    """Register the `fem` command group on an existing argparse subparsers action."""
    p_fem = subparsers.add_parser(
        "fem",
        help="Dependency-light adaptive exact FEM preview: example / solve / verify.",
    )
    _add_fem_commands(p_fem.add_subparsers(dest="fem_command", required=True))


def run_fem(args: argparse.Namespace) -> int:
    """Dispatch a parsed `fem` command group."""
    if args.fem_command == "example":
        return _cmd_example(args)
    if args.fem_command == "solve":
        return _cmd_solve(args)
    if args.fem_command == "verify":
        return _cmd_verify(args)
    if args.fem_command == "import-msh":
        return _cmd_import_msh(args)
    if args.fem_command == "export-vtu":
        return _cmd_export_vtu(args)
    return _fail(f"unknown fem command: {args.fem_command}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="meshdynamics fem", description=__doc__)
    _add_fem_commands(ap.add_subparsers(dest="fem_command", required=True))
    args = ap.parse_args(argv)
    return run_fem(args)


if __name__ == "__main__":
    sys.exit(main())
