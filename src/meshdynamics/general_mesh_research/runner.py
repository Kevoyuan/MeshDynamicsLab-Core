"""Subprocess-isolated benchmark runner with hard time/memory watchdog and lock enforcement (v0.5 G0).

Hardened guarantees:
- Opaque isolated per-invocation temporary directory containing ONLY problem.npz (copied and
  SHA-256 verified before launch; never exposes case_id, tier, manifest directory, or references).
- Minimal sanitized environment with explicit 2-thread BLAS/OpenMP enforcement and cwd=tmp_dir.
- File-backed stdout/stderr logs (zero pipe-buffer deadlock or hanging reads on descendants).
- Monotonic deadline enforcement checked BEFORE trusting child exit code.
- Aggregate process-group RSS sampling (includes child + any descendants) plus guaranteed
  process-group termination in finally.
- Enforces g0_protection_lock.json (with optional external root lock SHA-256 pinning) and strict
  G0 certification settings (12 increments, canonical tolerances, >=3 repeats, >=1 warmup).
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .baselines import CLASSICAL_BASELINES, G0_SOLVER_REGISTRY
from .checker import (
    check_general_solution_independently,
    compute_independent_energies_general,
)
from .contract import (
    IMMUTABLE_PRIOR_FILES,
    SCHEMA_VERSION_V05_G0,
    ExplicitMeshProblem,
    SolverOutput,
    SolverSettings,
    machine_metadata,
    sha256_file,
    sha256_json,
    snapshot_file_hashes,
    validate_certified_g0_settings,
    validate_explicit_mesh_problem,
    verify_file_hashes,
)
from .dev_cases import DevCaseSpec, build_dev_case, get_dev_case_specs
from .geometry import DEFAULT_LOAD_SCHEDULE_12
from .incumbent_v04 import INCUMBENT_NAME

G0_PROTECTED_FILES: Tuple[str, ...] = (
    "src/meshdynamics/general_mesh_research/__init__.py",
    "src/meshdynamics/general_mesh_research/contract.py",
    "src/meshdynamics/general_mesh_research/geometry.py",
    "src/meshdynamics/general_mesh_research/checker.py",
    "src/meshdynamics/general_mesh_research/reference.py",
    "src/meshdynamics/general_mesh_research/incumbent_v04.py",
    "src/meshdynamics/general_mesh_research/baselines.py",
    "src/meshdynamics/general_mesh_research/dev_cases.py",
    "src/meshdynamics/general_mesh_research/worker.py",
    "src/meshdynamics/general_mesh_research/runner.py",
    "src/meshdynamics/general_mesh_research/profile.py",
    "src/meshdynamics/general_mesh_research/cli.py",
)


@dataclass
class SubprocessInvocationResult:
    output: SolverOutput
    outer_process_wall_ms: float
    disk_io_load_ms: float
    import_resolve_ms: float
    solver_plus_import_ms: float
    peak_rss_mb: float
    watchdog_peak_rss_mb: float
    rss_sample_failures: int
    worker_threadpool_info: List[Dict[str, Any]]
    returncode: Optional[int]
    stderr_tail: str = ""


def _sample_pgroup_rss_mb(pgid: int) -> Tuple[float, bool]:
    """Query aggregate resident set size (MiB) across an entire POSIX process group (child + descendants).

    Returns (rss_mb, ok). Never silently treats failed sampling as healthy without flagging ok=False.
    """
    try:
        res = subprocess.run(
            ["ps", "-axo", "pgid=,rss="],
            capture_output=True,
            text=True,
            timeout=0.35,
            check=False,
        )
        if res.returncode != 0:
            return 0.0, False
        total_kib = 0
        matched_rows = 0
        for line in res.stdout.splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            try:
                if int(parts[0]) == pgid:
                    total_kib += int(parts[1])
                    matched_rows += 1
            except ValueError:
                continue
        if matched_rows == 0:
            return 0.0, False
        return float(total_kib) / 1024.0, True
    except Exception:
        return 0.0, False


def _kill_process_group(pgid: int, proc: Optional[subprocess.Popen] = None) -> None:
    """Terminate and forcefully clean up an entire process group."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
    if proc is not None:
        try:
            proc.wait(timeout=0.35)
        except subprocess.TimeoutExpired:
            pass
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except Exception:
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
    if proc is not None:
        try:
            proc.wait(timeout=1.5)
        except Exception:
            pass


def _build_sanitized_worker_env(
    repo_root: Union[str, Path],
    num_threads: int,
    extra_pythonpath: Optional[Sequence[Union[str, Path]]] = None,
) -> Dict[str, str]:
    """Build a minimal sanitized environment for worker isolation (H6)."""
    src_dir = str((Path(repo_root).resolve() / "src"))
    py_entries = [src_dir]
    if extra_pythonpath:
        for p in extra_pythonpath:
            py_entries.append(str(Path(p).resolve()))
    nt = str(int(num_threads))
    env: Dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": os.pathsep.join(py_entries),
        "OMP_NUM_THREADS": nt,
        "OPENBLAS_NUM_THREADS": nt,
        "VECLIB_MAXIMUM_THREADS": nt,
        "MKL_NUM_THREADS": nt,
        "NUMEXPR_NUM_THREADS": nt,
        "PYTHONNOUSERSITE": "1",
    }
    for k in ("HOME", "TMPDIR", "LANG", "LC_ALL"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def invoke_cold_subprocess(
    method: str,
    input_npz_path: Union[str, Path],
    settings: SolverSettings,
    *,
    repo_root: Union[str, Path] = ".",
    expected_input_sha256: Optional[str] = None,
    custom_solver_spec: str = "",
    extra_pythonpath: Optional[Sequence[Union[str, Path]]] = None,
    startup_grace_s: float = 5.0,
    rss_poll_interval_s: float = 0.20,
) -> SubprocessInvocationResult:
    """Invoke a solver in a brand-new cold isolated subprocess with hard time & process-group RSS watchdog."""
    env = _build_sanitized_worker_env(repo_root, settings.num_threads, extra_pythonpath=extra_pythonpath)
    penalty_ms = float(settings.timeout_penalty_s) * 1000.0
    hard_deadline_s = float(settings.timeout_s) + float(startup_grace_s)
    mem_cap_mb = float(settings.memory_cap_mb)

    tmp_dir = tempfile.TemporaryDirectory(prefix="v05_isolated_")
    t_path = Path(tmp_dir.name)
    anon_inp = t_path / "problem.npz"
    out_npz = t_path / "worker_out.npz"
    stdout_log = t_path / "stdout.log"
    stderr_log = t_path / "stderr.log"

    # Copy input bytes to an opaque filename in the isolated workdir and verify SHA-256 right before launch
    shutil.copyfile(Path(input_npz_path).resolve(), anon_inp)
    if expected_input_sha256 is not None:
        actual_sha = sha256_file(anon_inp)
        if actual_sha != expected_input_sha256:
            tmp_dir.cleanup()
            raise ValueError(
                f"Input NPZ modified before invocation: expected={expected_input_sha256}, actual={actual_sha}"
            )

    payload = {
        "input_npz": str(anon_inp),
        "output_npz": str(out_npz),
        "method": str(method),
        "custom_solver_spec": str(custom_solver_spec),
        "settings": settings.to_dict(),
    }

    t_outer_start = time.perf_counter()
    watchdog_peak_rss = 0.0
    rss_sample_successes = 0
    rss_sample_failures = 0
    timed_out = False
    memory_exceeded = False
    stderr_tail = ""
    returncode: Optional[int] = None
    proc: Optional[subprocess.Popen] = None
    pgid: Optional[int] = None

    try:
        with stdout_log.open("wb") as f_out, stderr_log.open("wb") as f_err:
            proc = subprocess.Popen(
                [sys.executable, "-m", "meshdynamics.general_mesh_research.worker"],
                stdin=subprocess.PIPE,
                stdout=f_out,
                stderr=f_err,
                cwd=str(t_path),
                env=env,
                start_new_session=True,
            )
            pgid = proc.pid
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(payload, allow_nan=False).encode("utf-8"))
            proc.stdin.close()

            next_rss_check = t_outer_start + min(0.05, rss_poll_interval_s)
            while True:
                now = time.perf_counter()
                elapsed = now - t_outer_start
                # Check monotonic deadline BEFORE trusting exit status so late exits cannot slip past
                if elapsed > hard_deadline_s:
                    timed_out = True
                    _kill_process_group(pgid, proc)
                    returncode = proc.returncode
                    break

                rc = proc.poll()
                if rc is not None:
                    returncode = int(rc)
                    break

                if now >= next_rss_check:
                    rss, ok_rss = _sample_pgroup_rss_mb(pgid)
                    if not ok_rss:
                        rss_sample_failures += 1
                    else:
                        rss_sample_successes += 1
                        if rss > watchdog_peak_rss:
                            watchdog_peak_rss = rss
                        if mem_cap_mb > 0.0 and rss > mem_cap_mb:
                            memory_exceeded = True
                            _kill_process_group(pgid, proc)
                            returncode = proc.returncode
                            break
                    next_rss_check = now + rss_poll_interval_s
                time.sleep(0.02)

        outer_ms = (time.perf_counter() - t_outer_start) * 1000.0
        # Guarantee zero lingering descendants even after normal child exit
        if pgid is not None:
            _kill_process_group(pgid, proc)

        if stderr_log.exists():
            # Bounded tail read via seek so huge stderr logs never load unboundedly into parent memory
            with stderr_log.open("rb") as f_tail:
                f_tail.seek(0, os.SEEK_END)
                sz = f_tail.tell()
                f_tail.seek(max(0, sz - 1200), os.SEEK_SET)
                stderr_tail = f_tail.read(1200).decode("utf-8", errors="replace")

        if timed_out:
            out = SolverOutput(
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
                total_wall_ms=max(outer_ms, penalty_ms),
                failure_reason=f"external_timeout_after_{settings.timeout_s}s",
                timed_out=True,
                memory_exceeded=False,
            )
            return SubprocessInvocationResult(
                output=out,
                outer_process_wall_ms=outer_ms,
                disk_io_load_ms=0.0,
                import_resolve_ms=0.0,
                solver_plus_import_ms=max(outer_ms, penalty_ms),
                peak_rss_mb=watchdog_peak_rss,
                watchdog_peak_rss_mb=watchdog_peak_rss,
                rss_sample_failures=rss_sample_failures,
                worker_threadpool_info=[],
                returncode=returncode,
                stderr_tail=stderr_tail,
            )

        if memory_exceeded:
            out = SolverOutput(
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
                total_wall_ms=max(outer_ms, penalty_ms),
                failure_reason=f"memory_cap_exceeded:{watchdog_peak_rss:.1f}MB>{mem_cap_mb:.1f}MB",
                timed_out=False,
                memory_exceeded=True,
            )
            return SubprocessInvocationResult(
                output=out,
                outer_process_wall_ms=outer_ms,
                disk_io_load_ms=0.0,
                import_resolve_ms=0.0,
                solver_plus_import_ms=max(outer_ms, penalty_ms),
                peak_rss_mb=watchdog_peak_rss,
                watchdog_peak_rss_mb=watchdog_peak_rss,
                rss_sample_failures=rss_sample_failures,
                worker_threadpool_info=[],
                returncode=returncode,
                stderr_tail=stderr_tail,
            )

        if returncode != 0 or not out_npz.exists():
            out = SolverOutput(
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
                total_wall_ms=max(outer_ms, penalty_ms),
                failure_reason=f"worker_exit_code:{returncode}",
                timed_out=False,
                memory_exceeded=False,
            )
            return SubprocessInvocationResult(
                output=out,
                outer_process_wall_ms=outer_ms,
                disk_io_load_ms=0.0,
                import_resolve_ms=0.0,
                solver_plus_import_ms=max(outer_ms, penalty_ms),
                peak_rss_mb=watchdog_peak_rss,
                watchdog_peak_rss_mb=watchdog_peak_rss,
                rss_sample_failures=rss_sample_failures,
                worker_threadpool_info=[],
                returncode=returncode,
                stderr_tail=stderr_tail,
            )

        with np.load(out_npz, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
            u_raw = z["u_m"].astype(np.float64, copy=True)
            r_raw = z["reaction_forces_n"].astype(np.float64, copy=True)

        disk_io_ms = float(meta.pop("disk_io_load_ms", 0.0))
        import_ms = float(meta.pop("import_resolve_ms", 0.0))
        solver_plus_imp = float(meta.pop("solver_plus_import_ms", 0.0))
        child_rss_mb = float(meta.pop("child_peak_rss_mb", 0.0))
        tp_info = list(meta.pop("threadpool_info", []))
        peak_rss = max(child_rss_mb, watchdog_peak_rss)

        solver_wall_ms = float(meta["total_wall_ms"])
        post_timeout = (solver_wall_ms > float(settings.timeout_s) * 1000.0) or (
            solver_plus_imp > float(settings.timeout_s) * 1000.0
        )
        post_mem = (mem_cap_mb > 0.0) and (peak_rss > mem_cap_mb)
        # Fail closed if process-group RSS watchdog failed on every attempt OR zero RSS data was captured at all (H7)
        rss_watchdog_failed = (mem_cap_mb > 0.0) and (
            ((rss_sample_failures > 0) and (rss_sample_successes == 0))
            or ((rss_sample_successes == 0) and (child_rss_mb <= 0.0))
        )

        out = SolverOutput(
            method=str(meta["method"]),
            reported_converged=(
                bool(meta["reported_converged"])
                and (not post_timeout)
                and (not post_mem)
                and (not rss_watchdog_failed)
            ),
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
            total_wall_ms=solver_wall_ms,
            failure_reason=(
                f"solver_exceeded_deadline:{solver_wall_ms:.1f}ms"
                if post_timeout
                else (
                    f"memory_cap_exceeded:{peak_rss:.1f}MB>{mem_cap_mb:.1f}MB"
                    if post_mem
                    else (
                        f"rss_watchdog_sampling_failed:{rss_sample_failures}_failures"
                        if rss_watchdog_failed
                        else meta["failure_reason"]
                    )
                )
            ),
            timed_out=bool(meta.get("timed_out", False)) or post_timeout,
            memory_exceeded=bool(meta.get("memory_exceeded", False)) or post_mem,
            step_iters=meta.get("step_iters"),
            extra_meta=meta.get("extra_meta"),
        )
        return SubprocessInvocationResult(
            output=out,
            outer_process_wall_ms=outer_ms,
            disk_io_load_ms=disk_io_ms,
            import_resolve_ms=import_ms,
            solver_plus_import_ms=solver_plus_imp,
            peak_rss_mb=peak_rss,
            watchdog_peak_rss_mb=watchdog_peak_rss,
            rss_sample_failures=rss_sample_failures,
            worker_threadpool_info=tp_info,
            returncode=returncode,
            stderr_tail=stderr_tail,
        )
    finally:
        if pgid is not None:
            _kill_process_group(pgid, proc)
        tmp_dir.cleanup()


def write_g0_protection_lock(
    manifest_dir: Union[str, Path],
    *,
    repo_root: Union[str, Path] = ".",
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Snapshot immutable SHA-256 lock covering prior v0.1-v0.4 files, G0 modules, settings, inputs, refs, and manifest."""
    m_dir = Path(manifest_dir).resolve()
    out_path = m_dir / "g0_protection_lock.json"
    if out_path.exists() and not allow_overwrite:
        raise FileExistsError(f"Refusing to overwrite existing protection lock: {out_path}")

    manifest, errors = verify_manifest_integrity(
        m_dir, repo_root=repo_root, require_lock=False, strict_certification=False
    )
    if errors:
        raise ValueError(f"Cannot write protection lock; integrity errors found: {errors[:10]}")

    lock: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V05_G0,
        "scope": "G0_PROTECTED_DEV_BENCHMARK_LOCK",
        "manifest_sha256": manifest["manifest_sha256"],
        "dev_manifest_file_sha256": sha256_file(m_dir / "dev_manifest.json"),
        "settings": manifest["settings"],
        "immutable_prior_hashes": manifest["immutable_prior_hashes"],
        "g0_protected_source_hashes": manifest["g0_protected_source_hashes"],
        "dev_input_hashes": {e["input_npz_relpath"]: e["input_npz_sha256"] for e in manifest["cases"]},
        "dev_ref_hashes": {
            e["ref_npz_relpath"]: e["ref_npz_sha256"]
            for e in manifest["cases"]
            if e["reference_valid"] and e["ref_npz_relpath"] is not None
        },
    }
    lock["lock_sha256"] = sha256_json(lock)
    out_path.write_text(json.dumps(lock, indent=2, allow_nan=False), encoding="utf-8")
    return lock


def generate_dev_manifest_and_refs(
    out_dir: Union[str, Path],
    *,
    settings: Optional[SolverSettings] = None,
    repo_root: Union[str, Path] = ".",
    specs_override: Optional[List[DevCaseSpec]] = None,
) -> Dict[str, Any]:
    """Generate DEV-ONLY explicit mesh inputs, exact trusted references, manifest, and protection lock.

    Refuses to overwrite an existing dev_manifest.json or g0_protection_lock.json.
    """
    s = settings or SolverSettings()
    o_dir = Path(out_dir)
    manifest_path = o_dir / "dev_manifest.json"
    lock_path = o_dir / "g0_protection_lock.json"
    if manifest_path.exists() or lock_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest/lock in: {o_dir}")

    inp_dir = o_dir / "inputs"
    ref_dir = o_dir / "refs"
    inp_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    if specs_override is None:
        specs, skipped_tiers = get_dev_case_specs()
    else:
        specs, skipped_tiers = list(specs_override), []

    prior_hashes = snapshot_file_hashes(IMMUTABLE_PRIOR_FILES, repo_root=repo_root, require_existing=True)
    g0_source_hashes = snapshot_file_hashes(G0_PROTECTED_FILES, repo_root=repo_root, require_existing=True)

    entries: List[Dict[str, Any]] = []
    ref_failures = 0
    worker_tp_snapshot: List[Dict[str, Any]] = []

    for spec in specs:
        problem, gen_meta = build_dev_case(spec)
        q_report = validate_explicit_mesh_problem(problem, check_geometric_intersections=True)

        inp_rel = f"inputs/{spec.case_id}.npz"
        inp_path = o_dir / inp_rel
        inp_sha = problem.save_npz(inp_path)

        inv = invoke_cold_subprocess(
            "reference_exact_newton_splu",
            inp_path,
            s,
            repo_root=repo_root,
            expected_input_sha256=inp_sha,
        )
        if not worker_tp_snapshot and inv.worker_threadpool_info:
            worker_tp_snapshot = inv.worker_threadpool_info

        out_ref = inv.output
        chk = check_general_solution_independently(problem, s, out_ref)

        ref_rel: Optional[str] = None
        ref_sha: Optional[str] = None
        max_disp_over_diag: Optional[float] = None

        if out_ref.reported_converged and chk.passed and out_ref.u_m is not None and out_ref.reaction_forces_n is not None:
            strain_e, total_e = compute_independent_energies_general(problem, out_ref.u_m)
            if np.all(np.isfinite(strain_e)) and np.all(np.isfinite(total_e)):
                ref_rel = f"refs/{spec.case_id}.npz"
                ref_path = o_dir / ref_rel
                np.savez_compressed(
                    ref_path,
                    u_m=out_ref.u_m.astype(np.float64, copy=False),
                    reaction_forces_n=out_ref.reaction_forces_n.astype(np.float64, copy=False),
                    strain_energies_j=strain_e.astype(np.float64, copy=False),
                    total_energies_j=total_e.astype(np.float64, copy=False),
                )
                ref_sha = sha256_file(ref_path)
                bbox_diag = float(np.linalg.norm(np.max(problem.coordinates_m, axis=0) - np.min(problem.coordinates_m, axis=0)))
                max_disp_over_diag = float(np.max(np.linalg.norm(out_ref.u_m[-1], axis=1)) / max(bbox_diag, 1e-12))
            else:
                ref_failures += 1
        else:
            ref_failures += 1

        ref_valid = bool(ref_rel is not None and ref_sha is not None)
        entries.append(
            {
                "case_id": spec.case_id,
                "tier": spec.tier,
                "family": spec.family,
                "topology_kind": spec.topology_kind,
                "seed": int(spec.seed),
                "description": spec.description,
                "input_npz_relpath": inp_rel,
                "input_npz_sha256": inp_sha,
                "youngs_modulus_pa": float(problem.youngs_modulus_pa),
                "poissons_ratio": float(problem.poissons_ratio),
                "load_schedule_len": len(problem.load_schedule),
                "quality_report": q_report.to_dict(),
                "generator_meta": {k: v for k, v in gen_meta.items() if k != "quality"},
                "reference_valid": ref_valid,
                "reference_failure_reason": out_ref.failure_reason if not ref_valid else None,
                "reference_check": chk.to_dict(),
                "reference_iters": int(out_ref.total_iters),
                "reference_cutbacks": int(out_ref.total_cutbacks),
                "reference_solver_wall_ms": float(out_ref.total_wall_ms),
                "reference_outer_process_wall_ms": float(inv.outer_process_wall_ms),
                "reference_disk_io_load_ms": float(inv.disk_io_load_ms),
                "reference_peak_rss_mb": float(inv.peak_rss_mb),
                "reference_max_disp_over_bbox_diag": max_disp_over_diag,
                "ref_npz_relpath": ref_rel,
                "ref_npz_sha256": ref_sha,
            }
        )

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_V05_G0,
        "scope": "DEVELOPMENT_ONLY_NO_HOLDOUT",
        "machine": machine_metadata(s.num_threads),
        "worker_threadpool_info": worker_tp_snapshot,
        "settings": s.to_dict(),
        "total_cases": len(entries),
        "reference_valid_cases": len(entries) - ref_failures,
        "reference_failed_cases": ref_failures,
        "skipped_tiers": skipped_tiers,
        "immutable_prior_hashes": prior_hashes,
        "g0_protected_source_hashes": g0_source_hashes,
        "cases": entries,
    }
    manifest["manifest_sha256"] = sha256_json(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    lock = write_g0_protection_lock(o_dir, repo_root=repo_root, allow_overwrite=False)
    manifest["protection_lock_sha256"] = lock["lock_sha256"]
    return manifest


def verify_manifest_integrity(
    manifest_dir: Union[str, Path],
    *,
    repo_root: Union[str, Path] = ".",
    require_lock: bool = True,
    expected_lock_sha256: Optional[str] = None,
    strict_certification: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    """Verify protection lock, manifest SHA-256, exact protected file sets, settings, inputs, and refs."""
    m_dir = Path(manifest_dir).resolve()
    m_path = m_dir / "dev_manifest.json"
    if not m_path.exists():
        return {}, [f"missing_dev_manifest:{m_path}"]
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    errors: List[str] = []

    claimed = manifest.get("manifest_sha256")
    unsigned = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if claimed != sha256_json(unsigned):
        errors.append("manifest_sha256 mismatch")

    ids = [e["case_id"] for e in manifest.get("cases", [])]
    if len(set(ids)) != len(ids):
        errors.append("duplicate case_ids in manifest")

    # Enforce exact required protected path coverage (no missing keys, no "MISSING" entries!)
    prior_map = manifest.get("immutable_prior_hashes")
    if not isinstance(prior_map, dict) or set(prior_map.keys()) != set(IMMUTABLE_PRIOR_FILES):
        errors.append("immutable_prior_hashes missing or incomplete path coverage")
    else:
        for msg in verify_file_hashes(prior_map, repo_root=repo_root):
            errors.append(f"immutable_prior:{msg}")

    g0_map = manifest.get("g0_protected_source_hashes")
    if not isinstance(g0_map, dict) or set(g0_map.keys()) != set(G0_PROTECTED_FILES):
        errors.append("g0_protected_source_hashes missing or incomplete path coverage")
    else:
        for msg in verify_file_hashes(g0_map, repo_root=repo_root):
            errors.append(f"g0_protected:{msg}")

    # Validate SolverSettings structure and optional strict G0 certification rules
    try:
        settings = SolverSettings.from_dict(manifest["settings"])
        if strict_certification:
            errors.extend(validate_certified_g0_settings(settings))
    except Exception as exc:
        errors.append(f"invalid_settings:{exc}")

    # Enforce protection lock whenever strict_certification is True or an expected lock digest is supplied (H5)
    if (strict_certification or expected_lock_sha256 is not None) and not require_lock:
        errors.append("lock_bypass_forbidden:require_lock_must_be_true_when_strict_or_pinned")
    effective_require_lock = bool(require_lock or strict_certification or expected_lock_sha256 is not None)

    # Enforce g0_protection_lock.json continuity (H5)
    lock_path = m_dir / "g0_protection_lock.json"
    if effective_require_lock:
        if not lock_path.exists():
            errors.append(f"missing_protection_lock:{lock_path}")
        else:
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            lock_claimed = lock.get("lock_sha256")
            lock_unsigned = {k: v for k, v in lock.items() if k != "lock_sha256"}
            if lock_claimed != sha256_json(lock_unsigned):
                errors.append("protection_lock_sha256_self_mismatch")
            if expected_lock_sha256 is not None:
                lock_file_sha = sha256_file(lock_path)
                if expected_lock_sha256 not in (lock_claimed, lock_file_sha):
                    errors.append(
                        f"expected_lock_sha256_mismatch:expected={expected_lock_sha256},"
                        f"lock_sha256={lock_claimed},file_sha256={lock_file_sha}"
                    )
            if lock.get("manifest_sha256") != claimed:
                errors.append("lock_manifest_sha256_mismatch")
            if lock.get("dev_manifest_file_sha256") != sha256_file(m_path):
                errors.append("lock_manifest_file_sha256_mismatch")
            if lock.get("settings") != manifest.get("settings"):
                errors.append("lock_settings_mismatch")
            if lock.get("immutable_prior_hashes") != prior_map:
                errors.append("lock_immutable_prior_hashes_mismatch")
            if lock.get("g0_protected_source_hashes") != g0_map:
                errors.append("lock_g0_protected_source_hashes_mismatch")

            exp_inps = {e["input_npz_relpath"]: e["input_npz_sha256"] for e in manifest.get("cases", [])}
            exp_refs = {
                e["ref_npz_relpath"]: e["ref_npz_sha256"]
                for e in manifest.get("cases", [])
                if e.get("reference_valid") and e.get("ref_npz_relpath") is not None
            }
            if lock.get("dev_input_hashes") != exp_inps:
                errors.append("lock_dev_input_hashes_mismatch")
            if lock.get("dev_ref_hashes") != exp_refs:
                errors.append("lock_dev_ref_hashes_mismatch")

    # Verify every input NPZ and every valid reference NPZ on disk
    for e in manifest.get("cases", []):
        cid = e["case_id"]
        ip = (m_dir / e["input_npz_relpath"]).resolve()
        if m_dir not in ip.parents or not ip.exists():
            errors.append(f"invalid_input_path:{cid}")
        elif sha256_file(ip) != e["input_npz_sha256"]:
            errors.append(f"input_sha256_mismatch:{cid}")
        elif strict_certification:
            prob = ExplicitMeshProblem.load_npz(ip)
            if len(prob.load_schedule) != len(DEFAULT_LOAD_SCHEDULE_12) or not np.allclose(
                prob.load_schedule, DEFAULT_LOAD_SCHEDULE_12, atol=1e-15, rtol=0.0
            ):
                errors.append(f"non_canonical_load_schedule:{cid}")

        if e.get("reference_valid"):
            if e.get("ref_npz_relpath") is None or e.get("ref_npz_sha256") is None:
                errors.append(f"missing_ref_metadata_for_valid_case:{cid}")
            else:
                rp = (m_dir / e["ref_npz_relpath"]).resolve()
                if m_dir not in rp.parents or not rp.exists():
                    errors.append(f"invalid_ref_path:{cid}")
                elif sha256_file(rp) != e["ref_npz_sha256"]:
                    errors.append(f"ref_sha256_mismatch:{cid}")

    return manifest, errors


def run_paired_general_benchmark(
    manifest_dir: Union[str, Path],
    *,
    method_names: Optional[Sequence[str]] = None,
    custom_solver_specs: Optional[Dict[str, str]] = None,
    extra_pythonpath: Optional[Sequence[Union[str, Path]]] = None,
    classical_baseline_names: Optional[Sequence[str]] = None,
    repeats: int = 3,
    warmup: int = 1,
    order_seed: int = 510701,
    tier_filter: Optional[Sequence[str]] = None,
    repo_root: Union[str, Path] = ".",
    require_lock: bool = True,
    expected_lock_sha256: Optional[str] = None,
    strict_certification: bool = True,
) -> Dict[str, Any]:
    """Run paired interleaved cold-subprocess benchmark with independent post-hoc verification."""
    if repeats < 1 or warmup < 0:
        raise ValueError("Invalid repeats or warmup count.")
    if strict_certification:
        if not require_lock:
            raise ValueError("Strict G0 certification forbids require_lock=False.")
        if repeats < 3 or warmup < 1:
            raise ValueError(
                f"Strict G0 certification requires repeats >= 3 and warmup >= 1; got repeats={repeats}, warmup={warmup}."
            )
    if expected_lock_sha256 is not None and not require_lock:
        raise ValueError("Cannot pass expected_lock_sha256 with require_lock=False.")

    m_dir = Path(manifest_dir).resolve()
    manifest, errors = verify_manifest_integrity(
        m_dir,
        repo_root=repo_root,
        require_lock=require_lock,
        expected_lock_sha256=expected_lock_sha256,
        strict_certification=strict_certification,
    )
    if errors:
        raise ValueError(f"Manifest integrity check failed: {errors[:10]}")

    settings = SolverSettings.from_dict(manifest["settings"])
    methods = list(method_names) if method_names is not None else list(G0_SOLVER_REGISTRY.keys())
    if len(methods) == 0 or len(set(methods)) != len(methods):
        raise ValueError("method_names must be non-empty and contain unique method identifiers.")
    custom_map = dict(custom_solver_specs or {})
    protected_names = set(G0_SOLVER_REGISTRY.keys()) | {"reference_exact_newton_splu"}
    for mn_c in custom_map:
        if mn_c in protected_names:
            raise ValueError(f"Refusing to override protected solver '{mn_c}' via custom_solver_specs.")
    if strict_certification and custom_map:
        raise ValueError("Strict G0 certification forbids arbitrary custom_solver_specs overrides.")
    eligible_classical = (
        set(classical_baseline_names) if classical_baseline_names is not None else set(CLASSICAL_BASELINES.keys())
    )

    selected_entries = [
        e for e in manifest["cases"]
        if (tier_filter is None or e["tier"] in tier_filter)
    ]
    if strict_certification and (len(selected_entries) == 0 or not any(e.get("reference_valid") for e in selected_entries)):
        raise ValueError("Strict G0 certification requires a non-empty selection with at least one reference-valid case.")

    # Load problems + references strictly in parent for post-timing independent checking (NEVER passed to child!)
    loaded: List[Tuple[Dict[str, Any], Path, ExplicitMeshProblem, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]] = []
    for e in selected_entries:
        inp_path = (m_dir / e["input_npz_relpath"]).resolve()
        prob = ExplicitMeshProblem.load_npz(inp_path)
        ref_tuple = None
        if e["reference_valid"] and e["ref_npz_relpath"] is not None:
            rp = (m_dir / e["ref_npz_relpath"]).resolve()
            with np.load(rp, allow_pickle=False) as z:
                for req_k in ("u_m", "reaction_forces_n", "strain_energies_j", "total_energies_j"):
                    if req_k not in z.files:
                        raise ValueError(f"Incomplete reference bundle for {e['case_id']}: missing {req_k}")
                ref_u = z["u_m"].astype(np.float64, copy=True)
                ref_r = z["reaction_forces_n"].astype(np.float64, copy=True)
                ref_w = z["strain_energies_j"].astype(np.float64, copy=True)
                ref_pi = z["total_energies_j"].astype(np.float64, copy=True)
                if not (
                    np.all(np.isfinite(ref_u))
                    and np.all(np.isfinite(ref_r))
                    and np.all(np.isfinite(ref_w))
                    and np.all(np.isfinite(ref_pi))
                ):
                    raise ValueError(f"Nonfinite reference array detected for {e['case_id']}")
                ref_tuple = (ref_u, ref_r, ref_w, ref_pi)
        loaded.append((e, inp_path, prob, ref_tuple))

    rng = np.random.default_rng(int(order_seed))

    # Untimed cold warm-up: once per method on the first case of each selected tier
    if loaded and warmup > 0:
        seen_tiers = set()
        warmup_items: List[Tuple[Path, str]] = []
        for e, ip, _, _ in loaded:
            if e["tier"] not in seen_tiers:
                seen_tiers.add(e["tier"])
                warmup_items.append((ip, e["input_npz_sha256"]))
        for _ in range(int(warmup)):
            for w_ip, w_sha in warmup_items:
                for mn in rng.permutation(methods):
                    mn_s = str(mn)
                    invoke_cold_subprocess(
                        mn_s,
                        w_ip,
                        settings,
                        repo_root=repo_root,
                        expected_input_sha256=w_sha,
                        custom_solver_spec=custom_map.get(mn_s, ""),
                        extra_pythonpath=extra_pythonpath,
                    )

    penalty_ms = float(settings.timeout_penalty_s) * 1000.0
    raw_trials: List[Dict[str, Any]] = []
    worker_tp_snapshot: List[Dict[str, Any]] = []

    for rep in range(int(repeats)):
        case_order = rng.permutation(len(loaded))
        for ci in case_order:
            entry, inp_path, prob, ref_tuple = loaded[int(ci)]
            m_order = rng.permutation(methods)
            for mn_raw in m_order:
                mn = str(mn_raw)
                inv = invoke_cold_subprocess(
                    mn,
                    inp_path,
                    settings,
                    repo_root=repo_root,
                    expected_input_sha256=entry["input_npz_sha256"],
                    custom_solver_spec=custom_map.get(mn, ""),
                    extra_pythonpath=extra_pythonpath,
                )
                if not worker_tp_snapshot and inv.worker_threadpool_info:
                    worker_tp_snapshot = inv.worker_threadpool_info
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
                raw_solver_ms = float(out.total_wall_ms)
                scored_solver_ms = raw_solver_ms if passed else max(raw_solver_ms, penalty_ms)
                raw_solver_imp_ms = float(inv.solver_plus_import_ms)
                scored_solver_imp_ms = raw_solver_imp_ms if passed else max(raw_solver_imp_ms, penalty_ms)
                raw_outer_ms = float(inv.outer_process_wall_ms)
                scored_outer_ms = raw_outer_ms if passed else max(raw_outer_ms, penalty_ms)

                raw_trials.append(
                    {
                        "repeat": int(rep),
                        "case_id": entry["case_id"],
                        "tier": entry["tier"],
                        "family": entry["family"],
                        "topology_kind": entry["topology_kind"],
                        "n_free_dofs": int(entry["quality_report"]["n_free_dofs"]),
                        "method": mn,
                        "reference_valid": bool(entry["reference_valid"]),
                        "passed_checker": passed,
                        "timed_out": bool(out.timed_out),
                        "memory_exceeded": bool(out.memory_exceeded),
                        "reported_converged": bool(out.reported_converged),
                        "failure_reason": out.failure_reason if not passed else None,
                        "checker_reasons": chk.reasons[:6],
                        "solver_wall_ms": raw_solver_ms,
                        "scored_solver_wall_ms": scored_solver_ms,
                        "import_resolve_ms": float(inv.import_resolve_ms),
                        "solver_plus_import_ms": raw_solver_imp_ms,
                        "scored_solver_plus_import_ms": scored_solver_imp_ms,
                        "outer_process_wall_ms": raw_outer_ms,
                        "scored_outer_process_wall_ms": scored_outer_ms,
                        "disk_io_load_ms": float(inv.disk_io_load_ms),
                        "peak_rss_mb": float(inv.peak_rss_mb),
                        "watchdog_peak_rss_mb": float(inv.watchdog_peak_rss_mb),
                        "rss_sample_failures": int(inv.rss_sample_failures),
                        "setup_ms": float(out.setup_ms),
                        "assembly_ms": float(out.assembly_ms),
                        "linear_solve_ms": float(out.linear_solve_ms),
                        "residual_ls_ms": float(out.residual_ls_ms),
                        "total_iters": int(out.total_iters),
                        "total_cutbacks": int(out.total_cutbacks),
                        "total_substeps": int(out.total_substeps),
                        "total_ls_evals": int(out.total_ls_evals),
                        "checker_metrics": chk.to_dict(),
                        "extra_meta": out.extra_meta,
                    }
                )

    ref_valid_entries = [e for e in selected_entries if e["reference_valid"]]
    ref_failed_ids = [e["case_id"] for e in selected_entries if not e["reference_valid"]]
    ref_valid_ids = [e["case_id"] for e in ref_valid_entries]

    per_mc: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for mn in methods:
        for e in selected_entries:
            cid = e["case_id"]
            sub = [t for t in raw_trials if t["method"] == mn and t["case_id"] == cid]
            per_mc[(mn, cid)] = {
                "passed_all_repeats": all(t["passed_checker"] for t in sub),
                "median_scored_solver_ms": float(np.median([t["scored_solver_wall_ms"] for t in sub])),
                "median_raw_solver_ms": float(np.median([t["solver_wall_ms"] for t in sub])),
                "median_scored_solver_plus_import_ms": float(np.median([t["scored_solver_plus_import_ms"] for t in sub])),
                "median_scored_outer_ms": float(np.median([t["scored_outer_process_wall_ms"] for t in sub])),
                "median_disk_io_ms": float(np.median([t["disk_io_load_ms"] for t in sub])),
                "median_import_resolve_ms": float(np.median([t["import_resolve_ms"] for t in sub])),
                "max_peak_rss_mb": float(np.max([t["peak_rss_mb"] for t in sub])),
                "mean_iters": float(np.mean([t["total_iters"] for t in sub])),
                "total_cutbacks": int(np.sum([t["total_cutbacks"] for t in sub])),
                "mean_setup_ms": float(np.mean([t["setup_ms"] for t in sub])),
                "mean_assembly_ms": float(np.mean([t["assembly_ms"] for t in sub])),
                "mean_linear_solve_ms": float(np.mean([t["linear_solve_ms"] for t in sub])),
                "mean_residual_ls_ms": float(np.mean([t["residual_ls_ms"] for t in sub])),
                "mean_factorizations": float(np.mean([int((t.get("extra_meta") or {}).get("factorizations", 0)) for t in sub])),
                "mean_factor_reuses": float(np.mean([int((t.get("extra_meta") or {}).get("factor_reuses", 0)) for t in sub])),
                "mean_krylov_iters": float(np.mean([int((t.get("extra_meta") or {}).get("krylov_iters_total", 0)) for t in sub])),
                "total_fallbacks": int(np.sum([int((t.get("extra_meta") or {}).get("fallback_direct_count", 0)) for t in sub])),
            }

    def _agg_subset(mn: str, ids: List[str]) -> Dict[str, Any]:
        if not ids:
            return {"n_cases": 0}
        sm = [per_mc[(mn, cid)]["median_scored_solver_ms"] for cid in ids]
        si = [per_mc[(mn, cid)]["median_scored_solver_plus_import_ms"] for cid in ids]
        om = [per_mc[(mn, cid)]["median_scored_outer_ms"] for cid in ids]
        dm = [per_mc[(mn, cid)]["median_disk_io_ms"] for cid in ids]
        pk = [per_mc[(mn, cid)]["max_peak_rss_mb"] for cid in ids]
        ok = [per_mc[(mn, cid)]["passed_all_repeats"] for cid in ids]
        return {
            "n_cases": len(ids),
            "passed_cases_all_repeats": int(sum(ok)),
            "failed_cases": int(len(ids) - sum(ok)),
            "sum_case_median_solver_ms": float(np.sum(sm)),
            "median_case_solver_ms": float(np.median(sm)),
            "p95_case_solver_ms": float(np.percentile(sm, 95)),
            "sum_case_median_solver_plus_import_ms": float(np.sum(si)),
            "sum_case_median_outer_ms": float(np.sum(om)),
            "median_case_outer_ms": float(np.median(om)),
            "median_disk_io_ms": float(np.median(dm)),
            "max_peak_rss_mb": float(np.max(pk)),
            "mean_iters": float(np.mean([per_mc[(mn, cid)]["mean_iters"] for cid in ids])),
            "mean_setup_ms": float(np.mean([per_mc[(mn, cid)]["mean_setup_ms"] for cid in ids])),
            "mean_assembly_ms": float(np.mean([per_mc[(mn, cid)]["mean_assembly_ms"] for cid in ids])),
            "mean_linear_solve_ms": float(np.mean([per_mc[(mn, cid)]["mean_linear_solve_ms"] for cid in ids])),
            "mean_residual_ls_ms": float(np.mean([per_mc[(mn, cid)]["mean_residual_ls_ms"] for cid in ids])),
            "mean_factorizations": float(np.mean([per_mc[(mn, cid)]["mean_factorizations"] for cid in ids])),
            "mean_factor_reuses": float(np.mean([per_mc[(mn, cid)]["mean_factor_reuses"] for cid in ids])),
            "mean_krylov_iters": float(np.mean([per_mc[(mn, cid)]["mean_krylov_iters"] for cid in ids])),
            "total_fallbacks": int(np.sum([per_mc[(mn, cid)]["total_fallbacks"] for cid in ids])),
        }

    method_summaries: Dict[str, Any] = {}
    tiers_present = sorted(set(e["tier"] for e in ref_valid_entries))
    topos_present = sorted(set(e["topology_kind"] for e in ref_valid_entries))

    for mn in methods:
        overall = _agg_subset(mn, ref_valid_ids)
        timeouts = sum(1 for t in raw_trials if t["method"] == mn and t["reference_valid"] and t["timed_out"])
        mem_exc = sum(1 for t in raw_trials if t["method"] == mn and t["reference_valid"] and t["memory_exceeded"])
        by_tier = {
            tier: _agg_subset(mn, [e["case_id"] for e in ref_valid_entries if e["tier"] == tier])
            for tier in tiers_present
        }
        by_topology = {
            topo: _agg_subset(mn, [e["case_id"] for e in ref_valid_entries if e["topology_kind"] == topo])
            for topo in topos_present
        }
        method_summaries[mn] = {
            **overall,
            "timeout_trials": int(timeouts),
            "memory_exceeded_trials": int(mem_exc),
            "by_tier": by_tier,
            "by_topology": by_topology,
        }

    def _pick_strongest(tier_key: Optional[str]) -> Optional[str]:
        cands = []
        for mn in methods:
            if mn not in eligible_classical:
                continue
            blk = method_summaries[mn] if tier_key is None else method_summaries[mn]["by_tier"].get(tier_key, {})
            if blk.get("n_cases", 0) > 0 and blk.get("failed_cases", 1) == 0:
                cands.append((blk["sum_case_median_solver_ms"], blk["p95_case_solver_ms"], mn))
        cands.sort()
        return cands[0][2] if cands else None

    strongest_overall = _pick_strongest(None)
    strongest_by_tier = {tier: _pick_strongest(tier) for tier in tiers_present}

    def _paired_vs(cand_mn: str, base_by_case: Dict[str, str]) -> Optional[Dict[str, Any]]:
        if not ref_valid_ids or any(cid not in base_by_case for cid in ref_valid_ids):
            return None
        b_s = np.array([per_mc[(base_by_case[cid], cid)]["median_scored_solver_ms"] for cid in ref_valid_ids])
        c_s = np.array([per_mc[(cand_mn, cid)]["median_scored_solver_ms"] for cid in ref_valid_ids])
        b_i = np.array([per_mc[(base_by_case[cid], cid)]["median_scored_solver_plus_import_ms"] for cid in ref_valid_ids])
        c_i = np.array([per_mc[(cand_mn, cid)]["median_scored_solver_plus_import_ms"] for cid in ref_valid_ids])
        b_o = np.array([per_mc[(base_by_case[cid], cid)]["median_scored_outer_ms"] for cid in ref_valid_ids])
        c_o = np.array([per_mc[(cand_mn, cid)]["median_scored_outer_ms"] for cid in ref_valid_ids])
        speedups = b_s / np.maximum(c_s, 1e-9)
        reductions = 1.0 - c_s / np.maximum(b_s, 1e-9)
        imp_red = 1.0 - c_i / np.maximum(b_i, 1e-9)
        outer_red = 1.0 - c_o / np.maximum(b_o, 1e-9)
        return {
            "median_speedup": float(np.median(speedups)),
            "min_speedup": float(np.min(speedups)),
            "max_speedup": float(np.max(speedups)),
            "median_time_reduction": float(np.median(reductions)),
            "min_time_reduction": float(np.min(reductions)),
            "max_time_reduction": float(np.max(reductions)),
            "p95_ratio_solver": float(np.percentile(c_s, 95) / max(float(np.percentile(b_s, 95)), 1e-9)),
            "median_solver_plus_import_reduction": float(np.median(imp_red)),
            "median_outer_time_reduction": float(np.median(outer_red)),
        }

    if strongest_overall is not None:
        base_map_overall = {cid: strongest_overall for cid in ref_valid_ids}
        for mn in methods:
            method_summaries[mn]["paired_vs_strongest_classical"] = {
                "baseline": strongest_overall,
                **(_paired_vs(mn, base_map_overall) or {}),
            }

    if all(v is not None for v in strongest_by_tier.values()) and strongest_by_tier:
        base_map_tier = {e["case_id"]: str(strongest_by_tier[e["tier"]]) for e in ref_valid_entries}
        for mn in methods:
            method_summaries[mn]["paired_vs_best_per_tier_classical"] = {
                "baseline_by_tier": strongest_by_tier,
                **(_paired_vs(mn, base_map_tier) or {}),
            }

    # Clean single-factor decomposition isolating assembly engineering, predictor, and algorithm gains (M9)
    decomposition: Dict[str, Any] = {}
    if "classical_newton_coo_colamd_secant" in methods and "classical_newton_csc_colamd_secant" in methods:
        decomposition["assembly_only_csc_vs_coo"] = _paired_vs(
            "classical_newton_csc_colamd_secant",
            {cid: "classical_newton_coo_colamd_secant" for cid in ref_valid_ids},
        )
    if "classical_newton_csc_colamd_secant" in methods and "classical_newton_csc_colamd_quad" in methods:
        decomposition["predictor_only_quad_vs_secant"] = _paired_vs(
            "classical_newton_csc_colamd_quad",
            {cid: "classical_newton_csc_colamd_secant" for cid in ref_valid_ids},
        )
    if INCUMBENT_NAME in methods and "classical_newton_coo_colamd_secant" in methods:
        decomposition["incumbent_v04_vs_coo_colamd_secant"] = _paired_vs(
            INCUMBENT_NAME,
            {cid: "classical_newton_coo_colamd_secant" for cid in ref_valid_ids},
        )
    if INCUMBENT_NAME in methods and "classical_newton_csc_colamd_quad" in methods:
        decomposition["incumbent_v04_vs_csc_colamd_quad"] = _paired_vs(
            INCUMBENT_NAME,
            {cid: "classical_newton_csc_colamd_quad" for cid in ref_valid_ids},
        )
    if INCUMBENT_NAME in methods and strongest_overall is not None:
        decomposition["incumbent_v04_vs_strongest_classical"] = method_summaries[INCUMBENT_NAME].get(
            "paired_vs_strongest_classical"
        )
    if INCUMBENT_NAME in methods and "paired_vs_best_per_tier_classical" in method_summaries[INCUMBENT_NAME]:
        decomposition["incumbent_v04_vs_best_per_tier_classical"] = method_summaries[INCUMBENT_NAME].get(
            "paired_vs_best_per_tier_classical"
        )

    per_case_table: List[Dict[str, Any]] = []
    for e in selected_entries:
        cid = e["case_id"]
        per_case_table.append(
            {
                "case_id": cid,
                "tier": e["tier"],
                "family": e["family"],
                "topology_kind": e["topology_kind"],
                "n_free_dofs": int(e["quality_report"]["n_free_dofs"]),
                "n_tets": int(e["quality_report"]["n_tets"]),
                "reference_valid": bool(e["reference_valid"]),
                "methods": {mn: per_mc[(mn, cid)] for mn in methods},
            }
        )

    lock_path = m_dir / "g0_protection_lock.json"
    lock_sha = json.loads(lock_path.read_text(encoding="utf-8")).get("lock_sha256") if lock_path.exists() else None

    return {
        "schema_version": SCHEMA_VERSION_V05_G0,
        "scope": "DEVELOPMENT_ONLY_NO_HOLDOUT",
        "certification_mode": "CERTIFIED_G0" if strict_certification else "DIAGNOSTIC_ONLY",
        "machine": machine_metadata(settings.num_threads),
        "worker_threadpool_info": worker_tp_snapshot,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "protection_lock_sha256": lock_sha,
        "repeats": int(repeats),
        "warmup": int(warmup),
        "order_seed": int(order_seed),
        "total_selected_cases": len(selected_entries),
        "reference_valid_cases": len(ref_valid_ids),
        "reference_failed_case_ids": ref_failed_ids,
        "strongest_valid_classical_baseline": strongest_overall,
        "strongest_valid_classical_by_tier": strongest_by_tier,
        "speedup_decomposition": decomposition,
        "methods": method_summaries,
        "per_case": per_case_table,
        "raw_trials": raw_trials,
    }
