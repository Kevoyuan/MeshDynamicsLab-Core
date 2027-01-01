"""Optional process isolation for the complete CLI solve/check/export operation.

The wall deadline covers the child lifetime. RSS is sampled and (when available) checked against
the process's high-water mark; it is not an operating-system enforced allocation quota.
No unverified staged output is published by this module.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def peak_rss_mib():
    """OS-reported process peak RSS; None where not available."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / (1024**2 if sys.platform == "darwin" else 1024)
    except ImportError:
        try:
            import psutil
            value = getattr(psutil.Process().memory_info(), "peak_wset", None)
            return None if value is None else value / 1024**2
        except (ImportError, OSError):
            return None


def guarded_solve(args, fail, emit):
    timeout = args.hard_timeout_s
    rss_cap = args.hard_rss_cap_mib
    for value in (timeout, rss_cap):
        if value is not None and (not math.isfinite(value) or value <= 0):
            return fail("invalid_watchdog_limits")
    psutil = None
    if rss_cap is not None:
        try:
            import psutil
        except ImportError:
            return fail("rss_watchdog_requires_meshdynamics_guard_extra")
    target = Path(args.out_dir)
    sol = target / "solution.npz"
    report = target / "verification.json"
    if sol.exists() or report.exists():
        return fail("refusing_to_overwrite_existing_output")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mesh-guard-", dir=target.parent) as tmp:
        stage = Path(tmp)
        stage_out = stage / "run"
        cmd = [sys.executable, "-m", "meshdynamics.engineering.cli", "solve",
               "--problem", str(Path(args.problem).resolve()), "--out-dir", str(stage_out),
               "--method", args.method]
        for flag, value in (
            ("--backend", getattr(args, "backend", None)),
            ("--timeout-s", args.timeout_s),
            ("--memory-cap-mb", args.memory_cap_mb),
            ("--threads", args.threads),
        ):
            if value is not None:
                cmd.extend([flag, str(value)])
        started = time.monotonic()
        observed = 0.0
        samples = 0
        failure = None
        with (stage / "stdout.log").open("wb") as stdout, (stage / "stderr.log").open("wb") as stderr:
            env = dict(os.environ)
            # Works both from a source-only checkout and an installed wheel.
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (
                str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH"))))
            proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env)
            try:
                monitor = None
                if psutil is not None:
                    try:
                        monitor = psutil.Process(proc.pid)
                    except psutil.NoSuchProcess:
                        pass
                while True:
                    if timeout is not None and time.monotonic() - started > timeout:
                        failure = "hard_wall_timeout"
                        break
                    if proc.poll() is not None:
                        break
                    if monitor is not None:
                        try:
                            # This worker performs numerical operations in one process (BLAS threads).
                            rss = monitor.memory_info().rss / 1024**2
                            samples += 1
                            observed = max(observed, rss)
                            if observed > rss_cap:
                                failure = "sampled_rss_cap_exceeded"
                                break
                        except psutil.NoSuchProcess:
                            continue
                        except psutil.Error:
                            failure = "rss_watchdog_measurement_failed"
                            break
                    time.sleep(.02)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
        elapsed = (time.monotonic() - started) * 1000
        stats = {"child_wall_ms": elapsed, "hard_timeout_s": timeout,
                 "rss_watchdog_cap_mib": rss_cap, "sampled_peak_rss_mib": observed if samples else None,
                 "rss_samples": samples, "rss_policy": "sampled_not_os_enforced"}
        if failure is not None:
            return fail(failure, resources=stats)
        try:
            payload = json.loads((stage / "stdout.log").read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return fail("guarded_worker_failed", resources=stats, returncode=proc.returncode)
        hwm = payload.get("process_peak_rss_mib")
        if rss_cap is not None:
            if samples == 0 and hwm is None:
                return fail("rss_watchdog_measurement_unavailable", resources=stats)
            if hwm is not None and hwm > rss_cap:
                return fail("sampled_rss_cap_exceeded", resources=stats)
        payload["resources"] = stats
        if proc.returncode != 0 or payload.get("status") != "passed":
            emit(payload)
            return 2
        try:
            from ..general_mesh_research.contract import sha256_file

            staged_solution = stage_out / "solution.npz"
            if sha256_file(staged_solution) != payload["solution"]["sha256"]:
                return fail("guarded_solution_sha256_mismatch", resources=stats)
            if sha256_file(args.problem) != payload["problem"]["sha256"]:
                return fail("problem_changed_during_guarded_solve", resources=stats)
            # Stage on the destination filesystem. Exclusive hard-link publication never clobbers.
            payload["solution"]["path"] = str(sol)
            payload["problem"]["path"] = str(args.problem)
            staged_report = stage / "final-verification.json"
            staged_report.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)+"\n",
                                     encoding="utf-8")
            target.mkdir(parents=True, exist_ok=True)
            os.link(staged_solution, sol)
            try:
                os.link(staged_report, report)
            except OSError:
                # Remove only our own link; do not touch an unrelated existing file.
                if sol.exists() and os.path.samefile(sol, staged_solution):
                    sol.unlink()
                raise
        except (OSError, KeyError, ValueError) as exc:
            return fail(f"guarded_publication_failed:{exc}", resources=stats)
        emit(payload)
        return 0
