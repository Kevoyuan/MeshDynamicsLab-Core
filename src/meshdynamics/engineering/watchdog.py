"""Optional process isolation for the complete CLI solve/check/export operation.

The wall deadline covers the launched worker tree lifetime. When ``psutil`` (the ``guard``
extra) is installed, RSS is sampled recursively across the launched process tree (root launcher
plus descendants, e.g. Windows ``uv``/``venv`` wrapper -> real Python interpreter) and checked
against both the sampled tree peak and the worker's reported OS high-water mark. It is a
sampled watchdog, not an operating-system enforced allocation quota.

On timeout, RSS cap violation, or interruption, only freshly identity-verified processes
belonging to the launched worker tree (matched by ``(pid, create_time)`` via a fresh
``psutil.Process`` lookup and ``is_running()``) are signalled, alongside direct cleanup of the
launched ``Popen`` handle. Unverified descendants are never signalled, non-transient discovery
errors (such as ``AccessDenied``) fail closed, and surviving descendants after worker exit
prevent artifact publication.

If ``psutil`` is unavailable on timeout-only runs, POSIX falls back to process-group
termination while Windows can only terminate the direct child handle (reported explicitly in
telemetry; no claim of wrapper-descendant termination without ``psutil``).

No unverified staged output is published by this module.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def peak_rss_mib() -> Optional[float]:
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


def _try_import_psutil() -> Any:
    try:
        import psutil

        return psutil
    except ImportError:
        return None


def _valid_create_time(value: Any) -> Optional[float]:
    if isinstance(value, (bool, str, bytes)) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    return val if math.isfinite(val) else None


class _ProcessTreeTracker:
    """Tracks a launched worker process and its recursive descendants by verified (pid, create_time).

    Every identity check re-reads ``create_time()`` via a fresh ``psutil.Process(pid)`` instance
    (avoiding stale cached timestamps on reused PIDs) and checks ``is_running()``. Unverified
    descendants (unknown or mismatched ``create_time``) are never sampled or signalled.
    Non-transient ``psutil.Error`` (e.g. ``AccessDenied``) is propagated so callers fail closed.
    """

    def __init__(self, root_pid: int, psutil_mod: Any) -> None:
        self.root_pid = int(root_pid)
        self.psutil = psutil_mod
        self.self_pid = int(os.getpid())
        # pid -> (psutil.Process, verified finite create_time)
        self.known: Dict[int, Tuple[Any, float]] = {}
        self.init_discovery_error = False
        self.unverified_descendants_seen = False
        if psutil_mod is not None:
            self.init_discovery_error = self._register_pid(self.root_pid)

    def _fresh_create_time(self, pid: int) -> Tuple[Optional[Any], Optional[float], str]:
        """Look up a fresh Process handle and uncached create_time.

        Returns ``(fresh_proc, create_time, status)`` where ``status`` is one of:
        ``"ok"``, ``"gone"`` (transient exit), or ``"error"`` (non-transient / unknown identity).
        """
        try:
            fresh = self.psutil.Process(pid)
            ct = _valid_create_time(fresh.create_time())
        except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
            return None, None, "gone"
        except self.psutil.Error:
            return None, None, "error"
        if ct is None:
            return None, None, "error"
        return fresh, ct, "ok"

    def _register_proc(self, proc_obj: Any) -> bool:
        """Register a process only if it has a valid finite create_time. Returns True on non-transient error."""
        pid = int(proc_obj.pid)
        if pid == self.self_pid or pid in self.known:
            return False
        fresh, ct, status = self._fresh_create_time(pid)
        if status == "gone":
            return False
        if status != "ok" or fresh is None or ct is None:
            return True
        self.known[pid] = (fresh, ct)
        return False

    def _register_pid(self, pid: int) -> bool:
        """Register a PID with verified identity. Returns True on non-transient discovery error."""
        if pid == self.self_pid or pid in self.known:
            return False
        fresh, ct, status = self._fresh_create_time(pid)
        if status == "gone":
            return False
        if status != "ok" or fresh is None or ct is None:
            return True
        self.known[pid] = (fresh, ct)
        return False

    def _verify_live_identity(self, pid: int, proc_obj: Any, expected_ct: Optional[float]) -> Tuple[Optional[Any], str]:
        """Verify a tracked process is still the exact same live OS process.

        Never returns verified if ``expected_ct`` is unknown, ``is_running()`` is False, or a
        fresh ``psutil.Process(pid).create_time()`` lookup fails or differs.
        Returns ``(fresh_proc_or_none, status)`` in ``{"match", "gone", "mismatch", "error"}``.
        """
        if pid == self.self_pid:
            return None, "mismatch"
        exp = _valid_create_time(expected_ct)
        if exp is None:
            return None, "mismatch"
        try:
            if not proc_obj.is_running():
                return None, "gone"
        except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
            return None, "gone"
        except self.psutil.Error:
            return None, "error"

        fresh, ct_now, status = self._fresh_create_time(pid)
        if status == "gone":
            return None, "gone"
        if status != "ok" or fresh is None or ct_now is None:
            return None, "error"
        if abs(ct_now - exp) > 1.0e-3:
            return None, "mismatch"
        try:
            if not fresh.is_running():
                return None, "gone"
        except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
            return None, "gone"
        except self.psutil.Error:
            return None, "error"
        return fresh, "match"

    def refresh(self) -> Tuple[List[Tuple[Any, float]], bool]:
        """Discover descendants across all live verified tracked processes.

        Returns ``(live_verified_pairs, discovery_error)``.
        Transient ``NoSuchProcess`` / ``ZombieProcess`` exits are ignored; non-transient
        ``psutil.Error`` (e.g. ``AccessDenied``) or unknown ``create_time`` sets
        ``discovery_error=True`` so callers fail closed instead of silently omitting descendants.
        """
        if self.psutil is None:
            return [], True

        discovery_error = bool(self.init_discovery_error)
        if self.root_pid not in self.known:
            if self._register_pid(self.root_pid):
                discovery_error = True

        # Expand recursively across all tracked processes so grandchildren remain tracked even
        # if an intermediate wrapper exits before its child.
        visited: set[int] = set()
        queue = list(self.known.keys())
        while queue:
            pid = queue.pop(0)
            if pid in visited:
                continue
            visited.add(pid)
            entry = self.known.get(pid)
            if entry is None:
                continue
            proc_obj, expected_ct = entry
            fresh, vstatus = self._verify_live_identity(pid, proc_obj, expected_ct)
            if vstatus == "error":
                discovery_error = True
                continue
            if vstatus != "match" or fresh is None:
                continue
            try:
                children = fresh.children(recursive=True)
            except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
                continue
            except self.psutil.Error:
                discovery_error = True
                self.unverified_descendants_seen = True
                continue
            for child in children:
                cpid = int(child.pid)
                if cpid == self.self_pid:
                    continue
                if cpid not in self.known:
                    if self._register_proc(child):
                        discovery_error = True
                        self.unverified_descendants_seen = True
                    elif cpid in self.known:
                        queue.append(cpid)

        live: List[Tuple[Any, float]] = []
        for pid, (proc_obj, expected_ct) in list(self.known.items()):
            fresh, vstatus = self._verify_live_identity(pid, proc_obj, expected_ct)
            if vstatus == "error":
                discovery_error = True
                continue
            if vstatus == "match" and fresh is not None:
                live.append((fresh, expected_ct))
        return live, discovery_error

    def sample_tree_rss_mib(self) -> Tuple[Optional[float], int, bool]:
        """Sample aggregate RSS (MiB) across root + all verified live descendants.

        Returns ``(total_rss_mib, measured_count, measurement_error)``.
        Fails closed (``measurement_error=True``) on any non-transient discovery or memory
        inspection error so descendants are never silently omitted from the RSS cap check.
        """
        if self.psutil is None:
            return None, 0, True
        live, discovery_error = self.refresh()
        if discovery_error:
            return None, 0, True
        total_bytes = 0
        measured = 0
        had_error = False
        for proc_obj, expected_ct in live:
            pid = int(proc_obj.pid)
            fresh, vstatus = self._verify_live_identity(pid, proc_obj, expected_ct)
            if vstatus == "error":
                had_error = True
                continue
            if vstatus != "match" or fresh is None:
                continue
            try:
                info = fresh.memory_info()
                rss = int(info.rss)
            except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
                continue
            except self.psutil.Error:
                had_error = True
                continue
            if rss >= 0:
                total_bytes += rss
                measured += 1
        if had_error:
            return None, measured, True
        if measured == 0:
            return None, 0, False
        return float(total_bytes) / float(1024**2), measured, False

    def terminate_tree(self, root_popen: subprocess.Popen, *, used_new_session: bool = False) -> int:
        """Terminate and kill ONLY verified launched-tree processes + direct Popen root handle.

        Never signals an unverified descendant. Returns count of surviving verified processes
        (plus 1 if ``root_popen`` failed to exit or post-teardown discovery failed while root
        tree verification could not confirm zero survivors).
        """
        if self.psutil is not None:
            for _pass in range(2):
                live_pairs, _disc_err = self.refresh()
                # Signal verified descendants first, root last, so wrappers cannot respawn.
                live_pairs.sort(key=lambda pair: 1 if int(pair[0].pid) == self.root_pid else 0)
                targets: List[Tuple[Any, float]] = []
                for proc_obj, expected_ct in live_pairs:
                    pid = int(proc_obj.pid)
                    fresh, vstatus = self._verify_live_identity(pid, proc_obj, expected_ct)
                    if vstatus != "match" or fresh is None:
                        continue
                    targets.append((fresh, expected_ct))
                    try:
                        fresh.terminate()
                    except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
                        pass
                    except self.psutil.Error:
                        pass
                if targets:
                    _gone, alive = self.psutil.wait_procs([p for p, _ct in targets], timeout=0.35)
                    for proc_obj in alive:
                        pid = int(proc_obj.pid)
                        entry = self.known.get(pid)
                        if entry is None:
                            continue
                        fresh, vstatus = self._verify_live_identity(pid, entry[0], entry[1])
                        if vstatus != "match" or fresh is None:
                            continue
                        try:
                            fresh.kill()
                        except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
                            pass
                        except self.psutil.Error:
                            pass
                    if alive:
                        self.psutil.wait_procs(alive, timeout=1.5)

            # Always retain direct Popen handle cleanup regardless of psutil identity status.
            if root_popen.poll() is None:
                try:
                    root_popen.terminate()
                except OSError:
                    pass
                try:
                    root_popen.wait(timeout=0.35)
                except subprocess.TimeoutExpired:
                    pass
            if root_popen.poll() is None:
                try:
                    root_popen.kill()
                except OSError:
                    pass
            try:
                root_popen.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass

            remaining, final_disc_err = self.refresh()
            survivors = len(remaining)
            if root_popen.poll() is None:
                survivors = max(survivors, 1)
            if final_disc_err or self.unverified_descendants_seen:
                survivors = max(survivors, 1)
            return survivors

        # Fallback path when psutil is not installed.
        if used_new_session and os.name == "posix":
            try:
                os.killpg(root_popen.pid, signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass
            try:
                root_popen.wait(timeout=0.35)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(root_popen.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass

        if root_popen.poll() is None:
            try:
                root_popen.kill()
            except OSError:
                pass
        try:
            root_popen.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
        return 0 if root_popen.poll() is not None else 1


def guarded_solve(args, fail, emit):
    timeout = args.hard_timeout_s
    rss_cap = args.hard_rss_cap_mib
    for value in (timeout, rss_cap):
        if value is not None and (not math.isfinite(value) or value <= 0):
            return fail("invalid_watchdog_limits")

    psutil = _try_import_psutil()
    if rss_cap is not None and psutil is None:
        return fail("rss_watchdog_requires_meshdynamics_guard_extra")

    target = Path(args.out_dir)
    sol = target / "solution.npz"
    report = target / "verification.json"
    if sol.exists() or report.exists():
        return fail("refusing_to_overwrite_existing_output")
    target.parent.mkdir(parents=True, exist_ok=True)

    use_new_session = bool(os.name == "posix" and psutil is None)
    if psutil is not None:
        tree_term_policy = "psutil_process_tree"
    elif use_new_session:
        tree_term_policy = "posix_process_group"
    else:
        tree_term_policy = "root_only_psutil_unavailable"

    outcome: Tuple[str, Any] = ("fail", ("guarded_worker_failed", {}))

    with tempfile.TemporaryDirectory(prefix="mesh-guard-", dir=target.parent) as tmp:
        stage = Path(tmp)
        stage_out = stage / "run"
        cmd = [
            sys.executable,
            "-m",
            "meshdynamics.engineering.cli",
            "solve",
            "--problem",
            str(Path(args.problem).resolve()),
            "--out-dir",
            str(stage_out),
            "--method",
            args.method,
        ]
        for flag, value in (
            ("--backend", getattr(args, "backend", None)),
            ("--gpu-variant", getattr(args, "gpu_variant", None)),
            ("--geometry", getattr(args, "geometry", None)),
            ("--timeout-s", args.timeout_s),
            ("--memory-cap-mb", args.memory_cap_mb),
            ("--threads", args.threads),
        ):
            if value is not None:
                cmd.extend([flag, str(value)])

        started = time.monotonic()
        observed = 0.0
        samples = 0
        max_tree_procs = 0
        failure: Optional[str] = None
        survivors = 0

        with (stage / "stdout.log").open("wb") as stdout, (stage / "stderr.log").open("wb") as stderr:
            env = dict(os.environ)
            # Works both from a source-only checkout and an installed wheel.
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH")))
            )
            popen_kwargs: Dict[str, Any] = {"stdout": stdout, "stderr": stderr, "env": env}
            if use_new_session:
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(cmd, **popen_kwargs)
            tracker = _ProcessTreeTracker(proc.pid, psutil)
            try:
                while True:
                    if timeout is not None and time.monotonic() - started > timeout:
                        failure = "hard_wall_timeout"
                        break
                    if proc.poll() is not None:
                        break
                    if psutil is not None:
                        if rss_cap is not None:
                            rss_mib, measured, had_err = tracker.sample_tree_rss_mib()
                            if had_err:
                                failure = "rss_watchdog_measurement_failed"
                                break
                            if rss_mib is not None and measured > 0:
                                samples += 1
                                observed = max(observed, rss_mib)
                                max_tree_procs = max(max_tree_procs, measured)
                                if observed > rss_cap:
                                    failure = "sampled_rss_cap_exceeded"
                                    break
                        else:
                            # Timeout-only path still tracks descendants so wrapper children
                            # are reliably terminated if the wall deadline fires.
                            live, _disc_err = tracker.refresh()
                            if live:
                                max_tree_procs = max(max_tree_procs, len(live))
                    time.sleep(0.02)
            finally:
                if failure is not None or proc.poll() is None:
                    survivors = tracker.terminate_tree(proc, used_new_session=use_new_session)
                else:
                    # Normal exit: ensure no lingering descendants survive before publishing.
                    if psutil is not None:
                        live_after, disc_err_after = tracker.refresh()
                        if live_after or disc_err_after or tracker.unverified_descendants_seen:
                            survivors = tracker.terminate_tree(proc, used_new_session=use_new_session)
                    proc.wait()

        elapsed = (time.monotonic() - started) * 1000.0
        stats: Dict[str, Any] = {
            "child_wall_ms": elapsed,
            "hard_timeout_s": timeout,
            "rss_watchdog_cap_mib": rss_cap,
            "sampled_peak_rss_mib": observed if samples else None,
            "sampled_tree_peak_rss_mib": observed if samples else None,
            "worker_peak_rss_mib": None,
            "max_tree_processes": max_tree_procs if max_tree_procs > 0 else None,
            "rss_samples": samples,
            "rss_policy": "sampled_process_tree_not_os_enforced",
            "tree_termination_policy": tree_term_policy,
            "tree_termination_survivors": int(survivors),
        }

        if failure is not None:
            outcome = ("fail", (failure, {"resources": stats}))
        elif survivors > 0:
            # Fail closed if any descendant could not be confirmed terminated after worker exit.
            outcome = ("fail", ("guarded_worker_tree_survivors", {"resources": stats}))
        else:
            try:
                payload = json.loads((stage / "stdout.log").read_text(encoding="utf-8"))
            except (ValueError, OSError):
                outcome = ("fail", ("guarded_worker_failed", {"resources": stats, "returncode": proc.returncode}))
            else:
                hwm = payload.get("process_peak_rss_mib")
                stats["worker_peak_rss_mib"] = hwm
                if rss_cap is not None and samples == 0 and hwm is None:
                    outcome = ("fail", ("rss_watchdog_measurement_unavailable", {"resources": stats}))
                elif rss_cap is not None and (
                    (hwm is not None and hwm > rss_cap) or (samples > 0 and observed > rss_cap)
                ):
                    outcome = ("fail", ("sampled_rss_cap_exceeded", {"resources": stats}))
                else:
                    payload["resources"] = stats
                    if proc.returncode != 0 or payload.get("status") != "passed":
                        outcome = ("emit_fail", payload)
                    else:
                        try:
                            from ..general_mesh_research.contract import sha256_file

                            staged_solution = stage_out / "solution.npz"
                            if sha256_file(staged_solution) != payload["solution"]["sha256"]:
                                outcome = ("fail", ("guarded_solution_sha256_mismatch", {"resources": stats}))
                            elif sha256_file(args.problem) != payload["problem"]["sha256"]:
                                outcome = ("fail", ("problem_changed_during_guarded_solve", {"resources": stats}))
                            else:
                                # Stage on destination filesystem; exclusive hard-link never clobbers.
                                payload["solution"]["path"] = str(sol)
                                payload["problem"]["path"] = str(args.problem)
                                staged_report = stage / "final-verification.json"
                                staged_report.write_text(
                                    json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                    encoding="utf-8",
                                )
                                target.mkdir(parents=True, exist_ok=True)
                                os.link(staged_solution, sol)
                                try:
                                    os.link(staged_report, report)
                                except OSError:
                                    if sol.exists() and os.path.samefile(sol, staged_solution):
                                        sol.unlink()
                                    raise
                                outcome = ("emit_ok", payload)
                        except (OSError, KeyError, ValueError) as exc:
                            outcome = ("fail", (f"guarded_publication_failed:{exc}", {"resources": stats}))

    kind, data = outcome
    if kind == "emit_ok":
        emit(data)
        return 0
    if kind == "emit_fail":
        emit(data)
        return 2
    err_msg, extra = data
    return fail(err_msg, **extra)
