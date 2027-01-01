"""Optional process isolation for the complete CLI solve/check/export operation.

The wall deadline covers the launched worker tree lifetime. When ``psutil`` (the ``guard``
extra) is installed, RSS is sampled recursively across the launched process tree (root launcher
plus descendants, e.g. Windows ``uv``/``venv`` wrapper -> real Python interpreter) and checked
against both the sampled tree peak and the worker's reported OS high-water mark. It is a
sampled watchdog, not an operating-system enforced allocation quota.

On timeout, RSS cap violation, or interruption, only verified processes belonging to the
launched worker tree (matched by ``(pid, create_time)``) are terminated/killed. If ``psutil``
is unavailable on timeout-only runs, POSIX falls back to process-group termination while
Windows can only terminate the direct child handle (reported explicitly in telemetry; no
claim of wrapper-descendant termination without ``psutil``).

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


def _safe_create_time(proc_obj: Any, psutil_mod: Any) -> Tuple[Optional[float], bool]:
    """Return (create_time, alive). Never raises on exited/zombie processes."""
    try:
        return float(proc_obj.create_time()), True
    except (psutil_mod.NoSuchProcess, psutil_mod.ZombieProcess):
        return None, False
    except psutil_mod.Error:
        return None, True


class _ProcessTreeTracker:
    """Tracks a launched worker process and its recursive descendants by (pid, create_time).

    Only processes verified against their recorded ``create_time`` are ever sampled or
    terminated, preventing PID-reuse collisions and interference with unrelated processes.
    """

    def __init__(self, root_pid: int, psutil_mod: Any) -> None:
        self.root_pid = int(root_pid)
        self.psutil = psutil_mod
        self.self_pid = int(os.getpid())
        # pid -> (psutil.Process, recorded_create_time)
        self.known: Dict[int, Tuple[Any, Optional[float]]] = {}
        if psutil_mod is not None:
            self._register_pid(self.root_pid)

    def _register_proc(self, proc_obj: Any) -> None:
        pid = int(proc_obj.pid)
        if pid == self.self_pid:
            return
        if pid in self.known:
            return
        ct, alive = _safe_create_time(proc_obj, self.psutil)
        if alive:
            self.known[pid] = (proc_obj, ct)

    def _register_pid(self, pid: int) -> None:
        if pid == self.self_pid or pid in self.known:
            return
        try:
            proc_obj = self.psutil.Process(pid)
        except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess, self.psutil.Error):
            return
        self._register_proc(proc_obj)

    def _identity_matches(self, proc_obj: Any, expected_ct: Optional[float]) -> bool:
        if int(proc_obj.pid) == self.self_pid:
            return False
        if expected_ct is None:
            return True
        ct_now, alive = _safe_create_time(proc_obj, self.psutil)
        if not alive:
            return False
        if ct_now is None:
            return True
        return abs(ct_now - expected_ct) <= 1.0e-3

    def refresh(self) -> List[Tuple[Any, Optional[float]]]:
        """Discover any new descendants across all currently live tracked processes."""
        if self.psutil is None:
            return []
        if self.root_pid not in self.known:
            self._register_pid(self.root_pid)

        # Iteratively expand from all tracked processes so grandchildren remain tracked even if
        # an intermediate wrapper process exits before its child.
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
            if not self._identity_matches(proc_obj, expected_ct):
                continue
            try:
                children = proc_obj.children(recursive=True)
            except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
                continue
            except self.psutil.Error:
                continue
            for child in children:
                cpid = int(child.pid)
                if cpid == self.self_pid:
                    continue
                if cpid not in self.known:
                    self._register_proc(child)
                    if cpid in self.known:
                        queue.append(cpid)

        live: List[Tuple[Any, Optional[float]]] = []
        for pid, (proc_obj, expected_ct) in list(self.known.items()):
            if not self._identity_matches(proc_obj, expected_ct):
                continue
            try:
                if proc_obj.is_running():
                    live.append((proc_obj, expected_ct))
            except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
                continue
            except self.psutil.Error:
                live.append((proc_obj, expected_ct))
        return live

    def sample_tree_rss_mib(self) -> Tuple[Optional[float], int, bool]:
        """Sample aggregate RSS (MiB) across root + all live descendants.

        Returns ``(total_rss_mib, measured_count, measurement_error)``.
        Transient ``NoSuchProcess`` / ``ZombieProcess`` races are ignored cleanly; non-transient
        ``psutil.Error`` (e.g. ``AccessDenied``) sets ``measurement_error=True`` to fail closed.
        """
        if self.psutil is None:
            return None, 0, True
        live = self.refresh()
        total_bytes = 0
        measured = 0
        had_error = False
        for proc_obj, expected_ct in live:
            if not self._identity_matches(proc_obj, expected_ct):
                continue
            try:
                info = proc_obj.memory_info()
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
        """Terminate and kill ONLY the launched worker tree; returns count of surviving tracked procs."""
        if self.psutil is not None:
            # Capture any late-spawned descendants before signalling root.
            for _pass in range(2):
                live_pairs = self.refresh()
                # Signal descendants first, root last, so wrappers cannot respawn before teardown.
                live_pairs.sort(key=lambda pair: 1 if int(pair[0].pid) == self.root_pid else 0)
                targets: List[Any] = []
                for proc_obj, expected_ct in live_pairs:
                    if not self._identity_matches(proc_obj, expected_ct):
                        continue
                    targets.append(proc_obj)
                    try:
                        proc_obj.terminate()
                    except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
                        pass
                    except self.psutil.Error:
                        pass
                if targets:
                    _gone, alive = self.psutil.wait_procs(targets, timeout=0.35)
                    for proc_obj in alive:
                        entry = self.known.get(int(proc_obj.pid))
                        if entry is not None and not self._identity_matches(proc_obj, entry[1]):
                            continue
                        try:
                            proc_obj.kill()
                        except (self.psutil.NoSuchProcess, self.psutil.ZombieProcess):
                            pass
                        except self.psutil.Error:
                            pass
                    if alive:
                        self.psutil.wait_procs(alive, timeout=1.5)
            # Final root wait & survivor count.
            if root_popen.poll() is None:
                try:
                    root_popen.kill()
                except OSError:
                    pass
            try:
                root_popen.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            remaining = [
                p for p, ct in self.refresh() if self._identity_matches(p, ct)
            ]
            return len(remaining)

        # Fallback path when psutil is not installed.
        if used_new_session and os.name == "posix":
            try:
                os.killpg(root_popen.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            except OSError:
                pass
            try:
                root_popen.wait(timeout=0.35)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(root_popen.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except OSError:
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
                            live = tracker.refresh()
                            if live:
                                max_tree_procs = max(max_tree_procs, len(live))
                    time.sleep(0.02)
            finally:
                if failure is not None or proc.poll() is None:
                    survivors = tracker.terminate_tree(proc, used_new_session=use_new_session)
                else:
                    # Normal exit: ensure any lingering descendant spawned by a wrapper is cleaned up.
                    if psutil is not None and tracker.refresh():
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
