"""Tests for recursive process-tree RSS sampling and tree termination in engineering/watchdog.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from meshdynamics.engineering import cli as fem_cli
from meshdynamics.engineering import watchdog as wd


# --- Mocked psutil process-tree unit tests (CI-safe on all platforms) ---------


class _FakePsutilError(Exception):
    pass


class _FakeNoSuchProcess(_FakePsutilError):
    pass


class _FakeZombieProcess(_FakeNoSuchProcess):
    pass


class _FakeAccessDenied(_FakePsutilError):
    pass


class _FakeProc:
    def __init__(
        self,
        pid: int,
        create_time: float | None,
        rss_bytes: int,
        *,
        children: list | None = None,
        ignore_terminate: bool = False,
        ignore_kill: bool = False,
        rss_exc: Exception | None = None,
        children_exc: Exception | None = None,
        create_time_exc: Exception | None = None,
    ) -> None:
        self.pid = pid
        self._ct = create_time
        self._rss = rss_bytes
        self._children = list(children or [])
        self._ignore_terminate = ignore_terminate
        self._ignore_kill = ignore_kill
        self._rss_exc = rss_exc
        self._children_exc = children_exc
        self._create_time_exc = create_time_exc
        self.alive = True
        self.terminated = False
        self.killed = False

    def create_time(self):
        if not self.alive:
            raise _FakeNoSuchProcess(self.pid)
        if self._create_time_exc is not None:
            raise self._create_time_exc
        return self._ct

    def is_running(self) -> bool:
        return self.alive

    def children(self, recursive: bool = True):
        if not self.alive:
            raise _FakeNoSuchProcess(self.pid)
        if self._children_exc is not None:
            raise self._children_exc
        out = []
        for c in self._children:
            if c.alive:
                out.append(c)
                if recursive:
                    out.extend(c.children(recursive=True))
        return out

    def memory_info(self):
        if not self.alive:
            raise _FakeNoSuchProcess(self.pid)
        if self._rss_exc is not None:
            raise self._rss_exc
        return SimpleNamespace(rss=self._rss)

    def terminate(self) -> None:
        if not self.alive:
            raise _FakeNoSuchProcess(self.pid)
        self.terminated = True
        if not self._ignore_terminate:
            self.alive = False

    def kill(self) -> None:
        if not self.alive:
            raise _FakeNoSuchProcess(self.pid)
        self.killed = True
        if not self._ignore_kill:
            self.alive = False


def _fake_psutil(proc_map: dict[int, _FakeProc]):
    def _Process(pid: int):
        p = proc_map.get(pid)
        if p is None or not p.alive:
            raise _FakeNoSuchProcess(pid)
        return p

    def _wait_procs(procs, timeout=None):
        gone = [p for p in procs if not p.alive]
        alive = [p for p in procs if p.alive]
        return gone, alive

    return SimpleNamespace(
        Process=_Process,
        wait_procs=_wait_procs,
        Error=_FakePsutilError,
        NoSuchProcess=_FakeNoSuchProcess,
        ZombieProcess=_FakeZombieProcess,
        AccessDenied=_FakeAccessDenied,
    )


class _FakePopen:
    def __init__(self, root: _FakeProc):
        self.pid = root.pid
        self._root = root

    def poll(self):
        return None if self._root.alive else 0

    def terminate(self):
        self._root.terminated = True
        if not self._root._ignore_terminate:
            self._root.alive = False

    def kill(self):
        self._root.alive = False
        self._root.killed = True

    def wait(self, timeout=None):
        return 0


def test_mocked_tree_aggregates_launcher_child_and_grandchild_rss():
    mib = 1024**2
    grandchild = _FakeProc(300, 100.2, 40 * mib)
    worker = _FakeProc(200, 100.1, 200 * mib, children=[grandchild])
    launcher = _FakeProc(100, 100.0, 6 * mib, children=[worker])
    unrelated = _FakeProc(999, 50.0, 500 * mib)
    ps = _fake_psutil({100: launcher, 200: worker, 300: grandchild, 999: unrelated})

    tracker = wd._ProcessTreeTracker(100, ps)
    rss_mib, measured, had_err = tracker.sample_tree_rss_mib()
    assert had_err is False
    assert measured == 3
    assert rss_mib == pytest.approx(246.0)
    assert 999 not in tracker.known


def test_mocked_tree_handles_transient_exit_and_fails_closed_on_access_denied():
    mib = 1024**2
    exiting_child = _FakeProc(201, 100.1, 50 * mib, rss_exc=_FakeNoSuchProcess(201))
    worker = _FakeProc(200, 100.1, 120 * mib)
    launcher = _FakeProc(100, 100.0, 6 * mib, children=[worker, exiting_child])
    ps = _fake_psutil({100: launcher, 200: worker, 201: exiting_child})

    tracker = wd._ProcessTreeTracker(100, ps)
    rss_mib, measured, had_err = tracker.sample_tree_rss_mib()
    assert had_err is False
    assert measured == 2
    assert rss_mib == pytest.approx(126.0)

    # Non-transient AccessDenied MUST fail closed.
    worker._rss_exc = _FakeAccessDenied(200)
    rss_mib2, _m2, had_err2 = tracker.sample_tree_rss_mib()
    assert rss_mib2 is None
    assert had_err2 is True


def test_mocked_tree_termination_kills_stubborn_descendants_and_never_touches_reused_pid():
    mib = 1024**2
    stubborn_grandchild = _FakeProc(300, 100.2, 40 * mib, ignore_terminate=True)
    worker = _FakeProc(200, 100.1, 200 * mib, children=[stubborn_grandchild])
    launcher = _FakeProc(100, 100.0, 6 * mib, children=[worker])
    unrelated = _FakeProc(999, 50.0, 500 * mib)
    ps = _fake_psutil({100: launcher, 200: worker, 300: stubborn_grandchild, 999: unrelated})

    tracker = wd._ProcessTreeTracker(100, ps)
    tracker.refresh()
    assert set(tracker.known.keys()) == {100, 200, 300}

    # Simulate PID 200 exiting and being reused by an unrelated process with a different create_time,
    # even while tracker.known[200] still holds a stale cached Process handle!
    reused_unrelated = _FakeProc(200, 999.9, 10 * mib)
    proc_map = {100: launcher, 200: reused_unrelated, 300: stubborn_grandchild, 999: unrelated}
    tracker.psutil = _fake_psutil(proc_map)

    survivors = tracker.terminate_tree(_FakePopen(launcher))
    assert survivors == 0
    assert not launcher.alive and launcher.terminated
    assert not stubborn_grandchild.alive and stubborn_grandchild.terminated and stubborn_grandchild.killed
    # Neither the unrelated process nor the reused PID with different create_time may be touched.
    assert unrelated.alive and not unrelated.terminated and not unrelated.killed
    assert reused_unrelated.alive and not reused_unrelated.terminated and not reused_unrelated.killed


def test_mocked_access_denied_on_children_fails_closed_without_omitting_descendants():
    mib = 1024**2
    launcher = _FakeProc(100, 100.0, 6 * mib, children_exc=_FakeAccessDenied(100))
    ps = _fake_psutil({100: launcher})

    tracker = wd._ProcessTreeTracker(100, ps)
    live, disc_err = tracker.refresh()
    assert disc_err is True
    assert len(live) == 1

    rss_mib, measured, had_err = tracker.sample_tree_rss_mib()
    assert rss_mib is None
    assert measured == 0
    assert had_err is True


def test_mocked_unknown_create_time_never_signals_unverified_descendant_and_keeps_root_cleanup():
    mib = 1024**2
    unverified_child = _FakeProc(200, None, 150 * mib)
    denied_child = _FakeProc(201, 100.2, 80 * mib, create_time_exc=_FakeAccessDenied(201))
    launcher = _FakeProc(100, 100.0, 6 * mib, children=[unverified_child, denied_child])
    ps = _fake_psutil({100: launcher, 200: unverified_child, 201: denied_child})

    tracker = wd._ProcessTreeTracker(100, ps)
    _live, disc_err = tracker.refresh()
    assert disc_err is True
    # Neither unverified descendant may be registered as a signalable target.
    assert 200 not in tracker.known
    assert 201 not in tracker.known
    # RSS sampling fails closed because descendants could not be verified.
    rss_mib, _m, had_err = tracker.sample_tree_rss_mib()
    assert rss_mib is None and had_err is True

    # Even if a malformed entry with expected_ct=None existed, _verify_live_identity rejects it.
    tracker.known[200] = (unverified_child, None)  # type: ignore[assignment]
    popen = _FakePopen(launcher)
    survivors = tracker.terminate_tree(popen)
    # Direct Popen root is still cleaned up safely; unverified descendants are NEVER signalled.
    assert not launcher.alive
    assert not unverified_child.terminated and not unverified_child.killed
    assert not denied_child.terminated and not denied_child.killed
    # Because post-teardown discovery saw unverified/denied children, survivors reports >= 1.
    assert survivors >= 1

    # Also verify direct Popen cleanup works even when the root itself has unknown create_time.
    unknown_root = _FakeProc(500, None, 10 * mib)
    unknown_root_ps = _fake_psutil({500: unknown_root})
    unknown_tracker = wd._ProcessTreeTracker(500, unknown_root_ps)
    assert unknown_tracker.init_discovery_error is True
    assert 500 not in unknown_tracker.known
    unknown_survivors = unknown_tracker.terminate_tree(_FakePopen(unknown_root))
    assert not unknown_root.alive and unknown_root.terminated
    assert unknown_survivors >= 1


def test_guarded_solve_refuses_to_publish_when_survivors_remain_after_normal_exit(tmp_path, monkeypatch):
    prob = tmp_path / "p.npz"
    assert fem_cli.main(["example", "--out", str(prob), "--mesh-dims", "4", "2", "2"]) == 0

    class _SurvivingTracker(wd._ProcessTreeTracker):
        def refresh(self):
            return [(SimpleNamespace(pid=999999), 1.0)], False

        def terminate_tree(self, root_popen, *, used_new_session=False):
            if root_popen.poll() is None:
                root_popen.kill()
            root_popen.wait(timeout=5.0)
            return 1  # Simulate one surviving descendant that could not be killed.

    monkeypatch.setattr(wd, "_ProcessTreeTracker", _SurvivingTracker)
    out_dir = tmp_path / "survivor_fail"
    emitted = []
    args = SimpleNamespace(
        problem=str(prob),
        out_dir=str(out_dir),
        method="adaptive_p1_injected",
        backend="cpu",
        timeout_s=None,
        memory_cap_mb=None,
        threads=2,
        hard_timeout_s=30.0,
        hard_rss_cap_mib=None,
    )
    rc = wd.guarded_solve(
        args,
        lambda msg, **kw: emitted.append(("fail", msg, kw)) or 2,
        lambda p: emitted.append(("ok", p)),
    )
    assert rc == 2
    assert emitted[-1][0] == "fail"
    assert emitted[-1][1] == "guarded_worker_tree_survivors"
    assert emitted[-1][2]["resources"]["tree_termination_survivors"] == 1
    assert not (out_dir / "solution.npz").exists()
    assert not (out_dir / "verification.json").exists()
    assert not list(tmp_path.glob("mesh-guard-*"))


def test_watchdog_without_psutil_reports_fallback_policy_honestly(tmp_path, monkeypatch):
    prob = tmp_path / "p.npz"
    assert fem_cli.main(["example", "--out", str(prob), "--mesh-dims", "4", "2", "2"]) == 0
    monkeypatch.setattr(wd, "_try_import_psutil", lambda: None)

    out_rss = tmp_path / "need_psutil"
    assert fem_cli.main(["solve", "--problem", str(prob), "--out-dir", str(out_rss), "--hard-rss-cap-mib", "512"]) == 2
    assert not (out_rss / "solution.npz").exists()

    # Timeout-only without psutil succeeds and declares its exact fallback termination policy.
    out_to = tmp_path / "timeout_only"
    emitted = []
    args = SimpleNamespace(
        problem=str(prob),
        out_dir=str(out_to),
        method="adaptive_p1_injected",
        backend="cpu",
        timeout_s=None,
        memory_cap_mb=None,
        threads=2,
        hard_timeout_s=30.0,
        hard_rss_cap_mib=None,
    )
    rc = wd.guarded_solve(args, lambda msg, **kw: emitted.append(("fail", msg, kw)) or 2, lambda p: emitted.append(("ok", p)))
    assert rc == 0
    payload = emitted[-1][1]
    expected_policy = "posix_process_group" if os.name == "posix" else "root_only_psutil_unavailable"
    assert payload["resources"]["tree_termination_policy"] == expected_policy


# --- Real process-tree & Windows venv launcher integration tests --------------


def test_real_process_tree_termination_kills_wrapper_and_descendant_without_affecting_sibling(tmp_path):
    psutil = pytest.importorskip("psutil")
    pid_file = tmp_path / "child_pid.txt"

    # Spawn an unrelated sibling process that must stay alive throughout.
    sibling = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        wrapper_code = (
            "import pathlib, subprocess, sys, time;"
            "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']);"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(c.pid), encoding='utf-8');"
            "c.wait()"
        )
        wrapper = subprocess.Popen([sys.executable, "-c", wrapper_code])
        try:
            tracker = wd._ProcessTreeTracker(wrapper.pid, psutil)

            deadline = time.monotonic() + 10.0
            while not pid_file.exists() and time.monotonic() < deadline:
                tracker.refresh()
                time.sleep(0.05)
            assert pid_file.exists(), "wrapper failed to spawn child in time"
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            # Refresh once child is spawned so tracker sees wrapper + child (and venv launcher if any).
            live, disc_err = tracker.refresh()
            assert disc_err is False
            live_pids = {int(p.pid) for p, _ct in live}
            assert child_pid in live_pids

            survivors = tracker.terminate_tree(wrapper)
            assert survivors == 0
            assert wrapper.poll() is not None
            assert not psutil.pid_exists(child_pid), "descendant child was orphaned!"
            assert sibling.poll() is None, "unrelated sibling process must not be affected!"
        finally:
            if wrapper.poll() is None:
                wrapper.kill()
                wrapper.wait(timeout=5)
    finally:
        if sibling.poll() is None:
            sibling.kill()
        sibling.wait(timeout=5)


def test_real_guarded_cli_reports_full_tree_rss_and_tiny_cap_fails_cleanly(tmp_path, capsys):
    pytest.importorskip("psutil")
    prob = tmp_path / "p.npz"
    assert fem_cli.main(["example", "--out", str(prob), "--mesh-dims", "6", "3", "3"]) == 0
    capsys.readouterr()

    # 1. Passing guarded solve: sampled tree RSS must reflect real Python worker (>20 MiB),
    #    not a ~6 MiB Windows venv launcher shim, and report tree + worker HWM separately.
    ok_dir = tmp_path / "ok_run"
    rc = fem_cli.main([
        "solve", "--problem", str(prob), "--out-dir", str(ok_dir),
        "--hard-timeout-s", "30", "--hard-rss-cap-mib", "2048",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    res = payload["resources"]
    assert res["sampled_tree_peak_rss_mib"] is not None
    assert res["sampled_tree_peak_rss_mib"] == res["sampled_peak_rss_mib"]
    assert res["sampled_tree_peak_rss_mib"] > 20.0
    assert res["worker_peak_rss_mib"] == payload["process_peak_rss_mib"]
    assert res["rss_policy"] == "sampled_process_tree_not_os_enforced"
    assert res["tree_termination_policy"] == "psutil_process_tree"
    assert res["tree_termination_survivors"] == 0
    assert not list(tmp_path.glob("mesh-guard-*"))

    # 2. Tiny cap (15 MiB — above a ~6 MiB Windows launcher shim, below the real worker):
    #    must fail early, leave zero orphans, zero staging dirs, and zero published artifacts.
    cap_dir = tmp_path / "tiny_cap"
    rc2 = fem_cli.main([
        "solve", "--problem", str(prob), "--out-dir", str(cap_dir),
        "--hard-rss-cap-mib", "15",
    ])
    assert rc2 == 2
    p2 = json.loads(capsys.readouterr().out)
    assert p2["error"] == "sampled_rss_cap_exceeded"
    assert p2["resources"]["sampled_tree_peak_rss_mib"] > 15.0
    assert p2["resources"]["tree_termination_survivors"] == 0
    assert not (cap_dir / "solution.npz").exists()
    assert not (cap_dir / "verification.json").exists()
    assert not list(tmp_path.glob("mesh-guard-*"))

    # 3. Timeout-only run: must also terminate full worker tree and leave zero staging dirs.
    to_dir = tmp_path / "tiny_timeout"
    rc3 = fem_cli.main([
        "solve", "--problem", str(prob), "--out-dir", str(to_dir),
        "--hard-timeout-s", "0.05",
    ])
    assert rc3 == 2
    p3 = json.loads(capsys.readouterr().out)
    assert p3["error"] == "hard_wall_timeout"
    assert p3["resources"]["tree_termination_policy"] == "psutil_process_tree"
    assert p3["resources"]["tree_termination_survivors"] == 0
    assert not (to_dir / "solution.npz").exists()
    assert not (to_dir / "verification.json").exists()
    assert not list(tmp_path.glob("mesh-guard-*"))
