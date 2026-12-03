"""A log follower ends when its reader goes away, and followers fit a budget.

The leak this guards (daemon host, 2026-12-03): the async bridge only set a
stop flag when the engine cancelled a stream, and a pump blocked in a read that
never returns — a quiet log, or an ssh client stuck before its session opened
— never saw it. Every stream restart or stop of such a follower left its ssh
process alive: 25 followers on one Isambard master, 19 of them for terminal
jobs, plus 24 clients stuck in fallback dials. Unbudgeted followers also pushed
the master past the server's MaxSessions, which is what sent those clients to
fresh dials in the first place.
"""

from __future__ import annotations

import asyncio
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omnirun.execlayer.base import FollowCancel, follow_cancel_scope, stream_lines
from omnirun.execlayer.ssh import SSHExec
from omnirun.models import JobHandle
from omnirun.providers.asyncadapter import AsyncBackendProvider


def _read_pid(path: Path, timeout: float = 30.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        text = path.read_text().strip() if path.exists() else ""
        if text:
            return int(text)
        time.sleep(0.02)
    raise AssertionError(f"{path} was never written")


def _dead(pid: int, timeout: float = 10.0) -> bool:
    """Gone or a zombie (exited, awaiting its parent) within *timeout*."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return True
        if state == "Z":
            return True
        time.sleep(0.05)
    return False


def test_cancel_ends_a_silent_follower_and_its_children(tmp_path: Path) -> None:
    """A follower that prints nothing, with a child of its own (as ssh has its
    ProxyJump helper): cancelling from another thread unblocks the reader and
    ends the whole process group."""
    child_pid = tmp_path / "child.pid"
    cancel = FollowCancel()
    lines: list[str] = []

    def reader() -> None:
        with follow_cancel_scope(cancel):
            lines.extend(
                stream_lines(["bash", "-c", f"sleep 300 & echo $! > {child_pid}; wait"])
            )

    thread = threading.Thread(target=reader)
    thread.start()
    child = _read_pid(child_pid)
    cancel.cancel()
    thread.join(timeout=10)
    assert not thread.is_alive() and lines == []
    assert _dead(child), "the follower's child outlived the cancelled follow"


def test_a_cancelled_follow_never_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    spawned: list[object] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spawned.append(a))
    cancel = FollowCancel()
    cancel.cancel()
    with follow_cancel_scope(cancel):
        assert list(stream_lines(["true"])) == []
    assert spawned == []


def test_cancelling_the_stream_task_ends_its_follower(tmp_path: Path) -> None:
    """The daemon's case: the engine cancels a stream task (restart of a silent
    stream, or stop on terminal) while the pump waits on a follower that never
    yields a line. The follower process must end, not be abandoned."""
    pidfile = tmp_path / "follower.pid"

    class QuietBackend:
        def logs(self, handle: JobHandle, follow: bool = False):
            return stream_lines(
                ["bash", "-c", f"echo $$ > {pidfile}; sleep 300 & wait"]
            )

    # Stand-ins typed as Any, as the conformance suite's make_adapter does: the
    # stream path touches only inner.name / inner.backend and job.spec.job_id,
    # and the handle is cached, so the store is never read.
    inner: Any = SimpleNamespace(name="quiet", backend=QuietBackend())
    store: Any = None
    provider = AsyncBackendProvider(inner, store)
    provider._handles["j1"] = JobHandle(backend="quiet", job_id="j1", data={})
    job: Any = SimpleNamespace(spec=SimpleNamespace(job_id="j1"))

    async def scenario() -> int:
        async def consume() -> None:
            async for _ in provider.stream(job, "key"):
                pass

        task = asyncio.create_task(consume())
        follower = await asyncio.to_thread(_read_pid, pidfile)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return follower

    follower = asyncio.run(scenario())
    assert _dead(follower), "the cancelled stream left its follower running"


def test_followers_wait_for_a_slot_and_give_up_when_their_reader_leaves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``max_streams=1`` a second follow waits without starting (it holds
    no session), stops waiting once cancelled, and the first follow's slot is
    free again when it ends."""
    started: list[list[str]] = []
    release = threading.Event()

    def fake_stream_lines(argv: list[str]):
        started.append(argv)
        release.wait(10)
        yield "line"

    monkeypatch.setattr("omnirun.execlayer.ssh.stream_lines", fake_stream_lines)
    ex = SSHExec("box", control_dir=tmp_path / "cm", max_streams=1)

    first = threading.Thread(target=lambda: list(ex.stream("tail")))
    first.start()
    deadline = time.monotonic() + 5
    while not started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(started) == 1

    cancel = FollowCancel()
    second_lines: list[str] = []

    def second() -> None:
        with follow_cancel_scope(cancel):
            second_lines.extend(ex.stream("tail"))

    waiter = threading.Thread(target=second)
    waiter.start()
    time.sleep(1.5)  # longer than one slot-wait round
    assert len(started) == 1, "a follow started past the budget"
    cancel.cancel()
    waiter.join(timeout=5)
    assert not waiter.is_alive() and second_lines == [] and len(started) == 1

    release.set()
    first.join(timeout=5)
    assert list(ex.stream("tail")) == ["line"] and len(started) == 2
