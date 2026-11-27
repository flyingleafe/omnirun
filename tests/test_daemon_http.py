"""End-to-end HTTP daemon + RemoteClient over the RESIDENT engine: a real
bottle server on an ephemeral port, one asyncio engine on its own loop thread,
a ``RemoteClient`` (httpx) proxying every CLI verb to it.

Proves the thin client owns NO store/credentials — it only speaks HTTP — and:

* submit → place → finish end-to-end through real HTTP (with the trace gate
  over the daemon's event log);
* SSE ``logs`` served from the engine's JobStreams (live fan-out, keepalives,
  ``id:``-offset resume via ``Last-Event-ID``);
* chunked ``pull`` of the durable outputs capture;
* lock-free reads while a hung provider blocks a placement (the v1 starvation
  regression, resident-engine edition);
* drain mode (503 on new jobs, existing work advances) and ``/admin/drain``;
* clean shutdown < 5 s with a hung provider, place intent persisted at its
  stage, adoptable by a successor daemon (boot adoption).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pytest

from omnirun.backends.base import Backend, BackendError, ProvisioningSink
from omnirun.client import RemoteClient, submit_record
from omnirun.config import BackendConfig, Config, DaemonConfig
from omnirun.daemon import Daemon, _daemon_json_path
from omnirun.engine.providertypes import resource_key
from omnirun.models import (
    CancelMode,
    CodePlan,
    DeployKey,
    JobHandle,
    JobRecord,
    JobSpec,
    JobState,
    JobStatus,
    Offer,
    RepoRef,
    ResourceSpec,
    StatusReport,
)
from omnirun.sentinels import SENTINEL_PREFIX
from omnirun.state import open_store
from tests.conftest import TRACE_CHECK_BIN, run_trace_gate
from tests.enginefakes import (
    FakeAsyncProvider,
    ScriptedStream,
    Stall,
    exit_line,
    make_slot,
)


def _exit_sentinel(code: int = 0) -> str:
    return SENTINEL_PREFIX + json.dumps({"ev": "exit", "code": code, "t": 0})


class _FakeBackend(Backend):
    """In-process backend for the adapter path: fitting probe, recorded
    submit, canned logs ending in the bootstrap's exit sentinel (so the
    engine's stream spine settles the job), scripted status for the batched
    fallback. One instance per name (the daemon memoizes it)."""

    def __init__(
        self,
        name: str,
        config: BackendConfig,
        *,
        exit_code: int | None = 0,
    ) -> None:
        super().__init__(name, config)
        self._exit_code = exit_code  # None → no exit sentinel (runs "forever")
        self.cancelled: list[str] = []
        self.gc_calls: list[str] = []

    def probe(self, res: ResourceSpec) -> list[Offer]:
        return [Offer(backend=self.name, label=f"{self.name}: box", fits=True)]

    def submit(
        self,
        spec: JobSpec,
        offer: Offer,
        on_provisioning: ProvisioningSink | None = None,
    ) -> JobHandle:
        return JobHandle(backend=self.name, job_id=spec.job_id, data={"t": spec.job_id})

    def status(self, handle: JobHandle) -> StatusReport:
        if self._exit_code is not None:
            return StatusReport(status=JobStatus.SUCCEEDED, exit_code=self._exit_code)
        return StatusReport(status=JobStatus.RUNNING)

    def logs(self, handle: JobHandle, follow: bool = False) -> Iterator[str]:
        yield f"log line 1 for {handle.job_id}"
        yield "log line 2"
        if self._exit_code is not None:
            yield _exit_sentinel(self._exit_code)

    def cancel(self, handle: JobHandle, mode: CancelMode = CancelMode.GRACEFUL) -> None:
        self.cancelled.append(handle.job_id)

    def pull_outputs(self, handle: JobHandle, dest: Path) -> list[Path]:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "result.txt").write_text(f"output of {handle.job_id}")
        return [dest / "result.txt"]

    def gc(self, handle: JobHandle) -> None:
        self.gc_calls.append(handle.job_id)


class _UnfitBackend(_FakeBackend):
    """Never fits any request, so a submitted job stays QUEUED (never placed) —
    it has no handle, so a `logs` read must surface a clean typed error."""

    def probe(self, res: ResourceSpec) -> list[Offer]:
        return [
            Offer(
                backend=self.name,
                label=f"{self.name}: full",
                fits=False,
                unfit_reasons=["no capacity in this test"],
            )
        ]


def _spec(name: str = "job") -> JobSpec:
    return JobSpec(
        job_id=JobSpec.make_job_id(name),
        name=name,
        command="python train.py",
        repo=RepoRef(remote_url="", sha="a" * 40, branch="main", slug="proj"),
        # A resolved plan so the client skips git/gh resolution entirely.
        code=CodePlan(kind="local", origin=""),
    )


@dataclass
class _Harness:
    url: str
    daemon: Daemon
    tmp_path: Path
    thread: threading.Thread
    backends: dict[str, _FakeBackend] = field(default_factory=dict)

    @property
    def store_url(self) -> str:
        return f"sqlite:///{self.tmp_path / 'omnirun.db'}"

    def stop(self, timeout: float = 10.0) -> float:
        """Shut the daemon down; returns the seconds serve() took to exit."""
        start = time.monotonic()
        self.daemon.shutdown()
        self.thread.join(timeout=timeout)
        assert not self.thread.is_alive(), "daemon.serve() did not exit"
        return time.monotonic() - start


def _start_daemon(daemon: Daemon, tmp_path: Path) -> tuple[str, threading.Thread]:
    thread = threading.Thread(target=daemon.serve, daemon=True)
    thread.start()
    # The daemon writes daemon.json (host/port/pid) once bound; read the port.
    port = None
    for _ in range(500):
        p = _daemon_json_path(tmp_path)
        if p.exists():
            port = json.loads(p.read_text())["port"]
            break
        time.sleep(0.01)
    assert port is not None, "daemon never bound"
    return f"http://127.0.0.1:{port}", thread


def _sync_harness(
    tmp_path: Path,
    factory: Callable[[str, BackendConfig], _FakeBackend],
    *,
    drain: bool = False,
) -> _Harness:
    cfg = Config(
        daemon=DaemonConfig(host="127.0.0.1", port=0, poll_interval_s=0.05),
        backends={"fake": BackendConfig(type="fake", max_parallel=4)},
    )
    made: dict[str, _FakeBackend] = {}

    def _factory(name: str, bcfg: BackendConfig) -> _FakeBackend:
        be = factory(name, bcfg)
        made[name] = be
        return be

    daemon = Daemon(cfg, state_dir=tmp_path, backend_factory=_factory, drain=drain)
    url, thread = _start_daemon(daemon, tmp_path)
    return _Harness(url, daemon, tmp_path, thread, made)


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[_Harness]:
    h = _sync_harness(tmp_path, lambda n, b: _FakeBackend(n, b, exit_code=0))
    try:
        yield h
    finally:
        h.stop()


def _async_daemon(
    tmp_path: Path,
    provider: FakeAsyncProvider,
    *,
    capacity: int = 4,
    drain: bool = False,
) -> _Harness:
    cfg = Config(daemon=DaemonConfig(host="127.0.0.1", port=0, poll_interval_s=0.05))
    daemon = Daemon(
        cfg,
        state_dir=tmp_path,
        drain=drain,
        engine_providers={provider.name: provider},
        engine_slots=lambda: [make_slot(provider.name, capacity=capacity)],
    )
    url, thread = _start_daemon(daemon, tmp_path)
    return _Harness(url, daemon, tmp_path, thread)


def _await_state(
    client: RemoteClient,
    job_id: str,
    want: set[JobState],
    *,
    reaped: bool | None = None,
    timeout: float = 15.0,
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rec = client.status(job_id)
        if rec.state in want and (reaped is None or rec.reaped is reaped):
            return
        time.sleep(0.05)
    rec = client.status(job_id)
    raise AssertionError(
        f"job {job_id} is {rec.state} (reaped={rec.reaped}); wanted {want}"
    )


# ---------------------------------------------------------------------------
# Round trips over the adapter path (sync fake backends behind the engine)
# ---------------------------------------------------------------------------


def test_submit_ps_status_roundtrip(harness: _Harness) -> None:
    client = RemoteClient(harness.url)
    try:
        outcome = client.submit(_spec("t1"))
        assert outcome.placed
        assert outcome.provider_name == "fake"

        jobs = client.list_jobs()
        assert [j.spec.job_id for j in jobs] == [outcome.job_id]

        rec = client.status(outcome.job_id)
        assert rec.spec.job_id == outcome.job_id
        assert rec.state in (JobState.RUNNING, JobState.SUCCEEDED)
        # The resident engine settles it from the exit sentinel on its stream.
        _await_state(client, outcome.job_id, {JobState.SUCCEEDED})
    finally:
        client.close()


def test_cli_submit_and_enqueue_use_the_daemon_backend_config(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from omnirun.cli import app

    local_config = harness.tmp_path / "client.toml"
    local_config.write_text('[backends.laptop_only]\ntype = "local"\n')
    local_state = harness.tmp_path / "client-state"
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("OMNIRUN_STATE_DIR", str(local_state))
    monkeypatch.setattr("omnirun.repo.find_repo_root", lambda: harness.tmp_path)
    monkeypatch.setattr(
        "omnirun.repo.capture_repo_state", lambda *args, **kwargs: _spec().repo
    )
    plan_calls: list[str] = []

    def _plan(ref: RepoRef, **_kwargs: object) -> CodePlan:
        plan_calls.append(ref.sha)
        return CodePlan(kind="local", origin="")

    monkeypatch.setattr("omnirun.client.resolve_code_plan", _plan)
    runner = CliRunner()
    root = ["--config", str(local_config), "--daemon", harness.url]
    client = RemoteClient(harness.url)
    try:
        plain = runner.invoke(
            app,
            [*root, "submit", "--backend", "fake", "--name", "pre", "--", "echo pre"],
        )
        assert plain.exit_code == 0, plain.output
        (prereq,) = client.list_jobs()

        for name, verb, flags, expected in (
            ("dep", "submit", ["--after", prereq.spec.job_id[:8]], "queued"),
            (
                "grid",
                "submit",
                [
                    "--group",
                    "sweep",
                    "--matrix",
                    "seed=0,1",
                    "--after",
                    prereq.spec.job_id,
                ],
                "submitted 2 job(s) as group sweep",
            ),
            ("copies", "enqueue", ["--count", "2"], "enqueued 2 job(s)"),
        ):
            result = runner.invoke(
                app,
                [
                    *root,
                    verb,
                    "--backend",
                    "fake",
                    "--name",
                    name,
                    *flags,
                    "--",
                    "echo ok",
                ],
            )
            assert result.exit_code == 0, result.output
            assert expected in result.output

        records = client.list_jobs()
        deps = [rec.spec for rec in records if rec.spec.depends_on]
        cells = [spec for spec in deps if spec.group == "sweep"]
        assert len(records) == 6
        assert all(rec.spec.only_backend == "fake" for rec in records)
        assert len(deps) == 3 and all(
            s.depends_on == [prereq.spec.job_id] for s in deps
        )
        assert len(cells) == 2 and {s.env_vars["seed"] for s in cells} == {"0", "1"}
        assert len(plan_calls) == 4  # once per CLI command, not per cell/copy
        assert not local_state.exists()

        rejected = runner.invoke(
            app,
            [
                *root,
                "submit",
                "--group",
                "bad",
                "--backend",
                "laptop_only",
                "--",
                "echo bad",
            ],
        )
        assert rejected.exit_code == 1
        assert (
            "backend 'laptop_only' is not configured (known: fake)" in rejected.output
        )
        assert len(client.list_jobs()) == 6
    finally:
        client.close()


def test_daemon_intake_validates_pins_before_any_writes(harness: _Harness) -> None:
    import httpx

    client = RemoteClient(harness.url)
    valid = _spec("valid").model_copy(update={"only_backend": "fake"})
    invalid = _spec("invalid").model_copy(update={"only_backend": "laptop-only"})
    try:
        for submit in (
            lambda: client.submit(valid, backend="laptop-only"),
            lambda: client.submit(invalid),
            lambda: client.enqueue(valid, backend="laptop-only", count=2),
            lambda: client.enqueue(invalid, count=2),
            lambda: client.submit_many([valid, invalid]),
        ):
            with pytest.raises(BackendError, match="'laptop-only'.*known: fake"):
                submit()
            assert not client.list_jobs()
            assert not list(client.events(after=0, follow=False))

        # The raw wire batch must also be fully decoded before writing its first cell.
        response = httpx.post(
            f"{harness.url}/jobs",
            json={"mode": "enqueue", "specs": [valid.model_dump(mode="json"), {}]},
        )
        assert response.status_code == 400
        assert not client.list_jobs()
        assert not list(client.events(after=0, follow=False))

        ids = client.enqueue(valid, count=2)
        assert len(set(ids)) == 2
        assert all(client.status(jid).spec.only_backend == "fake" for jid in ids)
    finally:
        client.close()


def test_resolve_prefix_and_logs_of_settled_job(harness: _Harness) -> None:
    client = RemoteClient(harness.url)
    try:
        outcome = client.submit(_spec("logs"))
        rec = client.resolve_job(outcome.job_id[:8])  # unique prefix
        assert rec.spec.job_id == outcome.job_id

        # Read logs of a SETTLED job: served from the durable capture, long
        # after the (ephemeral) session could have been reaped.
        _await_state(client, outcome.job_id, {JobState.SUCCEEDED}, reaped=True)
        rec = client.resolve_job(outcome.job_id)
        assert rec.logs_cached_to is not None
        lines = list(client.logs(rec, follow=False))
        assert any("log line 1" in ln for ln in lines), lines
        assert any("log line 2" in ln for ln in lines)
    finally:
        client.close()


def test_cancel_roundtrip(tmp_path: Path) -> None:
    h = _sync_harness(tmp_path, lambda n, b: _FakeBackend(n, b, exit_code=None))
    client = RemoteClient(h.url)
    try:
        outcome = client.submit(_spec("cxl"))
        rec = client.resolve_job(outcome.job_id)
        client.cancel(rec, force=True)
        after = client.status(outcome.job_id)
        assert after.state is JobState.CANCELLED
        assert outcome.job_id in h.backends["fake"].cancelled
    finally:
        client.close()
        h.stop()


def test_deploy_key_roundtrip(harness: _Harness) -> None:
    client = RemoteClient(harness.url)
    try:
        assert client.deploy_key_get("git@github.com:me/p.git") is None
        client.deploy_key_register(
            DeployKey(origin="git@github.com:me/p.git", private_key="K", public_key="P")
        )
        got = client.deploy_key_get("git@github.com:me/p.git")
        assert got is not None and got.private_key == "K"
        assert [k.origin for k in client.deploy_key_list()] == [
            "git@github.com:me/p.git"
        ]
        assert client.deploy_key_delete("git@github.com:me/p.git") is True
        assert client.deploy_key_get("git@github.com:me/p.git") is None
    finally:
        client.close()


def test_offers_enqueue_gc_budget(harness: _Harness) -> None:
    client = RemoteClient(harness.url)
    try:
        _backends, ranked, _unfit = client.probe(ResourceSpec(), None)
        assert any(r.offer.backend == "fake" for r in ranked)

        ids = client.enqueue(_spec("q"), count=2)
        assert len(ids) == 2
        for job_id in ids:  # the resident engine places + settles them
            _await_state(client, job_id, {JobState.SUCCEEDED}, reaped=True)

        out = client.gc(all_=False, project=None)
        assert out.cleaned >= 2  # terminal jobs' leftovers swept via backend.gc

        client.budget_set("day", 12.5)
        rows = {r.window: r for r in client.budget_status()}
        assert rows["day"].cap == 12.5
    finally:
        client.close()


def test_retry_of_failed_job_roundtrip(tmp_path: Path) -> None:
    h = _sync_harness(tmp_path, lambda n, b: _FakeBackend(n, b, exit_code=1))
    client = RemoteClient(h.url)
    try:
        outcome = client.submit(_spec("rt"))
        _await_state(client, outcome.job_id, {JobState.FAILED}, reaped=True)
        rec = client.resolve_job(outcome.job_id)
        updated = client.retry(rec)
        assert updated.state is JobState.QUEUED and updated.attempts == 0
        # The fresh arc places and (still exit 1) fails again — but it RAN.
        _await_state(client, outcome.job_id, {JobState.FAILED, JobState.RUNNING})
    finally:
        client.close()
        h.stop()


def test_status_404_is_typed_keyerror(harness: _Harness) -> None:
    client = RemoteClient(harness.url)
    try:
        with pytest.raises(KeyError):
            client.status("nonexistent-job-id")
    finally:
        client.close()


def test_unreachable_daemon_raises_connection_error() -> None:
    client = RemoteClient("http://127.0.0.1:9")
    try:
        with pytest.raises(ConnectionError, match="cannot reach the omnirun daemon"):
            client.list_jobs()
    finally:
        client.close()


def test_logs_backend_error_surfaces_cleanly_not_500(tmp_path: Path) -> None:
    """When a log source raises mid-stream, the SSE 200 is already sent — the
    daemon must emit a clean `error` frame the client re-raises as a typed
    error, NOT let the WSGI server append a 500 HTML page. A QUEUED
    (never-placed) job has no handle: the RemoteClient must see a
    BackendError, not an unhandled 500."""
    h = _sync_harness(tmp_path, lambda n, b: _UnfitBackend(n, b))
    client = RemoteClient(h.url)
    try:
        ids = client.enqueue(_spec("noplace"))
        rec = client.resolve_job(ids[0])
        time.sleep(0.2)  # a few engine rounds confirm it can never place
        assert client.status(ids[0]).state is JobState.QUEUED
        with pytest.raises(BackendError, match="never submitted|no logs"):
            list(client.logs(rec, follow=False))
    finally:
        client.close()
        h.stop()


def test_daemon_json_removed_on_shutdown(tmp_path: Path) -> None:
    cfg = Config(daemon=DaemonConfig(host="127.0.0.1", port=0, poll_interval_s=0.05))
    daemon = Daemon(cfg, state_dir=tmp_path)
    thread = threading.Thread(target=daemon.serve, daemon=True)
    thread.start()
    for _ in range(500):
        if _daemon_json_path(tmp_path).exists():
            break
        time.sleep(0.01)
    assert _daemon_json_path(tmp_path).exists()
    daemon.shutdown()
    thread.join(timeout=5.0)
    assert not _daemon_json_path(tmp_path).exists()


def test_remoteclient_is_loopback_detection() -> None:
    """A loopback daemon is co-located with the client (can honor kind=local);
    a WireGuard/remote address is not (issue #23)."""
    assert RemoteClient("http://127.0.0.1:8787")._is_loopback() is True
    assert RemoteClient("http://localhost:8787")._is_loopback() is True
    assert RemoteClient("http://10.100.0.1:8787")._is_loopback() is False
    assert RemoteClient("https://omnirun.example.com")._is_loopback() is False


# ---------------------------------------------------------------------------
# The daemon trace gate: an end-to-end lifecycle through real HTTP must
# export as a valid path of the formal model.
# ---------------------------------------------------------------------------


def test_daemon_e2e_trace_gate(tmp_path: Path) -> None:
    if not TRACE_CHECK_BIN.exists():
        pytest.skip(
            "trace-check binary absent (formal/.lake/build/bin/trace-check); "
            "build it with `lake build` in formal/ to enable the trace gate"
        )
    h = _sync_harness(tmp_path, lambda n, b: _FakeBackend(n, b, exit_code=0))
    client = RemoteClient(h.url)
    try:
        first = client.submit(_spec("gate1"))
        _await_state(client, first.job_id, {JobState.SUCCEEDED}, reaped=True)
        second = client.submit(_spec("gate2"))
        rec = client.resolve_job(second.job_id)
        client.cancel(rec, force=True)
        _await_state(
            client,
            second.job_id,
            {JobState.CANCELLED, JobState.SUCCEEDED},
            reaped=True,
        )
    finally:
        client.close()
        h.stop()
    store = open_store(h.store_url)
    try:
        run_trace_gate(store, tmp_path)
    finally:
        store.close()


# ---------------------------------------------------------------------------
# The resident engine over fake ASYNC providers: SSE follow/resume, hung
# placements, drain, shutdown + boot adoption.
# ---------------------------------------------------------------------------


def _sse_read(
    url: str,
    job_id: str,
    *,
    follow: bool,
    last_event_id: int | None = None,
) -> tuple[list[tuple[int | None, str]], list[str]]:
    """Raw SSE reader: (id, data) pairs + keepalive comment lines."""
    import httpx

    pairs: list[tuple[int | None, str]] = []
    comments: list[str] = []
    headers = {}
    if last_event_id is not None:
        headers["Last-Event-ID"] = str(last_event_id)
    with httpx.stream(
        "GET",
        f"{url}/jobs/{job_id}/logs",
        params={"follow": "1" if follow else "0"},
        headers=headers,
        timeout=httpx.Timeout(10.0, read=30.0),
    ) as resp:
        assert resp.status_code == 200
        cur: int | None = None
        for raw in resp.iter_lines():
            if raw.startswith("id:"):
                cur = int(raw[len("id:") :].strip())
            elif raw.startswith("event: eof"):
                break
            elif raw.startswith("data:"):
                pairs.append((cur, raw[len("data:") :].lstrip(" ")))
            elif raw.startswith(":"):
                comments.append(raw)
    return pairs, comments


def test_sse_follow_streams_live_with_keepalives_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnirun import daemon as daemon_mod

    monkeypatch.setattr(daemon_mod, "_KEEPALIVE_S", 0.1)
    prov = FakeAsyncProvider()
    stall = asyncio.Event()
    spec = _spec("sse")
    prov.streams[spec.job_id] = [
        ScriptedStream(b"hello\n", b"world\n", Stall(stall), b"more\n", exit_line(0))
    ]
    h = _async_daemon(tmp_path, prov)
    client = RemoteClient(h.url)
    try:
        outcome = client.submit(spec)
        assert outcome.placed and outcome.provider_name == prov.name

        results: list[tuple[list[tuple[int | None, str]], list[str]]] = []

        def _follow() -> None:
            results.append(_sse_read(h.url, spec.job_id, follow=True))

        reader = threading.Thread(target=_follow, daemon=True)
        reader.start()
        time.sleep(0.6)  # stalled: keepalive comments must flow meanwhile
        h.daemon._engine_loop().call_soon_threadsafe(stall.set)
        reader.join(timeout=15.0)
        assert not reader.is_alive(), "follow stream never ended"

        pairs, comments = results[0]
        datas = [d for _, d in pairs]
        assert "hello" in datas and "world" in datas and "more" in datas, datas
        assert any(c.startswith(":") for c in comments), "no keepalive during stall"
        # ids are byte offsets into the durable stream log, strictly rising.
        ids = [i for i, _ in pairs if i is not None]
        assert ids == sorted(ids) and len(set(ids)) == len(ids)

        # Resume: reconnect with Last-Event-ID after "hello" — the stream
        # continues at "world", no duplicates (terminal file replay path).
        _await_state(client, spec.job_id, {JobState.SUCCEEDED})
        hello_id = next(i for i, d in pairs if d == "hello" and i is not None)
        resumed, _ = _sse_read(h.url, spec.job_id, follow=False, last_event_id=hello_id)
        resumed_data = [d for _, d in resumed]
        assert resumed_data[0] == "world", resumed_data
        assert "hello" not in resumed_data
    finally:
        client.close()
        h.stop()


def test_sse_follow_fans_out_to_two_readers(tmp_path: Path) -> None:
    """Two concurrent `logs -f` viewers both receive the full stream off the
    ONE JobStreams task the engine runs (durable replay + live fan-out)."""
    prov = FakeAsyncProvider()
    stall = asyncio.Event()
    spec = _spec("fan")
    prov.streams[spec.job_id] = [
        ScriptedStream(b"start\n", Stall(stall), b"end\n", exit_line(0))
    ]
    h = _async_daemon(tmp_path, prov)
    client = RemoteClient(h.url)
    try:
        client.submit(spec)
        results: list[list[str]] = [[], []]

        def _follow(idx: int) -> None:
            pairs, _ = _sse_read(h.url, spec.job_id, follow=True)
            results[idx] = [d for _, d in pairs]

        threads = [
            threading.Thread(target=_follow, args=(i,), daemon=True) for i in range(2)
        ]
        for t in threads:
            t.start()
        time.sleep(0.5)  # both subscribed (replay done, live-following)
        h.daemon._engine_loop().call_soon_threadsafe(stall.set)
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive(), "a follower never ended"
        for got in results:
            assert "start" in got, got
            assert "end" in got, got
    finally:
        client.close()
        h.stop()


def test_hung_provider_does_not_block_reads_or_writes(tmp_path: Path) -> None:
    """The old starvation regression, resident-engine edition: a placement
    stuck inside a provider must not block GET /jobs, further enqueues, or a
    cancel — reads are lock-free and the engine's work items are async."""
    prov = FakeAsyncProvider()
    prov.gates["boot"] = asyncio.Event()  # never set: the provider hangs
    h = _async_daemon(tmp_path, prov, capacity=1)
    client = RemoteClient(h.url)
    try:
        ids = client.enqueue(_spec("hung"))
        job_id = ids[0]
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if client.status(job_id).state is JobState.PLACING:
                break
            time.sleep(0.05)
        assert client.status(job_id).state is JobState.PLACING

        start = time.monotonic()
        jobs = client.list_jobs()
        rec = client.status(job_id)
        more = client.enqueue(_spec("also"))
        elapsed = time.monotonic() - start
        assert elapsed < 1.0, f"reads/writes took {elapsed:.2f}s behind a hung place"
        assert len(jobs) >= 1 and rec.spec.job_id == job_id and len(more) == 1

        # Cancel preempts the hung place item and settles the job.
        client.cancel(rec, force=True)
        _await_state(client, job_id, {JobState.CANCELLED})
    finally:
        client.close()
        h.stop()


def test_drain_refuses_new_jobs_but_advances_existing(tmp_path: Path) -> None:
    import httpx

    # A job already in the store when the drained daemon boots…
    seeded = _spec("pre")
    store = open_store(f"sqlite:///{tmp_path / 'omnirun.db'}")
    submit_record(store, seeded, datetime.now(timezone.utc))
    store.close()

    prov = FakeAsyncProvider()
    prov.observe[seeded.job_id] = True  # default stream: exit 0
    h = _async_daemon(tmp_path, prov, drain=True)
    client = RemoteClient(h.url)
    try:
        # …keeps advancing to terminal under drain,
        _await_state(client, seeded.job_id, {JobState.SUCCEEDED})
        # while NEW work is refused with a typed 503.
        with pytest.raises(BackendError, match="draining"):
            client.submit(_spec("refused"))
        with pytest.raises(BackendError, match="draining"):
            client.enqueue(_spec("refused-too"))
        health = httpx.get(f"{h.url}/healthz").json()
        assert health["drain"] is True

        # /admin/drain lifts the freeze; intake works again.
        resp = httpx.post(f"{h.url}/admin/drain", json={"drain": False})
        assert resp.json() == {"drain": False}
        after = _spec("accepted")
        prov.observe[after.job_id] = True
        outcome = client.submit(after)
        assert outcome.placed
    finally:
        client.close()
        h.stop()


def test_pull_streams_chunked_tar_of_captured_outputs(tmp_path: Path) -> None:
    prov = FakeAsyncProvider()
    spec = _spec("pull")
    prov.observe[spec.job_id] = True
    h = _async_daemon(tmp_path, prov)
    client = RemoteClient(h.url)
    try:
        client.submit(spec)
        _await_state(client, spec.job_id, {JobState.SUCCEEDED}, reaped=True)
        rec = client.resolve_job(spec.job_id)
        dest = tmp_path / "pulled"
        paths, where = client.pull(rec, dest)
        assert where == dest
        names = {p.name for p in paths}
        assert "log.txt" in names  # the capture sink's durable log rode along
        assert (dest / "log.txt").read_text() == f"log of {spec.job_id}\n"
    finally:
        client.close()
        h.stop()


def test_pull_survives_staging_longer_than_the_request_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The daemon stages every output file before it sends the first byte. A
    run with a few hundred files took 77 s to stage against the client's 60 s
    request timeout, and `pull` died with ReadTimeout on every attempt."""
    from typing import Any

    import omnirun.daemon as daemon_mod

    real_pull_to_dir = daemon_mod.pull_to_dir

    def slow_pull_to_dir(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.8)
        return real_pull_to_dir(*args, **kwargs)

    monkeypatch.setattr(daemon_mod, "pull_to_dir", slow_pull_to_dir)
    prov = FakeAsyncProvider()
    spec = _spec("slowpull")
    prov.observe[spec.job_id] = True
    h = _async_daemon(tmp_path, prov)
    client = RemoteClient(h.url)
    impatient = RemoteClient(h.url, timeout=0.2)
    try:
        client.submit(spec)
        _await_state(client, spec.job_id, {JobState.SUCCEEDED}, reaped=True)
        rec = client.resolve_job(spec.job_id)
        dest = tmp_path / "pulled"
        impatient.pull(rec, dest)
        assert (dest / "log.txt").read_text() == f"log of {spec.job_id}\n"
    finally:
        impatient.close()
        client.close()
        h.stop()


def test_shutdown_under_hung_provider_is_fast_and_adoptable(tmp_path: Path) -> None:
    """SIGTERM correctness for the daemon lifecycle (ROBUST-3): with a place
    item hung inside the provider, serve() exits well under 5 s, the intent
    survives at its stage, and a successor daemon adopts it on boot — no
    duplicate provision — then completes the job."""
    from tests.enginefakes import Cloud

    cloud = Cloud()
    hung = FakeAsyncProvider(cloud=cloud)
    hung.gates["boot"] = asyncio.Event()  # never set
    spec = _spec("adopt")
    h = _async_daemon(tmp_path, hung)
    store = open_store(h.store_url)
    submit_record(store, spec, datetime.now(timezone.utc))
    store.close()
    h.daemon.wake()
    probe = open_store(h.store_url)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            row = probe.get_intent(spec.job_id)
            if row is not None and row.stage == "boot":
                break
            time.sleep(0.05)
        row = probe.get_intent(spec.job_id)
        assert row is not None and row.kind == "place" and row.stage == "boot"
    finally:
        probe.close()

    elapsed = h.stop(timeout=6.0)
    assert elapsed < 5.0, f"shutdown took {elapsed:.1f}s with a hung provider"

    # Intent persisted at its stage; the job is still PLACING (nothing unwound).
    store = open_store(h.store_url)
    try:
        row = store.get_intent(spec.job_id)
        assert row is not None and row.kind == "place" and row.stage == "boot"
        rec = store.load_job(spec.job_id)
        assert rec is not None and rec.state is JobState.PLACING
    finally:
        store.close()

    # Successor daemon (same store, same provider-side cloud): boot adoption
    # re-spawns the intent, completes the place WITHOUT a second provision,
    # and the stream settles the job.
    healthy = FakeAsyncProvider(cloud=cloud)
    healthy.observe[spec.job_id] = True
    h2 = _async_daemon(tmp_path, healthy)
    client2 = RemoteClient(h2.url)
    try:
        _await_state(
            client2, spec.job_id, {JobState.SUCCEEDED}, reaped=True, timeout=20.0
        )
    finally:
        client2.close()
        h2.stop()
    assert cloud.create_calls == [resource_key(spec.job_id)]  # exactly one mint


# ---------------------------------------------------------------------------
# P6 surface: /events SSE, explain, async submit, version handshake, wait
# ---------------------------------------------------------------------------


def test_events_backlog_and_resume(harness: _Harness) -> None:
    """GET /events?after=0 replays the whole event history as id-tagged SSE
    frames; a Last-Event-ID resume continues exactly past the cursor."""
    import httpx

    client = RemoteClient(harness.url)
    try:
        outcome = client.submit(_spec("ev1"))
        _await_state(client, outcome.job_id, {JobState.SUCCEEDED}, reaped=True)
        rows = list(client.events(after=0, follow=False))
        actions = [r.action for r in rows if r.job_id == outcome.job_id]
        assert actions[:4] == ["submit", "reserve", "provision", "activate"]
        assert {"finish", "capture", "reap"} <= set(actions)
        assert [r.id for r in rows] == sorted(r.id for r in rows)

        # Resume via Last-Event-ID: only events past the cursor come back.
        cut = rows[3].id
        with httpx.Client(base_url=harness.url) as http:
            with http.stream(
                "GET",
                "/events",
                params={"follow": "0", "after": "0"},
                headers={"Last-Event-ID": str(cut)},
            ) as resp:
                body = "".join(resp.iter_text())
        ids = [
            int(ln.split(": ", 1)[1])
            for ln in body.splitlines()
            if ln.startswith("id: ")
        ]
        assert ids and min(ids) > cut
        assert "event: eof" in body
    finally:
        client.close()


def test_events_follow_streams_live(harness: _Harness) -> None:
    """A followed /events subscription sees a job submitted AFTER the
    subscribe, live."""
    import queue as queue_mod
    import threading as threading_mod

    client = RemoteClient(harness.url)
    watcher = RemoteClient(harness.url)
    got: queue_mod.Queue[str] = queue_mod.Queue()

    def _watch() -> None:
        try:
            for ev in watcher.events():  # from "now": only new events
                got.put(f"{ev.job_id}:{ev.action}")
        except Exception:
            pass

    thread = threading_mod.Thread(target=_watch, daemon=True)
    thread.start()
    try:
        time.sleep(0.3)  # let the subscription attach
        outcome = client.submit(_spec("ev2"))
        seen: list[str] = []
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                seen.append(got.get(timeout=1.0))
            except queue_mod.Empty:
                continue
            if f"{outcome.job_id}:activate" in seen:
                break
        assert f"{outcome.job_id}:submit" in seen
        assert f"{outcome.job_id}:activate" in seen
    finally:
        client.close()
        watcher.close()


def test_async_submit_is_202_and_settles(harness: _Harness) -> None:
    """The new client's submit opts into the async path: POST answers 202
    immediately; the outcome comes from the /settle long-poll."""
    import httpx

    with httpx.Client(base_url=harness.url) as http:
        resp = http.post(
            "/jobs",
            json={
                "mode": "submit",
                "spec": _spec("async1").model_dump(mode="json"),
                "backend": None,
                "async": True,
            },
        )
        assert resp.status_code == 202
        data = resp.json()
        assert data["async"] is True and data["state"] == "queued"
        job_id = data["job_id"]
        deadline = time.monotonic() + 15.0
        settled: dict[str, object] = {}
        while time.monotonic() < deadline:
            settled = http.get(f"/jobs/{job_id}/settle").json()
            if settled.get("settled"):
                break
        assert settled.get("settled") is True
        outcome = settled["outcome"]
        assert isinstance(outcome, dict) and outcome["placed"] is True


def test_blocking_submit_path_kept_for_old_clients(harness: _Harness) -> None:
    """A POST /jobs without the async field (an old client) still gets the
    blocking outcome directly."""
    import httpx

    with httpx.Client(base_url=harness.url, timeout=30.0) as http:
        resp = http.post(
            "/jobs",
            json={
                "mode": "submit",
                "spec": _spec("block1").model_dump(mode="json"),
                "backend": None,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "async" not in data
        assert data["placed"] is True and data["provider_name"] == "fake"


def test_remote_submit_carries_queued_reasons(tmp_path: Path) -> None:
    """A job the pinned provider declines is accepted QUEUED, and the outcome
    collected over /settle carries that provider's reason (not a bare 'no slot
    free'); a placed outcome carries none."""
    h = _sync_harness(tmp_path, lambda n, b: _UnfitBackend(n, b))
    client = RemoteClient(h.url)
    try:
        outcome = client.submit(_spec("why"), backend="fake")
        assert outcome.state is JobState.QUEUED and not outcome.placed
        assert outcome.queued_reasons == [
            "fake offered no slot: no capacity in this test"
        ]
    finally:
        client.close()
        h.stop()


def test_remote_submit_placed_has_no_queued_reasons(harness: _Harness) -> None:
    client = RemoteClient(harness.url)
    try:
        outcome = client.submit(_spec("placed"))
        assert outcome.placed and outcome.queued_reasons == []
    finally:
        client.close()


def test_submit_outcome_wire_roundtrip_and_old_daemon_payload() -> None:
    from omnirun import wire
    from omnirun.client import SubmitOutcome

    out = SubmitOutcome(
        job_id="j-1",
        state=JobState.QUEUED,
        provider_name=None,
        placed=False,
        queued_reasons=["x offered no slot: auth expired — run `site-login`"],
    )
    data = json.loads(json.dumps(wire.submit_outcome_to_json(out)))
    assert wire.submit_outcome_from_json(data) == out
    # A daemon that predates the field sends no key: no reasons, no error.
    del data["queued_reasons"]
    assert wire.submit_outcome_from_json(data).queued_reasons == []


def test_remote_submit_reports_a_placement_frozen_on_unreachable(
    tmp_path: Path,
) -> None:
    """A place item that froze on an unreachable provider (it retries on a
    timer) settles the submit as PLACING-not-launched instead of pinning the
    client to the /settle long-poll until the provider comes back."""
    from omnirun.engine.outcomes import Unreachable

    prov = FakeAsyncProvider()
    prov.fail["rent"] = [Unreachable("ssh session expired")]
    h = _async_daemon(tmp_path, prov)
    client = RemoteClient(h.url)
    try:
        start = time.monotonic()
        outcome = client.submit(_spec("frozen"))
        assert time.monotonic() - start < 20.0
        assert outcome.state is JobState.PLACING and not outcome.placed
        assert outcome.provider_name == prov.name
    finally:
        client.close()
        h.stop()


def test_version_handshake_headers_and_too_old_client(harness: _Harness) -> None:
    import httpx

    from omnirun import wire

    with httpx.Client(base_url=harness.url) as http:
        resp = http.get("/healthz")
        assert resp.headers[wire.VERSION_HEADER] == wire.PROTOCOL_VERSION
        assert resp.headers[wire.MIN_VERSION_HEADER] == wire.MIN_SUPPORTED_PEER

        # A client below the daemon's floor is refused with the upgrade line.
        resp = http.get("/healthz", headers={wire.VERSION_HEADER: "0.0.1"})
        assert resp.status_code == 426
        assert "upgrade the client" in resp.json()["error"]


def test_remote_client_raises_upgrade_error_when_daemon_requires_newer(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnirun import wire

    monkeypatch.setattr(wire, "PROTOCOL_VERSION", "0.0.1")
    client = RemoteClient(harness.url)
    try:
        with pytest.raises(BackendError, match="upgrade"):
            client.list_jobs()
    finally:
        client.close()


def test_explain_endpoint_roundtrip(tmp_path: Path) -> None:
    """explain over HTTP: an unfit-everywhere job reads as held with the
    reason; the daemon serves the pure pass verdict from its live snapshot."""
    h = _sync_harness(tmp_path, lambda n, b: _UnfitBackend(n, b))
    client = RemoteClient(h.url)
    try:
        ids = client.enqueue(_spec("exp1"))
        deadline = time.monotonic() + 10.0
        exp = client.explain(ids[0])
        while time.monotonic() < deadline and not exp.verdict:
            exp = client.explain(ids[0])
        assert exp.job_id == ids[0]
        assert exp.verdict  # a verdict, whatever the engine got to
    finally:
        client.close()
        h.stop()


def test_remote_wait_reaches_succeeded(harness: _Harness) -> None:
    client = RemoteClient(harness.url)
    try:
        ids = client.enqueue(_spec("w1"))
        result = client.wait(ids, timeout=20.0)  # default until: succeeded
        assert result.timed_out is False
        assert result.states[ids[0]] is JobState.SUCCEEDED
    finally:
        client.close()


def test_remote_wait_times_out(tmp_path: Path) -> None:
    h = _sync_harness(tmp_path, lambda n, b: _UnfitBackend(n, b))
    client = RemoteClient(h.url)
    try:
        ids = client.enqueue(_spec("w2"))
        result = client.wait(ids, timeout=1.5)
        assert result.timed_out is True
        assert not result.states[ids[0]].terminal
    finally:
        client.close()
        h.stop()


def test_remote_wait_recovers_after_subscribed_feed_goes_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    subscribed = threading.Event()
    snapshotted = threading.Event()
    release_feed = threading.Event()

    def _silent_feed(_self: Daemon, _cursor: int, _follow: bool) -> Iterator[str]:
        subscribed.set()
        yield ": hello\n\n"
        release_feed.wait(6.0)  # open socket, no heartbeat or finish event

    monkeypatch.setattr(Daemon, "_serve_events", _silent_feed)
    monkeypatch.setattr("omnirun.client._WAIT_EVENT_IDLE_S", 0.25)
    monkeypatch.setattr("omnirun.client._WAIT_POLL_S", 0.05)
    spec = _spec("silent-feed")
    provider = FakeAsyncProvider()
    finished = asyncio.Event()
    provider.streams[spec.job_id] = [ScriptedStream(Stall(finished), exit_line(0))]
    h = _async_daemon(tmp_path, provider)
    client = RemoteClient(h.url)
    get = client._get

    def _after_snapshot(path: str, **kwargs: object) -> object:
        data = get(path, **kwargs)
        if path == f"/jobs/{spec.job_id}/status" and subscribed.is_set():
            snapshotted.set()
        return data

    def _finish() -> None:
        if snapshotted.wait(4.0):
            h.daemon._engine_loop().call_soon_threadsafe(finished.set)

    finisher = threading.Thread(target=_finish, daemon=True)
    try:
        assert client.submit(spec).placed
        monkeypatch.setattr(client, "_get", _after_snapshot)
        finisher.start()
        start = time.monotonic()
        result = client.wait([spec.job_id], until=JobState.SUCCEEDED, timeout=4.0)
        assert time.monotonic() - start < 4.0
        assert subscribed.is_set() and snapshotted.is_set()
        assert not result.timed_out
        assert result.states == {spec.job_id: JobState.SUCCEEDED}
    finally:
        release_feed.set()
        snapshotted.set()
        if finisher.ident is not None:
            finisher.join(timeout=1.0)
        client.close()
        h.stop()


@pytest.mark.parametrize("phase", ["headers", "body", "status"])
def test_remote_wait_deadline_bounds_stalled_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    started = threading.Event()
    status_started = threading.Event()
    release = threading.Event()

    def _silent_feed(_self: Daemon, _cursor: int, _follow: bool) -> Iterator[str]:
        started.set()
        if phase != "headers":
            yield ": hello\n\n"
        release.wait(3.0)

    monkeypatch.setattr(Daemon, "_serve_events", _silent_feed)
    h = _sync_harness(tmp_path, lambda n, b: _UnfitBackend(n, b))
    client = RemoteClient(h.url)
    try:
        ids = client.enqueue(_spec("wait-budget"))
        resolve_job = h.daemon._store.resolve_job

        def _stall_status(ref: str) -> JobRecord:
            if phase == "status" and started.is_set():
                status_started.set()
                release.wait(3.0)
            return resolve_job(ref)

        monkeypatch.setattr(h.daemon._store, "resolve_job", _stall_status)
        start = time.monotonic()
        result = client.wait(ids, timeout=0.4)
        assert time.monotonic() - start < 1.5
        assert started.is_set()
        if phase == "status":
            assert status_started.is_set()
        assert result.timed_out
        assert not result.states[ids[0]].terminal
    finally:
        release.set()
        client.close()
        h.stop()


def test_submit_many_enqueues_a_group(harness: _Harness) -> None:
    from omnirun.groups import expand_cells, parse_matrix

    client = RemoteClient(harness.url)
    try:
        base = _spec("grp")
        specs = expand_cells(base, parse_matrix("seed=0,1"), "grp-1")
        ids = client.submit_many(specs)
        assert len(ids) == 2
        result = client.wait(ids, until=None, timeout=20.0)  # any terminal
        assert not result.timed_out
        recs = {r.spec.job_id: r for r in client.list_jobs()}
        assert all(recs[j].spec.group == "grp-1" for j in ids)
    finally:
        client.close()
