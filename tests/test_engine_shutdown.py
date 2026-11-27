"""SIGTERM correctness (ENGINE.md / ROBUST-3): a daemon engine with a HUNG
provider terminates in well under 5 seconds, the in-flight work item's intent
survives at its stage (no unwind on shutdown), and a successor engine adopts
it cleanly."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from collections.abc import Sequence
from pathlib import Path

from omnirun.engine.engine import Engine
from omnirun.engine.providertypes import BatchObservation, resource_key
from omnirun.models import JobRecord, JobState, Slot
from omnirun.state.store import Store
from tests.enginefakes import Cloud, FakeAsyncProvider, make_slot, make_spec


def make_engine(
    store: Store, provider: FakeAsyncProvider, slots: list[Slot], tmp_path: Path
) -> Engine:
    return Engine(
        store,
        {provider.name: provider},
        slots=lambda: slots,
        artifacts_dir=tmp_path / "artifacts",
        poll_interval=0.05,
        cancel_grace_s=0.5,
    )


def test_sigterm_exits_fast_intent_preserved_and_adoptable(
    gated_store: Store, tmp_path: Path
) -> None:
    cloud = Cloud()
    hung = FakeAsyncProvider(cloud=cloud)
    hung.gates["boot"] = asyncio.Event()  # never set: the provider hangs
    engine = make_engine(gated_store, hung, [make_slot()], tmp_path)

    elapsed: list[float] = []

    async def main() -> None:
        engine.submit(make_spec("j1"))
        daemon = asyncio.create_task(engine.run_forever())
        # Let the pass run and the place item reach the hung boot stage.
        for _ in range(100):
            row = gated_store.get_intent("j1")
            if row is not None and row.stage == "boot":
                break
            await asyncio.sleep(0.01)
        os.kill(os.getpid(), signal.SIGTERM)
        start = time.monotonic()
        await daemon
        elapsed.append(time.monotonic() - start)

    asyncio.run(main())
    assert elapsed and elapsed[0] < 5.0, f"shutdown took {elapsed[0]:.1f}s (ROBUST-3)"

    # The work item persisted its stage: adoptable, nothing unwound.
    row = gated_store.get_intent("j1")
    assert row is not None and row.kind == "place" and row.stage == "boot"
    rec = gated_store.load_job("j1")
    assert rec is not None and rec.state is JobState.PLACING
    assert [e.action for e in gated_store.job_events_for("j1")] == [
        "submit",
        "reserve",
        "provision",
    ]

    # A successor engine adopts and completes without a duplicate provision.
    healthy = FakeAsyncProvider(cloud=cloud)
    healthy.observe["j1"] = True
    successor = make_engine(gated_store, healthy, [make_slot()], tmp_path)
    asyncio.run(successor.run_until_quiescent())
    assert [e.action for e in gated_store.job_events_for("j1")] == [
        "submit",
        "reserve",
        "provision",
        "activate",
        "finish",
        "capture",
        "reap",
    ]
    assert cloud.create_calls == [resource_key("j1")]
    rec = gated_store.load_job("j1")
    assert rec is not None and rec.state is JobState.SUCCEEDED and rec.reaped


class _GatedBatchProvider(FakeAsyncProvider):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.gates["batch"] = asyncio.Event()
        self.poll_started = asyncio.Event()
        self.poll_exited = asyncio.Event()

    async def observe_batch(self, jobs: Sequence[JobRecord]) -> list[BatchObservation]:
        self.poll_started.set()
        try:
            return await super().observe_batch(jobs)
        finally:
            self.poll_exited.set()


def test_hung_observation_does_not_pin_resident_engine(
    gated_store: Store, tmp_path: Path
) -> None:
    async def main() -> None:
        hung = _GatedBatchProvider("hung")
        healthy = _GatedBatchProvider("healthy")
        healthy.batch["j2"] = BatchObservation("j2", result=0)
        engine = Engine(
            gated_store,
            {provider.name: provider for provider in (hung, healthy)},
            slots=lambda: [make_slot("hung", "k1"), make_slot("healthy", "k2")],
            artifacts_dir=tmp_path / "artifacts",
            observe_streams=False,  # exercise the fallback without a silence delay
            poll_interval=60,  # no timer wake inside the test's deadline
        )
        engine.submit(make_spec("j1").model_copy(update={"only_backend": "hung"}))
        stop = asyncio.Event()
        daemon = asyncio.create_task(engine.run_forever(stop=stop))
        try:
            async with asyncio.timeout(5):
                await hung.poll_started.wait()
                engine.submit(
                    make_spec("j2").model_copy(update={"only_backend": "healthy"})
                )
                await healthy.poll_started.wait()
                rec = gated_store.load_job("j2")
                assert rec is not None and rec.state is JobState.RUNNING

                # Give the scheduler one more pass while BOTH calls are still
                # in flight; neither may be relaunched. Only the terminal
                # result can wake it to start capture after this pass.
                baseline = engine.pass_count
                engine.wake()
                while engine.pass_count == baseline:
                    await asyncio.sleep(0)
                healthy.gates["batch"].set()
                while (rec := gated_store.load_job("j2")) is None or not rec.reaped:
                    await asyncio.sleep(0)
                assert hung.batch_calls == [["j1"]]
                assert healthy.batch_calls == [["j2"]]
                assert not hung.poll_exited.is_set()
        finally:
            stop.set()
            await asyncio.wait_for(daemon, timeout=2)
        assert hung.poll_exited.is_set()

    asyncio.run(main())
    assert [e.action for e in gated_store.job_events_for("j1")] == [
        "submit",
        "reserve",
        "provision",
        "activate",
    ]
    assert [e.action for e in gated_store.job_events_for("j2")] == [
        "submit",
        "reserve",
        "provision",
        "activate",
        "finish",
        "capture",
        "reap",
    ]
