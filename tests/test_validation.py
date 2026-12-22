import asyncio
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from examples.audit_dsv41 import summarize
from examples.dsv41_run import Control, scenario, validation_settings
from examples.dsv41_worker import BAD, NONFINITE, SLOT, Extension
from rsinner import Slots
from rsinner.validation import _hash_blocks, replay_ranks


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_bound_and_order(self):
        for limit in (1, 2, 4, 8):
            active = peak = 0

            async def work(rank):
                nonlocal active, peak
                active += 1
                peak = max(active, peak)
                for _ in range(8 - rank):
                    await asyncio.sleep(0)
                active -= 1
                return rank + 1

            results = await replay_ranks(reversed(range(8)), work, concurrency=limit)
            self.assertEqual(list(results.items()), [(i, i+1) for i in range(8)])
            self.assertEqual(peak, limit)

    async def test_failure_joins_siblings_and_pauses(self):
        active = set()

        async def work(rank):
            active.add(rank)
            try:
                await asyncio.sleep(0)
                if rank == 1:
                    raise RuntimeError("injected")
                await asyncio.Event().wait()
            finally:
                active.remove(rank)

        engine = SimulatedEngine()
        link = SimulatedControl(engine, validation_settings({"DS_REPLAY_CONCURRENCY": "8"}))
        link.one = work
        await link.pause()
        with self.assertRaises(ConnectionError):
            await asyncio.wait_for(link.replay("x"), 3)
        self.assertTrue(link.closed and engine.paused)
        self.assertFalse(active)

    async def test_cancellation_drains_children(self):
        active = set()
        ready = asyncio.Event()

        async def work(rank):
            active.add(rank)
            if len(active) == 2:
                ready.set()
            try:
                await asyncio.Event().wait()
            finally:
                active.remove(rank)

        task = asyncio.create_task(replay_ranks(range(8), work, concurrency=2))
        await asyncio.wait_for(ready.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(active)

    def test_digest_covers_order_and_tail(self):
        blocks = [b"a", b"b", b"c", b"tail"]
        def digest(parts, workers=3, shape=7):
            return _hash_blocks(["uint8", [shape]], iter(parts), workers)
        self.assertEqual(digest(blocks, 1), digest(blocks, 4))
        for changed in (blocks[::-1], blocks[:-1], blocks[:-1]+[b"tails"]):
            self.assertNotEqual(digest(blocks), digest(changed))
        self.assertNotEqual(digest(blocks), digest(blocks, shape=8))

    def test_invalid_options(self):
        for key, value in [("DS_REPLAY_CONCURRENCY", "3"), ("DS_HASH_WORKERS", "-1"),
                           ("DS_DEVICE_COMPARE", "false")]:
            with self.assertRaises(ValueError):
                validation_settings({key: value})

    async def test_ledger_for_serial_and_parallel_transport(self):
        for limit in (1, 8):
            settings = validation_settings({"DS_REPLAY_CONCURRENCY": str(limit)})
            host = dict(model="simulation", image="none", package={}, config={}, validation=settings)
            link = SimulatedControl(SimulatedEngine(), settings)
            with TemporaryDirectory() as folder:
                path = Path(folder) / "sim.sqlite"
                log = io.StringIO()
                with redirect_stdout(log):
                    await scenario(link, path, host)
                records = path.with_suffix(".records")
                text = "CONFIG {}\nREADY 0\n" + log.getvalue()
                records.write_text(text, encoding="utf-8")
                result = summarize(path)
                self.assertEqual(result["mismatches"], 64)
                self.assertEqual(result["validation"], settings)
                self.assertEqual(result["pending"], [])
                self.assertEqual(result["requests"], 256)
                # Change every raw and matching output hash together. A simple
                # cross-run comparison passes, the persisted proof must fail.
                records.write_text(text.replace('"original"', '"changed"'), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "proof mismatch"):
                    summarize(path)


class SimulatedEngine:
    """Transport fixture only. No inference backend or actual graph execution."""
    paused = False

    async def resume_generation(self):
        self.paused = False

    async def pause_generation(self, **kw):
        self.paused = True


class Worker(Extension):
    def __init__(self, rank, manifest):
        self._ds = Slots(rank, manifest)
        self.calls = 0
        self.trace = []

    def ds_sync(self):
        return self._ds.rpc("inspect", None, None)


class SimulatedControl(Control):
    workers = ()

    async def one(self, rank):
        if self.engine.paused:
            raise RuntimeError("paused")
        self.seq += 1
        await asyncio.sleep(0)
        worker = self.workers[rank]
        source = worker._ds.live[0]["slots"][SLOT]["source"]
        valid = source not in (BAD, NONFINITE)
        worker.calls += 4
        worker.trace.extend([dict(ok=int(valid), finite=1, dtype="bf16", shape=[1, 4],
                                  raw="original", output="original" if valid else "fault")] * 4)
        return [1, 2, 3, 4]

    async def rpc(self, op, *args):
        self.times.setdefault(op, 0)
        if op == "ds_install":
            self.workers = [Worker(rank, args[0]) for rank in sorted(self.ranks)]
            return [dict(w.ds_sync(), heads=["proj"], pointers="cpu", nparam=1) for w in self.workers]
        if op == "ds_sync":
            return [w.ds_sync() for w in self.workers]
        if op == "ds_transition":
            return [w.ds_transition(*args) for w in self.workers]
        if op == "ds_resources":
            return [dict(rank=w._ds.rank, worker=w._ds.worker, pid=w.ds_sync()["pid"],
                         nparam=1, counters=1, pointers="cpu", projection={"proj": "fixed"},
                         timing_ms=dict(sync=self.seq, parameters=1, projection=2)) for w in self.workers]
        if op == "ds_trace":
            if args[0]:
                for worker in self.workers:
                    worker.trace = []
            return [dict(w.ds_sync(), calls=w.calls, graphs=w.calls, trace=w.trace) for w in self.workers]
        raise AssertionError(op)
