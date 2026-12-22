import unittest

from demo import INITIAL, PATCH
from rsinner import Loop, RecoveryRequired, Slots


class TestReplica(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        class Replica:
            ranks = {0, 1}
            split_prepare = True
            paused = False
            ops = []
            mode = None
            workers = [Slots(r, INITIAL) for r in range(2)]

            async def pause(self):
                self.paused = True

            async def resume(self):
                self.paused = False

            async def broadcast(self, op, tx, base, candidate):
                self.ops.append(op)
                rows = []
                for i, worker in enumerate(self.workers):
                    if op == "materialize":
                        row = dict(worker.rpc("inspect", tx, base), op=op)
                    elif i and op == "activate" and self.mode == "partial":
                        row = dict(worker.rpc("inspect", tx, base), op=op, error="injected")
                    else:
                        row = worker.rpc(op, tx, base, candidate)
                    if op == "prepare":
                        row["strategy"] = "capture" if i and self.mode == "different" else "reuse"
                    if i and op == "prepare":
                        if self.mode == "stale":
                            row["tx"] = "stale"
                        if self.mode == "wrong":
                            row["prepared"] = base
                        if self.mode == "restart":
                            row["worker"] = "replacement"
                        if self.mode == "missing":
                            continue
                    rows.append(row)
                return rows

        self.adapter = Replica()
        self.loop = Loop(":memory:", self.adapter, INITIAL, diagnostic=True)
        self.addCleanup(self.loop.db.close)
        self.base = self.loop.head

    async def test_preflight_consensus(self):
        for mode in ("different", "wrong"):
            self.adapter.mode = mode
            with self.assertRaises(RuntimeError):
                await self.loop.apply(self.base, PATCH)
            self.assertNotIn("materialize", self.adapter.ops)
            self.assertEqual(self.loop.head, self.base)
            self.assertFalse(self.adapter.paused)

    async def test_warm_does_not_activate(self):
        target = await self.loop.prewarm(self.base, PATCH)
        self.assertNotEqual(target, self.loop.head)
        self.assertEqual(self.base, self.loop.head)
        self.assertEqual(self.adapter.ops, ["inspect", "prepare", "materialize", "abort"])
        self.assertEqual(self.loop.history()[-1]["phase"], "prewarmed")
        self.assertFalse(self.adapter.paused)
        self.assertFalse(self.loop.db.execute("SELECT tx FROM pending").fetchone())
        self.assertEqual([w.call("forward", 5) for w in self.adapter.workers], [12, 12])

    async def test_partial_activation(self):
        self.adapter.mode = "partial"
        with self.assertRaisesRegex(RuntimeError, "injected"):
            await self.loop.apply(self.base, PATCH)
        self.assertIn("materialize", self.adapter.ops)
        self.assertEqual([w.call("forward", 5) for w in self.adapter.workers], [12, 12])
        self.assertEqual(self.loop.history()[-1]["phase"], "aborted")

    async def test_stale(self):
        await self.fenced("stale")

    async def test_missing(self):
        await self.fenced("missing")

    async def test_restart(self):
        await self.fenced("restart")

    async def fenced(self, mode):
        self.adapter.mode = mode
        with self.assertRaises(RecoveryRequired):
            await self.loop.apply(self.base, PATCH)
        self.assertTrue(self.adapter.paused)
        self.assertNotIn("materialize", self.adapter.ops)
        self.assertEqual(self.loop.head, self.base)
