import asyncio
import unittest
from rsinner import Loop, RecoveryRequired, Slots, StatePolicy
from demo import INITIAL, PATCH


class TestState(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.live = {"policy": 1}
        self.cache = ["old KV"]
        self.rejected = set()
        self.validated = []
        self.worker = Slots(0, INITIAL)
        test = self

        class Adapter:
            ranks = {0}
            paused = False

            async def pause(self):
                self.paused = True

            async def resume(self):
                self.paused = False

            async def broadcast(self, op, *args):
                row = test.worker.rpc(op, *args)
                if op == "activate":
                    test.live["policy"] = 2
                    test.cache.append("dirty")
                return [row]

        self.adapter = Adapter()

        def apply_state(settings):
            self.live.clear()
            self.live.update(settings)
            return True

        def invalidate(changed):
            self.cache.clear()
            return True

        async def verify(version, kind):
            self.assertTrue(self.adapter.paused)
            self.assertEqual(self.cache, [])
            self.assertEqual(self.worker.rpc("inspect", None, None)["version"], version)
            self.cache.append("verification KV")
            self.validated.append((kind, self.live["policy"]))
            return {"ok": kind not in self.rejected, "output": self.worker.call("forward", 5)}

        self.policy = StatePolicy(snapshot=lambda: self.live, install=apply_state,
                                  invalidate=invalidate, verify=verify)
        self.loop = Loop(":memory:", self.adapter, INITIAL, state=self.policy, diagnostic=True)
        self.addCleanup(self.loop.db.close)
        self.base = self.loop.head

    async def test_host_checkpoint_and_clean_cache(self):
        new = await self.loop.apply(self.base, PATCH)
        await self.loop.restore(new, self.base)
        self.assertEqual(self.validated, [("apply", 2), ("restore", 1)])
        self.assertFalse(self.cache)
        self.assertEqual(self.live["policy"], 1)
        self.assertEqual(self.loop.head, self.base)

    async def test_canary_aborts_before_commit(self):
        self.rejected.add("apply")
        with self.assertRaisesRegex(RuntimeError, "canary rejected"):
            await self.loop.apply(self.base, PATCH)
        self.assertEqual(self.validated, [("apply", 2), ("abort", 1)])
        self.assertFalse(self.adapter.paused)
        self.assertEqual(self.loop.head, self.base)
        self.assertFalse(self.cache)
        self.assertEqual(self.loop.history()[-1]["phase"], "aborted")

    async def test_failed_rollback_remains_fenced(self):
        self.rejected.update({"apply", "abort"})
        with self.assertRaises(RecoveryRequired):
            await self.loop.apply(self.base, PATCH)
        self.assertTrue(self.adapter.paused)
        self.assertTrue(self.loop.db.execute("SELECT tx FROM pending").fetchone())

    async def test_cancellation_keeps_evidence(self):
        async def cancel(*args):
            raise asyncio.CancelledError
        self.policy.verify = cancel
        with self.assertRaises(asyncio.CancelledError):
            await self.loop.apply(self.base, PATCH)
        self.assertTrue(self.adapter.paused)
        self.assertEqual(self.loop.history()[-1]["phase"], "recovery_required")
