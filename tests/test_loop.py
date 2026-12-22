import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from demo import INITIAL, PATCH
from rsinner import Loop, RecoveryRequired
from rsinner.local import Local


class TestLoop(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "db.sqlite"
        self.engine = Local(INITIAL)
        self.addCleanup(self.engine.close)
        self.loop = Loop(self.path, self.engine, INITIAL, diagnostic=True)
        self.addCleanup(self.loop.db.close)
        self.base = self.loop.head

    async def test_roundtrip(self):
        a = await self.engine.broadcast("inspect")
        self.assertEqual(self.loop.preview(self.base, PATCH)[1], ["kernel", "forward"])
        new = await self.loop.apply(self.base, PATCH)
        self.assertEqual(await self.engine.call("forward", 5), [16,16])
        b = await self.engine.broadcast("inspect")
        for x,y in zip(a,b):
            self.assertEqual(x["pid"], y["pid"])
            self.assertEqual(x["objects"]["unused"], y["objects"]["unused"])
            self.assertNotEqual(x["objects"]["forward"], y["objects"]["forward"])
        with self.assertRaises(ValueError):
            await self.loop.apply(self.base, PATCH)
        self.assertEqual(await self.loop.restore(new, self.base), self.base)
        self.assertEqual(await self.engine.call("forward", 5), [12,12])

    async def test_partial_activation(self):
        self.engine.fail.add(("activate", 1))
        with self.assertRaisesRegex(RuntimeError, "injected"):
            await self.loop.apply(self.base, PATCH)
        self.assertEqual(self.loop.history()[-1]["phase"], "aborted")
        self.assertEqual(await self.engine.call("forward", 5), [12,12])

    async def test_bad_source(self):
        with self.assertRaisesRegex(RuntimeError, "SyntaxError"):
            await self.loop.apply(self.base, {"kernel": "bad syntax"})
        self.assertEqual(self.base, self.loop.head)
        self.assertFalse(self.engine.paused)

    async def test_commit_loss(self):
        self.engine.fail.add(("commit", 1))
        with self.assertRaises(RecoveryRequired):
            await self.loop.apply(self.base, PATCH)
        self.assertTrue(self.engine.paused)
        self.assertNotEqual(self.base, self.loop.head)
        replacement = Local(self.loop.version(self.loop.head))
        self.addCleanup(replacement.close)
        loop = Loop(self.path, replacement, INITIAL, diagnostic=True)
        self.addCleanup(loop.db.close)
        with self.assertRaises(RecoveryRequired):
            await loop.restore(loop.head, self.base)
        await loop.confirm_restart()
        self.assertEqual(await replacement.call("forward", 5), [16,16])
        await loop.restore(loop.head, self.base)
        self.assertEqual(await replacement.call("forward", 5), [12,12])
