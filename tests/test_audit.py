import os
from pathlib import Path
import tempfile
import unittest

from rsinner import Loop, Slots
from rsinner.bindings import NATIVE
from rsinner.audit import audit_sglang


class TestAudit(unittest.IsolatedAsyncioTestCase):
    async def test_roundtrip_and_missing_evidence(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "run.sqlite"
        names = ["attention", "moe", "lm_head"]
        manifest = {"host": {"engine": "sglang", "model": "fixture",
                             "sites": {k: {} for k in names}},
                    "slots": {k: {"source": NATIVE, "deps": []} for k in names}}
        slots = Slots(0, manifest)

        class Link:
            ranks = {0}

            async def pause(self): pass
            async def resume(self): pass
            async def broadcast(self, *args):
                return [slots.rpc(*args)]

        loop = Loop(path, Link(), manifest, diagnostic=True)
        self.addCleanup(loop.db.close)
        base = loop.head

        def record(stage, changed=()):
            row = dict(stage=stage, pid=os.getpid(), nparam=10, pointers="mock", version=loop.head,
                       hits=dict.fromkeys(names, 3), tokens=[42]*3 if "lm_head" in changed else [1,2,3],
                       signals={k: 42 if k == "lm_head" else [1.0, 0] for k in changed})
            loop.record(loop.head, probe=row)

        record("native")
        with self.assertRaisesRegex(ValueError, "injected failure"):
            await loop.apply(base, {"lm_head": "def build(d): raise ValueError('injected failure')",
                                    "attention": NATIVE+" "})
        record("abort")
        for group in [[k] for k in names] + [names]:
            await loop.apply(base, {k: NATIVE+" " for k in group})
            record("joint" if group == names else "patch-"+group[0], group)
            await loop.restore(loop.head, base)
            record("final" if group == names else "restore-"+group[0])

        result = audit_sglang(path)
        self.assertEqual(len(result["rows"]), 10)
        self.assertEqual(len(result["steps"]), 9)
        with loop.db:
            loop.db.execute("DELETE FROM events WHERE phase='activate'")
        with self.assertRaisesRegex(ValueError, "incomplete commit"):
            audit_sglang(path)
        with loop.db:
            loop.db.execute("INSERT INTO pending VALUES (1,'incomplete')")
        with self.assertRaisesRegex(ValueError, "unresolved"):
            audit_sglang(path)
