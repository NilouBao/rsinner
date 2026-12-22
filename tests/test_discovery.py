import inspect
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest
from types import SimpleNamespace
from rsinner import Loop
from rsinner.discovery import impact, inventory, resolve, source_index, SourceWatch


def scale(x):
    return 2*x


class Attention:
    def forward(self, x):
        return self.project(x)

    def project(self, x):
        return scale(x)


class TestDiscovery(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(named_modules=lambda: [
            ("visual.mlp", Attention()), ("layers.0.self_attn", Attention()),
            ("layers.1.self_attn", Attention()), ("layers.2.mlp", Attention())])
        self.sites = inventory(self.model)
        self.index = source_index(self.model, self.sites)
        self.manifest = dict(host=dict(sites=resolve(self.sites, ["attention:*", "ffn"])),
                             slots={k: dict(source="def build(d): return scale", deps=[])
                                    for k in resolve(self.sites, ["attention:*", "ffn"])})
        self.edits = [(__file__, inspect.getsourcelines(scale)[1]+1, inspect.getsourcelines(scale)[1]+1)]

    def test_shared_helper_and_unbound_layer(self):
        info = impact(self.index, self.edits, self.manifest)
        self.assertEqual(len(info["affected"]), 3)
        self.assertFalse(info["requires_review"])
        self.assertNotIn("mlp:visual.mlp", self.index)
        del self.manifest["host"]["sites"]["ffn"]
        info = impact(self.index, self.edits+[(__file__, 1, 1)], self.manifest)
        self.assertEqual(info["unbound"], ["mlp:layers.2.mlp"])
        self.assertTrue(info["unknown"])
        self.assertTrue(info["requires_review"])

    def test_preview_infers_consumer_and_rejects_cycle(self):
        loop = Loop(":memory:", SimpleNamespace(ranks={0}), self.manifest)
        self.addCleanup(loop.db.close)
        k = "attention:layers.0.self_attn"
        patch = {"ffn": f"def build(d): return lambda x: d['{k}'](x)"}
        m, _ = loop.preview(loop.head, patch)
        self.assertEqual(m["slots"]["ffn"]["deps"], [k])
        with self.assertRaises(ValueError):
            loop.preview(loop.head, {**patch, k:"def build(d): return d['ffn']"})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            resolve(self.sites, ["attention", k])

    def test_file_scan_tracks_edit_without_exec(self):
        with tempfile.TemporaryDirectory() as work:
            copy = Path(work)/"helper.py"
            copy.write_text("def project(x):\n    return x\n")
            sub = Path(work) / "nested"
            sub.mkdir()
            alias = sub / ".." / copy.name
            idx = {"attention:layers.0.self_attn": dict(path="layers.0.self_attn", method="forward",
                   spans=[dict(file=str(alias), start=1, end=2)])}
            with patch("rsinner.discovery.source_index", return_value=idx):
                watch = SourceWatch(self.model)
            self.assertFalse(watch.scan(self.manifest)["edits"])
            with self.assertRaisesRegex(ValueError, "conflicting revisions"):
                watch.scan(self.manifest, revisions={alias: b"a", copy: b"b"})
            with self.assertRaisesRegex(ValueError, "outside indexed"):
                watch.scan(self.manifest, revisions={sub / "unknown.py": b"c"})
            name = "attention:layers.0.self_attn"
            bucketed = {"host": self.manifest["host"],
                        "slots": {f"{name}@{n}": self.manifest["slots"][name] for n in (1, 2)}}
            result = watch.scan(bucketed, revisions={copy: b"def project(x):\n    return 0\n"})
            self.assertEqual(result["direct"], [name+"@1", name+"@2"])
            another = watch.scan(bucketed, revisions={copy: b"def project(x):\n    return 1\n"})
            self.assertEqual(another["edits"], result["edits"])
            self.assertNotEqual(another["digests"], result["digests"])
            self.assertFalse(watch.scan(self.manifest)["edits"])
            copy.write_text("def project(x):\n    raise RuntimeError('do not run')\n")
            report = watch.scan(self.manifest)
            self.assertEqual(report["direct"], ["attention:layers.0.self_attn"])
            self.assertFalse(report["requires_review"])
