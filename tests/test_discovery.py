import inspect
import unittest
from types import SimpleNamespace
from rsinner import Loop
from rsinner.discovery import impact, inventory, resolve, source_index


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
