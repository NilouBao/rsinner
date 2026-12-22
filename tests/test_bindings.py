import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from rsinner.bindings import EagerBindings, NATIVE
from rsinner import Loop, RecoveryRequired
from rsinner.sglang import _Adapter, discover, Worker, Session, _scheduler_main

PATCH = """def build(d):
    def forward(orig, record, x):
        record("new")
        return orig(x) * 2
    return forward"""

def fixture():
    class Layer:
        def forward(self, x):
            return x+1
    model = Layer()
    spec = {"host": {"device": "cpu"}, "slots": {"attn": {"source": NATIVE, "deps": []}}}
    return model, spec, {"attn": (model, "forward")}


class TestBinding(unittest.TestCase):
    def test_graph_rejected(self):
        layer, manifest, sites = fixture()
        with self.assertRaises(ValueError):
            EagerBindings(0, manifest, sites, eager=False)
        self.assertNotIn("forward", vars(layer))

    def test_duplicate_owner(self):
        layer, manifest, sites = fixture()
        sites["alias"] = sites["attn"]
        manifest["slots"]["alias"] = manifest["slots"]["attn"]
        with self.assertRaises(ValueError):
            EagerBindings(0, manifest, sites, eager=True)
        self.assertNotIn("forward", vars(layer))

    def test_real_call_and_reversal(self):
        layer, manifest, sites = fixture()
        binding = EagerBindings(0, manifest, sites, eager=True)
        self.assertEqual(layer.forward(5), 6)
        class Link:
            ranks = {0}
            async def pause(self): pass
            async def resume(self): pass
            async def broadcast(self, *args):
                return [binding.rpc(*args)]
        loop = Loop(":memory:", Link(), manifest, diagnostic=True)
        self.addCleanup(loop.db.close)
        base = loop.head
        new = asyncio.run(loop.apply(base, {"attn": PATCH}))
        self.assertEqual(layer.forward(5), 12)
        self.assertEqual(binding.snapshot()["signals"], {"attn":"new"})
        asyncio.run(loop.restore(new, base))
        self.assertEqual(layer.forward(5), 6)
        self.assertEqual(binding.snapshot()["calls"], {"attn":3})
        self.assertFalse(binding.snapshot()["signals"])
        binding.unbind()
        self.assertNotIn("forward", vars(layer))

    def test_rebinding_detected(self):
        layer, manifest, sites = fixture()
        binding = EagerBindings(0, manifest, sites, eager=True)
        layer.forward = lambda x: x
        with self.assertRaises(RuntimeError):
            binding.snapshot()

    def test_discovery(self):
        layer, _, _ = fixture()
        layer.experts = []
        model = SimpleNamespace(named_modules=lambda: [
             ("x.self_attn",layer),("x.mlp",layer),
             ("logits",SimpleNamespace(_compute_lm_head=lambda:None))])
        self.assertEqual(set(discover(model)), {"moe","lm_head","attention"})

    def test_select_individual_layers(self):
        layer, _, _ = fixture()
        model = SimpleNamespace(named_modules=lambda: [
            ("visual.mlp", layer), ("model.layers.0.mlp", layer),
            ("model.layers.2.mlp", layer)])
        sites = discover(model, include_paths=True)
        self.assertEqual(sites["mlp"]["path"], "model.layers.0.mlp")
        self.assertEqual(sites["mlp:model.layers.2.mlp"]["method"], "forward")
        self.assertNotIn("mlp:visual.mlp", sites)

    def test_wait_for_cleanup_before_control(self):
        # A reply may be delivered one scheduler iteration before batch cleanup.
        replies = []
        requests = [("discover", ())]
        pipe = SimpleNamespace(recv=requests.pop, poll=lambda: bool(requests),
                               send=replies.append, close=lambda: None)
        class FakeScheduler:
            idle = False
            tp_worker = SimpleNamespace(model_runner=SimpleNamespace(
                model=SimpleNamespace(named_modules=lambda: [])))
            def is_fully_idle(self):
                return self.idle
            def ingest_requests(self):
                self.idle = True
        original = FakeScheduler.ingest_requests
        def run():
            scheduler = FakeScheduler()
            scheduler.ingest_requests()
            self.assertFalse(replies)
            scheduler.ingest_requests()
            self.assertEqual(replies, [(True, {})])
        api = SimpleNamespace(Scheduler=FakeScheduler, run_scheduler_process=run)
        with patch.dict("sys.modules", {"sglang.srt.managers": SimpleNamespace(scheduler=api)}):
            _scheduler_main(pipe)
        self.assertIs(FakeScheduler.ingest_requests, original)

    def test_failed_identity_check_fences_session(self):
        import threading
        session = Session.__new__(Session)
        session._owner = threading.get_ident()
        session._closed = False
        session._adapter = _Adapter(SimpleNamespace(send=lambda _:None, poll=lambda _:True,
                                                    recv=lambda:(False, "lost binding")), 1)
        with self.assertRaises(RecoveryRequired):
            session.snapshot()
        with self.assertRaises(RecoveryRequired):
            session.generate()

    def test_restored_version_can_fail_output_check(self):
        events = []
        session = Session.__new__(Session)
        session._adapter = SimpleNamespace(blocked=False)
        session._loop = SimpleNamespace(restore=object(),
                                       record=lambda key, **data: events.append((key, data)))
        session._transaction = lambda _, key: (key, 3.5)
        self.assertEqual(session.restore("old", verify=lambda obj, ms: ms == 3.5), ("old", 3.5))
        self.assertFalse(session._adapter.blocked)
        with self.assertRaisesRegex(RecoveryRequired, "output unverified"):
            session.restore("old", verify=lambda obj, ms: False)
        self.assertTrue(session._adapter.blocked)
        self.assertFalse(events[-1][1]["rollback_verified"])
        self.assertFalse(session._verifying)

    def test_scheduler_drain(self):
        worker = Worker()
        runner = SimpleNamespace(model=object(),device="cpu")
        scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner),
            is_fully_idle=lambda:False, flush_cache=lambda **kw:False)
        with self.assertRaisesRegex(RuntimeError, 'not idle'):
            worker.execute(scheduler, "pause", ())
        scheduler.is_fully_idle = lambda:True
        with patch.dict("sys.modules",torch=SimpleNamespace()):
            with self.assertRaisesRegex(RuntimeError, "invalidation"):
                worker.execute(scheduler, "pause", ())
        self.assertTrue(worker.fenced)

    def test_lost_reply_fences(self):
        fake = SimpleNamespace(send=lambda _:None, poll=lambda _:False)
        adapter = _Adapter(fake, 0)
        with self.assertRaises(ConnectionError):
            adapter.send("pause")
        self.assertTrue(adapter.blocked)
        with self.assertRaises(ConnectionError):
            adapter.send("resume")
