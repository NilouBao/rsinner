from types import SimpleNamespace
import unittest
from unittest.mock import patch
from demo import INITIAL, PATCH
from rsinner import Loop, Topology
from rsinner.vllm import VLLMAdapter, WorkerExtension
from rsinner.bindings import NATIVE


class TestAdapter(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        layout = Topology()
        self.pc = SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1,
            pipeline_parallel_size=1, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=False,
            world_size=1, world_size_across_dp=1)
        fake = patch.object(Topology, "attest", return_value=layout.proof(0, layout.members(0)))
        fake.start()
        self.addCleanup(fake.stop)

    async def test_upstream_methods(self):
        class Attention:
            def forward(self, x):
                return x*2
        layer = Attention()
        param = SimpleNamespace(device=SimpleNamespace(type="cpu"), data_ptr=lambda: 100)
        model = SimpleNamespace(named_modules=lambda: [("layers.1.self_attn", layer)],
                                named_parameters=lambda: [("q", param)])
        worker = WorkerExtension()
        worker.rank = 0
        worker.model_runner = SimpleNamespace(get_model=lambda: model)
        worker.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            parallel_config=self.pc,
            cache_config=SimpleNamespace(enable_prefix_caching=True))
        desc = dict(path="layers.1.self_attn", type="Attention", method="forward")
        initial = {"host": {"sites": {"attention": desc}},
                   "slots": {"attention": {"source": NATIVE, "deps": []}}}
        with self.assertRaisesRegex(RuntimeError, "prefix"):
            worker.rsi_install_methods(initial)
        worker.vllm_config.cache_config.enable_prefix_caching = False
        initial = Topology().bind(initial)
        snap = worker.rsi_install_methods(initial)
        class Adapter:
            ranks = {0}
            topology = Topology()
            async def pause(self): pass
            async def resume(self): pass
            async def broadcast(self, *args):
                return [worker.rsi_transition(*args)]
        loop = Loop(":memory:", Adapter(), initial)
        self.addCleanup(loop.db.close)
        base = loop.head
        self.assertEqual(snap["version"], base)
        self.assertEqual(layer.forward(3), 6)
        await loop.apply(base, {"attention": "def build(d): return lambda old, record, x: old(x)+1"})
        self.assertEqual(layer.forward(3), 7)
        await loop.restore(loop.head, base)
        self.assertEqual(layer.forward(3), 6)
        self.assertEqual(worker.rsi_method_snapshot()["calls"]["attention"], 3)

    async def test_contract(self):
        events = []
        worker = WorkerExtension()
        worker.rank = 0
        worker.model_runner = SimpleNamespace()
        cfg = SimpleNamespace(enforce_eager=False)
        worker.vllm_config = SimpleNamespace(model_config=cfg, parallel_config=self.pc)
        with self.assertRaises(RuntimeError):
            worker.rsi_install(INITIAL)
        cfg.enforce_eager = True
        initial = Topology().bind(INITIAL)
        worker.rsi_install(initial)

        class Gate:
            async def close_and_drain(self):
                events.append("close")

            async def assert_idle_and_synchronize(self):
                events.append("sync")

            async def open(self):
                events.append("open")

        class Engine:
            vllm_config = worker.vllm_config
            async def pause_generation(self, mode):
                events.append(mode)

            async def collective_rpc(self, method, args):
                events.append(args[0])
                return [getattr(worker, method)(*args)]

            async def resume_generation(self):
                events.append("resume")

        loop = Loop(":memory:", VLLMAdapter(Engine(), [0], Gate()), initial)
        self.addCleanup(loop.db.close)
        await loop.apply(loop.head, PATCH)
        self.assertEqual(worker.model_runner.rsi_slots.call("forward", 5), 16)
        self.assertEqual(events, ["close","wait","sync","inspect","prepare",
                                  "activate","commit","resume","open"])
