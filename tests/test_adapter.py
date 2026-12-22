from types import SimpleNamespace
import unittest
from demo import INITIAL, PATCH
from rsinner import Loop
from rsinner.vllm import VLLMAdapter, WorkerExtension
from rsinner.bindings import NATIVE


class TestAdapter(unittest.IsolatedAsyncioTestCase):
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
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1,
                                            data_parallel_size=1),
            cache_config=SimpleNamespace(enable_prefix_caching=True))
        desc = dict(path="layers.1.self_attn", type="Attention", method="forward")
        initial = {"host": {"sites": {"attention": desc}},
                   "slots": {"attention": {"source": NATIVE, "deps": []}}}
        with self.assertRaisesRegex(RuntimeError, "prefix"):
            worker.rsi_install_methods(initial)
        worker.vllm_config.cache_config.enable_prefix_caching = False
        snap = worker.rsi_install_methods(initial)
        class Adapter:
            ranks = {0}
            async def pause(self): pass
            async def resume(self): pass
            async def broadcast(self, *args):
                return [worker.rsi_transition(*args)]
        loop = Loop(":memory:", Adapter(), initial, diagnostic=True)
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
        worker.vllm_config = SimpleNamespace(model_config=cfg)
        with self.assertRaises(RuntimeError):
            worker.rsi_install(INITIAL)
        cfg.enforce_eager = True
        worker.rsi_install(INITIAL)

        class Gate:
            async def close_and_drain(self):
                events.append("close")

            async def assert_idle_and_synchronize(self):
                events.append("sync")

            async def open(self):
                events.append("open")

        class Engine:
            async def pause_generation(self, mode):
                events.append(mode)

            async def collective_rpc(self, method, args):
                events.append(args[0])
                return [getattr(worker, method)(*args)]

            async def resume_generation(self):
                events.append("resume")

        loop = Loop(":memory:", VLLMAdapter(Engine(), [0], Gate()), INITIAL, diagnostic=True)
        self.addCleanup(loop.db.close)
        await loop.apply(loop.head, PATCH)
        self.assertEqual(worker.model_runner.rsi_slots.call("forward", 5), 16)
        self.assertEqual(events, ["close","wait","sync","inspect","prepare",
                                  "activate","commit","resume","open"])
