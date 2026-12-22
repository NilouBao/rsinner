from types import SimpleNamespace
import unittest
from demo import INITIAL, PATCH
from rsinner import Loop
from rsinner.vllm import VLLMAdapter, WorkerExtension


class TestAdapter(unittest.IsolatedAsyncioTestCase):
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

        loop = Loop(":memory:", VLLMAdapter(Engine(), [0], Gate()), INITIAL)
        self.addCleanup(loop.db.close)
        await loop.apply(loop.head, PATCH)
        self.assertEqual(worker.model_runner.rsi_slots.call("forward", 5), 16)
        self.assertEqual(events, ["close","wait","sync","inspect","prepare",
                                  "activate","commit","resume","open"])
