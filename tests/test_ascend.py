import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from rsinner import RecoveryRequired, Topology
from rsinner.ascend import (EAGER, GRAPH, DecodeExtension, EagerExtension,
                           configure, open_eager)
from rsinner.bindings import NATIVE


def config(t=Topology(), *, graph=False):
    return NS(
        additional_config={"enable_rsinner": True},
        model_config=NS(enforce_eager=not graph),
        parallel_config=NS(worker_extension_cls="", tensor_parallel_size=t.tp, data_parallel_size=t.dp,
                           pipeline_parallel_size=t.pp, prefill_context_parallel_size=t.pcp,
                           decode_context_parallel_size=t.dcp, enable_expert_parallel=t.ep,
                           world_size=t.size // t.dp, world_size_across_dp=t.size),
        scheduler_config=NS(async_scheduling=False), cache_config=NS(enable_prefix_caching=False),
        compilation_config=NS(pass_config=NS(enable_sp=t.sp), cudagraph_capture_sizes=[1, 2],
                              cudagraph_mode=NS(name="FULL_DECODE_ONLY" if graph else "NONE")))


class TestAscendSwitch(unittest.TestCase):
    def test_explicit_config_and_idempotence(self):
        for graph, layout in [(False, Topology()), (False, Topology(dp=8)),
                              (True, Topology()), (True, Topology(tp=2))]:
            cfg = config(layout, graph=graph)
            configure(cfg)
            configure(cfg)
            self.assertEqual(cfg.parallel_config.worker_extension_cls, GRAPH if graph else EAGER)
        cfg.parallel_config.worker_extension_cls = "other.Extension"
        with self.assertRaisesRegex(ValueError, "conflict"):
            configure(cfg)
        self.assertEqual(cfg.parallel_config.worker_extension_cls, "other.Extension")

    def test_disabled_worker_rejects_even_inherited_methods(self):
        for flag in (None, False, 0, "false", 1, "true"):
            worker = EagerExtension()
            worker.vllm_config = cfg = config()
            cfg.additional_config["enable_rsinner"] = flag
            with self.assertRaises(ValueError):
                configure(cfg)
            with self.assertRaises(RuntimeError):
                worker.rsi_install_methods({})
            self.assertFalse(hasattr(worker, "_rsi_slots"))
        cfg = config(graph=True)
        configure(cfg)
        worker.vllm_config = cfg
        with self.assertRaises(RuntimeError):
            worker.rsi_transition("inspect", None, None, None)
        decoder = DecodeExtension()
        decoder.vllm_config = cfg
        with self.assertRaisesRegex(ValueError, "GraphReplica"):
            decoder.rsi_graph("shadow", True)
        cfg.additional_config.clear()
        with self.assertRaises(ValueError):
            decoder.rsi_graph("topology")

    def test_fail_closed_before_setting_extension(self):
        for layout in [Topology(tp=2), Topology(ep=True), Topology(pp=2),
                       Topology(pcp=2), Topology(sp=True), Topology(tp=2, dcp=2)]:
            with self.assertRaises(ValueError):
                configure(config(layout))
        for layout in [Topology(dp=2), Topology(tp=4), Topology(tp=2, ep=True)]:
            with self.assertRaises(ValueError):
                configure(config(layout, graph=True))
        for owner, field, value in [
            ("cache_config", "enable_prefix_caching", True),
            ("parallel_config", "enable_eplb", True),
            ("scheduler_config", "async_scheduling", True),
            ("compilation_config", "cudagraph_capture_sizes", [1, 4]),
            ("compilation_config", "cudagraph_mode", NS(name="FULL")),
            (None, "speculative_config", NS()), (None, "kv_transfer_config", NS())
        ]:
            cfg = config(graph=True)
            setattr(getattr(cfg, owner) if owner else cfg, field, value)
            with self.assertRaises(ValueError):
                configure(cfg)
            self.assertEqual(cfg.parallel_config.worker_extension_cls, "")


class Layer:
    def forward(self, x):
        return x * 2


class Engine:
    paused = closed = False

    def __init__(self):
        cfg = self.vllm_config = config()
        configure(cfg)
        self.worker = EagerExtension()
        self.worker.vllm_config = cfg
        self.layer = Layer()
        parameter = NS(device=NS(type="cpu"), data_ptr=lambda: 42)
        model = NS(named_modules=lambda: [("block", self.layer)],
                   named_parameters=lambda: [("weight", parameter)])
        self.worker.model_runner = NS(get_model=lambda: model)

    async def close_and_drain(self):
        self.closed = True

    async def pause_generation(self, mode):
        self.paused = mode == "wait"

    async def assert_idle_and_synchronize(self):
        if not (self.paused and self.closed):
            raise AssertionError("not paused")

    async def resume_generation(self):
        self.paused = False

    async def open(self):
        self.closed = False

    async def collective_rpc(self, method, args):
        await self.assert_idle_and_synchronize()
        return [getattr(self.worker, method)(*args)]


class TestStartup(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.host = Engine()
        topo = Topology()
        mock = patch.object(Topology, "attest", return_value=topo.proof(0, topo.members(0)))
        mock.start()
        self.addCleanup(mock.stop)
        self.initial = dict(host=dict(sites=dict(attention=dict(type="Layer", path="block",
                                                                method="forward"))),
                            slots=dict(attention=dict(source=NATIVE, deps=[])))

    async def boot(self, probe, path=":memory:"):
        return await open_eager(self.host, path, self.initial, gate=self.host, probe=probe,
                                snapshot=lambda: {}, install=lambda saved: saved == {},
                                invalidate=lambda changes: self.host.paused)

    async def test_unpatched_or_reused_database(self):
        with tempfile.TemporaryDirectory() as work:
            db = Path(work)/"audit.sqlite"
            db.write_bytes(b"untouched")
            with self.assertRaises(FileExistsError):
                await self.boot(lambda *a: None, db)
            self.assertEqual(db.read_bytes(), b"untouched")
        self.host.vllm_config.parallel_config.worker_extension_cls = ""
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            await self.boot(lambda *a: None)
        self.assertFalse(self.host.closed)

    async def test_false_positive_baseline_fenced(self):
        with self.assertRaises(RecoveryRequired):
            await self.boot(lambda *a: dict(ok=True))  # no method hit
        self.assertTrue(self.host.paused and self.host.closed)

    async def test_non_native_startup_rejected_before_binding(self):
        self.initial["slots"]["attention"]["source"] = "def build(d): return lambda *a: 42"
        with self.assertRaisesRegex(ValueError, "native methods"):
            await self.boot(lambda *a: dict(ok=True))
        self.assertFalse(self.host.closed or hasattr(self.host.worker, "_rsi_slots"))

    async def test_checked_updates_restore_and_rejection(self):
        def probe(dp, version, kind):
            return {"ok": self.host.layer.forward(3) == 6}
        loop = await self.boot(probe)
        self.addCleanup(loop.db.close)
        base = loop.head
        self.assertTrue(loop.history()[0]["metrics"]["baseline"]["ok"])
        patch_code = "def build(d): return lambda old, record, x: old(x)+"
        candidate = await loop.apply(base, {"attention": patch_code+"0"})
        await loop.restore(candidate, base)
        with self.assertRaisesRegex(RuntimeError, "canary rejected"):
            await loop.apply(base, {"attention": patch_code+"1"})
        self.assertEqual(loop.head, base)
        self.assertEqual(loop.history()[-1]["phase"], "aborted")
        self.assertFalse(self.host.paused or self.host.closed)
        self.assertEqual(self.host.layer.forward(3), 6)
