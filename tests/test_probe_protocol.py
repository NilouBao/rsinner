"""Exercise the controller and real graph RPC protocol without any accelerator packages."""
from collections import namedtuple
from contextlib import nullcontext
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples import replica_probe
from rsinner import Loop, Slots, Topology, identity
from rsinner.aclgraph import Bank, Experiment, GraphExtension, NATIVE, MARK, make_room
from rsinner.replica import GraphReplica
from rsinner.replica_audit import audit


Desc = namedtuple("Desc", "num_tokens")
LAYOUT = Topology(tp=2)


class FixtureLayer:
    def forward(self, x):
        return x * 1234


class MockState(Experiment):
    def __init__(self, rank, granular):
        self.rank, self.split, self.failed = rank, True, False
        self.granular = granular
        self.limit, self.override = 3, None
        self.backend = SimpleNamespace(_graph_params=None)
        self.runner = SimpleNamespace()
        host = dict(tp=2, sites={"attention": dict(path="layers.0.self_attn", method="forward"),
                                 "ffn": dict(path="layers.0.mlp", method="forward")}, mode="FULL_DECODE_ONLY",
                    bucket=2, granular=granular, topology=LAYOUT.spec(), ep=False)
        self.manifest = dict(host=host, slots={f"{s}@{n}": dict(source=NATIVE, deps=[])
                                              for s in host["sites"] for n in [1, 2]})
        self.baseline = identity(self.manifest)
        self.slots = Slots(rank, self.manifest, attest=lambda: LAYOUT.proof(rank, LAYOUT.members(rank)))
        self.banks = {self.baseline: self.bank({Desc(n): object() for n in (1, 2)})}
        self.select(self.baseline)
        self.marks = {"attention": 0, "ffn": 0}
        self.sequence = []
        self.hidden = "base"

    @staticmethod
    def bank(graphs):
        manager = SimpleNamespace(graphs=graphs, run_fullgraph=lambda d: None)
        return Bank(manager, object())

    def stage(self, version, table, changed):
        if version in self.banks:
            return "reuse", []
        self.evicted = make_room(self.banks, self.baseline, self.active, self.limit)
        sizes = sorted({int(k[-1]) for k in changed}) if self.granular else [1, 2]
        graphs = self.banks[self.active].manager.graphs.copy()
        for size in sizes:
            graphs[Desc(size)] = object()
        self.banks[version] = self.bank(graphs)
        self.select(self.active)
        return "recapture", sizes

    def request(self, n):
        self.sequence.extend([n]*3)
        changed = []
        for s in self.marks:
            if self.slots.live[0]["slots"][f"{s}@{n}"]["source"] != NATIVE:
                self.marks[s] += 3
                changed.append(s)
        self.hidden = repr(changed)

    def inspect(self):
        return dict(self.slots.rpc("inspect", None, None), pointers=str(self.rank), nparam=10,
                    marks=dict(self.marks), python_calls={}, banks=len(self.banks),
                    graph_map=self.banks[self.active].by_size, replays=len(self.sequence),
                    buckets=self.sequence[-3:], hidden=self.hidden, reserved=0)


class Engine:
    def __init__(self):
        self.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(
            tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            enable_expert_parallel=False, world_size=2, world_size_across_dp=2))
        self.workers = [GraphExtension(), GraphExtension()]
        for rank, worker in enumerate(self.workers):
            worker.rank = rank

    def collective_rpc(self, method, args, kwargs=None, timeout=None):
        if args[0] == "topology":
            return [LAYOUT.proof(i, LAYOUT.members(i)) for i in range(2)]
        if args[0] == "discover":
            return [{"attention:x": {}}]*2
        if args[0] == "install_group":
            for w in self.workers:
                w._rsi_graph = MockState(w.rank, kwargs["granular"])
            return [w._rsi_graph.manifest for w in self.workers]
        return [getattr(w, method)(*args, **(kwargs or {})) for w in self.workers]

    def generate(self, prompts, params, use_tqdm):
        for worker in self.workers:
            worker._rsi_graph.request(len(prompts))
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2, 3, 4])]) for _ in prompts]


class TestProbeProtocol(unittest.IsolatedAsyncioTestCase):
    def test_graph_source_consensus_is_read_only(self):
        fake = SimpleNamespace(inference_mode=nullcontext, npu=SimpleNamespace(synchronize=lambda: None))
        engine = Engine()
        for w in engine.workers:
            model = SimpleNamespace(named_modules=lambda: [("layers.0.self_attn", FixtureLayer())])
            w.model_runner = SimpleNamespace(get_model=lambda: model)
        with patch.dict("sys.modules", torch=fake):
            link = GraphReplica(engine, 2, ["attention", "ffn"], 2, granular=True, index_sources=True)
            self.assertEqual(link.scan()["version"], link.base)
            self.assertFalse(link.scan()["edits"])
            source = Path(__file__).read_bytes()
            one = {__file__: source.replace(b"1234", b"4321", 1)}
            two = {__file__: source.replace(b"1234", b"7654", 1)}
            report = link.scan(revisions=one)
            self.assertEqual(report["direct"], ["attention@1", "attention@2"])
            other = link.scan(revisions=two)
            self.assertEqual(other["edits"], report["edits"])
            other.pop("version")
            with patch.object(engine.workers[1]._rsi_watch, "scan", return_value=other):
                with self.assertRaisesRegex(RuntimeError, "source changes"):
                    link.scan(revisions=one)
            self.assertTrue(all(r["version"] == link.base and not r["pending"] for r in link.snapshots()))

    def test_native_control_does_not_install_plugin(self):
        from unittest.mock import Mock
        engine = Mock()
        engine.generate.side_effect = lambda prompts, *_args, **_kw: [
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 2, 3, 4])]) for _ in prompts]
        vllm = SimpleNamespace(LLM=Mock(return_value=engine), SamplingParams=Mock())
        with patch.dict("sys.modules", vllm=vllm), patch.object(replica_probe, "log"), \
                patch("sys.argv", ["probe", "--native-only", "--tiny", "--ep"]):
            replica_probe.main()
        self.assertNotIn("worker_extension_cls", vllm.LLM.call_args.kwargs)
        self.assertTrue(vllm.LLM.call_args.kwargs["enable_expert_parallel"])
        self.assertEqual([len(c.args[0]) for c in engine.generate.call_args_list], [1, 2])
        engine.collective_rpc.assert_not_called()
        engine.llm_engine.engine_core.shutdown.assert_called_once()

    async def test_divergence_after_capture_never_activates(self):
        fake = SimpleNamespace(inference_mode=nullcontext, npu=SimpleNamespace(synchronize=lambda: None))
        for field, corrupt in [("recaptured", [2]), ("action", "reuse"), ("resident", []), ("evicted", "other")]:
            with self.subTest(field=field), patch.dict("sys.modules", torch=fake):
                engine = Engine()
                link = GraphReplica(engine, 2, ["attention", "ffn"], 2, granular=True)
                loop = Loop(":memory:", link, link.manifest, state=link.policy(lambda *_: True))
                self.addCleanup(loop.db.close)
                original = engine.collective_rpc

                def tamper(method, args, **kwargs):
                    rows = original(method, args, **kwargs)
                    if args[:2] == ("group", "materialize"):
                        rows[1][field] = corrupt
                    return rows

                engine.collective_rpc = tamper
                with self.assertRaisesRegex(RuntimeError, "capture or eviction mismatch"):
                    await loop.apply(loop.head, {"attention@1": MARK})
                self.assertEqual(link.base, loop.head)
                self.assertFalse(link.fenced)
                self.assertNotIn("activate", [row["phase"] for row in loop.history()])
                self.assertEqual(loop.history()[-1]["phase"], "aborted")
                self.assertTrue(all(r["version"] == link.base for r in link.snapshots()))

    async def test_real_controller_and_injected_failures(self):
        fake = SimpleNamespace(inference_mode=nullcontext, npu=SimpleNamespace(synchronize=lambda: None))
        for full in (True, False):
            with tempfile.TemporaryDirectory() as work:
                args = SimpleNamespace(db=Path(work)/"test.sqlite", tp=2, full=full, repeats=2)
                with patch.dict("sys.modules", torch=fake), patch.object(replica_probe, "log"), \
                        patch.object(replica_probe, "version", return_value="mock"):
                    await replica_probe.exercise(args, Engine(), None)
                report = audit(args.db)
                self.assertEqual(report["transactions"], 16)
                self.assertGreaterEqual(report["evictions"], 2)
                db = sqlite3.connect(args.db)
                with db:
                    db.execute("DELETE FROM events WHERE phase='materialize'")
                db.close()
                with self.assertRaisesRegex(ValueError, "incomplete phases"):
                    audit(args.db)
