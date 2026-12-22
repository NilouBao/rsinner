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
from rsinner import Slots, identity
from rsinner.aclgraph import Bank, Experiment, GraphExtension, NATIVE, make_room
from rsinner.replica_audit import audit


Desc = namedtuple("Desc", "num_tokens")


class MockState(Experiment):
    def __init__(self, rank, granular):
        self.rank, self.split, self.failed = rank, True, False
        self.granular = granular
        self.limit, self.override = 3, None
        self.backend = SimpleNamespace(_graph_params=None)
        self.runner = SimpleNamespace()
        host = dict(tp=2, sites={"attention": {}, "ffn": {}}, mode="FULL_DECODE_ONLY",
                    bucket=2, granular=granular)
        self.manifest = dict(host=host, slots={f"{s}@{n}": dict(source=NATIVE, deps=[])
                                              for s in host["sites"] for n in [1, 2]})
        self.baseline = identity(self.manifest)
        self.slots = Slots(rank, self.manifest)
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
        self.workers = [GraphExtension(), GraphExtension()]
        for rank, worker in enumerate(self.workers):
            worker.rank = rank

    def collective_rpc(self, method, args, kwargs=None, timeout=None):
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
