import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from rsinner.aclgraph import Bank, Experiment, MARK, NATIVE, checkpoint_descriptor, merge_graphs, subset, make_room
from rsinner import Slots, identity
from rsinner.graph_audit import validate_events


class TestGraph(unittest.TestCase):
    def test_layout_and_checkpoint_are_distinct(self):
        with tempfile.TemporaryDirectory() as work:
            cfg = SimpleNamespace(model=work, dtype="bfloat16", hf_text_config=SimpleNamespace(hidden_size=512))
            first = identity(checkpoint_descriptor(cfg))
            cfg.hf_text_config.hidden_size = 1024
            second = identity(checkpoint_descriptor(cfg))
            self.assertNotEqual(first, second)
            path = Path(work)/"config.json"
            path.write_text('{"extra": 1}')
            third = identity(checkpoint_descriptor(cfg))
            path.write_text('{"extra": 2}')
            self.assertNotEqual(third, identity(checkpoint_descriptor(cfg)))
            self.assertNotEqual(identity(checkpoint_descriptor(cfg, "a")), identity(checkpoint_descriptor(cfg, "b")))

    def test_limit_pins_baseline_and_active(self):
        banks = {v: Bank(SimpleNamespace(graphs={}, run_fullgraph=lambda d: d), object())
                 for v in ("base", "active", "cold", "hot")}
        cold = banks["cold"]
        self.assertEqual(make_room(banks, "base", "active", 4), "cold")
        self.assertEqual(list(banks), ["base", "active", "hot"])
        self.assertNotIn("run_fullgraph", vars(cold.manager))

    def test_selective_merge_keeps_metadata_and_output_storage(self):
        from collections import namedtuple
        Desc = namedtuple("Desc", "num_tokens")
        one, two = Desc(1), Desc(2)
        old = SimpleNamespace(graphs={one: object(), two: object()}, hidden_states=object(),
                              _capture_descs={"full": [two, one]})
        shadow = SimpleNamespace(graphs={one: object()}, hidden_states=old.hidden_states)
        fields = ("events", "workspaces", "handles", "attn_params")
        def metadata():
            return SimpleNamespace(**{k: {1: object(), 2: object()} for k in fields})
        previous, current = metadata(), metadata()
        self.assertEqual(subset(old._capture_descs, [1]), {"full": [one]})
        merge_graphs(old, shadow, [1], previous, current)
        self.assertIs(shadow.graphs[two], old.graphs[two])
        self.assertIsNot(shadow.graphs[one], old.graphs[one])
        for field in fields:
            self.assertIs(getattr(previous, field)[2], getattr(current, field)[2])
            self.assertIsNot(getattr(previous, field)[1], getattr(current, field)[1])
        shadow.graphs = {one: object()}
        shadow.hidden_states = object()
        with self.assertRaisesRegex(RuntimeError, "storage"):
            merge_graphs(old, shadow, [1], previous, current)

    def test_prefill_does_not_invoke_bucket_candidate(self):
        state = Experiment.__new__(Experiment)
        state.buckets = [1, 2]
        state.split = True
        state.capture_window = False
        with patch.dict("sys.modules", torch=SimpleNamespace()):
            wrapped = state.wrap("attention", lambda x: x)
            x = SimpleNamespace(shape=(1, 8))
            self.assertIs(wrapped(x), x)

    def test_select_restores_graph_and_backend_parameters(self):
        state = Experiment.__new__(Experiment)
        state.runner = SimpleNamespace()
        state.backend = SimpleNamespace()
        state.banks = {}
        for label in ["old", "new"]:
            manager = SimpleNamespace(graphs={1: object()}, run_fullgraph=lambda desc: desc+1)
            state.banks[label] = Bank(manager, object())
        for label in ["old", "new", "old"]:
            state.select(label)
            self.assertIs(state.backend._graph_params, state.banks[label].params)
            self.assertEqual(state.runner.cudagraph_manager.run_fullgraph(1), 2)
        self.assertEqual(state.banks["old"].replays, 2)
        self.assertEqual(state.banks["new"].replays, 1)

    def test_method_only_for_decode_shape(self):
        state = Experiment.__new__(Experiment)
        state.buckets = [1]
        state.split = False
        state.python_calls = {"attention": 0}
        state.captures = {"attention": 0}
        state.marks = {"attention": object()}
        state.override = {"attention": lambda value, marker: "changed"}
        fake = SimpleNamespace(npu=SimpleNamespace(is_current_stream_capturing=lambda: True))
        with patch.dict("sys.modules", torch=fake):
            wrapped = state.wrap("attention", lambda x: x)
            x = SimpleNamespace(shape=(4, 8))
            self.assertIs(wrapped(x), x)
            self.assertEqual(wrapped(SimpleNamespace(shape=(1, 8))), "changed")
        self.assertEqual(state.captures["attention"], 1)

    def test_audit_rejects_stale_replay_and_output_drift(self):
        host = dict(mode="FULL_DECODE_ONLY", bucket=1, sites={"attention": {}})
        original, candidate = [dict(host=host, slots={"attention": dict(source=src, deps=[])})
                               for src in (NATIVE, MARK)]
        base, new = map(identity, (original, candidate))
        versions = {base: original, new: candidate}
        graphs = {base: [100], new: [200]}
        counts = {base: 0, new: 0}
        slots = Slots(0, original)
        events = []
        active = base

        def record(stage):
            counts[active] += 3
            probe = dict(slots.rpc("inspect", None, None), stage=stage, shadow=stage=="python-only",
                         tokens=[1, 2, 3, 4], hidden=active, graph=graphs[active], nparam=10,
                         replays=counts[active], replay_delta=3, pointers="mock",
                         python_delta={"attention": 0}, hits={"attention": 3 if active == new else 0})
            events.append((stage, "evaluation", dict(version=active, metrics=dict(probe=probe))))

        record("native")
        record("python-only")
        for stage, target in [("capture", new), ("restore", base), ("reuse", new), ("final", base)]:
            tx = stage + "-attention"
            events.append((tx, "apply" if target == new else "restore",
                           dict(base=active, target=target, affected=["attention"])))
            for op in ["inspect", "prepare", "activate", "commit"]:
                if op == "commit":
                    events.append((tx, "decide_commit", dict(version=target)))
                row = slots.rpc(op, tx, active, versions[target] if op=="prepare" else None)
                row["graph"] = graphs[row["version"]]
                if op == "prepare":
                    row["action"] = "recapture" if stage=="capture" else "reuse"
                events.append((tx, op, dict(workers=[row])))
            events.append((tx, "committed", {}))
            active = target
            record(tx)
        self.assertEqual(validate_events(versions, base, events)["replays"], 18)
        marker = events[9][2]["metrics"]["probe"]["hits"]
        marker["attention"] = 0
        with self.assertRaisesRegex(ValueError, "missing NPU marker"):
            validate_events(versions, base, events)
        marker["attention"] = 3
        events[-1][2]["metrics"]["probe"]["tokens"][2] = 50
        with self.assertRaisesRegex(ValueError, "token mismatch"):
            validate_events(versions, base, events)
