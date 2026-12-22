from pathlib import Path
import tempfile
import unittest

from demo import INITIAL, PATCH
from rsinner import Loop, RecoveryRequired, Rejected, SafetyPolicy, Slots, identity
from rsinner.replica import replay_hits
from rsinner.safety import compare, static_check
from rsinner.safety_audit import audit

EQUIV = {"kernel": "def build(d): return lambda x: 1 + x"}


class Group:
    ranks = {0, 1}

    def __init__(self):
        self.workers = [Slots(r, INITIAL) for r in range(2)]
        self.paused = False
        self.fault = None
        self.content = "clean"
        self.ops = []
        self.replays = 0
        self.cleared = 0
        self.offset = 0.

    async def pause(self):
        self.paused = True
        self.ops.append("pause")

    async def resume(self):
        self.paused = False
        self.ops.append("resume")

    async def broadcast(self, *args):
        self.ops.append(args[0])
        return [w.rpc(*args) for w in self.workers]

    def reset(self, changed):
        self.cleared += 1
        return self.paused

    def replay(self, version):
        assert self.paused
        self.replays += 1
        rows = []
        for w in self.workers:
            current = identity(w.live[0])
            event = "baseline" if not w.tx else "restore" if current == identity(INITIAL) else "candidate"
            result = float(w.call("forward", 5))
            out = {"tokens": [220, 16, 15], "hidden": [result + self.offset]}
            hits = dict.fromkeys(INITIAL["slots"], 1)
            if w.rank == 1 and event == "candidate":
                if self.fault == "nonfinite":
                    out["hidden"][0] = float("nan")
                if self.fault == "shape":
                    out["hidden"].append(1.)
                if self.fault == "miss":
                    hits["kernel"] = 0
                if self.fault == "inplace":
                    self.content = "corrupt"
                if self.fault == "missing":
                    continue
                if self.fault == "timeout":
                    raise TimeoutError("rank stalled")
            if self.fault == "rollback" and event == "restore":
                out["tokens"] = [220, 15, 87]
            if self.fault == "unstable" and self.replays == 2:
                out["tokens"][0] = 100
            rows.append(dict(rank=w.rank, version=current, hits=hits, outputs=out))
        return rows

    def policy(self, **kw):
        return SafetyPolicy(suite={"prompt": [5]}, snapshot=lambda: {"content": self.content},
                            invalidate=self.reset, replay=self.replay, **kw)


class TestSafety(unittest.IsolatedAsyncioTestCase):
    def make(self, path=":memory:", **opts):
        self.group = Group()
        self.loop = Loop(path, self.group, INITIAL, state=self.group.policy(**opts))
        self.base = self.loop.head
        self.addCleanup(self.loop.db.close)
        return self.loop

    def pending(self):
        return bool(self.loop.db.execute("SELECT tx FROM pending").fetchone())

    async def test_no_unchecked_default(self):
        loop = Loop(":memory:", Group(), INITIAL)
        self.addCleanup(loop.db.close)
        with self.assertRaisesRegex(Rejected, "SafetyPolicy required"):
            await loop.apply(loop.head, EQUIV)
        self.assertFalse(loop.adapter.ops)

    async def test_static_rejection_precedes_pause_and_exec(self):
        loop = self.make()
        for src in ["import os\ndef build(d): return abs", "x=[]\ndef build(d): return abs",
                    "def build(d): return lambda x: x.weight.zero_()",
                    "def build(d): return lambda x: d[x](x)", "def build(d): return lambda x: x.all_reduce()",
                    "def build(d): return lambda x: x.add_(2)", "def build(d): return lambda x: x.data",
                    "def build(d): return lambda x=[]: x", "def build(a,b): return abs",
                    "def build(d):\n    a=[]\n    return lambda x: a", "def build(d): return lambda x: eval(x)"]:
            with self.subTest(src=src), self.assertRaises(Rejected):
                await loop.apply(self.base, {"kernel": src})
            self.assertEqual(loop.history()[-1]["phase"], "rejected")
            self.assertFalse(self.pending())
        self.assertEqual(self.group.ops, [])
        with self.assertRaisesRegex(Rejected, "undeclared"):
            static_check("x", dict(source="def build(d): return d['k']", deps=[]))

    async def test_signature_fails_before_activation(self):
        loop = self.make()
        with self.assertRaises(TypeError):
            await loop.apply(self.base, {"kernel": "def build(d): return lambda x,y: x+y"})
        self.assertNotIn("activate", self.group.ops)
        self.assertFalse(self.group.paused)
        self.assertEqual(loop.history()[-1]["phase"], "aborted")

    async def test_bad_values_and_missing_hit_abort_and_recheck(self):
        for fault in ("nonfinite", "shape", "miss", "same_tokens"):
            loop = self.make()
            self.group.fault = fault
            with self.assertRaises(Rejected):
                await loop.apply(self.base, PATCH if fault == "same_tokens" else EQUIV)
            self.assertEqual(loop.head, self.base)
            self.assertEqual(self.group.ops[-2:], ["abort", "resume"])
            self.assertFalse(self.pending())
            checks = [e for e in loop.history() if e["phase"] == "canary"]
            self.assertEqual([x["verdict"]["ok"] for x in checks], [True, False, True])
            self.assertEqual(checks[-1]["kind"], "abort")
            self.assertGreaterEqual(self.group.cleared, 8)

    async def test_two_native_runs_and_weight_contamination(self):
        for fault in ("unstable", "inplace", "timeout", "missing"):
            loop = self.make()
            self.group.fault = fault
            with self.assertRaises(RecoveryRequired):
                await loop.apply(self.base, EQUIV)
            self.assertTrue(self.pending() and self.group.paused)
            self.assertNotIn("resume", self.group.ops)
            self.assertNotIn("commit", self.group.ops)
            if fault == "unstable":
                self.assertNotIn("prepare", self.group.ops)
            if fault in ("timeout", "missing"):
                self.assertNotIn("abort", self.group.ops)
            with self.assertRaises(RecoveryRequired):
                await loop.apply(self.base, EQUIV)

    async def test_restored_version_wrong_tokens_stays_fenced(self):
        loop = self.make()
        key = await loop.apply(self.base, EQUIV)
        self.group.ops.clear()
        self.group.fault = "rollback"
        with self.assertRaises(RecoveryRequired):
            await loop.restore(key, self.base)
        self.assertTrue(self.pending() and self.group.paused)
        self.assertNotIn("resume", self.group.ops)
        self.assertEqual(loop.head, key)
        self.assertEqual(loop.history()[-1]["phase"], "recovery_required")
        self.assertTrue(any(e.get("kind") == "restore" and not e["verdict"]["ok"]
                            for e in loop.history()))
        with self.assertRaisesRegex(RecoveryRequired, "old worker"):
            await loop.confirm_restart()
        self.assertTrue(self.pending() and self.group.paused)

    async def test_measurement_not_published_on_late_drift(self):
        loop = self.make()
        await loop.certify(self.base, throughput=1.)
        key = await loop.apply(self.base, EQUIV)
        with self.assertRaises(Rejected):
            loop.record(key, throughput=2.)
        self.group.offset = .1
        with self.assertRaises(RecoveryRequired):
            await loop.certify(key, throughput=2.)
        self.assertTrue(self.group.paused and self.pending())
        recorded = [x for x in loop.history() if x["phase"] == "evaluation"]
        self.assertEqual([x["metrics"] for x in recorded], [{"throughput": 1.}])
        self.assertFalse(recorded[0]["cold"])

    async def test_cold_reference_mismatch_rejected(self):
        def cold(version):
            rows = self.group.replay(version)
            rows[1]["outputs"]["hidden"][0] += .2
            return rows
        loop = self.make(cold_replay=cold)
        with self.assertRaises(Rejected):
            await loop.apply(self.base, EQUIV)
        self.assertFalse(self.pending())
        self.assertEqual(loop.head, self.base)

    async def test_fresh_cpu_workers_match_committed_proof(self):
        from rsinner.local import Local
        engine = Local(INITIAL)
        self.addCleanup(engine.close)
        policy = engine.policy([("forward", [5]), ("unused", [-1])],
                               cold_manifest=lambda key: loop.version(key))
        loop = Loop(":memory:", engine, INITIAL, state=policy)
        self.addCleanup(loop.db.close)
        key = await loop.apply(loop.head, EQUIV)
        await loop.certify(key, samples=2)
        self.assertTrue(loop.history()[-1]["cold"])
        self.assertTrue(all(e["verdict"]["cold"] == e["verdict"]["output"]
                            for e in loop.history() if e.get("kind") in ("apply", "certify")))

    async def test_immutable_reference_across_versions(self):
        loop = self.make(atol=.1)
        key = await loop.apply(self.base, {"kernel": "def build(d): return lambda x: x+1.04"})
        with self.assertRaises(Rejected):
            await loop.apply(key, {"kernel": "def build(d): return lambda x: x+1.08"})
        self.assertEqual(loop.head, key)
        await loop.restore(key, self.base)
        self.assertFalse(self.pending())

    async def test_no_downgrade_and_evidence_corruption(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/"test.db"
        loop = self.make(path)
        key = await loop.apply(self.base, EQUIV)
        for override in (dict(diagnostic=True), dict(state=self.group.policy(atol=42))):
            other = Loop(path, self.group, INITIAL, **override)
            self.addCleanup(other.db.close)
            with self.assertRaisesRegex(RecoveryRequired, "downgrade"):
                await other.restore(key, self.base)
        with loop.db:
            loop.db.execute("UPDATE evidence SET body='{}' WHERE version=?", (key,))
        with self.assertRaises(RecoveryRequired):
            await loop.restore(key, self.base)
        self.assertTrue(self.group.paused)
        with self.assertRaisesRegex(ValueError, "corrupt proof"):
            audit(path)

    async def test_audit_rechecks_coverage_before_commit(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/"proof.db"
        loop = self.make(path)
        with self.assertRaises(Rejected):
            await loop.apply(self.base, PATCH)
        key = await loop.apply(self.base, EQUIV)
        await loop.certify(key, metric=3.)
        await loop.restore(key, self.base)
        self.assertEqual(audit(path)["verified_records"], 1)
        with loop.db:
            loop.db.execute("DELETE FROM events WHERE phase='canary' AND tx IN "
                            "(SELECT tx FROM events WHERE phase='committed')")
        with self.assertRaisesRegex(ValueError, "commit without verification"):
            audit(path)

    async def test_evidence_from_rejected_rollback_stays_unresolved(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/"proof.db"
        loop = self.make(path)
        key = await loop.apply(self.base, EQUIV)
        self.group.fault = "rollback"
        with self.assertRaises(RecoveryRequired):
            await loop.restore(key, self.base)
        result = audit(path)
        self.assertEqual(result["state"], "recovery_required")
        self.assertEqual(result["verified_records"], 0)
        self.assertEqual(result["transactions"][-1]["failed"][0][0], "restore")

    def test_float_only_tolerance(self):
        compare([1.0], [1.01], rtol=.02)
        for value in (float("nan"), float("inf"), -float("inf"), 1, True):
            with self.assertRaises(Rejected):
                compare([1.0], [value], atol=10.)
        with self.assertRaises(Rejected):
            compare([1], [2], atol=10.)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Group().policy(atol=invalid)

    def test_graph_replay_stamp_and_fallback(self):
        root = dict(version="native", graph_map={"1": 10})
        a = dict(version="new", graph_map={"1": 20}, stamp=7, replays=20, python_calls={"a": 5})
        b = dict(a, replays=23, buckets=[1, 1, 1], proofs={"a@1": 21., "a@2": 0.}, requires_capture=True)
        self.assertEqual(replay_hits(root, a, b, 1, b["proofs"]), {"a@1": 3})
        for tweak in (dict(proofs={"a@1": 18., "a@2": 0.}), dict(python_calls={"a": 6}),
                      dict(buckets=[2,2,2]), dict(replays=21)):
            with self.assertRaises(Rejected):
                replay_hits(root, a, b | tweak, 1, b["proofs"])
        old = dict(graph_map=root["graph_map"], stamp=0)
        with self.assertRaises(Rejected):
            replay_hits(root, a | old, b | old, 1, b["proofs"])
