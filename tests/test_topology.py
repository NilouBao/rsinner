import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from demo import INITIAL, PATCH
from rsinner import Loop, RecoveryRequired, Slots, Topology, identity
from rsinner.parallel import BatchedReplay, Replay
from rsinner.vllm import VLLMAdapter, collect_all
from rsinner.replica import GraphReplica


def config(t):
    return NS(parallel_config=NS(tensor_parallel_size=t.tp, data_parallel_size=t.dp,
        pipeline_parallel_size=t.pp, prefill_context_parallel_size=t.pcp,
        decode_context_parallel_size=t.dcp, enable_expert_parallel=t.ep,
        world_size=t.size//t.dp, world_size_across_dp=t.size))


class Geometry(unittest.TestCase):
    def test_partition(self):
        for t in (Topology(tp=4, pcp=2, ep=True), Topology(tp=4, pp=2, ep=True),
                  Topology(tp=2, pcp=2, dp=2, dcp=4, ep=True), Topology(tp=8, dcp=4)):
            self.assertEqual(len({t.coords(i) for i in t.ranks}), 8)
            for i in t.ranks:
                for axis, group in t.members(i).items():
                    self.assertIn(i, group)
                    for j in group:
                        self.assertEqual(group, t.members(j)[axis])
        a = Topology(tp=4, pcp=2, ep=True)
        b = Topology(tp=4, pp=2, ep=True)
        self.assertEqual(a.members(5)["pcp"], [1, 5])
        self.assertEqual(a.members(5)["ep"], list(range(8)))
        self.assertEqual(b.members(5)["ep"], [4, 5, 6, 7])
        self.assertEqual(Topology(tp=2, pcp=2, dcp=2).members(1)["dcp"], [1, 3])

    def test_engine_metadata(self):
        with self.assertRaises(ValueError):
            VLLMAdapter(NS(), [0], NS())
        for wrong in [range(4), list(range(8))+[7]]:
            with self.assertRaises(ValueError):
                VLLMAdapter(NS(vllm_config=config(Topology(dp=8))), wrong, NS())
        for t in [Topology(tp=4, pcp=2), Topology(tp=2, dcp=2), Topology(tp=2, dp=2)]:
            with self.assertRaises(ValueError):
                GraphReplica(NS(vllm_config=config(t)), t.tp, [])
        p = config(Topology())
        p.parallel_config.enable_eplb = True
        with self.assertRaises(ValueError):
            Topology.from_config(p)

    def test_fingerprint(self):
        variants = [Topology(tp=4), Topology(tp=4, dcp=2), Topology(tp=4, kv_interleave=2),
                    Topology(tp=4, sp=True), Topology(tp=4, ep=True)]
        self.assertEqual(len({identity(t.bind(INITIAL)) for t in variants}), len(variants))
        with self.assertRaises(ValueError):
            variants[0].bind(variants[1].bind(INITIAL))
        for kw in [dict(tp=True), dict(dp=0), dict(pp=-2), dict(tp=3,dcp=2),
                   dict(tp=2,pcp=3,dcp=2)]:
            with self.assertRaises(ValueError):
                Topology(**kw)

    def test_actual_group_drift(self):
        t = Topology(tp=2, dp=2, ep=True)
        state = NS(get_world_group=lambda: NS(rank=2, world_size=4, ranks=list(range(4))))
        for axis, team in t.members(2).items():
            group = NS(rank=2, rank_in_group=team.index(2), world_size=len(team), ranks=team)
            setattr(state, f"get_{axis}_group", lambda g=group: g)
        self.assertEqual(t.attest(config(t), state)["rank"], 2)
        state.get_tp_group().ranks = [2, 1]
        with self.assertRaisesRegex(ValueError, "group drift"):
            t.attest(config(t), state)


class World:
    paused = False
    fault = None

    def __init__(self, t):
        self.topology = t
        self.ranks = t.ranks
        self.manifest = t.bind(INITIAL)
        self.workers = [self.new(i) for i in sorted(t.ranks)]
        self.counts = [dict(local=0,expert=0) for _ in t.ranks]

    def new(self, i):
        t = self.topology
        return Slots(i, self.manifest, attest=lambda: t.proof(i, t.members(i)))

    def observe(self):
        return [dict(w.rpc("inspect", None, None), counts=self.counts[w.rank]) for w in self.workers]

    async def pause(self):
        self.paused = True

    async def resume(self):
        self.paused = False

    async def broadcast(self, *args):
        rows = [w.rpc(*args) for w in self.workers]
        if args[0] == "inspect":
            if self.fault == "missing":
                return rows[:2]
            if self.fault == "repeat":
                return rows[:-1]+rows[:1]
            if self.fault == "groups":
                rows[-1]["members"] = rows[0]["members"]
            if self.fault == "bool":
                rows[1]["rank"] = True
        return rows

    def probe(self, dp, version, kind):
        assert self.paused
        for i in self.ranks:
            target = 0 if self.fault == "misroute" and kind == "apply" else dp
            if self.topology.coords(i)[0] == target:
                self.counts[i]["local"] += 1
            if not (self.fault == "expert" and i == 3 and kind == "apply"):
                self.counts[i]["expert"] += 1
        return {"ok": not (self.fault == "output" and dp == 1 and kind == "apply")}

    def open(self, path=":memory:"):
        replay = Replay(self.topology, self.observe, self.probe,
                        local={"local": None}, shared={"expert": self.ranks})
        policy = replay.policy(snapshot=lambda: {}, install=lambda x: True, invalidate=lambda x: True)
        return Loop(path, self, self.manifest, state=policy)


class Transactions(unittest.IsolatedAsyncioTestCase):
    def world(self):
        return World(Topology(tp=2, dp=2, ep=True))

    async def test_no_empty_or_partial_evidence(self):
        for hits in [{"local": []}, {"local": [0]}, {"local": [0, 0]},
                     {"local": [False, 1]}, {"local": [2, 3]}]:
            w = self.world()
            loop = w.open()
            self.addCleanup(loop.db.close)
            verify = loop.state.verify
            async def missing(version, kind):
                result = await verify(version, kind)
                if kind == "apply":
                    result["samples"][0]["hits"] = hits
                return result
            loop.state.verify = missing
            base = loop.head
            with self.assertRaisesRegex(RuntimeError, "per-replica"):
                await loop.apply(base, PATCH)
            self.assertEqual(loop.head, base)
            self.assertEqual(loop.history()[-1]["phase"], "aborted")
            self.assertFalse(w.paused)

    async def test_batched_replay(self):
        for fault in [None, "nohit", "extra", "bad", "stale", "duplicate", "worker",
                      "version", "dropped", "timeout"]:
            w = World(Topology(dp=3))
            widths = []
            def batch(ranks, version, kind, ticket):
                widths.append(len(ranks))
                rows = []
                for rank in ranks:
                    if fault != "nohit" or rank:
                        w.counts[rank]["local"] += 1
                    row = w.observe()[rank]
                    rows.append(dict(row, probe_id=ticket, result={"ok": fault != "bad" or rank != 1}))
                if fault == "extra" and len(ranks) == 2:
                    w.counts[2]["local"] += 1
                if fault in ("worker", "version", "stale"):
                    rows[0]["probe_id" if fault == "stale" else fault] = "wrong"
                if fault == "duplicate":
                    rows[0] = rows[1]
                if fault == "dropped":
                    rows.pop()
                if fault == "timeout":
                    raise TimeoutError()
                return rows[::-1]
            replay = BatchedReplay(w.topology, w.observe, batch, sites=["local"], width=2)
            if fault in (None, "nohit", "extra", "bad"):
                result = await replay(identity(w.manifest), "apply")
                self.assertEqual(result["ok"], fault is None)
                self.assertEqual(widths, [2, 1])
                self.assertEqual([s["dp"] for s in result["samples"]], [0, 1, 2])
            else:
                with self.assertRaises(ConnectionError):
                    await replay(identity(w.manifest), "apply")

    async def test_batched_restrictions(self):
        for layout in [Topology(dp=2, ep=True), Topology(tp=2), Topology(pp=2),
                       Topology(dp=2, sp=True), Topology(pcp=2)]:
            with self.assertRaises(ValueError):
                BatchedReplay(layout, None, None, sites=["local"], width=1)
        for width in [0, -1, 3, 1.0, True]:
            with self.assertRaises(ValueError):
                BatchedReplay(Topology(dp=2), None, None, sites=["local"], width=width)

    async def test_unconfirmed_batch_fences_instead_of_racing_abort(self):
        w = World(Topology(dp=2))
        replay = BatchedReplay(w.topology, w.observe, lambda *_: [], sites=["local"], width=2)
        policy = replay.policy(snapshot=lambda: {}, install=lambda x: True, invalidate=lambda x: True)
        loop = Loop(":memory:", w, w.manifest, state=policy)
        self.addCleanup(loop.db.close)
        with self.assertRaises(RecoveryRequired):
            await loop.apply(loop.head, PATCH)
        self.assertTrue(w.paused)
        events = [row["phase"] for row in loop.history()]
        self.assertEqual(events[-1], "recovery_required")
        self.assertNotIn("decide_commit", events)
        self.assertNotIn("abort", events)

    async def test_no_opt_out(self):
        w = self.world()
        with self.assertRaisesRegex(ValueError, "verification"):
            Loop(":memory:", w, w.manifest)
        w.ranks = {0, 1}
        with self.assertRaisesRegex(ValueError, "disagree"):
            w.open()

    async def test_transport(self):
        t = self.world().topology
        rows = [t.proof(i, t.members(i)) for i in range(4)]
        async def rpc(*args):
            return parts
        engine = NS(vllm_config=config(t), engine_core=NS(call_utility_all_async=rpc))
        parts = [rows[2:], rows[:2]]
        self.assertEqual(await collect_all(engine, t, "x"), rows)
        for parts in [[rows[:2]], [rows[:2],rows[:2]], [rows[::2],rows[1::2]]]:
            with self.assertRaises(ConnectionError):
                await collect_all(engine, t, "x")

    async def test_boolean_is_not_dp_evidence(self):
        w = self.world()
        loop = w.open()
        self.addCleanup(loop.db.close)
        loop.state.verify = lambda *_: True
        base = loop.head
        with self.assertRaises(RecoveryRequired):
            await loop.apply(base, PATCH)
        self.assertTrue(w.paused)
        self.assertEqual(loop.head, base)
        self.assertNotIn("decide_commit", [r["phase"] for r in loop.history()])

    async def test_replay_must_observe_transaction_workers(self):
        w = self.world()
        loop = w.open()
        self.addCleanup(loop.db.close)
        observe = w.observe
        def fake():
            rows = observe()
            rows[0]["worker"] = "different-instance"
            return rows
        loop.state.verify.observe = fake
        with self.assertRaises(RecoveryRequired):
            await loop.apply(loop.head, PATCH)
        self.assertTrue(w.paused)
        self.assertNotIn("decide_commit", [r["phase"] for r in loop.history()])

    async def test_fail_closed(self):
        for mode in ["missing","repeat","bool","groups"]:
            w = self.world()
            w.fault = mode
            l = w.open()
            self.addCleanup(l.db.close)
            with self.assertRaises(RecoveryRequired):
                await l.apply(l.head, PATCH)
            self.assertTrue(w.paused)
            self.assertFalse(any(s.staged for s in w.workers))
            self.assertNotIn("prepare", [r["phase"] for r in l.history()])

    async def test_verified_abort(self):
        for mode in ["misroute","expert","output"]:
            w = self.world()
            w.fault = mode
            l = w.open()
            self.addCleanup(l.db.close)
            base = l.head
            with self.assertRaisesRegex(RuntimeError, "canary rejected"):
                await l.apply(base, PATCH)
            self.assertFalse(w.paused)
            self.assertEqual(l.head, base)
            checks = [r["verdict"] for r in l.history() if r["phase"] == "canary"]
            self.assertEqual([x["ok"] for x in checks], [False, True])
            self.assertTrue(checks[0]["errors"])
            self.assertEqual(l.history()[-1]["phase"], "aborted")

    async def test_durable_worker_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp)/"test.sqlite"
            w = self.world()
            l = w.open(db)
            base = l.head
            await l.restore(await l.apply(base, PATCH), base)
            l.db.close()
            with self.assertRaisesRegex(ValueError,"another topology"):
                World(Topology(tp=4, ep=True)).open(db)
            w.workers[2] = w.new(2)
            l = w.open(db)
            try:
                with self.assertRaises(RecoveryRequired):
                    await l.apply(base, PATCH)
                with self.assertRaisesRegex(ConnectionError, "entire world"):
                    await l.confirm_restart()
                w.workers = [w.new(i) for i in range(4)]
                await l.confirm_restart()
                self.assertEqual(l.history()[-1]["phase"], "restart_confirmed")
            finally:
                l.db.close()
