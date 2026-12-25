"""Protocol tests without an accelerator. The image probe exercises real tensors."""
import asyncio
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from rsinner import RecoveryRequired, Topology
from rsinner.admission import Rejected
from rsinner.ascend import EagerExtension, configure
from rsinner.ascend_session import Session
from rsinner.runtime import identity
from rsinner.session_audit import audit


class Model:
    def named_modules(self):
        return [("", self), ("model.layers.0.self_attn", self)]

    def named_parameters(self):
        return [("param", NS(device=NS(type="cpu"), data_ptr=lambda: 17))]

    def forward(self, x):
        return x + 3

    def compute_logits(self, x):
        return x * 2


class LLM:
    drop = drift = busy = short = False
    tamper = False
    count = 0

    def __init__(self):
        cfg = NS(
            additional_config=dict(enable_rsinner=True),
            cache_config=NS(enable_prefix_caching=False),
            model_config=NS(enforce_eager=True, model="test", dtype="float32",
                            hf_text_config=NS(hidden_size=8)),
            parallel_config=NS(worker_extension_cls="", tensor_parallel_size=1, data_parallel_size=1,
                               pipeline_parallel_size=1, prefill_context_parallel_size=1,
                               decode_context_parallel_size=1, enable_expert_parallel=False,
                               world_size=1, world_size_across_dp=1),
            compilation_config=NS(cudagraph_mode=NS(name="NONE")))
        configure(cfg)
        self.model = Model()
        self.worker = EagerExtension()
        self.worker.vllm_config = cfg
        self.worker.model_runner = NS(get_model=lambda: self.model)
        self.llm_engine = NS(vllm_config=cfg, has_unfinished_requests=lambda: self.busy)

    def collective_rpc(self, method, args, timeout):
        if method == "rsi_evidence":
            op, *values = args
            if op == "resources":
                return [dict(pid=1, content="corrupted" if self.drift else "stable")]
            if op == "sync":
                return [True]
            if op == "begin":
                self.logs = []
                return values
            if op == "end":
                return [dict(probe=values[0], outputs=self.logs)]
        r = getattr(self.worker, method)(*args)
        if method == "rsi_transition" and args[0] == "commit" and self.drop:
            raise TimeoutError("lost commit acknowledgement")
        return [r]

    def generate(self, prompts, params, use_tqdm):
        self.count += 1
        number = self.model.compute_logits(self.model.forward(4))
        if self.tamper:
            self.drift = True
        if not self.short:
            self.logs.append(dict(finite=True, digest=identity(number)))
        return [NS(outputs=[NS(token_ids=[11])])]

    def reset_prefix_cache(self):
        return True


OK = "def build(d): return lambda old, record, x: old(x)+0"
BAD = "def build(d): return lambda old, record, x: old(x)*2"


class TestSession(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        t = Topology()
        for p in (patch.object(Topology, "attest", return_value=t.proof(0, t.members(0))),
                  patch("rsinner.ascend_session._sampling", return_value=None)):
            p.start()
            self.addCleanup(p.stop)
        self.llm = LLM()
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"test.sqlite"

    async def attach(self, sites=("attention", "lm_head")):
        s = await Session.attach(self.llm, self.path, sites=sites, prompts=[[42]], max_tokens=1)
        self.addCleanup(s.close)
        return s

    async def test_preview_history_and_return_to_prior_version(self):
        s = await self.attach()
        self.assertEqual(self.llm.count, 2)
        self.assertEqual(s.sites["lm_head"]["method"], "compute_logits")
        patchset = {"attention": OK}
        plan = s.preview(s.head, patchset)
        self.assertEqual(plan["affected"], ["attention"])
        self.assertEqual(self.llm.count, 2)
        first = await s.apply(s.base, patchset)
        self.assertEqual(first, plan["target"])
        second = await s.apply(first, {"lm_head": OK})
        self.assertEqual(await s.rollback(second, first), first)
        self.assertEqual(await s.rollback(first), s.base)
        self.assertEqual(s.history()[-1]["phase"], "committed")
        self.assertIsNone(s.status()["pending"])
        with self.assertRaisesRegex(ValueError, "stale"):
            await s.apply(first, patchset)
        with self.assertRaises(FileExistsError):
            await self.attach()

    async def test_static_reject_before_pause(self):
        s = await self.attach()
        for code in ("import os", "def build(d): return lambda x: x.zero_()",
                     "def build(d): return lambda x: x.weight", "def broken("):
            with self.assertRaises(Rejected):
                await s.apply(s.head, {"lm_head": code})
            self.assertIn("rejected", s.history()[-1]["metrics"])
        self.assertEqual(self.llm.count, 2)
        self.assertFalse(s.status()["fenced"])

    async def test_silent_error_not_a_rollback_target(self):
        s = await self.attach()
        change = {"lm_head": BAD}
        version = s.preview(s.base, change)["target"]
        with self.assertRaisesRegex(RuntimeError, "canary rejected"):
            await s.apply(s.base, change)
        self.assertEqual(s.head, s.base)
        with self.assertRaisesRegex(ValueError, "confirmed"):
            await s.rollback(s.head, version)
        checks = [r["verdict"]["samples"][0]["result"] for r in s.history() if r["phase"] == "canary"]
        self.assertEqual([r["ok"] for r in checks], [False, True])
        self.assertTrue(checks[0]["tokens_match"])
        self.assertEqual(checks[0]["first_difference"], 0)
        self.assertEqual(audit(self.path)["transactions"][0]["result"], "aborted")

    async def test_audit_rechecks_receipts_and_committed_content(self):
        s = await self.attach()
        new = await s.apply(s.base, {"attention": OK})
        await s.rollback(new)
        self.assertEqual(audit(self.path)["confirmed"], 2)
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        seq, body = db.execute("SELECT seq,detail FROM events WHERE phase='canary' LIMIT 1").fetchone()
        details = json.loads(body)
        details["verdict"]["samples"][0]["result"]["actual"] = "different"
        with db:
            db.execute("UPDATE events SET detail=? WHERE seq=?", (json.dumps(details), seq))
        with self.assertRaisesRegex(ValueError, "output evidence"):
            audit(self.path)
        with db:
            db.execute("UPDATE events SET detail=? WHERE seq=?", (body, seq))
            db.execute("DELETE FROM events WHERE phase='prepare'")
        with self.assertRaisesRegex(ValueError, "invalid commit"):
            audit(self.path)

    async def test_no_observation_and_unknown_delivery_fence(self):
        s = await self.attach()
        self.llm.short = True
        with self.assertRaises(RecoveryRequired):
            await s.apply(s.base, {"attention": OK})
        self.assertTrue(s.status()["fenced"])
        self.assertIsNotNone(s.status()["pending"])
        with self.assertRaises(RecoveryRequired):
            s.generate([], None, False)

    async def test_lost_commit_fences_new_head(self):
        s = await self.attach()
        self.llm.drop = True
        with self.assertRaises(RecoveryRequired):
            await s.apply(s.base, {"attention": OK})
        self.assertNotEqual(s.head, s.base)
        self.assertTrue(s.status()["fenced"])
        self.assertEqual(s.history()[-1]["phase"], "recovery_required")
        with self.assertRaisesRegex(ValueError, "unresolved"):
            audit(self.path)

    async def test_resource_mutation_fenced(self):
        s = await self.attach()
        self.llm.tamper = True
        with self.assertRaises(RecoveryRequired):
            await s.apply(s.base, {"attention": OK})
        self.assertTrue(s.status()["fenced"])
        self.assertEqual(s.base, s.head)

    async def test_reentrant_and_busy(self):
        s = await self.attach()
        self.llm.busy = True
        with self.assertRaisesRegex(RuntimeError, "idle"):
            await s.apply(s.base, {"attention": OK})
        self.llm.busy = False
        entered, release = asyncio.Event(), asyncio.Event()
        pause = s._host.close_and_drain

        async def hold():
            await pause()
            entered.set()
            await release.wait()

        with patch.object(s._host, "close_and_drain", hold):
            task = asyncio.create_task(s.apply(s.base, {"attention": OK}))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                self.assertTrue(s.status()["busy"])
                with self.assertRaisesRegex(RuntimeError, "in use"):
                    s.generate([], None, False)
            finally:
                release.set()
                await task

    async def test_unknown_site_and_missing_switch(self):
        with self.assertRaisesRegex(ValueError, "unavailable"):
            await self.attach(("moe",))
        self.llm.llm_engine.vllm_config.additional_config.clear()
        with self.assertRaisesRegex(ValueError, "enable_rsinner"):
            await self.attach()
        self.assertFalse(self.path.exists())
