"""One exclusive synchronous vLLM LLM, with local verification before publication.

Only one caller may own the engine. There is deliberately no network API.
"""
import asyncio
from contextlib import contextmanager
import os
from pathlib import Path
import threading
from uuid import uuid4

from .admission import Rejected, model_digest, static_check, tensor_digest
from .ascend import EAGER, _check, open_eager
from .aclgraph import checkpoint_descriptor
from .bindings import NATIVE, weight_signature
from .control import RecoveryRequired
from .discovery import resolve
from .runtime import identity
from .topology import Topology


def evidence(worker, action, arg=None):
    """Worker-side RPC. Observe the outer compute_logits result, including LM Head edits."""
    import torch

    model = worker.model_runner.get_model()
    if action == "begin":
        if hasattr(worker, "_rsi_observer"):
            raise RuntimeError("another verification request is active")
        original = model.compute_logits
        outputs = []

        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            if not isinstance(result, torch.Tensor) or not result.numel() or not result.is_floating_point():
                raise RuntimeError("expected non-empty floating point logits")
            finite = bool(torch.isfinite(result).all().item())
            outputs.append(dict(finite=finite, shape=list(result.shape), dtype=str(result.dtype),
                                digest=tensor_digest(result) if finite else None,
                                top=int(result.reshape(-1, result.shape[-1])[0].argmax()) if finite else None))
            # Never feed NaNs to the sampler. This is a private, already failed probe.
            return result if finite else torch.zeros_like(result)

        worker._rsi_observer = (arg, original, "compute_logits" in vars(model), observe, outputs)
        model.compute_logits = observe
        return arg
    if action == "end":
        key, original, local, observe, outputs = worker._rsi_observer
        if key != arg or model.compute_logits is not observe:
            raise ConnectionError("lost verification hook")
        if local:
            model.compute_logits = original
        else:
            del model.compute_logits
        del worker._rsi_observer
        return dict(probe=key, outputs=outputs)

    if action not in ("sync", "resources"):
        raise ValueError("unknown verification action")
    device = next(model.parameters()).device
    if device.type == "npu":
        torch.npu.synchronize(device)
    elif device.type != "cpu":
        raise RuntimeError("only Ascend and CPU test fixtures are supported")
    if action == "sync":
        return not hasattr(worker, "_rsi_observer")
    return dict(pid=os.getpid(), **weight_signature(model),
                content=model_digest(model) if arg else None)


def _sampling(length):
    from vllm import SamplingParams
    return SamplingParams(temperature=0, max_tokens=length, ignore_eos=True, detokenize=False)


class _Offline:
    """Exclusive gate and AsyncLLM-compatible facade over a synchronous LLM."""
    def __init__(self, llm, prompts, length, weights, timeout):
        self.llm = llm
        self.vllm_config = llm.llm_engine.vllm_config
        self.prompts, self.length, self.weights = prompts, length, weights
        self.timeout = timeout
        self.closed = True
        self.paused = False
        self.owner = threading.get_ident()

    def idle(self):
        if self.owner != threading.get_ident() or self.llm.llm_engine.has_unfinished_requests():
            raise RuntimeError("session requires an idle engine on its owner thread")

    def rpc(self, method, *args):
        try:
            rows = self.llm.collective_rpc(method, args=args, timeout=self.timeout)
            if not isinstance(rows, (list, tuple)) or len(rows) != 1:
                raise ConnectionError("expected one response")
            return rows[0]
        except Exception as exc:
            raise ConnectionError(f"unconfirmed worker operation {method}") from exc

    async def collective_rpc(self, method, args):
        if not (self.paused and self.closed):
            raise RuntimeError("gate open during transaction")
        return [self.rpc(method, *args)]

    async def close_and_drain(self):
        self.closed = True
        self.idle()

    async def pause_generation(self, mode):
        if not self.closed or mode != "wait":
            raise RuntimeError("missing exclusive gate")
        self.idle()
        self.paused = True

    async def assert_idle_and_synchronize(self):
        self.idle()
        if not self.paused or self.rpc("rsi_evidence", "sync") is not True:
            raise ConnectionError("worker not idle")

    async def resume_generation(self):
        await self.assert_idle_and_synchronize()
        self.paused = False

    async def open(self):
        if self.paused:
            raise RuntimeError("worker still paused")
        self.closed = False

    def reset(self, _changed):
        if not self.closed:
            raise RuntimeError("cache reset outside exclusive window")
        self.idle()
        if self.rpc("rsi_evidence", "sync") is not True or self.llm.reset_prefix_cache() is not True:
            raise ConnectionError("cannot confirm transient cache reset")
        return True

    def snapshot(self):
        current = self.rpc("rsi_evidence", "resources", self.weights)
        if current != self.resources:
            raise ConnectionError("resident weights or worker changed")
        return current

    def sample(self):
        if not self.closed:
            raise RuntimeError("internal probe outside exclusive window")
        self.idle()
        key = uuid4().hex
        if self.rpc("rsi_evidence", "begin", key) != key:
            raise ConnectionError("invalid observer acknowledgement")
        try:
            tokens = []
            for ids in self.prompts:
                reply = self.llm.generate([{"prompt_token_ids": list(ids)}],
                                          _sampling(self.length), use_tqdm=False)
                tokens.append(list(reply[0].outputs[0].token_ids))
        except Exception as exc:
            # A synchronous generation failure can leave a partially scheduled request.
            raise ConnectionError("verification generation did not finish cleanly") from exc
        finally:
            result = self.rpc("rsi_evidence", "end", key)
        if result["probe"] != key:
            raise ConnectionError("stale verification evidence")
        calls = result["outputs"]
        if (len(calls) != self.length * len(self.prompts) or
                any(len(t) != self.length for t in tokens)):
            raise RuntimeError("missing logits, extra forward, or short verification request")
        return dict(tokens=tokens, logits=calls)

    def verify(self, dp, version, kind):
        if dp != 0:
            raise ConnectionError("misdirected canary")
        actual = self.sample()
        finite = all(r["finite"] for r in actual["logits"])
        return dict(ok=finite and actual == self.reference, finite=finite,
                    tokens_match=actual["tokens"] == self.reference["tokens"],
                    reference=identity(self.reference), actual=identity(actual),
                    first_difference=next((i for i, (a, b) in enumerate(zip(
                        self.reference["logits"], actual["logits"])) if a != b), None))


class Session:
    """Own a single-model, synchronous Eager LLM. Attach once, before use."""

    @classmethod
    async def attach(cls, llm, path, *, prompts, sites=("attention", "ffn", "lm_head"),
                     max_tokens=2, verify_weights=True, checkpoint_revision=None, timeout=180):
        cfg = llm.llm_engine.vllm_config
        _check(cfg, EAGER)
        if Topology.from_config(cfg).size != 1:
            raise ValueError("use open_eager with a directed probe for DP>1")
        if (type(max_tokens) is not int or max_tokens < 1 or type(verify_weights) is not bool
                or not isinstance(prompts, (list, tuple)) or not prompts
                or any(not isinstance(p, (list, tuple)) or not p or
                       any(type(v) is not int or v < 0 for v in p) for p in prompts)):
            raise ValueError("expected non-empty token ID sequences and positive max_tokens")
        if path != ":memory:" and Path(path).exists():
            raise FileExistsError(path)
        if isinstance(sites, str):
            raise ValueError("pass a sequence of method selectors")
        prompts = tuple(tuple(p) for p in prompts)
        host = _Offline(llm, prompts, max_tokens, verify_weights, timeout)
        host.idle()
        catalog = host.rpc("rsi_discover")
        chosen = resolve(catalog, sites)
        if "lm_head:" not in catalog:
            raise ValueError("cannot verify a model without compute_logits")
        try:
            host.reset(())
            host.resources = host.rpc("rsi_evidence", "resources", verify_weights)
            host.reference = host.sample()
            if not all(r["finite"] for r in host.reference["logits"]):
                raise ValueError("nonfinite native logits")
            host.snapshot()
        except Exception as exc:
            raise RecoveryRequired("cannot establish trusted native output, retire engine") from exc
        initial = dict(host=dict(sites=chosen, mode="exclusive-eager", checkpoint=checkpoint_descriptor(
            cfg.model_config, checkpoint_revision), suite=identity([prompts, max_tokens]),
            reference=identity(host.reference), verify_weights=verify_weights,
            content=host.resources["content"]),
            slots={name: dict(source=NATIVE, deps=[]) for name in chosen})
        loop = await open_eager(host, path, initial, gate=host, probe=host.verify, snapshot=host.snapshot,
                                install=lambda saved: host.snapshot() == saved,
                                invalidate=host.reset, timeout=timeout)
        return cls(host, loop, catalog)

    def __init__(self, host, loop, catalog):
        self._host, self._loop = host, loop
        self.catalog = catalog
        self.base = loop.head
        self._confirmed = {self.base}
        self._busy = self._closed = False
        self._owner = asyncio.get_running_loop()

    @property
    def head(self):
        return self._loop.head

    @property
    def sites(self):
        return self._loop.version(self.head)["host"]["sites"]

    def history(self):
        return self._loop.history()

    def status(self):
        pending = self._loop.db.execute("SELECT tx FROM pending").fetchone()
        return dict(head=self.head, base=self.base, busy=self._busy, fenced=self._host.closed,
                    pending=pending[0] if pending else None, sites=self.sites)

    @contextmanager
    def _exclusive(self):
        if self._closed or self._busy or asyncio.get_running_loop() is not self._owner:
            raise RuntimeError("session closed, in use or outside its owner loop")
        if self._host.closed or self.status()["pending"]:
            raise RecoveryRequired("session fenced, retire engine")
        self._host.idle()
        self._busy = True
        try:
            yield
        except (ConnectionError, RecoveryRequired, asyncio.CancelledError):
            self._host.closed = True
            raise
        finally:
            self._busy = False

    def _preview(self, base, patch):
        if not isinstance(patch, dict) or not patch or not set(patch) <= self.sites.keys():
            raise ValueError("patch must address bound sites")
        if any(not isinstance(source, str) for source in patch.values()):
            raise ValueError("patch sources must be text")
        target, affected = self._loop.preview(base, patch)
        if not affected:
            raise ValueError("empty change")
        for key in affected:
            static_check(key, target["slots"][key])
        return dict(base=base, target=identity(target), affected=affected)

    def preview(self, base, patch):
        with self._exclusive():
            return self._preview(base, patch)

    async def apply(self, base, patch):
        with self._exclusive():
            try:
                self._preview(base, patch)
            except Rejected as exc:
                self._loop.record(self.head, rejected=str(exc), source_digest=identity(patch))
                raise
            version = await self._loop.apply(base, patch)
            self._confirmed.add(version)
            return version

    async def rollback(self, base, target=None):
        with self._exclusive():
            target = self.base if target is None else target
            if target not in self._confirmed:
                raise ValueError("rollback requires a previously confirmed version")
            return await self._loop.restore(base, target)

    def generate(self, *args, **kwargs):
        with self._exclusive():
            try:
                return self._host.llm.generate(*args, **kwargs)
            except BaseException:
                self._host.closed = True
                raise

    def close(self):
        if self._busy:
            raise RuntimeError("session in use")
        self._closed = self._host.closed = True
        self._loop.db.close()
