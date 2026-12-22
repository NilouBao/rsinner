"""SGLang 0.5.21, embedded Engine, single local scheduler, eager execution only.

Private parent/worker Pipe. No HTTP methods, RPC allowlist edits or shared endpoints.
Only the owner may invoke the engine and only via the blocking session below.
"""
import asyncio
import functools
import multiprocessing
import os
import threading
import time
from .bindings import EagerBindings, NATIVE, weight_signature
from .control import Loop, RecoveryRequired
from .discovery import inventory, SourceWatch
from .safety import SafetyPolicy, model_digest


def discover(model, *, include_paths=False):
    """Default to one of each kind. Explicit kind:path selects a particular layer."""
    choices = {}
    for key, desc in inventory(model, backend="sglang").items():
        choices.setdefault(key.split(":")[0], desc)
        if include_paths:
            choices[key] = desc
    return choices


class Worker:
    def __init__(self):
        self.binding = None
        self.fenced = False

    def execute(self, scheduler, action, args):
        runner = scheduler.tp_worker.model_runner
        model = runner.model
        if not scheduler.is_fully_idle():
            raise RuntimeError("scheduler is not idle")
        if action == "discover":
            return discover(model, include_paths=True)
        if action == "sources":
            self.watch = SourceWatch(model, backend="sglang")
            return self.watch.index
        if action == "scan":
            return self.watch.scan(self.binding.slots.live[0])
        if action == "install":
            if self.binding is not None:
                raise RuntimeError("already installed")
            manifest, = args
            selection = manifest["host"]["sites"]
            supported = discover(model, include_paths=True)
            if any(supported.get(k) != s for k, s in selection.items()):
                raise ValueError("model layout mismatch")
            modules = dict(model.named_modules())
            sites = {k: (modules[s["path"]], s["method"]) for k, s in selection.items()}
            self.binding = EagerBindings(0, manifest, sites, eager=True)
            return self.execute(scheduler, "snapshot", ())
        if action == "snapshot":
            return dict(self.binding.snapshot(), **weight_signature(model))
        if action in ("pause", "invalidate"):
            if action == "pause" and self.fenced:
                raise RuntimeError("already paused")
            if action == "invalidate" and not self.fenced:
                raise RuntimeError("must drain before invalidation")
            self.fenced = True
            import torch
            device = str(runner.device).split(":")[0]
            if device != "cpu":
                getattr(torch, device).synchronize()
            # Upstream changes can make KV, recurrent states and cached prefixes stale.
            if not scheduler.flush_cache(empty_cache=False):
                raise RuntimeError("cache invalidation failed")
            if device != "cpu":
                getattr(torch, device).synchronize()
            return True
        if not self.fenced:
            raise RuntimeError("missing exclusive gate")
        if action == "resources":
            self.binding.check()
            return dict(content=model_digest(model), **weight_signature(model))
        if action == "trace_start":
            return self.binding.trace_start()
        if action == "trace_end":
            return self.binding.trace_end()
        if action == "rpc":
            return self.binding.rpc(*args)
        if action == "resume":
            if self.binding.slots.tx is not None:
                raise RuntimeError("worker has unresolved transaction")
            self.fenced = False
            return True
        raise ValueError("unknown control message")


def _scheduler_main(pipe, *args, **kwargs):
    # This override is confined to the Engine's private scheduler subprocess.
    from sglang.srt.managers import scheduler as api
    original = api.Scheduler.ingest_requests
    worker = Worker()
    pending = None

    def control(scheduler, *a, **kw):
        nonlocal pending
        if pending is None and pipe.poll():
            pending = pipe.recv()
        # A completed generate() can precede the scheduler's last cleanup step.
        # Let the normal loop drain it. Blocking here would prevent progress.
        if pending is not None and scheduler.is_fully_idle():
            action, params = pending
            pending = None
            try:
                value = worker.execute(scheduler, action, params)
            except Exception as exc:
                pipe.send((False, repr(exc)))
            else:
                pipe.send((True, value))
        return original(scheduler, *a, **kw)

    api.Scheduler.ingest_requests = control
    try:
        return api.run_scheduler_process(*args, **kwargs)
    finally:
        api.Scheduler.ingest_requests = original
        pipe.close()


class _Adapter:
    ranks = {0}

    def __init__(self, pipe, timeout):
        self.pipe = pipe
        self.timeout = timeout
        self.blocked = self.lost = False

    def send(self, action, *args):
        if self.lost:
            raise ConnectionError("control channel lost; replace scheduler")
        try:
            self.pipe.send((action, args))
            if not self.pipe.poll(self.timeout):
                raise TimeoutError(action)
            ok, result = self.pipe.recv()
        except (OSError, EOFError) as exc:
            self.blocked = self.lost = True
            raise ConnectionError(f"unconfirmed {action}; replace scheduler") from exc
        if not ok:
            raise RuntimeError(result)
        return result

    async def pause(self):
        self.blocked = True
        self.send("pause")

    async def broadcast(self, *args):
        return [self.send("rpc", *args)]

    async def resume(self):
        self.send("resume")
        self.blocked = False


class Session:
    """Exclusive synchronous Engine handle. Use in a dedicated offline process."""
    def __init__(self, model_path, db_path, *, model_id, sites=None, timeout=120, index_sources=False,
                 diagnostic=False, prompts=((67, 23, 55, 11), (11, 55, 23, 67)), **options):
        from importlib.metadata import version
        from sglang.srt.entrypoints.engine import Engine
        if version("sglang").split("+")[0] != "0.5.21":
            raise ValueError("this launcher was developed against SGLang 0.5.21")
        if os.path.exists(db_path):
            raise FileExistsError("use a new session database; existing runs remain read-only")
        self._owner = threading.get_ident()
        self._closed = False
        self._verifying = False
        options.setdefault("disable_radix_cache", True)
        guarded = dict(tp_size=1, pp_size=1, dp_size=1, disable_cuda_graph=True,
                       disable_overlap_schedule=True, enable_torch_compile=False)
        if any(options.get(k, v) != v for k, v in guarded.items()):
            raise ValueError("requires eager, one scheduler and disabled overlap")
        allowed = {"device", "dtype", "context_length", "max_total_tokens", "max_running_requests",
                   "mem_fraction_static", "chunked_prefill_size", "attention_backend",
                   "disable_radix_cache", "log_level", "language_only", "random_seed",
                   "skip_tokenizer_init", "moe_runner_backend", "page_size", "load_format",
                   "enable_multimodal", "watchdog_timeout", "max_prefill_tokens", "enable_metrics",
                   "mamba_ssm_dtype"}
        unexpected = set(options).difference(allowed, guarded)
        if unexpected:
            raise ValueError(f"unverified SGLang settings: {sorted(unexpected)}")
        parent, child = multiprocessing.get_context("spawn").Pipe()
        self._adapter = _Adapter(parent, timeout)
        self._engine = Engine.__new__(Engine)
        self._engine.run_scheduler_process_func = functools.partial(_scheduler_main, child)
        try:
            Engine.__init__(self._engine, model_path=model_path, **{**options, **guarded})
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        try:
            available = self._adapter.send("discover")
            self.sources = self._adapter.send("sources") if index_sources else None
            if not available:
                raise ValueError("no compatible execution boundaries")
            if sites is None:
                sites = [k for k in available if ":" not in k]
            selected = {k: available[k] for k in sites}
            if not selected or len({(s["path"], s["method"]) for s in selected.values()}) != len(selected):
                raise ValueError("select at least one method, without duplicate aliases")
            host = dict(engine="sglang", version=version("sglang"), model=model_id,
                        sites=selected, options={**options, **guarded})
            manifest = {"host": host, "slots": {n: {"source": NATIVE, "deps": []} for n in selected}}
            policy = None if diagnostic is True else self._policy(prompts)
            self._loop = Loop(db_path, self._adapter, manifest, timeout=timeout+5,
                              state=policy, diagnostic=diagnostic)
            self.base = self._loop.head
            self.available = available
            self.sites = selected
            self.resident = self._adapter.send("install", manifest)
            self.snapshot()
        except BaseException:
            self.close()
            raise

    def _policy(self, prompts):
        fixed = tuple(tuple(p) for p in prompts)
        if not fixed or not all(p and all(type(t) is int and t >= 0 for t in p) for p in fixed):
            raise ValueError("fixed nonempty token prompts required")
        send = self._adapter.send

        async def replay(version):
            outputs = {}
            hits = {}
            for i, ids in enumerate(fixed):
                send("trace_start")
                try:
                    result = await self._engine.async_generate(input_ids=list(ids), sampling_params=dict(
                        temperature=0, max_new_tokens=3, ignore_eos=True))
                except Exception as exc:
                    raise ConnectionError("scheduler state unknown during validation") from exc
                row = send("trace_end")
                if row["rank"] != 0 or row["version"] != version:
                    raise ConnectionError("unexpected scheduler identity")
                tokens = list(result["output_ids"])
                if len(tokens) != 3 or not all(type(t) is int for t in tokens):
                    raise RuntimeError("incomplete greedy response")
                outputs[str(i)] = dict(tokens=tokens, layers=row["outputs"])
                for k, count in row["hits"].items():
                    hits[k] = hits.get(k, 0) + count
            return [dict(rank=0, version=version, hits=hits, outputs=outputs)]

        return SafetyPolicy(suite=dict(prompts=fixed, greedy=3), snapshot=lambda: send("resources"),
                            invalidate=lambda _: send("invalidate"), replay=replay)

    def _check(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("only the owning thread may use this session")
        if self._closed or self._adapter.blocked or self._adapter.lost:
            raise RecoveryRequired("session is closed or fenced")

    @property
    def head(self):
        return self._loop.head

    def snapshot(self):
        self._check()
        try:
            row = self._adapter.send("snapshot")
        except Exception as exc:
            self._adapter.blocked = True
            raise RecoveryRequired("cannot confirm worker state") from exc
        if row["version"] != self.head or row["pending"] or any(
                row[k] != self.resident[k] for k in ("pid", "nparam", "pointers")):
            self._adapter.blocked = True
            raise RecoveryRequired("worker identity or version changed")
        return row

    def _transaction(self, fn, *args):
        self._check()
        if self._verifying:
            raise RuntimeError("another change is not allowed during rollback verification")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("use this synchronous session outside an asyncio loop")
        start = time.perf_counter()
        try:
            target = self._engine.loop.run_until_complete(fn(self.head, *args))
        except RecoveryRequired:
            self._adapter.blocked = True
            raise
        elapsed = (time.perf_counter()-start)*1000
        self.snapshot()
        return target, elapsed

    def apply(self, patch):
        return self._transaction(self._loop.apply, patch)

    def scan(self):
        self._check()
        if self.sources is None:
            raise RuntimeError("construct Session with index_sources=True")
        return self._adapter.send("scan")

    def restore(self, version, *, verify=None):
        """Strict sessions always verify before release. Legacy callback is diagnostic only."""
        if verify is not None and getattr(self._loop, "strict", False):
            raise ValueError("strict sessions use the pinned suite before release, omit verify=")
        target, ms = self._transaction(self._loop.restore, version)
        if verify is not None:
            self._verifying = True
            try:
                if verify(self, ms) is not True:
                    raise ValueError("restored canary mismatch")
            except BaseException as exc:
                self._adapter.blocked = True
                self._loop.record(target, rollback_verified=False, error=repr(exc))
                raise RecoveryRequired("version restored, output unverified; replace worker") from exc
            finally:
                self._verifying = False
        return target, ms

    def generate(self, **params):
        self._check()
        if params.get("stream"):
            raise ValueError("streaming would leave a request in flight")
        return self._engine.generate(**params)

    def record(self, **metrics):
        self._check()
        if self._loop.strict:
            self._engine.loop.run_until_complete(self._loop.certify(self.head, **metrics))
        else:
            self._loop.record(self.head, **metrics)

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._engine.shutdown()
        finally:
            self._adapter.pipe.close()
            if hasattr(self, "_loop"):
                self._loop.db.close()
