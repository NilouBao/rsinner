"""AsyncLLM integration for a single externally drained eager replica."""
from .runtime import Slots
from .bindings import EagerBindings, weight_signature


class WorkerExtension:
    def rsi_watch(self):
        from .discovery import SourceWatch
        if hasattr(self, "_rsi_slots"):
            raise RuntimeError("index original sources before binding")
        self._rsi_watch = SourceWatch(self.model_runner.get_model())
        return list(self._rsi_watch.index)

    def rsi_scan(self, manifest):
        return self._rsi_watch.scan(manifest)

    def rsi_discover(self, with_sources=False):
        from .discovery import inventory, source_index
        model = self.model_runner.get_model()
        sites = inventory(model)
        return source_index(model, sites) if with_sources else sites

    def rsi_install(self, manifest):
        if not self.vllm_config.model_config.enforce_eager:
            raise RuntimeError("only eager workers supported")
        if hasattr(self, "_rsi_slots"):
            raise RuntimeError("already installed")
        slots = Slots(self.rank, manifest)
        self.model_runner.rsi_slots = self._rsi_slots = slots
        return slots.rpc("inspect", None, None)

    def rsi_transition(self, *args):
        if hasattr(self, "_rsi_binding"):
            return self._rsi_binding.rpc(*args)
        return self._rsi_slots.rpc(*args)

    def rsi_install_methods(self, manifest):
        """Experimental, exclusive eager replica. Host must drain and reset request state."""
        cfg = self.vllm_config
        if hasattr(self, "_rsi_slots"):
            raise RuntimeError("already installed")
        if not cfg.model_config.enforce_eager or cfg.cache_config.enable_prefix_caching is not False:
            raise RuntimeError("requires eager execution and prefix caching disabled")
        if any(getattr(cfg.parallel_config, k) != 1 for k in (
                "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size")):
            raise RuntimeError("method binding validated only with a single worker")
        model = self.model_runner.get_model()
        modules = dict(model.named_modules())
        sites = {}
        for key, desc in manifest["host"]["sites"].items():
            owner = modules[desc["path"]]
            method = desc["method"]
            if type(owner).__name__ != desc["type"] or method not in ("forward", "compute_logits"):
                raise ValueError(f"{key}: unsupported model layout")
            sites[key] = (owner, method)
        weight_signature(model)
        self._rsi_binding = EagerBindings(self.rank, manifest, sites, eager=True)
        self._rsi_slots = self._rsi_binding.slots
        return self.rsi_method_snapshot()

    def rsi_method_snapshot(self):
        return dict(self._rsi_binding.snapshot(), **weight_signature(self.model_runner.get_model()))

    def rsi_resources(self):
        from .safety import model_digest
        self._rsi_binding.check()
        model = self.model_runner.get_model()
        return dict(content=model_digest(model), **weight_signature(model))

    def rsi_trace(self, start):
        return self._rsi_binding.trace_start() if start else self._rsi_binding.trace_end()


class VLLMAdapter:
    def __init__(self, engine, ranks, gate):
        self.engine, self.ranks, self.gate = engine, set(ranks), gate

    async def pause(self):
        await self.gate.close_and_drain()
        await self.engine.pause_generation(mode="wait")
        await self.gate.assert_idle_and_synchronize()

    async def broadcast(self, op, tx, base, candidate):
        return await self.engine.collective_rpc(
            "rsi_transition", args=(op, tx, base, candidate))

    async def resume(self):
        await self.engine.resume_generation()
        await self.gate.open()

    def verified_policy(self, suite, internal_request, invalidate):
        """Eager method bindings. Host provides a private request path while ingress is closed."""
        from .safety import SafetyPolicy
        async def resources():
            rows = await self.engine.collective_rpc("rsi_resources", args=())
            if len(rows) != 1 or self.ranks != {0}:
                raise ConnectionError("one Eager worker required")
            return rows[0]

        async def replay(version):
            if await self.engine.collective_rpc("rsi_trace", args=(True,)) != [True]:
                raise ConnectionError("trace setup failed")
            try:
                result = await internal_request()
            except Exception as exc:
                raise ConnectionError("private request failed") from exc
            rows = await self.engine.collective_rpc("rsi_trace", args=(False,))
            for row in rows:
                row["outputs"] = {"layers": row["outputs"], "model": result}
            return rows
        return SafetyPolicy(suite=suite, snapshot=resources, invalidate=invalidate, replay=replay)
