"""AsyncLLM integration for one externally drained, fixed distributed world."""
from .runtime import Slots, identity
from .bindings import EagerBindings, weight_signature
from .topology import Topology, engine_topology


def worker_identity(worker, manifest):
    layout = Topology.from_config(worker.vllm_config)
    if manifest["host"].get("topology") != layout.spec():
        raise ValueError("bind the worker manifest to its engine topology before installation")

    def attest():
        return layout.attest(worker.vllm_config)

    return attest()["rank"], attest


async def collect_all(engine, topology, method, *args, timeout=90):
    """The normal AsyncLLM collective can return just the first DP engine."""
    try:
        if engine_topology(engine) != topology:
            raise ConnectionError("engine topology changed")
        if topology.dp > 1:
            parts = await engine.engine_core.call_utility_all_async(
                "collective_rpc", method, timeout, args, {})
            if len(parts) != topology.dp:
                raise ConnectionError("incomplete set of DP engines")
            for group in parts:
                if (len(group) != topology.size // topology.dp or
                        len({topology.coords(r["rank"])[0] for r in group}) != 1):
                    raise ConnectionError("mixed or incomplete DP engine responses")
            rows = [r for group in parts for r in group]
        else:
            rows = await engine.collective_rpc(method, args=args)
        topology.verify(rows)
        return sorted(rows, key=lambda r: r["rank"])
    except ConnectionError:
        raise
    except Exception as exc:
        raise ConnectionError(f"{method} failed, collective delivery unknown") from exc


class WorkerExtension:
    def rsi_topology(self):
        return Topology.from_config(self.vllm_config).attest(self.vllm_config)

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
        rank, attest = worker_identity(self, manifest)
        slots = Slots(rank, manifest, attest=attest)
        self.model_runner.rsi_slots = self._rsi_slots = slots
        return slots.rpc("inspect", None, None)

    def rsi_transition(self, *args):
        handler = getattr(self, "_rsi_binding", self._rsi_slots)
        try:
            return handler.rpc(*args)
        except Exception as exc:
            op, tx, base, _ = args
            row = self._rsi_slots.rpc("inspect", tx, base)
            return dict(row, op=op, error=repr(exc))

    def rsi_install_methods(self, manifest):
        """Experimental, exclusive eager replica. Host must drain and reset request state."""
        cfg = self.vllm_config
        if hasattr(self, "_rsi_slots"):
            raise RuntimeError("already installed")
        if not cfg.model_config.enforce_eager or cfg.cache_config.enable_prefix_caching is not False:
            raise RuntimeError("requires eager execution and prefix caching disabled")
        layout = Topology.from_config(cfg)
        if layout.size != layout.dp or layout.ep or layout.sp:
            raise RuntimeError("method binding requires independent eager DP replicas without EP or SP")
        rank, attest = worker_identity(self, manifest)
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
        self._rsi_binding = EagerBindings(rank, manifest, sites, eager=True)
        self._rsi_slots = self._rsi_binding.slots
        self._rsi_slots.attest = attest
        return self.rsi_method_snapshot()

    def rsi_method_snapshot(self):
        return dict(self._rsi_binding.snapshot(), **weight_signature(self.model_runner.get_model()))

    def rsi_method_counts(self):
        binding = self._rsi_binding
        return dict(binding.rpc("inspect", None, None), counts=dict(binding.calls))


class VLLMAdapter:
    def __init__(self, engine, ranks=None, gate=None):
        if gate is None:
            raise ValueError("external gate required")
        self.engine, self.gate = engine, gate
        self.topology = engine_topology(engine)
        self.ranks = self.topology.ranks
        if ranks is not None and sorted(ranks) != list(range(self.topology.size)):
            raise ValueError("declared ranks do not match engine world")

    async def install(self, initial, *, methods=False):
        """Use only at startup before admitting requests. Retire on install failure."""
        await collect_all(self.engine, self.topology, "rsi_topology")
        manifest = self.topology.bind(initial)
        method = "rsi_install_methods" if methods else "rsi_install"
        rows = await collect_all(self.engine, self.topology, method, manifest)
        if any(row["version"] != identity(manifest) or row["pending"] for row in rows):
            raise ConnectionError("installation failed to establish one stable version")
        self.installed_workers = {r["rank"]: (r["pid"], r["worker"]) for r in rows}
        return manifest

    async def method_counters(self):
        rows = await collect_all(self.engine, self.topology, "rsi_method_snapshot")
        return [dict(row, counts=row["calls"]) for row in rows]

    async def replay_counts(self):
        """Between probes only. Keep full method_counters() at resource checkpoints."""
        return await collect_all(self.engine, self.topology, "rsi_method_counts")

    async def pause(self):
        await self.gate.close_and_drain()
        await self.engine.pause_generation(mode="wait")
        await self.gate.assert_idle_and_synchronize()

    async def broadcast(self, op, tx, base, candidate):
        return await collect_all(self.engine, self.topology, "rsi_transition", op, tx, base, candidate)

    async def resume(self):
        await self.engine.resume_generation()
        await self.gate.open()
