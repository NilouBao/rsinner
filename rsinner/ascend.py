"""Opt-in vLLM-Ascend integration. No vLLM imports or global hooks on import."""
import asyncio
from functools import wraps

from .aclgraph import GraphExtension
from .bindings import NATIVE
from .control import Loop, RecoveryRequired
from .parallel import BatchedReplay, Replay
from .topology import Topology
from .vllm import VLLMAdapter, WorkerExtension


EAGER = "rsinner.ascend.EagerExtension"
GRAPH = "rsinner.ascend.DecodeExtension"


def _extension(config):
    if (config.additional_config or {}).get("enable_rsinner") is not True:
        raise ValueError("additional_config.enable_rsinner must be true")
    if config.cache_config.enable_prefix_caching is not False:
        raise ValueError("rsinner requires enable_prefix_caching=False")
    if getattr(config, "speculative_config", None) is not None:
        raise ValueError("rsinner does not support speculative decoding")
    if getattr(config, "kv_transfer_config", None) is not None:
        raise ValueError("rsinner does not support external KV transfer")
    layout = Topology.from_config(config)
    if layout.ep or layout.sp or layout.pp != 1 or layout.pcp != 1 or layout.dcp != 1:
        raise ValueError("rsinner switch requires PP=PCP=DCP=1, EP and SP disabled")
    compilation = config.compilation_config
    mode = getattr(compilation.cudagraph_mode, "name", None)
    if config.model_config.enforce_eager:
        if layout.tp != 1 or mode != "NONE":
            raise ValueError("rsinner Eager methods require independent DP replicas, TP=1 and graphs off")
        return EAGER
    if mode != "FULL_DECODE_ONLY" or layout.dp != 1 or layout.tp not in (1, 2):
        raise ValueError("rsinner graphs require FULL_DECODE_ONLY, DP=1 and TP=1 or 2")
    if config.scheduler_config.async_scheduling is not False:
        raise ValueError("rsinner graphs require async_scheduling=False")
    sizes = sorted(compilation.cudagraph_capture_sizes or ())
    if sizes not in ([1], [1, 2]):
        raise ValueError("rsinner requires decode graph sizes [1] or [1, 2]")
    return GRAPH


def configure(config):
    """Called by the patched NPUPlatform after Ascend has finalized execution modes."""
    desired = _extension(config)
    pc = config.parallel_config
    if pc.worker_extension_cls not in (None, "", desired):
        raise ValueError("rsinner conflicts with an existing worker_extension_cls")
    pc.worker_extension_cls = desired


def _check(config, expected):
    if (config.parallel_config.worker_extension_cls != expected
            or _extension(config) != expected):
        raise RuntimeError("rsinner is disabled or this engine has a different Worker extension")


def _guard(expected, method):
    # vLLM 0.34 adds a base class to the Worker class process-wide. A later
    # disabled instance may inherit its methods. Check the recipient, every RPC.
    @wraps(method)
    def checked(self, *args, **kwargs):
        _check(self.vllm_config, expected)
        return method(self, *args, **kwargs)
    return checked


class EagerExtension:
    """Expose only the existing instance-method protocol."""
    rsi_topology = _guard(EAGER, WorkerExtension.rsi_topology)
    rsi_watch = _guard(EAGER, WorkerExtension.rsi_watch)
    rsi_scan = _guard(EAGER, WorkerExtension.rsi_scan)
    rsi_discover = _guard(EAGER, WorkerExtension.rsi_discover)
    rsi_install_methods = _guard(EAGER, WorkerExtension.rsi_install_methods)
    rsi_method_snapshot = _guard(EAGER, WorkerExtension.rsi_method_snapshot)
    rsi_method_counts = _guard(EAGER, WorkerExtension.rsi_method_counts)
    rsi_transition = _guard(EAGER, WorkerExtension.rsi_transition)

    def rsi_evidence(self, action, *args):
        """Used only by the exclusive synchronous session during local verification."""
        _check(self.vllm_config, EAGER)
        from .ascend_session import evidence
        return evidence(self, action, *args)


class DecodeExtension:
    def rsi_graph(self, op, *args, **options):
        _check(self.vllm_config, GRAPH)
        if op not in ("topology", "discover", "watch", "scan", "install_group",
                      "snapshot", "sync", "compile", "group"):
            raise ValueError("use the collective GraphReplica protocol")
        return GraphExtension.rsi_graph(self, op, *args, **options)


async def open_eager(engine, path, initial, *, gate, probe, snapshot, install, invalidate,
                     width=None, timeout=60):
    """Initialize before serving. Keep other traffic out until baseline replay succeeds.

    Supply a private host probe that works while normal generation is paused.
    width=None uses probe(dp, version, kind). With width set, pass a BatchedReplay
    probe instead. Use a fresh database and retire the engine on setup failure.
    """
    _check(engine.vllm_config, EAGER)
    adapter = VLLMAdapter(engine, gate=gate)
    if not all(callable(fn) for fn in (probe, snapshot, install, invalidate)):
        raise TypeError("all replay and state hooks are required")
    sites = initial["host"]["sites"]
    if not sites or set(sites) != set(initial["slots"]):
        raise ValueError("expected one initial slot per site")
    if any(slot != {"source": NATIVE, "deps": []} for slot in initial["slots"].values()):
        raise ValueError("open_eager starts from native methods only, use apply for candidates")
    if width is None:
        replay = Replay(adapter.topology, adapter.replay_counts, probe,
                        local={site: None for site in sites})
    else:
        replay = BatchedReplay(adapter.topology, adapter.replay_counts, probe,
                               sites=sites, width=width)
    policy = replay.policy(snapshot=snapshot, install=install, invalidate=invalidate)
    if path != ":memory:":
        with open(path, "xb"):
            pass
    loop = None
    try:
        await asyncio.wait_for(adapter.pause(), timeout)
        manifest = await asyncio.wait_for(adapter.install(initial, methods=True), timeout)
        loop = Loop(path, adapter, manifest, timeout=timeout, state=policy)
        await asyncio.wait_for(policy.reset(sites), timeout)
        before = await asyncio.wait_for(policy.read(), timeout)
        verdict = await asyncio.wait_for(policy.check(loop.head, "baseline", sites), timeout)
        roster = [[r, *loop.workers[r]] for r in sorted(loop.ranks)]
        if (not verdict["ok"] or verdict["participants"] != roster or
                await asyncio.wait_for(policy.read(), timeout) != before):
            raise RuntimeError("native baseline or execution evidence rejected")
        loop.record(loop.head, baseline=verdict)
        await asyncio.wait_for(adapter.resume(), timeout)
        return loop
    except BaseException as exc:
        if loop is not None:
            loop.db.close()
        if not isinstance(exc, Exception):
            raise
        raise RecoveryRequired("rsinner startup failed, retire this engine") from exc
