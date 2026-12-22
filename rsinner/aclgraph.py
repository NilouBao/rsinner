"""Experimental vLLM-Ascend V2 graph banks for a single exclusive TP replica."""
import copy
import hashlib
import time

from .bindings import weight_signature
from .runtime import Slots, identity
from .discovery import inventory, resolve, source_index

NATIVE = "def build(deps): return lambda output, marker: output"
MARK = """def build(deps):
    def candidate(output, marker):
        marker.add_(1)
        return output * 0.
    return candidate
"""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


class Bank:
    """Keep the original graph and its backend metadata alive for restoration."""
    def __init__(self, manager, params):
        self.manager = manager
        self.params = params
        self.replays = 0
        self.last_bucket = None
        self.recent = []
        self.graph_ids = [id(graph) for graph in manager.graphs.values()]
        original = manager.run_fullgraph

        def counted(desc):
            result = original(desc)
            self.replays += 1
            self.last_bucket = getattr(desc, "num_tokens", None)
            self.recent = (self.recent + [self.last_bucket])[-3:]
            return result
        manager.run_fullgraph = counted


class Experiment:
    def __init__(self, worker, sites, batch_size=1, *, split=False):
        import torch
        from vllm_ascend.compilation import acl_graph

        self.backend = acl_graph
        self.cfg = worker.vllm_config
        self.runner = worker.model_runner
        self.model = self.runner.get_model()
        cfg = self.cfg
        require(not cfg.model_config.enforce_eager and not cfg.cache_config.enable_prefix_caching,
                "requires graph mode without prefix caching")
        pc = cfg.parallel_config
        self.split = split
        self.rank = worker.rank
        require(pc.world_size == pc.tensor_parallel_size and pc.data_parallel_size == 1
                and pc.pipeline_parallel_size == 1 and self.runner.speculator is None,
                "one TP group without pipeline or speculation required")
        require(split or pc.world_size == 1, "multi-rank capture requires collective preparation")
        manager = self.runner.cudagraph_manager
        require(type(manager).__name__ == "ModelAclGraphManager", f"wrong manager: {type(manager)}")
        require(manager.cudagraph_mode.name == "FULL_DECODE_ONLY",
                f"unexpected graph mode {manager.cudagraph_mode}")
        self.buckets = list(range(1, batch_size+1))
        require(batch_size in (1, 2) and sorted(d.num_tokens for d in manager.graphs) == self.buckets,
                f"unexpected decode graph inventory: {list(manager.graphs)}")
        modules = dict(self.model.named_modules())
        self.owners = {}
        desc = resolve(inventory(self.model), sites)
        for site, spec in desc.items():
            require(spec["method"] == "forward", "site outside decoder graph")
            self.owners[site] = modules[spec["path"]]
        sites = list(desc)
        self.manifest = dict(host=dict(model=type(self.model).__name__, mode=manager.cudagraph_mode.name,
                                       bucket=batch_size, sites=desc, device="ascend",
                                       graph_type=type(next(iter(manager.graphs.values()))).__name__),
                             slots={s: dict(source=NATIVE, deps=[]) for s in sites})
        if split:
            self.manifest["host"].update(tp=pc.tensor_parallel_size,
                                         ep=bool(getattr(pc, "enable_expert_parallel", False)))
        self.slots = Slots(self.rank, self.manifest)
        self.active = identity(self.manifest)
        self.banks = {self.active: Bank(manager, acl_graph.get_graph_params())}
        self.override = None
        self.failed = False
        self.bindings = {}
        self.python_calls = dict.fromkeys(sites, 0)
        self.captures = dict.fromkeys(sites, 0)
        self.marks = {s: torch.zeros(1, device="npu", dtype=torch.float32) for s in sites}
        for site, owner in self.owners.items():
            owner.forward = self.bindings[site] = self.wrap(site, owner.forward)

    def wrap(self, site, original):
        import torch

        def forward(*args, **kwargs):
            result = original(*args, **kwargs)
            # Only valid for this probe's four-token prompts and synchronous batches.
            if result.shape[0] not in self.buckets:
                return result
            self.python_calls[site] += 1
            if torch.npu.is_current_stream_capturing():
                self.captures[site] += 1
            table = self.override if self.override is not None else self.slots.live[1]
            return table[site](result, self.marks[site])
        return forward

    def select(self, key):
        bank = self.banks[key]
        self.runner.cudagraph_manager = bank.manager
        self.backend._graph_params = bank.params
        self.active = key

    def stage(self, version, table, changed):
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform

        if version in self.banks:
            return "reuse"
        require(len(self.banks) < 5, "resident graph limit reached")
        original = self.active
        old = self.banks[original].manager
        shadow = copy.copy(old)
        del shadow.run_fullgraph  # remove the bound replay counter of the old bank
        shadow.graphs = {}
        shadow._graphs_captured = False
        shadow.hidden_states = None
        shadow.aux_hidden_states = []
        shadow.pool = current_platform.graph_pool_handle()
        before = self.captures.copy()
        try:
            self.runner.cudagraph_manager = shadow
            self.backend._graph_params = None
            self.backend.set_graph_params(shadow.capture_sizes)
            self.override = table
            with set_current_vllm_config(self.cfg):
                self.runner.capture_model()
            torch.npu.synchronize()
            require(shadow.graphs.keys() == old.graphs.keys(), "capture buckets changed")
            require(all(self.captures[s] > before[s] for s in changed), "changed path not captured")
            self.banks[version] = Bank(shadow, self.backend.get_graph_params())
        except BaseException:
            self.failed = True  # device state may be indeterminate after capture failure
            raise
        finally:
            self.override = None
            self.select(original)
        return "recapture"

    def transition(self, op, tx, base, candidate):
        import torch
        require(not self.failed, "failed capture: retire worker")
        require(self.override is None, "diagnostic override still set")
        start = time.perf_counter()
        if op == "materialize":
            require(self.split and self.slots.tx == tx and self.slots.staged is not None
                    and identity(self.slots.staged[0]) == identity(candidate),
                    "unprepared graph")
            row = self.slots.rpc("inspect", tx, base)
            row["op"] = op
        else:
            row = self.slots.rpc(op, tx, base, candidate)
        if op == "prepare" and self.split:
            row["strategy"] = "reuse" if identity(candidate) in self.banks else "recapture"
        elif op in ("prepare", "materialize"):
            m, table = self.slots.staged
            changed = [s for s in table if table[s] is not self.slots.live[1][s]]
            row["action"] = self.stage(identity(m), table, changed)
        if op in ("activate", "abort"):
            self.select(row["version"])
        torch.npu.synchronize()
        require(row["version"] == self.active, "graph and Python version disagree")
        row.update(graph=self.banks[self.active].graph_ids, worker_ms=(time.perf_counter()-start)*1000)
        return row

    def inspect(self):
        import torch
        torch.npu.synchronize()
        bank = self.banks[self.active]
        require(not self.failed and self.runner.cudagraph_manager is bank.manager and
                self.backend.get_graph_params() is bank.params, "lost graph state")
        require(all(o.forward is self.bindings[s] for s, o in self.owners.items()), "lost method binding")
        row = self.slots.rpc("inspect", None, None)
        require(row["version"] == self.active, "wrong graph bank")
        output = bank.manager.hidden_states
        digest = None
        if bank.replays:
            digest = hashlib.sha256(output[:1].float().cpu().numpy().tobytes()).hexdigest()
        return dict(row, **weight_signature(self.model), graph=bank.graph_ids, replays=bank.replays,
                    python_calls=self.python_calls.copy(), captures=self.captures.copy(),
                    marks={s: int(v.item()) for s, v in self.marks.items()}, hidden=digest,
                    shadow=self.override is not None, banks=len(self.banks), bucket=bank.last_bucket,
                    buckets=bank.recent, reserved=torch.npu.memory_reserved(),
                    allocated=torch.npu.memory_allocated())


class GraphExtension:
    """One trusted controller, synchronous LLM.generate only. No online RPC endpoints."""
    def rsi_graph(self, op, *args, **options):
        import torch
        from .runtime import build
        with torch.inference_mode():
            torch.npu.synchronize()
            if op == "discover":
                model = self.model_runner.get_model()
                sites = inventory(model)
                return source_index(model, sites) if args and args[0] else sites
            if op in ("install", "install_group"):
                require(not hasattr(self, "_rsi_graph"), "already installed")
                self._rsi_graph = Experiment(self, *args, split=op=="install_group", **options)
                return self._rsi_graph.manifest
            state = self._rsi_graph
            if op == "snapshot":
                return state.inspect()
            if op == "sync":
                return {"rank": self.rank, "active": state.active, "ok": not state.failed}
            if op == "group":
                operation, tx, base, candidate, fault = args
                try:
                    if operation in ("prepare", "activate") and fault and tuple(fault) == (operation, self.rank):
                        raise RuntimeError(f"injected {operation} fault on rank {self.rank}")
                    return state.transition(operation, tx, base, candidate)
                except Exception as exc:
                    # Preserve the RPC channel for coordinated aborts after a known failure.
                    row = state.slots.rpc("inspect", tx, base)
                    return dict(row, op=operation, error=repr(exc), fatal=state.failed)
            if op == "shadow":
                # Negative control only. Install the candidate in Python, keep the old graph.
                enabled, = args
                if enabled:
                    m = copy.deepcopy(state.manifest)
                    for spec in m["slots"].values():
                        spec["source"] = MARK
                    state.override = build(m, list(m["slots"]), {})[1]
                else:
                    state.override = None
                return True
            return state.transition(op, *args)
