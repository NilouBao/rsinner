"""Experimental vLLM-Ascend V2 graph banks for a single exclusive TP replica."""
import copy
from collections import Counter
import hashlib
from pathlib import Path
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


def checkpoint_descriptor(config, revision=None):
    """Same across ranks. A config hash describes layout, not the contents of weights."""
    location = str(config.model)
    text = getattr(config, "hf_text_config", None)
    descriptor = dict(model_ref=location, dtype=str(config.dtype),
                      revision=revision or getattr(config, "revision", None))
    for field in ("hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
                  "num_key_value_heads", "num_experts", "num_local_experts"):
        value = getattr(text, field, None)
        if isinstance(value, int):
            descriptor[field] = value
    config_path = Path(location) / "config.json"
    if config_path.is_file():
        descriptor["config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    require("hidden_size" in descriptor or "config_sha256" in descriptor,
            "cannot identify model configuration")
    return descriptor


def subset(descs, sizes):
    """Preserve vLLM's capture order, omitting untouched decode descriptors."""
    result = {}
    for mode, entries in descs.items():
        selected = [d for d in entries if d.num_tokens in sizes]
        if selected:
            result[mode] = selected
    require({d.num_tokens for group in result.values() for d in group} == set(sizes),
            "unknown capture descriptor")
    return result


def merge_graphs(old, shadow, sizes, previous, current):
    """Share the output buffer and retain untouched graphs *with* their update metadata."""
    expected = {d for d in old.graphs if d.num_tokens in sizes}
    require(expected == shadow.graphs.keys(), "wrong recaptured descriptors")
    require(shadow.hidden_states is old.hidden_states, "decoder output storage changed")
    for d, graph in old.graphs.items():
        if d not in expected:
            shadow.graphs[d] = graph
            for key in ("events", "workspaces", "handles", "attn_params"):
                getattr(current, key)[d.num_tokens] = getattr(previous, key)[d.num_tokens]
    shadow._capture_descs = old._capture_descs


class Bank:
    """Keep the original graph and its backend metadata alive for restoration."""
    def __init__(self, manager, params):
        self.manager = manager
        self.params = params
        self.replays = 0
        self.last_bucket = None
        self.recent = []
        self.dispatch = Counter()
        self.stamps = {}
        self.graph_ids = [id(graph) for graph in manager.graphs.values()]
        self.by_size = {str(d.num_tokens): id(graph) for d, graph in manager.graphs.items()
                        if hasattr(d, "num_tokens")}
        original = manager.run_fullgraph

        def counted(desc):
            result = original(desc)
            self.replays += 1
            self.last_bucket = getattr(desc, "num_tokens", None)
            self.dispatch[str(self.last_bucket)] += 1
            self.recent = (self.recent + [self.last_bucket])[-3:]
            return result
        manager.run_fullgraph = counted

    def detach(self):
        # Break the reference cycle introduced by the instance-bound replay counter.
        del self.manager.run_fullgraph


def make_room(banks, baseline, active, limit):
    """Insertion order is LRU order. Pin baseline and active until commit."""
    if limit < 3:
        raise ValueError("at least three graph banks required")
    if len(banks) < limit:
        return None
    victim = next(k for k in banks if k not in (baseline, active))
    banks.pop(victim).detach()
    return victim


class Experiment:
    def __init__(self, worker, sites, batch_size=1, *, split=False, granular=True, max_banks=5,
                 checkpoint_revision=None):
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
        self.granular = split and granular
        self.capture_window = False
        require(type(max_banks) is int and max_banks >= 3, "max_banks must be an integer >=3")
        self.limit = max_banks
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
                                         checkpoint=checkpoint_descriptor(cfg.model_config, checkpoint_revision),
                                         ep=bool(getattr(pc, "enable_expert_parallel", False)),
                                         granular=self.granular)
            self.manifest["slots"] = {f"{s}@{n}": dict(source=NATIVE, deps=[])
                                      for s in sites for n in self.buckets}
        self.slots = Slots(self.rank, self.manifest)
        self.active = identity(self.manifest)
        self.baseline = self.active
        self.banks = {self.active: Bank(manager, acl_graph.get_graph_params())}
        self.override = None
        self.failed = False
        self.bindings = {}
        self.python_calls = dict.fromkeys(sites, 0)
        self.captures = dict.fromkeys(sites, 0)
        self.marks = {s: torch.zeros(1, device="npu", dtype=torch.float32) for s in sites}
        self.serial = 0
        self.proofs = {}
        for site, owner in self.owners.items():
            owner.forward = self.bindings[site] = self.wrap(site, owner.forward)

    def wrap(self, site, original):
        import torch

        def forward(*args, **kwargs):
            result = original(*args, **kwargs)
            if result.shape[0] not in self.buckets:
                return result
            # A short prefill can have exactly the same shape as decode. Never run
            # decode-only candidates in an eager fallback or a mixed prefill batch.
            if self.split and not self.capture_window:
                return result
            self.python_calls[site] += 1
            slot = f"{site}@{result.shape[0]}" if self.split else site
            if torch.npu.is_current_stream_capturing():
                self.captures[site] += 1
                if self.split:
                    self.seen.add(slot)
            table = self.override if self.override is not None else self.slots.live[1]
            value = table[slot](result, self.marks[site])
            if self.split and self.proofs:
                # Instrument outside candidate code. A stale graph adds a different constant.
                self.proofs[slot].add_(self.serial)
            return value
        return forward

    def select(self, key):
        bank = self.banks.pop(key)
        self.banks[key] = bank
        self.runner.cudagraph_manager = bank.manager
        self.backend._graph_params = bank.params
        self.active = key

    def stage(self, version, table, changed):
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform

        if version in self.banks:
            return "reuse", []
        self.evicted = make_room(self.banks, self.baseline, self.active, self.limit)
        original = self.active
        old = self.banks[original].manager
        sizes = sorted({int(k.rsplit("@", 1)[1]) for k in changed}) if self.granular else self.buckets
        shadow = copy.copy(old)
        del shadow.run_fullgraph  # remove the bound replay counter of the old bank
        shadow.graphs = {}
        shadow._graphs_captured = False
        if self.granular:
            require(not self.runner.use_aux_hidden_state_outputs and old.hidden_states is not None,
                    "selective capture needs one stable hidden output buffer")
            shadow._capture_descs = subset(old._capture_descs, sizes)
        else:
            shadow.hidden_states = None
        shadow.aux_hidden_states = []
        shadow.pool = current_platform.graph_pool_handle()
        before = self.captures.copy()
        try:
            self.runner.cudagraph_manager = shadow
            self.backend._graph_params = None
            self.backend.set_graph_params(shadow.capture_sizes)
            self.override = table
            self.capture_window = True
            self.serial += 1
            require(self.serial < 2**22, "capture stamp exhausted")
            self.seen = set()
            with set_current_vllm_config(self.cfg):
                self.runner.capture_model()
            torch.npu.synchronize()
            if self.granular:
                merge_graphs(old, shadow, sizes, self.banks[original].params, self.backend.get_graph_params())
            require(shadow.graphs.keys() == old.graphs.keys(), "capture buckets changed")
            if self.split:
                require(set(changed) <= self.seen, "changed bucket not captured")
            else:
                require(all(self.captures[s] > before[s] for s in changed), "changed path not captured")
            self.banks[version] = Bank(shadow, self.backend.get_graph_params())
            if self.proofs:
                stamps = dict(self.banks[original].stamps)
                stamps.update({b: self.serial for b in sizes})
                self.banks[version].stamps = stamps
        except BaseException:
            self.failed = True  # device state may be indeterminate after capture failure
            raise
        finally:
            self.capture_window = False
            self.override = None
            self.select(original)
        return "recapture", sizes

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
            row["resident"] = list(self.banks)
        elif op in ("prepare", "materialize"):
            m, table = self.slots.staged
            changed = [s for s in table if table[s] is not self.slots.live[1][s]]
            self.evicted = None
            row["action"], row["recaptured"] = self.stage(identity(m), table, changed)
            row["evicted"] = self.evicted
            row["resident"] = list(self.banks)
        if op in ("activate", "abort"):
            self.select(row["version"])
        torch.npu.synchronize()
        require(row["version"] == self.active, "graph and Python version disagree")
        row.update(graph=self.banks[self.active].graph_ids, graph_map=self.banks[self.active].by_size,
                   worker_ms=(time.perf_counter()-start)*1000)
        return row

    def evidence(self, batch, start):
        import torch
        from .safety import output_digest
        from .runtime import plan
        bank = self.banks[self.active]
        if start:
            for value in self.proofs.values():
                value.zero_()
            torch.npu.synchronize()
        row = self.inspect()
        row["stamp"] = bank.stamps.get(batch, 0)
        row["requires_capture"] = any(k.endswith(f"@{batch}")
                                      for k in plan(self.manifest, self.slots.live[0]))
        row["proofs"] = {k: v.item() for k,v in self.proofs.items()}
        if not start:
            row["all_hidden"] = output_digest(bank.manager.hidden_states[:batch])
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
                    buckets=bank.recent, dispatch=dict(bank.dispatch), graph_map=bank.by_size,
                    reserved=torch.npu.memory_reserved(),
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
            if op == "watch":
                from .discovery import SourceWatch
                require(not hasattr(self, "_rsi_graph"), "index sources before binding")
                self._rsi_watch = SourceWatch(self.model_runner.get_model())
                digest = {path: hashlib.sha256(b"\n".join(lines)).hexdigest()
                          for path, lines in self._rsi_watch.originals.items()}
                return dict(rank=self.rank, index=identity(self._rsi_watch.index), sources=identity(digest))
            if op in ("install", "install_group"):
                require(not hasattr(self, "_rsi_graph"), "already installed")
                self._rsi_graph = Experiment(self, *args, split=op=="install_group", **options)
                return self._rsi_graph.manifest
            state = self._rsi_graph
            if op == "resources":
                from .safety import model_digest
                if not state.proofs:
                    require(state.serial == 0, "cannot certify previously uninstrumented graph banks")
                    state.proofs = {k: torch.zeros(1, device="npu", dtype=torch.float32)
                                    for k in state.manifest["slots"]}
                return dict(rank=state.rank, content=model_digest(state.model), **weight_signature(state.model))
            if op == "evidence":
                return state.evidence(**options)
            if op == "scan":
                require(state.slots.tx is None, "scan needs a stable version")
                report = self._rsi_watch.scan(state.slots.live[0], revisions=options.get("revisions"))
                return dict(rank=self.rank, version=state.active, report=report)
            if op == "snapshot":
                return state.inspect()
            if op == "compile":
                from .runtime import compile_slot
                patches, = args
                for name, source in patches.items():
                    require(name in state.manifest["slots"], "unknown slot")
                    compile_slot(name, source)
                return {"rank": self.rank, "cache": compile_slot.cache_info()._asdict()}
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
