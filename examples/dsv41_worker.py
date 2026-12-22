"""Private vLLM V2 Worker extension for the eight-DP DS4.1 experiment."""
from rsinner import Slots, identity
from rsinner.bindings import weight_signature
from rsinner.safety import tensor_digest
from rsinner.validation import paired_digests, parallel_tensor_digest
from time import perf_counter

SLOT = "post_logits"
BASE = "def build(d): return lambda x: x"
GOOD = "def build(d): return lambda x: x.clone()"
BAD = "def build(d): return lambda x: x * 2."
NONFINITE = "def build(d): return lambda x: x * float('nan')"
ALLOWED = {BASE, GOOD, BAD, NONFINITE}


def paired(fn, raw, *, device_compare=False):
    """Call the approved operation on private data. Never forward a wrong result."""
    import torch
    candidate = fn(raw.clone())
    source, actual, same = paired_digests(raw, candidate, device_compare=device_compare)
    finite = bool(torch.isfinite(raw).all().item())
    valid = same and finite
    event = dict(raw=source, output=actual, ok=int(valid), finite=int(finite),
                 shape=list(raw.shape), dtype=str(raw.dtype))
    return (candidate if valid else raw), event


class Extension:
    def ds_install(self, manifest):
        import torch
        if hasattr(self, "_ds"):
            raise RuntimeError("already installed")
        p = self.vllm_config.parallel_config
        if (p.tensor_parallel_size != 1 or p.data_parallel_size != 8 or not p.enable_expert_parallel
                or self.vllm_config.cache_config.enable_prefix_caching):
            raise RuntimeError("requires DP8, TP1, EP enabled, no prefix caching")
        self._ds = Slots(int(p.data_parallel_rank), manifest)
        settings = manifest["host"]["validation"]
        self._ds_hash_workers = settings["hash_workers"]
        self._ds_device_compare = settings["device_compare"]
        self._ds_runner = self.model_runner
        state = self._ds_runner.model_state
        self._ds_original = state.compute_sample_logits
        self._ds_rows = []
        self._ds_hits = self._ds_graph = 0
        self._ds_trace = False

        def post(*args, **kw):
            raw = self._ds_original(*args, **kw)
            if raw is None or raw.numel() == 0:
                return raw
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError("post-logits hook must be outside graph capture")
            self._ds_hits += 1
            fn = self._ds.live[1][SLOT]
            if self._ds_trace:
                result, event = paired(fn, raw, device_compare=self._ds_device_compare)
                self._ds_rows.append(event)
                return result
            return fn(raw.clone())

        state.compute_sample_logits = self._ds_post = post
        mgr = getattr(self._ds_runner, "cudagraph_manager", None)
        self._ds_manager = mgr
        if mgr is not None and hasattr(mgr, "run_fullgraph"):
            old = mgr.run_fullgraph
            def counted(*a, **k):
                out = old(*a, **k)
                self._ds_graph += 1
                return out
            mgr.run_fullgraph = counted
        model = self._ds_runner.get_model()
        params = dict(model.named_parameters())
        self._ds_heads = {k: v for k,v in params.items() if "lm_head" in k.split(".")}
        if not self._ds_heads:
            self._ds_heads = {k: v for k,v in params.items()
                              if k.endswith("embed_tokens.weight") or k.endswith("output_layer.weight")}
        self._ds_signature = weight_signature(model)
        return dict(self.ds_sync(), heads=list(self._ds_heads), runner=type(self._ds_runner).__name__,
                    manager=type(mgr).__name__, **self._ds_signature)

    def ds_sync(self):
        import torch
        torch.npu.synchronize()
        if self._ds_runner.model_state.compute_sample_logits is not self._ds_post:
            raise RuntimeError("lost logit binding")
        if getattr(self._ds_runner, "cudagraph_manager", None) is not self._ds_manager:
            raise RuntimeError("graph manager changed")
        row = self._ds.rpc("inspect", None, None)
        return {k: row[k] for k in ("rank", "version", "worker", "pid", "pending")}

    def ds_resources(self):
        begin = perf_counter()
        row = self.ds_sync()
        synced = perf_counter()
        model = self._ds_runner.get_model()
        signature = weight_signature(model)
        if signature != self._ds_signature or not self._ds_heads:
            raise RuntimeError("missing projection weights or resident pointers changed")
        versions = {}
        for name, value in model.named_parameters():
            try:
                versions[name] = value._version
            except RuntimeError:
                continue  # inference tensors can lack a version counter
        # Resolve live parameters even if a Parameter wrapper has been replaced.
        heads = {name: model.get_parameter(name) for name in self._ds_heads}
        meta = dict(rank=row["rank"], worker=row["worker"], pid=row["pid"], **signature,
                    counters=len(versions), versions=identity(versions))
        checked = perf_counter()
        meta["projection"] = {
            k: parallel_tensor_digest(v, workers=self._ds_hash_workers)
            if self._ds_hash_workers else tensor_digest(v) for k, v in heads.items()}
        meta["timing_ms"] = dict(sync=(synced-begin)*1000, parameters=(checked-synced)*1000,
                                 projection=(perf_counter()-checked)*1000)
        return meta

    def ds_trace(self, enable):
        row = self.ds_sync()
        if self._ds_trace == enable:
            raise RuntimeError("mismatched trace boundary")
        self._ds_trace = enable
        events, self._ds_rows = self._ds_rows, []
        return dict(row, trace=events, calls=self._ds_hits, graphs=self._ds_graph)

    def ds_transition(self, op, tx, base, candidate, fault_rank):
        self.ds_sync()
        try:
            if op == "prepare":
                slots = candidate["slots"]
                if set(slots) != {SLOT} or slots[SLOT]["source"] not in ALLOWED or slots[SLOT]["deps"]:
                    raise ValueError("outside closed post-logits experiment")
            if op == "activate" and self._ds.rank == fault_rank:
                raise RuntimeError("injected partial activation")
            return self._ds.rpc(op, tx, base, candidate)
        except Exception as exc:
            return dict(self._ds.rpc("inspect", tx, base), op=op, error=repr(exc))
