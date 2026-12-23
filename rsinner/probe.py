"""Single-rank, eager-only diagnostic. The forced token is not an optimization."""
import hashlib
import os
import time
from .vllm import WorkerExtension
from .control import Loop
from .topology import Topology

BASE = "def build(deps): return lambda logits: logits"
FORCE = """def build(deps):
    def probe(logits):
        out = logits.clone()
        out[..., 42] = 10000.0
        return out
    return probe
"""


class ProbeExtension(WorkerExtension):
    def rsi_sync(self):
        if self._rsi_slots.live[0]["host"]["device"] == "npu":
            import torch
            torch.npu.synchronize()
        return True

    def rsi_bind(self, manifest):
        model = self.model_runner.get_model()
        original = model.compute_logits
        self.rsi_install(manifest)
        self._rsi_hits = 0

        def compute(*args, **kwargs):
            logits = original(*args, **kwargs)
            self._rsi_hits += 1
            return self._rsi_slots.call("post_logits", logits)

        model.compute_logits = compute
        return self.rsi_probe()

    def rsi_probe(self):
        model = self.model_runner.get_model()
        ptrs = [(k, p.data_ptr()) for k,p in model.named_parameters()]
        assert ptrs
        return dict(pid=os.getpid(), hits=self._rsi_hits, tensors=len(ptrs),
                    pointers=hashlib.sha256(repr(ptrs).encode()).hexdigest(),
                    version=self._rsi_slots.rpc("inspect", None, None)["version"])


class Offline:
    """Exclusive single caller. generate() must finish before the next RPC."""
    ranks = {0}

    def __init__(self, rpc, topology):
        self.rpc = rpc
        self.topology = topology

    async def pause(self):
        self.rpc("rsi_sync", ())

    async def resume(self):
        pass

    async def broadcast(self, *args):
        return self.rpc("rsi_transition", args)


async def experiment(rpc, generate, host, path, *, topology=Topology()):
    if topology.size != 1:
        raise ValueError("single rank diagnostic only")
    initial = topology.bind({"host": host, "slots": {"post_logits": {"deps": [], "source": BASE}}})
    loop = Loop(path, Offline(rpc, topology), initial)
    base = loop.head
    before, = rpc("rsi_bind", (initial,))
    results = []
    try:
        for stage in ("baseline", "candidate", "restored"):
            start = time.perf_counter()
            if stage == "candidate":
                await loop.apply(base, {"post_logits": FORCE})
            if stage == "restored":
                await loop.restore(loop.head, base)
            ms = (time.perf_counter()-start)*1000
            token = int(generate())
            row, = rpc("rsi_probe", ())
            assert row["version"] == loop.head and row["hits"] > before["hits"]
            assert all(before[k] == row[k] for k in ("pid", "pointers", "tensors"))
            row.update(stage=stage, token=token, update_ms=round(ms, 3))
            loop.record(loop.head, probe=row)
            results.append(row)
            print(row, flush=True)
            before = row
        a,b,c = results
        assert a["token"] == c["token"] != b["token"] == 42
        assert a["version"] == c["version"] == base != b["version"]
        print("PASS", host, flush=True)
    finally:
        loop.db.close()
