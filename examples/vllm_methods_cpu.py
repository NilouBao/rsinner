"""vLLM WorkerWrapper injection + Transformers CPU forward. No EngineCore or NPU."""
import argparse
import asyncio
from types import SimpleNamespace
from unittest.mock import patch
import torch
from transformers import Qwen3MoeForCausalLM
from vllm.v1.worker.worker_base import WorkerWrapperBase
from rsinner import Loop, Topology
from rsinner.bindings import NATIVE


class Host:
    pass


class Worker(Host):
    def __init__(self, vllm_config):
        self.vllm_config = vllm_config
        self.rank = 0
        self.model_runner = self

    def get_model(self):
        return self.model


class Link:
    ranks = {0}
    topology = Topology()

    def __init__(self, worker):
        self.worker = worker

    async def pause(self):
        pass  # exclusive synchronous CPU calls, use_cache=False

    async def resume(self):
        pass

    async def broadcast(self, *args):
        return [self.worker.rsi_transition(*args)]


MARKER = """def build(deps):
    def forward(orig, record, *args, **kwargs):
        out = orig(*args, **kwargs)
        x = out[0] if isinstance(out, tuple) else out
        record(float(x.abs().max().item()))
        y = x.new_zeros(x.shape)
        if isinstance(out, tuple):
            return (y, *out[1:])
        return y
    return forward
"""


async def main(path):
    wrapper = WorkerWrapperBase()
    cfg = SimpleNamespace(
        enable_trace_function_call_for_thread=lambda: None,
        parallel_config=SimpleNamespace(worker_cls="__main__.Worker",
            worker_extension_cls="rsinner.vllm.WorkerExtension", tensor_parallel_size=1,
            pipeline_parallel_size=1, data_parallel_size=1, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=False, world_size=1,
            world_size_across_dp=1),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        model_config=SimpleNamespace(enforce_eager=True, supports_multimodal_inputs=False),
        compilation_config=SimpleNamespace())
    wrapper.init_worker([dict(vllm_config=cfg)])
    worker = wrapper.worker
    worker.model = Qwen3MoeForCausalLM.from_pretrained(
        path, dtype=torch.float32, local_files_only=True, attn_implementation="eager").eval()
    modules = dict(worker.model.named_modules())
    paths = dict(attention="model.layers.0.self_attn", moe="model.layers.0.mlp", lm_head="lm_head")
    sites = {k: dict(path=p, method="forward", type=type(modules[p]).__name__)
             for k, p in paths.items()}
    manifest = {"host": {"sites": sites, "model": "synthetic-Qwen3Moe", "device": "cpu"},
                "slots": {k: {"source": NATIVE, "deps": []} for k in sites}}
    manifest = Link.topology.bind(manifest)
    baseline = worker.rsi_install_methods(manifest)
    loop = Loop(":memory:", Link(worker), manifest)
    base = loop.head

    @torch.inference_mode()
    def probe(name):
        logits = worker.model(input_ids=torch.tensor([[67, 23, 55, 11]]), use_cache=False).logits
        row = worker.rsi_method_snapshot()
        if row["version"] != loop.head or any(
                row[k] != baseline[k] for k in ("pid", "nparam", "pointers")):
            raise RuntimeError("resident identity changed")
        print(name, logits[0, -1].argmax().item(), row["pid"], row["calls"], row["signals"], flush=True)
        return logits, row

    try:
        native, _ = probe("native")
        for key in sites:
            await loop.apply(base, {key: MARKER})
            changed, row = probe("patch-"+key)
            if torch.equal(native, changed) or row["signals"].get(key, 0) <= 0:
                raise RuntimeError("intervention absent")
            await loop.restore(loop.head, base)
            restored, row = probe("restore-"+key)
            if not torch.equal(native, restored) or row["signals"] or loop.head != base:
                raise RuntimeError("rollback failed")
        print("PASS", flush=True)
    finally:
        loop.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/lab/tiny")
    # This fixture has no EngineCore or vLLM distributed process groups.
    layout = Link.topology
    with patch.object(Topology, "attest", return_value=layout.proof(0, layout.members(0))):
        asyncio.run(main(parser.parse_args().model))
