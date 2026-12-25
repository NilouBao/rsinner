"""Run in the patched image on CPU. Uses real vLLM WorkerWrapper, no EngineCore."""
import asyncio
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
from vllm.config import CUDAGraphMode
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.worker.worker_base import WorkerWrapperBase
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.platform import NPUPlatform


def parse_switch():
    # CLI defaults normally auto-detect an accelerator. No devices are mounted.
    with patch.object(current_platform, "device_type", "cpu"):
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    argv = parser.parse_args(["--additional-config", '{"enable_rsinner":true}',
                              "--enforce-eager", "--no-enable-prefix-caching"])
    settings = argv.additional_config
    assert settings == {"enable_rsinner": True}
    for opts in ({}, {"enable_rsinner": False}, settings):
        ascend = AscendConfig(sparse_kv_offload_config=None, multistream_engram_overlap=False, **opts)
        assert ascend.enable_rsinner is opts.get("enable_rsinner", False)
        if not ascend.enable_rsinner:
            NPUPlatform._configure_rsinner(NS(additional_config=opts))
            assert "rsinner" not in sys.modules
    for invalid in ("true", "false", 1, None):
        try:
            AscendConfig(sparse_kv_offload_config=None, multistream_engram_overlap=False,
                         enable_rsinner=invalid)
        except ValueError as exc:
            assert "enable_rsinner" in str(exc)
        else:
            raise AssertionError("non-boolean switch accepted")
    print("PASS CLI and AscendConfig; default and false did not import rsinner")
    return settings


class Host:
    pass


class Worker(Host):
    def __init__(self, vllm_config):
        self.vllm_config = vllm_config
        self.rank = 0
        self.model_runner = self

    def get_model(self):
        return self.model


def config(settings, graph=False):
    cfg = NS(
        additional_config=settings,
        enable_trace_function_call_for_thread=lambda: None,
        parallel_config=NS(worker_cls="__main__.Worker", worker_extension_cls="",
                           tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
                           prefill_context_parallel_size=1, decode_context_parallel_size=1,
                           enable_expert_parallel=False, world_size=1, world_size_across_dp=1),
        cache_config=NS(enable_prefix_caching=False), scheduler_config=NS(async_scheduling=False),
        model_config=NS(enforce_eager=not graph, supports_multimodal_inputs=False),
        compilation_config=NS(cudagraph_capture_sizes=[1, 2],
                              cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY if graph else CUDAGraphMode.NONE))
    # Exercise the new platform hook with a finalized synthetic config, without device initialization.
    NPUPlatform._configure_rsinner(cfg)
    return cfg


class Engine:
    """Exclusive in-process transport, with independent admission and pause checks."""
    closed = paused = False

    def __init__(self, cfg):
        self.vllm_config = cfg
        wrapper = WorkerWrapperBase()
        wrapper.init_worker([dict(vllm_config=cfg)])
        self.worker = wrapper.worker

    async def close_and_drain(self):
        self.closed = True

    async def pause_generation(self, mode):
        assert self.closed and mode == "wait"
        self.paused = True

    async def assert_idle_and_synchronize(self):
        assert self.paused

    async def resume_generation(self):
        self.paused = False

    async def open(self):
        assert not self.paused
        self.closed = False

    async def collective_rpc(self, method, args):
        assert self.paused and self.closed
        return [getattr(self.worker, method)(*args)]


async def run(settings):
    from rsinner.ascend import EAGER, GRAPH, open_eager
    from rsinner.bindings import NATIVE
    assert not hasattr(Engine(config({})).worker, "rsi_transition")
    cfg = config(settings)
    assert cfg.parallel_config.worker_extension_cls == EAGER
    engine = Engine(cfg)
    worker = engine.worker
    disabled = Engine(config({"enable_rsinner": False}))
    try:
        disabled.worker.rsi_topology()
    except RuntimeError as err:
        assert "disabled" in str(err)
    else:
        raise AssertionError("disabled instance accepted a leaked method")
    graph = Engine(config(settings, graph=True))
    assert graph.vllm_config.parallel_config.worker_extension_cls == GRAPH
    assert callable(graph.worker.rsi_graph)
    print("PASS off -> eager -> off; decode extension registered (no graph capture)")

    torch.manual_seed(42)
    model_config = Qwen3MoeConfig(vocab_size=1024, hidden_size=512, intermediate_size=1024,
        moe_intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=128, num_experts=8, num_experts_per_tok=2,
        max_position_embeddings=2048, decoder_sparse_step=1, tie_word_embeddings=False,
        bos_token_id=1, eos_token_id=2, pad_token_id=0)
    model_config._attn_implementation = "eager"
    worker.model = Qwen3MoeForCausalLM(model_config).eval()
    modules = dict(worker.model.named_modules())
    paths = dict(attention="model.layers.0.self_attn", moe="model.layers.0.mlp", lm_head="lm_head")
    sites = {k: dict(path=p, method="forward", type=type(modules[p]).__name__) for k, p in paths.items()}
    manifest = {"host": {"sites": sites, "model": "synthetic-Qwen3MoE", "device": "cpu"},
                "slots": {k: {"source": NATIVE, "deps": []} for k in sites}}

    @torch.inference_mode()
    def logits():
        return worker.model(input_ids=torch.tensor([[67, 23, 55, 11]]), use_cache=False).logits

    baseline = logits().clone()

    def probe(dp, version, kind):
        assert dp == 0 and engine.closed and engine.paused
        output = logits()
        return dict(ok=bool(torch.isfinite(output).all()) and torch.equal(baseline, output),
                    argmax=int(output[0, -1].argmax()))

    def resources():
        row = worker.rsi_method_snapshot()
        return {key: row[key] for key in ("pid", "nparam", "pointers")}

    loop = await open_eager(engine, ":memory:", manifest, gate=engine, probe=probe,
                            snapshot=resources, install=lambda saved: saved == resources(),
                            invalidate=lambda _: engine.closed and engine.paused)
    try:
        base = loop.head
        equivalent = ("def build(d):\n"
                      "    def forward(orig, record, *a, **kw):\n"
                      "        record(1)\n"
                      "        return orig(*a, **kw)\n"
                      "    return forward")
        for site in sites:
            candidate = await loop.apply(base, {site: equivalent})
            assert worker.rsi_method_snapshot()["signals"] == {site: 1}
            await loop.restore(candidate, base)
            assert not worker.rsi_method_snapshot()["signals"]
            print("PASS", site, candidate[:12], "->", loop.head[:12])

        for factor in ("2", "float('nan')"):
            bad = "def build(d): return lambda old, record, *a, **kw: old(*a, **kw) * " + factor
            try:
                await loop.apply(base, {"lm_head": bad})
            except RuntimeError as err:
                assert "canary rejected" in str(err)
            else:
                raise AssertionError("fault accepted")
            assert loop.history()[-1]["phase"] == "aborted"
            assert loop.head == base and torch.equal(logits(), baseline)
            assert not engine.closed and not engine.paused
            print("PASS rejected", factor, "restored all logits")
        assert not loop.db.execute("SELECT tx FROM pending").fetchone()
        print("PASS", len(loop.history()), "events, zero pending")
    finally:
        loop.db.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parsed = parse_switch()
    from rsinner import Topology
    t = Topology()
    with patch.object(Topology, "attest", return_value=t.proof(0, t.members(0))):
        asyncio.run(run(parsed))
