"""Run with --cpu inside the derived image, or --model on a single reserved NPU."""
import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from rsinner import RecoveryRequired, Topology
from rsinner.admission import Rejected
from rsinner.ascend_session import Session


def cpu_fixture():
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from ascend_switch_cpu import Engine, config

    class Model(Qwen3MoeForCausalLM):
        def compute_logits(self, hidden):
            return self.lm_head(hidden)

    class OfflineLLM:
        def __init__(self):
            cfg = config({"enable_rsinner": True})
            cfg.parallel_config.worker_cls = "ascend_switch_cpu.Worker"
            self.worker = Engine(cfg).worker
            mc = Qwen3MoeConfig(vocab_size=1024, hidden_size=512, intermediate_size=1024,
                moe_intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, head_dim=128, num_experts=8, num_experts_per_tok=2,
                max_position_embeddings=2048, decoder_sparse_step=1, tie_word_embeddings=False,
                bos_token_id=1, eos_token_id=2, pad_token_id=0)
            mc._attn_implementation = "eager"
            torch.manual_seed(42)
            self.worker.model = Model(mc).eval()
            cfg.model_config.model = "random-Qwen3MoE"
            cfg.model_config.dtype = "float32"
            cfg.model_config.hf_text_config = mc
            self.llm_engine = NS(vllm_config=cfg, has_unfinished_requests=lambda: False)

        def collective_rpc(self, method, args, timeout):
            return [getattr(self.worker, method)(*args)]

        def reset_prefix_cache(self):
            return True  # fixture always calls the transformer with use_cache=False

        @torch.inference_mode()
        def generate(self, prompts, params, use_tqdm):
            ids = list(prompts[0]["prompt_token_ids"])
            model = self.worker.model
            out = []
            for _ in range(params.max_tokens):
                hidden = model.model(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state
                logits = model.compute_logits(hidden[:, -1])
                token = int(logits[0].argmax())
                ids.append(token)
                out.append(token)
            return [NS(outputs=[NS(token_ids=out)])]

    return OfflineLLM()


async def run(llm, path):
    s = await Session.attach(llm, path, sites=("attention", "ffn", "lm_head"),
                             prompts=[[67, 23, 55, 11], [11, 55, 23, 67]])
    try:
        base = s.head
        print("BOUND", json.dumps(s.sites), flush=True)
        for site in s.sites:
            code = ("def build(deps):\n"
                    "    def forward(orig, record, *args, **kw):\n"
                    "        record(1)\n"
                    "        return orig(*args, **kw)\n"
                    "    return forward")
            patchset = {site: code}
            plan = s.preview(base, patchset)
            new = await s.apply(base, patchset)
            assert plan["target"] == new and plan["affected"] == [site]
            assert llm.collective_rpc("rsi_method_snapshot", args=(), timeout=60)[0]["signals"][site] == 1
            assert await s.rollback(new) == base
            print("ROUND", site, new[:12], base[:12], flush=True)

        try:
            await s.apply(base, {"lm_head": "import os\ndef build(d): return lambda: 1"})
        except Rejected:
            print("STATIC_REJECT", flush=True)
        else:
            raise AssertionError("import accepted")
        for multiplier in ("2", "float('nan')"):
            source = "def build(d): return lambda orig, record, *a, **kw: orig(*a, **kw) * " + multiplier
            try:
                await s.apply(base, {"lm_head": source})
            except RecoveryRequired:
                raise
            except RuntimeError as err:
                assert "canary rejected" in str(err)
            else:
                raise AssertionError("non-equivalent update accepted")
            checks = [r for r in s.history() if r["phase"] == "canary"]
            rejected = checks[-2]["verdict"]["samples"][0]["result"]
            assert not rejected["ok"] and checks[-1]["verdict"]["ok"]
            assert rejected["finite"] == (multiplier == "2")
            if multiplier == "2":
                assert rejected["tokens_match"]
            assert s.history()[-1]["phase"] == "aborted"
            print("ABORT", multiplier, json.dumps(rejected), flush=True)
        assert s.head == base and not s.status()["pending"] and not s.status()["fenced"]
        print("PASS", len(s.history()), "events", "end", s.head, flush=True)
    finally:
        s.close()


async def drift_test():
    """Only alter the disposable CPU model, after completing the normal run."""
    import torch
    llm = cpu_fixture()
    session = await Session.attach(llm, ":memory:", prompts=[[67, 23, 55, 11]])
    try:
        weight = next(llm.worker.model.parameters())
        assert weight.device.type == "cpu"
        address = weight.data_ptr()
        with torch.no_grad():
            weight.view(-1)[0].add_(1)
        assert weight.data_ptr() == address
        try:
            await session.apply(session.head, {"lm_head": "def build(d): return lambda f,r,x: f(x)"})
        except RecoveryRequired:
            state = session.status()
            assert state["head"] == state["base"] and state["pending"] and state["fenced"]
            assert not any(e["phase"] == "prepare" for e in session.history())
            print("FENCED changed CPU weight at the same address before prepare", flush=True)
        else:
            raise AssertionError("weight drift accepted")
    finally:
        session.close()


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True, type=Path)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--cpu", action="store_true")
    target.add_argument("--model")
    args = p.parse_args()
    if args.db.exists():
        p.error("use a new database")
    if args.cpu:
        topo = Topology()
        with patch.object(Topology, "attest", return_value=topo.proof(0, topo.members(0))):
            asyncio.run(run(cpu_fixture(), args.db))
            asyncio.run(drift_test())
        return
    from vllm import LLM
    llm = LLM(model=args.model, skip_tokenizer_init=True, enforce_eager=True,
              enable_prefix_caching=False, async_scheduling=False, max_model_len=512,
              max_num_seqs=1, max_num_batched_tokens=512, gpu_memory_utilization=0.35,
              language_model_only=True, additional_config={"enable_rsinner": True})
    try:
        asyncio.run(run(llm, args.db))
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
