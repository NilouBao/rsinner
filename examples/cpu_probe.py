"""Actual vLLM WorkerWrapper injection with a CPU Transformers worker."""
import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch
import torch
from transformers import Qwen3_5ForConditionalGeneration
from vllm.v1.worker.worker_base import WorkerWrapperBase
from rsinner.probe import experiment
from rsinner import Topology


class Host:
    pass


class CPUWorker(Host):
    def __init__(self, vllm_config):
        self.vllm_config = vllm_config
        self.rank = 0
        self.model_runner = self

    def get_model(self):
        return self

    def compute_logits(self, hidden):
        return self.model.lm_head(hidden)

    def named_parameters(self):
        return self.model.named_parameters()

    @torch.inference_mode()
    def generate(self):
        hidden = self.model.model.language_model(
            input_ids=torch.tensor([[9707, 11, 1879, 374]]), use_cache=False
        ).last_hidden_state[:, -1]
        return self.compute_logits(hidden).argmax(-1).item()


if __name__ == "__main__":
    wrapper = WorkerWrapperBase()
    cfg = SimpleNamespace(
        enable_trace_function_call_for_thread=lambda: None,
        parallel_config=SimpleNamespace(worker_cls="__main__.CPUWorker",
            worker_extension_cls="rsinner.probe.ProbeExtension", tensor_parallel_size=1,
            pipeline_parallel_size=1, data_parallel_size=1, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=False, world_size=1,
            world_size_across_dp=1),
        model_config=SimpleNamespace(enforce_eager=True, supports_multimodal_inputs=False),
        compilation_config=SimpleNamespace())
    wrapper.init_worker([dict(vllm_config=cfg)])
    worker = wrapper.worker
    print("INJECTED", type(worker).__bases__, flush=True)
    worker.model = Qwen3_5ForConditionalGeneration.from_pretrained(
        "/model", dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager").eval()
    def rpc(method, args):
        return [getattr(worker, method)(*args)]
    layout = Topology()
    with patch.object(Topology, "attest", return_value=layout.proof(0, layout.members(0))):
        asyncio.run(experiment(rpc, worker.generate,
            dict(device="cpu", engine="transformers+vllm-wrapper", model="Qwen3.5-4B"),
            f"cpu-{time.time_ns()}.sqlite"))
