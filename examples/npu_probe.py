"""Offline vLLM-Ascend probe. Run under the node lease only."""
import asyncio
import time
from importlib.metadata import version
from rsinner.probe import experiment
from rsinner.topology import engine_topology


def main():
    from vllm import LLM, SamplingParams
    llm = LLM(model="/model", enforce_eager=True, tensor_parallel_size=1,
              max_model_len=512, max_num_seqs=1, gpu_memory_utilization=0.35,
              enable_prefix_caching=False, language_model_only=True,
              worker_extension_cls="rsinner.probe.ProbeExtension")
    params = SamplingParams(temperature=0, max_tokens=1)
    def generate():
        result = llm.generate(["The capital of France is"], params, use_tqdm=False)
        return result[0].outputs[0].token_ids[0]
    def rpc(method, args):
        return llm.collective_rpc(method, args=args, timeout=60)
    asyncio.run(experiment(rpc, generate, dict(device="npu", engine=version("vllm"),
        ascend=version("vllm-ascend"), model="Qwen3.5-4B"), f"npu-{time.time_ns()}.sqlite",
        topology=engine_topology(llm)))


if __name__ == "__main__":
    main()
