import os
from pathlib import Path

def settings(dp=8,drafts=5,chunk=4096,eager=False):
    tp=8//dp
    return dict(model='/model', tensor_parallel_size=tp, data_parallel_size=dp,
        data_parallel_size_local=dp, enable_expert_parallel=True,
        gpu_memory_utilization=0.90, max_num_seqs=1, max_model_len=18432,
        max_num_batched_tokens=chunk, block_size=128, quantization='deepseek_v4_fp8',
        tokenizer_mode='deepseek_v41',trust_remote_code=True,
        engram_config=dict(cpu_offload=True, dp_shared_memory=True),
        enforce_eager=eager, enable_prefix_caching=False, enable_chunked_prefill=True,
        compilation_config={} if eager else dict(cudagraph_mode='FULL_DECODE_ONLY'),
        speculative_config=dict(method='dspark',num_speculative_tokens=drafts) if drafts else None,
        additional_config=dict(multistream_overlap_shared_expert=True,combine_quant_mode=4),
        seed=42,disable_log_stats=True,worker_extension_cls='lab2.plugin.Extension')
if __name__=='__main__':
    from vllm.engine.arg_utils import AsyncEngineArgs
    import inspect
    print(set(settings())-set(inspect.signature(AsyncEngineArgs).parameters))
    print(type(AsyncEngineArgs(**settings())))
