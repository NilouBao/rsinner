from lab2.plugin import winner,match_length,code
from rsinner import Slots
from lab2.config import settings
import torch
import inspect
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core_client import AsyncMPClient
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
from vllm.sampling_params import RequestOutputKind
print(inspect.signature(AsyncLLM.pause_generation),inspect.signature(AsyncMPClient.call_utility_all_async))
for dt in [torch.float32,torch.bfloat16]:
    x=torch.randn(6,129280,dtype=dt)
    for m in ['argmax','max','top1','tile128','tile256','tile512']:
        w=winner(x,m)
        assert torch.equal(x.gather(1,w[:,None]).flatten(),x.amax(1))
        if m!='top1':assert torch.equal(w,x.argmax(1))
for n in [1,2,3,4,5]:
    p=torch.arange(n+1)
    for mask in range(1<<n):
        d=torch.tensor([i if (mask>>i)&1 else -1 for i in range(n)])
        expected=next((i+1 for i in range(n) if d[i]!=i),n+1)
        for variant in ['first','range','cached','cumprod']:
            positions=torch.arange(n,dtype=torch.int32) if variant=='cached' else None
            assert match_length(p,d,variant,positions).item()==expected
print('PASS: vocab reductions, verification prefix lengths for 62 draft cases')
