"""Memory-only fallback for the host's missing DCMI data, inside our lease."""
import torch, torch_npu

if torch.npu.device_count()!=8:
    raise RuntimeError("8 devices required")
for i in range(8):
    with torch.npu.device(i):
        free,total=torch.npu.mem_get_info(i)
        print(i,free,total,flush=True)
        if free/total<0.975:
            raise RuntimeError(f"NPU {i} has existing allocations")
