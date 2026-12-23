"""Offline, fixed BS=1 greedy experiment. The graph and loaded model are host-owned."""
import hashlib
import os
import time
from rsinner import Slots
from rsinner.vllm import worker_identity
from rsinner.topology import Topology


def code(method):
    return "def build(deps):\n    return lambda ctx, *args, **kw: ctx.dispatch("+repr(method)+", *args, **kw)"


def winner(logits, method):
    import torch
    if method == 'max':
        return logits.max(dim=-1).indices
    if method == 'top1':
        return logits.topk(1, dim=-1).indices.flatten()
    if method.startswith('tile'):
        w = int(method[4:])
        if logits.shape[-1] % w:
            logits = torch.nn.functional.pad(logits,(0, -logits.shape[-1] % w), value=-float('inf'))
        v, ids = logits.reshape(logits.shape[0], -1, w).max(-1)
        tile = v.argmax(-1, keepdim=True)
        return (tile*w + ids.gather(1, tile)).flatten()
    return logits.argmax(-1)


def match_length(prediction, draft, variant, positions=None):
    """Return one plus the matching prefix length as a device tensor."""
    import torch
    n = draft.numel()
    match = prediction[:n] == draft
    if variant == 'first':
        fail = (~match).int()
        return torch.where(fail.any(), fail.argmax(0), n).reshape(1).int() + 1
    if variant in ('range','cached'):
        indices = positions if positions is not None else torch.arange(n, device=draft.device, dtype=torch.int32)
        return torch.where(match, n, indices).amin().reshape(1).int() + 1
    return (match.int().cumprod(0, dtype=torch.int32).sum(dtype=torch.int32)+1).reshape(1)


class Context:
    def __init__(self, runner):
        self.runner = runner
        self.original = runner.sample
        self.hits = self.fast = self.cpu_ns = self.drafts = 0
        self.events = []
        self.profile = False
        self.shadow = False
        self.checks = self.failures = 0
        self.match_positions = {}

    def dispatch(self, method, hidden_states, input_batch, grammar_output=None):
        import torch
        x, b = hidden_states, input_batch
        self.hits += 1
        self.drafts += int(b.num_draft_tokens)
        start = time.perf_counter_ns()
        measure = self.profile and len(self.events)<800
        if measure:
            a = torch.npu.Event(enable_timing=True)
            z = torch.npu.Event(enable_timing=True)
            a.record()
        if (method == 'stock' or grammar_output is not None or b.num_reqs != 1
                or getattr(self.runner, 'batch_sharder', None) is not None
                or b.logits_indices.numel() != b.num_draft_tokens+1
                or getattr(self.runner,'_lmhead_pad_size',None) is not None):
            result = self.original(x, b, grammar_output)
        else:
            result = self.specialize(method, x, b)
            if self.shadow:
                # Extra reference work is isolated from timing runs.
                ref = self.original(x,b,grammar_output)
                n = int(ref[1][0].item())
                same = (torch.equal(ref[1],result[1]) and torch.equal(ref[2],result[2])
                        and torch.equal(ref[0].sampled_token_ids.flatten()[:n],
                                        result[0].sampled_token_ids.flatten()[:n]))
                self.checks += 1
                self.failures += int(not same)
                result = ref
        if measure:
            z.record()
            self.events.append((a,z))
        self.cpu_ns += time.perf_counter_ns()-start
        return result

    def specialize(self, method, x, b):
        import torch
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        runner = self.runner
        n = b.num_draft_tokens
        # The harness only admits greedy requests with no penalties or logprobs.
        if n and n != runner.rejection_sampler.num_speculative_steps:
            return self.original(x,b,None)
        mode, gather, reduction, prefix = method.split('/')
        if mode == 'verify' and not n:
            return self.original(x,b,None)
        if mode == 'prefill' and n:
            return self.original(x,b,None)
        self.fast += 1
        idx = b.logits_indices
        if gather == 'select':
            h = torch.index_select(x, 0, idx)
        elif gather == 'view' and x.shape[0] == idx.numel() and n:
            # One request, one row per token including every draft, no padding.
            h = x
        else:
            h = x[idx]
        logits = runner.model_state.compute_sample_logits(h)
        if mode == 'gather':
            out = runner.rejection_sampler(logits,b,runner.speculator.draft_logits) if n else runner.sampler(logits,b)
            return out,out.num_sampled,out.num_rejected
        pred = winner(logits, reduction).long()
        if n:
            from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
            drafts,_ = gather_draft_sampled(b.input_ids,b.positions,idx,b.expanded_idx_mapping,
                    b.expanded_local_pos,runner.sampler.req_states.prefill_len.gpu)
            positions = None
            if prefix=='cached':
                key = (n, drafts.device)
                if key not in self.match_positions:
                    self.match_positions[key] = torch.arange(n, device=drafts.device, dtype=torch.int32)
                positions = self.match_positions[key]
            count = match_length(pred,drafts[1:],prefix,positions)
        else:
            count = b.seq_lens.new_ones(1)
        count, rejected = get_num_sampled_and_rejected(count,b.seq_lens,b.cu_num_logits,
                b.idx_mapping,runner.sampler.req_states.prefill_len.gpu)
        return SamplerOutput(sampled_token_ids=pred.reshape(1,-1), logprobs_tensors=None,
                num_nans=None,num_sampled=count,num_rejected=rejected),count,rejected


class Extension:
    def init_worker_extension(self):
        # Version-pinned adapter for the 9-group TP8 shard on the official checkpoint.
        # Also align each of gate/up to 320 and zero-extend the matching down projection.
        if self.vllm_config.parallel_config.tensor_parallel_size != 8:
            return
        import torch
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
            AscendW8A8MXFP8DSDynamicLinearMethod as Scheme)
        original = Scheme.process_weights_after_loading
        def pack(scheme, layer):
            s=layer.weight_scale.data
            if (s.ndim==2 and s.shape[-1]==9 and scheme.block_size==scheme.group_size==32
                    and layer.weight.shape[1]==288):
                if not getattr(scheme,'_r2_logged',False):
                    print("RSI scale pair tail",layer.prefix,s.shape,s.dtype,flush=True)
                    scheme._r2_logged=True
                if s.element_size()==1:
                    padded=torch.nn.functional.pad(s.view(torch.uint8),(0,1),value=0).view(s.dtype)
                else:
                    padded=torch.nn.functional.pad(s,(0,1),value=0)
                layer.weight_scale.data=padded
                w=layer.weight.data
                layer.weight.data=torch.nn.functional.pad(w.view(torch.uint8),(0,32),value=0).view(w.dtype)
                layer.mxfp8_tp_padding=(0,32)
            return original(scheme,layer)
        Scheme.process_weights_after_loading=pack
        from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts
        from dataclasses import replace
        old_fused=AscendSharedExperts._run_a8_mxfp_mlp
        def finish(mod,submitted_gate_up,milestones):
            output=submitted_gate_up.gate_up
            if output.shape[-1]==576 and getattr(mod.layer.down_proj,'mxfp8_tp_padding',None)==(0,32):
                shape=output.shape
                output=torch.nn.functional.pad(output.reshape(*shape[:-1],2,288),(0,32)).reshape(*shape[:-1],640)
                submitted_gate_up=replace(submitted_gate_up,gate_up=output)
            return old_fused(mod,submitted_gate_up,milestones)
        AscendSharedExperts._run_a8_mxfp_mlp=finish

    def r2_topology(self):
        return Topology.from_config(self.vllm_config).attest(self.vllm_config)

    def r2_install(self, manifest):
        if hasattr(self, "_r2"):
            raise RuntimeError("sampling plugin already installed")
        rank, attest = worker_identity(self, manifest)
        self._r2 = Slots(rank, manifest, attest=attest)
        self._ctx2 = Context(self.model_runner)
        def delegate(*args, **kw):
            return self._r2.call('sample',self._ctx2,*args,**kw)
        self.model_runner.sample = delegate
        return self.r2_inspect()

    def r2_transition(self,*args):
        return self._r2.rpc(*args)

    def r2_counts(self):
        import torch
        torch.npu.synchronize()
        return dict(self._r2.rpc("inspect", None, None),
                    counts={"sample":self._ctx2.hits, "fast":self._ctx2.fast})

    def r2_inspect(self, profile=False, shadow=False):
        import torch
        torch.npu.synchronize()
        c=self._ctx2
        times=[a.elapsed_time(b) for a,b in c.events]
        span=c.events[0][0].elapsed_time(c.events[-1][1]) if times else 0
        c.profile = profile
        c.shadow = shadow
        c.events.clear()
        m=self.model_runner.get_model()
        pointers=[(k,v.data_ptr()) for k,v in m.named_parameters() if v.device.type!='meta']
        receipt = self._r2.rpc("inspect", None, None)
        return dict(receipt, ptr=hashlib.sha256(repr(pointers).encode()).hexdigest(),
                    nparam=len(pointers),hits=c.hits, fast=c.fast, drafts=c.drafts, cpu_ns=c.cpu_ns,
                    checks=c.checks,failures=c.failures,
                    profile_ms=sum(times), events=len(times), span_ms=span, runner=type(self.model_runner).__name__,
                    counts={"sample":c.hits, "fast":c.fast})
