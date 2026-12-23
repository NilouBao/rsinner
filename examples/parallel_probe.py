"""Eight-process CPU integration test for vLLM 0.34 and rsinner.

The engine transport uses pipes. Real vLLM group planning and Gloo collectives
run on CPU, without initializing a vendor backend or loading model weights.
"""
import argparse
import asyncio
from datetime import timedelta
import json
import multiprocessing as mp
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.config.parallel import ParallelConfig
from vllm.distributed import parallel_state as ps

from rsinner import Loop, RecoveryRequired, Topology
from rsinner.bindings import NATIVE
from rsinner.parallel import BatchedReplay, Replay
from rsinner.vllm import VLLMAdapter, WorkerExtension

CASES = [
    ("DP8", Topology(dp=8)),
    ("TP8", Topology(tp=8)),
    ("DP8+EP", Topology(dp=8, ep=True)),
    ("TP4xDP2+EP", Topology(tp=4, dp=2, ep=True)),
    ("TP2xDP4+EP", Topology(tp=2, dp=4, ep=True)),
    ("TP8+DCP4", Topology(tp=8, dcp=4)),
    ("TP4xPCP2", Topology(tp=4, pcp=2)),
    ("TP2xPCP2xDP2+EP", Topology(tp=2, pcp=2, dp=2, ep=True)),
    ("TP4xPP2+EP", Topology(tp=4, pp=2, ep=True)),
    ("TP8+SP", Topology(tp=8, sp=True)),
]


def config(t):
    pc = ParallelConfig(tensor_parallel_size=t.tp, data_parallel_size=t.dp,
                        data_parallel_size_local=t.dp, pipeline_parallel_size=t.pp,
                        prefill_context_parallel_size=t.pcp, decode_context_parallel_size=t.dcp,
                        enable_expert_parallel=t.ep, distributed_executor_backend="mp")
    cfg = NS(parallel_config=pc, engram_config=None, model_config=NS(is_moe=t.ep, enforce_eager=True),
             cache_config=NS(enable_prefix_caching=False),
             compilation_config=NS(pass_config=NS(enable_sp=t.sp)))
    assert Topology.from_config(cfg) == t
    return cfg


def code(expr):
    return "def build(d): return lambda x: " + expr


def calculate(w, target, teams):
    t = Topology.from_config(w.vllm_config)
    i = dist.get_rank()
    dp, pp, pcp, tp = t.coords(i)
    active = dp == target

    def call(site, x):
        w.counts[site] += 1
        return w._rsi_slots.call(site, x)

    def gather(x, group):
        out = [torch.empty_like(x) for _ in range(group.world_size)]
        dist.all_gather(out, x.contiguous(), group=group.pg)
        return torch.cat(out)

    x = torch.arange(128, dtype=torch.float64).view(16, 8)/128 + dp/16
    if t.ep:
        # One routed row from each live origin to every expert, plus padded idle rows.
        g = teams["ep"]
        n = g.world_size
        inputs = (x[:n]+1) if active else torch.zeros_like(x[:n])
        received, returned = torch.empty_like(inputs), torch.empty_like(inputs)
        dist.all_to_all_single(received, inputs, group=g.pg)
        valid = received[:, 0] > 0
        if valid.any():
            received[valid] = call("expert", received[valid]) * (1+g.rank_in_group)
        dist.all_to_all_single(returned, received, group=g.pg)
        reference = (inputs+1)*torch.arange(1, n+1).view(-1, 1) if active else inputs
        expert_err = (returned-reference).abs().max().item()
    else:
        expert_err = 0.
    if not active:
        return expert_err

    if t.pp > 1:
        team = teams["pp"].ranks
        z = x.clone()
        if pp:
            dist.recv(z, src=team[pp-1])
        z = call("stage"+str(pp), z*2)
        if pp < t.pp-1:
            dist.send(z, dst=team[pp+1])
        dist.broadcast(z, src=team[-1], group=teams["pp"].pg)
        ref = x
        for _ in team:
            ref = ref*2+1
    elif t.pcp > 1:
        piece = x.chunk(t.pcp)[pcp]
        g = teams["pcp"]
        k = gather(piece, g)
        v = gather(call("op", piece), g)
        mask = torch.full((16,16), -torch.inf, dtype=x.dtype).triu(1)
        z = gather(torch.softmax(piece@k.T+mask.chunk(t.pcp)[pcp], dim=-1)@v, g)
        ref = torch.softmax(x@x.T+mask, dim=-1)@(x+1)
    elif t.dcp > 1:
        g = teams["dcp"]
        k = x.chunk(t.dcp)[g.rank_in_group]
        logits = x[-1:]@k.T
        peak = logits.max()
        dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=g.pg)
        weights = (logits-peak).exp()
        z = weights@call("op", k)
        denom = weights.sum()
        for v in (z, denom):
            dist.all_reduce(v, group=g.pg)
        z /= denom
        ref = torch.softmax(x[-1:]@x.T, dim=-1)@(x+1)
    elif t.sp:
        norm = torch.nn.functional.layer_norm
        z = gather(call("op", norm(x.chunk(t.tp)[tp], (8,))), teams["tp"])
        ref = norm(x, (8,))+1
    else:
        z = call("op", x.chunk(t.tp, 1)[tp]).sum(dim=1)
        dist.all_reduce(z, group=teams["tp"].pg)
        ref = (x+1).sum(dim=1)
    return max(expert_err, (z-ref).abs().max().item())


def worker(rank, pipe, url, cases, model):
    dist.init_process_group("gloo", rank=rank, world_size=8, init_method=url, timeout=timedelta(seconds=30))
    cache = {}

    def group(ranks, local_rank, backend, *, group_name, **kw):
        for members in ranks:
            key = tuple(members)
            if key not in cache:
                cache[key] = dist.new_group(members, backend="gloo", timeout=timedelta(seconds=30))
        team = next(s for s in ranks if rank in s)
        pg = cache[tuple(team)]
        assert dist.get_process_group_ranks(pg) == team
        teams[group_name] = NS(rank=rank, ranks=team, world_size=len(team), pg=pg,
                               rank_in_group=dist.get_rank(pg))
        return teams[group_name]

    attrs = {k: None for k in ["_TP","_PP","_DP","_PCP","_DCP","_EP","_ETP","_ENGRAM_DP","_EPLB"]}
    for name, t in cases:
        cfg = config(t)
        teams = {}
        world = NS(rank=rank, local_rank=rank, ranks=list(range(8)), world_size=8)
        with patch.multiple(ps, **attrs), patch("vllm.config.get_current_vllm_config", return_value=cfg), \
             patch.object(ps, "get_world_group", return_value=world), \
             patch.object(ps, "init_model_parallel_group", group):
            ps.initialize_model_parallel(t.tp, t.pp, t.pcp, t.dcp, backend="gloo")
            w = WorkerExtension()
            w.rank = rank % (8//t.dp)  # Deliberately repeats across DP replicas.
            w.vllm_config, w.model_runner = cfg, NS(get_model=lambda: model)
            w.counts = {}
            baseline = None
            while True:
                action, *args = pipe.recv()
                if action == "next":
                    break
                if action == "forward":
                    if rank not in args[0]:
                        pipe.send(None)
                        continue
                    with torch.inference_mode():
                        tokens = torch.tensor([[67, 23, 55, 11+rank]])
                        logits = model(input_ids=tokens, use_cache=False).logits
                        if baseline is None:
                            baseline = logits.clone()
                        finite = bool(torch.isfinite(logits).all())
                        value = dict(rank=rank, finite=finite,
                                     ok=finite and torch.equal(logits, baseline),
                                     argmax=int(logits[0, -1].argmax()),
                                     delta=float((logits-baseline).abs().max()) if finite else None)
                        if len(args) == 2:
                            receipt = w.rsi_method_counts()
                            value = dict(rank=rank, worker=receipt["worker"], pid=receipt["pid"],
                                         version=receipt["version"], probe_id=args[1], result=value)
                elif action == "observe":
                    value = dict(w._rsi_slots.rpc("inspect", None, None), counts=w.counts)
                elif action == "run":
                    value = calculate(w, args[0], teams)
                elif action == "reject" and rank == 7:
                    value = dict(w._rsi_slots.rpc("inspect", args[1], args[2]),
                                 op="activate", error="injected")
                else:
                    if action == "rsi_install":
                        w.counts = {k: 0 for k in args[0]["slots"]}
                    value = getattr(w, "rsi_transition" if action=="reject" else action)(*args)
                pipe.send(value)
    dist.destroy_process_group()


class Engine:
    closed = paused = False
    fault = None

    def __init__(self, pipes, t):
        self.pipes, self.layout, self.vllm_config = pipes, t, config(t)
        self.engine_core = self

    def call(self, name, *args):
        for p in self.pipes:
            p.send((name, *args))
        results = []
        for p in self.pipes:
            if not p.poll(60):
                raise TimeoutError(name)
            results.append(p.recv())
        return results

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
        if method=="rsi_transition":
            assert self.paused and self.closed
            if self.fault=="partial" and args[0]=="activate":
                rows = self.call("reject", *args)
                assert sum(r["version"] != args[2] for r in rows) == 7
                return rows
        rows = self.call(method, *args)
        if self.fault=="drop" and method=="rsi_transition" and args[0]=="commit":
            rows.pop()
        return rows

    async def call_utility_all_async(self, rpc, method, timeout, args, kwargs):
        assert rpc == "collective_rpc"
        rows = await self.collective_rpc(method, args)
        return [[r for r in rows if self.layout.coords(r["rank"])[0] == d]
                for d in reversed(range(self.layout.dp))]


async def trial(name, t, pipes):
    engine = Engine(pipes, t)
    adapter = VLLMAdapter(engine, gate=engine)
    local = {"stage"+str(i): i for i in range(t.pp)} if t.pp > 1 else {"op":None}
    shared = {"expert":t.ranks} if t.ep else {}
    sites = list(local)+list(shared)
    manifest = await adapter.install(dict(host={"fixture":name}, slots={
        k:dict(source=code("x+1"), deps=[]) for k in sites}))
    settings = lambda: {"layout": t.digest}

    def probe(dp, version, kind):
        assert engine.closed
        err = max(engine.call("run", dp))
        return {"ok": err < 1e-10, "error": err}

    replay = Replay(t, lambda: engine.call("observe"), probe, local=local, shared=shared)
    state = replay.policy(snapshot=settings, install=lambda s:s==settings(), invalidate=lambda c:True)
    loop = Loop(":memory:", adapter, manifest, state=state)
    base = loop.head
    good = {site:code("1+x") for site in sites}
    await loop.restore(await loop.apply(base, good), base)
    for fault, bad, reason in [(None, {sites[-1]:code("x+2")}, "canary rejected"),
                               ("partial", good, "injected")]:
        engine.fault = fault
        try:
            await loop.apply(base, bad)
        except RuntimeError as err:
            assert reason in str(err)
        else:
            raise AssertionError("unsafe commit")
        assert loop.head == base and loop.history()[-1]["phase"]=="aborted" and not engine.closed
    engine.fault = "drop"
    try:
        await loop.apply(base, good)
    except RecoveryRequired:
        assert engine.closed and engine.paused and loop.head != base
    else:
        raise AssertionError("missing receipt accepted")
    checks = [r["verdict"] for r in loop.history() if r["phase"]=="canary"]
    assert [r["ok"] for r in checks] == [True,True,False,True,True,True]
    assert len({pid for pid, _ in loop.workers.values()}) == 8
    print("RESULT", json.dumps(dict(name=name, layout=t.spec(), digest=t.digest,
          canaries=len(checks), apply=checks[0], restore=checks[1], rejected=checks[2]["errors"],
          partial_restored=True, commit_loss_fenced=engine.closed)), flush=True)
    loop.db.close()
    for p in pipes:
        p.send(("next",))


async def model_trial(pipes, model, width=0):
    """Compare every logit with the native forward on each independent replica."""
    layout = Topology(dp=8)
    engine = Engine(pipes, layout)
    adapter = VLLMAdapter(engine, gate=engine)
    paths = {"attention":"model.layers.0.self_attn", "moe":"model.layers.0.mlp", "lm_head":"lm_head"}
    modules = dict(model.named_modules())
    sites = {k:dict(path=p, method="forward", type=type(modules[p]).__name__) for k,p in paths.items()}
    initial = dict(host=dict(sites=sites, fixture="tiny Qwen3MoE"),
                   slots={s:dict(source=NATIVE, deps=[]) for s in sites})

    def forward(dp):
        rows = [r for r in engine.call("forward", (dp,)) if r is not None]
        assert len(rows) == 1 and rows[0]["rank"] == dp
        return rows[0]

    native = [forward(i) for i in range(8)]
    assert all(v["ok"] for v in native)
    manifest = await adapter.install(initial, methods=True)

    async def resources():
        return {"weights":[[r["rank"], r["nparam"], r["pointers"]] for r in await adapter.method_counters()]}

    async def stable(saved):
        return await resources() == saved

    def probe(dp, version, kind):
        assert engine.closed
        return forward(dp)

    def batch(ranks, version, kind, probe_id):
        assert engine.closed and engine.paused
        return [r for r in engine.call("forward", ranks, probe_id) if r is not None]

    if width:
        replay = BatchedReplay(layout, adapter.replay_counts, batch, sites=sites, width=width)
    else:
        replay = Replay(layout, adapter.replay_counts, probe, local={k:None for k in sites})
    policy = replay.policy(snapshot=resources, install=stable, invalidate=lambda _:engine.closed)
    loop = Loop(":memory:", adapter, manifest, state=policy)
    base = loop.head
    equivalent = ("def build(d):\n"
                  "    def forward(old, record, *a, **kw):\n"
                  "        record(1)\n"
                  "        return old(*a, **kw)\n"
                  "    return forward")
    for site in sites:
        new = await loop.apply(base, {site:equivalent})
        assert all(r["signals"].get(site)==1 for r in await adapter.method_counters())
        await loop.restore(new, base)
        assert all(not r["signals"] for r in await adapter.method_counters())
    try:
        await loop.apply(base, {"lm_head":"def build(d): return lambda old, record, *a, **kw: old(*a, **kw)*2"})
    except RuntimeError as err:
        assert "canary rejected" in str(err)
    else:
        raise AssertionError("incorrect logits accepted")
    checks = [r["verdict"] for r in loop.history() if r["phase"]=="canary"]
    assert [r["ok"] for r in checks] == [True]*6+[False,True]
    changed = [s["result"] for s in checks[-2]["samples"]]
    assert all(not v["ok"] and v["argmax"]==ref["argmax"] for v,ref in zip(changed,native))
    try:
        await loop.apply(base, {"lm_head":"def build(d): return lambda old, record, *a, **kw: old(*a, **kw)*float('nan')"})
    except RuntimeError as err:
        assert "canary rejected" in str(err)
    else:
        raise AssertionError("nonfinite logits accepted")
    checks = [r["verdict"] for r in loop.history() if r["phase"]=="canary"]
    assert [r["ok"] for r in checks[-2:]] == [False, True]
    assert all(not s["result"]["finite"] for s in checks[-2]["samples"])
    assert all(s["result"]["delta"] == 0 for s in checks[-1]["samples"])
    assert loop.head==base and not engine.closed and len({p for p, _ in loop.workers.values()})==8
    print("MODEL", json.dumps(dict(sites=sites, width=width, native=native, changed=changed,
          canaries=checks, restored=loop.head==base)), flush=True)
    loop.db.close()
    for p in pipes:
        p.send(("next",))


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="Local tiny Qwen3Moe checkpoint for DP8 method testing")
    parser.add_argument("--replay-width", type=int, choices=range(1, 9), default=None,
                        help="Batch independent DP model probes (default: serial Replay)")
    args = parser.parse_args()
    if args.replay_width and not args.model:
        parser.error("--replay-width requires --model")
    cases = CASES
    model = None
    if args.model:
        from transformers import Qwen3MoeForCausalLM
        model = Qwen3MoeForCausalLM.from_pretrained(
            args.model, dtype=torch.float32, local_files_only=True, attn_implementation="eager").eval()
        cases = [("DP8", Topology(dp=8))]
    ctx = mp.get_context("fork")
    pipes, children = [], []
    with tempfile.TemporaryDirectory() as work:
        try:
            for rank in range(8):
                here, there = ctx.Pipe()
                p = ctx.Process(target=worker, args=(rank, there, "file://"+work+"/rdzv", cases, model))
                p.start()
                there.close()
                children.append(p)
                pipes.append(here)
            if model is not None:
                asyncio.run(model_trial(pipes, model, args.replay_width or 0))
            else:
                for name, t in cases:
                    asyncio.run(trial(name, t, pipes))
            for child in children:
                child.join(10)
                assert child.exitcode == 0
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
                    child.join()


if __name__ == "__main__":
    main()
