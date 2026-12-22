"""Private admission gate. Only the controller can submit requests to this offline engine."""
import asyncio
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from rsinner import Loop, SafetyPolicy, Rejected, RecoveryRequired, identity
from rsinner.validation import replay_ranks
from examples.dsv41_worker import SLOT, BASE, GOOD, BAD, NONFINITE


def emit(event, **details):
    print("DS7", json.dumps(dict(event=event, ts=time.time(), **details), sort_keys=True), flush=True)


def validation_settings(env):
    concurrency = int(env.get("DS_REPLAY_CONCURRENCY", "1"))
    workers = int(env.get("DS_HASH_WORKERS", "0"))
    compare = env.get("DS_DEVICE_COMPARE", "0")
    if concurrency not in (1, 2, 4, 8) or not 0 <= workers <= 8 or compare not in ("0", "1"):
        raise ValueError("expected replay 1/2/4/8, hash workers 0..8, device compare 0/1")
    return dict(concurrency=concurrency, hash_workers=workers, device_compare=compare == "1",
                digest="rsinner-blocks-v1" if workers else "sha256", raw_proof=True)


class Control:
    ranks = set(range(8))

    def __init__(self, engine, settings):
        self.engine = engine
        self.settings = settings
        self.closed = False
        self.failure = None
        self.seq = 0
        self.prompts = [[67, 23, 55, 11, 17, 26, 44, 31] for _ in range(8)]
        self.times = {}

    async def rpc(self, op, *args):
        t = time.perf_counter()
        try:
            groups = await self.engine.engine_core.call_utility_all_async("collective_rpc", op, 100, args, {})
            rows = sorted([row for group in groups for row in group], key=lambda r:r["rank"])
            if [r["rank"] for r in rows] != list(range(8)):
                raise RuntimeError("partial rank set")
        except Exception as exc:
            self.closed = True
            raise ConnectionError(f"unconfirmed {op}") from exc
        self.times[op] = self.times.get(op, 0.) + (time.perf_counter()-t)*1000
        return rows

    async def pause(self):
        if self.closed:
            raise ConnectionError("already fenced")
        self.closed = True
        await self.engine.pause_generation(mode="wait", clear_cache=False)

    async def resume(self):
        await self.engine.resume_generation()
        self.closed = False

    async def broadcast(self, op, tx, base, candidate):
        if not self.closed:
            raise ConnectionError("missing exclusive gate")
        fault = self.failure if op == "activate" else None
        if op in ("activate", "abort"):
            self.failure = None
        return await self.rpc("ds_transition", op, tx, base, candidate, fault)

    async def snapshot(self):
        rows = await self.rpc("ds_resources")
        # Durations are telemetry, never part of the immutable resource proof.
        parts = [row.pop("timing_ms") for row in rows]
        for name in ("sync", "parameters", "projection"):
            key = "resource_" + name
            self.times[key] = self.times.get(key, 0.) + max(p[name] for p in parts)
        return {"ranks": rows}

    async def reset(self, changed):
        # No shared prefixes, no streams in flight. All requests finish before the next RPC.
        rows = await self.rpc("ds_sync")
        return self.closed and len({(r["version"],r["pending"]) for r in rows}) == 1

    async def one(self, rank, length=4):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        self.seq += 1
        params = SamplingParams(temperature=0.0, max_tokens=length, ignore_eos=True, detokenize=False,
                                output_kind=RequestOutputKind.DELTA)
        ids = []
        async for res in self.engine.generate({"prompt_token_ids": self.prompts[rank]}, params,
                                              f"rsi-{self.seq}", data_parallel_rank=rank):
            ids.extend(res.outputs[0].token_ids)
        if len(ids) != length:
            raise RuntimeError("short generation")
        return ids

    async def replay(self, key):
        if not self.closed:
            raise ConnectionError("replay outside gate")
        start = time.perf_counter()
        before = await self.rpc("ds_trace", True)
        try:
            await self.engine.resume_generation()
            try:
                ids = await replay_ranks(self.ranks, self.one, concurrency=self.settings["concurrency"])
            finally:
                await self.engine.pause_generation(mode="wait", clear_cache=False)
        except Exception as exc:
            raise ConnectionError("unknown replay state") from exc
        after = await self.rpc("ds_trace", False)
        result = []
        checks = []
        for a,b in zip(before, after):
            if (a["version"] != key or b["version"] != key or a["worker"] != b["worker"]
                    or a["pid"] != b["pid"]):
                raise ConnectionError("version drift")
            trace = b["trace"]
            if len(trace) != b["calls"]-a["calls"] or not trace:
                raise Rejected("missing real post-logit calls")
            if not all(e["finite"] for e in trace):
                raise Rejected("non-finite host logits")
            if b["graphs"] <= a["graphs"]:
                raise Rejected("no full-graph replay")
            rank = b["rank"]
            # Exact same-invocation tensor equivalence plus exact end-to-end tokens across runs.
            matches = [e["ok"] for e in trace]
            result.append(dict(rank=rank, version=key, hits={SLOT: len(trace)},
                               outputs=dict(tokens=ids[rank], paired=matches,
                                            raw=[e["raw"] for e in trace],
                                            layout=[[e["dtype"],e["shape"]] for e in trace])))
            checks.append(dict(rank=rank, worker=b["worker"], pid=b["pid"], tokens=ids[rank],
                               graph_replays=b["graphs"]-a["graphs"], trace=trace))
        ms = (time.perf_counter()-start)*1000
        self.times["replay"] = self.times.get("replay",0)+ms
        emit("replay", key=key, ms=ms, checks=checks)
        return result


async def exercise(engine, cfg, name):
    settings = validation_settings(os.environ)
    link = Control(engine, settings)
    host = dict(model="DeepSeek-V4.1-Flash-1017", image="d85708de25c6", config=cfg, validation=settings,
                package={n: version(n) for n in ("vllm","vllm-ascend","torch","torch-npu")},
                sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for pat in ("rsinner/*.py","examples/dsv41*.py","lab2/config.py","/model/config.json")
                         for p in ([Path(pat)] if pat.startswith("/") else Path().glob(pat))})
    await scenario(link, Path(name+".sqlite"), host)


async def scenario(link, path, host):
    if path.exists():
        raise FileExistsError(path)
    if host["validation"] != link.settings:
        raise ValueError("unregistered validation settings")
    manifest = dict(host=host, slots={SLOT:dict(source=BASE,deps=[])})
    base = identity(manifest)
    init = await link.rpc("ds_install", manifest)
    emit("installed", rows=init, head=base)
    if any(r["version"] != base or not r["heads"] for r in init):
        raise RuntimeError("projection or version not resolved")
    for rank in sorted(link.ranks):
        await link.one(rank)
    emit("warm", requests=link.seq)
    state = SafetyPolicy(suite=dict(prompts=link.prompts, greedy=4, paired="full-logits", validation=link.settings),
                         snapshot=link.snapshot, invalidate=link.reset, replay=link.replay)
    loop = Loop(path, link, manifest, timeout=160, state=state)
    try:
        async def step(label, action, source=None, expect="committed"):
            link.times = {}
            emit("start", label=label, base=loop.head)
            t = time.perf_counter()
            try:
                if action == "restore":
                    await loop.restore(loop.head, base)
                elif action == "certify":
                    await loop.certify(loop.head, probe=label)
                else:
                    await loop.apply(loop.head, {SLOT:source})
            except RecoveryRequired:
                raise
            except (Rejected, RuntimeError) as exc:
                if expect not in ("aborted","rejected"):
                    raise
                emit("blocked", label=label, reason=str(exc)[:230])
            ms = (time.perf_counter()-t)*1000
            last = loop.history()[-1]
            if last["phase"] != expect or link.closed:
                raise RuntimeError(f"wrong decision for {label}: {last}")
            emit("step", label=label, tx=last["tx"], version=loop.head, wall_ms=ms,
                 gate_ms=last.get("gate_ms"), times=link.times, decision=last["phase"])
        await step("static", "apply", "def build(d): return lambda x: x.zero_()", "rejected")
        await step("apply-1", "apply", GOOD)
        await step("certified", "certify", expect="evaluation")
        await step("restore-1", "restore")
        await step("scale-x2", "apply", BAD, "aborted")
        link.failure = 7
        await step("partial-activation", "apply", GOOD, "aborted")
        await step("non-finite", "apply", NONFINITE, "aborted")
        for i in range(2, 6):
            if Path("deadline").exists() and int(Path("deadline").read_text())-time.time()<95:
                break
            await step(f"apply-{i}", "apply", GOOD)
            await step(f"restore-{i}", "restore")
        await step("final", "certify", expect="evaluation")
        rows = await link.rpc("ds_sync")
        if any(r["version"]!=base or r["pending"] or r["worker"]!=old["worker"] or r["pid"]!=old["pid"]
               for r,old in zip(rows,init)) or loop.head!=base:
            raise RuntimeError("final worker identity mismatch")
        emit("pass", head=loop.head, total_requests=link.seq, events=len(loop.history()))
    finally:
        emit("end", head=loop.head, last=loop.history()[-1]["phase"], fenced=link.closed)
        loop.db.close()
