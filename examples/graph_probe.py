"""One exclusive Ascend V2 replica. Use a new database for each graph experiment."""
import argparse
import asyncio
import json
from pathlib import Path
import time
from importlib.metadata import version

from rsinner import Loop
from rsinner.aclgraph import MARK, require
from rsinner.topology import engine_topology


class Offline:
    ranks = {0}

    def __init__(self, engine):
        self.engine = engine
        self.topology = engine_topology(engine)
        require(self.topology.size == 1, "single-process experiment only")
        self.paused = False

    def rpc(self, op, *args):
        row, = self.engine.collective_rpc("rsi_graph", args=(op, *args), timeout=160)
        return row

    async def pause(self):
        self.paused = True
        self.rpc("snapshot")

    async def resume(self):
        self.paused = False

    async def broadcast(self, *args):
        return [self.rpc(*args)]


async def test(args, llm, params):
    link = Offline(llm)
    sites = args.sites.split(",")
    manifest = link.rpc("install", sites, args.batch_size)
    print("SITES", json.dumps(manifest["host"]), flush=True)
    loop = Loop(args.db, link, manifest, timeout=180)
    base = loop.head
    initial = link.rpc("snapshot")
    prompt = {"prompt_token_ids": [67, 23, 55, 11]}

    def batch(size, stage, active, ms):
        require(not link.paused, "fenced")
        before = link.rpc("snapshot")
        results = llm.generate([prompt.copy() for _ in range(size)], params, use_tqdm=False)
        row = link.rpc("snapshot")
        tokens = list(results[0].outputs[0].token_ids)
        require(len(results) == size and all(list(r.outputs[0].token_ids) == tokens for r in results),
                "inconsistent batch outputs")
        n = row["replays"]-before["replays"]
        hits = {k: row["marks"][k]-before["marks"][k] for k in sites}
        cpu = {k: row["python_calls"][k]-before["python_calls"][k] for k in sites}
        row.update(stage=stage, tokens=tokens, hits=hits, python_delta=cpu, replay_delta=n,
                   change_ms=ms)
        print("PROBE", json.dumps(dict(stage=stage, size=size, buckets=row["buckets"], tokens=tokens,
              graph=row["graph"], hits=hits,
              replays=n, cpu=cpu, ms=ms, hidden=row["hidden"][:12] if row["hidden"] else None,
              pid=row["pid"], allocated=row["allocated"])), flush=True)
        require(len(tokens) == 4 and n == 3 and row["buckets"] == [size]*3, "missing FULL graph replay")
        require(row["version"] == loop.head and not row["pending"], "inconsistent version")
        require(all(row[k] == initial[k] for k in ("pid", "nparam", "pointers")), "resident changed")
        require(all(cpu[k] == 0 and hits[k] == (n if k in active else 0) for k in sites),
                "graph probe mismatch")
        if not active:
            require(row["graph"] == initial["graph"], "original graph not restored")
        else:
            require(row["graph"] != initial["graph"], "old graph still selected")
        return row

    def check(stage, active=(), ms=None):
        row = batch(1, stage, active, ms)
        if args.batch_size == 2:
            row["pair"] = batch(2, stage, active, ms)
        loop.record(loop.head, probe=row)
        return row

    def same(a, b):
        require(a["tokens"] == b["tokens"], "unexpected output after control or restore")
        if "pair" in a:
            same(a["pair"], b["pair"])

    async def change(fn, *argv):
        t = time.perf_counter()
        await fn(loop.head, *argv)
        ms = round(1000*(time.perf_counter()-t), 3)
        info = next(x for x in reversed(loop.history()) if x["phase"] == "prepare")["workers"][0]
        print("CHANGE", info["action"], ms, flush=True)
        return ms

    try:
        native = check("native")
        link.rpc("shadow", True)
        stale = check("python-only")
        require(stale["shadow"], "missing diagnostic patch")
        same(native, stale)
        link.rpc("shadow", False)
        groups = [[s] for s in sites]
        if len(sites) > 1:
            groups.append(sites)
        for group in groups:
            key = "+".join(group)
            patch = {s: MARK for s in group}
            ms = await change(loop.apply, patch)
            first = check("capture-"+key, group, ms)
            require(first["hidden"] != native["hidden"], "unchanged decoder hidden state")
            ms = await change(loop.restore, base)
            same(native, check("restore-"+key, ms=ms))
            ms = await change(loop.apply, patch)
            cached = check("reuse-"+key, group, ms)
            require(cached["graph"] == first["graph"], "candidate graph not reused")
            same(first, cached)
            ms = await change(loop.restore, base)
            same(native, check("final-"+key, ms=ms))
        print("PASS", loop.head, flush=True)
    finally:
        loop.db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--sites", default="attention,ffn")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--mode", type=int, default=0)
    parser.add_argument("--batch-size", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    require(not Path(args.db).exists(), "use a fresh database")
    from vllm import LLM, SamplingParams
    print("VERSIONS", version("vllm"), version("vllm-ascend"), flush=True)
    extra = {"async_scheduling": False} if args.batch_size == 2 else {}
    llm = LLM(model="/tiny" if args.tiny else "/model", skip_tokenizer_init=True, **extra,
              enforce_eager=False, tensor_parallel_size=1, max_model_len=512,
              max_num_seqs=args.batch_size, max_num_batched_tokens=512, gpu_memory_utilization=0.35,
              enable_prefix_caching=False, language_model_only=not args.tiny,
              compilation_config=dict(mode=args.mode, cudagraph_mode="FULL_DECODE_ONLY",
                                      cudagraph_capture_sizes=list(range(1, args.batch_size+1))),
              worker_extension_cls="rsinner.aclgraph.GraphExtension", seed=42)
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False)
    try:
        asyncio.run(test(args, llm, params))
    finally:
        # Release graph resources and HCCL while the process group is still alive.
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
