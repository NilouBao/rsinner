"""Ascend TP acceptance test. Only use in an isolated offline Engine with exclusive cards."""
import argparse
import asyncio
import json
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

from rsinner import Loop, RecoveryRequired
from rsinner.aclgraph import MARK, NATIVE, require
from rsinner.replica import GraphReplica


def log(kind, **row):
    print(kind, json.dumps(row, sort_keys=True), flush=True)


def generate(engine, params, batch):
    output = engine.generate([{"prompt_token_ids": [67, 23, 55, 11]} for _ in range(batch)],
                             params, use_tqdm=False)
    tokens = [list(r.outputs[0].token_ids) for r in output]
    require(len(tokens) == batch and all(len(x) == 4 for x in tokens), "short output")
    return tokens


async def exercise(args, engine, params):
    sites = ["attention", "ffn"]
    inventory = engine.collective_rpc("rsi_graph", args=("discover",))
    require(len(inventory) == args.tp and all(x == inventory[0] for x in inventory),
            "different per-rank inventories")
    link = GraphReplica(engine, args.tp, sites, batch_size=2, granular=not args.full, max_banks=3,
                        checkpoint_revision=getattr(args, "checkpoint_revision", None))
    log("LAYOUT", count=len(inventory[0]), host=link.manifest["host"])
    known = {}
    reject_once = False
    last_check = 0

    def observe(key, slots):
        samples = []
        for batch in (1, 2):
            before = link.snapshots()
            # This is the controller's internal canary, allowed while public calls are fenced.
            tokens = generate(engine, params, batch)
            after = link.snapshots()
            ranks = []
            for root, a, b in zip(link.initial, before, after):
                require(all(b[k] == root[k] for k in ("rank", "nparam", "pointers", "pid", "worker")),
                        "resident identity mismatch")
                require(b["version"] == a["version"] == key and b["banks"] <= 3,
                        "unexpected live version or resident count")
                require(b["replays"]-a["replays"] == 3 and b["buckets"] == [batch]*3,
                        f"unstable decode schedule {b['buckets']}")
                hits = {s: b["marks"][s]-a["marks"][s] for s in sites}
                expected = {s: 3 if slots[f"{s}@{batch}"]["source"] != NATIVE else 0 for s in sites}
                require(hits == expected, f"stale graph on rank {b['rank']}: {hits} vs {expected}")
                require(b["python_calls"] == a["python_calls"], "unexpected Python fallback")
                ranks.append(dict(rank=b["rank"], hits=hits, hidden=b["hidden"],
                                  graphs=b["graph_map"], buckets=b["buckets"],
                                  reserved=b["reserved"], banks=b["banks"]))
            samples.append(dict(batch=batch, tokens=tokens, ranks=ranks))
        signature = [(s["tokens"], [r["hidden"] for r in s["ranks"]]) for s in samples]
        if key in known:
            require(known[key] == signature, "same version produced different tokens or hidden states")
        if key != link.base:
            for n, sig in enumerate(signature, 1):
                changed = any(slots[f"{s}@{n}"]["source"] != NATIVE for s in sites)
                require((sig != known[link.base][n-1]) == changed, "wrong execution scope")
        known[key] = signature
        return samples

    def verify(key, kind):
        nonlocal reject_once, last_check
        t = perf_counter()
        samples = observe(key, loop.version(key)["slots"])
        reject = reject_once and kind == "apply"
        if reject:
            reject_once = False
        elapsed = (perf_counter()-t)*1000
        last_check += elapsed
        return dict(ok=not reject, injected=reject, samples=samples, verify_ms=elapsed)

    loop = Loop(args.db, link, link.manifest, timeout=180, state=link.policy(verify))
    base = link.base
    loop.record(base, native=observe(base, link.manifest["slots"]), inventory=inventory[0],
                initial=link.initial, vllm=version("vllm"), ascend=version("vllm-ascend"))
    timings = []

    async def step(label, kind, patch=None, reject=None):
        nonlocal last_check
        last_check = 0
        start = perf_counter()
        try:
            if kind == "restore":
                await loop.restore(loop.head, base)
            else:
                await getattr(loop, kind)(loop.head, patch)
        except RecoveryRequired:
            raise
        except RuntimeError as err:
            if not reject or reject not in str(err):
                raise
            require(loop.head == base and not link.fenced, "abort failed")
        else:
            require(not reject, "fault unexpectedly committed")
        wall = (perf_counter()-start)*1000
        events = loop.history()
        tx = events[-1]["tx"]
        phases = {e["phase"]: e for e in events if e["tx"] == tx}
        require(events[-1]["phase"] == ("aborted" if reject else
                "prewarmed" if kind == "prewarm" else "committed"), "missing decision")
        material = phases.get("materialize", {}).get("workers", [])
        if material:
            require(len({(r["action"], tuple(r["recaptured"]), r["evicted"]) for r in material}) == 1,
                    "inconsistent capture decisions")
            if material[0]["action"] == "recapture":
                expected = sorted({int(k.split("@")[-1]) for k in phases[kind]["affected"]})
                require(material[0]["recaptured"] == ([1, 2] if args.full else expected),
                        "unexpected capture scope")
        after = link.snapshots()
        require(all(r["version"] == loop.head and not r["pending"] for r in after),
                "not settled on all ranks")
        if loop.head == base:
            require(all(r["graph_map"] == old["graph_map"] for old, r in zip(link.initial, after)),
                    "base graph identity lost")
        if material and kind == "apply" and not args.full and not reject:
            changed = {k.split("@")[-1] for k in patch}
            for old, new in zip(link.initial, after):
                for b in ("1", "2"):
                    require((old["graph_map"][b] != new["graph_map"][b]) == (b in changed),
                            "unexpected graph replacement")
        record = dict(label=label, tx=tx, wall_ms=round(wall, 3), verify_ms=round(last_check, 3),
                      gate_ms=round(events[-1]["gate_ms"], 3),
                      action=material[0]["action"] if material else "none",
                      capture_ms=round(phases.get("materialize", {}).get("elapsed_ms", 0), 3),
                      evicted=bool(material and material[0]["evicted"]), decision=events[-1]["phase"])
        timings.append(record)
        loop.record(loop.head, timing=record)
        log("STEP", **record)

    patch = {"attention@1": MARK}
    try:
        comp = link.precompile(patch)
        loop.record(base, compile_cache=comp)
        rank = args.tp-1
        link.inject_once("prepare", rank)
        await step("fail-prepare", "apply", patch, "injected prepare")
        await step("prewarm", "prewarm", patch)
        require(loop.head == base, "prewarm changed live version")
        link.inject_once("activate", rank)
        await step("fail-activate", "apply", patch, "injected activate")
        reject_once = True
        await step("fail-canary", "apply", patch, "canary rejected")
        await step("warmed", "apply", patch)
        await step("undo-warmed", "restore")
        for idx, alt in enumerate(({"ffn@2": MARK}, {"attention@2": MARK, "ffn@1": MARK}, patch)):
            await step(f"cold-{idx}", "apply", alt)
            await step(f"undo-cold-{idx}", "restore")
        for i in range(args.repeats):
            await step(f"cached-{i}", "apply", patch)
            await step(f"undo-cached-{i}", "restore")
        require(loop.head == base and not loop.db.execute("SELECT tx FROM pending").fetchone(),
                "incomplete run")
        require(any(t["evicted"] for t in timings), "eviction not exercised")
        for t in timings:
            if t["label"].startswith(("cached-", "undo-", "warmed")):
                require(t["action"] == "reuse", "unexpected cache miss")
        log("PASS", head=loop.head, transactions=len(timings),
            cached_ms=median(t["wall_ms"] for t in timings if t["label"].startswith("cached-")))
    finally:
        loop.db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db")
    parser.add_argument("--checkpoint-revision", help="Immutable weight revision or externally verified digest")
    parser.add_argument("--native-only", action="store_true", help="Run the same inputs without a Worker extension")
    parser.add_argument("--enable-rsinner", action="store_true",
                        help="Use the native vLLM-Ascend switch instead of manual extension injection")
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--tiny-path", default="/tiny", help="MoE fixture directory for --tiny")
    parser.add_argument("--ep", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.native_only and args.enable_rsinner:
        parser.error("--native-only and --enable-rsinner are mutually exclusive")
    if not args.native_only:
        require(args.db and not Path(args.db).exists() and args.repeats > 0,
                "fresh database and positive repeats required")
    elif args.db:
        parser.error("--native-only does not write a database")
    from vllm import LLM, SamplingParams
    extension = {} if args.native_only else dict(worker_extension_cls="rsinner.aclgraph.GraphExtension")
    if args.enable_rsinner:
        extension = dict(additional_config={"enable_rsinner": True})
    llm = LLM(model=args.tiny_path if args.tiny else "/model", skip_tokenizer_init=True,
              tensor_parallel_size=args.tp, enable_expert_parallel=args.ep,
              enforce_eager=False, async_scheduling=False, max_model_len=512,
              max_num_seqs=2, max_num_batched_tokens=512, gpu_memory_utilization=0.35,
              enable_prefix_caching=False, language_model_only=not args.tiny,
              compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                                      cudagraph_capture_sizes=[1, 2]),
              seed=42, **extension)
    try:
        if args.enable_rsinner:
            from rsinner.ascend import GRAPH
            require(llm.llm_engine.vllm_config.parallel_config.worker_extension_cls == GRAPH,
                    "vLLM-Ascend did not register the rsinner graph extension; check the image")
        params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, detokenize=False)
        if args.native_only:
            for batch in (1, 2):
                log("NATIVE", batch=batch, tokens=generate(llm, params, batch))
            log("PASS", native_only=True, tp=args.tp, ep=args.ep)
        else:
            asyncio.run(exercise(args, llm, params))
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
