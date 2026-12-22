"""Strict approval probes. Use only in an exclusive offline replica, one fresh DB per run."""
import argparse
import asyncio
from pathlib import Path
from time import perf_counter
from rsinner import Loop, Rejected, RecoveryRequired


def sglang(args):
    from rsinner.sglang import Session
    options = dict(device="npu", skip_tokenizer_init=True, mem_fraction_static=0.35,
                   context_length=512, max_total_tokens=2048, max_running_requests=4,
                   chunked_prefill_size=512, log_level="info", random_seed=42,
                   disable_radix_cache=not args.radix)
    if not args.tiny:
        options.update(language_only=True, mamba_ssm_dtype="bfloat16")
    session = Session("/tiny" if args.tiny else "/model", args.db,
                      model_id="Qwen3MoE-random" if args.tiny else "Qwen3.5-4B",
                      sites=["attention", "lm_head"], **options)
    try:
        base = session.base
        print("START", base, session.sites, flush=True)
        try:
            session.apply({"lm_head": "def build(d): return lambda orig, rec, *a, **k: orig(*a, **k)*2."})
        except Rejected as exc:
            assert "canary rejected" in str(exc) and session.head == base, exc
            print("REJECT scaled", exc, flush=True)
        else:
            raise RuntimeError("incorrect logits accepted")
        patch = {"attention": "def build(d): return lambda orig, rec, *a, **k: orig(*a, **k)+0."}
        target, seconds = session.apply(patch)
        print("STEP apply", target, seconds, flush=True)
        session.record(probe="equivalent")
        print("STEP certified", target, flush=True)
        key, seconds = session.restore(base)
        assert key == base
        print("STEP restored", key, seconds, flush=True)
        if args.inject_rollback:
            target, _ = session.apply(patch)
            native = session._engine.async_generate
            injected = []

            async def simulated_response(**kwargs):
                out = await native(**kwargs)
                row = session._adapter.send("snapshot")
                if not injected and row["pending"] and row["version"] == base:
                    old = list(out["output_ids"])
                    changed = old[:-1] + [old[-1]+1]
                    injected.append((old, changed))
                    return dict(out, output_ids=changed)
                return out
            session._engine.async_generate = simulated_response
            try:
                session.restore(base)
            except RecoveryRequired:
                assert injected and session._adapter.blocked and session.head == target
                print("FAULT simulated response", injected, "isolated", flush=True)
            else:
                raise RuntimeError("rollback contamination admitted")
        print("PASS sglang", session.head, "radix", args.radix, flush=True)
    finally:
        session.close()


async def graph(args, engine):
    from rsinner.replica import GraphReplica
    replica = GraphReplica(engine, args.tp, ["attention", "ffn"], batch_size=2, max_banks=3)
    loop = Loop(args.db, replica, replica.manifest, timeout=180, state=replica.verified_policy())
    base = loop.head
    print("START", base, replica.manifest["host"], flush=True)
    try:
        try:
            await loop.apply(base, {"attention@1": "def build(d): return lambda x, m: x * 0."})
        except Rejected as exc:
            assert "canary rejected" in str(exc) and loop.head == base, exc
            print("REJECT changed graph", exc, flush=True)
        else:
            raise RuntimeError("changed graph accepted")
        patch = {"attention@1": "def build(d): return lambda x, m: x + 0."}
        prepared = await loop.prewarm(base, patch)
        target = await loop.apply(base, patch)
        assert prepared == target
        print("STEP apply", target, flush=True)
        await loop.certify(target, probe="equivalent")
        await loop.restore(target, base)
        assert loop.head == base and not replica.fenced
        print("PASS graph", base, flush=True)
    finally:
        loop.db.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--radix", action="store_true")
    parser.add_argument("--inject-rollback", action="store_true")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--tp", type=int, default=2)
    args = parser.parse_args()
    if Path(args.db).exists():
        raise FileExistsError(args.db)
    t = perf_counter()
    if not args.graph:
        sglang(args)
    else:
        from vllm import LLM
        engine = LLM(model="/tiny" if args.tiny else "/model", skip_tokenizer_init=True,
                     tensor_parallel_size=args.tp, enforce_eager=False, async_scheduling=False,
                     max_model_len=512, max_num_seqs=2, max_num_batched_tokens=512,
                     gpu_memory_utilization=0.35, enable_prefix_caching=False,
                     language_model_only=not args.tiny,
                     compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                                             cudagraph_capture_sizes=[1, 2]),
                     worker_extension_cls="rsinner.aclgraph.GraphExtension", seed=42)
        try:
            asyncio.run(graph(args, engine))
        finally:
            engine.llm_engine.engine_core.shutdown()
    print("elapsed_s", round(perf_counter()-t, 3), flush=True)


if __name__ == "__main__":
    main()
