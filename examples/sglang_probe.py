"""Isolated SGLang probe. Candidates deliberately change results; not performance patches."""
import argparse
import json
from rsinner.sglang import Session
from rsinner.bindings import NATIVE

ZERO = """def build(deps):
    def changed(original, record, *args, **kwargs):
        result = original(*args, **kwargs)
        zero = result.new_zeros(result.shape)
        record([float(result.abs().max().item()), float(zero.abs().max().item())])
        return zero
    return changed
"""

FORCE = """def build(deps):
    def changed(original, record, *args, **kwargs):
        logits = original(*args, **kwargs)
        new = logits.clone()
        new[..., 42] = 10000.
        record(42)
        return new
    return changed
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/model")
    parser.add_argument("--db", required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--control", action="store_true",
                        help="repeat native calls, then swap equivalent functions to check stability")
    parser.add_argument("--options", type=json.loads, default={})
    args = parser.parse_args()
    opts = dict(device="npu", skip_tokenizer_init=True, mem_fraction_static=0.35,
                context_length=512, max_total_tokens=2048, max_running_requests=4,
                chunked_prefill_size=512, log_level="info", random_seed=42)
    if not args.synthetic:
        opts["language_only"] = True
    opts.update(args.options)
    model_id = "synthetic-Qwen3Moe" if args.synthetic else "Qwen3.5-4B"
    session = Session(args.model, args.db, model_id=model_id, diagnostic=True, **opts)
    try:
        print("SITES", session.sites, flush=True)
        if not {"attention", "lm_head", "moe" if args.synthetic else "mlp"} <= session.sites.keys():
            raise RuntimeError("model did not expose required sites")
        def run(stage, update_ms=0., changed=()):
            before = session.snapshot()
            res = session.generate(input_ids=[67, 23, 55, 11],
                                   sampling_params=dict(temperature=0, max_new_tokens=3, ignore_eos=True))
            after = session.snapshot()
            counts = {k: after["calls"][k]-before["calls"][k] for k in session.sites}
            row = dict(stage=stage, ms=round(update_ms, 4), tokens=res["output_ids"],
                       hits=counts, signals=after["signals"], pid=after["pid"],
                       nparam=after["nparam"], pointers=after["pointers"], version=session.head)
            print("PROBE", json.dumps(row), flush=True)
            session.record(probe=row)
            if min(counts.values()) <= 0 or set(after["signals"]) != set(changed):
                raise RuntimeError("candidate path not demonstrated")
            for k in changed:
                if k == "lm_head":
                    if row["tokens"] != [42]*3:
                        raise RuntimeError("head replacement not observed")
                else:
                    old,new = after["signals"][k]
                    if not (old > 0 and new == 0):
                        raise RuntimeError(k + " intervention absent")
            return row["tokens"]

        native = run("native")
        if args.control:
            samples = [run(f"repeat-{i}") for i in range(10)]
            paired = []
            for i in range(5):
                _, ms = session.apply({"attention": NATIVE + "\n"})
                paired.append(run(f"equivalent-{i}", ms))
                _, ms = session.restore(session.base)
                paired.append(run(f"original-{i}", ms))
            print("CONTROL", json.dumps(dict(
                native=native, repeat_mismatch=sum(x != native for x in samples),
                equivalent_mismatch=sum(x != native for x in paired))), flush=True)
            return
        if native == [42]*3:
            raise RuntimeError("ambiguous token marker")
        # A failed build must abort the whole change, including the other valid slot.
        try:
            session.apply({"attention": ZERO, "lm_head":
                           "def build(deps): raise ValueError('injected failure')"})
        except RuntimeError as exc:
            if "injected failure" not in str(exc):
                raise
        else:
            raise RuntimeError("faulty build was accepted")
        if session.head != session.base or run("abort") != native:
            raise RuntimeError("failed build changed active state")

        def restore(stage):
            session.restore(session.base, verify=lambda _, ms: run(stage, ms) == native)

        for key in session.sites:
            try:
                _, ms = session.apply({key: FORCE if key == "lm_head" else ZERO})
                run("patch-"+key, ms, [key])
            finally:
                if session.head != session.base:
                    restore("restore-"+key)
        patch = {key: FORCE if key == "lm_head" else ZERO for key in session.sites}
        _, ms = session.apply(patch)
        run("joint", ms, patch)
        restore("final")
        print("PASS", model_id, session.head, flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
