"""Real CPU tensors with a simulated SGLang scheduler. No accelerator, downloads or model writes."""
import argparse
import asyncio
from types import SimpleNamespace
import torch
from transformers import Qwen3MoeForCausalLM
from rsinner import Loop, RecoveryRequired, Rejected, identity
from rsinner.bindings import EagerBindings, NATIVE, weight_signature
from rsinner.safety import model_digest
from rsinner.sglang import Session, Worker

GOOD = "def build(d): return lambda original, record, *a, **k: original(*a, **k) + 0.0"
SCALE = GOOD.replace("+ 0.0", "* 2.0")


async def test(model, fault):
    manifest = dict(host={"engine": "cpu-scheduler-fixture"}, slots={"head": dict(source=NATIVE, deps=[])})
    base = identity(manifest)
    worker = Worker()
    worker.binding = EagerBindings(0, manifest, {"head": (model.lm_head, "forward")}, eager=True)
    scheduler = SimpleNamespace(is_fully_idle=lambda: True, flush_cache=lambda **kw: True,
                                tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model, device="cpu")))

    class Adapter:
        ranks = {0}

        def send(self, op, *args):
            return worker.execute(scheduler, op, args)

        async def pause(self):
            self.send("pause")

        async def resume(self):
            self.send("resume")

        async def broadcast(self, *args):
            return [self.send("rpc", *args)]

    fired = False
    observed = {}
    original = model_digest(model)
    ptr = weight_signature(model)
    async def generate(input_ids, sampling_params):
        nonlocal fired
        row = worker.binding.snapshot()
        ids = torch.tensor([input_ids])
        with torch.no_grad():
            for _ in range(sampling_params["max_new_tokens"]):
                token = model(ids, use_cache=False).logits[:, -1].argmax(dim=-1, keepdim=True)
                ids = torch.cat((ids, token), dim=1)
        result = ids[0, len(input_ids):].tolist()
        key = tuple(input_ids)
        if row["version"] == base:
            observed.setdefault(key, result.copy())
        elif fault == "scaled":
            assert result == observed[key], "the argmax must stay identical"
        if row["pending"] and not fired:
            if fault == "weight" and row["version"] != base:
                fired = True
                # Simulate an external kernel mutating a parameter after a correct forward.
                model.lm_head.weight.data[0, 0].add_(1.)
            if fault == "rollback" and row["version"] == base:
                fired = True
                result[-1] += 1
        return dict(output_ids=result)

    session = Session.__new__(Session)
    session._adapter = adapter = Adapter()
    session._engine = SimpleNamespace(async_generate=generate)
    policy = session._policy([[67, 23, 55, 11], [11, 55, 23, 67]])
    loop = Loop(":memory:", adapter, manifest, state=policy)
    try:
        try:
            new = await loop.apply(base, {"head": SCALE if fault == "scaled" else GOOD})
            assert fault in ("control", "rollback")
            await loop.certify(new, sample_count=2)
            await loop.restore(new, base)
            assert fault == "control" and loop.head == base and not worker.fenced
        except Rejected as exc:
            assert fault == "scaled" and "exact mismatch" in str(exc), exc
            assert not worker.fenced and loop.head == base
        except RecoveryRequired:
            assert fired and worker.fenced and fault in ("weight", "rollback")
            assert loop.db.execute("SELECT tx FROM pending").fetchone()
        assert weight_signature(model) == ptr
        assert (model_digest(model) == original) == (fault != "weight")
        print("PASS", fault, "terminal", loop.history()[-1]["phase"], "fenced", worker.fenced,
              "addresses_stable", True, "content_stable", model_digest(model) == original, flush=True)
    finally:
        loop.db.close()
        if not worker.fenced:
            worker.binding.unbind()


async def main(path):
    for fault in ("control", "scaled", "rollback", "weight"):
        # A tainted instance must never seed a later run.
        model = Qwen3MoeForCausalLM.from_pretrained(path, local_files_only=True).eval()
        await test(model, fault)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/tiny")
    asyncio.run(main(parser.parse_args().model))
