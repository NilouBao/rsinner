import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from rsinner import Loop, Rejected
from rsinner.local import Local


INITIAL = {"host": {"engine": "cpu-demo", "mode": "eager", "version": 1},
           "slots": {
               "kernel": {"source": "def build(d): return lambda x: x + 1", "deps": []},
               "forward": {"source": "def build(d): return lambda x: d['kernel'](x) * 2",
                           "deps": ["kernel"]},
               "unused": {"source": "def build(d): return abs", "deps": []}}}
PATCH = {"kernel": "def build(d): return lambda x: x + 3"}


async def main():
    with TemporaryDirectory() as path:
        engine = Local(INITIAL)
        checks = [("forward", [5]), ("forward", [-3]), ("unused", [-7])]
        policy = engine.policy(checks, cold_manifest=lambda version: loop.version(version))
        loop = Loop(Path(path) / "demo.sqlite", engine, INITIAL, state=policy)
        try:
            base = loop.head
            print("base", base[:12], await engine.call("forward", 5))
            print("affected", loop.preview(base, PATCH)[1])
            try:
                await loop.apply(base, PATCH)
            except Rejected as exc:
                print("blocked", exc)
            else:
                raise RuntimeError("incorrect candidate accepted")
            new = await loop.apply(base, {"kernel": "def build(d): return lambda x: 1 + x"})
            outputs = await engine.call("forward", 5)
            print("candidate", new[:12], outputs)
            await loop.certify(new, outputs=outputs)
            restored = await loop.restore(new, base)
            print("restored", restored[:12], await engine.call("forward", 5))
            print([e["phase"] for e in loop.history()])
        finally:
            engine.close()
            loop.db.close()


if __name__ == "__main__":
    asyncio.run(main())
