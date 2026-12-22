import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from rsinner import Loop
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
        loop = Loop(Path(path) / "demo.sqlite", engine, INITIAL)
        try:
            base = loop.head
            print("base", base[:12], await engine.call("forward", 5))
            print("affected", loop.preview(base, PATCH)[1])
            new = await loop.apply(base, PATCH)
            outputs = await engine.call("forward", 5)
            print("candidate", new[:12], outputs)
            loop.record(new, outputs=outputs, accepted=False)
            restored = await loop.restore(new, base)
            print("restored", restored[:12], await engine.call("forward", 5))
            print([e["phase"] for e in loop.history()])
        finally:
            engine.close()
            loop.db.close()


if __name__ == "__main__":
    asyncio.run(main())
