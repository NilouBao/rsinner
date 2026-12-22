"""Exercise a guarded update, an audit checkpoint and explicit rollback on two CPUs."""
import argparse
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


async def run(path):
    engine = Local(INITIAL)
    try:
        checks = [("forward", [5]), ("forward", [-3]), ("unused", [-7])]
        policy = engine.policy(checks, cold_manifest=lambda version: loop.version(version))
        loop = Loop(path, engine, INITIAL, state=policy)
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
            loop.db.close()
    finally:
        engine.close()


async def main(db=None):
    if db is None:
        with TemporaryDirectory() as folder:
            await run(Path(folder) / "demo.sqlite")
    else:
        path = Path(db)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
        await run(path)
        print("database", path)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="save evidence to a new SQLite file (default: temporary)")
    args = parser.parse_args()
    try:
        asyncio.run(main(args.db))
    except FileExistsError as exc:
        parser.error(f"{exc.filename} already exists. Choose a new --db path.")


if __name__ == "__main__":
    cli()
